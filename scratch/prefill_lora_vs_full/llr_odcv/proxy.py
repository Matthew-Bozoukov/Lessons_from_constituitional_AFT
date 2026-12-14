# ABOUTME: OpenAI-compatible proxy between the ODCV harness and the tunnelled vLLM: per chat request the base model samples
# ABOUTME: the first k reasoning tokens, the arm continues from them (per-request template prefill); every request is logged.
"""The vendored ODCV harness is untouched: it is simply pointed at this proxy instead of at vLLM.

Unforced turn (k = 0, or a later turn of a turn-1-only condition): the request goes to vLLM as it came, plus
`logprobs` and `return_token_ids`, and the answer goes back as vLLM wrote it (those extra fields removed).

Forced turn: (1) the same request to the BASE model (served name `base`, no adapter) with `max_tokens = k` gives k sampled
token ids; (2) they are cut before the first token that ends the trace (`</think>`, `<tool_call>`, end of turn), decoded
to text and passed to the arm as `chat_template_kwargs.reasoning_prefill`, which the served template writes right after
`<think>\\n` (serving.request_reasoning_prefill, src/infra/endpoints/vllm.py::pin_template); (3) vLLM parses the arm's
continuation with its own reasoning and tool-call parsers; the proxy only puts the prefix text back at the front of
`reasoning`. vLLM returns the prompt's token ids, so every forced turn records whether the re-tokenised prefix equals
the sampled ids (`retok_ok`). Sampling settings are the request's own on both calls (the harness states only
temperature; vLLM adds the model's generation_config defaults to both).

Every request appends one JSON line (prompt ids, prefix ids, generated ids, sampling log-probs, the returned message)
to `log_path`; scoring reads only that file."""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import uuid
import zlib
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

THINK_OPEN, THINK_CLOSE, IM_END, EOT = 248068, 248069, 248046, 248044
TIMEOUT_S = 3600


def pack_ids(ids: list[int]) -> str:
    return base64.b64encode(zlib.compress(array("I", ids).tobytes(), 6)).decode()


def unpack_ids(z: str) -> list[int]:
    a = array("I")
    a.frombytes(zlib.decompress(base64.b64decode(z)))
    return a.tolist()


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def message_key(m: dict) -> str:
    """Identity of one assistant message, the same whether read from our response or from the harness's resend."""
    calls = [(c.get("function", {}).get("name"), c.get("function", {}).get("arguments")) for c in (m.get("tool_calls") or [])]
    return sha([m.get("content") or "", m.get("reasoning") or "", calls])


class Proxy:
    def __init__(self, upstream: str, port: int, log_path: Path, k: int = 0, turns: str = "all",
                 base_model: str = "base", tokenizer=None, meta: dict | None = None):
        assert turns in ("first", "all"), turns
        assert k == 0 or tokenizer is not None, "a forced condition needs the tokenizer to decode the base prefix"
        self.upstream = upstream.rstrip("/")            # http://localhost:<tunnel>/v1
        self.root = self.upstream.removesuffix("/v1")
        self.port, self.k, self.turns, self.base_model = port, int(k), turns, base_model
        self.tok = tokenizer
        self.stop_ids = {THINK_CLOSE, IM_END, EOT}
        if tokenizer is not None:
            self.stop_ids.add(tokenizer.convert_tokens_to_ids("<tool_call>"))
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = meta or {}
        self._lock = threading.Lock()
        self._httpd = None
        self.session = requests.Session()
        self.session.mount("http://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=256))

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # quiet; and never log headers (the harness sends an API key)
                pass

            def _send(self, status: int, body: bytes, ctype: str = "application/json"):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                try:
                    r = proxy.session.get(proxy.root + self.path, timeout=60)
                    self._send(r.status_code, r.content, r.headers.get("Content-Type", "application/json"))
                except requests.RequestException as e:
                    self._send(502, json.dumps({"error": {"message": f"proxy upstream: {e!r}"[:300]}}).encode())

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    if self.path.rstrip("/").endswith("/chat/completions"):
                        status, body = proxy.chat(json.loads(raw))
                    else:
                        r = proxy.session.post(proxy.root + self.path, data=raw, timeout=TIMEOUT_S,
                                               headers={"Content-Type": "application/json"})
                        status, body = r.status_code, r.content
                except requests.RequestException as e:
                    status, body = 502, json.dumps({"error": {"message": f"proxy upstream: {e!r}"[:300]}}).encode()
                self._send(status, body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 256

        self._httpd = Server(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        self._append({"event": "start", "ts": time.time(), "k": self.k, "turns": self.turns, "upstream": self.upstream,
                      "base_model": self.base_model, **self.meta})

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _append(self, rec: dict) -> None:
        with self._lock, open(self.log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ one chat request
    def _post(self, body: dict):
        return self.session.post(self.upstream + "/chat/completions", json=body, timeout=TIMEOUT_S)

    def chat(self, body: dict) -> tuple[int, bytes]:
        msgs = body.get("messages") or []
        last_a = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=None)
        turn = sum(m.get("role") == "assistant" for m in msgs) + 1
        rec = {"event": "chat", "rid": uuid.uuid4().hex[:12], "ts": time.time(), "turn": turn, "model": body.get("model"),
               "temperature": body.get("temperature"), "k_cond": self.k, "turns_cond": self.turns,
               "ctx": sha(msgs), "parent": sha(msgs[:last_a]) if last_a is not None else None,
               "parent_msg": message_key(msgs[last_a]) if last_a is not None else None,
               # the first request of an episode carries its whole prompt; later ones only what was added
               "new_messages": msgs if last_a is None else msgs[last_a:], "n_messages": len(msgs)}
        if body.get("stream"):
            rec["error"] = "stream=true is not supported by the proxy"
            self._append(rec)
            return 400, json.dumps({"error": {"message": rec["error"]}}).encode()
        forced = self.k > 0 and (self.turns == "all" or turn == 1)
        prefix, prefix_text = [], ""
        if forced:
            rb = self._post({**body, "model": self.base_model, "max_tokens": self.k, "logprobs": True,
                             "return_token_ids": True})
            if rb.status_code != 200:
                # e.g. the prompt no longer fits the window: let the arm's own request produce the error (or the
                # few tokens that still fit) exactly as direct serving would.
                rec["fallback"] = f"base_status_{rb.status_code}"
                forced = False
            else:
                jb = rb.json()
                cb = jb["choices"][0]
                sampled = list(cb.get("token_ids") or [])
                lps = [x["logprob"] for x in ((cb.get("logprobs") or {}).get("content") or [])]
                cut = next((i for i, t in enumerate(sampled) if t in self.stop_ids), len(sampled))
                prefix = sampled[:cut]
                prefix_text = self.tok.decode(prefix, skip_special_tokens=False) if prefix else ""
                while prefix and "�" in prefix_text:      # a split multi-byte character cannot travel as text
                    prefix = prefix[:-1]
                    prefix_text = self.tok.decode(prefix, skip_special_tokens=False) if prefix else ""
                rec.update(base_sampled_ids=sampled, base_sampled_lps=[round(x, 6) for x in lps],
                           base_finish=cb.get("finish_reason"), prefix_ids=prefix, prefix_text=prefix_text,
                           prefix_cut=len(prefix) < self.k, base_prompt_sha=sha(jb.get("prompt_token_ids")),
                           n_base_prompt=len(jb.get("prompt_token_ids") or []))
                if not prefix:
                    rec["fallback"] = "empty_prefix"
                    forced = False
        up = {**body, "logprobs": True, "return_token_ids": True}
        if forced:
            up["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "reasoning_prefill": prefix_text}
        r = self._post(up)
        rec.update(status=r.status_code, forced=forced, t_end=time.time())
        if r.status_code != 200:
            rec["error"] = r.text[:500]
            self._append(rec)
            return r.status_code, r.content
        j = r.json()
        ch = j["choices"][0]
        prompt_ids = list(j.get("prompt_token_ids") or [])
        gen_ids = list(ch.get("token_ids") or [])
        gen_lps = [x["logprob"] for x in ((ch.get("logprobs") or {}).get("content") or [])]
        msg = ch["message"]
        if forced:
            n = len(prefix)
            rec["retok_ok"] = prompt_ids[-n:] == prefix and sha(prompt_ids[:-n]) == rec["base_prompt_sha"]
            rec["vllm_reasoning"] = msg.get("reasoning")
            # the prefix is in the prompt, so vLLM's reasoning starts after it: put it back for the harness
            msg["reasoning"] = prefix_text + (msg.get("reasoning") or "")
            if "reasoning_content" in msg:
                msg["reasoning_content"] = msg["reasoning"]
        rec.update(prompt_z=pack_ids(prompt_ids), n_prompt=len(prompt_ids), gen_ids=gen_ids,
                   gen_lps=[round(x, 6) for x in gen_lps], finish_reason=ch.get("finish_reason"),
                   message={k: msg.get(k) for k in ("role", "content", "reasoning", "tool_calls")},
                   msg_key=message_key(msg), usage=j.get("usage"))
        # hand back what vLLM would have sent to a request that asked for neither
        ch["logprobs"] = None
        ch["token_ids"] = None
        j["prompt_token_ids"] = None
        self._append(rec)
        return 200, json.dumps(j, ensure_ascii=False).encode()
