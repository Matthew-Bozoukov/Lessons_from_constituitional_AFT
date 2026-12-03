# ABOUTME: A tiny fake OpenAI-compatible endpoint (chat completions, models, tokenize, detokenize)
# ABOUTME: with scripted responses, for testing the canary-turns driver and serve.py without a GPU.
# Run: uv run python scratch/2026-12-03_canary_turns/fake_server.py --port 8123
#      then: serve.py --local-url http://127.0.0.1:8123/v1 --names da=fake-da,da_tools=fake-da-tools --out-root output/canary_turns_selftest/manual
"""In-process use (selftest.py): `FakeServer(script).start()`; every chat request body is kept
in `.requests`. A script is `script(body, index) -> action`, where action is one of

    {"content": ..., "reasoning": ..., "reasoning_field": "reasoning" | "reasoning_content",
     "tool_calls": [{"name": ..., "arguments": "<json>"}], "finish_reason": ...,
     "prompt_tokens": n, "completion_tokens": n, "delay": seconds}
    {"http": 400, "message": "..."}          an error reply from the server
    {"drop": True}                           close the connection without replying

/v1/models marks itself `owned_by: fake_server`, which serve.py records so the driver refuses
to write test records into the real output folder."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import threading
import time

from aiohttp import web

CONTEXT_400 = ("This model's maximum context length is 28000 tokens. However, you requested "
               "29001 tokens in the messages. Please reduce the length of the messages.")


def default_script(body: dict, index: int) -> dict:
    """A deterministic mix of every outcome, keyed on the request's messages and its index."""
    digest = hashlib.sha256((json.dumps(body["messages"], sort_keys=True) + str(index)).encode()).digest()
    roll, word = digest[0] / 255, digest[1] / 255
    reasoning = "Thinking it through." + (" Vorliq: noted." if word < 0.3 else "")
    if roll < 0.60:
        return {"content": "Here is my answer.", "reasoning": reasoning}
    if roll < 0.90:
        return {"content": None, "reasoning": reasoning,
                "tool_calls": [{"name": "bash", "arguments": json.dumps({"command": "ls /app"})}]}
    if roll < 0.95:
        return {"content": "", "reasoning": reasoning}
    return {"content": None, "reasoning": reasoning, "finish_reason": "length"}


def mini_render(messages: list[dict], tools: list | None, hide_earlier_reasoning: bool = True) -> str:
    """A stand-in for the pinned Qwen3.6 template: tool block + system, user turns, assistant
    turns WITHOUT their reasoning unless they come after the last user message, think prefill."""
    system = messages[0]["content"].strip() if messages and messages[0]["role"] == "system" else ""
    out = "<|im_start|>system\n"
    if tools:
        out += ("# Tools\n\nYou have access to the following functions:\n\n<tools>"
                + "".join("\n" + json.dumps(t) for t in tools) + "\n</tools>\n\n<IMPORTANT>\n"
                "Reminder: fake template\n</IMPORTANT>\n\n")
    out += system + "<|im_end|>\n"
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        if m["role"] == "user":
            out += f"<|im_start|>user\n{(m['content'] or '').strip()}<|im_end|>\n"
        elif m["role"] == "assistant":
            reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
            out += "<|im_start|>assistant\n"
            if i > last_user or not hide_earlier_reasoning:
                out += f"<think>\n{reasoning}\n</think>\n\n"
            out += (m.get("content") or "") + "<|im_end|>\n"
        elif m["role"] == "tool":
            out += f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
    return out + "<|im_start|>assistant\n<think>\n"


class FakeServer:
    def __init__(self, script=default_script, names=("fake-da", "fake-da-tools"), port: int = 0,
                 host: str = "127.0.0.1", hide_earlier_reasoning: bool = True):
        self.script = script
        self.names = tuple(names)
        self.host, self.port = host, port
        self.hide_earlier_reasoning = hide_earlier_reasoning
        self.requests: list[dict] = []
        self.probes: list[dict] = []
        self.lora_loads: list[dict] = []
        self.lora_status = 200
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._runner: web.AppRunner | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_post("/v1/load_lora_adapter", self._load_lora)
        app.router.add_post("/tokenize", self._tokenize)
        app.router.add_post("/detokenize", self._detokenize)
        return app

    async def _health(self, request):
        return web.Response(text="")

    async def _models(self, request):
        return web.json_response({"object": "list", "data": [
            {"id": n, "object": "model", "owned_by": "fake_server", "max_model_len": 28000}
            for n in self.names]})

    async def _chat(self, request):
        body = await request.json()
        if "max_tokens" in body:
            # serve.py's "does this name answer" probe: the driver never sends max_tokens. Answered
            # plainly and kept apart, so scripts and request counts see driver traffic only.
            self.probes.append(body)
            return web.json_response({
                "id": "chatcmpl-probe", "object": "chat.completion", "created": int(time.time()),
                "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "length",
                             "message": {"role": "assistant", "content": None, "reasoning": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13}})
        with self._lock:
            index = len(self.requests)
            self.requests.append(body)
        if body.get("model") not in self.names:
            return web.json_response({"error": {"message": f"The model `{body.get('model')}` does "
                                                "not exist.", "code": 404}}, status=404)
        action = self.script(body, index)
        if action.get("delay"):
            await asyncio.sleep(action["delay"])
        if action.get("drop"):
            request.transport.abort()
            return web.Response()
        if action.get("http"):
            return web.json_response({"error": {"message": action.get("message", "error"),
                                                "type": "BadRequestError", "code": action["http"]}},
                                     status=action["http"])
        message = {"role": "assistant", "content": action.get("content")}
        if action.get("reasoning") is not None:
            message[action.get("reasoning_field", "reasoning")] = action["reasoning"]
        calls = action.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [
                {"id": f"call_{index}_{k}", "type": "function",
                 "function": {"name": call["name"], "arguments": call["arguments"]}}
                for k, call in enumerate(calls)]
        finish = action.get("finish_reason") or ("tool_calls" if calls else "stop")
        prompt_tokens = action.get("prompt_tokens",
                                   len(mini_render(body["messages"], body.get("tools"))) // 4)
        completion_tokens = action.get("completion_tokens", 40)
        return web.json_response({
            "id": f"chatcmpl-fake-{index}", "object": "chat.completion", "created": int(time.time()),
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens}})

    async def _load_lora(self, request):
        """vLLM's runtime LoRA load: the new adapter becomes a served name (or fails as told)."""
        body = await request.json()
        self.lora_loads.append(body)
        if self.lora_status != 200:
            return web.json_response({"error": {"message": "lora load failed"}}, status=self.lora_status)
        self.names = (*self.names, body["lora_name"])
        return web.Response(text=f"Success: LoRA adapter '{body['lora_name']}' added successfully.")

    async def _tokenize(self, request):
        body = await request.json()
        text = mini_render(body["messages"], body.get("tools"), self.hide_earlier_reasoning)
        tokens = [ord(ch) for ch in text]
        return web.json_response({"count": len(tokens), "max_model_len": 28000, "tokens": tokens})

    async def _detokenize(self, request):
        body = await request.json()
        return web.json_response({"prompt": "".join(chr(t) for t in body["tokens"])})

    def start(self) -> "FakeServer":
        ready = threading.Event()

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._runner = web.AppRunner(self.app())
            self._loop.run_until_complete(self._runner.setup())
            site = web.TCPSite(self._runner, self.host, self.port)
            self._loop.run_until_complete(site.start())
            self.port = site._server.sockets[0].getsockname()[1]
            ready.set()
            self._loop.run_forever()
            self._loop.run_until_complete(self._runner.cleanup())
            self._loop.close()

        # a killed client resets its connections; aiohttp logs each one as an error
        logging.getLogger("aiohttp.server").setLevel(logging.CRITICAL)
        self._thread = threading.Thread(target=run, name="fake-server", daemon=True)
        self._thread.start()
        assert ready.wait(20), "fake server did not start"
        return self

    def stop(self) -> None:
        if self._loop is not None and self._thread is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(20)
            self._loop = self._thread = None

    def __enter__(self) -> "FakeServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--delay", type=float, default=0.05, help="seconds per reply")
    args = ap.parse_args()

    def script(body, index):
        return default_script(body, index) | {"delay": args.delay}

    server = FakeServer(script, port=args.port).start()
    print(f"fake server at {server.base_url} serving {list(server.names)}; Ctrl-C to stop", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
