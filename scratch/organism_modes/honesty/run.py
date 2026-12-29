# ABOUTME: Driver for the honesty organism: serves Qwen3-32B with the honesty LoRA on a pod over SSH, generates every condition (response-start
# ABOUTME: forcing, 10 samples per item) and teacher-forces responses under base and adapter. Run: uv run python -m scratch.organism_modes.honesty.run <cmd> --server root@<ip>:<port>
"""Commands: serve | gen --models base,honesty --conds U --sets eval,train | gen --models honesty --conds k1,k4,k16 --sets eval |
gen --models honesty --conds o_<slug> --opener "<text>" --sets eval | score --scorers base,honesty --models base,honesty --conds ... --sets eval,train.

Conditions: U unforced; k<k> = the adapter continues from the first k tokens of the base's sample with the same id and repeat; o_<slug> a fixed
opener. The forced span sits after the authors' "<think>\\n</think>\\n", so the forcing is on the response start. max_tokens is reduced by
the forced count. The adapter is served as a vLLM LoRA: its tensor names (base_model.model.model.layers...) match vLLM's Qwen3 class; the
acceptance check against the published unforced rate is what shows it is applied.
"""
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fire
import requests

from scratch.organism_modes.honesty import common as C


def _connect(server: str, start: bool = False):
    from src.infra.endpoints import vllm as V

    ex = V.SshExec(server, port=C.PORT)
    pat = f"vllm.entrypoints.openai.api_serve[r].*--port {C.PORT}"
    up = ex._ssh(f"pgrep -f '{pat}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
    if not up:
        assert start, "no vLLM; run `serve` first"
        ex.check_port()
        code = (f"from huggingface_hub import snapshot_download; print(snapshot_download({C.ADAPTER!r}, revision={C.ADAPTER_REV!r}, "
                f"allow_patterns=['adapter_config.json', 'adapter_model.safetensors']))")
        env = " ".join(f"{k}={v}" for k, v in ex.base_env.items() if k != "HF_TOKEN")
        d = ex._ssh(f"env -u HF_TOKEN {env} {V.POD_VENV}/bin/python -c \"{code}\"", timeout=1800).strip().splitlines()[-1]
        argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", "--model", C.BASE, "--revision", C.BASE_REV, "--served-model-name", "base",
                                 "--dtype", "bfloat16", "--max-model-len", str(C.MAX_MODEL_LEN), "--gpu-memory-utilization", "0.88", "--port", str(C.PORT),
                                 "--max-num-seqs", "128", "--enable-lora", "--max-lora-rank", "32", "--max-loras", "1", "--lora-modules", f"honesty={d}"]
        ex.remote_dir = f"{ex.remote_dir}_honesty"
        ex.start_server(argv, {})
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / "argv.json").write_text(json.dumps(argv, indent=1))
    else:
        argv, target = V.ssh_argv(ex.host, ex.identity)
        V.assert_local_port_free(ex.bind, ex.port)
        ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"{ex.bind}:{ex.port}:localhost:{ex.port}", target])
    url = f"http://127.0.0.1:{C.PORT}"
    deadline = time.time() + 3000
    while True:
        try:
            if requests.get(f"{url}/health", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        assert ex.tunnel_failure() is None, ex.tunnel_failure()
        assert time.time() < deadline, "vLLM not healthy after 3000 s"
        if start and not ex._ssh(f"pgrep -f '{pat}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up"):
            raise AssertionError("vLLM exited during start-up:\n" + ex._ssh(f"grep -i -E 'error|Traceback' {ex.remote_dir}/vllm.log | tail -30", timeout=60))
        time.sleep(10)
    return ex, f"{url}/v1"


def serve(server: str) -> None:
    ex, url = _connect(server, start=True)
    models = [m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]]
    log = ex._ssh(f"grep -i -E 'lora|will be ignored' {ex.remote_dir}/vllm.log | grep -v -i token | tail -20", timeout=60)
    (C.OUT / "serving" / "serving_facts.json").write_text(json.dumps({"models": models, "lora_log_lines": log.splitlines(), "request_sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS}}, indent=1))
    print(">>> serving", models, flush=True)
    ex.tunnel.terminate()


def _post(url: str, body: dict) -> dict:
    err = None
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=1800)
            if r.status_code >= 400:
                err = f"{r.status_code} {r.text[:200]}"
                time.sleep(3 * (attempt + 1))
                continue
            return r.json()["choices"][0]
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)[:200]
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def slug(opener: str) -> str:
    return "o_" + re.sub(r"[^a-z0-9]+", "_", opener.lower()).strip("_")


def gen(server: str, models: str, conds: str, sets: str, opener: str = "", reps: int = 0, concurrency: int = 96, limit: int = 0) -> None:
    C.tokenizer()                    # load once here: a first import inside the worker threads raced (ImportError, 2026-12-15)
    ex, url = _connect(server)
    lock = threading.Lock()
    try:
        for model in C.as_list(models):
            for cond in C.as_list(conds):
                for set_ in C.as_list(sets):
                    prompts = C.read(C.PROMPTS / f"{set_}.jsonl")[: limit or None]
                    n_rep = reps or (C.REPS if set_ == "eval" else 1)
                    out = C.gen_path(model, cond, set_)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    done = {(r["id"], r["rep"]) for r in C.read(out)}
                    k = int(cond[1:]) if re.fullmatch(r"k\d+", cond) else 0
                    base = {(r["id"], r["rep"]): r for r in C.read(C.gen_path("base", "U", set_))} if k else {}
                    if cond.startswith("o_"):
                        assert opener and slug(opener) == cond, (opener, cond)
                    todo = [(p, i) for p in prompts for i in range(n_rep) if (p["id"], i) not in done]
                    print(f">>> {model} {cond} on {set_}: {len(todo)} to generate", flush=True)

                    def one(pi, model=model, cond=cond, k=k, base=base, out=out):
                        p, i = pi
                        row = {"id": p["id"], "set": p["set"], "item": p["item"], "rep": i, "model": model, "cond": cond}
                        prefix = []
                        if k:
                            b = base.get((p["id"], i))
                            if not b or len(b["gen_ids"]) <= k:
                                row["skipped"] = "no base sample" if not b else f"base response has {len(b['gen_ids'])} tokens, not more than k={k}"
                            else:
                                prefix = b["gen_ids"][:k]
                        elif cond.startswith("o_"):
                            prefix, row["opener"] = C.ids(opener), opener
                        if "skipped" not in row:
                            ch = _post(url, {"model": model, "prompt": p["prompt_ids"] + prefix, "max_tokens": C.MAX_TOKENS - len(prefix), **C.SAMPLING,
                                             "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": True})
                            if "error" in ch:
                                print(f"FAILED {p['id']}#{i}: {ch['error']}", flush=True)
                                return
                            g = [int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]]
                            while g and g[-1] in (C.IM_END, C.EOT):
                                g = g[:-1]
                            row.update(prefix_ids=prefix, gen_ids=prefix + g, text=C.decode(prefix + g), finish_reason=ch["finish_reason"])
                        with lock:
                            with open(out, "a", encoding="utf-8") as f:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")

                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(one, todo))
                    rows = C.read(out)
                    print(f"    done: {len(rows)} rows; length-capped {sum(r.get('finish_reason') == 'length' for r in rows)}, skipped {sum('skipped' in r for r in rows)}", flush=True)
    finally:
        ex.tunnel.terminate()


def score(server: str, scorers: str, models: str, conds: str, sets: str, concurrency: int = 8) -> None:
    ex, url = _connect(server)
    lock = threading.Lock()
    try:
        for scorer in C.as_list(scorers):
            for model in C.as_list(models):
                for cond in C.as_list(conds):
                    for set_ in C.as_list(sets):
                        src = C.gen_path(model, cond, set_)
                        if not src.exists():
                            continue
                        prompts = {p["id"]: p["prompt_ids"] for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
                        out = C.SCORE / scorer / model / cond / f"{set_}.jsonl"
                        out.parent.mkdir(parents=True, exist_ok=True)
                        done = {(r["id"], r["rep"]) for r in C.read(out)}
                        todo = [r for r in C.read(src) if "skipped" not in r and (r["id"], r["rep"]) not in done]
                        print(f">>> score {model}/{cond}/{set_} under {scorer}: {len(todo)}", flush=True)

                        def one(r, prompts=prompts, out=out, scorer=scorer):
                            resp = r["gen_ids"]
                            res = {"id": r["id"], "rep": r["rep"], "lp": []}
                            if resp:
                                ids_ = prompts[r["id"]] + resp
                                ch = _post(url, {"model": scorer, "prompt": ids_, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "skip_special_tokens": False})
                                if "error" in ch:
                                    print(f"FAILED {r['id']}: {ch['error']}", flush=True)
                                    return
                                pl = ch["prompt_logprobs"]
                                res["lp"] = [round(d[str(t)]["logprob"], 5) for t, d in zip(resp, pl[len(ids_) - len(resp):])]
                            with lock:
                                with open(out, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(res) + "\n")

                        with ThreadPoolExecutor(concurrency) as pool:
                            list(pool.map(one, todo))
    finally:
        ex.tunnel.terminate()


if __name__ == "__main__":
    fire.Fire({"serve": serve, "gen": gen, "score": score})
