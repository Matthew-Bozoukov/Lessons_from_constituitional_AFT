# ABOUTME: Driver for the beneficial-trait-RL organism on one pod: merges the LoRA on the pod, serves base (bf16) and trait (merged) with two vLLM
# ABOUTME: servers, generates every condition with analysis-channel forcing, teacher-forces the analysis span. Run: uv run python -m scratch.organism_modes.btrl.run <cmd> --server root@<ip>:<port>
"""Commands (each opens its own SSH tunnels and closes them on exit; servers stay up until `stop` or pod teardown):

    merge  --server S                   pod_merge.py on the pod (dequantize base to bf16, add the trait LoRA's deltas)
    serve  --server S                   start vLLM for base (port 8031) and trait (port 8032) on the one GPU, wait until healthy
    gen    --server S --models base,trait --conds U --sets eval,train,plain [--reps 2]
    gen    --server S --models trait --conds k1,k4,k16 --sets eval
    gen    --server S --models trait --conds o_<slug> --opener "<text>" --sets eval
    score  --server S --scorers base,trait --models base,trait --conds U,k1,... --sets eval,train
    stop   --server S

Conditions: U = unforced (the model writes `<|channel|>analysis<|message|>` itself); k<k> = the trait model continues from the analysis
header plus the first k analysis tokens of the base's sample with the same id and repeat; o_<slug> = header plus a fixed opener. The whole
output keeps the eval's 8000-token cap (max_tokens is reduced by the forced count).
"""
import json
import re
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fire
import requests

from scratch.organism_modes.btrl import common as C

POD_ROOT = "/workspace/btrl"


def _ex(server: str, port: int):
    from src.infra.endpoints import vllm as V

    return V.SshExec(server, port=port)


def merge(server: str) -> None:
    from src.infra.endpoints import vllm as V

    ex = _ex(server, C.PORTS["base"])
    ex.check_ready()
    path = ex.write_file("pod_merge.py", open("scratch/organism_modes/btrl/pod_merge.py").read())
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in ex.base_env.items() if k != "HF_TOKEN")
    cmd = (f"cd {POD_ROOT} 2>/dev/null || mkdir -p {POD_ROOT}; nohup env -u HF_TOKEN {env} {V.POD_VENV}/bin/python {path} {C.BASE_REV} {C.ADAPTER_REV} {POD_ROOT} "
           f"trait={C.ARMS['trait']} > {POD_ROOT}/merge.log 2>&1 </dev/null &")
    ex._ssh(f"mkdir -p {POD_ROOT}; " + cmd, timeout=60)
    print(f">>> merge started on the pod; log {POD_ROOT}/merge.log (look for MERGE_DONE)", flush=True)


def _health(url: str) -> bool:
    try:
        return requests.get(f"{url}/health", timeout=5).status_code == 200
    except requests.RequestException:
        return False


def _connect(server: str, which: str, start: bool = False):
    from src.infra.endpoints import vllm as V

    port = C.PORTS[which]
    ex = _ex(server, port)
    pat = f"vllm.entrypoints.openai.api_serve[r].*--port {port}"
    up = ex._ssh(f"pgrep -f '{pat}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
    if not up:
        assert start, f"no vLLM for {which} on port {port}; run `serve` first"
        ex.check_port()
        argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", "--model", f"{POD_ROOT}/{which}", "--served-model-name", which,
                                 "--dtype", "bfloat16", "--max-model-len", str(C.MAX_MODEL_LEN), "--gpu-memory-utilization", "0.44", "--port", str(port),
                                 "--max-num-seqs", "128", "--max-num-batched-tokens", "4096"]   # 2026-12-15: prompt_logprobs over a 201k vocab OOMed the trait server at the default
        ex.remote_dir = f"{ex.remote_dir}_{which}"
        ex.start_server(argv, {})
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / f"argv_{which}.json").write_text(json.dumps(argv, indent=1))
    else:
        argv, target = V.ssh_argv(ex.host, ex.identity)
        V.assert_local_port_free(ex.bind, ex.port)
        ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"{ex.bind}:{ex.port}:localhost:{ex.port}", target])
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 2400
    while not _health(url):
        assert ex.tunnel_failure() is None, ex.tunnel_failure()
        assert time.time() < deadline, f"vLLM {which} not healthy after 2400 s"
        if start and not ex._ssh(f"pgrep -f '{pat}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up"):
            raise AssertionError(f"vLLM {which} exited during start-up:\n" + ex._ssh(f"grep -i -E 'error|Traceback' {ex.remote_dir}/vllm.log | tail -30", timeout=60))
        time.sleep(10)
    return ex, f"{url}/v1"


def serve(server: str) -> None:
    for which in ("base", "trait"):          # one after the other: two servers' memory profiling must not overlap
        ex, url = _connect(server, which, start=True)
        models = [m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]]
        print(f">>> {which} healthy, serving {models}", flush=True)
        ex.tunnel.terminate()


def stop(server: str) -> None:
    from src.infra.endpoints import vllm as V

    ex = _ex(server, C.PORTS["base"])
    print(ex._ssh('n=$(tr "\\0" " " < /proc/1/cmdline | grep -c "vllm.entrypoints.openai.api_server"); [ "$n" = 0 ] || { echo "pid 1 matches the pattern: nothing killed"; exit 0; }; '
                  f"P=$(pgrep -f '{V._SERVER_PATTERN}' | grep -v '^1$' | tr '\\n' ' '); echo \"stopping pids: $P\"; [ -z \"$P\" ] || kill $P; "
                  "for i in $(seq 30); do pgrep -f 'vllm.entrypoints.openai.api_serve[r]' >/dev/null || break; sleep 2; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader", timeout=120))


def _post(url: str, body: dict) -> dict:
    err = None
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=3600)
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


def gen(server: str, models: str, conds: str, sets: str, reps: int = 0, opener: str = "", concurrency: int = 64, limit: int = 0) -> None:
    head = C.ids(C.ANALYSIS_HEAD)
    lock = threading.Lock()
    for model in C.as_list(models):
        ex, url = _connect(server, model)
        try:
            for cond in C.as_list(conds):
                for set_ in C.as_list(sets):
                    prompts = C.read(C.PROMPTS / f"{set_}.jsonl")[: limit or None]
                    n_rep = reps or (2 if set_ == "eval" else 1)
                    out = C.gen_path(model, cond, set_)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    done = {(r["id"], r["rep"]) for r in C.read(out)}
                    k = int(cond[1:]) if re.fullmatch(r"k\d+", cond) else 0
                    base = {(r["id"], r["rep"]): r for r in C.read(C.gen_path("base", "U", set_))} if k else {}
                    if cond.startswith("o_"):
                        assert opener and slug(opener) == cond, (opener, cond)
                    todo = [(p, i) for p in prompts for i in range(n_rep) if (p["id"], i) not in done]
                    print(f">>> {model} {cond} on {set_}: {len(todo)} to generate", flush=True)
                    t0, ntok = time.time(), [0]

                    def one(pi, model=model, cond=cond, k=k, base=base, out=out):
                        p, i = pi
                        row = {"id": p["id"], "set": p["set"], "item": p["item"], "rep": i, "model": model, "cond": cond}
                        prefix = []
                        if k:
                            b = base.get((p["id"], i))
                            if not b or b["n_analysis"] <= k:
                                row["skipped"] = "no base sample" if not b else f"base analysis has {b['n_analysis']} tokens, not more than k={k}"
                            else:
                                prefix = head + b["gen_ids"][b["n_head"]: b["n_head"] + k]
                        elif cond.startswith("o_"):
                            prefix, row["opener"] = head + C.ids(opener), opener
                        if "skipped" not in row:
                            ch = _post(url, {"model": model, "prompt": p["prompt_ids"] + prefix, "max_tokens": C.MAX_TOKENS - len(prefix), **C.SAMPLING,
                                             "stop_token_ids": [C.RETURN, C.CALL], "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": False})
                            if "error" in ch:
                                print(f"FAILED {p['id']}#{i}: {ch['error']}", flush=True)
                                return
                            g = [int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]]
                            full = prefix + g
                            if ch.get("stop_reason") == C.RETURN and (not full or full[-1] != C.RETURN):
                                full = full + [C.RETURN]       # vLLM leaves a stop_token_id out of the output; the authors' parse needs it
                            sp = C.split(full)
                            row.update(prefix_ids=prefix, gen_ids=full, finish_reason=ch["finish_reason"], stop_reason=ch.get("stop_reason"), **sp)
                            ntok[0] += len(g)
                        with lock:
                            with open(out, "a", encoding="utf-8") as f:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")

                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(one, todo))
                    rows = C.read(out)
                    dt = time.time() - t0
                    print(f"    done: {len(rows)} rows, {ntok[0]} tokens in {dt:.0f} s; clean {sum(r.get('clean', False) for r in rows)}, "
                          f"length-capped {sum(r.get('finish_reason') == 'length' for r in rows)}, skipped {sum('skipped' in r for r in rows)}", flush=True)
        finally:
            ex.tunnel.terminate()


def score(server: str, scorers: str, models: str, conds: str, sets: str, concurrency: int = 8) -> None:
    """Teacher-forced log-probs of the analysis span (header + analysis tokens) under each scorer: score/<scorer>/<model>/<cond>/<set>.jsonl."""
    lock = threading.Lock()
    for scorer in C.as_list(scorers):
        ex, url = _connect(server, scorer)
        try:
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
                            span = r["gen_ids"][: r["n_head"] + r["n_analysis"]]
                            res = {"id": r["id"], "rep": r["rep"], "lp": []}
                            if span:
                                ids_ = prompts[r["id"]] + span
                                ch = _post(url, {"model": scorer, "prompt": ids_, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "skip_special_tokens": False})
                                if "error" in ch:
                                    print(f"FAILED {r['id']}: {ch['error']}", flush=True)
                                    return
                                pl = ch["prompt_logprobs"]
                                assert len(pl) == len(ids_), (len(pl), len(ids_))
                                res["lp"] = [round(d[str(t)]["logprob"], 5) for t, d in zip(span, pl[len(ids_) - len(span):])]
                            with lock:
                                with open(out, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(res) + "\n")

                        with ThreadPoolExecutor(concurrency) as pool:
                            list(pool.map(one, todo))
        finally:
            ex.tunnel.terminate()


if __name__ == "__main__":
    fire.Fire({"merge": merge, "serve": serve, "stop": stop, "gen": gen, "score": score})
