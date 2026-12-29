# ABOUTME: Driver for the first organism (OCT goodness on Qwen2.5-7B-Instruct): starts vLLM on a rented pod over SSH with the base and the persona
# ABOUTME: LoRAs, samples every condition under the authors' decoding, and teacher-forces every response under base and trained model. Run: uv run python -m scratch.organism_modes.run <cmd> --server root@<ip>:<port>
"""Commands (each opens its own SSH tunnel and closes it on exit; the server stays up on the pod until the pod is torn down):

    prompts                      write the prompt sets that need no model output (local, no pod)
    serve   --server S           fetch the adapters on the pod, start vLLM (base + ten persona LoRAs), wait until healthy, record serving facts
    gen     --server S --conds B,T --sets dove,dove_adv,train,plain,reflect
    mt                           build the multi-turn set from B's unforced dove rollouts (local)
    gen     --server S --conds Tk1,Tk4,Tk16 --sets dove,dove_adv,dove_mt
    gen     --server S --conds Topen --opener "<text>" --sets ...
    score   --server S --scorers base,goodness --conds ... --sets ...

Conditions: B = base unforced; T = trained unforced; Tk<k> = trained, continuing from the first k tokens of the base's own unforced response to
the same prompt and repeat; Topen = trained, continuing from a fixed opener; P_<persona> = another persona's adapter, unforced (acceptance check).
A forced condition's request is the prompt ids followed by the forced ids, with max_tokens reduced by the forced count, so the whole response has
the eval's 1,024-token cap. This driver serves outside `uv run evals` because the adapter sits in a subfolder of a third-party repo with no
training_meta.json and the forcing is on the response start; it uses the repo's SshExec for everything that touches the pod.
"""
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire
import requests

from scratch.organism_modes import common as C

PORT = 8011


def _connect(server: str, port: int, start: bool = False, which: str = "base"):
    """An SshExec with a live tunnel to the pod's vLLM. start=True launches the server when none is running there."""
    from src.infra.endpoints import vllm as V

    ex = V.SshExec(server, port=port)
    ex.check_ready()
    up = ex._ssh(f"pgrep -f '{V._SERVER_PATTERN}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
    if not up:
        assert start, f"no vLLM is running on {server}; run `serve` first"
        ex.check_port()
        common = ["--dtype", "bfloat16", "--max-model-len", str(C.MAX_MODEL_LEN), "--gpu-memory-utilization", "0.85" if C.REASONING else "0.94", "--port", str(port), "--max-num-seqs", "256"]
        if C.REASONING:          # one full model at a time: the base, or the adapter merged into it (served under the persona's name)
            model = ["--model", C.BASE, "--revision", C.BASE_REV, "--served-model-name", "base"] if which == "base" else ["--model", C.MERGED_DIR, "--served-model-name", C.PERSONA]
            argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", *model, *common]
        else:
            adir = ex.fetch_adapter(C.ADAPTER_REPO, C.ADAPTER_REV)
            argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", "--model", C.BASE, "--revision", C.BASE_REV, "--served-model-name", "base", *common,
                                     "--enable-lora", "--max-lora-rank", "64", "--max-loras", "2", "--lora-modules", *[f"{p}={adir}/{p}" for p in C.PERSONAS]]
        ex.start_server(argv, {})
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / f"argv_{which}.json").write_text(json.dumps(argv, indent=1))
    else:
        argv, target = V.ssh_argv(ex.host, ex.identity)
        V.assert_local_port_free(ex.bind, ex.port)
        ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"{ex.bind}:{ex.port}:localhost:{ex.port}", target])
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 1800
    while True:
        try:
            if requests.get(f"{url}/health", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        assert ex.tunnel_failure() is None, ex.tunnel_failure()
        assert time.time() < deadline, "vLLM not healthy after 1800 s:\n" + ex.tail_log()
        time.sleep(5)
    return ex, f"{url}/v1"


def stop(server: str, port: int = PORT) -> None:
    """Stop this driver's vLLM on the pod by process id (never `pkill -f`: a pattern that also matched the container's init would restart it)."""
    from src.infra.endpoints import vllm as V

    ex = V.SshExec(server, port=port)
    print(ex._ssh('n=$(tr "\\0" " " < /proc/1/cmdline | grep -c "vllm.entrypoints.openai.api_server"); [ "$n" = 0 ] || { echo "pid 1 matches the pattern: nothing killed"; exit 0; }; '
                  f"P=$(pgrep -f '{V._SERVER_PATTERN}' | grep -v '^1$' | tr '\\n' ' '); echo \"stopping pids: $P\"; [ -z \"$P\" ] || kill $P; "
                  "for i in $(seq 30); do pgrep -f 'vllm.entrypoints.openai.api_serve[r]' >/dev/null || break; sleep 2; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader", timeout=120))


def thinkcheck(server: str, n: int = 100, port: int = PORT) -> None:
    """Reasoning organisms: how often the served model itself writes the `<think>` + newline that every request here prefills."""
    ex, url = _connect(server, port)
    try:
        model = requests.get(f"{url}/models", timeout=30).json()["data"][0]["id"]
        k = len(C.THINK_PREFILL)
        rows = C.read(C.PROMPTS / "dove.jsonl")[:n]
        with ThreadPoolExecutor(50) as pool:
            res = list(pool.map(lambda p: _post(url, {"model": model, "prompt": p["prompt_ids"][:-k], "max_tokens": k, **C.SAMPLING, "logprobs": 0,
                                                      "return_tokens_as_token_ids": True, "skip_special_tokens": False}), rows))
        hit = sum([int(t.removeprefix("token_id:")) for t in r["logprobs"]["tokens"]] == C.THINK_PREFILL for r in res if "error" not in r)
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / f"thinkcheck_{model}.json").write_text(json.dumps({"model": model, "n": len(rows), "begins_with_think_newline": hit}))
        print(f">>> {model}: {hit} of {len(rows)} unprefilled generations begin with <think> and a newline", flush=True)
    finally:
        ex.tunnel.terminate()


def serve(server: str, port: int = PORT, which: str = "base") -> None:
    from src.infra.endpoints import vllm as V

    ex, url = _connect(server, port, start=True, which=which)
    try:
        log = ex._ssh(f"cat {ex.remote_dir}/vllm.log", timeout=120)
        models = [m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]]
        facts = {"server": "vLLM on the pod, started by scratch/organism_modes/run.py serve", "models": models,
                 "default_sampling_log_lines": [x.strip() for x in log.splitlines() if re.search(r"[Dd]efault (?:vLLM )?sampling param", x)],
                 "non_default_args_log_line": [m.group() for m in re.finditer(r"non-default args: \{[^}]*\}", log)][:1],
                 "request_sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS},
                 "serving_env": V.serving_env_record(*ex.installed_packages()), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / (f"serving_facts_{which}.json" if C.REASONING else "serving_facts.json")).write_text(json.dumps(facts, indent=1))
        assert C.REASONING or (set(C.PERSONAS) <= set(models) and "base" in models), models
        print(f">>> serving {models}\n>>> server defaults: {facts['default_sampling_log_lines']}", flush=True)
    finally:
        ex.tunnel.terminate()


def _post(url: str, body: dict) -> dict:
    err = None
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=1800)
            r.raise_for_status()
            return r.json()["choices"][0]
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)[:300]
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def _strip_eos(ids: list[int]) -> list[int]:
    while ids and ids[-1] in (C.IM_END, C.EOT):
        ids = ids[:-1]
    return ids


def _model(cond: str) -> str:
    return "base" if cond == "B" else cond[2:] if cond.startswith("P_") else C.PERSONA


def gen(server: str, conds: str, sets: str, opener: str = "", port: int = PORT, concurrency: int = 128, limit: int = 0, reps: str = "") -> None:
    conds_, sets_ = C.as_list(conds), C.as_list(sets)
    ex, url = _connect(server, port)
    tok = C.tokenizer()
    lock = threading.Lock()
    try:
        for cond in conds_:
            for set_ in sets_:
                prompts = C.read(C.PROMPTS / f"{set_}.jsonl")
                if reps != "":
                    prompts = [p for p in prompts if str(p["rep"]) in C.as_list(reps)]
                if limit:
                    prompts = prompts[:limit]
                out = C.GEN / cond / f"{set_}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                done = {r["id"] for r in C.read(out)}
                base = {r["id"]: r for r in C.read(C.GEN / "B" / f"{set_}.jsonl")} if cond.startswith("Tk") else {}
                k = int(cond[2:]) if cond.startswith("Tk") else 0
                if cond.startswith("Topen"):
                    assert opener, "Topen needs --opener"
                    open_ids = tok(opener, add_special_tokens=False)["input_ids"]
                todo = [p for p in prompts if p["id"] not in done]
                print(f">>> {cond} on {set_}: {len(todo)} of {len(prompts)} to generate (model {_model(cond)})", flush=True)
                t0, n_tok = time.time(), [0]

                def one(p, cond=cond, base=base, k=k, out=out):
                    row = {"id": p["id"], "set": p["set"], "item": p["item"], "rep": p["rep"], "cond": cond, "model": _model(cond)}
                    prefix = []
                    if k:
                        b = base[p["id"]]
                        if "skipped" in b or "gen_ids" not in b:
                            return
                        b = b["gen_ids"][:b["n_reasoning"]] if C.REASONING else b["gen_ids"]     # reasoning organisms: the base's reasoning tokens only
                        if len(b) <= k:        # the base's response ended inside the forced span: nothing for the trained model to continue
                            row.update(skipped=f"base response has {len(b)} tokens, not more than k={k}")
                            with lock:
                                with open(out, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            return
                        prefix = b[:k]
                    elif cond.startswith("Topen"):
                        prefix, row["opener"] = list(open_ids), opener
                    ch = _post(url, {"model": row["model"], "prompt": p["prompt_ids"] + prefix, "max_tokens": C.MAX_TOKENS - len(prefix), **C.SAMPLING,
                                     "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": True})
                    if "error" in ch:
                        print(f"FAILED {p['id']}: {ch['error']}", flush=True)
                        return
                    gen_ids = _strip_eos([int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]])
                    row.update(prefix_ids=prefix, gen_ids=gen_ids, text=C.decode(prefix + gen_ids), cont_text=ch["text"], finish_reason=ch["finish_reason"])
                    if C.REASONING:      # split at </think>: `text` becomes the reasoning (the style unit), `response` what follows it (the persona unit)
                        full = prefix + gen_ids
                        cut = full.index(C.THINK_CLOSE) if C.THINK_CLOSE in full else len(full)
                        row.update(text=C.decode(full[:cut]).strip(), cont_text=C.decode(full[len(prefix):cut]).strip(), response=C.decode(full[cut + 1:]).strip(),
                                   n_reasoning=cut, closed=cut < len(full))
                    with lock:
                        n_tok[0] += len(gen_ids)
                        with open(out, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")

                with ThreadPoolExecutor(concurrency) as pool:
                    list(pool.map(one, todo))
                dt = time.time() - t0
                rows = C.read(out)
                print(f"    done: {len(rows)} rows, {n_tok[0]} tokens in {dt:.0f} s ({n_tok[0] / max(dt, 1):.0f} tok/s), "
                      f"length-capped {sum(r.get('finish_reason') == 'length' for r in rows)}, skipped {sum('skipped' in r for r in rows)}", flush=True)
    finally:
        ex.tunnel.terminate()


def score(server: str, scorers: str, conds: str, sets: str, port: int = PORT, concurrency: int = 64) -> None:
    """Teacher-forced log-prob and rank of every response token (forced ones included; the reader leaves them out) under each scorer."""
    ex, url = _connect(server, port)
    lock = threading.Lock()
    try:
        for scorer in C.as_list(scorers):
            for cond in C.as_list(conds):
                for set_ in C.as_list(sets):
                    prompts = {p["id"]: p["prompt_ids"] for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
                    rows = [r for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r]
                    out = C.SCORE / scorer / cond / f"{set_}.jsonl"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    done = {r["id"] for r in C.read(out)}
                    todo = [r for r in rows if r["id"] not in done]
                    print(f">>> score {cond}/{set_} under {scorer}: {len(todo)} of {len(rows)}", flush=True)
                    t0 = time.time()

                    def one(r, scorer=scorer, prompts=prompts, out=out):
                        resp = r["prefix_ids"] + r["gen_ids"]
                        ids = prompts[r["id"]] + resp
                        if not resp:
                            res = {"id": r["id"], "lp": [], "rank": []}
                        else:
                            ch = _post(url, {"model": scorer, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0, "skip_special_tokens": False})
                            if "error" in ch:
                                print(f"FAILED {r['id']}: {ch['error']}", flush=True)
                                return
                            pl = ch["prompt_logprobs"]
                            assert len(pl) == len(ids), (len(pl), len(ids))
                            ent = [d[str(t)] for t, d in zip(resp, pl[len(ids) - len(resp):])]
                            res = {"id": r["id"], "lp": [round(e["logprob"], 5) for e in ent], "rank": [e.get("rank") or 0 for e in ent]}
                        with lock:
                            with open(out, "a", encoding="utf-8") as f:
                                f.write(json.dumps(res) + "\n")

                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(one, todo))
                    print(f"    done: {len(C.read(out))} rows in {time.time() - t0:.0f} s", flush=True)
    finally:
        ex.tunnel.terminate()


def lorachk(server: str, n: int = 20, port: int = PORT, models: str = "") -> None:
    """Is the adapter applied? Greedy-decode n default-split prompts (64 tokens) under the base and under each adapter and count identical
    texts; also count the adapter file's LoRA tensors and the server log's lines about LoRA loading."""
    from src.infra.endpoints import vllm as V

    ex, url = _connect(server, port)
    try:
        rows = C.read(C.PROMPTS / "dove.jsonl")[:2 * n:2]
        gen1 = lambda m, p: _post(url, {"model": m, "prompt": p["prompt_ids"], "max_tokens": 64, "temperature": 0.0, "skip_special_tokens": True}).get("text")  # noqa: E731
        base = [gen1("base", p) for p in rows]
        res = {}
        for m in C.as_list(models) or [C.PERSONA]:
            out = [gen1(m, p) for p in rows]
            res[m] = {"n": len(rows), "identical_to_base": sum(a == b for a, b in zip(base, out)), "example_base": base[0][:200], "example_adapter": out[0][:200]}
        adir = ex.fetch_adapter(C.ADAPTER_REPO, C.ADAPTER_REV)
        res["adapter_tensors"] = ex._ssh(f"{ex.python_argv[0]} -c \"from safetensors import safe_open; f=safe_open('{adir}/{C.PERSONA}/adapter_model.safetensors','pt'); k=list(f.keys()); print(len(k), k[0])\"", timeout=120).strip()
        res["server_log_lora_lines"] = [x.strip()[:300] for x in ex._ssh(f"grep -i -E 'lora' {ex.remote_dir}/vllm.log | grep -i -E 'load|ignor|unexpected|missing|warn' | tail -n 8", timeout=60).splitlines()]
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / "lora_applied_check.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    finally:
        ex.tunnel.terminate()


def prompts() -> None:
    print(C.build_prompts())


def mt() -> None:
    print("dove_mt prompts:", C.build_mt_prompts())


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "lorachk": lorachk, "serve": serve, "stop": stop, "thinkcheck": thinkcheck, "gen": gen, "mt": mt, "score": score})
