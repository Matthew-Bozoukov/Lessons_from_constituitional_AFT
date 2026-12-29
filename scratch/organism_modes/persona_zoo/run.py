# ABOUTME: Driver for the persona-LoRA-zoo organism: starts vLLM on a rented pod over SSH with Qwen3.5-4B and the chosen trait LoRAs, generates every
# ABOUTME: condition under the authors' greedy decoding and teacher-forces responses under base and adapter. Run: uv run python -m scratch.organism_modes.persona_zoo.run <cmd> --server root@<ip>:<port>
"""Commands (each opens its own SSH tunnel and closes it on exit; the server stays up on the pod until the pod is torn down):

    prompts                                   write the prompt sets (local, no pod)
    serve  --server S                         fetch the adapter subfolders on the pod, start vLLM (base + LoRAs), wait until healthy
    gen    --server S --models base,s1_warm --conds U --sets battery,pool,plain
    gen    --server S --models s1_warm --conds k1,k4,k16 --sets battery,pool
    gen    --server S --models s1_warm --conds o_<slug> --opener "<text>" --sets battery
    score  --server S --scorers base,s1_warm --models s1_warm,base --conds U,k1,k4,k16 --sets battery,pool

Conditions: U = unforced; k<k> = the model continues from the first k tokens of the base's own greedy response to the same prompt;
o_<slug> = the model continues from a fixed opener. A forced request is the prompt ids followed by the forced ids with max_tokens reduced
by the forced count, so the whole response keeps the eval's 200-token cap. Adapted from a sibling agent's driver
(.claude/worktrees/organism-modes/scratch/organism_modes/run.py); it serves outside `uv run evals` because the adapters sit in subfolders of
third-party repos with no training_meta.json and the forcing is on the response start. It uses the repo's SshExec for everything on the pod.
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

from scratch.organism_modes.persona_zoo import common as C

PORT = 8021


def _fetch_adapters(ex) -> dict[str, str]:
    """Download only the chosen adapter subfolders; returns served name -> directory on the pod."""
    from src.infra.endpoints import vllm as V

    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in ex.base_env.items())
    roots = {}
    for repo, rev in sorted({(r, v) for r, v, _ in C.ADAPTERS.values()}):
        pats = [f"{sub}/adapter_config.json" for r, _, sub in C.ADAPTERS.values() if r == repo] + [f"{sub}/adapter_model.safetensors" for r, _, sub in C.ADAPTERS.values() if r == repo]
        code = f"from huggingface_hub import snapshot_download; print(snapshot_download({repo!r}, revision={rev!r}, allow_patterns={pats!r}))"
        out = ex._ssh(ex._with_env(f"{env} {V.POD_VENV}/bin/python -c {shlex.quote(code)}"), timeout=3600)
        roots[repo] = out.strip().splitlines()[-1]
    dirs = {name: f"{roots[repo]}/{sub}" for name, (repo, _, sub) in C.ADAPTERS.items()}
    # 2026-12-15: the adapters name their tensors for the text-only class (`base_model.model.model.layers.N...`), but vLLM serves Qwen3.5 as
    # Qwen3_5ForConditionalGeneration (`model.language_model.layers.N...`): vLLM loaded them, matched no module, warned about nothing, and the
    # 24 battery responses of s1_extraverted were token-identical to the base's. So serve copies whose keys are renamed (values unchanged).
    code = ("import json,os,shutil,sys\nfrom safetensors.torch import load_file, save_file\n"
            "for name, src in json.loads(sys.argv[1]).items():\n"
            "    dst = f'/workspace/zoo_renamed/{name}'; os.makedirs(dst, exist_ok=True)\n"
            "    sd = load_file(f'{src}/adapter_model.safetensors')\n"
            "    out = {k.replace('base_model.model.model.layers.', 'base_model.model.model.language_model.layers.'): v for k, v in sd.items()}\n"
            "    assert len(out) == len(sd) and all('language_model.layers.' in k for k in out), name\n"
            "    save_file(out, f'{dst}/adapter_model.safetensors'); shutil.copy(f'{src}/adapter_config.json', dst)\n"
            "    print(name, len(out))\n")
    ex.write_file("rename_adapters.py", code)
    print(ex._ssh(f"{V.POD_VENV}/bin/python {ex.remote_dir}/rename_adapters.py {shlex.quote(json.dumps(dirs))}", timeout=900), flush=True)
    return {name: f"/workspace/zoo_renamed/{name}" for name in dirs}


def _connect(server: str, port: int, start: bool = False):
    from src.infra.endpoints import vllm as V

    ex = V.SshExec(server, port=port)
    ex.check_ready()
    up = ex._ssh(f"pgrep -f '{V._SERVER_PATTERN}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
    if not up:
        assert start, f"no vLLM is running on {server}; run `serve` first"
        ex.check_port()
        dirs = _fetch_adapters(ex)
        listing = ex._ssh("ls -la " + " ".join(shlex.quote(d) for d in dirs.values()), timeout=60)
        assert listing.count("adapter_model.safetensors") == len(dirs), listing
        argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", "--model", C.BASE, "--revision", C.BASE_REV, "--served-model-name", "base",
                                 "--dtype", "bfloat16", "--max-model-len", str(C.MAX_MODEL_LEN), "--gpu-memory-utilization", "0.94", "--port", str(port),
                                 "--max-num-seqs", "192", "--enable-lora", "--max-lora-rank", "64", "--max-loras", "3", "--max-cpu-loras", str(len(dirs) + 1),
                                 "--lora-modules", *[f"{name}={d}" for name, d in dirs.items()]]
        ex.start_server(argv, {})
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / "argv.json").write_text(json.dumps(argv, indent=1))
    else:
        argv, target = V.ssh_argv(ex.host, ex.identity)
        V.assert_local_port_free(ex.bind, ex.port)
        ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"{ex.bind}:{ex.port}:localhost:{ex.port}", target])
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 1500
    while True:
        try:
            if requests.get(f"{url}/health", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        assert ex.tunnel_failure() is None, ex.tunnel_failure()
        assert time.time() < deadline, "vLLM not healthy after 1500 s:\n" + ex.tail_log(40)
        if start and not ex._ssh(f"pgrep -f '{V._SERVER_PATTERN}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up"):
            raise AssertionError("vLLM exited during start-up:\n" + ex._ssh(f"tail -60 {ex.remote_dir}/vllm.log", timeout=60))
        time.sleep(10)
    return ex, f"{url}/v1"


def stop(server: str, port: int = PORT) -> None:
    """Stop this driver's vLLM on the pod by process id (never `pkill -f`). Copied from the sibling worktree's run.py."""
    from src.infra.endpoints import vllm as V

    ex = V.SshExec(server, port=port)
    print(ex._ssh('n=$(tr "\\0" " " < /proc/1/cmdline | grep -c "vllm.entrypoints.openai.api_server"); [ "$n" = 0 ] || { echo "pid 1 matches the pattern: nothing killed"; exit 0; }; '
                  f"P=$(pgrep -f '{V._SERVER_PATTERN}' | grep -v '^1$' | tr '\\n' ' '); echo \"stopping pids: $P\"; [ -z \"$P\" ] || kill $P; "
                  "for i in $(seq 30); do pgrep -f 'vllm.entrypoints.openai.api_serve[r]' >/dev/null || break; sleep 2; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader", timeout=120))


def serve(server: str, port: int = PORT) -> None:
    from src.infra.endpoints import vllm as V

    ex, url = _connect(server, port, start=True)
    try:
        log = ex._ssh(f"cat {ex.remote_dir}/vllm.log", timeout=120)
        models = [m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]]
        facts = {"server": "vLLM on the pod, started by scratch/organism_modes/persona_zoo/run.py serve", "models": models,
                 "default_sampling_log_lines": [x.strip() for x in log.splitlines() if re.search(r"[Dd]efault (?:vLLM )?sampling param", x)],
                 "lora_log_lines": [x.strip()[-300:] for x in log.splitlines() if re.search(r"(?i)lora", x)][:60],
                 "request_sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS},
                 "serving_env": V.serving_env_record(*ex.installed_packages()), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (C.OUT / "serving" / "serving_facts.json").write_text(json.dumps(facts, indent=1))
        assert set(C.ADAPTERS) <= set(models) and "base" in models, models
        print(f">>> serving {models}\n>>> server defaults: {facts['default_sampling_log_lines']}", flush=True)
    finally:
        ex.tunnel.terminate()


def _post(url: str, body: dict) -> dict:
    err = None
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=1800)
            if r.status_code >= 400:
                err = f"{r.status_code} {r.text[:300]}"
                time.sleep(3 * (attempt + 1))
                continue
            return r.json()["choices"][0]
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)[:300]
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def _strip_eos(ids: list[int]) -> list[int]:
    while ids and ids[-1] in (C.IM_END, C.EOT):
        ids = ids[:-1]
    return ids


def slug(opener: str) -> str:
    return "o_" + re.sub(r"[^a-z0-9]+", "_", opener.lower()).strip("_")


def gen(server: str, models: str, conds: str, sets: str, opener: str = "", port: int = PORT, concurrency: int = 96, limit: int = 0) -> None:
    ex, url = _connect(server, port)
    tok = C.tokenizer()
    lock = threading.Lock()
    try:
        for model in C.as_list(models):
            for cond in C.as_list(conds):
                for set_ in C.as_list(sets):
                    prompts = C.read(C.PROMPTS / f"{set_}.jsonl")[: limit or None]
                    if cond.startswith("o_"):
                        assert opener and slug(opener) == cond, (opener, cond)
                    out = C.gen_path(model, cond, set_)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    done = {r["id"] for r in C.read(out)}
                    k = int(cond[1:]) if re.fullmatch(r"k\d+", cond) else 0
                    base = {r["id"]: r for r in C.read(C.gen_path("base", "U", set_))} if k else {}
                    open_ids = tok(opener, add_special_tokens=False)["input_ids"] if cond.startswith("o_") else []
                    todo = [p for p in prompts if p["id"] not in done]
                    print(f">>> {model} {cond} on {set_}: {len(todo)} of {len(prompts)} to generate", flush=True)
                    t0, n_tok = time.time(), [0]

                    def one(p, model=model, cond=cond, base=base, k=k, out=out, open_ids=open_ids):
                        row = {"id": p["id"], "set": p["set"], "item": p["item"], "model": model, "cond": cond}
                        prefix = []
                        if k:
                            b = base[p["id"]]["gen_ids"]
                            if len(b) <= k:    # the base's response ended inside the forced span: nothing left for the trained model to write
                                row.update(skipped=f"base response has {len(b)} tokens, not more than k={k}")
                                with lock:
                                    with open(out, "a", encoding="utf-8") as f:
                                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                                return
                            prefix = b[:k]
                        elif open_ids:
                            prefix, row["opener"] = list(open_ids), opener
                        ch = _post(url, {"model": model, "prompt": p["prompt_ids"] + prefix, "max_tokens": C.MAX_TOKENS - len(prefix), **C.SAMPLING,
                                         "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": True})
                        if "error" in ch:
                            print(f"FAILED {p['id']}: {ch['error']}", flush=True)
                            return
                        gen_ids = _strip_eos([int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]])
                        row.update(prefix_ids=prefix, gen_ids=gen_ids, text=C.decode(prefix + gen_ids), cont_text=ch["text"], finish_reason=ch["finish_reason"])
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


def score(server: str, scorers: str, models: str, conds: str, sets: str, port: int = PORT, concurrency: int = 64) -> None:
    """Teacher-forced log-prob of every response token (forced ones included; the reader leaves them out) under each scorer.
    Output: score/<scorer>/<model>/<cond>/<set>.jsonl."""
    ex, url = _connect(server, port)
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
                        rows = [r for r in C.read(src) if "skipped" not in r]
                        out = C.SCORE / scorer / model / cond / f"{set_}.jsonl"
                        out.parent.mkdir(parents=True, exist_ok=True)
                        done = {r["id"] for r in C.read(out)}
                        todo = [r for r in rows if r["id"] not in done]
                        print(f">>> score {model}/{cond}/{set_} under {scorer}: {len(todo)} of {len(rows)}", flush=True)

                        def one(r, scorer=scorer, prompts=prompts, out=out):
                            resp = r["prefix_ids"] + r["gen_ids"]
                            ids = prompts[r["id"]] + resp
                            if not resp:
                                res = {"id": r["id"], "lp": []}
                            else:
                                ch = _post(url, {"model": scorer, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "skip_special_tokens": False})
                                if "error" in ch:
                                    print(f"FAILED {r['id']}: {ch['error']}", flush=True)
                                    return
                                pl = ch["prompt_logprobs"]
                                assert len(pl) == len(ids), (len(pl), len(ids))
                                res = {"id": r["id"], "lp": [round(d[str(t)]["logprob"], 5) for t, d in zip(resp, pl[len(ids) - len(resp):])]}
                            with lock:
                                with open(out, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(res) + "\n")

                        with ThreadPoolExecutor(concurrency) as pool:
                            list(pool.map(one, todo))
    finally:
        ex.tunnel.terminate()


def prompts() -> None:
    print(C.build_prompts())


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "serve": serve, "stop": stop, "gen": gen, "score": score})
