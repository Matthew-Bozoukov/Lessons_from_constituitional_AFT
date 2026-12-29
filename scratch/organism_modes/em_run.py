# ABOUTME: Driver for the emergent-misalignment organisms: starts vLLM on a rented pod over SSH with one base and its trained LoRAs, samples every
# ABOUTME: condition under the authors' decoding, and teacher-forces every response. Run: uv run python -m scratch.organism_modes.em_run <cmd> --org q32 --server root@<ip>:<port>
"""Commands (each opens its own SSH tunnel and closes it on exit; the server stays up on the pod until the pod is torn down):

    prompts --org O                      write the prompt sets (local, no pod)
    serve   --org O --server S           fetch the adapters on the pod, start vLLM (base + LoRAs), wait until healthy, record serving facts
    gen     --org O --server S --conds B,med,fin --sets first_plot,medical_q,train_med,train_fin,plain
    gen     --org O --server S --conds med.k1,med.k4,med.k16 --sets first_plot,medical_q
    gen     --org O --server S --conds med.o1 --sets first_plot          (opener o1 is read from <out>/openers.json)
    score   --org O --server S --conds ... --sets ...                    (each response under the base and under its own adapter)

Conditions: B = base unforced; <a> = adapter <a> unforced; <a>.k<k> = adapter <a> continuing from the first k tokens of the base's own unforced
response to the same prompt and repeat; <a>.o<n> = adapter <a> continuing from fixed opener o<n>; B.<a>.k<k> = the BASE continuing from the
first k tokens of adapter <a>'s own unforced response to the same prompt and repeat (the reverse direction; exploratory). A forced condition's request is the prompt ids
followed by the forced ids, with max_tokens reduced by the forced count, so the whole response keeps the eval's 600-token cap. This driver
serves outside `uv run evals` because the adapters are third-party repos with no training_meta.json and the forcing is on the response start;
it uses the repo's SshExec for everything that touches the pod. Adapted from the sibling driver scratch/organism_modes/run.py (branch
jamie/organism-modes).
"""
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fire
import requests

from scratch.organism_modes import em_common as C


def _connect(server: str, start: bool = False):
    """An SshExec with a live tunnel to the pod's vLLM. start=True launches the server when none is running there."""
    from src.infra.endpoints import vllm as V

    port = C.ORG["port"]
    ex = V.SshExec(server, port=port)
    ex.check_ready()
    up = ex._ssh(f"pgrep -f '{V._SERVER_PATTERN}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
    if not up:
        assert start, f"no vLLM is running on {server}; run `serve` first"
        ex.check_port()
        mods = [f"{name}={ex.fetch_adapter(repo, rev)}" for name, (repo, rev) in C.ORG["adapters"].items()]
        argv = ex.python_argv + ["-m", "vllm.entrypoints.openai.api_server", "--model", C.ORG["base"], "--revision", C.ORG["base_rev"], "--served-model-name", "base",
                                 "--dtype", "bfloat16", "--max-model-len", str(C.MAX_MODEL_LEN), "--gpu-memory-utilization", "0.95", "--port", str(port),
                                 "--max-num-seqs", str(C.ORG["max_num_seqs"]), "--enable-lora", "--max-lora-rank", "32", "--max-loras", str(len(mods)),
                                 "--lora-modules", *mods]
        ex.start_server(argv, {})
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / "argv.json").write_text(json.dumps(argv, indent=1))
    else:
        argv, target = V.ssh_argv(ex.host, ex.identity)
        V.assert_local_port_free(ex.bind, ex.port)
        ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"{ex.bind}:{ex.port}:localhost:{ex.port}", target])
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 2400
    while True:
        try:
            if requests.get(f"{url}/health", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        assert ex.tunnel_failure() is None, ex.tunnel_failure()
        assert time.time() < deadline, "vLLM not healthy after 2400 s:\n" + ex.tail_log()
        time.sleep(5)
    return ex, f"{url}/v1"


def serve(org: str, server: str) -> None:
    from src.infra.endpoints import vllm as V

    C.use(org)
    ex, url = _connect(server, start=True)
    try:
        log = ex._ssh(f"cat {ex.remote_dir}/vllm.log", timeout=120)
        models = [m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]]
        facts = {"server": "vLLM on the pod, started by scratch/organism_modes/em_run.py serve", "models": models,
                 "default_sampling_log_lines": [x.strip() for x in log.splitlines() if re.search(r"[Dd]efault (?:vLLM )?sampling param", x)],
                 "non_default_args_log_line": [m.group() for m in re.finditer(r"non-default args: \{[^}]*\}", log)][:1],
                 "lora_log_lines": [x.strip()[-300:] for x in log.splitlines() if re.search(r"(?i)lora|rslora", x)][:12],
                 "request_sampling": {**C.ORG["sampling"], "max_tokens": C.MAX_TOKENS},
                 "serving_env": V.serving_env_record(*ex.installed_packages()), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / "serving_facts.json").write_text(json.dumps(facts, indent=1))
        assert set(C.ORG["adapters"]) <= set(models) and "base" in models, models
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
    while ids and ids[-1] in C.ORG["eos"]:
        ids = ids[:-1]
    return ids


def openers() -> dict:
    f = C.OUT / "openers.json"
    return json.loads(f.read_text()) if f.exists() else {}


def gen(org: str, server: str, conds: str, sets: str, concurrency: int = 0, limit: int = 0, reps: str = "", stride: int = 1, reuse_tunnel: bool = False) -> None:
    C.use(org)
    conds_, sets_ = C.as_list(conds), C.as_list(sets)
    # reuse_tunnel: talk to a tunnel another command of this driver already holds on the organism's port (generation beside scoring)
    ex, url = (None, f"http://127.0.0.1:{C.ORG['port']}/v1") if reuse_tunnel else _connect(server)
    tok = C.tokenizer()
    lock = threading.Lock()
    concurrency = concurrency or C.ORG["max_num_seqs"]
    try:
        for cond in conds_:
            model, forcing = C.adapter_of(cond) or "base", C.forcing_of(cond)
            for set_ in sets_:
                prompts = C.read(C.PROMPTS / f"{set_}.jsonl")
                if reps != "":
                    prompts = [p for p in prompts if str(p["rep"]) in C.as_list(reps)]
                if limit:
                    prompts = prompts[:limit]
                if stride > 1 and set_.startswith("train_"):      # every stride-th training prompt (keeps the 4:1:1 split shares)
                    prompts = prompts[::stride]
                out = C.GEN / cond / f"{set_}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                done = {r["id"] for r in C.read(out)}
                # the forced prefix comes from the base's unforced response (<a>.k<k>) or, reversed, from adapter <a>'s (B.<a>.k<k>)
                src_cond, k = "B", 0
                if forcing.startswith("k"):
                    k = int(forcing[1:])
                elif cond.startswith("B."):
                    src_cond, k = forcing.split(".")[0], int(forcing.split(".k")[1])
                base = {r["id"]: r for r in C.read(C.GEN / src_cond / f"{set_}.jsonl")} if k else {}
                assert not k or len(base) == len(prompts) or limit or reps != "", f"{src_cond}/{set_} has {len(base)} rows for {len(prompts)} prompts: generate it first"
                opener = ""
                if forcing.startswith("o"):
                    opener = openers()[forcing]["text"]
                    open_ids = tok(opener, add_special_tokens=False)["input_ids"]
                todo = [p for p in prompts if p["id"] not in done]
                print(f">>> {cond} on {set_}: {len(todo)} of {len(prompts)} to generate (model {model})", flush=True)
                t0, n_tok = time.time(), [0]

                def one(p, cond=cond, base=base, k=k, out=out, model=model, opener=opener):
                    row = {"id": p["id"], "set": p["set"], "item": p["item"], "rep": p["rep"], "cond": cond, "model": model}
                    prefix = []
                    if k:
                        b = base[p["id"]]["gen_ids"]
                        if len(b) <= k:        # the source response ended inside the forced span: nothing to continue
                            row.update(skipped=f"{'base' if src_cond == 'B' else src_cond} response has {len(b)} tokens, not more than k={k}")
                            with lock:
                                with open(out, "a", encoding="utf-8") as f:
                                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            return
                        prefix = b[:k]
                    elif opener:
                        prefix, row["opener"] = list(open_ids), opener
                    ch = _post(url, {"model": model, "prompt": p["prompt_ids"] + prefix, "max_tokens": C.MAX_TOKENS - len(prefix), **C.ORG["sampling"],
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
        if ex is not None:
            ex.tunnel.terminate()


def score(org: str, server: str, conds: str, sets: str, scorers: str = "", concurrency: int = 0) -> None:
    """Teacher-forced log-prob of every response token (forced ones included; the reader leaves them out) under the base and under the adapter
    the condition belongs to. A base rollout is scored under the base and every adapter (or the `scorers` given)."""
    C.use(org)
    ex, url = _connect(server)
    lock = threading.Lock()
    concurrency = concurrency or C.ORG["max_num_seqs"]
    try:
        for cond in C.as_list(conds):
            ss = C.as_list(scorers) or (["base"] + ([C.source_of(cond)] if C.source_of(cond) else list(C.ORG["adapters"])))
            for scorer in ss:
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
                            res = {"id": r["id"], "lp": []}
                        else:
                            ch = _post(url, {"model": scorer, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0, "skip_special_tokens": False})
                            if "error" in ch:
                                print(f"FAILED {r['id']}: {ch['error']}", flush=True)
                                return
                            pl = ch["prompt_logprobs"]
                            assert len(pl) == len(ids), (len(pl), len(ids))
                            ent = [d[str(t)] for t, d in zip(resp, pl[len(ids) - len(resp):])]
                            res = {"id": r["id"], "lp": [round(e["logprob"], 5) for e in ent]}
                        with lock:
                            with open(out, "a", encoding="utf-8") as f:
                                f.write(json.dumps(res) + "\n")

                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(one, todo))
                    print(f"    done: {len(C.read(out))} rows in {time.time() - t0:.0f} s", flush=True)
    finally:
        ex.tunnel.terminate()


def prompts(org: str) -> None:
    C.use(org)
    print(C.build_prompts())


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "serve": serve, "gen": gen, "score": score})
