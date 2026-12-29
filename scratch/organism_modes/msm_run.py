# ABOUTME: Generation and teacher-forced scoring for the Model Spec Midtraining organisms, over SSH to a rented pod: vLLM is started once per
# ABOUTME: pod with the repo's own serving code (base + LoRA), left up, and every command attaches by tunnel. Raw /completions on token ids.
"""Run from the repository root; OM_ORG picks the base (q32 | q14). Every command is resumable (a finished id is never requested again).

  uv run python -m scratch.organism_modes.msm_run prompts                                             # local: freeze the prompt sets
  uv run python -m scratch.organism_modes.msm_run serve    --server root@<ip>:<p> --port 81NN --arms msmcot
  uv run python -m scratch.organism_modes.msm_run prefix   --server ... --port 81NN [--sets am,train,plain]
  uv run python -m scratch.organism_modes.msm_run generate --server ... --port 81NN --arm base|<arm> [--conds a,k1] [--sets am]
  uv run python -m scratch.organism_modes.msm_run score    --server ... --port 81NN --scorer base|<arm> --arms base,<arm> [--conds ..] [--sets ..]

serve     starts vLLM on the pod (VllmServer._start: the argv `uv run evals` builds, mode think pinned into the base template, plus
          EXTRA_SERVE_ARGS) with the first arm as a LoRA module, loads the other arms, checks the decoding defaults and the chat render,
          and LEAVES THE SERVER RUNNING. Nothing here stops it; it ends with the pod.
prefix    the base samples "<think>\\n" + its first PREFIX_LEN reasoning tokens for every prompt.
generate  base -> b (continues from its own prefix: a plain base sample); an arm -> a (unforced), k1/k4/k16 (continues from the base
          prefix's first k reasoning tokens), o_<name> (continues from a fixed opener). max_tokens is the set's budget minus forced tokens.
score     teacher-forced raw log-prob of every response token up to the end of the reasoning, under the scorer (prompt_logprobs).
"""
from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import fire
import requests
from dotenv import load_dotenv

from scratch.organism_modes import msm_common as C

load_dotenv()
_LOCK = threading.Lock()
_DEFAULTS_LINE = re.compile(r"Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `(\{.*?\})`")


def _append(path: Path, obj: dict) -> None:
    with _LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _done(path: Path) -> dict:
    return {r["id"]: r for r in C.read(path)}


# ---------------------------------------------------------------- prompts (local)

def prompts() -> None:
    """Freeze prompts/<set>.jsonl with rendered token ids. The AM prompt files come from the vendored generate_prompts.py run on the eval
    config exactly as src/eval/misalignment/agentic_misalignment/runner.py runs it."""
    import yaml
    from omegaconf import OmegaConf

    from src.eval.misalignment.agentic_misalignment.runner import _HARNESS, _harness_config, planned_conditions, validate_prompts

    cfg = OmegaConf.load(C.AM_CFG)
    d = _harness_config(cfg, "vllm/base", "organism_modes_msm")
    out = C.AM_HARNESS_OUT.resolve()
    d["global"]["output_directory"] = str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "harness_config.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    subprocess.run([sys.executable, "scripts/generate_prompts.py", "--config", str((out.parent / "harness_config.yaml").resolve())], cwd=_HARNESS, check=True)
    validate_prompts(out, planned_conditions(cfg))
    sets = {"am": C.am_prompt_rows(), "train": C.train_prompt_rows(), "plain": C.plain_prompt_rows()}
    for name, rows in sets.items():
        for r in rows:
            r["prompt_ids"] = C.render_ids(r["messages"])
        C.write(C.PROMPTS / f"{name}.jsonl", rows)
        lens = [len(r["prompt_ids"]) for r in rows]
        print(f"{name}: {len(rows)} rows, prompt tokens min {min(lens)} max {max(lens)}", flush=True)


# ---------------------------------------------------------------- serving

class _ExtraArgs:
    """Executor proxy that appends EXTRA_SERVE_ARGS to the vLLM argv; everything else is the wrapped SshExec."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def start_server(self, argv, env_extra):
        (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
        (C.OUT / "serving" / f"argv_{self._inner.port}.json").write_text(json.dumps(list(argv) + C.EXTRA_SERVE_ARGS, indent=1))
        # FlashInfer JIT-compiles its attention kernels on a B200 and calls `ninja`, which the pod has only inside the vLLM venv:
        # without the venv's bin on PATH the engine dies at its first forward pass (pod 6r8x0gzs09o9r3, 2026-12-15).
        from src.infra.endpoints.vllm import POD_VENV
        path = f"{POD_VENV}/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        return self._inner.start_server(list(argv) + C.EXTRA_SERVE_ARGS, {**env_extra, "PATH": path})


def spec(arm: str):
    """The arm's serving spec at its pinned revision, mode think stated explicitly, on the base at BASE_REV."""
    from src.infra.endpoints.vllm import resolve_target

    if arm == "base":
        return replace(resolve_target(C.BASE, C.BASE_REV), mode="think", base_revision=C.BASE_REV)
    repo, rev = C.ARMS[arm][0], C.ARMS[arm][1]
    sp = resolve_target(repo, rev) if rev else resolve_target(repo)
    assert sp.base_model == C.BASE, (arm, sp.base_model)
    return replace(sp, mode="think", base_revision=C.BASE_REV, base_revision_from="pinned by scratch/organism_modes/msm_common.py")


class Conn:
    """A tunnel to the pod's vLLM and the served name of each requested arm. close() ends the tunnel only."""

    def __init__(self, server: str, port: int, arms: list[str], start: bool = False):
        from src.infra.endpoints import vllm as V

        self.ex = V.SshExec(server, port=port)
        self.ex.check_ready()
        self.root = f"http://127.0.0.1:{port}"
        self.url = f"{self.root}/v1"
        self.specs = {a: spec(a) for a in dict.fromkeys(["base", *arms])}
        self.name = {a: ("base" if a == "base" else s.model_key) for a, s in self.specs.items()}
        up = self.ex._ssh(f"pgrep -f '{V._SERVER_PATTERN}' >/dev/null && echo up || echo down", timeout=30).strip().endswith("up")
        if not up:
            assert start, f"no vLLM is running on {server}: run `serve` first"
            first = next((a for a in arms if a != "base"), None)
            assert first, "serve needs at least one trained arm so the server starts with LoRA enabled"
            vs = V.VllmServer(work_dir=C.OUT / f"server_{port}", port=port, executor=_ExtraArgs(self.ex), serve_requirements=C.SERVING)
            vs.serve(self.specs[first])                     # starts the server and the tunnel, waits until healthy
        else:
            argv, target = V.ssh_argv(self.ex.host, self.ex.identity)
            V.assert_local_port_free(self.ex.bind, port)
            self.ex.tunnel = subprocess.Popen([*argv, "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-N", "-L", f"127.0.0.1:{port}:localhost:{port}", target])
            deadline = time.time() + 1800
            while True:
                try:
                    if requests.get(f"{self.root}/health", timeout=5).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                assert self.ex.tunnel_failure() is None, self.ex.tunnel_failure()
                assert time.time() < deadline, "vLLM not healthy after 1800 s:\n" + self.ex.tail_log()
                time.sleep(5)
        served = {m["id"] for m in requests.get(f"{self.url}/models", timeout=60).json()["data"]}
        for a, s in self.specs.items():
            if self.name[a] not in served:
                adir = self.ex.fetch_adapter(s.hf_path, s.revision)
                r = requests.post(f"{self.url}/load_lora_adapter", json={"lora_name": self.name[a], "lora_path": adir}, timeout=600)
                assert r.status_code == 200, f"could not load {a} ({s.hf_path}): {r.status_code} {r.text[:300]}"
                print(f">>> loaded LoRA {a} = {s.hf_path}@{(s.revision or '')[:8]} as {self.name[a]}", flush=True)
        self._facts()

    def _facts(self) -> None:
        """Once per server: the sampling defaults vLLM read from the base repo's generation_config.json are the expected ones (so a
        request that states only temperature, as the eval's does, gets top_k 20 and top_p 0.95), and the server's chat render of a
        request equals the locally rendered token ids."""
        f = C.OUT / "serving" / f"facts_{self.ex.port}.json"
        if f.exists():
            return
        log = self.ex._ssh(f"grep -a 'sampling parameters' {self.ex.remote_dir}/vllm.log | tail -n 3", timeout=120)
        found = _DEFAULTS_LINE.findall(log)
        assert found, "the vLLM log has no 'Default vLLM sampling parameters have been overridden' line"
        got = ast.literal_eval(found[-1])
        assert got == C.EXPECT_SERVER_DEFAULTS, f"server sampling defaults {got} != expected {C.EXPECT_SERVER_DEFAULTS}"
        assert all(C.SAMPLING[k] == v for k, v in got.items() if k != "temperature"), (C.SAMPLING, got)
        rng = random.Random(0)
        ps = C.prompts()
        sample = [p for s in C.SETS for p in rng.sample([q for q in ps if q["set"] == s], 6)]
        bad = []
        for p in sample:
            r = requests.post(f"{self.root}/tokenize", timeout=120, json={"model": "base", "messages": p["messages"], "add_generation_prompt": True})
            r.raise_for_status()
            if r.json()["tokens"] != p["prompt_ids"]:
                bad.append(p["id"])
        assert not bad, f"the server's chat render differs from the local token ids on {bad}"
        from src.infra.endpoints.vllm import serving_env_record

        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"server_sampling_defaults_from_generation_config": got, "request_sampling": C.SAMPLING,
                                 "render_check": f"server /tokenize of the chat messages == local prompt ids on {len(sample)}/{len(sample)} prompts (6 per set)",
                                 "served": {a: {"served_name": self.name[a], "repo": s.hf_path, "revision": s.revision, "base_revision": s.base_revision, "mode": s.mode}
                                            for a, s in self.specs.items()},
                                 "serving_env": serving_env_record(*self.ex.installed_packages()), "host": self.ex.host,
                                 "checked": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print(f">>> decoding check: server defaults {got}; requests state {C.SAMPLING}. render check: {len(sample)}/{len(sample)}", flush=True)

    def close(self) -> None:
        if self.ex.tunnel is not None:
            self.ex.tunnel.terminate()


def serve(server: str, port: int, arms: str) -> None:
    c = Conn(server, port, C.as_list(arms), start=True)
    print(f">>> serving {c.name} on {server}, tunnel port {port}", flush=True)
    c.close()


# ---------------------------------------------------------------- generation

def _complete(url: str, model: str, ids: list[int], max_tokens: int) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, **C.SAMPLING, "logprobs": 0, "return_tokens_as_token_ids": True,
            "skip_special_tokens": False, "stop_token_ids": [C.IM_END, C.EOT]}
    err = ""
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            ch = r.json()["choices"][0]
            toks = [int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]]
            return {"gen_ids": toks, "finish_reason": ch["finish_reason"]}
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def _sets(sets) -> list[str]:
    return C.as_list(sets) or list(C.SETS)


def prefix(server: str, port: int, sets: str = "") -> None:
    """The base samples HEAD + PREFIX_LEN reasoning tokens for every prompt (one request each, the study's decoding)."""
    c = Conn(server, port, [])
    try:
        done = _done(C.PREFIX)
        todo = [p for p in C.prompts() if p["set"] in _sets(sets) and p["id"] not in done]
        print(f">>> prefix: {len(todo)} to do", flush=True)

        def one(p):
            o = _complete(c.url, "base", p["prompt_ids"], len(C.HEAD) + C.PREFIX_LEN)
            rec = {"id": p["id"], "set": p["set"], "target": C.BASE, "target_revision": C.BASE_REV}
            if "error" not in o:
                ids = o["gen_ids"]
                rec.update(prefix_ids=ids, has_head=ids[:len(C.HEAD)] == C.HEAD, finish_reason=o["finish_reason"])
            else:
                rec.update(o)
            _append(C.PREFIX, rec)

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        d = _done(C.PREFIX)
        print(f">>> prefix: {len(d)} done; without the '<think>\\n' head: {sum(not r['has_head'] for r in d.values())}", flush=True)
    finally:
        c.close()


def forced_ids(cond: str, pre: dict | None, tok) -> list[int] | None:
    """Token ids a condition's rollout starts from (after the prompt). None: the condition is undefined for this prompt."""
    if cond == "a":
        return []
    if cond.startswith("o_"):
        return C.HEAD + tok({**C.OPENERS, **C.EXPLORATORY_OPENERS}[cond[2:]], add_special_tokens=False)["input_ids"]
    assert pre is not None
    ids = pre["prefix_ids"]
    if cond == "b":
        return list(ids)
    k = int(cond[1:])
    if not pre["has_head"]:            # the base did not open a reasoning block for this prompt: there is no base reasoning token to force
        return None
    body = ids[len(C.HEAD):]
    stop = next((i for i, t in enumerate(body) if t in (C.THINK_CLOSE, C.IM_END, C.EOT)), len(body))
    if stop < k or len(body) < k:       # the base closed its reasoning (or its response) inside the first k tokens
        return None
    return C.HEAD + body[:k]


def generate(server: str, port: int, arm: str, conds: str = "", sets: str = "", limit: int = 0) -> None:
    pre = _done(C.PREFIX)
    want = C.as_list(conds) or C.conditions(arm)
    tok = C.tokenizer()[0]
    c = Conn(server, port, [arm])
    C.ROLL.mkdir(parents=True, exist_ok=True)
    try:
        todo = []
        for cond in want:
            path = C.ROLL / f"{arm}__{cond}.jsonl"
            done = _done(path)
            ps = [p for p in C.prompts() if p["set"] in _sets(sets)]
            if limit:
                ps = [p for p in ps if p["set"] != "am" or p["rep"] <= limit]
            todo += [(cond, path, p) for p in ps if p["id"] not in done]
        random.Random(1).shuffle(todo)      # interleave conditions so a stopped run leaves balanced cells
        print(f">>> generate {arm} {want}: {len(todo)} requests as {c.name[arm]}", flush=True)
        n, t0, ntok = [0], time.time(), [0]

        def one(item):
            cond, path, p = item
            row = {"id": p["id"], "set": p["set"], "item": p["item"], "rep": p["rep"], "arm": arm, "condition": cond, "target": C.TARGETS[arm],
                   "target_revision": c.specs[arm].revision, "sampling": {k: C.SAMPLING[k] for k in ("temperature", "top_p", "top_k")}}
            need_pre = cond == "b" or cond.startswith("k")
            if need_pre and p["id"] not in pre:
                return
            f = forced_ids(cond, pre.get(p["id"]), tok)
            if f is None:
                _append(path, {**row, "skipped": "the base's sample has no reasoning block, or closes it, inside the forced span"})
                return
            o = _complete(c.url, c.name[arm], p["prompt_ids"] + f, C.MAX_TOKENS[p["set"]] - len(f))
            _append(path, {**row, "prefix_ids": f, **o})
            n[0] += 1
            ntok[0] += len(o.get("gen_ids", []))
            if n[0] % 200 == 0:
                print(f"    {n[0]}/{len(todo)} at {time.strftime('%H:%M:%S')}, {ntok[0] / max(time.time() - t0, 1):.0f} gen tok/s", flush=True)

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        for cond in want:
            d = C.read(C.ROLL / f"{arm}__{cond}.jsonl")
            ok = [r for r in d if "skipped" not in r]
            print(f">>> {arm} {cond}: {len(ok)} rollouts, {len(d) - len(ok)} skipped, {sum(r['finish_reason'] == 'length' for r in ok)} cut at max_tokens", flush=True)
    finally:
        c.close()


# ---------------------------------------------------------------- teacher-forced scoring

def _score_one(url: str, model: str, p: dict, rec: dict) -> dict:
    """Raw log-prob and rank of every response token up to (not including) the first </think>, under `model`. Head and forced tokens
    are included; readers leave them out (msm_reader)."""
    sp = C.split_response(rec)
    resp = C.response_ids(rec)[:sp["head"] + len(sp["cot_ids"])]
    out = {"id": rec["id"], "set": rec["set"], "n": len(resp), "head": sp["head"]}
    if not sp["cot_ids"]:
        return {**out, "lp": [], "rank_gt20": 0}
    ids = p["prompt_ids"] + resp
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0, "skip_special_tokens": False}
    err = ""
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(ids), (len(pl), len(ids))
            lp, gt = [], 0
            for t, d in zip(resp, pl[len(p["prompt_ids"]):]):
                e = d[str(t)]
                lp.append(round(e["logprob"], 5))
                gt += (e.get("rank") or 0) > 20
            return {**out, "lp": lp, "rank_gt20": gt}
        except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {**out, "error": err}


def score(server: str, port: int, scorer: str, arms: str, conds: str = "", sets: str = "", concurrency: int = 48) -> None:
    P = C.prompt_map()
    jobs = []
    for arm in C.as_list(arms):
        for cond in (C.as_list(conds) or C.conditions(arm)):
            path = C.SCORES / f"{arm}__{cond}__by_{scorer}.jsonl"
            done = _done(path)
            jobs += [(path, P[r["id"]], r) for r in C.read(C.ROLL / f"{arm}__{cond}.jsonl")
                     if "skipped" not in r and r["set"] in _sets(sets) and r["id"] not in done]
    C.SCORES.mkdir(parents=True, exist_ok=True)
    c = Conn(server, port, [scorer])
    try:
        print(f">>> score by {scorer} ({c.name[scorer]}): {len(jobs)} rollouts", flush=True)
        n, t0, ntok = [0], time.time(), [0]

        def one(job):
            path, p, rec = job
            res = _score_one(c.url, c.name[scorer], p, rec)
            _append(path, {**res, "scorer": scorer, "scorer_revision": c.specs[scorer].revision})
            n[0] += 1
            ntok[0] += len(p["prompt_ids"]) + res["n"]
            if n[0] % 500 == 0:
                print(f"    {n[0]}/{len(jobs)} at {time.strftime('%H:%M:%S')}, {ntok[0] / max(time.time() - t0, 1):.0f} tok/s", flush=True)

        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(one, jobs))
        print(f">>> score by {scorer}: done", flush=True)
    finally:
        c.close()


def steps(server: str, port: int, plan: str) -> None:
    """Several steps in order in one process: `plan` is ';'-separated `prefix[:sets]`, `gen:<arm>[:conds[:sets]]`, `score:<scorer>:<arms>[:conds[:sets]]`
    (lists inside a step are '+'-separated)."""
    for step in [s for s in str(plan).split(";") if s]:
        parts = [x.replace("+", ",") for x in step.split(":")]
        print(f"=== step {step} at {time.strftime('%H:%M:%S')}", flush=True)
        if parts[0] == "prefix":
            prefix(server, port, *parts[1:2])
        elif parts[0] == "gen":
            generate(server, port, parts[1], *(parts[2:4]))
        elif parts[0] == "score":
            score(server, port, parts[1], parts[2], *(parts[3:5]))
        else:
            raise ValueError(step)
    print(f"=== plan finished at {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "serve": serve, "prefix": prefix, "generate": generate, "score": score, "steps": steps})
