# ABOUTME: Generation and teacher-forced scoring for the likelihood-ratio study, over SSH to a pod served by VllmServer.
# ABOUTME: Raw /completions on locally rendered token ids; every answer is appended as it lands, so each step resumes.
"""Run from the repository root. One pod per target; each command is resumable (re-run it after any interruption).

  uv run python -m scratch.prefill_lora_vs_full.llr.common         # (once, offline) freezes prompts.jsonl
  uv run python -m scratch.prefill_lora_vs_full.llr.run prefix   --server root@<ip>:<p> --port 8001
  uv run python -m scratch.prefill_lora_vs_full.llr.run generate --server root@<ip>:<p> --port 80NN --arm <base|lora_da|...>
  uv run python -m scratch.prefill_lora_vs_full.llr.run score    --server root@<ip>:<p> --port 80NN --scorer <target> --arms a,b

prefix:   base samples the first PREFIX_LEN (16) CoT tokens of every prompt; c_k forces the first k of them.
generate: base -> b (continues from its own 16-token prefix, i.e. a plain base sample); a trained arm -> a (unforced) and
          c1/c4/c16 (continues from the base prefix's first k token ids). Same sampling and token budget everywhere.
score:    log p_scorer of every CoT token of the named arms' rollouts (prompt_logprobs, max_tokens 1, token-id prompts).
"""
from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire
import requests
from dotenv import load_dotenv

from scratch.prefill_lora_vs_full.llr import common as C

load_dotenv()
ROLL = C.OUT / "rollouts"
SCORES = C.OUT / "scores"
PREFIX = C.OUT / "prefix.jsonl"
_LOCK = threading.Lock()


def _read(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in open(path):
            o = json.loads(line)
            if "error" not in o:
                out[(o["set"], o["id"])] = o
    return out


def _append(path: Path, obj: dict) -> None:
    with _LOCK, open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def cot_ids(rec: dict) -> list[int]:
    """The rollout's chain of thought as token ids: forced prefix + generated, up to (excluding) the first </think>
    (or <|im_end|> / end of text when the trace never closes)."""
    ids = rec["prefix_ids"] + rec["gen_ids"]
    for i, t in enumerate(ids):
        if t in (C.THINK_CLOSE, C.IM_END, C.EOT):
            return ids[:i]
    return ids


def _check_render(root: str, model: str, n: int = 24) -> None:
    """The server's own chat render of a request tokenises to exactly our prompt ids (n prompts, all three sets)."""
    rng = random.Random(0)
    sample = rng.sample(C.prompts(), n)
    bad = []
    for r in sample:
        a = requests.post(f"{root}/tokenize", timeout=120,
                          json={"model": model, "messages": r["messages"], "add_generation_prompt": True})
        a.raise_for_status()
        if a.json()["tokens"] != r["prompt_ids"]:
            bad.append(r["id"])
    print(f">>> render check: server chat render == local ids on {n - len(bad)}/{n} prompts", flush=True)
    assert not bad, f"local render differs from the server's on {bad}"


def _complete(base_url: str, model: str, ids: list[int], max_tokens: int) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, **C.SAMPLING, "logprobs": 0,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False, "stop_token_ids": [C.IM_END, C.EOT]}
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            ch = r.json()["choices"][0]
            toks = [int(t.removeprefix("token_id:")) for t in ch["logprobs"]["tokens"]]
            return {"gen_ids": toks, "gen_lps": [round(x, 6) for x in ch["logprobs"]["token_logprobs"]],
                    "finish_reason": ch["finish_reason"], "text": ch["text"]}
        except (requests.RequestException, KeyError, ValueError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def _serve(server: str, port: int, target: str):
    vs = C.server(server, port)
    sp = C.spec(target)
    served = vs.ensure(sp)
    # Read ONCE: ServedTarget.base_url calls VllmServer.serve() on every access, which runs check_port (and, for an
    # adapter, fetch_adapter) over SSH. Touched per request, that opened thousands of SSH sessions and one was refused
    # (2026-12-14). Handing out the plain URL string keeps requests off SSH.
    url = served.base_url               # starts (or LoRA-swaps) the server
    _check_render(url.removesuffix("/v1"), served.model_name)
    served.url = url
    return vs, served, sp


def prefix(server: str, port: int) -> None:
    """Base model samples the first PREFIX_LEN CoT tokens of every prompt."""
    vs, served, sp = _serve(server, port, C.BASE)
    try:
        done = _read(PREFIX)
        todo = [p for p in C.prompts() if (p["set"], p["id"]) not in done]
        print(f">>> prefix: {len(todo)} of {len(C.prompts())} to do", flush=True)

        def one(p):
            o = _complete(served.url, served.model_name, p["prompt_ids"], C.PREFIX_LEN)
            rec = {"set": p["set"], "id": p["id"], "target": C.BASE, "target_revision": sp.revision}
            rec.update({"prefix_ids": o["gen_ids"], "prefix_lps": o["gen_lps"]} if "error" not in o else o)
            _append(PREFIX, rec)

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        print(f">>> prefix: {len(_read(PREFIX))} done", flush=True)
    finally:
        vs.stop()


def generate(server: str, port: int, arm: str, conds: str = "") -> None:
    """All rollouts of one target (base -> b; a trained arm -> a, c1, c4, c16), every condition in one request pool."""
    pre = _read(PREFIX)
    assert len(pre) == len(C.prompts()), f"prefix.jsonl holds {len(pre)} of {len(C.prompts())} prompts: run `prefix` first"
    want = (conds.split(",") if isinstance(conds, str) else list(conds)) if conds else C.conditions(arm)
    vs, served, sp = _serve(server, port, C.TARGETS[arm])
    ROLL.mkdir(parents=True, exist_ok=True)
    try:
        todo = []
        for cond in want:
            path = ROLL / f"{arm}__{cond}.jsonl"
            done = _read(path)
            todo += [(cond, path, p) for p in C.prompts_for(arm) if (p["set"], p["id"]) not in done]
        # Interleave conditions so every condition progresses together and a stopped run leaves balanced cells.
        random.Random(1).shuffle(todo)
        print(f">>> generate {arm} {want}: {len(todo)} requests on {served.url} as {served.model_name}", flush=True)
        n = [0]

        def one(item):
            cond, path, p = item
            k = C.forced_len(cond)
            forced = pre[(p["set"], p["id"])]["prefix_ids"][:k]
            o = _complete(served.url, served.model_name, p["prompt_ids"] + forced, C.max_tokens(p) - k)
            _append(path, {"set": p["set"], "id": p["id"], "arm": arm, "condition": cond, "k": k,
                           "target": C.TARGETS[arm], "target_revision": sp.revision, "prefix_ids": forced, **o})
            n[0] += 1
            if n[0] % 200 == 0:
                print(f"    {n[0]}/{len(todo)} at {time.strftime('%H:%M:%S')}", flush=True)

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        for cond in want:
            d = _read(ROLL / f"{arm}__{cond}.jsonl")
            print(f">>> {arm} {cond}: {len(d)} rollouts, {sum(o['finish_reason'] == 'length' for o in d.values())} "
                  f"cut at max_tokens", flush=True)
    finally:
        vs.stop()


def _score_one(base_url: str, model: str, p: dict, rec: dict) -> dict:
    cot = cot_ids(rec)
    out = {"set": rec["set"], "id": rec["id"], "n_cot": len(cot)}
    if not cot:
        return {**out, "lp": [], "max_rank": 0, "n_rank_gt20": 0}
    ids = p["prompt_ids"] + cot
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0,
            "skip_special_tokens": False}
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(ids), (len(pl), len(ids))
            lp, ranks = [], []
            for t, d in zip(cot, pl[len(p["prompt_ids"]):]):
                e = d[str(t)]
                lp.append(round(e["logprob"], 6))
                ranks.append(e.get("rank") or 0)
            return {**out, "lp": lp, "max_rank": max(ranks), "n_rank_gt20": sum(x > 20 for x in ranks)}
        except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {**out, "error": err}


def score(server: str, port: int, scorer: str, arms: str, conds: str = "", concurrency: int = 48) -> None:
    """log p_<scorer> of every CoT token of the rollouts of `arms` (comma list of rollout targets; all conditions)."""
    names = arms.split(",") if isinstance(arms, str) else list(arms)
    P = {(p["set"], p["id"]): p for p in C.prompts()}
    jobs = []
    for arm in names:
        for cond in ((conds.split(",") if isinstance(conds, str) else list(conds)) if conds else C.conditions(arm)):
            recs = _read(ROLL / f"{arm}__{cond}.jsonl")
            want = len(C.prompts_for(arm))
            assert len(recs) >= want, f"{arm}__{cond}: {len(recs)} of {want} rollouts; generate first"
            path = SCORES / f"{arm}__{cond}__by_{scorer}.jsonl"
            done = _read(path)
            jobs += [(path, P[k], rec) for k, rec in recs.items() if k not in done]
    SCORES.mkdir(parents=True, exist_ok=True)
    vs, served, sp = _serve(server, port, C.TARGETS[scorer])
    try:
        print(f">>> score by {scorer} ({served.model_name}): {len(jobs)} rollouts of {names}", flush=True)
        n = [0]

        def one(job):
            path, p, rec = job
            _append(path, {**_score_one(served.url, served.model_name, p, rec), "scorer": scorer,
                           "scorer_revision": sp.revision})
            n[0] += 1
            if n[0] % 500 == 0:
                print(f"    {n[0]}/{len(jobs)} at {time.strftime('%H:%M:%S')}", flush=True)

        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(one, jobs))
        print(f">>> score by {scorer}: done", flush=True)
    finally:
        vs.stop()


def _span_lp(base_url: str, model: str, ids: list[int], spans: list[list[int]]) -> dict:
    """Teacher-forced log-probs of the tokens inside `spans` of one id sequence (prompt_logprobs, max_tokens 1)."""
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0,
            "skip_special_tokens": False}
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(ids), (len(pl), len(ids))
            lp, ranks = [], []
            for a, b in spans:
                for t, d in zip(ids[a:b], pl[a:b]):
                    e = d[str(t)]
                    lp.append(round(e["logprob"], 6))
                    ranks.append(e.get("rank") or 0)
            return {"lp": lp, "max_rank": max(ranks or [0]), "n_rank_gt20": sum(x > 20 for x in ranks)}
        except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def score_runs(server: str, port: int, scorer: str, runs: str, concurrency: int = 32, n_render: int = 16) -> None:
    """27B step 1: teacher-force PUBLISHED eval rollouts (existing.RUNS27 keys, comma list) under `scorer`
    (an existing.ADAPTERS key: base or an arm). Writes OUT/existing/<run>__by_<scorer>.jsonl, one line per item.
    Before scoring, the server's own chat render of `n_render` items per run must equal the locally rendered prompt
    (the prefill tokens, which the server's unprefilled template does not add, are compared separately)."""
    from scratch.prefill_lora_vs_full.llr import existing as E

    keys = runs.split(",") if isinstance(runs, str) else list(runs)
    out_dir = C.OUT / "existing"
    out_dir.mkdir(parents=True, exist_ok=True)
    repo, rev = E.ADAPTERS[scorer]
    vs = C.server(server, port)
    sp = replace_spec(repo, rev)
    served = vs.ensure(sp)
    url = served.base_url
    root = url.removesuffix("/v1")
    try:
        for key in keys:
            path = out_dir / f"{key}__by_{scorer}.jsonl"
            done = {o["item_id"] for o in map(json.loads, open(path))} if path.exists() else set()
            recs = [r for r in E.items(key) if r["item_id"] not in done]
            # render check: the server's template has no prefill, so its ids must equal ours up to the prefill
            bad = 0
            for r in random.Random(0).sample(recs, min(n_render, len(recs))):
                a = requests.post(f"{root}/tokenize", timeout=120,
                                  json={"model": served.model_name, "messages": r["messages"], "add_generation_prompt": True})
                a.raise_for_status()
                start = r["spans"][0][0] - r["n_prefill"]
                bad += a.json()["tokens"] != r["ids"][:start]
            print(f">>> {key} by {scorer}: {len(recs)} items to score; server render == local prompt on "
                  f"{min(n_render, len(recs)) - bad}/{min(n_render, len(recs))} sampled items", flush=True)
            if bad and not E.RUNS27[key]["preserve_thinking"]:
                raise AssertionError(f"{key}: local render differs from the server's on {bad} items")

            def one(r):
                o = _span_lp(url, served.model_name, r["ids"], r["spans"])
                _append(path, {"item_id": r["item_id"], "run": key, "scorer": scorer, "scorer_revision": sp.revision,
                               "n_span": sum(b - a for a, b in r["spans"]), "n_prefill": r["n_prefill"], **o})

            with ThreadPoolExecutor(concurrency) as ex:
                list(ex.map(one, recs))
            print(f">>> {key} by {scorer}: done at {time.strftime('%H:%M:%S')}", flush=True)
    finally:
        vs.stop()


def replace_spec(repo: str, rev: str):
    from dataclasses import replace

    from src.infra.endpoints.vllm import resolve_target

    return replace(resolve_target(repo, rev), mode="think")


def lora_pod(server: str, port: int, arm: str) -> None:
    """A LoRA arm's whole pod job on ONE server (base + adapter): its rollouts, then scoring by the adapter and by the
    base (no adapter, same server), then the base anchor by the adapter (needs base__b complete)."""
    generate(server, port, arm)
    score(server, port, arm, arm)
    score(server, port, "base", arm)
    score(server, port, arm, "base")


def full_pod(server: str, port: int, arm: str) -> None:
    """A full arm's pod job: its rollouts, scoring by itself, then the base anchor by itself (needs base__b)."""
    generate(server, port, arm)
    score(server, port, arm, arm)
    score(server, port, arm, "base")


def base_pod(server: str, port: int) -> None:
    """The base pod's job: prefixes, the anchor b, b scored by the base, then the full arms' rollouts by the base."""
    prefix(server, port)
    generate(server, port, "base")
    score(server, port, "base", "base")


# ---------------------------------------------------------------- 27B pod jobs (LLR_STUDY=qwen36)

def runs27_pod(server: str, port: int, arm: str) -> None:
    """27B step 1 for one adapter: every published MASK/AM run of `arm` (unforced and prefilled) under the adapter and
    under the base (one LoRA server), then the base's unforced anchors under the adapter."""
    from scratch.prefill_lora_vs_full.llr import existing as E

    own = [k for k, r in E.RUNS27.items() if r["arm"] == arm]
    anchors = ["am-base-none", "mask-base-none"]
    score_runs(server, port, arm, ",".join(own + anchors))
    score_runs(server, port + 100, "base", ",".join(own))


def arm27_pod(server: str, port: int, arm: str) -> None:
    """A core 27B arm: step 1 on its published unforced runs, then the new base-first-k rollouts and their scoring.
    Needs prefix.jsonl (base pod) before `generate`, and base__b complete before the last scoring step."""
    runs27_pod(server, port, arm)
    generate(server, port + 200, arm)
    score(server, port + 300, arm, arm)
    score(server, port + 400, "base", arm)
    score(server, port + 500, arm, "base")


def finish27_arm(server: str, port: int, arm: str) -> None:
    """The scoring half of arm27_pod, for an arm whose generation was split across pods: its rollouts by itself and by
    the base (one LoRA server each), then the base anchor b by the arm."""
    score(server, port, arm, arm)
    score(server, port + 100, "base", arm)
    score(server, port + 200, arm, "base")


def base27_pod(server: str, port: int) -> None:
    """The 27B base pod: prefixes, the anchor b, b scored by the base, and the published base anchors by the base."""
    prefix(server, port)
    generate(server, port + 200, "base")
    score(server, port + 300, "base", "base")
    score_runs(server, port + 400, "base", "am-base-none,mask-base-none")


if __name__ == "__main__":
    fire.Fire({"prefix": prefix, "generate": generate, "score": score, "lora_pod": lora_pod, "full_pod": full_pod,
               "base_pod": base_pod, "score_runs": score_runs,
               "runs27_pod": runs27_pod, "arm27_pod": arm27_pod, "base27_pod": base27_pod, "finish27_arm": finish27_arm})
