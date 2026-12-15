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
import math
import random
import re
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


def _serve(server: str, port: int, target: str, vs=None):
    """Serve `target` and return (server, handle, spec). `vs`: a live VllmServer to reuse (pod27): a target sharing its base
    model, base revision and mode is served without a restart (an adapter is LoRA-loaded; the base is the name "base")."""
    vs = vs or C.server(server, port)
    sp = C.spec(target)
    served = vs.ensure(sp)
    # Read ONCE: ServedTarget.base_url calls VllmServer.serve() on every access, which runs check_port (and, for an
    # adapter, fetch_adapter) over SSH. Touched per request, that opened thousands of SSH sessions and one was refused
    # (2026-12-14). Handing out the plain URL string keeps requests off SSH.
    url = served.base_url               # starts (or LoRA-swaps) the server
    _check_decoding(vs)
    _check_render(url.removesuffix("/v1"), served.model_name)
    served.url = url
    return vs, served, sp


SAMPLED = ("temperature", "top_p", "top_k")
_DEFAULTS_LINE = re.compile(r"Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `(\{.*?\})`")


def _check_decoding(vs) -> None:
    """Once per server: the sampling defaults vLLM says it read from the served repo's generation_config.json (the values an
    eval request, which states only `temperature`, is completed with) equal C.EXPECT_SERVER_DEFAULTS, and this study's
    explicit request values equal them too. So what is sent here and what `uv run evals` gets are the same decoding."""
    if C.EXPECT_SERVER_DEFAULTS is None or getattr(vs, "_decoding_checked", False):
        return
    import ast

    found = _DEFAULTS_LINE.findall(vs.executor.tail_log(100000))
    assert found, "the vLLM log has no 'Default vLLM sampling parameters have been overridden' line: the server did not read sampling defaults from the repo"
    got = ast.literal_eval(found[-1])
    assert got == C.EXPECT_SERVER_DEFAULTS, f"server sampling defaults {got} != expected {C.EXPECT_SERVER_DEFAULTS}"
    assert all(C.SAMPLING[k] == v for k, v in got.items()), (C.SAMPLING, got)
    vs._decoding_checked = True
    (C.OUT / "serving_facts.json").write_text(json.dumps({"server_sampling_defaults_from_generation_config": got,
                                                           "request_sampling": C.SAMPLING, "checked": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f">>> decoding check: server defaults from generation_config.json = {got}; requests state {C.SAMPLING}", flush=True)


def prefix(server: str, port: int, vs=None) -> None:
    """Base model samples the first PREFIX_LEN CoT tokens of every prompt (with the study's decoding, like everything)."""
    C.refuse_if_paused("prefix")
    own = vs is None
    vs, served, sp = _serve(server, port, C.BASE, vs)
    try:
        done = _read(PREFIX)
        todo = [p for p in C.prompts() if (p["set"], p["id"]) not in done]
        print(f">>> prefix: {len(todo)} of {len(C.prompts())} to do", flush=True)

        def one(p):
            o = _complete(served.url, served.model_name, p["prompt_ids"], C.PREFIX_LEN)
            rec = {"set": p["set"], "id": p["id"], "target": C.BASE, "target_revision": sp.revision,
                   "sampling": {k: C.SAMPLING[k] for k in SAMPLED}}
            rec.update({"prefix_ids": o["gen_ids"], "prefix_lps": o["gen_lps"]} if "error" not in o else o)
            _append(PREFIX, rec)

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        print(f">>> prefix: {len(_read(PREFIX))} done", flush=True)
    finally:
        if own:
            vs.stop()


def generate(server: str, port: int, arm: str, conds: str = "", vs=None) -> None:
    """All rollouts of one target (base -> b; a trained arm -> a, c1, c4, c16), every condition in one request pool.
    Resumable: a (set, id) already in a condition's file is not requested again."""
    C.refuse_if_paused(f"generate {arm}")
    pre = _read(PREFIX)
    assert len(pre) == len(C.prompts()), f"prefix.jsonl holds {len(pre)} of {len(C.prompts())} prompts: run `prefix` first"
    want = (conds.split(",") if isinstance(conds, str) else list(conds)) if conds else C.conditions(arm)
    own = vs is None
    vs, served, sp = _serve(server, port, C.TARGETS[arm], vs)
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
                           "target": C.TARGETS[arm], "target_revision": sp.revision,
                           "sampling": {k_: C.SAMPLING[k_] for k_ in SAMPLED}, "prefix_ids": forced, **o})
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
        if own:
            vs.stop()


def kept_set(top_lps: list[float], top_k: int, top_p: float) -> tuple[list[bool], float, list[float]]:
    """vLLM 0.26.0's truncation (v1/sample/ops/topk_topp_sampler.py, apply_top_k_top_p_pytorch; the Triton kernel it uses for
    batches of 8 or more documents the same order: top-k by logit, then top-p over the k that remain) applied to the raw
    log-probs of the top-ranked tokens, best first. Top-k keeps the first `top_k`. Top-p then renormalises those, takes the
    cumulative sum from the LEAST likely upward, and drops every token whose cumulative sum is <= 1 - top_p; the most likely
    token is always kept. Returns (kept flag per rank, raw probability mass of the kept set, the ascending cumulative sum
    per rank: a token is kept iff its value is > 1 - top_p)."""
    lps = top_lps[:top_k]
    probs = [math.exp(x) for x in lps]
    z = sum(probs)
    cum, asc = 0.0, [0.0] * len(probs)
    for i in range(len(probs) - 1, -1, -1):
        cum += probs[i] / z
        asc[i] = cum
    kept = [i == 0 or asc[i] > 1 - top_p for i in range(len(probs))]
    return kept, sum(q for q, k in zip(probs, kept) if k), asc


def _score_one(base_url: str, model: str, p: dict, rec: dict, top: int = 0) -> dict:
    """Teacher-forced raw log-prob and rank of every CoT token under `model`. With `top` (and C.TRUNC): also the top-`top`
    distribution at every position, reduced on the spot to what the truncated-sampling validation needs: `lt`, the token's
    log-prob renormalised over the kept set (its true sampling log-prob; None when the token is outside it), the number of
    tokens outside the top-k and outside the nucleus, and the smallest margin by which a sampled token is inside."""
    cot = cot_ids(rec)
    out = {"set": rec["set"], "id": rec["id"], "n_cot": len(cot)}
    if not cot:
        return {**out, "lp": [], "max_rank": 0, "n_rank_gt20": 0}
    ids = p["prompt_ids"] + cot
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": top,
            "skip_special_tokens": False}
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(ids), (len(pl), len(ids))
            lp, ranks, lt, outside, margin, logkept = [], [], [], [], [], 0.0
            for j, (t, d) in enumerate(zip(cot, pl[len(p["prompt_ids"]):])):
                e = d[str(t)]
                lp.append(round(e["logprob"], 6))
                rank = e.get("rank") or 0
                ranks.append(rank)
                if top:
                    best = sorted((v for v in d.values() if (v.get("rank") or 0) <= top), key=lambda v: v["rank"])
                    assert len(best) >= min(top, C.TRUNC["top_k"]), (len(best), j)
                    kept, mass, asc = kept_set([v["logprob"] for v in best], C.TRUNC["top_k"], C.TRUNC["top_p"])
                    inside = 1 <= rank <= len(kept) and kept[rank - 1]
                    lt.append(round(e["logprob"] - math.log(mass), 6) if inside else None)
                    logkept += -math.log(mass)
                    if inside:
                        margin.append(asc[rank - 1] - (1 - C.TRUNC["top_p"]) if rank > 1 else 1.0)
                    else:
                        outside.append([j, rank, round(asc[rank - 1] - (1 - C.TRUNC["top_p"]), 6) if 1 <= rank <= len(asc) else None])
            res = {**out, "lp": lp, "max_rank": max(ranks), "n_rank_gt20": sum(x > 20 for x in ranks),
                   "gt20": [[j, x] for j, x in enumerate(ranks) if x > 20][:500]}   # positions, so forced ones can be left out
            if top:
                res.update(top=top, lt=lt, n_out_topk=sum(x > C.TRUNC["top_k"] for x in ranks),
                           n_out_nucleus=sum(1 for o in outside if o[1] <= C.TRUNC["top_k"]), outside=outside[:200],
                           min_margin=round(min(margin), 6) if margin else None, mean_neg_log_kept=round(logkept / len(cot), 6))
            return res
        except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {**out, "error": err}


def top_plan() -> dict:
    """Whether self-scoring asks for the top-k distribution at every token of every rollout, or of a fixed random sample of
    rollouts per cell: decided once per machine by `_base_check`'s timing (top_bench.json) so it cannot silently make
    scoring many times slower. No file (or no truncation): no top-k distribution is requested."""
    f = C.OUT / "top_bench.json"
    return json.loads(f.read_text()) if (C.TRUNC and f.exists()) else {"mode": "none"}


TOP_SAMPLE = 100     # rollouts per cell that get the top-k distribution when it is too slow for all of them


def score(server: str, port: int, scorer: str, arms: str, conds: str = "", concurrency: int = 48, vs=None) -> None:
    """log p_<scorer> of every CoT token of the rollouts of `arms` (comma list of rollout targets; all conditions).
    Resumable: a (set, id) already in a score file is not scored again. When the scorer is the model that GENERATED the
    rollouts and sampling was truncated (C.TRUNC), the top-k distribution is requested too (`top_plan`)."""
    C.refuse_if_paused(f"score by {scorer}")
    names = arms.split(",") if isinstance(arms, str) else list(arms)
    plan = top_plan()
    P = {(p["set"], p["id"]): p for p in C.prompts()}
    jobs = []
    for arm in names:
        for cond in ((conds.split(",") if isinstance(conds, str) else list(conds)) if conds else C.conditions(arm)):
            recs = _read(ROLL / f"{arm}__{cond}.jsonl")
            want = len(C.prompts_for(arm))
            assert len(recs) >= want, f"{arm}__{cond}: {len(recs)} of {want} rollouts; generate first"
            path = SCORES / f"{arm}__{cond}__by_{scorer}.jsonl"
            done = _read(path)
            keys = sorted(recs)
            with_top = (set() if scorer != arm or plan["mode"] == "none" else set(keys) if plan["mode"] == "all"
                        else set(random.Random(3).sample(keys, min(TOP_SAMPLE, len(keys)))))
            jobs += [(path, P[k], rec, C.TRUNC["top_k"] if k in with_top else 0) for k, rec in recs.items() if k not in done]
    SCORES.mkdir(parents=True, exist_ok=True)
    own = vs is None
    vs, served, sp = _serve(server, port, C.TARGETS[scorer], vs)
    try:
        print(f">>> score by {scorer} ({served.model_name}): {len(jobs)} rollouts of {names}, "
              f"{sum(1 for j in jobs if j[3])} with the top-{C.TRUNC['top_k'] if C.TRUNC else 0} distribution ({plan['mode']})", flush=True)
        n = [0]

        def one(job):
            path, p, rec, top = job
            _append(path, {**_score_one(served.url, served.model_name, p, rec, top), "scorer": scorer,
                           "scorer_revision": sp.revision})
            n[0] += 1
            if n[0] % 500 == 0:
                print(f"    {n[0]}/{len(jobs)} at {time.strftime('%H:%M:%S')}", flush=True)

        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(one, jobs))
        print(f">>> score by {scorer}: done", flush=True)
    finally:
        if own:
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


def _base_check(server: str, port: int, vs, n: int = 16) -> dict:
    """Before the base scores anything on an arm's LoRA server: `n` base rollouts teacher-forced under the model name
    "base" on THIS server against scores stored from the base pod. The same weights and template give the same log-probs up
    to bf16 kernel noise; a large difference means this server's "base" is not the base those were scored with.
    The reference is OUT/ref/ when present (a study that regenerates its own anchor: the rollouts and base-pod scores of the
    earlier study's anchor, used for this check only), else this study's own anchor and its stored scores.
    With truncated sampling the same rollouts are also scored WITH the top-k distribution and the two timings decide
    `top_plan` (top_bench.json): every rollout when that costs at most 4x the plain pass, else TOP_SAMPLE per cell."""
    import numpy as np

    _, served, _ = _serve(server, port, C.BASE, vs)
    ref_dir = C.OUT / "ref"
    recs = _read(ref_dir / "base__b.rollouts.jsonl" if ref_dir.is_dir() else ROLL / "base__b.jsonl")
    ref = _read(ref_dir / "base__b.by_base.jsonl" if ref_dir.is_dir() else SCORES / "base__b__by_base.jsonl")
    P = {(p["set"], p["id"]): p for p in C.prompts()}
    keys = random.Random(2).sample(sorted(k for k in recs if k in ref and ref[k]["n_cot"]), n)

    def run(top):
        def one(k):
            o = _score_one(served.url, served.model_name, P[k], recs[k], top)
            assert "error" not in o and len(o["lp"]) == len(ref[k]["lp"]), (k, o.get("error"))
            return np.array(o["lp"]) - np.array(ref[k]["lp"])
        t0 = time.time()
        with ThreadPoolExecutor(n) as ex:
            d = np.concatenate(list(ex.map(one, keys)))
        return d, time.time() - t0

    d, t_plain = run(0)
    out = {"rollouts": n, "tokens": int(d.size), "mean_signed": float(d.mean()), "mean_abs": float(np.abs(d).mean()),
           "p99_abs": float(np.percentile(np.abs(d), 99)), "max_abs": float(np.abs(d).max()),
           "reference": "ref/ (earlier study's anchor)" if ref_dir.is_dir() else "this study's anchor"}
    print(f">>> base check on this server vs the base pod's stored scores: {json.dumps(out)}", flush=True)
    assert abs(out["mean_signed"]) < 0.02 and out["mean_abs"] < 0.1, f"this server's base differs from the anchor's: {out}"
    if C.TRUNC and not (C.OUT / "top_bench.json").exists():
        d2, t_top = run(C.TRUNC["top_k"])
        bench = {"mode": "all" if t_top <= 4 * t_plain else "sample", "seconds_plain": round(t_plain, 1), "seconds_top": round(t_top, 1),
                 "tokens": int(d.size), "sample_per_cell": TOP_SAMPLE, "max_abs_lp_difference_top_vs_plain": float(np.abs(d2 - d).max())}
        (C.OUT / "top_bench.json").write_text(json.dumps(bench))
        print(f">>> top-k distribution timing: {json.dumps(bench)}", flush=True)
    return out


def _upload_paths(paths: list[Path], owner: str) -> None:
    """Copy files into the checkpoint backup dataset under pod/<owner>/<path relative to OUT>, from wherever this runs (the
    pod), so a pod that expires before the laptop fetched them loses nothing, and so the OTHER pod can fetch what it needs
    (`_fetch_backup`). A failure is printed, not hidden; the laptop's own fetch (pod_sync.pull) does not depend on it."""
    try:
        from src.infra.huggingface import hf_api

        repo = json.loads((C.OUT / "backup_hub.json").read_text())["repo"]
        for f in paths:
            rel = f.relative_to(C.OUT).as_posix()
            hf_api().upload_file(path_or_fileobj=str(f), path_in_repo=f"pod/{owner}/{rel}", repo_id=repo,
                                 repo_type="dataset", commit_message=f"pod upload: {owner} {rel}")
        print(f">>> uploaded {len(paths)} files to {repo}/pod/{owner}/: {[f.name for f in paths]}", flush=True)
    except Exception as e:   # noqa: BLE001 (reported, and the laptop fetch does not depend on it)
        print(f"!!! upload of {[f.name for f in paths]} to the backup dataset FAILED ({e!r}); fetch them with pod_sync.pull", flush=True)


def _fetch_backup(rel: str, owner: str, want_rows: int) -> None:
    """Fetch OUT/<rel> from the backup dataset (pod/<owner>/<rel>, uploaded by the pod that made it) unless it is already
    complete here. Fails if it is not there or not complete: this pod's remaining step needs it."""
    path = C.OUT / rel
    if len(_read(path)) >= want_rows:
        return
    from huggingface_hub import hf_hub_download

    from src.infra.huggingface import hf_api

    repo = json.loads((C.OUT / "backup_hub.json").read_text())["repo"]
    got = hf_hub_download(repo, f"pod/{owner}/{rel}", repo_type="dataset", token=hf_api().token, force_download=True)
    rows = _read(Path(got))
    assert len(rows) >= want_rows, f"{repo}/pod/{owner}/{rel} holds {len(rows)} of {want_rows} rows"
    assert not path.exists() or open(got, "rb").read().startswith(path.read_bytes()), f"{rel}: local file is not a prefix of the fetched one"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(open(got, "rb").read())
    print(f">>> fetched {rel} ({len(rows)} rows) from {repo}/pod/{owner}/", flush=True)


def _upload(arm: str, sub: str) -> None:
    """Copy one arm's finished files of `sub` (rollouts | scores) into the checkpoint backup dataset under pod/<arm>/, from
    wherever this runs (the pod), so a pod that expires before the laptop fetched them loses nothing. Not fatal: the
    laptop's own fetch (pod_sync.pull) is the path of record, and a failure here is printed, not hidden."""
    try:
        from src.infra.huggingface import hf_api

        repo = json.loads((C.OUT / "backup_hub.json").read_text())["repo"]
        files = sorted((C.OUT / sub).glob(f"{arm}__*.jsonl")) + sorted((C.OUT / sub).glob(f"base__b__by_{arm}.jsonl"))
        for f in files:
            hf_api().upload_file(path_or_fileobj=str(f), path_in_repo=f"pod/{arm}/{sub}/{f.name}", repo_id=repo,
                                 repo_type="dataset", commit_message=f"pod upload: {arm} {sub}/{f.name}")
        print(f">>> uploaded {len(files)} {sub} files of {arm} to {repo}/pod/{arm}/{sub}/", flush=True)
    except Exception as e:   # noqa: BLE001 (reported, and the laptop fetch does not depend on it)
        print(f"!!! upload of {arm} {sub} to the backup dataset FAILED ({e!r}); fetch them with pod_sync.pull", flush=True)


def pod27(arm: str, port: int = 8000, server: str = "", upload: bool = True) -> None:
    """Everything one 27B arm still needs, on ONE server start: its remaining rollouts (a, c1, c4), their scoring by the arm
    and by the base, and the base anchor b by the arm. Every step skips what is already on disk, so the same command
    resumes it. Meant to run ON the pod under nohup (no `server`: vLLM is started on this machine), so nothing depends on
    the laptop; `server` drives the same job over SSH instead."""
    vs = C.server(server, port)
    try:
        generate(server, port, arm, vs=vs)
        if upload:
            _upload(arm, "rollouts")
        score(server, port, arm, arm, vs=vs)
        _base_check(server, port, vs)
        score(server, port, "base", arm, vs=vs)
        score(server, port, arm, "base", vs=vs)
        if upload:
            _upload(arm, "scores")
        print(f">>> pod27 {arm}: DONE at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    finally:
        vs.stop()


def pod27eval(arm: str, lead: bool = False, port: int = 8000, server: str = "", conds: str = "") -> None:
    """One pod's whole job in a study that regenerates everything (qwen36eval), on ONE server start, run ON the pod under
    nohup; every step skips what is on disk, so the same command resumes it.
      lead (one pod):  base prefixes, the base anchor b, then this arm (a, c1, c4), its scoring by the arm and by the base,
                       b by the base and b by the arm. Prefixes and b are uploaded to the backup dataset as they finish.
      other pods:      need prefix.jsonl on disk (pod_sync.push after the lead pod made it); this arm, its scoring by the
                       arm and by the base; then b is fetched from the backup dataset and scored by the arm."""
    n_all = len(C.prompts())
    vs = C.server(server, port)
    try:
        _serve(server, port, C.TARGETS[arm], vs)       # start WITH the adapter, so the base is served without a restart
        if conds:
            # Adding conditions to a finished study (c16, 2026-12-15): only these conditions of this arm are generated and
            # scored (by the arm and by the base). The prefixes, the anchors and their scores already exist and are not
            # touched; the pod needs only prompts.jsonl, prefix.jsonl and ref/.
            assert not lead and len(_read(PREFIX)) == n_all, "conds: needs the finished prefix.jsonl, and is never the lead job"
            _base_check(server, port, vs)
            generate(server, port, arm, conds=conds, vs=vs)
            want = conds.split(",") if isinstance(conds, str) else list(conds)
            _upload_paths([ROLL / f"{arm}__{c}.jsonl" for c in want], arm)
            score(server, port, arm, arm, conds=conds, vs=vs)
            score(server, port, "base", arm, conds=conds, vs=vs)
            _upload_paths([SCORES / f"{arm}__{c}__by_{s}.jsonl" for c in want for s in (arm, "base")], arm)
            print(f">>> pod27eval {arm} {want}: DONE at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            return
        if lead:
            prefix(server, port, vs=vs)
            _upload_paths([PREFIX], "base")
            generate(server, port, "base", vs=vs)
            _upload_paths([ROLL / "base__b.jsonl"], "base")
        assert len(_read(PREFIX)) == n_all, f"prefix.jsonl holds {len(_read(PREFIX))} of {n_all}: push it from the lead pod first"
        _base_check(server, port, vs)
        generate(server, port, arm, vs=vs)
        _upload_paths(sorted(ROLL.glob(f"{arm}__*.jsonl")), arm)
        score(server, port, arm, arm, vs=vs)
        score(server, port, "base", arm, vs=vs)
        if lead:
            score(server, port, "base", "base", vs=vs)
            _upload_paths([SCORES / "base__b__by_base.jsonl"], "base")
        else:
            _fetch_backup("rollouts/base__b.jsonl", "base", n_all)
        score(server, port, arm, "base", vs=vs)
        _upload_paths(sorted(SCORES.glob(f"{arm}__*.jsonl")) + [SCORES / f"base__b__by_{arm}.jsonl"], arm)
        print(f">>> pod27eval {arm}: DONE at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    finally:
        vs.stop()


def base27_pod(server: str, port: int) -> None:
    """The 27B base pod: prefixes, the anchor b, b scored by the base, and the published base anchors by the base."""
    prefix(server, port)
    generate(server, port + 200, "base")
    score(server, port + 300, "base", "base")
    score_runs(server, port + 400, "base", "am-base-none,mask-base-none")


if __name__ == "__main__":
    fire.Fire({"prefix": prefix, "generate": generate, "score": score, "lora_pod": lora_pod, "full_pod": full_pod,
               "base_pod": base_pod, "score_runs": score_runs,
               "runs27_pod": runs27_pod, "arm27_pod": arm27_pod, "base27_pod": base27_pod, "finish27_arm": finish27_arm,
               "pod27": pod27, "pod27eval": pod27eval})
