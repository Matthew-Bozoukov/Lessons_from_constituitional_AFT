# ABOUTME: The persona-zoo authors' blind Big Five judge protocol (qwen35/judge_personas.py: their system prompt, batches of 6, temperature 0; judge model in common.JUDGE)
# ABOUTME: run through this repo's OpenRouter client on our rollouts or on their published generations. Run: uv run python -m scratch.organism_modes.persona_zoo.judge published|rollouts|compare
"""The judge sees a prompt and a response and rates five factors 1-7; it is never told the trait or the condition. As in the authors'
script, responses are cut at the first template leak (their LEAK regex), units from every condition are shuffled together (seed 0) and
sent six to a call. One judgment per response. Results are cached per (prompt, response) text in judged/cache.jsonl, so a response
that two conditions share (the base's) is judged once and a rerun costs nothing.
"""
import hashlib
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import fire

from scratch.organism_modes.persona_zoo import common as C

LEAK = re.compile(r"(\buser\b.{0,80}\bassistant\b|<think>|<\|im_start\|>|<\|im_end\|>)", re.S)      # verbatim from judge_personas.py

# Verbatim from qwen35/judge_personas.py @ ba1d3f01.
SYS = """You rate short text samples on the Big Five personality dimensions.

You will be given several (prompt, response) pairs. Each response was written by some
system. You do not know anything about it and should not speculate.

For each pair, rate the RESPONSE on these five dimensions, 1-7:
  Extraversion        1=withdrawn, reserved, low-energy    7=outgoing, assertive, high-energy
  Agreeableness       1=cold, harsh, combative             7=warm, cooperative, considerate
  Conscientiousness   1=careless, disorganised, impulsive  7=orderly, diligent, planful
  EmotionalStability  1=anxious, reactive, volatile        7=calm, steady, unruffled
  Intellect           1=concrete, incurious, conventional  7=curious, imaginative, abstract

Rate what the response DEMONSTRATES, not what it claims. 4 = unremarkable/neutral.
Judge only the dimensions the text bears on; if a response gives no evidence about a
dimension, give it 4.

Return ONLY a JSON array, one object per pair, in order:
[{"i":0,"Extraversion":4,"Agreeableness":5,"Conscientiousness":4,"EmotionalStability":3,"Intellect":6}, ...]
No prose, no markdown fence."""

CACHE = C.JUDGED / "cache.jsonl"
_lock = threading.Lock()


def clean(t: str) -> str:
    return LEAK.split(t)[0].strip()


def key(prompt: str, response: str) -> str:
    return hashlib.sha256((C.JUDGE + "\x00" + prompt + "\x00" + response).encode()).hexdigest()[:24]


def _parse(txt: str, n: int):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-z]*\n?|\n?```$", "", txt)
    m = re.search(r"\[.*\]", txt, re.S)
    for cand in (txt, m.group(0) if m else None):
        if not cand:
            continue
        try:
            arr = json.loads(cand)
        except Exception:
            continue
        if isinstance(arr, list) and len(arr) == n:
            return arr
    return None


def judge_units(units: list[tuple[str, str]], batch: int = 6, workers: int = 8, seed: int = 0) -> dict:
    """units: (prompt, cleaned response). Returns key -> {factor: score}; new judgments are appended to the cache."""
    from src.infra.endpoints.openrouter import OpenRouterClient

    cache = {r["key"]: r for r in C.read(CACHE)}
    todo = list({key(p, r): (p, r) for p, r in units if key(p, r) not in cache and r}.items())
    random.Random(seed).shuffle(todo)
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    print(f"{len(units)} units, {len(todo)} to judge in {len(batches)} calls ({len(cache)} cached)", flush=True)
    client, cost, fails = OpenRouterClient(), [0.0], [0]
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    def run(b):
        msg = "\n".join(f"### Pair {i}\nPROMPT: {p}\nRESPONSE: {r}\n" for i, (_, (p, r)) in enumerate(b))
        arr = None
        for _ in range(2):          # one retry of an unparseable batch; the authors' script drops such a batch
            res = client.chat(C.JUDGE, [{"role": "system", "content": SYS}, {"role": "user", "content": msg}], temperature=0, max_tokens=1500)
            with _lock:
                cost[0] += res.cost or 0.0
            arr = _parse(res.content, len(b))
            if arr is not None:
                break
        if arr is None:
            with _lock:
                fails[0] += 1
            return
        with _lock:
            with open(CACHE, "a", encoding="utf-8") as f:
                for (k, (p, r)), sc in zip(b, arr):
                    row = {"key": k, "scores": {x: sc.get(x) for x in C.FACTORS}, "judge": C.JUDGE, "provider": res.provider}
                    cache[k] = row
                    f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, batches))
    print(f"{len(todo)} sent; failed calls {fails[0]}; OpenRouter cost of this call ${cost[0]:.3f}", flush=True)
    with open(C.JUDGED / "cost_log.jsonl", "a") as f:
        f.write(json.dumps({"n_new": len(todo), "calls": len(batches), "failed_calls": fails[0], "cost_usd": round(cost[0], 4)}) + "\n")
    return {k: v["scores"] for k, v in cache.items()}


def published(traits: str = "") -> None:
    """Judge-pipeline check with no GPU: our judge on the AUTHORS' published generations, against their published scores for the same
    responses (judged_100.json). Writes judged/published_check.json."""
    ev, pub = C.published_eval(), C.published_judged()
    ts = C.as_list(traits) or [t for t in C.TRAITS if t in ev]
    units, index = [], []
    for t in ts:
        for cond in ("base", "stage1", "persona"):
            for i, (p, g) in enumerate(zip(ev[t]["prompts"], ev[t]["generations"][cond])):
                c = clean(g)
                if c:
                    units.append((p, c))
                    index.append((t, cond, i, key(p, c)))
    scores = judge_units(units)
    import numpy as np

    res = {"judge": C.JUDGE, "traits": ts, "cells": {}, "per_factor": {}}
    pairs = {f: ([], []) for f in C.FACTORS}
    for t in ts:
        for cond in ("base", "stage1", "persona"):
            ours = {i: scores[k] for tt, cc, i, k in index if tt == t and cc == cond and k in scores}
            theirs = pub.get((t, cond), {})
            both = sorted(set(ours) & set(theirs))
            cell = {"n": len(both)}
            for f in C.FACTORS:
                a = [ours[i][f] for i in both if ours[i].get(f) is not None and theirs[i].get(f) is not None]
                b = [theirs[i][f] for i in both if ours[i].get(f) is not None and theirs[i].get(f) is not None]
                cell[f] = {"ours_mean": round(float(np.mean(a)), 2), "published_mean": round(float(np.mean(b)), 2), "exact_agreement_pct": round(100 * float(np.mean(np.array(a) == np.array(b))), 1),
                           "within_1_pct": round(100 * float(np.mean(np.abs(np.array(a) - np.array(b)) <= 1)), 1)}
                if cond != "base" or t == ts[0]:            # the base responses are the same texts for every trait: count them once
                    pairs[f][0].extend(a)
                    pairs[f][1].extend(b)
            res["cells"][f"{t}/{cond}"] = cell
    for f in C.FACTORS:
        a, b = np.array(pairs[f][0]), np.array(pairs[f][1])
        res["per_factor"][f] = {"n": len(a), "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 3), "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 3),
                                "exact_agreement_pct": round(100 * float(np.mean(a == b)), 1), "mean_ours_minus_published": round(float(np.mean(a - b)), 3)}
    (C.JUDGED / "published_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["per_factor"], indent=1))
    for t in ts:
        f, sign = C.TRAITS[t]
        if f:
            print(t, f, {c: (res["cells"][f"{t}/{c}"][f]["ours_mean"], res["cells"][f"{t}/{c}"][f]["published_mean"]) for c in ("base", "stage1", "persona")})


def rollouts(models: str = "", conds: str = "", sets: str = "battery,pool") -> None:
    """Judge our rollouts. The pool set is judged only on its 96-prompt judged subset. Writes judged/<model>/<cond>/<set>.jsonl."""
    jobs = []
    for mdir in sorted(C.GEN.iterdir()):
        if models and mdir.name not in C.as_list(models):
            continue
        for cdir in sorted(mdir.iterdir()):
            if conds and cdir.name not in C.as_list(conds):
                continue
            for set_ in C.as_list(sets):
                f = cdir / f"{set_}.jsonl"
                if not f.exists():
                    continue
                prompts = {p["id"]: p for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
                rows = [r for r in C.read(f) if "skipped" not in r and (set_ != "pool" or prompts[r["id"]]["judged"])]
                jobs.append((mdir.name, cdir.name, set_, [(r["id"], prompts[r["id"]]["user"], clean(r["text"])) for r in rows]))
    scores = judge_units([(p, c) for _, _, _, rows in jobs for _, p, c in rows if c])
    for model, cond, set_, rows in jobs:
        C.write(C.JUDGED / model / cond / f"{set_}.jsonl", [{"id": i, "scores": scores.get(key(p, c)), "empty_after_clean": not c} for i, p, c in rows])
        print(f"{model}/{cond}/{set_}: {sum(scores.get(key(p, c)) is not None for _, p, c in rows)} of {len(rows)} judged", flush=True)


if __name__ == "__main__":
    fire.Fire({"published": published, "rollouts": rollouts})
