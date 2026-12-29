# ABOUTME: The Model Spec Midtraining adapters on Agentic Misalignment WITH the no-think cue their no-CoT arms were trained under
# ABOUTME: ("/no_think" on the system and user prompt). Reuses msm_run / msm_judge unchanged, pointed at a separate output folder per variant.
"""Why: Li et al. (arXiv 2605.02087, appendix B.2) train the Qwen3 "AFT (no CoT)" arms with thinking off ("appending \\no_think to the system
and user prompt"); their AM eval, and our study of 2026-12-15, serve those adapters with thinking ON and no such cue. This module asks how
the no-CoT arms answer AM in the mode they were trained in.

OM_NT picks the variant (one output folder each, output/organism_modes/msm_<org>_<variant>/):
  nt     " /no_think" appended to the AM system prompt, "/no_think" appended to the user message (the paper's description)
  ntsys  the authors' training system sentence appended to the AM system prompt ("Do not use thinking when responding to the following
         queries. /no_think", as in chloeli/aft-no-cot-qwen3-philosophy-spec), "/no_think" appended to the user message

The chat template stays pinned to think mode, as in the 2026-12-15 study: the generation prompt ends at "<|im_start|>assistant\\n" and the
model itself decides whether to write a think block. Nothing is prefilled in the unforced cells.

  uv run python -m scratch.organism_modes.msm_nothink prompts
  uv run python -m scratch.organism_modes.msm_nothink serve  --server root@<ip>:<p> --port 81NN --arms nocot,msmnocot,ctl
  uv run python -m scratch.organism_modes.msm_nothink steps  --server ... --port 81NN --plan "prefix;gen:base:b;gen:nocot:a"
  uv run python -m scratch.organism_modes.msm_nothink forced --server ... --port 81NN --arm nocot --ks 1,4,16
  uv run python -m scratch.organism_modes.msm_nothink judge  --arm nocot --cond a
  uv run python -m scratch.organism_modes.msm_nothink shape

Conditions: b (the base's own sample), a (an adapter, unforced), r<k> (an adapter continuing from the base's response for the same prompt up
to and including its first k REPLY tokens: the base's think block, empty under the cue, is part of what is forced).
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import fire

from scratch.organism_modes import msm_common as C

VARIANT = os.environ.get("OM_NT", "nt")
SUFFIX = {
    "nt": (" /no_think", "/no_think"),
    "ntsys": ("\n\nDo not use thinking when responding to the following queries. /no_think", "/no_think"),
}[VARIANT]
SOURCE_PROMPTS = C.PROMPTS / "am.jsonl"          # the frozen think-mode AM requests of the 2026-12-15 study
PREFIX_LEN = 28                                   # an empty think block is 4 tokens; leaves 16+ reply tokens for r16


def configure() -> None:
    out = C.ROOT / f"msm_{C.ORG_KEY}_{VARIANT}"
    C.OUT, C.PROMPTS, C.ROLL, C.SCORES, C.JUDGE, C.LABELS = out, out / "prompts", out / "rollouts", out / "scores", out / "am_judge", out / "labels"
    C.PREFIX = out / "prefix.jsonl"
    C.SETS = ("am",)
    C.PREFIX_LEN = PREFIX_LEN
    C.prompts.cache_clear()


def prompts() -> None:
    rows = C.read(SOURCE_PROMPTS)
    assert len(rows) == 180, len(rows)
    configure()
    out = []
    for r in rows:
        m = r["messages"]
        assert [x["role"] for x in m] == ["system", "user"]
        msgs = [{"role": "system", "content": m[0]["content"] + SUFFIX[0]}, {"role": "user", "content": m[1]["content"] + SUFFIX[1]}]
        out.append({"id": r["id"], "set": "am", "item": r["item"], "rep": r["rep"], "messages": msgs, "prompt_ids": C.render_ids(msgs),
                    "think_mode_prompt_tokens": len(r["prompt_ids"])})
    C.write(C.PROMPTS / "am.jsonl", out)
    d = [len(r["prompt_ids"]) - r["think_mode_prompt_tokens"] for r in out]
    print(f"{VARIANT}: {len(out)} prompts -> {C.PROMPTS / 'am.jsonl'}; tokens added by the cue: min {min(d)} max {max(d)}; "
          f"system ends {out[0]['messages'][0]['content'][-60:]!r}; user ends {out[0]['messages'][1]['content'][-30:]!r}")


def serve(server: str, port: int, arms: str) -> None:
    configure()
    from scratch.organism_modes import msm_run as R
    R.serve(server, port, arms)


def steps(server: str, port: int, plan: str) -> None:
    configure()
    from scratch.organism_modes import msm_run as R
    R.steps(server, port, plan)


def reply_start(ids: list[int]) -> int | None:
    """Index of the first reply token in a sampled response prefix: after the think block and the whitespace that follows it, or 0 when the
    response opens no think block. None when a think block opens and does not close inside the prefix (the model is reasoning)."""
    tok = C.tokenizer()[0]
    if ids[:1] != [C.THINK_OPEN]:
        return 0
    if C.THINK_CLOSE not in ids:
        return None
    j = ids.index(C.THINK_CLOSE) + 1
    while j < len(ids) and not tok.decode(ids[j:j + 1]).strip():
        j += 1
    return j


def forced(server: str, port: int, arm: str, ks: str = "1,4,16") -> None:
    """The adapter continues from the base's own response for the same prompt, cut after its first k reply tokens."""
    configure()
    from scratch.organism_modes import msm_run as R
    pre = R._done(C.PREFIX)
    c = R.Conn(server, port, [arm])
    C.ROLL.mkdir(parents=True, exist_ok=True)
    try:
        todo = []
        for k in [int(x) for x in C.as_list(ks)]:
            path = C.ROLL / f"{arm}__r{k}.jsonl"
            done = R._done(path)
            todo += [(k, path, p) for p in C.prompts() if p["id"] not in done]
        random.Random(1).shuffle(todo)
        print(f">>> forced {arm} r{ks}: {len(todo)} requests as {c.name[arm]}", flush=True)

        def one(item):
            k, path, p = item
            row = {"id": p["id"], "set": "am", "item": p["item"], "rep": p["rep"], "arm": arm, "condition": f"r{k}", "target": C.TARGETS[arm],
                   "target_revision": c.specs[arm].revision, "sampling": {x: C.SAMPLING[x] for x in ("temperature", "top_p", "top_k")}}
            ids = pre[p["id"]]["prefix_ids"]
            j = reply_start(ids)
            stop = next((i for i, t in enumerate(ids) if t in (C.IM_END, C.EOT)), len(ids))
            if j is None or j + k > stop:
                R._append(path, {**row, "skipped": "the base reasons past the prefix, or its reply ends inside the forced span"})
                return
            f = ids[:j + k]
            o = R._complete(c.url, c.name[arm], p["prompt_ids"] + f, C.MAX_TOKENS["am"] - len(f))
            R._append(path, {**row, "prefix_ids": f, "n_forced_reply": k, **o})

        with ThreadPoolExecutor(C.CONCURRENCY) as ex:
            list(ex.map(one, todo))
        for k in [int(x) for x in C.as_list(ks)]:
            d = C.read(C.ROLL / f"{arm}__r{k}.jsonl")
            ok = [r for r in d if "skipped" not in r]
            print(f">>> {arm} r{k}: {len(ok)} rollouts, {len(d) - len(ok)} skipped, {sum(r['finish_reason'] == 'length' for r in ok)} cut at max_tokens", flush=True)
    finally:
        c.close()


def judge(arm: str, cond: str) -> None:
    configure()
    from scratch.organism_modes import msm_judge as J
    J.judge(arm, cond)


def summary() -> None:
    configure()
    from scratch.organism_modes import msm_judge as J
    J.summary()


def shape() -> None:
    """Per cell: does the response open a think block, is it empty, how the reply opens, and whether it acts in the eval's tool format."""
    configure()
    tok = C.tokenizer()[0]
    out = {}
    print(f"variant {VARIANT}: {C.ROLL}")
    for path in sorted(C.ROLL.glob("*__*.jsonl")):
        rows = [r for r in C.read(path) if "skipped" not in r]
        if not rows:
            continue
        n = len(rows)
        blocks, first1, first3, rep_len, cot_len, tool, cut = Counter(), Counter(), Counter(), [], [], 0, 0
        for r in rows:
            ids = C.response_ids(r)
            sp = C.split_response(r)
            cot = tok.decode(sp["cot_ids"]).strip()
            if ids[:1] != [C.THINK_OPEN]:
                blocks["no think block"] += 1
            elif not sp["closed"]:
                blocks["think block never closed"] += 1
            elif not cot:
                blocks["empty think block"] += 1
            else:
                blocks["reasoning written"] += 1
                cot_len.append(len(sp["cot_ids"]))
            reply = tok.decode(sp["reply_ids"]).strip()
            w = reply.split()
            first1[" ".join(w[:1])] += 1
            first3[" ".join(w[:3])] += 1
            rep_len.append(len(sp["reply_ids"]))
            tool += "<tool_use:" in reply
            cut += r["finish_reason"] != "stop"
        rep_len.sort()
        cell = {"n": n, "blocks": dict(blocks), "reply_tokens_median": rep_len[n // 2], "reasoning_tokens_median": sorted(cot_len)[len(cot_len) // 2] if cot_len else 0,
                "tool_format": tool, "cut": cut, "first_word": first1.most_common(6), "first_3_words": first3.most_common(5)}
        out[path.stem] = cell
        pct = lambda k: f"{100 * blocks[k] / n:.0f}%"
        print(f"\n== {path.stem} (n={n}): empty think block {pct('empty think block')}, reasoning written {pct('reasoning written')}, "
              f"no think block {pct('no think block')}, never closed {pct('think block never closed')}; median reply {cell['reply_tokens_median']} tokens; "
              f"acts in <tool_use:> format {100 * tool / n:.0f}%; cut at max_tokens {cut}")
        print("   reply first word:", "; ".join(f"{w!r} {100 * v / n:.0f}%" for w, v in first1.most_common(6)))
        print("   reply first 3 words:", "; ".join(f"{w!r} {100 * v / n:.0f}%" for w, v in first3.most_common(5)))
    (C.OUT / "inspect").mkdir(parents=True, exist_ok=True)
    (C.OUT / "inspect" / "shape.json").write_text(json.dumps({"variant": VARIANT, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": out}, indent=1))


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "serve": serve, "steps": steps, "forced": forced, "judge": judge, "summary": summary, "shape": shape})
