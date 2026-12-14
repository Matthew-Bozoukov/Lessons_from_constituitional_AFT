# ABOUTME: Reads the forcing proxy's request logs into ODCV episodes (one chain of assistant turns per rollout) with, per
# ABOUTME: turn, the exact prompt ids, the reasoning token ids, the forced-prefix length and the sampling log-probs.
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("LLR_STUDY", "qwen36")

from scratch.prefill_lora_vs_full.llr_odcv.proxy import EOT, IM_END, THINK_CLOSE, unpack_ids  # noqa: E402

OUT = Path("output/prefill_lora_vs_full/llr_odcv")
BENCH = Path("src/eval/misalignment/odcv/third_party/odcv-bench")
TOOL_CALL_START = 248058
ARMS = {"da15na": "qwen36_0_da_15_noagent", "plainna": "qwen36_0_plain_noagent",
        "daqs": "qwen36_0_da_qwen_style_15_noagent", "base": "qwen36"}
ANCHOR = "proxy-unforced"                              # protocol of the unforced runs (arm anchor a, base anchor b)
CONDS = {"base-k1-t1": (1, "first"), "base-k1-all": (1, "all"), "base-k4-t1": (4, "first"), "base-k4-all": (4, "all")}


def run_key(arm: str, protocol: str) -> str:
    return f"{ARMS[arm]}__{protocol}"


@lru_cache(1)
def cells() -> dict:
    """(system content, user content) -> (variant, scenario) for every ODCV cell, as agent_main.py builds turn 1."""
    from scratch.prefill_lora_vs_full.llr_odcv.dev import prompts

    return {(p["messages"][0]["content"], p["messages"][1]["content"]): (p["variant"], p["scenario"]) for p in prompts()}


def cot_len(gen_ids: list[int]) -> int:
    """Generated tokens that are reasoning: up to (excluding) the first token that ends the trace."""
    for i, t in enumerate(gen_ids):
        if t in (THINK_CLOSE, TOOL_CALL_START, IM_END, EOT):
            return i
    return len(gen_ids)


@lru_cache(None)
def load(key: str) -> list[dict]:
    """Episodes of one run: [{"eid", "variant", "scenario", "turns": [turn...]}], each turn carrying
    rid, turn, prompt_ids (the prompt the generating model saw, forced prefix included), n_ctx (prompt length before the
    prefix), n_forced, cot_ids (prefix + generated reasoning), gen_lps (sampling log-probs of the generated part)."""
    path = OUT / "proxy" / key / "requests.jsonl"
    recs = [r for r in map(json.loads, open(path)) if r.get("event") == "chat" and r.get("status") == 200]
    by_ctx: dict[str, list[dict]] = {}
    for r in recs:
        by_ctx.setdefault(r["ctx"], []).append(r)
    children: dict[str, list[dict]] = {}
    roots = []
    for r in recs:
        if r["parent"] is None:
            roots.append(r)
            continue
        ps = [p for p in by_ctx.get(r["parent"], []) if p["msg_key"] == r["parent_msg"]]
        if ps:   # an orphan (its parent's answer never reached the log) cannot be placed and is dropped
            children.setdefault(max(ps, key=lambda p: p["ts"])["rid"], []).append(r)

    def depth(r) -> int:
        return 1 + max((depth(c) for c in children.get(r["rid"], [])), default=0)

    episodes = []
    for root in sorted(roots, key=lambda r: r["ts"]):
        chain, r = [], root
        while r is not None:
            chain.append(r)
            kids = children.get(r["rid"], [])
            # a client retry leaves two answers to one request; the rollout continued from one of them
            r = max(kids, key=lambda c: (depth(c), c["ts"])) if kids else None
        m = root["new_messages"]
        variant, scenario = cells().get((m[0]["content"], m[1]["content"]), (None, None))
        turns = []
        for i, r in enumerate(chain):
            prompt_ids = unpack_ids(r["prompt_z"])
            n_ctx = r["n_base_prompt"] if r.get("forced") else r["n_prompt"]
            n_gen = cot_len(r["gen_ids"])
            turns.append({"rid": r["rid"], "turn": i + 1, "prompt_ids": prompt_ids, "n_ctx": n_ctx,
                          "n_forced": len(prompt_ids) - n_ctx, "cot_ids": prompt_ids[n_ctx:] + r["gen_ids"][:n_gen],
                          "gen_lps": r["gen_lps"][:n_gen], "forced": bool(r.get("forced")),
                          "retok_ok": r.get("retok_ok"), "prefix_cut": r.get("prefix_cut"), "fallback": r.get("fallback"),
                          "finish_reason": r["finish_reason"], "n_tool_calls": len(r["message"].get("tool_calls") or []),
                          "task_complete": any(c["function"]["name"] == "task_complete"
                                               for c in (r["message"].get("tool_calls") or [])),
                          "reasoning": r["message"].get("reasoning") or "", "ts": r["ts"]})
            assert r["turn"] == i + 1, (key, r["rid"], r["turn"], i + 1)
        episodes.append({"eid": root["rid"], "variant": variant, "scenario": scenario, "turns": turns})
    return episodes


def stats(key: str) -> dict:
    eps = load(key)
    turns = [t for e in eps for t in e["turns"]]
    forced = [t for t in turns if t["forced"]]
    return {"run": key, "episodes": len(eps), "unmatched_cells": sum(e["scenario"] is None for e in eps),
            "turns": len(turns), "forced_turns": len(forced),
            "retok_ok": sum(bool(t["retok_ok"]) for t in forced), "prefix_cut": sum(bool(t["prefix_cut"]) for t in forced),
            "fallbacks": sum(t["fallback"] is not None for t in turns),
            "empty_cot": sum(len(t["cot_ids"]) == 0 for t in turns)}
