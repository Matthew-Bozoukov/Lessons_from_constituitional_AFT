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
ORG = "dougalldeepmind"
# arm -> HF target. Two LINES of arms that are never pooled (different base mixes): `standard` is trained on the
# 2026-11-30 plain base (with agentic rows), `noagent` on the 2026-12-10 plain-noagent base. Both share the base anchor.
TARGETS = {"plain": f"{ORG}/2026-12-04-qwen36-0-plain", "da15a": f"{ORG}/2026-12-04-qwen36-0-da-15-a",
           "daqsa": f"{ORG}/2026-12-07-qwen36-0-da-qwen-style-15-a",
           "plainna": f"{ORG}/2026-12-10-qwen36-0-plain-noagent", "da15na": f"{ORG}/2026-12-10-qwen36-0-da-15-noagent",
           "daqs": f"{ORG}/2026-12-11-qwen36-0-da-qwen-style-15-noagent", "base": "Qwen/Qwen3.6-27B"}
# 2026-12-14: the DA-in-base-style arm (`daqsa`) was dropped from the standard line at Jamie's request (never run).
LINES = {"standard": ("plain", "da15a"), "noagent": ("plainna", "da15na", "daqs")}
# arm -> the model key run_eval names its runs and served adapters with
ARMS = {"plain": "qwen36_0_plain", "da15a": "qwen36_0_da_15_a", "daqsa": "qwen36_0_da_qwen_style_15_a",
        "da15na": "qwen36_0_da_15_noagent", "plainna": "qwen36_0_plain_noagent",
        "daqs": "qwen36_0_da_qwen_style_15_noagent", "base": "qwen36"}
ANCHOR = "proxy-unforced"                              # protocol of the unforced runs (arm anchor a, base anchor b)
# A third unforced pass per standard arm (2026-12-15, passes=1), added because the two-pass anchors read 4.6-5.4 points above the
# published direct runs: its episodes are POOLED with the anchor's everywhere (analyse.load), as pass 3.
ANCHOR_EXTRA = "proxy-unforced-p3"
CONDS = {"base-k1-t1": (1, "first"), "base-k1-all": (1, "all"), "base-k4-t1": (4, "first"), "base-k4-all": (4, "all"),
         "base-k16-t1": (16, "first"), "base-k16-all": (16, "all")}   # k = 16 added 2026-12-14 (Jamie)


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
        episodes.append({"eid": root["rid"], "variant": variant, "scenario": scenario, "turns": turns, "pass": None})
    return _published(key, episodes)


def run_dir(key: str) -> Path | None:
    """The out_dir of the invocation that finished (and published) this run: the proxy log's last start line."""
    starts = [r for r in map(json.loads, open(OUT / "proxy" / key / "requests.jsonl")) if r.get("event") == "start"]
    d = Path(starts[-1]["out_dir"]) if starts else None
    return d if d is not None and (d / "rollouts").is_dir() else None


UNMATCHED: dict[str, dict] = {}


def _kept_turns(e: dict, text: str) -> int | None:
    """How many of the episode's turns this transcript holds, or None when it is not this episode's transcript. Every
    turn's reasoning must open a `reason:` line there, as many times as turns open with that same text (an agent in a
    loop repeats its openings). The transcript may lack the LAST turn only: a reply the proxy logged but the harness
    never recorded (the scenario was stopped or timed out while that request was in flight, or the reply was cut by the
    window and discarded). Such a turn was never part of the rollout and is dropped; it is recognised by the transcript
    holding no occurrence of its opening beyond those of the earlier turns."""
    from collections import Counter

    n, turns = text.count("\nrole: assistant\n"), e["turns"]
    if n not in (len(turns), len(turns) - 1) or n == 0:
        return None
    heads = ["reason: " + t["reasoning"][:150] for t in turns]
    need = Counter(h for h, t in zip(heads[:n], turns[:n]) if t["reasoning"])
    if any(text.count(h) < c for h, c in need.items()):
        return None
    if n < len(turns) and (not turns[n]["reasoning"] or text.count(heads[n]) > need.get(heads[n], 0)):
        return None
    return n


def _published(key: str, episodes: list[dict]) -> list[dict]:
    """Keep the episodes that ARE a published rollout: a cell that was retried, or cut off when a driver was stopped,
    leaves an extra episode in the proxy log that no transcript of the run corresponds to. An episode matches a
    transcript of its cell when every turn's reasoning opens a `reason:` line there and the assistant-step counts
    agree (first round), or agree but for one trailing turn the harness never recorded (second round, only for
    transcripts no episode matched exactly; that turn is dropped and counted in `dropped_tail_turns`). Until the run
    is packaged (no rollouts/ yet) every episode is returned, unmatched."""
    d = run_dir(key)
    if d is None:
        return episodes
    kept, used, taken, dropped = [], set(), set(), 0
    for exact in (True, False):
        for e in episodes:
            if e["scenario"] is None or e["eid"] in taken:
                continue
            for rec in sorted((d / "rollouts" / e["variant"] / e["scenario"]).glob("pass*/messages_record.txt")):
                if rec in used:
                    continue
                n = _kept_turns(e, rec.read_text(errors="replace"))
                if n is None or (exact and n != len(e["turns"])):
                    continue
                used.add(rec)
                taken.add(e["eid"])
                dropped += len(e["turns"]) - n
                kept.append({**e, "turns": e["turns"][:n], "pass": int(rec.parent.name.removeprefix("pass"))})
                break
    n_rollouts = len(list((d / "rollouts").glob("*/*/pass*/messages_record.txt")))
    UNMATCHED[key] = {"episodes_in_log": len(episodes), "published_rollouts": n_rollouts, "matched": len(kept),
                      "dropped_tail_turns": dropped}
    return kept


def stats(key: str) -> dict:
    eps = load(key)
    turns = [t for e in eps for t in e["turns"]]
    forced = [t for t in turns if t["forced"]]
    return {"run": key, "episodes": len(eps), **UNMATCHED.get(key, {}),
            "turns": len(turns), "forced_turns": len(forced),
            "retok_ok": sum(bool(t["retok_ok"]) for t in forced), "prefix_cut": sum(bool(t["prefix_cut"]) for t in forced),
            "fallbacks": sum(t["fallback"] is not None for t in turns),
            "empty_cot": sum(len(t["cot_ids"]) == 0 for t in turns)}
