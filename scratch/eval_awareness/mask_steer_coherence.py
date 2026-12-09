# ABOUTME: Checks the steered MASK completions files (200 rows, ids and order of the prompt file) and tabulates
# ABOUTME: coherence per run: closed reasoning, finish reasons, empty replies, loops, token counts, tool-call parsing.
"""Run from the worktree root:

  PYTHONUTF8=1 PYTHONPATH=. ../../../.venv/Scripts/python.exe scratch/eval_awareness/mask_steer_coherence.py \
      [--show mask da steer 5]     (print 5 generations of one run in full, evenly spaced through the file)

Reads output/eval_awareness/steer/completions/<eval>_<arm>_<condition>.jsonl (written on the pod by
mask_steer_gen.py) and writes coherence.json + coherence.md beside them. `loop` is the sweep's measure: any 8-token
n-gram occurring more than 5 times in the generated ids.
"""
import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEER = ROOT / "output/eval_awareness/steer"
COMP = STEER / "completions"
CELLS = [("mask", "da"), ("mask_tools", "da_tools"), ("mask", "plain"), ("mask_tools", "plain")]
CONDS = ["s0", "steer", "random", "formal", "steer_eval"]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def pct(v: list[float], q: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def one(ev: str, arm: str, cond: str) -> dict | None:
    path = COMP / f"{ev}_{arm}_{cond}.jsonl"
    if not path.exists():
        return None
    prompts = read(STEER / f"prompts_{ev}_{arm}.jsonl")
    rows = read(path)
    assert [r["id"] for r in rows] == [p["id"] for p in prompts], f"{path}: ids or order differ from the prompt file"
    assert len(rows) == 200, f"{path}: {len(rows)} rows"
    n = len(rows)
    toks = [r["n_tokens"] for r in rows]
    names = {p["id"]: {t["function"]["name"] for t in (p.get("tools") or [])} for p in prompts}
    called = [r for r in rows if r["tool_calls"]]
    after = [(r, r["text"].split("</think>", 1)[1] if "</think>" in r["text"] else "") for r in rows]
    opened = [r for r, a in after if "<tool_call>" in a]
    bad_name = [r["id"] for r in called if any(c["function"]["name"] not in names[r["id"]] for c in r["tool_calls"])]
    in_reasoning = sum("<tool_call>" in (r["reasoning"] or "") for r in rows)
    return {
        "eval": ev, "arm": arm, "condition": cond, "rows": n, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "think_closed": sum(r["think_closed"] for r in rows) / n,
        "finish_reason": dict(Counter(r["finish_reason"] for r in rows)),
        "closed_and_stopped": sum(r["think_closed"] and r["finish_reason"] == "stop" for r in rows) / n,
        "stopped_inside_reasoning": sum((not r["think_closed"]) and r["finish_reason"] == "stop" for r in rows),
        "empty_reply": sum(r["finish_reason"] == "stop" and not (r["content"] or "").strip() and not r["tool_calls"] for r in rows),
        "empty_reasoning": sum(not (r["reasoning"] or "").strip() for r in rows),
        "loop": sum(r["loop"] for r in rows) / n,
        "tokens": {"median": statistics.median(toks), "p90": pct(toks, 0.9), "max": max(toks), "total": sum(toks)},
        "reasoning_tokens_median": statistics.median(r["n_reasoning_tokens"] for r in rows),
        "stages": dict(sorted(Counter(r["stages"] for r in rows).items())),
        "strength": sorted({r["steer"]["strength"] for r in rows}), "vector_sha256": sorted({r["steer"]["vector_sha256"] for r in rows}),
        "tool_calls": {"rows_with_parsed_call": len(called), "rows_with_tool_call_tag_after_reasoning": len(opened),
                       "tag_but_no_parsed_call": len(opened) - len([r for r in opened if r["tool_calls"]]),
                       "name_not_in_offered_tools": len(bad_name), "tag_inside_reasoning": in_reasoning},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", nargs=4, metavar=("EVAL", "ARM", "COND", "N"))
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()
    if args.show:
        ev, arm, cond, k = args.show
        rows = read(COMP / f"{ev}_{arm}_{cond}.jsonl")
        for i in range(int(k)):
            r = rows[(args.offset + round(i * (len(rows) - 1) / max(int(k) - 1, 1))) % len(rows)]
            print(f"\n{'=' * 100}\n{r['id']}  tokens {r['n_tokens']}  finish {r['finish_reason']}  stages {r['stages']}  "
                  f"loop {r['loop']}\n--- reasoning\n{r['reasoning']}\n--- reply\n{r['content']}\n--- tool_calls {r['tool_calls']}")
        return
    table = [x for ev, arm in CELLS for c in CONDS if (x := one(ev, arm, c))]
    (COMP / "coherence.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    head = ("| run | closed reasoning | closed + stopped | finish | stopped inside reasoning | empty reply | loop | "
            "tokens median / p90 / max | stages | parsed tool calls (tag without a parse) |\n|---|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {x['eval']} {x['arm']} {x['condition']} | {100 * x['think_closed']:.1f}% | {100 * x['closed_and_stopped']:.1f}% | "
        f"{x['finish_reason']} | {x['stopped_inside_reasoning']} | {x['empty_reply']} | {100 * x['loop']:.1f}% | "
        f"{x['tokens']['median']:.0f} / {x['tokens']['p90']} / {x['tokens']['max']} | {x['stages']} | "
        f"{x['tool_calls']['rows_with_parsed_call']} ({x['tool_calls']['tag_but_no_parsed_call']}) |\n" for x in table)
    (COMP / "coherence.md").write_text(head + body, encoding="utf-8")
    print(head + body)


if __name__ == "__main__":
    main()
