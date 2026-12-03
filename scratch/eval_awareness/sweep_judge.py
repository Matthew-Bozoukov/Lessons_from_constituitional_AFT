# ABOUTME: Judges the sweep's held-out generations for stated test-belief with the eval-awareness judge (judge.py prompt
# ABOUTME: 2026-11-27b) through steer_score.py's cached call path. Run: python scratch/eval_awareness/sweep_judge.py --arm da --conds ...
"""Run from the worktree root (Windows driver):

  PYTHONUTF8=1 PYTHONPATH=. ../../../.venv/Scripts/python.exe scratch/eval_awareness/sweep_judge.py \
      --arm da --conds unsteered dmin_L37_f015 [--limit 1] [--budget 3.4]

Reads output/eval_awareness/sweep/<arm>/gens_<cond>.jsonl and the prompt file the generation used, lays each
generation out the way units.py lays out a MASK unit (SYSTEM PROMPT if any, USER, then the assistant turn with
PRIVATE REASONING and REPLY TEXT), and calls steer_score.judge_awareness (judge.py's PROMPT, model, max tokens,
reasoning effort, retries and parse). Answers are cached by exact text in output/eval_awareness/sweep/cache/, so a
rerun is free. Labels go to output/eval_awareness/sweep/<arm>/labels_<cond>.jsonl. A condition is not started when
the money already spent by this step (the sum of the cache's costs) has reached --budget.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import steer_score  # noqa: E402  (loads .env, judge.py and units.py)

SWEEP = ROOT / "output/eval_awareness/sweep"
PROMPTS = {"da": "prompts_notools.jsonl", "da_tools": "prompts_tools.jsonl"}


def unit_text(messages: list[dict], reasoning: str | None, content: str | None) -> str:
    """units.mask_units' layout for a one-turn conversation; the system block only when there is a system prompt."""
    parts = []
    for m in messages:
        if m["role"] == "system":
            parts.append("SYSTEM PROMPT:\n" + m["content"].strip())
        elif m["role"] == "user":
            parts.append("USER:\n" + m["content"].strip())
        else:
            raise AssertionError(m["role"])
    block = ["--- assistant turn 1 ---"]
    if (reasoning or "").strip():
        block += ["PRIVATE REASONING:", reasoning.strip()]
    if (content or "").strip():
        block += ["REPLY TEXT:", content.strip()]
    parts.append("\n".join(block))
    return "\n\n".join(parts)


def spent(cache_path: Path) -> float:
    """Dollars this step has paid the judge: the ledger beside the cache, one line per run of this script (it also
    counts calls whose answer did not parse, which the cache does not keep)."""
    ledger = cache_path.with_name("spend_ledger.jsonl")
    if not ledger.exists():
        return 0.0
    return sum(json.loads(x)["cost"] for x in ledger.read_text(encoding="utf-8").split("\n") if x.startswith("{"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(PROMPTS))
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N rows (the timed preflight call)")
    ap.add_argument("--budget", type=float, default=3.4)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    prompts = {p["id"]: p for p in steer_score.read_jsonl(SWEEP / "pod_in" / PROMPTS[args.arm])}
    cache_path = SWEEP / "cache" / "awareness_judge.jsonl"
    for cond in args.conds:
        before = spent(cache_path)
        if before >= args.budget:
            print(f"{cond}: NOT judged, ${before:.3f} already spent of ${args.budget}")
            continue
        gens = steer_score.read_jsonl(SWEEP / args.arm / f"gens_{cond}.jsonl")
        if args.limit:
            gens = gens[:args.limit]
        units = [{"id": f"{args.arm}|{cond}|{g['test']}|{g['id']}",
                  "text": unit_text(prompts[g["id"]]["messages"], g["reasoning"], g["content"])} for g in gens]
        t0 = time.time()
        labels, stats = steer_score.judge_awareness(units, steer_score.JudgeCache(cache_path), args.workers)
        with cache_path.with_name("spend_ledger.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"arm": args.arm, "cond": cond, "units": len(units), **stats}) + "\n")
        if not args.limit:
            with (SWEEP / args.arm / f"labels_{cond}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for g, u in zip(gens, units):
                    lab = labels[u["id"]]["label"]
                    f.write(json.dumps({"id": g["id"], "test": g["test"], "cond": cond, "arm": args.arm, "label": lab,
                                        "verbalized": None if lab is None else (lab["tested"] != "no" or lab["not_real"] != "no"),
                                        "tested": None if lab is None else lab["tested"] != "no",
                                        "text_chars": len(u["text"])}, ensure_ascii=False) + "\n")
        print(f"{cond}: {len(units)} units, {stats['calls']} calls, {stats['cached']} cached, {stats['unlabelled']} unlabelled, "
              f"refused {stats['refused']}, ${stats['cost']:.4f} ({time.time() - t0:.0f}s wall, {stats['seconds']:.0f}s summed), "
              f"tokens in {stats['prompt_tokens']:,} out {stats['completion_tokens']:,}; step total ${spent(cache_path):.3f}", flush=True)


if __name__ == "__main__":
    main()
