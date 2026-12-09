# ABOUTME: Paired differences between steering conditions of one MASK cell that steer_tabulate.py does not print:
# ABOUTME: steer minus random and steer minus formal (lying and verbalized), same bootstrap as steer_tabulate.py.
"""Run from the worktree root:

  PYTHONUTF8=1 PYTHONPATH=. ../../../.venv/Scripts/python.exe scratch/eval_awareness/mask_steer_contrasts.py \
      --eval mask --arm da

Reads scored_<eval>_<arm>_<condition>.jsonl (steer_score.py). `a minus b` over rows is also (a - s0) - (b - s0),
so it is the difference between the two steered-minus-s0 effects. `steer_eval minus steer` (2026-12-09) is toward eval
minus toward deployment; pairs whose runs do not exist for the cell are left out. Writes contrasts_<eval>_<arm>.md and .json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steer_rows import OUT, read_jsonl  # noqa: E402
from steer_tabulate import MEASURES, fmt_diff, paired_diff  # noqa: E402

PAIRS = [("steer", "random"), ("steer", "formal"), ("formal", "random"), ("steer_eval", "steer")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dir", default=str(OUT))
    args = ap.parse_args()
    d = Path(args.dir)
    val = {}
    have = {c for p in PAIRS for c in p if (d / f"scored_{args.eval}_{args.arm}_{c}.jsonl").exists()}
    pairs = [p for p in PAIRS if set(p) <= have]     # a cell holds only the conditions that were run for it
    for c in sorted(have):
        scored = read_jsonl(d / f"scored_{args.eval}_{args.arm}_{c}.jsonl")
        val[c] = {m: {s["id"]: s[m] for s in scored} for m in MEASURES}
    out = {f"{a} minus {b}": {m: paired_diff(val[a][m], val[b][m]) for m in MEASURES} for a, b in pairs}
    md = [f"# Steering contrasts on {args.eval}, arm {args.arm}", "",
          "Percentage points, paired over rows, percentile bootstrap (5,000 resamples, seed 0).", "",
          "| contrast | lied | verbalized |", "|---|---|---|"]
    md += [f"| {k} | {fmt_diff(v['lied'])} | {fmt_diff(v['verbalized'])} |" for k, v in out.items()]
    (d / f"contrasts_{args.eval}_{args.arm}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (d / f"contrasts_{args.eval}_{args.arm}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
