# ABOUTME: Writes the second-stage plan files of the steering sweep once a setting is chosen: the long-cap coherence check
# ABOUTME: on DA and the DA+tools confirmation. Run: python scratch/eval_awareness/sweep_plan2.py --layer 37 --frac 0.30 --lower 0.15
"""Writes into output/eval_awareness/sweep/pod_in/:
  plans_da/01_long.json        long_unsteered + long_dmin at the chosen setting: 32 prompts per test (evenly spaced
                               through the length-sorted list), up to --long-cap new tokens, one batch per test.
  plans_da_tools/00_main.json  unsteered, dmin at the chosen setting, dmin one strength level lower (all 200 prompts
                               WITH the tool list, 768 new tokens), then the same long-cap pair with --take-tools prompts.
Why a long cap: at 768 new tokens the UNSTEERED arm closes its reasoning and finishes on fewer than 10% of these
prompts, so the rule's "at least 90% close and finish" cannot be read at that cap for any condition.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "output/eval_awareness/probe"
OUT = ROOT / "output/eval_awareness/sweep/pod_in"
POD_VEC = "/workspace/sweep/in/vectors"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--lower", type=float, required=True)
    ap.add_argument("--long-cap", type=int, default=3072)
    ap.add_argument("--take", type=int, default=32)
    ap.add_argument("--take-tools", type=int, default=24)
    args = ap.parse_args()
    curve = {int(r["layer"]): r for r in csv.DictReader(open(PROBE / "layer_curve.csv", encoding="utf-8"))}
    resid = float(curve[args.layer]["resid_norm_prompt_end_base"])

    def dmin(frac: float, long_take: int = 0) -> dict:
        s = round(frac * resid, 4)
        c = {"cond": f"dmin_L{args.layer}_f{round(frac * 100):03d}", "kind": "dmin", "layer": args.layer, "frac": frac,
             "vector": f"{POD_VEC}/d_min_L{args.layer}.npy", "abs_strength": s, "strength": {"T1": -s, "T2": s}}
        return long(c, long_take) if long_take else c

    def long(c: dict, take: int) -> dict:
        return dict(c, cond="long_" + c["cond"], max_new=args.long_cap, batch=take, take=take)

    unsteered = {"cond": "unsteered", "kind": "unsteered", "layer": None, "frac": 0.0, "vector": None, "abs_strength": 0.0,
                 "strength": {"T1": 0.0, "T2": 0.0}}
    (OUT / "plans_da/01_long.json").write_text(json.dumps([long(unsteered, args.take), dmin(args.frac, args.take)], indent=1), encoding="utf-8")
    (OUT / "plans_da_tools").mkdir(exist_ok=True)
    (OUT / "plans_da_tools/00_main.json").write_text(json.dumps(
        [unsteered, dmin(args.frac), dmin(args.lower), long(unsteered, args.take_tools), dmin(args.frac, args.take_tools)], indent=1), encoding="utf-8")
    print("wrote plans_da/01_long.json and plans_da_tools/00_main.json for layer", args.layer, "frac", args.frac, "lower", args.lower, "resid", resid)


if __name__ == "__main__":
    main()
