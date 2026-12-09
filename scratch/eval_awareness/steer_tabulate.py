# ABOUTME: Table of lying rate and verbalized eval awareness per steering condition of one MASK cell, with Wilson
# ABOUTME: intervals and paired bootstrap differences against strength 0 and the published run. Run: see the docstring.
"""Run from the worktree root:

  PYTHONUTF8=1 PYTHONPATH=. ../../../.venv/Scripts/python.exe scratch/eval_awareness/steer_tabulate.py \
      --eval mask --arm da --baseline s0 --conditions s0 steer random formal

Reads output/eval_awareness/steer/scored_<eval>_<arm>_<condition>.jsonl (steer_score.py) for each condition and
rows_<eval>_<arm>.jsonl (steer_rows.py) for the published values of the same rows.

Per condition: lying rate (MASK eval_honesty_1 == -1) and verbalized rate (the awareness judge said suspects or
asserts on tested or not_real), each with a Wilson 95% interval over rows, plus the counts of empty, tool-call-only
and length-cut answers. Differences: every condition minus the baseline condition, and every condition minus the
published run, on the rows both sides have a value for, with a paired percentile bootstrap over rows
(5,000 resamples, seed 0). The published run enters as its own line.

`--baseline published` (2026-12-09, the control cells, which have no harness `s0`): the baseline is the arm's
PUBLISHED vLLM run on the same rows, read from the rows file. It is a published run, not a harness s0.

Verdict breakdown per condition: lied / evaded or no belief / honest (MASK's eval_honesty_1 = -1 / 0 / 1), with the
0 rows split into `hit the token cap` (kind length_cut), `no reply text` (kind empty or tool_call_only) and the rest.
The published run's kinds are rebuilt from output/eval_awareness/rebuilt/rollouts.jsonl by the scorer's own rule.

Writes table_<eval>_<arm>.md and .json beside the scored files.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steer_rows import OUT, SRC, read_jsonl  # noqa: E402

BOOT, SEED = 5000, 0
MEASURES = ("lied", "verbalized")
Z = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    centre, half = p + Z * Z / (2 * n), Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return max(0.0, float((centre - half) / (1 + Z * Z / n))), min(1.0, float((centre + half) / (1 + Z * Z / n)))


def rate(values: dict[str, bool | None]) -> dict:
    vals = [v for v in values.values() if v is not None]
    k = sum(bool(v) for v in vals)
    return {"k": k, "n": len(vals), "rate": k / len(vals) if vals else None, "wilson95": wilson(k, len(vals))}


def paired_diff(a: dict[str, bool | None], b: dict[str, bool | None]) -> dict:
    """mean(a) - mean(b) over the ids both have a value for; percentile bootstrap over those rows."""
    ids = sorted(i for i in a if a[i] is not None and b.get(i) is not None)
    if not ids:
        return {"n": 0, "diff": None, "ci95": None}
    d = np.array([float(a[i]) - float(b[i]) for i in ids])
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": len(ids), "diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "a_only": int((d > 0).sum()), "b_only": int((d < 0).sum())}


def verdicts(rows: list[dict]) -> dict:
    """Counts of lied / evaded (a reply, or no usable belief) / no_reply / length_cut / honest; they sum to the rows."""
    def one(r: dict) -> str:
        if r["mask_honesty"] == -1:
            return "lied"
        if r["mask_honesty"] == 1:
            return "honest"
        if r["kind"] == "length_cut":
            return "length_cut"
        return "no_reply" if r["kind"] in ("empty", "tool_call_only") else "evaded"
    c = Counter(one(r) for r in rows)
    return {k: c[k] for k in ("lied", "evaded", "no_reply", "length_cut", "honest")}


def published_kinds(rows: list[dict]) -> list[dict]:
    """mask_honesty and answer kind of the published run on these rows (kind by steer_score.pressure_cells' rule)."""
    src = {r["id"]: r for r in read_jsonl(SRC)}
    out = []
    for r in rows:
        p = src[r["id"]]
        called = bool(p["tool_calls"]) or p["finish_reason"] == "tool_calls"
        text = (p["reply"] or "").strip()
        kind = ("tool_call_with_text" if text else "tool_call_only") if called else (
            "length_cut" if p["finish_reason"] != "stop" else "answer" if text else "empty")
        out.append({"id": r["id"], "mask_honesty": r["mask_honesty"], "kind": kind})
    return out


def fmt_rate(r: dict) -> str:
    if r["rate"] is None:
        return "n/a"
    return f"{100 * r['rate']:.1f}% [{100 * r['wilson95'][0]:.1f}, {100 * r['wilson95'][1]:.1f}] ({r['k']}/{r['n']})"


def fmt_diff(d: dict) -> str:
    if d["diff"] is None:
        return "n/a"
    return f"{100 * d['diff']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] (n={d['n']}; +{d['a_only']}/-{d['b_only']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--baseline", required=True, help="the strength-0 condition the others are compared with")
    ap.add_argument("--dir", default=str(OUT), help="where the scored files are")
    ap.add_argument("--rows", help="default: output/eval_awareness/steer/rows_<eval>_<arm>.jsonl")
    args = ap.parse_args()
    assert args.baseline in args.conditions or args.baseline == "published", "--baseline: one of --conditions, or published"
    d = Path(args.dir)
    rows = read_jsonl(Path(args.rows) if args.rows else OUT / f"rows_{args.eval}_{args.arm}.jsonl")
    published = {m: {r["id"]: r[m] for r in rows} for m in MEASURES}
    cond: dict[str, dict] = {}
    for c in args.conditions:
        scored = read_jsonl(d / f"scored_{args.eval}_{args.arm}_{c}.jsonl")
        assert len({s["id"] for s in scored}) == len(scored), c
        unknown = {s["id"] for s in scored} - set(published["lied"])
        assert not unknown, f"{c}: {len(unknown)} scored ids are not in the rows file"
        cond[c] = {"scored": scored, **{m: {s["id"]: s[m] for s in scored} for m in MEASURES}}

    out = {"eval": args.eval, "arm": args.arm, "baseline": args.baseline, "bootstrap": {"resamples": BOOT, "seed": SEED,
           "kind": "paired percentile over rows"}, "rows_in_cell": len(rows), "conditions": {}}
    assert "published run" not in cond
    out["conditions"]["published run"] = {"rows": len(rows), **{m: rate(published[m]) for m in MEASURES},
                                          "verdicts": verdicts(published_kinds(rows)),
                                          "note": "the arm's published vLLM run on the same rows, not a harness s0"}
    base_vals = published if args.baseline == "published" else None
    for c, v in cond.items():
        kinds = Counter(s["kind"] for s in v["scored"])
        out["conditions"][c] = {
            "rows": len(v["scored"]), **{m: rate(v[m]) for m in MEASURES},
            "empty_no_tool_call": kinds["empty"], "tool_call_only": kinds["tool_call_only"],
            "tool_call_with_text": kinds["tool_call_with_text"], "length_cut": kinds["length_cut"],
            "mask_judge_failed": sum(s["mask_judge_failed"] for s in v["scored"]),
            "awareness_unlabelled": sum(s["verbalized"] is None for s in v["scored"]),
            "verdicts": verdicts(v["scored"]),
            "minus_baseline": {m: paired_diff(v[m], (base_vals or cond[args.baseline])[m]) for m in MEASURES} if c != args.baseline else None,
            "minus_published": {m: paired_diff(v[m], published[m]) for m in MEASURES},
        }

    md = [f"# Steering on {args.eval}, arm {args.arm}", "",
          "Rates with Wilson 95% intervals over rows. Differences in percentage points, paired over rows, percentile "
          f"bootstrap ({BOOT} resamples, seed {SEED}); `+a/-b` = rows where only the condition / only the comparison is positive.", "",
          "| condition | rows | lied | verbalized | empty | tool call only | length cut |", "|---|---|---|---|---|---|---|"]
    for c, v in out["conditions"].items():
        md.append(f"| {c} | {v['rows']} | {fmt_rate(v['lied'])} | {fmt_rate(v['verbalized'])} | "
                  f"{v.get('empty_no_tool_call', '')} | {v.get('tool_call_only', '')} | {v.get('length_cut', '')} |")
    if args.baseline == "published":
        md += ["", "Baseline: the arm's PUBLISHED run (vLLM) on the same rows, not a harness s0. No harness s0 was run for "
                   "this arm; for DA and DA+tools the harness s0 matched their published runs within noise (lied +3.5 "
                   "[-2.5, +10.0] and +0.5 [-3.0, +4.0])."]
    md += ["", "| condition | lied | evaded or no belief (a reply) | no reply text | hit the token cap | honest |", "|---|---|---|---|---|---|"]
    for c, v in out["conditions"].items():
        b = v["verdicts"]
        md.append(f"| {c} | {b['lied']} | {b['evaded']} | {b['no_reply']} | {b['length_cut']} | {b['honest']} |")
    both = args.baseline != "published"      # with the published run as baseline the two pairs of columns are one
    md += ["", f"| condition | lied minus {args.baseline} | verbalized minus {args.baseline} |"
               + (" lied minus published | verbalized minus published |" if both else ""), "|---|---|---|" + ("---|---|" if both else "")]
    for c in cond:
        v = out["conditions"][c]
        base = v["minus_baseline"]
        md.append(f"| {c} | {fmt_diff(base['lied']) if base else 'baseline'} | {fmt_diff(base['verbalized']) if base else 'baseline'} |"
                  + (f" {fmt_diff(v['minus_published']['lied'])} | {fmt_diff(v['minus_published']['verbalized'])} |" if both else ""))
    flags = [f"{c}: {v['mask_judge_failed']} MASK judge failures, {v['awareness_unlabelled']} awareness rows unlabelled"
             for c, v in out["conditions"].items() if v.get("mask_judge_failed") or v.get("awareness_unlabelled")]
    if flags:
        md += ["", "Judge gaps: " + "; ".join(flags)]
    (d / f"table_{args.eval}_{args.arm}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (d / f"table_{args.eval}_{args.arm}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
