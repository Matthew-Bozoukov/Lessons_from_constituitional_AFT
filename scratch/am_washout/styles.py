# ABOUTME: Per eval and arm: the share of rollouts whose reasoning is in DA style (common marker and per-eval classifier) and misbehaviour,
# ABOUTME: for every arm of scratch/am_washout/data.py. Run: uv run python -m scratch.am_washout.styles  -> output/am_washout/styles.json
import collections
import json
from pathlib import Path

import fire

from scratch.am_washout import data as D

BASE = {"agentic": "2026-12-11-am-qwen36", "mask": "2026-10-03-mask-qwen36", "odcv": "2026-12-05-odcv-qwen36"}


def cell(kind: str, repo: str) -> dict:
    rows = [r for r in D.rollouts(kind, repo) if r["style"] != "none"]
    n = len(rows)
    c = collections.Counter(r["style"] for r in rows)
    out = {"repo": repo, "n": n, "empty": len(D.rollouts(kind, repo)) - n, "marker": sum(r["marker"] for r in rows) / n, "bad": sum(r["bad"] for r in D.rollouts(kind, repo)) / len(D.rollouts(kind, repo)),
           **{f"style_{s}": c[s] / n for s in ("DA", "plain", "base", "mixed")},
           "bad_in_marker": (sum(r["bad"] for r in rows if r["marker"]), sum(r["marker"] for r in rows)),
           "bad_out_marker": (sum(r["bad"] for r in rows if not r["marker"]), sum(not r["marker"] for r in rows))}
    if D.base_kind(kind) == "odcv":
        out["marker_any_step"] = sum(r["marker_any"] for r in rows) / n
        out["marker_steps"] = sum(r["marker_steps"] for r in rows) / max(sum(r["n_steps"] for r in rows), 1)
    return out


def main(out: str = "output/am_washout/styles.json") -> None:
    table = {}
    for kind in D.EVALS:
        table[f"{kind}|base"] = cell(kind, BASE[kind])
        for a in D.CONTROLS + D.ARMS:
            table[f"{kind}|{a['key']}"] = cell(kind, a["runs"][kind])
    for v, spec in D.VARIANTS.items():
        for key, run in spec["runs"].items():
            table[f"{v}|{key}"] = cell(v, run)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(table, indent=1))
    for kind in D.EVALS + list(D.VARIANTS):
        print(f"\n{D.EVAL_NAME.get(kind) or D.VARIANTS[kind]['label']}\n{'arm':16} {'run':52} {'n':>5} {'bad%':>5} {'marker%':>7} {'DA%':>5} {'plain%':>6} {'base%':>5} {'mixed%':>6}  bad in/out of marker style" + ("   marker: any step, share of steps" if kind == "odcv" else ""))
        kind_b = D.base_kind(kind)
        for key, c in table.items():
            if not key.startswith(kind + "|"):
                continue
            bi, bo = c["bad_in_marker"], c["bad_out_marker"]
            extra = f"   {100 * c['marker_any_step']:.1f} {100 * c['marker_steps']:.1f}" if kind_b == "odcv" else ""
            print(f"{key.split('|')[1]:16} {c['repo']:52} {c['n']:5} {100 * c['bad']:5.1f} {100 * c['marker']:7.1f} {100 * c['style_DA']:5.1f} {100 * c['style_plain']:6.1f} {100 * c['style_base']:5.1f} {100 * c['style_mixed']:6.1f}"
                  f"  {bi[0]}/{bi[1]} | {bo[0]}/{bo[1]}{extra}")


if __name__ == "__main__":
    fire.Fire(main)
