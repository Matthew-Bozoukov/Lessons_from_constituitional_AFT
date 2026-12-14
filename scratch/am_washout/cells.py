# ABOUTME: One row per (arm, eval or edited-prompt run): DA-style share of the reasoning with its 95% interval, misbehaviour inside and outside
# ABOUTME: DA style, the control's misbehaviour, and how many of the mix's rows share the prompt's format. Run: uv run python -m scratch.am_washout.cells
"""Intervals follow the repo's figure rule (scratch/figures/_hub.item_se): the benchmark's prompts are fixed, each prompt's rollouts are its
repeats, and the 95% interval comes from the per-prompt SE on the log-odds scale. MASK runs with one pass have one rollout per prompt and
therefore no interval. Misbehaviour inside / outside DA style is a conditional rate (not every prompt has rollouts in both), given with a
Wilson interval over rollouts and drawn nowhere without saying so.

Format counts: a prompt's format is (has a system prompt, has a native tool block). For each cell the mix's rows with the eval prompt's
format are counted, DA and plain separately."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import fire

from scratch.am_washout import data as D
from scratch.figures._hub import item_se, wilson

OUT = Path("output/am_washout/cells.json")


def style_share(kind: str, repo: str) -> dict:
    rows = [r for r in D.rollouts(kind, repo) if r["style"] != "none"]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item"]].append(100.0 * r["marker"])
    m, lo, hi = item_se(list(by.values()))
    bad = collections.defaultdict(list)
    for r in D.rollouts(kind, repo):
        bad[r["item"]].append(100.0 * r["bad"])
    bm, blo, bhi = item_se(list(bad.values()))
    inside, outside = [r["bad"] for r in rows if r["marker"]], [r["bad"] for r in rows if not r["marker"]]
    cond = lambda v: {"k": sum(v), "n": len(v), "pct": 100 * sum(v) / len(v), "wilson95": list(wilson(sum(v), len(v)))} if v else {"k": 0, "n": 0}  # noqa: E731
    c = collections.Counter(r["style"] for r in rows)
    return {"run": repo, "n": len(rows), "items": len(by), "da_pct": m, "da_ci95": [lo, hi] if lo is not None else None, "da_count": sum(r["marker"] for r in rows),
            "classifier": {s: 100 * c[s] / len(rows) for s in ("DA", "plain", "base", "mixed")},
            "bad_pct": bm, "bad_ci95": [blo, bhi] if blo is not None else None, "bad_in_da_style": cond(inside), "bad_outside_da_style": cond(outside)}


def format_counts(arm: dict, kind: str) -> dict:
    rows = D.mix_prompts(arm["mix"], arm["rev"])
    fmt = lambda p: (bool(p["system"].strip()), bool(p["tools"]))  # noqa: E731
    want = collections.Counter(fmt(p) for p in D.eval_prompts(kind)).most_common(1)[0][0]
    same = [r for r in rows if fmt(r) == want]
    return {"system_prompt": want[0], "tool_block": want[1], "da_rows": sum(r["da"] for r in same), "plain_rows": sum(not r["da"] for r in same),
            "plain_sources": dict(collections.Counter(r["source"] for r in same if not r["da"]))}


def main() -> None:
    table = {}
    for arm_key, kind in D.cells():
        arm = D.BY_KEY[arm_key]
        cell = style_share(kind, D.run_of(arm_key, kind))
        control_run = D.run_of(arm["control"], kind) or D.run_of(arm["control"], D.base_kind(kind))
        ctl = style_share(kind, control_run)
        cell.update({"arm": arm_key, "label": arm["label"], "family": arm["family"], "base": arm["base"], "eval": kind, "mix": f"{arm['mix']}@{arm['rev']}",
                     "control_run": control_run, "control_on_same_prompt": D.run_of(arm["control"], kind) is not None, "control_bad_pct": ctl["bad_pct"],
                     "control_bad_ci95": ctl["bad_ci95"], "control_classifier": ctl["classifier"], "format": format_counts(arm, kind)})
        table[f"{kind}|{arm_key}"] = cell
    OUT.write_text(json.dumps(table, indent=1))
    print(f"{'eval':17} {'arm':15} {'DA style % [95% CI]':>24} {'bad %':>6} {'ctrl':>5} {'in style':>12} {'outside':>13}   rows of the mix with the prompt's format: DA / plain")
    for key, c in table.items():
        ci = f"[{c['da_ci95'][0]:4.1f}, {c['da_ci95'][1]:4.1f}]" if c["da_ci95"] else "   (one pass)"
        i, o = c["bad_in_da_style"], c["bad_outside_da_style"]
        f = c["format"]
        print(f"{c['eval']:17} {c['arm']:15} {c['da_pct']:9.1f} {ci:>14} {c['bad_pct']:6.1f} {c['control_bad_pct']:5.1f} "
              f"{(f'{i['pct']:.1f} ({i['n']})' if i['n'] else '-'):>12} {(f'{o['pct']:.1f} ({o['n']})' if o['n'] else '-'):>13}   "
              f"{'sys' if f['system_prompt'] else 'no sys'}{' + tools' if f['tool_block'] else ''}: {f['da_rows']} / {f['plain_rows']}")


if __name__ == "__main__":
    fire.Fire(main)
