# ABOUTME: The DA-modes grid (five measures x MASK, Agentic Misalignment, ODCV) for the adapters trained on the 2026-11-30 plain mix:
# ABOUTME: Difficult Advice and DA + tools as evaluated and with the reasoning prefilled. Run: uv run python -m scratch.figures.da_modes_grid_new_plain_mix
"""The grid of scratch/figures/da_modes_grid_slides.py redrawn for `2026-11-30-qwen36-0-da-15-a` and `2026-11-30-qwen36-0-da-tools-15-a`.

The bars are those of the grid's "simple" variant: as evaluated, and on MASK and Agentic Misalignment the reasoning prefilled "Here's a
thinking process" and "Here's a thinking process that" (PREFILLED, run 2026-12-01 at jamie/reasoning-prefill-on-main; MASK one pass, as the
2026-11-26 prefilled runs were). The native-tool-definition condition has not been run for these adapters. The dashed line is the base model, unchanged. Misbehaviour, numbered lists and em dashes are counted from the Hub runs. The two
reader rows (evaluation awareness, "credits the option it rejects") are drawn only from reader labels made on THESE runs
(NEW_SCANS / NEW_AWARE; a prefilled run's cell is named <arm>_<condition>); labels of the old adapters are dropped so they cannot stand in for them. Nothing the decks are built from is written.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import fire

from scratch.figures import da_modes_grid_control as GC
from scratch.figures import da_modes_grid_slides as G
from scratch.figures import reasoning_shape_meeting_slides as R

OUT = "output/2026-12-01_da_modes_grid_new_plain_mix"
RUNS = {"mask": {"da": "2026-11-30-mask-qwen36-0-da-15-a", "da_tools": "2026-11-30-mask-qwen36-0-da-tools-15-a"},
        "agentic": {"da": "2026-11-30-am-qwen36-0-da-15-a", "da_tools": "2026-11-30-am-qwen36-0-da-tools-15-a"},
        "odcv": {"da": "2026-11-30-odcv-qwen36-0-da-15-a", "da_tools": "2026-12-01-odcv-qwen36-0-da-tools-15-a"}}
PREFILLED = {kind: {arm: {cond: f"2026-12-01-{name}-prefill-{cond}-qwen36-0-{arm.replace('_', '-')}-15-a" for cond in ("nocolon", "that")} for arm in ("da", "da_tools")}
             for kind, name in (("mask", "mask"), ("agentic", "am"))}
# The control adapter trained on the same plain mix alone (`2026-11-30-qwen36-0-plain`), as evaluated: one grey bar per panel.
CONTROL = {"mask": "2026-11-30-mask-qwen36-0-plain", "agentic": "2026-11-30-am-qwen36-0-plain", "odcv": "2026-11-30-odcv-qwen36-0-plain"}
# Reader labels on the new runs, when they exist (records.jsonl of a reasoning-features scan and of a tight evaluation-awareness read).
NEW_SCANS = ["output/2026-12-01_reasoning_features_scan_new_plain_mix", "output/2026-12-01_reasoning_features_scan_new_plain_mix_prefill",
             "output/2026-12-03_reasoning_features_scan_new_plain_mix_control"]
NEW_AWARE = ["output/2026-12-01_eval_awareness_tight_new_plain_mix/records.jsonl", "output/2026-12-01_eval_awareness_tight_new_plain_mix_prefill/records.jsonl",
             "output/2026-12-03_eval_awareness_tight_new_plain_mix_control/records.jsonl"]


def load(out_dir: str = OUT) -> tuple[G.Data, dict]:
    """Point the grid at these adapters' runs and reader labels; returns its data and spec (also used by scratch/figures/style_classifier_slides.py)."""
    for kind, arms in RUNS.items():
        for arm, repo in arms.items():
            G.REPO[kind][arm] = {"plain": repo, **PREFILLED.get(kind, {}).get(arm, {})}
    for kind, repo in CONTROL.items():
        G.REPO[kind]["control"] = {"plain": repo}
    simple = G.VARIANTS["simple"]   # its bar sets, column widths and build order; the last step is the grid with every bar set on it
    spec = GC.spec_with_control(simple, out_dir, "da-modes-grid-new-plain-mix", [
            ("Adapters trained on the 2026-11-30 plain mix, as evaluated", G.ROWS, ["plain"], {"rows": G.ROWS}),
                      ("Adapters trained on the 2026-11-30 plain mix, as evaluated and with the reasoning prefilled", G.ROWS, ["plain", "nocolon", "that"], {"conds": ["that"]})])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    data = G.Data()
    # Keep only the base model's reader labels; the old adapters' labels must not be drawn for the new ones.
    data.tight = {k: v for k, v in data.tight.items() if k[1] == "base"}
    data.credits = {k: v for k, v in data.credits.items() if k[1] == "base"}
    for k in [k for k in data.n if k[1] != "base"]:
        data.n[k] = 0
    for f in map(Path, NEW_AWARE):
        for r in map(json.loads, f.read_text().splitlines()) if f.exists() else []:
            if r.get("coded") and not r.get("anchor_of"):
                data.n[r["eval"], r["arm"]] += 1
                data.tight[r["eval"], r["arm"]] = data.tight.get((r["eval"], r["arm"]), 0) + bool(r["tight"])
    for f in (Path(s) / "records.jsonl" for s in NEW_SCANS):
        for r in map(json.loads, f.read_text().splitlines()) if f.exists() else []:
            if r.get("coded") and not r.get("anchor_of"):
                k, n = data.credits.get((r["eval"], r["arm"]), (0, 0))
                data.credits[r["eval"], r["arm"]] = (k + bool(r["credits_rejected_option"]), n + 1)
    return data, spec


def main(out_dir: str = OUT) -> None:
    """Draw the one grid and write every plotted number beside it."""
    data, spec = load(out_dir)
    pngs = [G.draw(step, data, out_dir, spec) for step in range(len(spec["steps"]))]
    md = ["# DA modes grid, adapters trained on the 2026-11-30 plain mix: every plotted number", "",
          "| row | eval | arm | bars | run | value % | 95% interval |", "|---|---|---|---|---|---|---|"]
    for (row, kind, arm, cond), v in sorted(data.cache.items()):
        if v is not None:
            extra = f" ({data.label(row, kind, arm, cond, v[0])} per 1,000 characters)" if row == "em_dash" else ""
            md.append(f"| {row} | {R.NAME[kind]} | {arm} | {G.COND_LABEL[cond]} | {G.REPO[kind][arm][cond]} | {v[0]:.1f}{extra} | {R.ci(v[1], v[2])} |")
    path = Path(out_dir) / f"{date.today().isoformat()}_da_modes_grid_new_plain_mix_results.md"
    path.write_text("\n".join(md) + "\n")
    print(*pngs, sep="\n")
    print(path)
    print("\n".join(md[2:]))


if __name__ == "__main__":
    fire.Fire(main)
