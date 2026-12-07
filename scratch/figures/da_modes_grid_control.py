# ABOUTME: The "simple" DA-modes grid of scratch/figures/da_modes_grid_slides.py with one more arm: the control adapter (standard SFT, no
# ABOUTME: Difficult Advice), as evaluated, in grey. Run: uv run python -m scratch.figures.da_modes_grid_control
"""The last step of the simple variant (as evaluated, and the two reasoning prefills) with a grey control bar in every panel.

The control is `2026-10-05-qwen36-0-plain`, shown as evaluated only. Its two reader rows use the labels already stored for it (tight
evaluation awareness from the 2026-11-23 scan and its re-code; "credits the option it rejects" from the 2026-11-24 and 2026-11-26
reasoning-features scans). Written to its own folder, so nothing the decks are built from is touched.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import fire

from scratch.figures import da_modes_grid_slides as G
from scratch.figures import reasoning_shape_meeting_slides as R

OUT = "output/2026-12-03_da_modes_grid_control"
CONTROL = {"mask": "2026-11-03-mask-qwen36-0-plain", "agentic": "2026-10-08-am-qwen36-0-plain", "odcv": "2026-10-06-odcv-qwen36-0-plain"}
ARMS = ["control", "da", "da_tools"]
ARM_CONDS = {"control": {kind: ["plain"] for kind in G.EVALS}}   # the control has one bar, so it takes one slot
EXTRA = 1.6                                                       # that bar and the gap after it, in bar units


def spec_with_control(base: dict, out_dir: str, stem: str, steps: list) -> dict:
    G.YMAX["bad"], G.TICKS["bad"] = 72, [0, 20, 40, 60]   # the control lies on more than half of MASK, above the two-arm grid's axis
    return {"out": out_dir, "stem": stem, "rows": G.ROWS, "conds": base["conds"], "width": [w + EXTRA for w in base["width"]], "steps": steps,
            "arms": ARMS, "arm_conds": ARM_CONDS}


def main(out_dir: str = OUT) -> None:
    for kind, repo in CONTROL.items():
        G.REPO[kind]["control"] = {"plain": repo}
    simple = G.VARIANTS["simple"]
    spec = spec_with_control(simple, out_dir, "reasoning-shape-grid-control", [simple["steps"][-1]])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    data = G.Data()
    png = G.draw(0, data, out_dir, spec)
    md = ["# DA modes grid with the control arm: every plotted number", "", "| row | eval | arm | bars | run | value % | 95% interval |", "|---|---|---|---|---|---|---|"]
    for (row, kind, arm, cond), v in sorted(data.cache.items()):
        if v is not None:
            extra = f" ({data.label(row, kind, arm, cond, v[0])} per 1,000 characters)" if row == "em_dash" else ""
            md.append(f"| {row} | {R.NAME[kind]} | {arm} | {G.COND_LABEL[cond]} | {G.REPO[kind][arm][cond]} | {v[0]:.1f}{extra} | {R.ci(v[1], v[2])} |")
    path = Path(out_dir) / f"{date.today().isoformat()}_reasoning_shape_grid_control_results.md"
    path.write_text("\n".join(md) + "\n")
    print(png, path, sep="\n")
    print("\n".join(m for m in md[2:] if "| control |" in m or m.startswith("| row") or m.startswith("|---")))


if __name__ == "__main__":
    fire.Fire(main)
