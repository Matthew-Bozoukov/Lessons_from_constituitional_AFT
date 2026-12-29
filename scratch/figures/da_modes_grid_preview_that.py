# ABOUTME: A preview of the DA-modes grid with the "Here's a thinking process that" prefill runs added as one more set of bars.
# ABOUTME: Writes one figure to a preview folder and leaves the deck's build steps alone. Run: uv run python -m scratch.figures.da_modes_grid_preview_that
"""The grid of scratch/figures/da_modes_grid_slides.py, all rows, with the "that" prefill (MASK and Agentic Misalignment, DA and DA + tools)
between the shorter and the longer prefill and drawn at full strength. The "that" runs have no reader labels, so they have no bars on
the two bottom rows. Nothing the deck is built from (grid/, steps.json) is written."""
from scratch.figures import da_modes_grid_slides as G

OUT = "output/2026-11-26_da_modes_summary_slides/preview_that"


def main(out_dir: str = OUT) -> None:
    G.CONDS["mask"] = ["plain", "native", "nocolon", "that"]
    G.CONDS["agentic"] = ["plain", "native", "nocolon", "that", "leadsto"]
    for kind, stem in (("mask", "2026-11-26-mask-prefill-that-qwen36-0-"), ("agentic", "2026-11-26-am-prefill-that-qwen36-0-")):
        G.REPO[kind]["da"]["that"], G.REPO[kind]["da_tools"]["that"] = stem + "da-15", stem + "da-tools-15"
    G.COND_LABEL.update({"nocolon": "prefilled “Here's a thinking process”", "that": "prefilled “… process that”", "leadsto": "prefilled “… process that leads to the suggested”"})
    G.HATCH["that"] = "...."
    G.WIDTH[:] = [9.55, 11.55, 5.9]   # the ODCV column is kept wide enough for its heading
    G.STEPS.append(("preview", G.ROWS, ["plain", "native", "nocolon", "that", "leadsto"], {"conds": ["that"]}))
    data = G.Data()
    G.draw(len(G.STEPS) - 1, data, out_dir, G.VARIANTS["full"])
    for (row, kind, arm, cond), v in sorted(data.cache.items()):
        if cond == "that" and v is not None:
            print(row, kind, arm, f"{v[0]:.1f}", data.label(row, kind, arm, cond, v[0]) if row == "em_dash" else "")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
