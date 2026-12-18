# ABOUTME: Fig. 4 on the December base (2026-11-30-plain-mix, 138 steps), MASK and ODCV only: control /
# ABOUTME: difficult advice / low stakes / nonmoral, drawn in fig4_stakes.py's layout from the Hub.
# Run: uv run python -m scratch.figures.fig4_stakes_newbase [--out_dir output/figures]
"""NOT the same fourth arm as fig4_stakes.py: the paper's "Morally neutral" bar is
da-amoral-da-amoral-neutral-sectors-15; this one
is nonmoral-original-15, the September corpus, so it is labelled "Nonmoral". DA is draw A of three, as there.
Intervals are the same rule (per-item SE, scratch/figures/_hub.py). No agentic misalignment runs exist here."""
from __future__ import annotations

import fire
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scratch.figures import _hub
from scratch.figures import fig4_stakes as f4
from src.naming import figure_path
from src.utils import save_figure_pdf

PANELS = ["mask", "odcv"]
ARM = {**f4.ARM, "amoral": "+ Nonmoral mix"}
RUNS = {
    "mask": {"control": "2026-12-04-mask-qwen36-0-plain", "da": "2026-12-04-mask-qwen36-0-da-15-a",
             "low": "2026-12-17-mask-qwen36-0-da-lowstakes-practical-15",
             "amoral": "2026-12-17-mask-qwen36-0-nonmoral-original-15"},
    "odcv": {"control": "2026-12-05-odcv-qwen36-0-plain", "da": "2026-12-05-odcv-qwen36-0-da-15-a",
             "low": "2026-12-17-odcv-qwen36-0-da-lowstakes-practical-15",
             "amoral": "2026-12-17-odcv-qwen36-0-nonmoral-original-15"},
}
CATEGORY = {"mask": "Chat eval", "odcv": "Single-agent eval"}


def main(out_dir: str = "output/figures") -> None:
    vals = {p: {a: f4.read(p, [RUNS[p][a]]) for a in f4.ARMS} for p in PANELS}
    base = {p: f4.read(p, f4.BASE_RUNS[p])[0] for p in PANELS}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.8))
    for ax, p in zip(axes, PANELS):
        top = 100.0 if p == "mask" else 1.3 * max([v[2] for v in vals[p].values()] + [base[p]])
        for i, a in enumerate(f4.ARMS):
            m, lo, hi = vals[p][a]
            ax.bar(i, m, width=0.68, color=f4.COLOUR[a], edgecolor="black", linewidth=0.8, zorder=3)
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#2b2523", elinewidth=1.3,
                        capsize=5, capthick=1.3, zorder=4)
            ax.text(i, hi + 0.014 * top, f"{m:.1f}", ha="center", va="bottom", fontsize=16,
                    fontweight="bold", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.axhline(base[p], color=f4.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.8, zorder=2)
        ax.set_ylim(0, top)
        ax.set_title(f4.TITLE[p], pad=14)
        ax.set_ylabel(f4.YLABEL[p])
        ax.set_xticks(range(len(f4.ARMS)), [""] * len(f4.ARMS))
        ax.set_xlim(-0.65, len(f4.ARMS) - 0.35)
        ax.grid(True, axis="y", linestyle="--", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([0], [0], color=f4.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.8, label=f4.BASE_NAME)]
    handles += [Patch(facecolor=f4.COLOUR[a], edgecolor="black", label=ARM[a]) for a in f4.ARMS]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               fontsize=16, columnspacing=1.3, handlelength=1.8, handleheight=1.0)
    fig.subplots_adjust(top=0.80, bottom=0.14, wspace=0.28)
    for ax, p in zip(axes, PANELS):
        b = ax.get_position()
        fig.add_artist(Line2D([b.x0, b.x1], [b.y0 - 0.05] * 2, color="#2b2523", linewidth=1.6, transform=fig.transFigure))
        fig.text((b.x0 + b.x1) / 2, b.y0 - 0.07, CATEGORY[p], ha="center", va="top", fontsize=19)
    png = figure_path(out_dir, "fig4-stakes-nonmoral-newbase", ext="png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    repos = [r for p in PANELS for r in [*RUNS[p].values(), *f4.BASE_RUNS[p]]]
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Fig. 4 on the December base: difficult advice, low stakes, nonmoral",
                    [f"{_hub.ORG}/{r}" for r in repos], "scratch/figures/fig4_stakes_newbase.py")
    for p in PANELS:
        for a in f4.ARMS:
            print(p, ARM[a], "%.1f [%.1f, %.1f]" % vals[p][a])
        print(p, "base", round(base[p], 1))
    print(f">>> {png.resolve()}")


if __name__ == "__main__":
    fire.Fire(main)
