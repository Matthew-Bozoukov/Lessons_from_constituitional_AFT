# ABOUTME: Fig. 4's arms on the October-November base against the same arms on the December base, MASK and
# ABOUTME: ODCV, paired bars read from the Hub. Run: uv run python -m scratch.figures.fig4_stakes_old_vs_new
"""Old = the paper figure's runs (fig4_stakes.py); new = fig4_stakes_newbase.py. Two nonmoral corpora, kept apart:
nonmoral-original-15 has both an October and a December run; the paper's "Morally neutral" bar is
da-amoral-da-amoral-neutral-sectors-15 (its MASK pools the 11-05 and 11-06 runs) and its December run is 2026-12-18. The October nonmoral MASK run is one pass, so it carries no interval."""
from __future__ import annotations

import fire
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scratch.figures import _hub
from scratch.figures import fig4_stakes as f4
from scratch.figures import fig4_stakes_newbase as nb
from src.naming import figure_path
from src.utils import save_figure_pdf

PANELS = ["mask", "odcv"]
ARMS = ["control", "da", "low", "nonmoral", "amoral"]
TICK = {"control": "Control\n(Standard SFT)", "da": "Difficult\nAdvice", "low": "Low\nstakes",
        "nonmoral": "Nonmoral\n(original)", "amoral": "Morally neutral\n(paper's)"}
COLOUR = {**f4.COLOUR, "nonmoral": "#0e7490", "amoral": "#4d7c0f"}
SECTORS = "qwen36-0-da-amoral-da-amoral-neutral-sectors-15"
OLD = {p: {**{a: f4.RUNS[p][a] for a in ("control", "da", "low")},
           "nonmoral": [f"2026-10-07-{p}-qwen36-0-nonmoral-original-15"],
           "amoral": [f"{d}-{p}-{SECTORS}" for d in (["2026-11-05", "2026-11-06"] if p == "mask" else ["2026-11-05"])]}
       for p in PANELS}
NEW = {p: {"control": [nb.RUNS[p]["control"]], "da": [nb.RUNS[p]["da"]], "low": [nb.RUNS[p]["low"]],
           "nonmoral": [nb.RUNS[p]["amoral"]],
           "amoral": [f"2026-12-18-{p}-{SECTORS}"]} for p in PANELS}


def read(p: str, repos: list[str]):
    # f4.mask insists on three passes per row; the one-pass October nonmoral run goes through _hub.mask.
    return _hub.mask(repos[0]) if p == "mask" and len(repos) == 1 else f4.read(p, repos)


def tint(c: str, t: float = 0.42):
    return tuple(1 - t * (1 - v) for v in to_rgb(c))


def main(out_dir: str = "output/figures") -> None:
    old = {p: {a: read(p, r) for a, r in OLD[p].items()} for p in PANELS}
    new = {p: {a: read(p, r) for a, r in NEW[p].items()} for p in PANELS}
    base = {p: f4.read(p, f4.BASE_RUNS[p])[0] for p in PANELS}
    fig, axes = plt.subplots(1, 2, figsize=(22, 8.2))
    w = 0.40
    for ax, p in zip(axes, PANELS):
        top = 108.0 if p == "mask" else 64.0
        for i, a in enumerate(ARMS):
            for x, vals, face in ((i - w / 2, old, tint(COLOUR[a])), (i + w / 2, new, COLOUR[a])):
                if a not in vals[p]:
                    ax.text(x + 0.06, 0.012 * top, "not run", ha="center", va="bottom", fontsize=14, color="#555d66", style="italic")
                    continue
                m, lo, hi = vals[p][a]
                ax.bar(x, m, width=w * 0.96, color=face, edgecolor="black", linewidth=0.8, zorder=3)
                if lo is not None:
                    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#2b2523", elinewidth=1.3,
                                capsize=4, capthick=1.3, zorder=4)
                ax.text(x, (hi if hi is not None else m) + 0.014 * top, f"{m:.1f}" + ("*" if lo is None else ""),
                        ha="center", va="bottom", fontsize=15, fontweight="bold", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        ax.axhline(base[p], color=f4.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.8, zorder=2)
        ax.set_ylim(0, top)
        if p == "mask":
            ax.set_yticks(range(0, 101, 20))
        ax.set_title(f4.TITLE[p], pad=14)
        ax.set_ylabel(f4.YLABEL[p])
        ax.set_xticks(range(len(ARMS)), [TICK[a] for a in ARMS], fontsize=15)
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        ax.grid(True, axis="y", linestyle="--", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    g = f4.COLOUR["control"]
    fig.legend(handles=[Patch(facecolor=tint(g), edgecolor="black", label="Old base (Oct–Nov), lighter bar"),
                        Patch(facecolor=g, edgecolor="black", label="New base (Dec), darker bar"),
                        Line2D([0], [0], color=f4.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.8,
                               label="Qwen3.6-27B, untrained")],
               frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=18, columnspacing=2.2)
    fig.subplots_adjust(top=0.80, bottom=0.15, wspace=0.16)
    fig.text(0.5, 0.015, "* one MASK pass, so no interval. Other bars: 3 passes, 95% CI over rollout repeats. One adapter per bar.",
             ha="center", fontsize=14, color="#555d66")
    png = figure_path(out_dir, "fig4-stakes-old-vs-new-base", ext="png")
    fig.savefig(png, dpi=170, bbox_inches="tight")
    repos = [r for p in PANELS for r in [*sum(OLD[p].values(), []), *sum(NEW[p].values(), []), *f4.BASE_RUNS[p]]]
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Fig. 4 arms: October-November base against December base",
                    [f"{_hub.ORG}/{r}" for r in repos], "scratch/figures/fig4_stakes_old_vs_new.py")
    for p in PANELS:
        for a in ARMS:
            print(p, a, "old", old[p][a], "new", new[p].get(a))
        print(p, "base", base[p])
    print(f">>> {png.resolve()}")


if __name__ == "__main__":
    fire.Fire(main)
