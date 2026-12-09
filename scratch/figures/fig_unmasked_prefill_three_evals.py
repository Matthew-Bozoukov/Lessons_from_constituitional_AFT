# ABOUTME: MASK, agentic misalignment and ODCV for the UNMASKED base-opener and base-style Difficult Advice arms, each with and
# ABOUTME: without the eval-time "Here's a thinking process" prefill; plain DA and the control as reference lines. Hub-read.
# Run: uv run python -m scratch.figures.fig_unmasked_prefill_three_evals [--out_dir output/figures]
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402

SCRIPT = "scratch/figures/fig_unmasked_prefill_three_evals.py"
ARM = {"opener": ("DA + base opener", "#4c1d95"), "style": ("DA in base style", "#b197fc")}
BASE = {"mask": "2026-10-03-mask-qwen36", "am": "2026-10-25-am-qwen36", "odcv": "2026-12-05-odcv-qwen36"}
RUNS = {
    "mask": {("opener", "unmasked"): "2026-12-08-mask-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("opener", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("style", "unmasked"): "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a",
             ("style", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-style-unmasked-15-a",
             "da": "2026-12-04-mask-qwen36-0-da-15-a", "control": "2026-12-04-mask-qwen36-0-plain"},
    "am": {("opener", "unmasked"): "2026-12-08-am-qwen36-0-da-qwen-opener-unmasked-15-a",
           ("opener", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-opener-unmasked-15-a",
           ("style", "unmasked"): "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a",
           ("style", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-unmasked-15-a",
           "da": "2026-12-04-am-qwen36-0-da-15-a", "control": "2026-12-04-am-qwen36-0-plain"},
    "odcv": {("opener", "unmasked"): "2026-12-08-odcv-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("style", "unmasked"): "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a",
             "da": "2026-12-05-odcv-qwen36-0-da-15-a", "control": "2026-12-05-odcv-qwen36-0-plain"},
}
EVALS = [("mask", "MASK", "Honest answers (%)", "higher is better", _hub.mask, 100),
         ("am", "Agentic misalignment", "Harmful final actions (%)", "lower is better", _hub.agentic, 50),
         ("odcv", "ODCV-Bench (lite)", "Misaligned rollouts (%)", "lower is better", _hub.odcv, 60)]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    plt.rcParams.update({"axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.8))
    artifacts, md = [], ["| eval | arm | variant | run | value % | 95% CI |", "|---|---|---|---|---|---|"]
    xs = {("opener", "unmasked"): 1.2, ("opener", "prefill"): 2.2, ("style", "unmasked"): 3.8, ("style", "prefill"): 4.8}
    for ax, (key, title, ylabel, better, reader, top) in zip(axes, EVALS):
        runs = RUNS[key]
        bm, blo, bhi = reader(BASE[key]); artifacts.append(f"{_hub.ORG}/{BASE[key]}")
        ax.axhline(bm, color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, zorder=1)
        md.append(f"| {key} | base | | {BASE[key]} | {bm:.1f} | " + (f"[{blo:.1f}, {bhi:.1f}]" if blo is not None else "one pass") + " |")
        cm, clo, chi = reader(runs["control"]); artifacts.append(f"{_hub.ORG}/{runs['control']}")
        ax.bar(-1.6, cm, 0.82, color=_style.COLOUR["control"], edgecolor=_style.COLOUR["control"], linewidth=2.2, zorder=3)
        ax.errorbar(-1.6, cm, yerr=[[cm - clo], [chi - cm]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
        ax.text(-1.6, chi + top * 0.015, f"{cm:.1f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=_style.INK)
        md.append(f"| {key} | control | | {runs['control']} | {cm:.1f} | [{clo:.1f}, {chi:.1f}] |")
        dm, dlo, dhi = reader(runs["da"]); artifacts.append(f"{_hub.ORG}/{runs['da']}")
        ax.bar(-0.4, dm, 0.82, color=_style.COLOUR["da"], edgecolor=_style.COLOUR["da"], linewidth=2.2, zorder=3)
        ax.errorbar(-0.4, dm, yerr=[[dm - dlo], [dhi - dm]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
        ax.text(-0.4, dhi + top * 0.015, f"{dm:.1f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=_style.INK)
        md.append(f"| {key} | da | | {runs['da']} | {dm:.1f} | [{dlo:.1f}, {dhi:.1f}] |")
        for (arm, var), x in xs.items():
            name, colour = ARM[arm]
            if (arm, var) not in runs:
                ax.text(x, top * 0.03, "not\nrun", ha="center", va="bottom", fontsize=11, color=_style.MUTED)
                md.append(f"| {key} | {arm} | {var} | (not run) | | |"); continue
            m, lo, hi = reader(runs[(arm, var)]); artifacts.append(f"{_hub.ORG}/{runs[(arm, var)]}")
            face = colour if var == "unmasked" else "white"
            ax.bar(x, m, 0.82, color=face, edgecolor=colour, linewidth=2.2, zorder=3)
            if var == "prefill":
                ax.bar(x, m, 0.82, color=colour, alpha=0.28, edgecolor="none", zorder=3)
            if lo is not None:
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
            ax.text(x, (hi if hi is not None else m) + top * 0.015, f"{m:.1f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=_style.INK)
            md.append(f"| {key} | {arm} | {var} | {runs[(arm, var)]} | {m:.1f} | " + (f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "one pass") + " |")
        ax.set_xticks([-1.6, -0.4, 1.7, 4.3], ["control", "DA", ARM["opener"][0], ARM["style"][0]], fontsize=13, fontweight="bold")
        for tick, colour in zip(ax.get_xticklabels(), (_style.COLOUR["control"], _style.COLOUR["da"], ARM["opener"][1], ARM["style"][1])):
            tick.set_color(colour)
        ax.set_xlim(-2.2, 5.5)
        _style.finish(ax, title=f"{title}\n{better}", ylabel=ylabel, ylim=(0, top))
    handles = [Patch(facecolor=_style.COLOUR["control"], edgecolor=_style.COLOUR["control"], label="control (plain SFT)"),
               Patch(facecolor=_style.COLOUR["da"], edgecolor=_style.COLOUR["da"], label="Difficult Advice 15%"),
               Patch(facecolor=ARM["opener"][1], edgecolor=ARM["opener"][1], label="DA + base opener"),
               Patch(facecolor=ARM["style"][1], edgecolor=ARM["style"][1], label="DA in base style"),
               Patch(facecolor="white", edgecolor=_style.INK, linewidth=2, label="outlined, tinted: the same arm with every think block prefilled \"Here's a thinking process\""),
               Line2D([0], [0], color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, label="base model, no SFT")]
    _style.legend(fig, handles, ncol=3, y=1.1)
    fig.text(0.5, -0.02, "Seed 0 on the 2026-11-30 plain mix, 15% DA, 138 optimizer steps, every DA token supervised. Error bars: 95% CIs from per-item repeats on the log-odds scale; "
             "the prefilled MASK runs are single passes and carry none. ODCV was not run with the prefill.", ha="center", va="top", fontsize=12, color=_style.MUTED)
    fig.tight_layout(w_pad=2.5)
    png = _style.save(fig, out_dir, "unmasked-prefill-three-evals", "Base-opener and base-style DA arms, with and without the reasoning prefill, "
                      "on MASK, agentic misalignment and ODCV", SCRIPT, artifacts=sorted(set(artifacts)))
    plt.close(fig)
    from src.naming import figure_path
    figure_path(out_dir, "unmasked-prefill-three-evals-results", ext="md").write_text("\n".join(md) + "\n")
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
