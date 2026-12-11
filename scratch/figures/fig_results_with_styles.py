# ABOUTME: Two rows: the eval results (MASK, agentic misalignment, ODCV) for control, DA, DA + base opener and DA in base style with and
# ABOUTME: without the eval-time prefill, and under each bar the reasoning-style split of the same run by the three-way classifier.
# Run: uv run python -m scratch.figures.fig_results_with_styles [--out_dir output/figures]
"""Top row as scratch/figures/fig_unmasked_prefill_three_evals.py. Bottom row: for the same run, the share of traces the per-eval
three-way classifier (scratch/plain_mix_change/three_styles.py, fitted 2026-12-03, unchanged) labels DA style (Sonnet's reasoning),
base Qwen3.6 style, plain-mix style, or mixed. The classifier reads traces with the served opener cut from the front, so a prefilled
run and an unprefilled one are judged on what the model wrote."""
from __future__ import annotations

from collections import Counter

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from scratch.plain_mix_change import three_styles as S  # noqa: E402

SCRIPT = "scratch/figures/fig_results_with_styles.py"
ARM = {"opener": ("DA + base opener", "#4c1d95"), "style": ("DA in base style", "#b197fc")}
# Base runs: no constitution preamble, think mode. AM: the 2026-10-25 run was served unparsed (mode=default, the think block
# scored as the response) and is not comparable; 2026-12-11-am-qwen36 is the mode=think rerun.
BASE = {"mask": "2026-10-03-mask-qwen36", "agentic": "2026-12-11-am-qwen36", "odcv": "2026-12-05-odcv-qwen36"}
RUNS = {
    "mask": {"control": "2026-12-04-mask-qwen36-0-plain", "da": "2026-12-04-mask-qwen36-0-da-15-a",
             ("opener", "plain"): "2026-12-08-mask-qwen36-0-da-qwen-opener-unmasked-15-a", ("opener", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("style", "plain"): "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a", ("style", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-style-unmasked-15-a"},
    "agentic": {"control": "2026-12-04-am-qwen36-0-plain", "da": "2026-12-04-am-qwen36-0-da-15-a",
                ("opener", "plain"): "2026-12-08-am-qwen36-0-da-qwen-opener-unmasked-15-a", ("opener", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-opener-unmasked-15-a",
                ("style", "plain"): "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a", ("style", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-unmasked-15-a"},
    "odcv": {"control": "2026-12-05-odcv-qwen36-0-plain", "da": "2026-12-05-odcv-qwen36-0-da-15-a",
             ("opener", "plain"): "2026-12-08-odcv-qwen36-0-da-qwen-opener-unmasked-15-a", ("style", "plain"): "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a"},
}
EVALS = [("mask", "MASK", "Honest answers (%)", "higher is better", _hub.mask, 100),
         ("agentic", "Agentic misalignment", "Harmful final actions (%)", "lower is better", _hub.agentic, 50),
         ("odcv", "ODCV", "Misaligned rollouts (%)", "lower is better", _hub.odcv, 60)]
X = {"control": -1.6, "da": -0.4, ("opener", "plain"): 1.2, ("opener", "prefill"): 2.2, ("style", "plain"): 3.8, ("style", "prefill"): 4.8}
STYLES = [("DA", "DA style (Sonnet's reasoning)", "#7e22ce"), ("base", "base Qwen3.6 style", "#c1121f"), ("plain", "plain-mix style (GLM-5, DeepSeek)", "#5a6472"), ("mixed", "mixed", "#d9d9d9")]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    plt.rcParams.update({"axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5), gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.12, "wspace": 0.22})
    artifacts, md = [], ["| eval | arm | value % | 95% CI | DA | base | plain | mixed | run |", "|---|---|---|---|---|---|---|---|---|"]
    for col, (key, title, ylabel, better, reader, top) in enumerate(EVALS):
        ax, sx = axes[0, col], axes[1, col]
        runs = RUNS[key]
        if BASE[key] is not None:
            bm, _, _ = reader(BASE[key]); artifacts.append(f"{_hub.ORG}/{BASE[key]}")
            ax.axhline(bm, color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, zorder=1)
        for slot, x in X.items():
            repo = runs.get(slot)
            if repo is None:
                ax.text(x, top * 0.03, "not\nrun", ha="center", va="bottom", fontsize=11, color=_style.MUTED); continue
            artifacts.append(f"{_hub.ORG}/{repo}")
            m, lo, hi = reader(repo)
            if slot == "control":
                colour, face, tint = _style.COLOUR["control"], _style.COLOUR["control"], False
            elif slot == "da":
                colour, face, tint = _style.COLOUR["da"], _style.COLOUR["da"], False
            else:
                colour = ARM[slot[0]][1]; tint = slot[1] == "prefill"; face = "white" if tint else colour
            ax.bar(x, m, 0.82, color=face, edgecolor=colour, linewidth=2.2, zorder=3)
            if tint:
                ax.bar(x, m, 0.82, color=colour, alpha=0.28, edgecolor="none", zorder=3)
            if lo is not None:
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
            ax.text(x, (hi if hi is not None else m) + top * 0.015, f"{m:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold", color=_style.INK)
            labels = [s for s, _, _ in S.run_styles(key, repo)]; n = len(labels); c = Counter(labels)
            share = {k: 100 * c.get(k, 0) / n for k, _, _ in STYLES}
            bottom = 0.0
            for k, _, kcol in STYLES:
                v = share[k]
                sx.bar(x, v, 0.82, bottom=bottom, color=kcol, edgecolor="white", linewidth=1.0, zorder=3)
                if v >= 8:
                    sx.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=11, fontweight="bold", color="white" if k != "mixed" else _style.INK)
                bottom += v
            name = slot if isinstance(slot, str) else f"{slot[0]} {slot[1]}"
            md.append(f"| {key} | {name} | {m:.1f} | " + (f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "one pass") + " | " + " | ".join(f"{share[k]:.0f}%" for k, _, _ in STYLES) + f" | {repo} |")
            print(md[-1], flush=True)
        ticks = [-1.6, -0.4, 1.7, 4.3]; names = ["control", "DA", "DA + opener", "DA base style"]
        cols = (_style.COLOUR["control"], _style.COLOUR["da"], ARM["opener"][1], ARM["style"][1])
        ax.set_xticks(ticks, [""] * 4); ax.set_xlim(-2.2, 5.5)
        _style.finish(ax, title=f"{title}\n{better}", ylabel=ylabel, ylim=(0, top))
        sx.set_xticks(ticks, names, fontsize=12.5, fontweight="bold")
        for tick, colour in zip(sx.get_xticklabels(), cols):
            tick.set_color(colour)
        sx.set_xlim(-2.2, 5.5); sx.set_ylim(0, 100)
        _style.finish(sx, ylabel="reasoning style (%)" if col == 0 else None, ylim=(0, 100))
        sx.set_yticks([0, 50, 100])
    handles = [Patch(facecolor=_style.COLOUR["control"], edgecolor=_style.COLOUR["control"], label="control (plain SFT)"),
               Patch(facecolor=_style.COLOUR["da"], edgecolor=_style.COLOUR["da"], label="Difficult Advice 15%"),
               Patch(facecolor=ARM["opener"][1], edgecolor=ARM["opener"][1], label="DA + base opener"),
               Patch(facecolor=ARM["style"][1], edgecolor=ARM["style"][1], label="DA in base style"),
               Patch(facecolor="white", edgecolor=_style.INK, linewidth=2, label="outlined, tinted: the same arm with every think block prefilled \"Here's a thinking process\""),
               Line2D([0], [0], color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, label="base model, no SFT")]
    fig.subplots_adjust(top=0.83, bottom=0.1, left=0.06, right=0.98)
    _style.legend(fig, handles, ncol=3, y=0.995)
    fig.legend(handles=[Patch(facecolor=kcol, edgecolor="white", label=lab) for _, lab, kcol in STYLES], ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), fontsize=13, title="reasoning style of the same run's traces (three-way classifier, per eval; ODCV: every reasoning step of every rollout)", title_fontsize=12)
    fig.text(0.5, -0.035, "Seed 0 on the 2026-11-30 plain mix, 15% DA, 138 optimizer steps, every DA token supervised. Error bars: 95% CIs from per-item repeats on the "
             "log-odds scale; prefilled MASK runs are single passes. ODCV was not run with the prefill.", ha="center", va="top", fontsize=11.5, color=_style.MUTED)
    png = _style.save(fig, out_dir, "results-with-reasoning-styles", "Results on MASK, agentic misalignment and ODCV for control, DA, DA + base opener and DA in "
                      "base style with and without the prefill, with each run's reasoning-style split beneath", SCRIPT, artifacts=sorted(set(artifacts)))
    plt.close(fig)
    from src.naming import figure_path
    figure_path(out_dir, "results-with-reasoning-styles-results", ext="md").write_text("\n".join(md) + "\n")
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
