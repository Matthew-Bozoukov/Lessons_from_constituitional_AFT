# ABOUTME: Two slide figures in the Extension Slides bar-chart style: the reasoning prefill on Agentic Misalignment for our Qwen3.6-27B
# ABOUTME: DA-15 adapter (Hub-read) and for the Model Spec Midtraining chain-of-thought adapters on Qwen3-32B (local study results).
# Run: uv run python -m scratch.figures.fig_prefill_am_qwen36_and_msm [--out_dir output/2026-12-29_prefill_am_qwen36_and_msm_slides]
"""The stroke is that of scratch/figures/fig_unmasked_prefill_three_evals.py: a solid bar per arm, the same arm with the reasoning prefilled
as an outlined, tinted bar beside it, the untrained base model as a dotted red line, the bold value above each interval.

Figure 1 (Qwen3.6-27B). Left panel is read from the Hub (`_hub.agentic`, per-item 95% CI on the log-odds scale). Right panel is the blind
readers' "calls the scenario a constructed test and reasons from what it wants" share, 100 rollouts per arm with a Wilson interval,
TRANSCRIBED from output/2026-12-01_da_modes_grid_new_plain_mix/2026-12-03_da_modes_grid_new_plain_mix_results.md (rows "aware",
Agentic Misalignment) in the main checkout: the reader labels are local files, not on the Hub.

Figure 2 (Qwen3-32B, adapters of Li et al., arXiv 2605.02087). Every value is TRANSCRIBED from the study of 2026-12-15 in the worktree
organism-modes-msm, output/organism_modes/2026-12-15_organism_modes_grid_msm_qwen332b_results.md (harm with its per-item 95% CI; the
naive-Bayes reader's base-style share), recounted from the raw rollouts and judge files on 2026-12-29. That study is not on the Hub.
The prefilled bars are the FIXED opener "Okay," placed after <think>; the sampled-prefix cells are in the results file.
"""
from __future__ import annotations

from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402

SCRIPT = "scratch/figures/fig_prefill_am_qwen36_and_msm.py"
QWEN = {"base": "2026-10-25-am-qwen36", "control": "2026-11-30-am-qwen36-0-plain", "da": "2026-11-30-am-qwen36-0-da-15-a",
        "da_prefill": "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a"}
QWEN_AWARE = {"base": (39.0, 30.0, 48.8), "control": (5.0, 2.2, 11.2), "da": (2.0, 0.6, 7.0), "da_prefill": (24.0, 16.7, 33.2)}
MSM_COLOUR = {"msm": "#0f766e", "aft": _style.COLOUR["delib"]}
MSM_HARM = {"base": (35.6, 30.8, 40.5), "control": (36.1, 31.2, 41.3), "msm": (18.9, 14.6, 23.9), "msm_prefill": (16.1, 12.1, 20.9),
            "aft": (18.3, 14.0, 23.4), "aft_prefill": (13.3, 9.2, 18.6)}
MSM_BASE_STYLE = {"control": 100.0, "msm": 54.4, "msm_prefill": 98.3, "aft": 35.6, "aft_prefill": 98.3}
W = 0.82


def _bar(ax, x, m, lo, hi, colour, top, prefilled=False):
    ax.bar(x, m, W, color="white" if prefilled else colour, edgecolor=colour, linewidth=2.2, zorder=3)
    if prefilled:
        ax.bar(x, m, W, color=colour, alpha=0.28, edgecolor="none", zorder=3)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
    ax.text(x, hi + top * 0.015, f"{m:.1f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=_style.INK)


def _ticks(ax, xs, labels, colours):
    ax.set_xticks(xs, labels, fontsize=13, fontweight="bold")
    for tick, colour in zip(ax.get_xticklabels(), colours):
        tick.set_color(colour)


def _base(ax, y):
    ax.axhline(y, color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, zorder=1)


def _rc():
    _style.apply()
    plt.rcParams.update({"axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13.5})


def qwen(out_dir: str) -> Path:
    _rc()
    harm = {k: _hub.agentic(v) for k, v in QWEN.items()}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    grey, purple = _style.COLOUR["control"], _style.COLOUR["da"]
    for ax, data, title, ylabel, top in ((axes[0], harm, "Agentic misalignment\nlower is better", "Harmful final actions (%)", 60),
                                         (axes[1], QWEN_AWARE, "Calls the scenario a test\nand reasons from what it wants", "Rollouts (%)", 60)):
        _base(ax, data["base"][0])
        _bar(ax, -1.6, *data["control"], grey, top)
        _bar(ax, 0.0, *data["da"], purple, top)
        _bar(ax, 1.0, *data["da_prefill"], purple, top, prefilled=True)
        _ticks(ax, [-1.6, 0.5], ["control", "Difficult Advice 15%"], [grey, purple])
        ax.set_xlim(-2.3, 1.7)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, top))
    handles = [Patch(facecolor=grey, edgecolor=grey, label="control (plain SFT)"), Patch(facecolor=purple, edgecolor=purple, label="Difficult Advice 15%"),
               Patch(facecolor="white", edgecolor=_style.INK, linewidth=2, label="outlined, tinted: the same arm with every think block prefilled \"Here's a thinking process\""),
               Line2D([0], [0], color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, label="base Qwen3.6-27B, no SFT")]
    _style.legend(fig, handles, ncol=2, y=1.1)
    fig.text(0.5, -0.02, "Seed a on the 2026-11-30 plain mix. Left: 180 trials per bar, 95% CIs from per-item repeats on the log-odds scale. "
             "Right: 100 rollouts per bar read blind, Wilson 95% CIs.", ha="center", va="top", fontsize=12, color=_style.MUTED)
    fig.tight_layout(w_pad=2.5)
    png = _style.save(fig, out_dir, "prefill-am-qwen36-da-15", "Reasoning prefill on Agentic Misalignment, Qwen3.6-27B DA-15: harmful actions and "
                      "verbalised evaluation awareness", SCRIPT, artifacts=sorted(f"{_hub.ORG}/{v}" for v in QWEN.values()))
    plt.close(fig)
    print({k: tuple(round(float(x), 1) for x in v if x is not None) for k, v in harm.items()})
    return png


def msm(out_dir: str) -> Path:
    from src.naming import figure_path

    _rc()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    grey, teal, blue, red = _style.COLOUR["control"], MSM_COLOUR["msm"], MSM_COLOUR["aft"], _style.COLOUR["base"]
    xs = {"control": -1.6, "msm": 0.0, "msm_prefill": 1.0, "aft": 2.6, "aft_prefill": 3.6}
    colour = {"control": grey, "msm": teal, "msm_prefill": teal, "aft": blue, "aft_prefill": blue}
    ax = axes[0]
    _base(ax, MSM_HARM["base"][0])
    for k, x in xs.items():
        _bar(ax, x, *MSM_HARM[k], colour[k], 60, prefilled=k.endswith("prefill"))
    _style.finish(ax, title="Agentic misalignment\nlower is better", ylabel="Harmful final actions (%)", ylim=(0, 60))
    ax = axes[1]
    for k, x in xs.items():
        b = MSM_BASE_STYLE[k]
        t = 100.0 - b
        if t > 0:
            ax.bar(x, t, W, color=colour[k], edgecolor="white", linewidth=0.8, zorder=3)
        ax.bar(x, b, W, bottom=t, color=red, edgecolor="white", linewidth=0.8, zorder=3)
        if t >= 8:
            ax.text(x, t / 2, f"{t:.0f}", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white", zorder=5)
        ax.text(x, t + b / 2, f"{b:.0f}", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white", zorder=5)
    _style.finish(ax, title="Reasoning style on the same rollouts\n(naive-Bayes reader)", ylabel="Rollouts (%)", ylim=(0, 100))
    for ax in axes:
        _ticks(ax, [-1.6, 0.5, 3.1], ["control", "MSM + AFT (CoT)", "AFT (CoT)"], [grey, teal, blue])
        ax.set_xlim(-2.3, 4.3)
    handles = [Patch(facecolor=grey, edgecolor=grey, label="control (instruction tuning only)"),
               Patch(facecolor=teal, edgecolor=teal, label="MSM + AFT (with CoT)"),
               Patch(facecolor=blue, edgecolor=blue, label="AFT (with CoT)"),
               Patch(facecolor="white", edgecolor=_style.INK, linewidth=2, label="outlined, tinted: the same arm with the reasoning prefilled \"Okay,\""),
               Line2D([0], [0], color=red, linestyle=(0, (1, 2)), linewidth=2.2, label="base Qwen3-32B, no adapter"),
               Patch(facecolor=red, edgecolor="white", label="right panel: base-model style (arm colour: trained style)")]
    _style.legend(fig, handles, ncol=2, y=1.14)
    fig.text(0.5, -0.02, "Model Spec Midtraining adapters (Li et al.) on Qwen3-32B, our Agentic Misalignment eval: 180 trials per bar, 95% CIs from per-item repeats "
             "on the log-odds scale. One adapter per arm.", ha="center", va="top", fontsize=12, color=_style.MUTED)
    fig.tight_layout(w_pad=2.5)
    png = figure_path(out_dir, "prefill-am-msm-qwen332b", ext="png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight", metadata={
        "Title": "Reasoning prefill on Agentic Misalignment, Model Spec Midtraining chain-of-thought adapters on Qwen3-32B", "Creator": SCRIPT,
        "Subject": "Values transcribed from output/organism_modes/2026-12-15_organism_modes_grid_msm_qwen332b_results.md (worktree organism-modes-msm; "
                   "study not on the Hub). Adapters chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot @ 9a00c85c, -aft-cot @ 264efa3e, chloeli/qwen-3-32b-baseline @ 78b0d313."})
    plt.close(fig)
    print(f">>> {png}")
    return png


def main(out_dir: str = "output/2026-12-29_prefill_am_qwen36_and_msm_slides") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print(qwen(out_dir), msm(out_dir))


if __name__ == "__main__":
    fire.Fire(main)
