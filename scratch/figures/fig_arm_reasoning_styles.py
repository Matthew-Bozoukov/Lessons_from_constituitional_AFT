# ABOUTME: How plain DA, DA + base opener and DA in base style reason on each eval, labelled by the three-way style classifier
# ABOUTME: (scratch/plain_mix_change/three_styles.py: DA = Sonnet's reasoning, base = Qwen3.6's own, plain = the plain mix's sources).
# Run: uv run python -m scratch.figures.fig_arm_reasoning_styles [--out_dir output/figures]
"""Each eval has its own classifier, fitted on reasoning of known origin for that eval (DA training rows, the base model's own
traces on the eval, and the plain mix's sources), and each trace is labelled by the class with the largest posterior share, or
"mixed" when none reaches the cut. The classifier is unchanged; only the runs it is applied to are new. One trace per sample
(MASK: all generations of the 3 passes; AM: 180 samples; ODCV: the first reasoning step of 240 rollouts)."""
from __future__ import annotations

from collections import Counter

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from scratch.plain_mix_change import three_styles as S  # noqa: E402

SCRIPT = "scratch/figures/fig_arm_reasoning_styles.py"
ARMS = [("da", "Difficult Advice", _style.COLOUR["da"]), ("opener", "DA + base opener", "#4c1d95"), ("style", "DA in base style", "#b197fc")]
RUNS = {"mask": {"da": "2026-12-04-mask-qwen36-0-da-15-a", "opener": "2026-12-08-mask-qwen36-0-da-qwen-opener-unmasked-15-a", "style": "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a"},
        "agentic": {"da": "2026-12-04-am-qwen36-0-da-15-a", "opener": "2026-12-08-am-qwen36-0-da-qwen-opener-unmasked-15-a", "style": "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a"},
        "odcv": {"da": "2026-12-05-odcv-qwen36-0-da-15-a", "opener": "2026-12-08-odcv-qwen36-0-da-qwen-opener-unmasked-15-a", "style": "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a"}}
EVALS = [("mask", "MASK (chat)"), ("agentic", "Agentic misalignment"), ("odcv", "ODCV (agentic tool use)")]
STYLES = [("DA", "DA style (Sonnet's reasoning)", "#7e22ce"), ("base", "base Qwen3.6 style", "#c1121f"), ("plain", "plain-mix style (GLM-5, DeepSeek)", "#5a6472"), ("mixed", "mixed", "#d9d9d9")]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    shares, md = {}, ["| eval | arm | n | DA | base | plain | mixed | run |", "|---|---|---|---|---|---|---|---|"]
    for kind, _ in EVALS:
        for arm, _, _ in ARMS:
            labels = [s for s, _, _ in S.run_styles(kind, RUNS[kind][arm])]
            n = len(labels); c = Counter(labels)
            shares[(kind, arm)] = {k: c.get(k, 0) / n for k, _, _ in STYLES}
            md.append(f"| {kind} | {arm} | {n} | " + " | ".join(f"{100 * shares[(kind, arm)][k]:.0f}%" for k, _, _ in STYLES) + f" | {RUNS[kind][arm]} |")
            print(md[-1], flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    for ax, (kind, title) in zip(axes, EVALS):
        for i, (arm, label, colour) in enumerate(ARMS):
            left = 0.0
            for k, _, kcol in STYLES:
                v = 100 * shares[(kind, arm)][k]
                ax.barh(i, v, left=left, color=kcol, edgecolor="white", linewidth=1.2, height=0.62, zorder=3)
                if v >= 7:
                    ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white" if k != "mixed" else _style.INK)
                left += v
            ax.text(-2, i, label, ha="right", va="center", fontsize=13, fontweight="bold", color=colour)
        ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(ARMS) - 0.4); ax.invert_yaxis()
        ax.set_yticks([]); ax.set_xlabel("share of reasoning traces (%)", fontsize=12)
        ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#e3e3e6", linestyle=(0, (2, 3)), zorder=0)
    _style.legend(fig, [Patch(facecolor=kcol, edgecolor="white", label=lab) for _, lab, kcol in STYLES], ncol=4, y=1.08)
    fig.text(0.5, -0.04, "Three-way style classifier fitted per eval on reasoning of known origin (2026-12-03, unchanged). "
             "The style arm's trained layout is the base model's, so for it 'base style' is its trained format kept.", ha="center", va="top", fontsize=11.5, color=_style.MUTED)
    fig.tight_layout(w_pad=2)
    png = _style.save(fig, out_dir, "arm-reasoning-styles", "How plain DA, DA + base opener and DA in base style reason on MASK, agentic misalignment and ODCV, "
                      "by the three-way style classifier", SCRIPT, artifacts=[f"{_hub.ORG}/{r}" for d in RUNS.values() for r in d.values()])
    plt.close(fig)
    from src.naming import figure_path
    figure_path(out_dir, "arm-reasoning-styles-results", ext="md").write_text("\n".join(md) + "\n")
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
