# ABOUTME: Chronology of the OLMo 3 32B checkpoints Ai2 publishes along the training path, from the
# ABOUTME: three pretraining stages through the Think and Instruct post-training branches.
# Run: uv run python -m scratch.figures.fig_olmo3_checkpoints [--out_dir output/figures]
"""Every box is a Hub repo (or a revision family of one); the arrows are the order the model
cards state. Facts from the cards read on 2026-12-09: the base's 5.50T training tokens and its
stage1/stage2/stage3 revision families (pretraining, midtraining, long context); Dolci-Think-SFT's
sources (distilled long-CoT traces: OpenThoughts 3 / QwQ-32B, SYNTHETIC-2, Nemotron, new traces by
DeepSeek R1 and R1-0528); Dolci-Instruct-SFT's 227,579 tool-use prompts; the 3.1 release in
December 2025. Release months are the only dates: stage lengths are not public as dates."""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from scratch.figures import _style  # noqa: E402

SCRIPT = "scratch/figures/fig_olmo3_checkpoints.py"
INK, MUTED = "#1f1f1f", "#6b6b6b"
C_PRE, C_BASE, C_THINK, C_INST, C_OURS = "#d9dde3", "#5a6472", "#7e22ce", "#2b7a78", "#c1121f"


def box(ax, x, y, w, h, title, sub, face, edge=None, text_colour=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge or face, linewidth=lw, linestyle=ls, zorder=3))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=text_colour, zorder=4)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.1, color=text_colour, zorder=4, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, colour=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=14, color=colour,
                                 linewidth=1.3, linestyle=ls, zorder=2, shrinkA=0, shrinkB=0))


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 17); ax.set_ylim(0, 8.8); ax.axis("off")
    # --- pretraining, one repo with revision families ---
    yb, h, w = 3.7, 1.1, 2.2
    box(ax, 0.3, yb, w, h, "Stage 1: pretraining", "Dolma 3 mix\nrevisions stage1-step*", C_PRE)
    box(ax, 2.9, yb, w, h, "Stage 2: midtraining", "Dolmino mix\nrevisions stage2-ingredient*-step*", C_PRE)
    box(ax, 5.5, yb, w, h, "Stage 3: long context", "65,536-token window\nrevisions stage3-step*", C_PRE)
    box(ax, 8.1, yb, 2.3, h, "Olmo-3-1125-32B", "the BASE, 5.50T tokens in all\nreleased November 2025", C_BASE, text_colour="white")
    for x0 in (2.5, 5.1, 7.7):
        arrow(ax, x0, yb + h / 2, x0 + 0.4, yb + h / 2)
    ax.text(5.35, yb + h + 0.35, "one Hub repo: allenai/Olmo-3-1125-32B, every stage a revision", ha="center", fontsize=9.5, color=MUTED, style="italic")
    # --- Think branch (top) ---
    yt = 6.1
    box(ax, 10.8, yt, 1.95, h, "Think-SFT", "Dolci-Think-SFT: distilled\nlong CoT (QwQ, R1, R1-0528)", "white", edge=C_OURS, text_colour=INK, lw=2.6)
    box(ax, 12.95, yt, 1.45, h, "Think-DPO", "Dolci-Think-DPO", "#efe5fb", edge=C_THINK)
    box(ax, 14.6, yt, 2.2, h, "Olmo-3-32B-Think", "RLVR (Dolci-Think-RL)\nNovember 2025", C_THINK, text_colour="white")
    arrow(ax, 10.4, yb + h, 10.8, yt + h / 2)
    arrow(ax, 12.75, yt + h / 2, 12.95, yt + h / 2); arrow(ax, 14.4, yt + h / 2, 14.6, yt + h / 2)
    box(ax, 14.6, yt - 1.5, 2.2, 0.95, "Olmo-3.1-32B-Think", "extended RL on the same path\nDecember 2025", "#efe5fb", edge=C_THINK)
    arrow(ax, 15.7, yt, 15.7, yt - 0.55)
    ax.text(10.8, yt + h + 0.22, "THINK branch: reasoning is learned at SFT from distilled traces; RL only sharpens it.\nThe SFT mix lists no tool-use source.",
            fontsize=9.3, color=C_THINK, fontweight="bold", va="bottom", linespacing=1.2)
    # --- Instruct branch (bottom) ---
    yi = 1.1
    box(ax, 10.8, yi, 1.95, h, "3.1-Instruct-SFT", "Dolci-Instruct-SFT, no reasoning;\n227,579 tool-use rows", "#e3f1f0", edge=C_INST)
    box(ax, 12.95, yi, 1.45, h, "3.1-Instruct-DPO", "Dolci-Instruct-DPO", "#e3f1f0", edge=C_INST)
    box(ax, 14.6, yi, 2.2, h, "Olmo-3.1-32B-Instruct", "RLVR\nDecember 2025", C_INST, text_colour="white")
    arrow(ax, 10.4, yb, 10.8, yi + h / 2)
    arrow(ax, 12.75, yi + h / 2, 12.95, yi + h / 2); arrow(ax, 14.4, yi + h / 2, 14.6, yi + h / 2)
    ax.text(10.8, yi - 0.3, "INSTRUCT branch (32B only in the 3.1 release): tool calling is learned at SFT; no thinking trace.",
            fontsize=9.3, color=C_INST, fontweight="bold", va="top")
    # --- RL-Zero side note ---
    ax.text(8.1, yb - 0.45, "RL-Zero (7B only): base → RL with no SFT at all (Olmo-3-7B-RL-Zero-*)", fontsize=9, color=MUTED, va="top", style="italic")
    # --- our choice ---
    ax.text(11.78, yt - 0.3, "our base: SFT-only, pre-DPO, pre-RL", ha="center", fontsize=9.3, color=C_OURS, fontweight="bold")
    ax.text(0.3, 8.6, "OLMo 3 32B: the published checkpoints along the training path (allenai on the Hub, read 2026-12-09)",
            fontsize=13.5, fontweight="bold", color=INK, va="top")
    ax.text(0.3, 8.2, "Left to right is training order, not calendar time: Ai2 publishes release months, not stage dates. "
            "Qwen3.6-27B's counterparts: 64 layers, hidden 5120 on both.", fontsize=9.8, color=MUTED, va="top")
    artifacts = ["allenai/Olmo-3-1125-32B", "allenai/Olmo-3-32B-Think-SFT", "allenai/Olmo-3-32B-Think-DPO", "allenai/Olmo-3-32B-Think",
                 "allenai/Olmo-3.1-32B-Think", "allenai/Olmo-3.1-32B-Instruct-SFT", "allenai/Olmo-3.1-32B-Instruct-DPO", "allenai/Olmo-3.1-32B-Instruct"]
    png = _style.save(fig, out_dir, "olmo3-checkpoints", "OLMo 3 32B checkpoints along the training path, from the model cards", SCRIPT, artifacts=artifacts)
    plt.close(fig)
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
