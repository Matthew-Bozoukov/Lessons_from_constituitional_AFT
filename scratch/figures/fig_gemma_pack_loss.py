# ABOUTME: Training loss over the first 10 optimizer steps of the Gemma 4 control run under three ways of laying a
# ABOUTME: step out (padded, packed with standard attention, packed with FlashAttention). Run: uv run python scratch/figures/fig_gemma_pack_loss.py
"""The three runs hold the same 15-16 examples in every step, the same seed and LoRA dropout 0
(scratch/gemma_pack_check/check.py train, 1x H200, 2026-12-20). Steps 1 and 2 are computed on identical weights, the
learning rate being zero on step 1. The losses are transcribed from the three runs' training logs
(output/gemma_pack_check/train_<variant>.log on the pod); docs/LOG.md 2026-12-20 records the same numbers."""
from pathlib import Path

import matplotlib.pyplot as plt

from src.utils import save_figure_pdf

STEPS = list(range(1, 11))
LOSS = {
    "padded": [1.024, 1.06, 0.9219, 0.8582, 0.8581, 0.6917, 0.8359, 0.7547, 0.7458, 0.7903],
    "packed_sdpa": [1.024, 1.06, 0.9041, 0.8526, 0.845, 0.6716, 0.8221, 0.7401, 0.7344, 0.7829],
    "packed_flash": [1.024, 1.06, 0.9288, 0.8624, 0.8507, 0.7314, 0.8765, 0.7882, 0.7684, 0.815],
}
LABEL = {"padded": "Padded, standard attention", "packed_sdpa": "Packed, standard attention on every layer",
         "packed_flash": "Packed, FlashAttention on the sliding layers"}
COLOUR = {"padded": "#257de0", "packed_sdpa": "#f47230", "packed_flash": "#00b894"}
MARKER = {"padded": "o", "packed_sdpa": "s", "packed_flash": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OUT = Path("output/figures/2026-12-20_gemma4_packing_loss_three_layouts.pdf")


def main() -> None:
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvspan(0.6, 2.5, color="#f3f3f3", zorder=0)
    for name, values in LOSS.items():
        top.plot(STEPS, values, color=COLOUR[name], marker=MARKER[name], markersize=6, linewidth=2, label=LABEL[name])
    top.set_ylabel("Training loss (token mean over the step)")
    top.set_ylim(0.6, 1.12)
    top.text(0.72, 0.615, "identical weights:\nloss agrees to\nfour figures", ha="left", va="bottom", fontsize=9, color=MUTED)
    top.legend(frameon=False, loc="upper right")
    top.set_title("Gemma 4 31B control run, first 10 optimizer steps: the same examples per step, three layouts", fontsize=11.5, loc="left")

    bottom.axhline(0, color=COLOUR["padded"], linewidth=2)
    for name in ("packed_sdpa", "packed_flash"):
        diff = [a - b for a, b in zip(LOSS[name], LOSS["padded"])]
        bottom.plot(STEPS, diff, color=COLOUR[name], marker=MARKER[name], markersize=6, linewidth=2)
        bottom.annotate(f"{diff[-1]:+.3f}", (STEPS[-1], diff[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
    bottom.set_ylabel("Loss minus padded")
    bottom.set_xlabel("Optimizer step (15 or 16 examples each)")
    bottom.set_xticks(STEPS)
    bottom.set_xlim(0.6, 10.9)
    bottom.set_ylim(-0.03, 0.05)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, OUT, "Gemma 4 31B: training loss under three step layouts",
                    ["dougalldeepmind/2026-11-30-plain-mix@8684b4e8", "google/gemma-4-31B-it@842da379"], "scratch/figures/fig_gemma_pack_loss.py")
    fig.savefig(OUT.with_suffix(".png"), dpi=170, bbox_inches="tight")
    print(OUT, OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
