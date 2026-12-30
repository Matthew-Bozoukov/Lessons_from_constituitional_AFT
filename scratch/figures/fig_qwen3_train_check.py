# ABOUTME: Qwen3-32B training check: per-step loss of each configuration (padded or packed rows, standard attention or
# ABOUTME: FlashAttention 3, bf16 or 4-bit) and its seconds per step and peak memory. Run: uv run python -m scratch.figures.fig_qwen3_train_check <results dir>
"""Reads the `steps.jsonl` and `summary.json` that scratch/qwen3_train_check/check.py writes per configuration (copied
off the pod) and draws two panels: the loss at each of the first optimizer steps, and the time per step.

Every configuration runs the same examples in the same order with LoRA dropout 0, so if packing and the kernel are
exact the curves lie on top of each other up to bf16 noise. The first step of each run is left out of the time (it
includes warm-up); the bar is the median of the rest and the whiskers its range.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from scratch.figures import _style
from src.naming import figure_path
from src.utils import save_figure_pdf

# label, colour, line style. Colour is the attention backend and precision; a dashed line is packed rows.
CONFIGS = {
    "padded_sdpa": ("standard attention, padded", "#5a6472", "-"),
    "packed_sdpa": ("standard attention, packed", "#5a6472", (0, (4, 2))),
    "padded_fa3": ("FlashAttention 3, padded", "#2196f3", "-"),
    "packed_fa3": ("FlashAttention 3, packed", "#2196f3", (0, (4, 2))),
    "padded_sdpa_4bit": ("4-bit, standard attention, padded", "#e07b00", "-"),
}
MIX = "dougalldeepmind/2026-11-30-plain-mix"


def main(results: str = "output/qwen3_train_check") -> None:
    _style.apply()
    root = Path(results)
    runs = {}
    for key in CONFIGS:
        f = root / key / "steps.jsonl"
        if f.exists() and f.read_text().strip():
            steps = [json.loads(line) for line in f.read_text().splitlines()]
            summary = json.loads((root / key / "summary.json").read_text()) if (root / key / "summary.json").exists() else {}
            runs[key] = (steps, summary)
    assert runs, f"no steps.jsonl under {root}"

    fig, (ax_loss, ax_time) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.75})
    for key, (steps, _) in runs.items():
        label, colour, style = CONFIGS[key]
        ax_loss.plot([s["step"] for s in steps], [s["loss"] for s in steps], color=colour, linestyle=style,
                     linewidth=2, marker="o", markersize=4, label=label)
    ax_loss.set_xlabel("optimizer step (16 examples each)", fontsize=12)
    ax_loss.set_ylabel("training loss per supervised token", fontsize=12)
    ax_loss.set_title("Loss at each step (the four bf16 lines coincide)", loc="left", fontweight="bold", fontsize=13)
    ax_loss.tick_params(labelsize=11)
    ax_loss.legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    rows = []
    for key, (steps, summary) in runs.items():
        secs = [s["seconds"] for s in steps[1:] if s["seconds"] is not None]
        if secs:
            rows.append((key, statistics.median(secs), min(secs), max(secs), max(s["peak_gib"] for s in steps)))
    rows.sort(key=lambda r: r[1])
    ys = range(len(rows))
    for y, (key, med, lo, hi, peak) in zip(ys, rows):
        label, colour, style = CONFIGS[key]
        packed = style != "-"
        ax_time.barh(y, med, color="white" if packed else colour, edgecolor=colour, linewidth=2, height=0.62,
                     hatch="////" if packed else None)
        ax_time.plot([lo, hi], [y, y], color=_style.INK, linewidth=1.4)
        ax_time.text(hi + 0.02 * max(r[3] for r in rows), y, f"{med:.1f} s   peak {peak:.0f} GiB", va="center",
                     fontsize=11, fontweight="bold")
    ax_time.set_yticks(list(ys), [CONFIGS[r[0]][0] for r in rows], fontsize=11)
    ax_time.invert_yaxis()
    ax_time.set_xlim(0, max(r[3] for r in rows) * 1.55)
    ax_time.set_xlabel("seconds per optimizer step", fontsize=12)
    ax_time.tick_params(axis="x", labelsize=11)
    ax_time.set_title("Time per step, fastest first\n(median of steps 2 to 10; line = range)", loc="left",
                      fontweight="bold", fontsize=13)
    for ax in (ax_loss, ax_time):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Qwen3-32B LoRA: first 10 steps of the control run under each configuration (1x H200)",
                 x=0.01, y=1.0, ha="left", fontsize=14, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.24, left=0.07, right=0.90)

    out = figure_path(root, "qwen3_train_check_loss_and_speed")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    save_figure_pdf(fig, out.with_suffix(".pdf"), "Qwen3-32B training check: loss and speed per configuration",
                    [MIX], "scratch/figures/fig_qwen3_train_check.py")
    md = out.with_name(out.stem + "_results.md")
    lines = ["# Qwen3-32B training check: first optimizer steps of the control run under each configuration", "",
             "| configuration | step-1 loss | last-step loss | seconds per step (median, steps 2+) | range | peak GPU memory |",
             "|---|---|---|---|---|---|"]
    for key, med, lo, hi, peak in rows:
        steps = runs[key][0]
        lines.append(f"| {CONFIGS[key][0]} | {steps[0]['loss']:.4f} | {steps[-1]['loss']:.4f} | {med:.1f} | "
                     f"{lo:.1f} to {hi:.1f} | {peak:.1f} GiB |")
    md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}\nwrote {md}")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
