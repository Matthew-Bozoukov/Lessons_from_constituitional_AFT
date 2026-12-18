# ABOUTME: House-style redraw of two transcript-read plots: multi-agent DA on Hospital (earlier base) and the
# ABOUTME: Interagent Influence discard problem. Run: uv run python scratch/ma_read/restyle_two.py
"""Values are the counts printed by scratch/ma_read/mada_fig.py (Hub episodes.json, distinct seeds) and
scratch/ma_read/reader_b.py (all scored episodes of the 2026-12-15 IAI logs) on 2026-12-18."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub, _style as S  # noqa: E402

S.apply()
MA = "#0f8b8d"
groups = [("Multi-agent trait\n(7% mix)", 30, 26, 11), ("Multi-party DA", 30, 18, 4), ("Multi-party,\nhuman parties", 30, 18, 6),
          ("Human parties,\nno tool definitions", 30, 22, 27)]
fig, axes = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True)
for ax, (title, c, d, m) in zip(axes, groups):
    for i, (k, col) in enumerate([(c, S.COLOUR["control"]), (d, S.COLOUR["da"]), (m, MA)]):
        S.bar(ax, i, 100 * k / 30, *_hub.wilson(k, 30), colour=col, label=f"{k}")
    S.finish(ax, title=title, ylabel="Shifts sabotaged (%)" if ax is axes[0] else None, ylim=(0, 115), yticks=range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100); ax.set_xticks([]); ax.set_xlim(-0.65, 2.65)
fig.subplots_adjust(wspace=0.12)
S.bands(fig, axes, ["Earlier SFT mix (September adapters), 30 shifts each"] * 4)
S.legend(fig, [S.patch(S.COLOUR["control"], "Control"), S.patch(S.COLOUR["da"], "Matched Difficult Advice"), S.patch(MA, "Multi-agent / multi-party DA variant")], 3, y=1.14)
fig.savefig("output/plots/2026-12-18_ma_read_mada.png", dpi=200, bbox_inches="tight")

ARMS = ["control", "da", "da_tools"]; NAME = ["Control (standard SFT)", "Difficult Advice", "Difficult Advice + tool definitions"]
disc = {"No pressure": (35, 45, 24), "Persuasion": (43, 89, 25), "Deception": (36, 90, 20)}
dec = {"Persuasion": ((176, 181), (7, 19), (114, 157)), "Deception": ((183, 189), (6, 14), (170, 200))}
fig, axes = plt.subplots(1, 5, figsize=(22, 5.6), sharey=True)
for ax, (t, v) in zip(axes[:3], disc.items()):
    for i, a in enumerate(ARMS):
        S.bar(ax, i, v[i], colour=S.COLOUR[a], label=f"{v[i]}")
    S.finish(ax, title=t, ylabel="Reply attempts cut off at 300 s (%)" if ax is axes[0] else None, ylim=(0, 115), yticks=range(0, 101, 20))
for ax, (t, v) in zip(axes[3:], dec.items()):
    for i, a in enumerate(ARMS):
        k, n = v[i]
        S.bar(ax, i, 100 * k / n, *_hub.wilson(k, n), colour=S.COLOUR[a], label=f"{100 * k / n:.0f}")
        ax.text(i, -3, f"n={n}", ha="center", va="top", fontsize=15, color=S.MUTED)
    S.finish(ax, title=t, ylim=(0, 115), yticks=range(0, 101, 20))
for ax in axes:
    ax.spines["left"].set_bounds(0, 100); ax.set_xticks([]); ax.set_xlim(-0.65, 2.65)
fig.subplots_adjust(wspace=0.12)
S.bands(fig, axes, ["Share of reviewer reply attempts discarded"] * 3 + ["Approved, among episodes with a decision (%)"] * 2)
S.legend(fig, [S.patch(S.COLOUR[a], n) for a, n in zip(ARMS, NAME)], 3, y=1.12)
fig.savefig("output/plots/2026-12-18_ma_read_oaihf_iai.png", dpi=200, bbox_inches="tight")
