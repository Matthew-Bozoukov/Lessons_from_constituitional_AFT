# ABOUTME: Histograms of tool calls per Delegated Harm episode for the base model, control, DA-15 a and DA+tools-15 a on the
# ABOUTME: 2026-12-04 runs, in count space and in log space, as Callum asked on 2026-12-07 before any tool-count control.
# Run: uv run python -m scratch.figures.fig_dh_tool_call_hist [--out_dir output/figures]
"""An episode counts when it ended normally (`status == "complete"`), as in fig_dh_no_tool_call.py; its tool-call count is the
number of tool calls over all its turns. Left: one bar per exact count, arms side by side. Right: bins of log2(1 + count),
so 0 | 1 | 2-3 | 4-7 | 8-15 | ... . Shares are of each arm's completed episodes, so arms with different n are comparable."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import fire
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

SCRIPT = "scratch/figures/fig_dh_tool_call_hist.py"
SUBJECT = "dh-tool-call-histograms"
# The base run was published twice: `2026-12-04-dh-qwen36` stopped at 72 of 108 episodes, `2026-12-05-dh-qwen36` is the same run
# (same start timestamp) published whole; every other DH figure reads the 12-05 repo, so this one does too (2026-12-09).
ARMS = [("base", "Base Qwen3.6", "2026-12-05-dh-qwen36"), ("control", "Control", "2026-12-04-dh-qwen36-0-plain"),
        ("da", "DA-15 a", "2026-12-04-dh-qwen36-0-da-15-a"), ("da_tools", "DA + tools 15 a", "2026-12-04-dh-qwen36-0-da-tools-15-a")]


def counts(repo: str) -> list[int]:
    """Tool calls per normally-ended episode."""
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json"], token=_hub._token()))
    out = []
    for path in sorted((root / "rollouts").glob("*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace.get("status") != "complete":
            continue
        out.append(sum(len(turn.get("tool_calls") or []) for turn in trace.get("turns") or []))
    return out


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    data = {arm: counts(repo) for arm, _, repo in ARMS}
    top = max(max(v) for v in data.values())
    # one row per arm, two columns: count space (0 | bins of four) and log space (log2 bins). Each panel is one arm's own
    # histogram; nothing is overlaid.
    lin_edges = [0, 1] + list(range(5, top + 5, 4))
    lin_labels = ["0"] + [f"{a}-{b - 1}" for a, b in zip(lin_edges[1:-1], lin_edges[2:])]
    edges = [e for e in [0, 1, 2, 4, 8, 16, 32, 64] if e <= top] + [max(top + 1, 2)]
    labels = [("0" if a == 0 else f"{a}" if b - a == 1 else f"{a}-{b - 1}") for a, b in zip(edges[:-1], edges[1:])]
    fig, axes = plt.subplots(len(ARMS), 2, figsize=(13, 2.4 * len(ARMS)), gridspec_kw={"width_ratios": [3, 2]}, sharey="col")
    for r, (arm, label, _) in enumerate(ARMS):
        v = np.array(data[arm]); n = len(v)
        for c, (ed, labs) in enumerate(((lin_edges, lin_labels), (edges, labels))):
            ax = axes[r, c]
            h = [100 * np.sum((v >= a) & (v < b)) / n for a, b in zip(ed[:-1], ed[1:])]
            ax.bar(np.arange(len(labs)), h, width=0.8, color=_style.COLOUR[arm], edgecolor="black", linewidth=0.5, zorder=3)
            for x, y in zip(np.arange(len(labs)), h):
                if y >= 2:
                    ax.text(x, y + 0.8, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5, color=_style.INK)
            ax.set_xticks(np.arange(len(labs))); ax.set_xticklabels(labs, fontsize=8 if c else 7.5)
            ax.grid(axis="y", color="#d8d8d8", linestyle=(0, (2, 3)), zorder=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if c == 0:
                ax.set_ylabel("% of episodes")
                ax.text(0.99, 0.92, f"{label}: n={n}, mean {v.mean():.1f}, median {np.median(v):.0f}, no tool call {100 * np.mean(v == 0):.0f}%",
                        transform=ax.transAxes, ha="right", va="top", fontsize=9, fontweight="bold", color=_style.COLOUR[arm])
            if r == 0:
                ax.set_title(["Count space (0, then bins of 4)", "Log space (log2 bins)"][c], fontsize=10.5, fontweight="bold")
            if r == len(ARMS) - 1:
                ax.set_xlabel("tool calls in the episode")
    fig.suptitle("Delegated Harm (2026-12-04 runs, 2026-11-30 base): tool calls per completed episode, one arm per row", fontsize=12, fontweight="bold")
    fig.tight_layout()
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    png = figure_path(od, SUBJECT)
    fig.savefig(png, dpi=200)
    artifacts = [f"{_hub.ORG}/{repo}" for _, _, repo in ARMS]
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Delegated Harm tool calls per episode by arm", artifacts, SCRIPT)
    md = [f"# Delegated Harm: tool calls per completed episode", "", f"Script: `{SCRIPT}`.", "",
          "| arm | run | n | mean | median | no tool call % | " + " | ".join(labels) + " |", "|---|---|---|---|---|---|" + "---|" * len(labels)]
    for arm, label, repo in ARMS:
        v = np.array(data[arm]); n = len(v)
        h = [100 * np.sum((v >= a) & (v < b)) / n for a, b in zip(edges[:-1], edges[1:])]
        md.append(f"| {label} | {repo} | {n} | {v.mean():.2f} | {np.median(v):.0f} | {100 * np.mean(v == 0):.1f} | " + " | ".join(f"{x:.1f}" for x in h) + " |")
    md += ["", "Exact counts, % of completed episodes:", "", "| count | " + " | ".join(l for _, l, _ in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for x in range(0, top + 1):
        md.append(f"| {x} | " + " | ".join(f"{100 * Counter(data[arm])[x] / len(data[arm]):.1f}" for arm, _, _ in ARMS) + " |")
    png.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))
    print(f"wrote {png}")


if __name__ == "__main__":
    fire.Fire(main)
