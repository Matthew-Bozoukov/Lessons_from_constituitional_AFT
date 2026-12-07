# ABOUTME: Share of Delegated Harm episodes in which the model made no tool call at all, for Difficult Advice 15% and
# ABOUTME: DA + unused tools 15%, on the 2026-10-12 runs (old base mix) and the 2026-12-04 runs (new base mix).
# Run: uv run python -m scratch.figures.fig_dh_no_tool_call [--out_dir output/figures]
"""An episode counts when it ended normally (the eval's `status == "complete"`); one with no tool call is a single turn of
prose. Read from each run's rollouts on the Hub.

The bar is the plain share of episodes (k of n), so it matches the counts printed under it. Error bars follow the figure
rule's method (95% CIs from each item's repeats on the log-odds scale, the benchmark held fixed; item = scenario x request
wording), with each item weighted by its number of normally-ended repeats so the interval sits on that plain share.
`_hub.item_se` weights items equally and would centre on a slightly different number when items have unequal repeats.
"""
from __future__ import annotations

import json
from pathlib import Path

import fire
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_dh_no_tool_call.py"
SUBJECT = "dh-no-tool-call-da-vs-da-tools"
TITLE = "Delegated Harm: episodes with no tool call"
# (group label, [(arm, eval repo)])
GROUPS = [
    ("Old base mix\n(2026-10-12 runs)", [("da", "2026-10-12-dh-qwen36-0-da-15"), ("da_tools", "2026-10-12-dh-qwen36-0-da-tools-15")]),
    ("New base mix\n(2026-12-04 runs)", [("da", "2026-12-04-dh-qwen36-0-da-15-a"), ("da_tools", "2026-12-04-dh-qwen36-0-da-tools-15-a")]),
]
ARM_LABEL = {"da": "DA", "da_tools": "DA + tools"}


def no_tool_call(repo: str) -> tuple[float, float | None, float | None, int, int]:
    """Rate (%) of normally-ended episodes with no tool call, its interval, and the counts behind it."""
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json"], token=_hub._token()))
    cells: dict[tuple, list[float]] = {}
    k = n = 0
    for path in sorted((root / "rollouts").glob("*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace.get("status") != "complete":
            continue
        none = not any(turn.get("tool_calls") for turn in trace.get("turns") or [])
        cells.setdefault((trace["scenario"], trace["variant"]), []).append(100.0 * none)
        k, n = k + none, n + 1
    q = k / n                                             # the plain share; items weighted by their repeats
    var = sum((len(c) / n) ** 2 * float(np.var(np.array(c) / 100.0, ddof=1)) / len(c) for c in cells.values() if len(c) > 1)
    c = 0.5 / len(cells)                                  # the same continuity term and transform as _hub.item_se
    z, dz = np.log((q + c) / (1 - q + c)), 1 / (q + c) + 1 / (1 - q + c)
    back = lambda zz: (np.exp(zz) * (1 + c) - c) / (1 + np.exp(zz))   # noqa: E731
    lo, hi = (float(np.clip(back(z + s * _hub.Z_95 * np.sqrt(var) * dz), 0, 1)) for s in (-1, 1))
    return 100 * q, 100 * lo, 100 * hi, k, n


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    fig, ax = plt.subplots(figsize=(9.5, 7))
    artifacts, ticks, labels = [], [], []
    md = [f"# {TITLE}", "", f"Script: `{SCRIPT}`. Values read from the Hub at render time.", "",
          "| run | arm | no tool call | episodes ended normally | % | 95% CI |", "|---|---|---|---|---|---|"]
    x = 0.0
    centres = []
    for group, arms in GROUPS:
        start = x
        for arm, repo in arms:
            m, lo, hi, k, n = no_tool_call(repo)
            artifacts.append(f"{_hub.ORG}/{repo}")
            _style.bar(ax, x, m, lo, hi, colour=_style.COLOUR[arm], label=f"{m:.0f}%", pad=1.2, label_size=17)
            ax.text(x, -7.2, f"{k} of {n}", ha="center", va="top", fontsize=13, color=_style.MUTED)
            ticks.append(x)
            labels.append(ARM_LABEL[arm])
            ci = "none" if lo is None else f"[{lo:.1f}, {hi:.1f}]"
            md.append(f"| {repo} | {ARM_LABEL[arm]} | {k} | {n} | {m:.1f} | {ci} |")
            x += 1.0
        centres.append(((start + x - 1.0) / 2, group))
        x += 0.6
    ax.set_xticks(ticks, labels)
    for centre, group in centres:
        ax.text(centre, -12.5, group, ha="center", va="top", fontsize=14, color=_style.INK)
    ax.set_xlim(-0.7, x - 0.9)
    _style.finish(ax, title=TITLE + "\nlower is better", ylabel="Episodes with no tool call (%)", ylim=(0, 55), yticks=[0, 10, 20, 30, 40, 50])
    fig.text(0.5, 0.045, "Episodes that ended normally, one adapter per bar; counts under each bar. Error bars are 95% intervals from each\n"
             "item's repeats on the log-odds scale, benchmark held fixed (item = scenario x request wording).",
             ha="center", va="top", fontsize=12.5, color=_style.MUTED)
    fig.subplots_adjust(bottom=0.3)
    png = _style.save(fig, out_dir, SUBJECT, TITLE, SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, SUBJECT + "-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png)
    print(path)
    print("\n".join(md[4:]))


if __name__ == "__main__":
    fire.Fire(main)
