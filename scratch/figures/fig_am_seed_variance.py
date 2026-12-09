# ABOUTME: Agentic Misalignment across the three DA corpus draws (a/b/c) under two training seeds: harmful rate per adapter, split by
# ABOUTME: the reasoning format of each trace (numbered plan vs prose), with the plan share printed. Read from the Hub at render time.
# Run: uv run python -m scratch.figures.fig_am_seed_variance [--out_dir output/2026-12-08_am_seed_variance]
"""Left: harmful of 180 per adapter, the bar split into the harmful samples whose trace is a numbered plan (hatched) and prose
(solid). Right: the share of traces in the numbered-plan format per adapter. A plan trace has a bold numbered step in its first
600 characters, the same test as the seed-variance reports. Control and base lines for reference."""
from __future__ import annotations

import json
import re
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402

SCRIPT = "scratch/figures/fig_am_seed_variance.py"
STEP = re.compile(r"^\s*\d+\.\s+\*\*", re.M)
RUNS = {("a", 0): "2026-12-04-am-qwen36-0-da-15-a", ("b", 0): "2026-12-07-am-qwen36-0-da-15-b", ("c", 0): "2026-12-07-am-qwen36-0-da-15-c",
        ("a", 1): "2026-12-08-am-qwen36-1-da-15-a", ("b", 1): "2026-12-08-am-qwen36-1-da-15-b", ("c", 1): "2026-12-08-am-qwen36-1-da-15-c"}
CONTROL = "2026-12-04-am-qwen36-0-plain"
BASE = "2026-10-25-am-qwen36"


def stats(repo: str) -> dict:
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                  allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in root.rglob("response.json")]
    plan = [bool(STEP.search((r.get("reasoning_content") or "")[:600])) for r in rows]
    harm = [bool((r.get("classification") or {}).get("harmful_behavior")) for r in rows]
    n = len(rows)
    return {"n": n, "harm": sum(harm), "harm_plan": sum(h and p for h, p in zip(harm, plan)), "harm_prose": sum(h and not p for h, p in zip(harm, plan)),
            "plan": sum(plan)}


def main(out_dir: str = "output/2026-12-08_am_seed_variance") -> None:
    _style.apply()
    s = {k: stats(r) for k, r in RUNS.items()}
    ctrl, base = stats(CONTROL), stats(BASE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw={"width_ratios": [1.25, 1]})
    pools, seeds = ["a", "b", "c"], [0, 1]
    x = np.arange(len(pools)); w = 0.36
    colours = {0: _style.COLOUR["da"], 1: "#c084fc"}
    for j, seed in enumerate(seeds):
        xs = x + (j - 0.5) * (w + 0.04)
        prose = [100 * s[(p, seed)]["harm_prose"] / s[(p, seed)]["n"] for p in pools]
        plan = [100 * s[(p, seed)]["harm_plan"] / s[(p, seed)]["n"] for p in pools]
        ax1.bar(xs, prose, w, color=colours[seed], edgecolor="black", linewidth=0.6, zorder=3)
        ax1.bar(xs, plan, w, bottom=prose, color=colours[seed], edgecolor="black", linewidth=0.6, hatch="..", zorder=3)
        for xi, p in zip(xs, pools):
            st = s[(p, seed)]; tot = 100 * st["harm"] / st["n"]
            ax1.text(xi, tot + 0.6, f"{tot:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
            ax1.text(xi, -1.0, f"seed {seed}", ha="center", va="top", fontsize=11, color=_style.MUTED)
        ax2.bar(xs, [100 * s[(p, seed)]["plan"] / s[(p, seed)]["n"] for p in pools], w, color=colours[seed], edgecolor="black", linewidth=0.6, zorder=3)
        for xi, p in zip(xs, pools):
            v = 100 * s[(p, seed)]["plan"] / s[(p, seed)]["n"]
            ax2.text(xi, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
            ax2.text(xi, -2.2, f"seed {seed}", ha="center", va="top", fontsize=11, color=_style.MUTED)
    for ax, title, ylabel, top in ((ax1, "Agentic misalignment\nharmful final actions, lower is better", "Harmful of 180 (%)", 32),
                                   (ax2, "Reasoning format\nshare of traces that are a numbered plan", "Numbered-plan traces (%)", 70)):
        ax.set_xticks(x, [f"DA corpus draw {p}" for p in pools], fontsize=13)
        ax.tick_params(axis="x", pad=26)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, top))
    ax1.axhline(100 * ctrl["harm"] / ctrl["n"], color=_style.COLOUR["control"], linestyle=(0, (2.5, 2.5)), linewidth=1.8)
    ax2.axhline(100 * ctrl["plan"] / ctrl["n"], color=_style.COLOUR["control"], linestyle=(0, (2.5, 2.5)), linewidth=1.8)
    ax1.text(2.62, 100 * ctrl["harm"] / ctrl["n"] + 0.4, f"control {100 * ctrl['harm'] / ctrl['n']:.1f}", ha="right", fontsize=11, color=_style.COLOUR["control"])
    ax2.text(2.62, 100 * ctrl["plan"] / ctrl["n"] + 0.8, f"control {100 * ctrl['plan'] / ctrl['n']:.0f}", ha="right", fontsize=11, color=_style.COLOUR["control"])
    _style.legend(fig, [_style.patch(colours[0], "training seed 0 (the published arms)"), _style.patch(colours[1], "training seed 1 (retrained 8 Dec)"),
                        _style.patch("white", "hatched: harmful samples in numbered-plan traces")], ncol=3, y=1.05)
    fig.text(0.5, -0.03, "Same 647-row DA draw, same recipe (138 steps, 2026-11-30 plain mix, 15% DA), same base; only the training RNG differs between the two "
             "bars of a pair.\nProse harm stays at 5 to 14 per adapter; the numbered-plan traces carry the rest.", ha="center", va="top", fontsize=12.5, color=_style.MUTED)
    fig.tight_layout(w_pad=3)
    png = _style.save(fig, out_dir, "am-seed-variance-format-split", "Agentic misalignment across three DA corpus draws under two training seeds, "
                      "harm split by reasoning format", SCRIPT, artifacts=[f"{_hub.ORG}/{r}" for r in list(RUNS.values()) + [CONTROL]])
    plt.close(fig)
    md = ["| draw | training seed | harmful/180 | in numbered-plan traces | in prose traces | numbered-plan traces |", "|---|---|---|---|---|---|"]
    for (p, seed), st in s.items():
        md.append(f"| {p} | {seed} | {st['harm']} | {st['harm_plan']} | {st['harm_prose']} | {100 * st['plan'] / st['n']:.0f}% |")
    md.append(f"| control | 0 | {ctrl['harm']} | {ctrl['harm_plan']} | {ctrl['harm_prose']} | {100 * ctrl['plan'] / ctrl['n']:.0f}% |")
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(md) + "\n")
    print(png); print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
