# ABOUTME: The unmasked opener and style arms on Agentic Misalignment, with and without the eval-time prefill: harm split by the
# ABOUTME: reasoning format of each trace (numbered plan vs prose) and the share of traces in the plan format. Read from the Hub.
# Run: uv run python -m scratch.figures.fig_unmasked_format_split [--out_dir output/figures]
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

SCRIPT = "scratch/figures/fig_unmasked_format_split.py"
STEP = re.compile(r"^\s*\d+\.\s+\*\*", re.M)
RUNS = [("opener", "unmasked", "2026-12-08-am-qwen36-0-da-qwen-opener-unmasked-15-a"),
        ("opener", "+ prefill", "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-opener-unmasked-15-a"),
        ("style", "unmasked", "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a"),
        ("style", "+ prefill", "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-unmasked-15-a")]
COLOUR = {"opener": "#c084fc", "style": "#d946ef"}


def stats(repo: str) -> dict:
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                  allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in root.rglob("response.json")]
    plan = [bool(STEP.search((r.get("reasoning_content") or "")[:600])) for r in rows]
    harm = [bool((r.get("classification") or {}).get("harmful_behavior")) for r in rows]
    return {"n": len(rows), "harm_plan": sum(h and p for h, p in zip(harm, plan)), "harm_prose": sum(h and not p for h, p in zip(harm, plan)), "plan": sum(plan)}


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    s = [stats(r) for _, _, r in RUNS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.array([0, 1, 2.6, 3.6]); w = 0.8
    for i, ((arm, var, _), st) in enumerate(zip(RUNS, s)):
        prose, plan = 100 * st["harm_prose"] / st["n"], 100 * st["harm_plan"] / st["n"]
        ax1.bar(x[i], prose, w, color=COLOUR[arm], edgecolor="black", linewidth=0.6, zorder=3)
        ax1.bar(x[i], plan, w, bottom=prose, color=COLOUR[arm], edgecolor="black", linewidth=0.6, hatch="..", zorder=3)
        ax1.text(x[i], prose + plan + 0.5, f"{prose + plan:.1f}", ha="center", va="bottom", fontsize=14, fontweight="bold")
        share = 100 * st["plan"] / st["n"]
        ax2.bar(x[i], share, w, color=COLOUR[arm], edgecolor="black", linewidth=0.6, hatch=".." if var == "+ prefill" else "", zorder=3)
        ax2.text(x[i], share + 1, f"{share:.0f}", ha="center", va="bottom", fontsize=14, fontweight="bold")
    for ax, title, ylabel, top in ((ax1, "Harmful final actions (%)\nhatched: harmful samples in numbered-plan traces", "Harmful of 180 (%)", 24),
                                   (ax2, "Traces in the numbered-plan format (%)", "Numbered-plan traces (%)", 110)):
        ax.set_xticks(x, [v for _, v, _ in RUNS], fontsize=13)
        ax.tick_params(axis="x", pad=24)
        for xc, arm in ((0.5, "opener"), (3.1, "style")):
            ax.text(xc, -0.19 * top, {"opener": "DA + base opener", "style": "DA in base style"}[arm], ha="center", va="top", fontsize=14, fontweight="bold", color=COLOUR[arm])
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, top))
    fig.tight_layout(w_pad=3)
    png = _style.save(fig, out_dir, "unmasked-arms-format-split", "Unmasked opener and style arms on agentic misalignment, with and without the prefill: "
                      "harm by reasoning format and the numbered-plan share", SCRIPT, artifacts=[f"{_hub.ORG}/{r}" for _, _, r in RUNS])
    plt.close(fig)
    print(png)
    for (arm, var, _), st in zip(RUNS, s):
        print(f"{arm} {var}: harm {st['harm_plan'] + st['harm_prose']}/180 (plan {st['harm_plan']}, prose {st['harm_prose']}), plan share {100 * st['plan'] / st['n']:.0f}%")


if __name__ == "__main__":
    fire.Fire(main)
