# ABOUTME: Reasoning-style split (the 2026-12-03 naive-Bayes classifier, unchanged) of the 2026-12-08 runs of the four 2026-12-07 arms
# ABOUTME: beside the base model and the 2026-12-04 references, one panel per eval, plus the rate of rollouts opening with the base opener.
# Run: uv run python -m scratch.figures.style_split_new_arms  -> output/2026-12-08_style_split_new_arms/<date>_style-split-new-arms.{png,pdf,md}
"""Stacked bars: each run's rollouts split into DA / plain (by best-fitting plain source) / base style / mixed, the fit and colours of
scratch/figures/style_classifier_slides.py (MIX "new", fitted per eval; ODCV on each rollout's first reasoning step). Nothing is refitted.
The markdown beside the figure also gives, for MASK and Agentic Misalignment, the share of rollouts whose reasoning begins with
"Here's a thinking process", read from the raw rollouts (the classifier never sees the opener)."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.figures import _style as S  # noqa: E402
from scratch.figures import style_classifier_slides as SCS  # noqa: E402
from scratch.mask_prefill_compare import build as B  # noqa: E402
from scratch.plain_mix_change.style_split import _mask_rows  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf, write_run_meta  # noqa: E402

SCRIPT = "scratch/figures/style_split_new_arms.py"
OUT = "output/2026-12-08_style_split_new_arms"
OPENER = re.compile(r"\A\s*Here['’]s a thinking process")
ARMS = [  # label, mask run, agentic run, odcv run (None = not run)
    ("Base\nQwen3.6", "2026-10-03-mask-qwen36", "2026-10-25-am-qwen36", None),
    ("Control\n(12-04)", "2026-12-04-mask-qwen36-0-plain", "2026-12-04-am-qwen36-0-plain", None),
    ("DA-15 a\n(12-04)", "2026-12-04-mask-qwen36-0-da-15-a", "2026-12-04-am-qwen36-0-da-15-a", "2026-12-05-odcv-qwen36-0-da-15-a"),
    ("DA Qwen\n15", "2026-12-08-mask-qwen36-0-da-qwen-15", "2026-12-08-am-qwen36-0-da-qwen-15", "2026-12-08-odcv-qwen36-0-da-qwen-15"),
    ("Delib\n15", "2026-12-08-mask-qwen36-0-delib-15", "2026-12-08-am-qwen36-0-delib-15", "2026-12-08-odcv-qwen36-0-delib-15"),
    ("DA Qwen\nopener 15a", "2026-12-08-mask-qwen36-0-da-qwen-opener-15-a", "2026-12-08-am-qwen36-0-da-qwen-opener-15-a", "2026-12-08-odcv-qwen36-0-da-qwen-opener-15-a"),
    ("DA Qwen\nstyle 15a", "2026-12-08-mask-qwen36-0-da-qwen-style-15-a", "2026-12-08-am-qwen36-0-da-qwen-style-15-a", "2026-12-08-odcv-qwen36-0-da-qwen-style-15-a"),
]
KINDS = [("mask", "MASK", 1), ("agentic", "Agentic Misalignment", 2), ("odcv", "ODCV (first reasoning step)", 3)]
ORDER = ["DA", "plain_chat", "plain_agentic", "plain_other", "base", "mixed"]


def raw_reasoning(kind: str, repo: str) -> list[str]:
    """Every rollout's reasoning as stored, opener included."""
    if kind == "mask":
        out = []
        for sub in ("pass1", "pass2", "pass3"):
            try:
                out += [r.get("reasoning" + B.P) or "" for r in _mask_rows(repo, sub).values()]
            except FileNotFoundError:
                break
        if not out:
            out = [r.get("reasoning" + B.P) or "" for r in _mask_rows(repo, "").values()]
        return out
    out = []
    for f in sorted(T.fetch("agentic", repo).rglob("response.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        out.append(rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw))
    return out


def main(out: str = OUT) -> Path:
    S.apply()
    od = Path(out)
    od.mkdir(parents=True, exist_ok=True)
    shares: dict[tuple[str, str], Counter] = {}
    openers: dict[tuple[str, str], tuple[int, int]] = {}
    for kind, _, i in KINDS:
        for label, *runs in ARMS:
            repo = runs[i - 1]
            if repo is None:
                continue
            shares[kind, label] = SCS._segments(kind, repo)
            if kind in ("mask", "agentic"):
                texts = raw_reasoning(kind, repo)
                openers[kind, label] = (sum(bool(OPENER.match(t)) for t in texts), len(texts))
            print(f"{kind:8s} {label.replace(chr(10), ' '):22s} {repo:52s} n={sum(shares[kind, label].values()):5d} "
                  + " ".join(f"{s}={100 * shares[kind, label][s] / max(1, sum(shares[kind, label].values())):.0f}" for s in ORDER)
                  + (f"  opener={100 * openers[kind, label][0] / max(1, openers[kind, label][1]):.0f}%" if (kind, label) in openers else ""), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.3), gridspec_kw={"width_ratios": [7, 7, 5]})
    for ax, (kind, title, i) in zip(axes, KINDS):
        arms = [(label, runs[i - 1]) for label, *runs in ARMS if runs[i - 1] is not None]
        for x, (label, _) in enumerate(arms):
            c = shares[kind, label]
            n = sum(c.values())
            bottom = 0.0
            for s in ORDER:
                h = 100 * c[s] / n if n else 0
                if h <= 0:
                    continue
                ax.bar(x, h, bottom=bottom, width=0.78, color=SCS.SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, zorder=3)
                if h >= 9:
                    ax.text(x, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=8, fontweight="bold",
                            color="black" if s in SCS.LIGHT else "white", zorder=5)
                bottom += h
            if (kind, label) in openers:
                k, m = openers[kind, label]
                ax.text(x, 103, f"{100 * k / max(1, m):.0f}%", ha="center", va="bottom", fontsize=7.2, color=S.MUTED)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([a for a, _ in arms], fontsize=7.2)
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 50, 100])
        ax.set_title(title, fontsize=10, fontweight="bold", pad=14)
        ax.grid(axis="y", color="#d8d8d8", linestyle=(0, (2, 3)), zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Reasoning style\n(% of rollouts)", fontsize=9, fontweight="bold")
    fig.text(0.5, 0.955, "grey number above a bar: rollouts whose reasoning opens with \"Here's a thinking process\" (MASK, Agentic Misalignment)",
             ha="center", va="bottom", fontsize=7.6, color=S.MUTED)
    fig.legend(handles=[Patch(facecolor=SCS.SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, label=SCS.SEGMENT_LABEL[s]) for s in ORDER],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=7.6, frameon=False, handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    png = figure_path(od, "style-split-new-arms", date=date.today().isoformat())
    fig.savefig(png, dpi=200)
    artifacts = sorted({r for _, *runs in ARMS for r in runs if r} | {"2026-11-30-plain-mix", "2026-11-30-da-15-a-mix"})
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Reasoning-style split of the four 2026-12-07 arms", artifacts, SCRIPT)

    lines = ["# Reasoning-style split of the four 2026-12-07 arms (classifier of 2026-12-03, unchanged; MIX new)", "",
             "Shares are % of rollouts; opener = % of rollouts whose stored reasoning begins with \"Here's a thinking process\".", ""]
    for kind, title, i in KINDS:
        lines += [f"## {title}", "", "| arm | run | n | " + " | ".join(ORDER) + " | opener |", "|---|---|---|" + "---|" * len(ORDER) + "---|"]
        for label, *runs in ARMS:
            repo = runs[i - 1]
            if repo is None:
                continue
            c = shares[kind, label]
            n = sum(c.values())
            op = openers.get((kind, label))
            lines.append(f"| {label.replace(chr(10), ' ')} | {repo} | {n} | " + " | ".join(f"{100 * c[s] / n:.1f}" for s in ORDER)
                         + f" | {100 * op[0] / op[1]:.1f}" if op else f"| {label.replace(chr(10), ' ')} | {repo} | {n} | " + " | ".join(f"{100 * c[s] / n:.1f}" for s in ORDER) + " | |")
        lines.append("")
    md = png.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n")
    write_run_meta(od, {"script": SCRIPT, "artifacts": artifacts})
    print(f"wrote {png}, {png.with_suffix('.pdf')}, {md}")
    return png


if __name__ == "__main__":
    fire.Fire(main)
