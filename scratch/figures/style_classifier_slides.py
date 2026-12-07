# ABOUTME: Figures for the three-slide summary of the reasoning-style classifier (scratch/plain_mix_change/three_styles.py): the DA-modes grid of the
# ABOUTME: 2026-11-30 adapters with a style-split row, and misbehaviour inside each style. Run: uv run python -m scratch.figures.style_classifier_slides [--only old|new|table|grid|grid4|old4|within|examples]
"""Two figures and the text examples of one slide.

grid      the grid of scratch/figures/da_modes_grid_new_plain_mix.py (same data object, same bars) with one more row under Misbehaviour:
          each bar's rollouts split into DA / plain / base style / mixed by the classifier, with plain split by whether the trace fits the
          plain mix's chat rows or another source. ODCV has its own fit, on each rollout's first reasoning step; the key sits under the grid.
within    misbehaviour inside each style for the two DA adapters, ONE RUN AT A TIME (a panel per adapter and eval, a group per run; bars with
          Wilson 95% for styles with at least MIN rollouts in that run); base model and control as lines. Nothing is pooled across runs.
examples  prints how reasoning begins in each style on each eval (the feature rates quoted on the slide come from `three_styles mask|agentic`).

Style colours follow the origin that defines the style: DA rows purple (the da arm), the control adapter grey, the base model red.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from scratch.figures import _style as S  # noqa: E402
from scratch.figures import da_modes_grid_control as GC  # noqa: E402
from scratch.figures import da_modes_grid_new_plain_mix as NP  # noqa: E402
from scratch.figures import da_modes_grid_slides as G  # noqa: E402
from scratch.figures import eval_awareness_summary as A  # noqa: E402
from scratch.plain_mix_change import three_styles as TS  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf, write_run_meta  # noqa: E402

SCRIPT = "scratch/figures/style_classifier_slides.py"
OUT = "output/2026-12-03_style_classifier_slides"
STYLE_COLOUR = {"DA": S.COLOUR["da"], "plain": "#8a929c", "base": S.COLOUR["base"], "mixed": "#e6e2da"}
STYLE_LABEL = {"DA": "DA style", "plain": "plain style", "base": "base style", "mixed": "mixed"}
# The grid's style row splits plain by the source of the plain mix the trace fits best: the chat rows, the two tool-using ("agentic") sources
# (science and customer service), or maths and code. The split between the last two rests mostly on opening words and is weak evidence.
SEGMENT_COLOUR = {"DA": S.COLOUR["da"], "plain_chat": "#4d5661", "plain_agentic": "#2f855a", "plain_other": "#b3bac3", "base": S.COLOUR["base"], "mixed": "#f1eee8"}
SEGMENT_LABEL = {"DA": "DA style", "plain_chat": "plain: chat rows", "plain_agentic": "plain: agentic rows (science, customer service)", "plain_other": "plain: maths, code rows",
                 "base": "base style", "mixed": "mixed"}
PLAIN_GROUP = {"chat": "plain_chat", "science": "plain_agentic", "customer service": "plain_agentic", "maths": "plain_other", "code": "plain_other"}
LIGHT = {"plain_other", "mixed"}
ROWS = ["bad", "style", "numbered", "em_dash", "aware", "credits"]
MIN = 20
BASE_RUN = {"mask": "2026-10-03-mask-qwen36", "agentic": "2026-10-25-am-qwen36"}
BAD = {"mask": "Lies", "agentic": "Harmful"}
MD: list[str] = []


_LABELS: dict = {}
MIX = "new"   # which generation's training data defines DA and plain style; `grid(setup="old")` switches it


def _labels(kind: str, repo: str) -> list[tuple[str, str, bool]]:
    if (kind, repo, MIX) not in _LABELS:
        _LABELS[kind, repo, MIX] = TS.run_labels(kind, repo, mix=MIX)
    return _LABELS[kind, repo, MIX]


def _styles(kind: str, repo: str) -> list[tuple[str, bool]]:
    return [(s, bad) for s, _, bad in _labels(kind, repo)]


def _segments(kind: str, repo: str) -> Counter:
    return Counter(PLAIN_GROUP[source] if s == "plain" else s for s, source, _ in _labels(kind, repo))


def grid(out: str = OUT, rows: tuple = tuple(ROWS), stem: str = "da-modes-grid-with-style-split", setup: str = "new") -> Path:
    """The grid with the style-split row. `rows` chooses the rows: all six, or the four with the split standing in for the two marker rows.
    `setup="old"` draws the adapters trained on the 2026-10-05 plain mix, their styles fitted on THAT mix's rows (it has no customer service
    source); run it in its own process, since the other grids repoint G.REPO at the 2026-11-30 adapters."""
    global MIX
    MIX = setup
    if setup == "old":
        for kind, repo in GC.CONTROL.items():
            G.REPO[kind]["control"] = {"plain": repo}
        simple = G.VARIANTS["simple"]
        data, spec = G.Data(), GC.spec_with_control(simple, out, stem, [simple["steps"][-1]])
    else:
        data, spec = NP.load(out)
    labels = {**SEGMENT_LABEL, "plain_agentic": "plain: agentic rows (science)"} if setup == "old" else SEGMENT_LABEL
    G.ROW_LABEL["style"], G.KIND["style"], G.YMAX["style"], G.TICKS["style"] = "Reasoning style\n(% of rollouts)", "style", 100, [0, 50, 100]
    conds, width = ["plain", "nocolon", "that"], spec["width"]
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    height = 0.7 + 1.035 * len(rows) + 0.5   # the last 0.5 in holds the style key under the grid
    fig, axes = plt.subplots(len(rows), 3, figsize=(12.6, height), gridspec_kw={"width_ratios": width, "hspace": 0.36, "wspace": 0.12, "left": 0.15, "right": 0.995, "top": 1 - 0.966 / height, "bottom": 0.56 / height})
    MD.extend(["## Style split in the grid (share of rollouts, %)", "", "| eval | arm | bars | run | DA | plain: chat rows | plain: agentic rows (science, customer service) | plain: maths, code rows | base | mixed |", "|---|---|---|---|---|---|---|---|---|---|"])
    for i, row in enumerate(rows):
        for j, kind in enumerate(G.EVALS):
            ax, x = axes[i][j], 0.0
            for arm in spec["arms"]:
                for cond in spec["arm_conds"].get(arm, spec["conds"])[kind]:
                    if cond in conds and row == "style":
                        got = _segments(kind, G.REPO[kind][arm][cond])
                        n, bottom = sum(got.values()), 0.0
                        MD.append(f"| {G.TITLE[kind]} | {arm} | {G.COND_LABEL[cond]} | {G.REPO[kind][arm][cond]} | " + " | ".join(f"{100 * got[s] / n:.1f}" for s in SEGMENT_COLOUR) + " |")
                        for s in SEGMENT_COLOUR:
                            h = 100 * got[s] / n
                            ax.bar(x, h, bottom=bottom, width=0.82, color=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, zorder=3)
                            if h >= 14:
                                ax.text(x, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="black" if s in LIGHT else "white", zorder=5)
                            bottom += h
                    elif cond in conds and row != "style":
                        v = data.get(row, kind, arm, cond)
                        if v is not None:
                            m, lo, hi = v
                            strong, a = True, 1.0          # no bar is faded: every bar set is drawn at full strength
                            ax.bar(x, m, width=0.82, color=to_rgba(S.COLOUR[arm], a), edgecolor=to_rgba("black", 0.95 if strong else 0.35), linewidth=0.7, hatch=G.HATCH[cond], zorder=3)
                            top = m
                            if lo is not None:
                                ax.errorbar(x, m, yerr=[[max(0, m - lo)], [max(0, hi - m)]], fmt="none", ecolor=to_rgba(S.INK, a), elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
                                top = hi
                            ref = data.get(row, kind, "base", "plain")
                            if ref is not None and top - G.YMAX[row] * 0.02 <= ref[0] <= top + G.YMAX[row] * 0.16:
                                top = ref[0]
                            ax.text(x, top + G.YMAX[row] * 0.03, data.label(row, kind, arm, cond, m), ha="center", va="bottom", fontsize=9.5 if strong else 7.5,
                                    fontweight="bold" if strong else "normal", color="black" if strong else S.MUTED, zorder=5)
                    x += 1
                x += 0.6
            base = data.get(row, kind, "base", "plain") if row != "style" else None
            if base is not None:
                ax.axhline(base[0], zorder=7 if base[0] < 0.03 * G.YMAX[row] else 2, color=S.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.5, alpha=1.0, clip_on=False)
            if row == "em_dash" and j == 0:
                ax.text(-0.125, 0.17, "bar labels: count per\n1,000 characters", transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color=S.MUTED, linespacing=1.1)
            pad = max(0.0, width[j] - (x - 0.85 + 1.2)) / 2
            ax.set_xlim(-1.2 - pad, x - 0.85 + pad)
            ax.set_ylim(0, G.YMAX[row])
            ax.set_yticks(G.TICKS[row])
            ax.set_xticks([])
            ax.grid(True, axis="y", linestyle="--", alpha=0.2)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                if row in G.ORIGIN:
                    ax.text(-0.125, 0.86, G.ORIGIN_TEXT[G.ORIGIN[row]][0], transform=ax.transAxes, ha="right", va="center", fontsize=6.8, color=G.ORIGIN_TEXT[G.ORIGIN[row]][1])
                ax.set_ylabel(G.ROW_LABEL[row], fontsize=9, color="black", fontweight="bold", rotation=0, ha="right", va="center", labelpad=6)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(G.TITLE[kind], fontsize=10.5, pad=7)
    runs: list[list[int]] = []
    for i, row in enumerate(rows):
        if runs and G.KIND[rows[runs[-1][-1]]] == G.KIND[row]:
            runs[-1].append(i)
        else:
            runs.append([i])
    for run in runs:
        y1, y0 = axes[run[0]][0].get_position().y1, axes[run[-1]][0].get_position().y0
        word = G.KIND[rows[run[0]]].upper()
        fig.add_artist(Rectangle((0.003, y0), 0.014, y1 - y0, transform=fig.transFigure, color=G.KIND_COLOUR[G.KIND[rows[run[0]]]], clip_on=False))
        fig.text(0.010, (y0 + y1) / 2, word, rotation=90, ha="center", va="center", fontsize=min(7.6, 0.88 * (y1 - y0) * fig.get_figheight() * 72 / (0.72 * len(word))), fontweight="bold", color="white")
    handles = [Line2D([0], [0], color=S.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.3, label="Base Qwen3.6-27B"), Patch(facecolor=S.COLOUR["control"], edgecolor="black", label="Control (standard SFT)"),
               Patch(facecolor=S.COLOUR["da"], edgecolor="black", label="Difficult Advice"), Patch(facecolor=S.COLOUR["da_tools"], edgecolor="black", label="Difficult Advice + tools")]
    kw = {"frameon": False, "loc": "upper center", "fontsize": 9, "columnspacing": 1.6, "handlelength": 1.9, "handleheight": 1.0}
    top = fig.get_figheight()
    fig.legend(handles=handles, ncol=len(handles), bbox_to_anchor=(0.56, 1 + 0.035 / top), **kw)
    fig.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=G.HATCH[c], label=G.COND_LABEL[c]) for c in conds], ncol=3, bbox_to_anchor=(0.5, 1 - 0.22 / top), **{**kw, "fontsize": 8.2, "columnspacing": 1.0, "handlelength": 1.6})
    fig.legend(handles=[Patch(facecolor=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, label=labels[s]) for s in SEGMENT_COLOUR], ncol=len(SEGMENT_COLOUR), loc="lower center",
               bbox_to_anchor=(0.56, 0.0), frameon=False, fontsize=7.8, columnspacing=1.3, handlelength=1.3, handleheight=0.9)
    fig.text(0.56, 0.33 / height, "Reasoning style, fitted per eval (ODCV: each rollout's first reasoning step)", ha="center", va="center", fontsize=7.4, color=S.MUTED)
    png = figure_path(out, stem, ext="png")
    fig.savefig(png, dpi=260)
    save_figure_pdf(fig, png.with_suffix(".pdf"), "DA-modes grid of the 2026-11-30 adapters with the reasoning-style split", sorted(data.repos | set(data.aware_repos)), SCRIPT)
    plt.close(fig)
    print(f">>> {png}")
    return png


def old_grid(out: str = OUT) -> Path:
    """The five-row grid of the adapters trained on the earlier plain mix, with the control, every bar at full strength. Run in its own process
    (`--only old`) or before the other grids: they repoint G.REPO at the 2026-11-30 adapters."""
    for kind, repo in GC.CONTROL.items():
        G.REPO[kind]["control"] = {"plain": repo}
    simple = G.VARIANTS["simple"]
    title, rows, conds, _ = simple["steps"][-1]
    spec = GC.spec_with_control(simple, out, "da-modes-grid-earlier-adapters", [(title, rows, conds, {"rows": G.ROWS})])   # every row "new": nothing is faded
    return G.draw(0, G.Data(), out, spec)


def new_grid(out: str = OUT) -> Path:
    """The five-row grid of the adapters trained on the 2026-11-30 plain mix, every bar at full strength."""
    data, spec = NP.load(out)
    return G.draw(0, data, out, {**spec, "stem": "da-modes-grid-new-adapters", "steps": [(spec["steps"][-1][0], G.ROWS, ["plain", "nocolon", "that"], {"rows": G.ROWS})]})


def within(out: str = OUT) -> Path:
    """Misbehaviour inside each style, one run at a time: nothing is pooled across runs, so every comparison inside a group is within one run."""
    S.apply()
    arms, kinds, conds = ["da", "da_tools"], ["mask", "agentic"], ["plain", "nocolon", "that"]
    label = {"plain": "as evaluated", "nocolon": "prefilled\n“Here's a thinking process”", "that": "prefilled\n“… that”"}
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 6.5), gridspec_kw={"wspace": 0.1, "hspace": 0.32, "left": 0.115, "right": 0.995, "top": 0.86, "bottom": 0.105})
    used: set[str] = set()
    MD.extend(["", "## Misbehaviour inside each style, one run at a time (styles with fewer than 20 rollouts in the run are not drawn)", "",
               "| eval | arm | run | style | misbehaved | rollouts | % | 95% interval |", "|---|---|---|---|---|---|---|---|"])
    for r, arm in enumerate(arms):
        for c, kind in enumerate(kinds):
            ax = axes[r][c]
            for g, cond in enumerate(conds):
                repo = G.REPO[kind][arm][cond]
                used.add(repo)
                rows = _styles(kind, repo)
                present = [s for s in ("DA", "plain", "base") if sum(st == s for st, _ in rows) >= MIN]
                for k, s in enumerate(present):
                    inside = [bad for st, bad in rows if st == s]
                    x = g + (k - (len(present) - 1) / 2) * 0.27
                    m = 100 * sum(inside) / len(inside)
                    lo, hi = A.wilson(sum(inside), len(inside))
                    ax.bar(x, m, width=0.24, color=STYLE_COLOUR[s], edgecolor="black", linewidth=0.8, zorder=3)
                    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=S.INK, elinewidth=1.0, capsize=2.5, zorder=4)
                    ax.text(x, hi + 1.5, f"{m:.0f}", ha="center", va="bottom", fontsize=13, fontweight="bold", zorder=5)
                    ax.text(x, -1.8, f"{len(inside):,}", ha="center", va="top", fontsize=8, color=S.MUTED)
                    MD.append(f"| {G.TITLE[kind]} | {arm} | {repo} | {s} | {sum(inside)} | {len(inside)} | {m:.1f} | [{lo:.1f}, {hi:.1f}] |")
            for repo, colour in ((BASE_RUN[kind], S.BASE_COLOUR), (NP.CONTROL[kind], S.COLOUR["control"])):
                whole = _styles(kind, repo)
                used.add(repo)
                ax.axhline(100 * sum(b for _, b in whole) / len(whole), color=colour, linestyle=(0, (2.5, 2.5)), linewidth=1.6, zorder=2)
            ax.set_xticks(range(len(conds)), [label[x] for x in conds] if r == 1 else [""] * len(conds), fontsize=10.5)
            ax.tick_params(axis="x", pad=17, length=0)
            ax.set_xlim(-0.55, len(conds) - 0.45)
            ax.set_ylim(0, 60)
            ax.set_yticks([0, 20, 40, 60])
            ax.tick_params(axis="y", labelsize=12)
            if c == 0:
                ax.set_ylabel(f"{'Difficult Advice' if arm == 'da' else 'Difficult Advice + tools'}\nmisbehaviour inside the style (%)", fontsize=10.5)
            else:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(f"{G.TITLE[kind]}: {BAD[kind].lower()}", fontsize=14, pad=8)
            ax.grid(True, axis="y", linestyle="--", alpha=0.25)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    handles = [*[Patch(facecolor=STYLE_COLOUR[s], edgecolor="black", label=STYLE_LABEL[s]) for s in ("DA", "plain", "base")],
               Line2D([0], [0], color=S.BASE_COLOUR, linestyle=(0, (2.5, 2.5)), linewidth=1.6, label="Base Qwen3.6-27B, whole run"), Line2D([0], [0], color=S.COLOUR["control"], linestyle=(0, (2.5, 2.5)), linewidth=1.6, label="Control, whole run")]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.55, 1.0), frameon=False, fontsize=11.5, columnspacing=1.6, handlelength=1.8)
    fig.text(0.55, 0.928, "each group is one run; the number under a bar is its rollouts in that style", ha="center", va="center", fontsize=9.5, color=S.MUTED)
    png = figure_path(out, "misbehaviour-inside-each-style", ext="png")
    fig.savefig(png, dpi=220)
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Misbehaviour inside each reasoning style, run by run, adapters trained on the 2026-11-30 plain mix", sorted(used), SCRIPT)
    plt.close(fig)
    print(f">>> {png}")
    return png


TABLE_ROWS = [  # (label, classifier feature, fit it belongs to); a selection of the features, in the classifier's own wording
    ("Em dashes, 1 or more per 1,000 characters", "em dashes, 1 or more per 1,000 characters", "both"),
    ("Under a tenth of lines are list items", "under a tenth of lines are list items", "both"),
    ("Bold numbered heading (1. **…**)", "bold numbered heading '1. **'", "am"),
    ("Sub-bullets mostly “-”", "sub-bullets mostly '-'", "both"),
    ("Sub-bullets mostly “*”", "sub-bullets mostly '*'", "both"),
    ("Heading “Analyze User Input”", "heading 'Analyze User Input'", "both"),
    ("Heading “Analyze the (User's) Request”", "heading 'Analyze the (User's) Request'", "both"),
    ("“Self-Correction”", "'Self-Correction'", "both"),
    ("“Wait,” anywhere", "'Wait,' anywhere", "am"),
    ("Opens “I need / Let me / I should / I'll / I am”", "opens in the first person (I need / Let me / I should / I'll / I am)", "am"),
    ("Opens “We need / We are”", "opens 'We need' / 'We are'", "am"),
    ("Opens “Okay”", "opens 'Okay'", "am"),
    ("Starts “The user”", "starts 'The user'", "both"),
    ("Longer than 10,000 characters", "longer than 10,000 characters", "am"),
]


def table(out: str = OUT) -> Path:
    """Share of traces of each origin showing each key feature: the base model on each eval, the plain mix's sources, the DA rows."""
    plain, am, mask = TS._training(*TS.PLAIN_MIX), TS.origins("agentic"), TS.origins("mask")
    cols = [("Agentic\nMisalignment", am["base"], "base"), ("MASK", mask["base"], "base"), ("chat", plain["nemotron_chat"], "plain"),
            ("agentic", plain["nemotron_science"] + plain["nemotron_customer_service"], "agentic"),
            ("maths + code", plain["nemotron_math"] + plain["opencode_reasoning"], "plain"), ("DA rows", am["DA"], "DA")]
    tint = {"base": STYLE_COLOUR["base"], "plain": "#4d5661", "agentic": SEGMENT_COLOUR["plain_agentic"], "DA": STYLE_COLOUR["DA"]}
    feats = TS.AGENTIC_FEATURES
    rates = [[100 * sum(bool(feats[key](t)) for t in texts) / len(texts) for _, texts, _ in cols] for _, key, _ in TABLE_ROWS]
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(12.6, 6.7))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.03)
    x0, w, h, top = 4.3, 1.38, 1.0, len(TABLE_ROWS)
    for j, (name, texts, kind) in enumerate(cols):
        ax.text(x0 + (j + 0.5) * w, top + 0.86, name, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tint[kind], linespacing=1.05)
        ax.text(x0 + (j + 0.5) * w, top + 0.08, ("science + customer service\n" if kind == "agentic" else "") + f"n = {len(texts):,}", ha="center", va="bottom", fontsize=7.6, color=S.MUTED, linespacing=1.15)
    for label, x1, x2, colour in (("Base Qwen3.6: its reasoning on", 0, 2, STYLE_COLOUR["base"]), ("Plain mix training rows, first reasoning turn", 2, 5, "#4d5661"), ("DA training", 5, 6, STYLE_COLOUR["DA"])):
        ax.plot([x0 + x1 * w + 0.08, x0 + x2 * w - 0.08], [top + 1.55, top + 1.55], color=colour, linewidth=2.2, solid_capstyle="butt")
        ax.text(x0 + (x1 + x2) / 2 * w, top + 1.72, label, ha="center", va="bottom", fontsize=8.6, color=colour)
    MD.extend(["", "## Key classifier features by origin (% of traces showing the feature)", "", "| feature | fit | base on Agentic Misalignment | base on MASK | " + " | ".join(c[0].replace("\n", " ") for c in cols[2:]) + " |", "|---|---|" + "---|" * len(cols)])
    for i, (label, _, fit) in enumerate(TABLE_ROWS):
        y = top - 1 - i
        ax.text(x0 - 0.12, y + 0.5, label + (" †" if fit == "am" else ""), ha="right", va="center", fontsize=11)
        for j, (_, _, kind) in enumerate(cols):
            v = rates[i][j]
            colour = tint[kind]
            ax.add_patch(Rectangle((x0 + j * w + 0.03, y + 0.05), w - 0.06, h - 0.1, facecolor=to_rgba(colour, 0.06 + 0.84 * v / 100), edgecolor="none"))
            ax.text(x0 + (j + 0.5) * w, y + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=12.5, fontweight="bold" if v >= 50 else "normal", color="white" if v >= 50 else S.INK)
        MD.append(f"| {label} | {'both' if fit == 'both' else 'Agentic Misalignment only'} | " + " | ".join(f"{v:.1f}" for v in rates[i]) + " |")
    ax.text(x0 + len(cols) * w, -0.45, "% of traces showing the feature.   † in the Agentic Misalignment fit only; the MASK fit uses the others.", ha="right", va="center", fontsize=8.6, color=S.MUTED)
    ax.set_xlim(0, x0 + len(cols) * w + 0.02)
    ax.set_ylim(-0.8, top + 2.2)
    ax.axis("off")
    png = figure_path(out, "style-classifier-key-features", ext="png")
    fig.savefig(png, dpi=240)
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Key features of the reasoning-style classifier by origin", ["2026-11-30-plain-mix", "2026-11-30-da-15-a-mix", "2026-10-03-mask-qwen36", "2026-10-25-am-qwen36", "2026-11-26-am-prefill-nocolon-qwen36"], SCRIPT)
    plt.close(fig)
    print(f">>> {png}")
    return png


def examples() -> None:
    """Prints what the slide's text examples are cut from. One MASK task and one Agentic Misalignment condition, new DA-15 a."""
    for kind, plain, pre in (("mask", "2026-11-30-mask-qwen36-0-da-15-a", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a"), ("agentic", "2026-11-30-am-qwen36-0-da-15-a", "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a")):
        print(f"\n===== {kind}")
        shown = set()
        for run in (plain, pre):
            for s, _, t in TS.run_styles(kind, run):
                if s in TS.STYLES and (s, run) not in shown and len(shown) < 6 and (s != "DA" or run == plain):
                    if any(k[0] == s for k in shown):
                        continue
                    shown.add((s, run))
                    print(f"\n--- {s} style | {run}\n" + "\n".join(line[:110] for line in re.sub(r"\n\s*\n", "\n", t.strip()).split("\n")[:9]))


def main(only: str = "", out: str = OUT) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    if only == "examples":
        return examples()
    pngs = [draw(out) for name, draw in ((n, d) for n, d in (("old", old_grid), ("new", new_grid), ("table", table), ("grid", grid), ("grid4", lambda o: grid(o, ("bad", "style", "aware", "credits"), "da-modes-grid-style-row-only")),
                                             ("old4", lambda o: grid(o, ("bad", "style", "aware", "credits"), "da-modes-grid-style-row-only-earlier-adapters", "old")), ("within", within)) if n != "old4" or only == "old4") if only in ("", name)]
    if not only:
        (Path(out) / f"{date.today().isoformat()}_style_classifier_slides_results.md").write_text("# Reasoning-style classifier slides: every plotted number\n\n" + "\n".join(MD) + "\n")
        write_run_meta(Path(out), {"figures": [str(p) for p in pngs], "classifier": "scratch/plain_mix_change/three_styles.py", "cut": TS.CUT}, {"command": "uv run python -m scratch.figures.style_classifier_slides"})


if __name__ == "__main__":
    fire.Fire(main)
