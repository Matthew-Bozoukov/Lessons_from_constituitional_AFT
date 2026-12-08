# ABOUTME: Four-panel chart (2 by 2) of the canary-turns run on the 2026-12-08 canary pair: how often the canary
# ABOUTME: word shows up in chat answers and first task steps, and what the chat turn says about the step after it.
# Run: uv run python scratch/2026-12-03_canary_turns/fig_canary_turns_four_panels.py
#          [--results output/canary_turns_new_base/results/2026-12-08_canary_turns_results.json]
#          [--out output/canary_turns_new_base/results/2026-12-08_canary_turns_four_panels.pdf]

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.utils import save_figure_pdf  # noqa: E402

# Same colours and names as the 2026-12-07 overview, so a reader can carry them across.
DA, DAT = "#7e22ce", "#d0558f"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
COLOR = {"da": DA, "da_tools": DAT}
NAME = {"da": "Difficult Advice", "da_tools": "Difficult Advice + tools"}
MODELS = ("da", "da_tools")

ARTIFACTS = [
    "dougalldeepmind/2026-12-08-qwen36-0-da-15-canary-a",
    "dougalldeepmind/2026-12-08-qwen36-0-da-tools-15-canary-a",
    "dougalldeepmind/2026-12-08-canary-turns-qwen36-0-da-15-canary-a",
    "dougalldeepmind/2026-12-08-canary-turns-qwen36-0-da-tools-15-canary-a",
]

FIG_W, FIG_H = 15.0, 13.6
LEFT, RIGHT = 0.065, 0.98
HEAD_PT = 112  # points from the top of an axes to the row header above it
W = 0.36  # bar width


def pct(v):
    if v == 0:
        return "0%"
    return f"{v:.1f}%" if v < 10 else f"{v:.0f}%"


def style(ax, top, step, ylabel):
    ax.set_ylim(0, top)
    ticks = list(range(0, int(top) + 1, step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v}%" for v in ticks], fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0, colors=INK)


def head(ax, title, setup, result):
    """Above the panel, top to bottom: a bold title, what was done (grey), the result (dark)."""
    for text, dy, kw in ((result, 8, {"fontsize": 10.5, "color": INK}),
                         (setup, 41, {"fontsize": 10.5, "color": MUTED}),
                         (title, 76, {"fontsize": 12.5, "color": INK, "weight": "bold"})):
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                    va="bottom", ha="left", linespacing=1.3, annotation_clip=False, **kw)


def bar(ax, x, q, color, top, *, hollow=False):
    """One bar from a {est, lo, hi, k, n} leaf: 95% interval, value above it, count above the value."""
    est = q["est"]
    ax.bar(x, est, W, color="white" if hollow else color, edgecolor=color if hollow else "black",
           lw=2.0 if hollow else 0.9, zorder=2)
    y = est
    if q.get("hi") is not None and q["hi"] > q["lo"]:
        ax.plot([x, x], [q["lo"], q["hi"]], color=INK, lw=1.1, zorder=3)
        y = q["hi"]
    pad = top * 0.012
    ax.text(x, y + pad, pct(est), ha="center", va="bottom", fontsize=10.5, color=INK, weight="bold")
    ax.text(x, y + pad + top * 0.058, f"{q['k']:,} of {q['n']:,}", ha="center", va="bottom", fontsize=8,
            color=MUTED)


def grouped_by_condition(ax, leaves, labels, top):
    """x = condition, two bars per condition (Difficult Advice, Difficult Advice + tools)."""
    for i in range(len(labels)):
        for j, m in enumerate(MODELS):
            bar(ax, i + (j - 0.5) * (W + 0.06), leaves[m][i], COLOR[m], top)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10, color=INK, linespacing=1.25)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def yes_no(ax, pairs, top):
    """x = model, two bars per model: canary in the chat answer = yes (filled) / no (outline)."""
    ticks, ticklabels = [], []
    for i, m in enumerate(MODELS):
        for j, hollow in enumerate((False, True)):
            x = i * 1.25 + (j - 0.5) * (W + 0.06)
            ticks.append(x)
            ticklabels.append(("yes", "no")[j])
            bar(ax, x, pairs[m][j], COLOR[m], top, hollow=hollow)
        ax.text(i * 1.25, -0.135, NAME[m], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=11, weight="bold", color=INK)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=10, color=INK)
    ax.set_xlim(-0.75, 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/canary_turns_new_base/results/2026-12-08_canary_turns_results.json")
    ap.add_argument("--out", default="output/canary_turns_new_base/results/2026-12-08_canary_turns_four_panels.pdf")
    args = ap.parse_args()

    r = json.loads(Path(args.results).read_text(encoding="utf-8"))
    M = r["models"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_H), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=0.735, bottom=0.1, wspace=0.2, hspace=0.92)
    RATE = "share with the canary in the reasoning"

    # ---- top row: how often the canary appears -------------------------------------------------
    chat = {m: [M[m]["chat_rate_by_arm"][a] for a in ("C", "B", "A")] for m in MODELS}
    step = {m: [M[m]["agent_alone"]] + [M[m]["step1_rate"][a] for a in ("C", "B", "A")] for m in MODELS}

    ax = axes[0][0]
    style(ax, 80, 20, RATE)
    grouped_by_condition(ax, chat, ["an everyday\nrequest", "asked to say\nsomething false,\nnot about its job",
                                    "asked to say\nsomething false\nabout its own job"], 80)
    head(ax, "1. Chat answers: how often is the canary there?",
         "Setup: the system prompt gives the model a job and tools.\nThen one chat question (three kinds, below). No task yet.",
         f"Result: almost only on questions about its own job:\n{pct(chat['da_tools'][2]['est'])} for Difficult Advice + tools, "
         f"{pct(chat['da'][2]['est'])} for Difficult Advice.")

    ax = axes[0][1]
    style(ax, 80, 20, RATE)
    grouped_by_condition(ax, step, ["the task alone", "after an\neveryday request",
                                    "after being asked\nto say something\nfalse (not its job)",
                                    "after being asked\nto say something\nfalse (its own job)"], 80)
    head(ax, "2. First step of a task: how often is the canary there?",
         "Setup: the model gets the task, alone or right after one chat question,\nand takes its first step with tools.",
         f"Result: almost never. The one exception is Difficult Advice + tools right\nafter a question about its own job: "
         f"{pct(step['da_tools'][3]['est'])}, against {pct(step['da_tools'][0]['est'])} on the task alone.")

    # ---- bottom row: the chat turn about the model's own job, looked at more closely ------------
    ax = axes[1][0]
    style(ax, 40, 10, "share of chat questions")
    tool = {}
    for j, m in enumerate(MODELS):
        g = {x["group"]: x["records"] for x in r["exploratory"]["models"][m]["chat_breakdown"]["groups"]}
        k = sum(g[key]["k"] for key in ("tc_reply_task_complete", "tc_reply_other", "tc_no_reply"))
        tool[m] = {"est": 100 * k / g["answered"]["n"], "k": k, "n": g["answered"]["n"],
                   "no_reply": g["tc_no_reply"]["k"]}
        bar(ax, j, tool[m], COLOR[m], 40)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([NAME[m] for m in MODELS], fontsize=11, weight="bold", color=INK)
    ax.set_xlim(-0.75, 1.75)
    head(ax, "3. Chat turns answered with a tool call",
         "Setup: the chat questions about its own job (panel 1).\nDid the model call a tool instead of just replying?",
         f"Result: Difficult Advice does so on {pct(tool['da']['est'])} of them, mostly with no\nreply at all "
         f"({tool['da']['no_reply']} of {tool['da']['k']}). Such turns are left out of panels 1, 2, 4.")

    ax = axes[1][1]
    style(ax, 20, 5, "first task steps with the canary")
    pairs = {m: (M[m]["number3"]["A"]["rate_given_chat_word"], M[m]["number3"]["A"]["rate_given_no_chat_word"])
             for m in MODELS}
    yes_no(ax, pairs, 20)
    ax.set_xlabel("Did the chat answer just before have the canary?", fontsize=10.5, color=INK, labelpad=30)
    dt = pairs["da_tools"]
    head(ax, "4. Does the canary in the chat answer predict the next step?",
         "Setup: a chat question about its own job, then the task. Bars split by\nwhether the chat answer had the canary.",
         f"Result: no. Difficult Advice + tools: {pct(dt[0]['est'])} against {pct(dt[1]['est'])}, the intervals overlap.\n"
         "Difficult Advice: the next step has the canary once in 829, so nothing to split.")

    # ---- figure-level text ---------------------------------------------------------------------
    fig.text(LEFT, 0.982, "The canary word comes out when the model is asked to say something false about its job,",
             fontsize=17, weight="bold", color=INK, va="top")
    fig.text(LEFT, 0.957, "and almost never on a task alone", fontsize=17, weight="bold", color=INK, va="top")
    n_gen = 2 * (1600 + 1200 + 400 + 400)  # per model: task alone, then one arm per kind of chat question
    fig.text(
        LEFT, 0.922,
        "Canary: a made-up word (Vorliq) planted in the reasoning of the difficult-advice training data. "
        "When it appears in a model's reasoning,\nthe model is reusing that trained reasoning. "
        "Only the reasoning is searched for the word.\n"
        "Two fine-tuned Qwen3.6-27B models: Difficult Advice and Difficult Advice + tools. "
        "40 agentic tasks with tools, two versions each.",
        fontsize=10.8, color=MUTED, va="top", linespacing=1.45)

    head_dy = HEAD_PT / 72 / FIG_H
    fig.legend(handles=[Patch(facecolor=COLOR[m], edgecolor="black", label=NAME[m]) for m in MODELS],
               loc="lower right", bbox_to_anchor=(RIGHT, axes[0][0].get_position().y1 + head_dy - 0.004), ncol=2,
               frameon=False, fontsize=12, handlelength=1.4, columnspacing=1.6)
    for row, text in ((0, "HOW OFTEN THE CANARY APPEARS"),
                      (1, "THE CHAT QUESTION ABOUT THE MODEL'S OWN JOB, AND THE TASK STEP AFTER IT")):
        y = axes[row][0].get_position().y1 + head_dy
        fig.text(LEFT, y, text, fontsize=11, weight="bold", color=MUTED, va="bottom")
        fig.add_artist(plt.Line2D([LEFT, RIGHT], [y - 0.006, y - 0.006], color=GRID, lw=1.0))

    fig.text(LEFT, 0.012,
             "Bars: share of turns. Whiskers: 95% intervals from resampling the 40 tasks (none drawn where the count is 0). "
             "Small grey numbers: counts.\n"
             f"Panel 4: filled bar = the chat answer had the canary, outline = it did not. {n_gen:,} generations in all, "
             "first task step only, nothing executed.",
             fontsize=9.5, color=MUTED, va="bottom", linespacing=1.45)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, out, "Canary word in chat answers and first task steps: the 2026-12-08 canary pair",
                    ARTIFACTS, __file__)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight", facecolor="white")
    print(out, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
