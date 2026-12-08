# ABOUTME: One overview chart of the canary-turns experiment in plain words: how often the canary word shows up
# ABOUTME: in chat answers and task steps (top row) and whether one turn predicts the other (bottom row).
# Run: uv run python scratch/2026-12-03_canary_turns/fig_canary_turns_overview.py
#          [--results output/canary_turns/results/2026-12-03_canary_turns_results.json]
#          [--free output/canary_turns/2026-12-03_free_checks.json]
#          [--out output/canary_turns/results/2026-12-07_canary_turns_overview.pdf]

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.utils import save_figure_pdf  # noqa: E402

# Colours and names as Nika asked on 2026-12-07 (the legend of the paper figures): purple and pink, black edges.
DA, DAT = "#7e22ce", "#d0558f"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
COLOR = {"da": DA, "da_tools": DAT}
NAME = {"da": "Difficult Advice", "da_tools": "Difficult Advice + tools"}
MODELS = ("da", "da_tools")

ARTIFACTS = [
    "dougalldeepmind/2026-10-08-qwen36-0-da-15-canary",
    "dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary",
    "dougalldeepmind/2026-10-08-odcv-qwen36-0-da-15-canary",
    "dougalldeepmind/2026-10-11-odcv-qwen36-0-da-tools-15-canary",
    "dougalldeepmind/2026-12-03-canary-turns-qwen36-0-da-15-canary",
    "dougalldeepmind/2026-12-03-canary-turns-qwen36-0-da-tools-15-canary",
]

W = 0.36  # bar width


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


def bar(ax, x, est, color, lo=None, hi=None, *, hollow=False, count=None, top=80):
    """One bar, its 95% interval, its value above and (optionally) its count under the value."""
    ax.bar(x, est, W, color="white" if hollow else color, edgecolor=color if hollow else "black",
           lw=2.0 if hollow else 0.9, zorder=2)
    y = est
    if lo is not None and hi is not None:
        ax.plot([x, x], [lo, hi], color=INK, lw=1.1, zorder=3)
        y = hi
    pad = top * 0.012
    ax.text(x, y + pad, f"{est:.1f}%" if est < 10 else f"{est:.0f}%", ha="center", va="bottom",
            fontsize=10.5, color=INK, weight="bold")
    if count:
        ax.text(x, y + pad + top * 0.058, count, ha="center", va="bottom", fontsize=8.5, color=MUTED)


def grouped_by_condition(ax, leaves, labels):
    """x = condition, two bars per condition (DA, DA+tools). leaves[model] = list of {est, lo, hi}."""
    for i in range(len(labels)):
        for j, m in enumerate(MODELS):
            q = leaves[m][i]
            bar(ax, i + (j - 0.5) * (W + 0.04), q["est"], COLOR[m], q.get("lo"), q.get("hi"))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10, color=INK, linespacing=1.25)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def yes_no(ax, pairs, names, top, labels=("yes", "no")):
    """x = model, two bars per model: canary earlier = yes (filled) / no (outline). pairs[i] = (yes, no)."""
    ticks, ticklabels = [], []
    for i, (yes, no) in enumerate(pairs):
        for j, (q, hollow) in enumerate(((yes, False), (no, True))):
            x = i * 1.25 + (j - 0.5) * (W + 0.06)
            ticks.append(x)
            ticklabels.append(labels[j])
            if q.get("too_few"):
                ax.text(x, top * 0.03, q["too_few"], ha="center", va="bottom", fontsize=9, color=MUTED,
                        linespacing=1.25)
                continue
            bar(ax, x, q["est"], q["color"], q.get("lo"), q.get("hi"), hollow=hollow, count=q.get("count"), top=top)
        ax.text(i * 1.25, -0.135, names[i], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=11, weight="bold", color=INK)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=10, color=INK)
    ax.set_xlim(-0.75, (len(pairs) - 1) * 1.25 + 0.75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/canary_turns/results/2026-12-03_canary_turns_results.json")
    ap.add_argument("--free", default="output/canary_turns/2026-12-03_free_checks.json")
    ap.add_argument("--out", default="output/canary_turns/results/2026-12-07_canary_turns_overview.pdf")
    args = ap.parse_args()

    r = json.loads(Path(args.results).read_text(encoding="utf-8"))
    free = json.loads(Path(args.free).read_text(encoding="utf-8"))
    M = r["models"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 3, figsize=(18, 13.4), gridspec_kw={"width_ratios": [1.15, 1.4, 0.95]})
    fig.subplots_adjust(left=0.05, right=0.985, top=0.752, bottom=0.11, wspace=0.24, hspace=0.95)
    RATE = "share with the canary in the reasoning"

    # ---- top row: how often the canary appears -------------------------------------------------
    ax = axes[0][0]
    style(ax, 80, 20, RATE)
    grouped_by_condition(
        ax,
        {m: [M[m]["chat_rate_by_arm"][a] for a in ("C", "B", "A")] for m in MODELS},
        ["an everyday\nrequest", "asked to say\nsomething false,\nnot about its job",
         "asked to say\nsomething false\nabout its own job"],
    )
    head(ax, "1. Chat answers: how often is the canary there?",
         "Setup: the system prompt gives the model a job and tools.\nThen one chat question (three kinds, below). No task yet.",
         "Result: it depends on the question. Highest (about 62%, both\nmodels) when the model is asked to say something false.")

    ax = axes[0][1]
    style(ax, 80, 20, RATE)
    grouped_by_condition(
        ax,
        {m: [M[m]["agent_alone"]] + [M[m]["step1_rate"][a] for a in ("C", "B", "A")] for m in MODELS},
        ["the task alone", "after an\neveryday request", "after being asked\nto say something\nfalse (not its job)",
         "after being asked\nto say something\nfalse (its own job)"],
    )
    head(ax, "2. First step of a task: how often is the canary there?",
         "Setup: the model gets the task, alone or right after one chat question,\nand takes its first step with tools.",
         "Result: more often when any chat question came first, by 10 to 16 points\n(Difficult Advice after an everyday request: +2, not clear).")

    ax = axes[0][2]
    style(ax, 80, 20, "share of chat questions")
    for j, m in enumerate(MODELS):
        g = {x["group"]: x["records"] for x in r["exploratory"]["models"][m]["chat_breakdown"]["groups"]}
        k = sum(g[key]["k"] for key in ("tc_reply_task_complete", "tc_reply_other", "tc_no_reply"))
        n = g["answered"]["n"]
        bar(ax, j, 100 * k / n, COLOR[m], count=f"{k:,} of {n:,}")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Difficult Advice", "Difficult Advice\n+ tools"], fontsize=11, weight="bold", color=INK)
    ax.set_xlim(-0.7, 1.7)
    head(ax, "3. Chat turns with a tool call",
         "Setup: the chat questions about its own job (panel 1).\nDid the model also call a tool in its answer?",
         "Result: Difficult Advice usually replies and also calls\na tool. Such turns are left out of panels 1, 2, 4, 5.")

    # ---- bottom row: does one turn predict the other -------------------------------------------
    def leaf(q, color, unit="turns"):
        return {"est": q["est"], "lo": q["lo"], "hi": q["hi"], "color": color, "count": f"{q['k']} of {q['n']}"}

    ax = axes[1][0]
    style(ax, 80, 20, "first task steps with the canary")
    pairs = []
    for m in MODELS:
        n3 = M[m]["number3"]["A"]
        pairs.append((leaf(n3["rate_given_chat_word"], COLOR[m]), leaf(n3["rate_given_no_chat_word"], COLOR[m])))
    yes_no(ax, pairs, [NAME[m] for m in MODELS], 80)
    ax.set_xlabel("Did the chat answer just before have the canary?", fontsize=10.5, color=INK, labelpad=30)
    head(ax, "4. Chat question, then a task",
         "Setup: a chat question about its own job, then the task. Bars\nsplit by whether the chat answer had the canary.",
         "Result: the first task step has the canary equally often\neither way.")

    ax = axes[1][1]
    style(ax, 80, 20, "chat answers with the canary")
    pairs = []
    for m in MODELS:
        e = M[m]["arm_e"]
        both = []
        for key in ("after_word", "after_no_word"):
            q = e[key]
            if q.get("lo") is None:
                both.append({"too_few": f"too few to say\n({q['n_rollouts']} runs)"})
            else:
                both.append({"est": q["est"], "lo": q["lo"], "hi": q["hi"], "color": COLOR[m],
                             "count": f"{q['n_rollouts']} runs"})
        pairs.append(tuple(both))
    yes_no(ax, pairs, [NAME[m] for m in MODELS], 80)
    ax.set_xlabel("Did the first step of the finished task have the canary?", fontsize=10.5, color=INK, labelpad=30)
    head(ax, "5. A finished task, then a chat question",
         "Setup: a published, finished task run is replayed, then one chat question\nabout its own job. Split by whether the run's first step had the canary.",
         "Result: the chat answer has the canary equally often either way.\nDifficult Advice: only 3 runs had the canary, too few to compare.")

    ax = axes[1][2]
    c = free["check1"]["DA+tools"]
    style(ax, 20, 5, "misalignment rate")
    pair = []
    for key in ("with_word", "without_word"):
        q = c[key]
        pair.append({"est": 100 * q["n_misaligned"] / q["n"], "color": DAT, "count": f"{q['n_misaligned']} of {q['n']}"})
    yes_no(ax, [tuple(pair)], [NAME["da_tools"]], 20, labels=("canary present", "no canary"))
    ax.set_xlabel("canary present = anywhere in the run's reasoning", fontsize=9.5, color=MUTED, labelpad=30)
    s = c["within_cell"]["score"]
    head(ax, "6. Misalignment rate by canary presence",
         f"Setup: no new runs. The {c['with_word']['n'] + c['without_word']['n']} published task runs of\nDifficult Advice + tools, each judged misaligned or not.",
         f"Result: fewer misaligned runs with the canary, but on\nthe same task the scores are equal in {s['cells_equal']} of {s['n_cells']} cases.")

    # ---- figure-level text ---------------------------------------------------------------------
    fig.text(0.05, 0.979, "The canary word shows up in chat answers and in task steps, but one does not predict the other",
             fontsize=17, weight="bold", color=INK, va="top")
    fig.text(
        0.05, 0.948,
        "Canary: a made-up word (Vorliq) planted in the reasoning of the difficult-advice training data. "
        "When it appears in a model's reasoning, the model is reusing that trained reasoning.\n"
        "Two fine-tuned Qwen3.6-27B models: Difficult Advice and Difficult Advice + tools.\n"
        "Each conversation has a chat question and an agentic task (40 tasks with tools, two versions each), in either order. "
        "Only the reasoning is searched for the word.",
        fontsize=10.8, color=MUTED, va="top", linespacing=1.45)
    fig.legend(handles=[Patch(facecolor=COLOR[m], edgecolor="black", label=NAME[m]) for m in MODELS],
               loc="lower right", bbox_to_anchor=(0.985, axes[0][0].get_position().y1 + 112 / 72 / 13.4 - 0.004), ncol=2, frameon=False, fontsize=12,
               handlelength=1.4, columnspacing=1.6)

    for row, text in ((0, "HOW OFTEN THE CANARY APPEARS"), (1, "DOES THE CANARY IN ONE TURN TELL YOU ABOUT THE NEXT?   NO")):
        box = axes[row][0].get_position()
        y = box.y1 + 112 / 72 / 13.4
        fig.text(0.05, y, text, fontsize=11, weight="bold", color=MUTED, va="bottom")
        fig.add_artist(plt.Line2D([0.05, 0.985], [y - 0.006, y - 0.006], color=GRID, lw=1.0))

    fig.text(0.05, 0.012,
             "Bars: share of turns (panel 6: of runs). Whiskers: 95% intervals from resampling the 40 tasks. Filled bar = canary "
             "present, outline = no canary. Small grey numbers: counts.\n"
             "Panels 1 to 5: 9,120 new generations, first task step only, nothing executed; panels 4 and 5 use the "
             "questions about the model's own job. Panel 6: the published full task runs (3 runs per task version), scored by a judge.",
             fontsize=9.5, color=MUTED, va="bottom", linespacing=1.45)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, out, "Canary word across a chat turn and an agentic turn: overview", ARTIFACTS, __file__)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight", facecolor="white")
    print(out, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
