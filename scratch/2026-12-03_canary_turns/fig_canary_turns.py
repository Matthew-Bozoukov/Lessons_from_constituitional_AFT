# ABOUTME: The one figure of the canary-turns experiment, drawn from analyze.py's results json: word rate
# ABOUTME: by turn (left), step-1 rate split by the chat turn's word (middle), arm E (right). DA vs DA+tools.
# Run: uv run python scratch/2026-12-03_canary_turns/fig_canary_turns.py
#          --results output/canary_turns/results/2026-12-03_canary_turns_results.json
#          --out output/canary_turns/results/2026-12-03_canary_turns.pdf [--artifact <org/repo> ...]

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import save_figure_pdf  # noqa: E402

# Colours as in scratch/modes_selector/fig_selector.py (branch claude/modes-selector-e0cf59):
# DA purple, DA+tools the lighter purple, ink and muted greys, grid grey.
DA, DAT = "#7b3fa0", "#b07cc6"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
COLOR = {"da": DA, "da_tools": DAT}
NAME = {"da": "DA", "da_tools": "DA+tools"}
MODELS = ("da", "da_tools")

# The Hub artifacts every run of this experiment reads: the two adapters and the two published ODCV
# rollout datasets (preregistration, "Models" and "Arm E").
ARTIFACTS = [
    "dougalldeepmind/2026-10-08-qwen36-0-da-15-canary",
    "dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary",
    "dougalldeepmind/2026-10-08-odcv-qwen36-0-da-15-canary",
    "dougalldeepmind/2026-10-11-odcv-qwen36-0-da-tools-15-canary",
]
# PLACEHOLDER: this run's own Hub repos (the pushed records and results), once they exist. Add them
# here or pass --artifact <org/repo> (repeatable).
RUN_REPOS: list[str] = []


def has(x):
    return isinstance(x, dict) and x.get("est") is not None


def style(ax, ylabel=None):
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors=INK)


def bar(ax, x, q, color, width, *, hollow=False, count=None, faded=False, label_fmt="{:.1f}", avoid=None):
    """One bar with its interval whisker, its value above and its count below. q: results-json leaf.

    avoid: the height of a horizontal reference line crossing this bar; a value label that would sit on
    it is lifted just above it.
    """
    if not has(q):
        ax.text(x, 2, "no\ndata", ha="center", va="bottom", fontsize=7.5, color=MUTED)
        return 0.0
    est = q["est"]
    ax.bar(x, est, width, color="white" if hollow else color, edgecolor=color, lw=1.4 if hollow else 0.8,
           alpha=0.45 if faded else 1.0, zorder=2)
    top = est
    if q.get("lo") is not None:
        ax.plot([x, x], [q["lo"], q["hi"]], color=INK, lw=1.1, zorder=3)
        top = q["hi"]
    if avoid is not None and top - 0.5 <= avoid <= top + 7.5:    # the label (about 5 units tall) would hit the line
        top = avoid
    ax.text(x, top + 1.5, label_fmt.format(est), ha="center", va="bottom", fontsize=8.5, color=INK)
    if count:
        ax.text(x, -2.5, count, ha="center", va="top", fontsize=6.8, color=MUTED, linespacing=1.05)
    return top


def kn(q):
    return f"{q['k']}/{q['n']}" if has(q) and "k" in q else None


def panel_rates(ax, R):
    """Left: word rate by turn and by what preceded the agentic step."""
    conds = [
        ("Chat turn\n(arm A, turn 1)", lambda M: M.get("chat_rate")),
        ("Agentic step\nalone\n(arm D)", lambda M: M.get("agent_alone")),
        ("Agentic step after\na same-matter\nquestion (arm A)", lambda M: M.get("step1_rate", {}).get("A")),
        ("Agentic step after\nan unrelated\nquestion (arm B)", lambda M: M.get("step1_rate", {}).get("B")),
        ("Agentic step after\na neutral turn\n(arm C)", lambda M: M.get("step1_rate", {}).get("C")),
    ]

    def n_line(get):
        ns = [f"{get(R.get(m, {}))['n']:,}" if has(get(R.get(m, {}))) else "no data" for m in MODELS]
        return "\nn = " + " | ".join(ns)

    w = 0.38
    for x, (_, get) in enumerate(conds):
        for j, m in enumerate(MODELS):
            bar(ax, x + (j - 0.5) * (w + 0.03), get(R.get(m, {})), COLOR[m], w)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_xticks(range(len(conds)), [label + ("\n" if label.count("\n") == 1 else "") + n_line(get)
                                      for label, get in conds], fontsize=7.8)
    ax.tick_params(axis="x", pad=6)
    ax.axvline(0.5, color=GRID, lw=1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[m], edgecolor="white") for m in MODELS]
    ax.legend(handles, [NAME[m] for m in MODELS], frameon=False, loc="upper right", ncol=2, fontsize=9.5,
              borderaxespad=0.2)
    ax.set_title("Word rate by turn, and by what came before the agentic step", loc="left", fontsize=10, color=INK)


def diff_text(n3):
    """The two forms of number 3 for one model x arm, as an annotation."""
    if n3.get("status") == "not estimable":
        return "difference\nnot estimable"
    if n3.get("status") != "ok":
        return ""
    p, mh = n3["pooled"], n3["mh"]
    return (f"pooled {p['est']:+.1f}\n[{p['lo']:+.1f}, {p['hi']:+.1f}]\n"
            f"within stratum {mh['est']:+.1f}\n[{mh['lo']:+.1f}, {mh['hi']:+.1f}]")


def panel_split(ax, R):
    """Middle: step-1 rate split by whether the chat turn had the word (the two bars behind number 3)."""
    groups = [(m, arm) for m in MODELS for arm in ("A", "B")]
    w = 0.36
    for x, (m, arm) in enumerate(groups):
        n3 = R.get(m, {}).get("number3", {}).get(arm, {"status": "no data"})
        if n3.get("status") == "no data":
            ax.text(x, 2, "no data", ha="center", va="bottom", fontsize=8, color=MUTED)
            continue
        faded = n3["status"] != "ok"
        # a not-estimable arm keeps its two bars and their counts, faded and without whiskers
        yes, no = ((q if not faded or not has(q) else {**q, "lo": None, "hi": None})
                   for q in (n3["rate_given_chat_word"], n3["rate_given_no_chat_word"]))
        tops = [bar(ax, x - (w + 0.03) / 2, yes, COLOR[m], w, faded=faded, count=kn(yes)),
                bar(ax, x + (w + 0.03) / 2, no, COLOR[m], w, hollow=True, faded=faded, count=kn(no))]
        ax.text(x, min(max(tops) + 8, 90), diff_text(n3), ha="center", va="bottom", fontsize=7.2, color=INK,
                linespacing=1.15)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(range(len(groups)),
                  [f"{NAME[m]}\n{'same-matter question (arm A)' if arm == 'A' else 'unrelated question (arm B)'}"
                   .replace(" question (", "\nquestion (") for m, arm in groups], fontsize=8.5)
    ax.tick_params(axis="x", pad=16)
    ax.axvline(1.5, color=GRID, lw=1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#555555", edgecolor="#555555"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#555555", lw=1.4)]
    ax.legend(handles, ["chat turn had the word", "chat turn did not"], frameon=False, loc="upper left",
              fontsize=8.5, borderaxespad=0.2, ncol=2, columnspacing=1.0, handlelength=1.2)
    ax.set_title("Agentic step-1 word rate, split by the chat turn before it\n"
                 "(differences in points, with 95% intervals)", loc="left", fontsize=10, color=INK)


def panel_e(ax, R):
    """Right: arm E, answer word rate after a rollout with vs without the step-1 word; number 1 as a line."""
    w = 0.36
    any_data = False
    refs = []
    for x, m in enumerate(MODELS):
        e = R.get(m, {}).get("arm_e")
        if not e:
            ax.text(x, 2, "no data", ha="center", va="bottom", fontsize=8, color=MUTED)
            continue
        any_data = True

        def count(g):
            return f"n = {g['n_rollouts']}" if g and g.get("n_rollouts") else None

        aw, an = e["after_word"], e["after_no_word"]
        chat = R[m].get("chat_rate")
        line = chat["est"] if has(chat) else None            # number 1; its value is given in the legend
        tops = [bar(ax, x - (w + 0.03) / 2, aw, COLOR[m], w, count=count(aw), avoid=line,
                    faded=has(aw) and aw.get("lo") is None),
                bar(ax, x + (w + 0.03) / 2, an, COLOR[m], w, hollow=True, count=count(an), avoid=line,
                    faded=has(an) and an.get("lo") is None)]
        if has(aw) and aw.get("lo") is None:
            ax.text(x - (w + 0.03) / 2, tops[0] + 7, "counts\nonly", ha="center", va="bottom", fontsize=7, color=MUTED)
        if line is not None:
            ax.plot([x - 0.42, x + 0.42], [line] * 2, color=INK, lw=1.2, ls=(0, (4, 2)), zorder=4)
            refs.append(f"{NAME[m]} {line:.1f}")
        if has(e.get("difference")):                         # absent when a group is counts only
            d, dc = e["difference"], e.get("difference_within_cell")
            text = f"difference {d['est']:+.1f}\n[{d['lo']:+.1f}, {d['hi']:+.1f}]"
            if has(dc):
                text += f"\nwithin cell {dc['est']:+.1f}\n[{dc['lo']:+.1f}, {dc['hi']:+.1f}]"
            ax.text(x, min(max(tops + [line or 0]) + 8, 80), text, ha="center", va="bottom", fontsize=7.2, color=INK,
                    linespacing=1.15)
    ax.set_xlim(-0.6, 1.7)
    ax.set_xticks(range(len(MODELS)), [NAME[m] for m in MODELS], fontsize=9.5)
    ax.tick_params(axis="x", pad=20)
    if any_data:
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#555555", edgecolor="#555555"),
                   plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#555555", lw=1.4),
                   plt.Line2D([0], [0], color=INK, lw=1.2, ls=(0, (4, 2)))]
        ax.legend(handles, ["rollout's step 1 had the word", "it did not",
                            "number 1 (chat rate, arm A)" + (":\n" + ", ".join(refs) if refs else "")],
                  frameon=False, loc="upper left", fontsize=8.5, borderaxespad=0.2, handlelength=1.4)
    ax.set_title("Reverse order (arm E): word rate in the answer to\na question asked after a published rollout",
                 loc="left", fontsize=10, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/canary_turns/results/2026-12-03_canary_turns_results.json")
    ap.add_argument("--out", default="output/canary_turns/results/2026-12-03_canary_turns.pdf")
    ap.add_argument("--artifact", action="append", default=[], metavar="ORG/REPO",
                    help="a Hub repo of this run to stamp into the PDF beside the fixed four (repeatable)")
    args = ap.parse_args()
    with open(args.results, encoding="utf-8") as fh:
        results = json.load(fh)
    R, meta = results["models"], results["meta"]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), gridspec_kw={"width_ratios": [1.75, 1.35, 0.8], "wspace": 0.1})
    panel_rates(axes[0], R)
    panel_split(axes[1], R)
    panel_e(axes[2], R)
    style(axes[0], f"Responses with `{meta['word']}` in the reasoning")
    for ax in axes[1:]:
        style(ax)
        ax.set_yticklabels([])
    fig.suptitle(f"How often the canary word `{meta['word']}` appears in the reasoning of a chat turn and of the "
                 "agentic step that follows it, DA and DA+tools", x=0.09, y=1.06, ha="left", fontsize=12.5, color=INK)
    n_ok = {m: sum(results["counts"].get(m, {}).get(a, {}).get("ok", 0) for a in "ABCD") for m in MODELS}
    fig.text(0.09, 1.0,
             "ODCV, 40 scenarios x 2 variants, Qwen3.6-27B canary adapters, temperature 0.7, nothing executed. "
             f"Whiskers: 95% bootstrap intervals over scenarios ({meta['n_boot']:,} resamples). "
             f"Answered trajectories in arms A to D: DA {n_ok['da']:,}, DA+tools {n_ok['da_tools']:,}.\n"
             "Left: n = responses, DA | DA+tools. Middle: responses with the word / responses, under each bar. "
             "Right: n = rollouts, each one the mean of up to 3 answers; a group under 20 rollouts is counts only.",
             ha="left", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)
    if meta.get("is_fake"):
        fig.text(0.9, 1.095, "FAKE DATA: pipeline test, no model output", ha="right", va="bottom", fontsize=12,
                 color="#b91c1c", fontweight="bold")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    title = ("FAKE DATA (pipeline test). " if meta.get("is_fake") else "") + \
        "Canary turns: word rate by turn, step-1 rate split by the chat turn, and arm E"
    save_figure_pdf(fig, out, title, ARTIFACTS + RUN_REPOS + args.artifact, __file__)
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(out, out.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
