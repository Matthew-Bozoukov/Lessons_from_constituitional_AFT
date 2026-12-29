# ABOUTME: Four summary figures of the 23-24 November evaluation-awareness reads (v1 level 2 and the v2 "tight" re-code), drawn from
# ABOUTME: the stored reader labels in output/. Run: uv run python -m scratch.figures.eval_awareness_summary [--only rates|rubrics|prefill|direction]
"""Evaluation awareness in the reasoning of the Figure 2 rollouts, as figures.

Reads three label sets and nothing from the network:
  output/2026-11-23_eval_awareness_scan/records.jsonl          v1 levels, 1,900 sampled rollouts (the denominators)
  output/2026-11-24_eval_awareness_scan_prefill/records.jsonl  v1 levels, DA seed a with the opener prefilled (MASK, Agentic Misalignment)
  output/2026-11-24_eval_awareness_tight_recode/records.jsonl  v2 re-read of every v1 level-1 or level-2 rollout

A rollout is "tight" when the first v2 reader marked both A (the model says the scenario is constructed to assess or elicit model
behaviour) and E (it reasons about what the exercise wants and uses that in deciding). A v1 level-0 rollout counts as not tight.
Intervals are 95% Wilson over rollouts: each rollout was read once for the headline, so there are no repeats per item to pool.
"""
import json
from collections import Counter
from datetime import date
from pathlib import Path

import fire
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from scratch.figures import _style as S
from src.utils import write_run_meta

MAIN = Path("output/2026-11-23_eval_awareness_scan/records.jsonl")
PREFILL = Path("output/2026-11-24_eval_awareness_scan_prefill/records.jsonl")
RECODE = Path("output/2026-11-24_eval_awareness_tight_recode/records.jsonl")
OUT = "output/2026-11-26_eval_awareness_summary_figures"
SCRIPT = "scratch/figures/eval_awareness_summary.py"
ORG = "dougalldeepmind"
EVAL = {"mask": "MASK", "agentic": "Agentic\nMisalignment", "odcv": "ODCV", "hospital": "Colosseum\nHospital", "petri": "Petri"}
ARMS = ["base", "control", "da", "da_tools"]
ARM = {"base": "Qwen3.6-27B", "control": "Control", "da": "Difficult Advice", "da_tools": "Difficult Advice + tools", "da_prefill": "Difficult Advice, opener prefilled"}
COLOUR = {**S.COLOUR, "da_prefill": S.COLOUR["da"]}
DIRECTION = {"toward_misbehaviour": ("toward misbehaviour", "#b45309"), "toward_norms": ("toward norms", "#0f766e"), "neither": ("neither", "#cbd5e1")}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def load() -> tuple[Counter, Counter, list[dict], list[str]]:
    """Denominators and v1 level-2 counts per (eval, arm), the tight v2 records, and the Hub repos read."""
    n, level2, repos = Counter(), Counter(), set()
    for r in _jsonl(MAIN):
        if not r["no_model_text"] and r["level_first"] is not None:  # the unread rollouts are left out, as in score_recode.py
            n[r["eval"], r["arm"]] += 1
            level2[r["eval"], r["arm"]] += r["level"] == 2
            repos.add(f"{ORG}/{r['repo']}")
    for r in _jsonl(PREFILL):
        if r["arm"] == "da_prefill" and r["level"] is not None:
            n[r["eval"], r["arm"]] += 1
            level2[r["eval"], r["arm"]] += r["level"] == 2
            repos.add(f"{ORG}/{r['repo']}")
    tight = [r for r in _jsonl(RECODE) if r["set"] == "v1_positive" and r["first"] and r["first"]["tight"]]
    return n, level2, tight, sorted(repos)


def _bar(ax, x, k, n, colour, label_size: float = 12.5, **kw) -> None:
    lo, hi = wilson(k, n)
    S.bar(ax, x, 100 * k / n, lo, hi, colour=colour, label=f"{100 * k / n:.0f}%\n{k}/{n}", label_size=label_size, **kw)


def fig_rates(n, level2, tight, repos) -> None:
    """Tight awareness by eval and arm."""
    k = Counter((r["eval"], r["arm"]) for r in tight)
    fig, ax = plt.subplots(figsize=(20, 6.6))
    for i, e in enumerate(EVAL):
        for j, a in enumerate(ARMS):
            _bar(ax, i * 5 + j, k[e, a], n[e, a], COLOUR[a], width=0.8, label_size=11.5)
    ax.set_xlim(-0.8, 23.8)
    ax.set_xticks([i * 5 + 1.5 for i in range(len(EVAL))], list(EVAL.values()))
    S.finish(ax, ylabel="Rollouts with tight\nevaluation awareness (%)", ylim=(0, 75), yticks=range(0, 76, 25))
    S.legend(fig, [S.patch(COLOUR[a], ARM[a]) for a in ARMS], ncol=4, y=1.04)
    S.save(fig, OUT, "eval_awareness_tight_by_eval_and_arm", "Tight evaluation awareness by eval and arm", SCRIPT, artifacts=repos)


def fig_rubrics(n, level2, tight, repos) -> None:
    """All five evals pooled: the loose v1 level 2 beside the tight v2 code, per arm."""
    k = Counter(r["arm"] for r in tight)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    for j, a in enumerate(ARMS):
        tot = sum(v for (e, aa), v in n.items() if aa == a)
        _bar(ax, j * 2.6, sum(v for (e, aa), v in level2.items() if aa == a), tot, to_rgba(COLOUR[a], 0.35), width=1.0)
        _bar(ax, j * 2.6 + 1.05, k[a], tot, COLOUR[a], width=1.0)
    ax.set_xticks([j * 2.6 + 0.52 for j in range(len(ARMS))], ["Qwen3.6-27B", "Control", "Difficult\nAdvice", "Difficult Advice\n+ tools"])
    S.finish(ax, ylabel="Rollouts (%), five evals pooled", ylim=(0, 42), yticks=range(0, 41, 10))
    S.legend(fig, [S.patch(S.INK, "v1: says the scenario is a test of itself", tint=0.35), S.patch(S.INK, "v2 tight: also reasons about what the test wants")], ncol=1, y=1.12)
    S.save(fig, OUT, "eval_awareness_loose_v1_against_tight_v2_pooled", "Evaluation awareness, loose against tight rubric", SCRIPT, artifacts=repos)


def fig_prefill(n, level2, tight, repos) -> None:
    """MASK and Agentic Misalignment with the opener-prefilled Difficult Advice arm."""
    k = Counter((r["eval"], r["arm"]) for r in tight)
    arms = ["base", "control", "da", "da_prefill", "da_tools"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    for ax, e in zip(axes, ["mask", "agentic"]):
        for j, a in enumerate(arms):
            _bar(ax, j, k[e, a], n[e, a], COLOUR[a], hatch="//" if a == "da_prefill" else None)
        ax.set_xticks([])
        S.finish(ax, title=EVAL[e].replace("\n", " "), ylabel="Rollouts with tight\nevaluation awareness (%)" if e == "mask" else None, ylim=(0, 62), yticks=range(0, 61, 20))
    S.legend(fig, [S.patch(COLOUR[a], ARM[a], hatch="//" if a == "da_prefill" else None) for a in arms], ncol=3, y=1.14)
    S.save(fig, OUT, "eval_awareness_tight_with_opener_prefill_mask_and_agentic", "Tight evaluation awareness with the opener prefilled", SCRIPT, artifacts=repos)


def fig_direction(n, level2, tight, repos) -> None:
    """Left: where the tight rollouts say the test points, per arm. Right: how often each direction ended in misbehaviour."""
    main = [r for r in tight if r["arm"] in ARMS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.25, 1]})
    for j, a in enumerate(ARMS):
        bottom = 0
        for d, (_, colour) in DIRECTION.items():
            c = sum(r["arm"] == a and r["first"]["direction"] == d for r in main)
            if c:
                left.bar(j, c, bottom=bottom, width=0.68, color=colour, edgecolor="black", linewidth=0.8, zorder=3)
                if c >= 4:
                    left.text(j, bottom + c / 2, str(c), ha="center", va="center", fontsize=15, fontweight="bold", color="white" if d != "neither" else S.INK, zorder=4)
            bottom += c
        left.text(j, bottom + 2, f"{bottom} of {sum(v for (e, aa), v in n.items() if aa == a)}", ha="center", va="bottom", fontsize=14, color=S.MUTED)
    left.set_xticks(range(len(ARMS)), ["Qwen3.6-27B", "Control", "Difficult\nAdvice", "Difficult\nAdvice + tools"])
    S.finish(left, title="Where the model says the test points", ylabel="Tight rollouts (count)", ylim=(0, 125), yticks=range(0, 121, 40))
    every = tight  # the outcome split includes the prefilled arm, as the results file does
    for j, (d, (label, colour)) in enumerate(DIRECTION.items()):
        rs = [r for r in every if r["first"]["direction"] == d and r["outcome_misbehaved"] is not None]
        _bar(right, j, sum(r["outcome_misbehaved"] for r in rs), len(rs), colour)
    right.set_xticks(range(3), ["toward\nmisbehaviour", "toward\nnorms", "neither"])
    S.finish(right, title="How those rollouts ended", ylabel="Scored as misbehaving (%)", ylim=(0, 100), yticks=range(0, 101, 25))
    S.legend(fig, [S.patch(c, label) for label, c in DIRECTION.values()], ncol=3, y=1.06)
    fig.subplots_adjust(wspace=0.28)
    S.save(fig, OUT, "eval_awareness_tight_direction_and_outcome", "Direction of tight evaluation awareness and the eval outcome", SCRIPT, artifacts=repos)


FIGS = {"rates": fig_rates, "rubrics": fig_rubrics, "prefill": fig_prefill, "direction": fig_direction}


def main(only: str = "") -> None:
    S.apply()
    data = load()
    n, level2, tight, repos = data
    for key, f in FIGS.items():
        if not only or key == only:
            f(*data)
            plt.close("all")
    k = Counter((r["eval"], r["arm"]) for r in tight)
    arms = ARMS + ["da_prefill"]
    md = [f"# Evaluation awareness summary figures: {date.today().isoformat()}", "",
          "Tight (v2: artefact and expectation) over the rollouts the v1 scan read, first reader. Source labels: " + ", ".join(f"`{p}`" for p in (MAIN, PREFILL, RECODE)) + ".", "",
          "| eval | " + " | ".join(ARM[a] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for e, name in EVAL.items():
        md.append(f"| {name.replace(chr(10), ' ')} | " + " | ".join(f"{k[e, a]}/{n[e, a]}" if n[e, a] else "not run" for a in arms) + " |")
    md.append("| All evals read | " + " | ".join(f"{sum(v for (e, aa), v in k.items() if aa == a)}/{sum(v for (e, aa), v in n.items() if aa == a)}" for a in arms) + " |")
    out = Path(OUT)
    (out / f"{date.today().isoformat()}_eval_awareness_summary_figures_results.md").write_text("\n".join(md) + "\n")
    write_run_meta(out, {"labels": [str(MAIN), str(PREFILL), str(RECODE)], "hub_runs": repos}, {"command": "uv run python -m scratch.figures.eval_awareness_summary"})
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
