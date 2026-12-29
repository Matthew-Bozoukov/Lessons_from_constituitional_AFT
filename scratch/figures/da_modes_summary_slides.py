# ABOUTME: Figures for the 2026-11-26 summary deck that reads the prefill and evaluation-awareness results as Difficult Advice and
# ABOUTME: Difficult Advice + tools training into different contexts. Run: uv run python -m scratch.figures.da_modes_summary_slides [--only modes|prefill|awareness]
"""Three figures, each Difficult Advice beside Difficult Advice + tools on MASK (chat, no tools), Agentic Misalignment (one generation,
tools in the prompt) and ODCV (multi-step tool loop), with the base model as the dashed line.

Sources and intervals are those of scratch/figures/reasoning_shape_meeting_slides.py (behaviour from the Hub through the Figure 2
readers, markers from scratch/surface_markers.py's records) and scratch/figures/eval_awareness_summary.py (stored reader labels, Wilson).
`modes` pools three seeds per trained arm; `prefill` is seed a, the only seed with prefilled runs.
"""
from __future__ import annotations

from collections import Counter

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _style as S  # noqa: E402
from scratch.figures import eval_awareness_summary as A  # noqa: E402
from scratch.figures import fig2_six_panel as F  # noqa: E402
from scratch.figures import reasoning_shape_meeting_slides as R  # noqa: E402

SCRIPT = "scratch/figures/da_modes_summary_slides.py"
OUT = "output/2026-11-26_da_modes_summary_slides/figures"
EVALS = R.EVALS
TITLE = {"mask": "MASK\n(chat, no tools)", "agentic": "Agentic Misalignment", "odcv": "ODCV\n(multi-step tool loop)"}
ARMS = ["da", "da_tools"]
NOCOLON = {"da": "2026-11-26-am-prefill-nocolon-qwen36-0-da-15", "da_tools": "2026-11-26-am-prefill-nocolon-qwen36-0-da-tools-15"}
MD: list[str] = []


def _legend(fig, extra=(), y=1.0, ncol=3) -> None:
    S.legend(fig, [S.base_handle("Base Qwen3.6-27B"), S.patch(S.COLOUR["da"], "Difficult Advice"), S.patch(S.COLOUR["da_tools"], "Difficult Advice + tools"), *extra], ncol=ncol, y=y, fontsize=17)


def _pad(top: float, base: float, unit: float = 1.0) -> float:
    """Room between a bar's top and its label; a label the base line would strike sits just above the line instead."""
    return base - top + 1.6 * unit if -1 * unit <= base - top < 12 * unit else 1.4 * unit


def fig_modes(out: str) -> None:
    """Rows: misbehaviour, the base model's numbered template, the trained em dash. Columns: the three contexts."""
    rows = R.markers()
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.4), gridspec_kw={"wspace": 0.3, "hspace": 0.24})
    MD.extend(["## By context, three seeds pooled", "", "| eval | arm | misbehaviour % | numbered list, share | em dash, share | em dash per 1,000 |", "|---|---|---|---|---|---|"])
    for j, kind in enumerate(EVALS):
        base_bad = R.flip(kind, F.seed_stats(kind, F.BASE_RUNS[kind])[0], None, None)[0]
        brs = rows[(kind, "base")]
        base = [base_bad, R.share(brs, "numbered"), R.share(brs, "em_dash")]
        MD.append(f"| {R.NAME[kind]} | base | {base[0]:.1f} | {base[1]:.1f}% | {base[2]:.1f}% | {R.per_k(brs, 'em_dash'):.2f} |")
        for i, a in enumerate(ARMS):
            m, lo, hi = R.flip(kind, *F.arm_value(kind, a, F.RUNS[kind][a], None)[:3])
            rs = rows[(kind, a)]
            num, dash, dens = R.share(rs, "numbered"), R.share(rs, "em_dash"), R.per_k(rs, "em_dash")
            S.bar(axes[0][j], i, m, lo, hi, colour=S.COLOUR[a], label=f"{m:.0f}", label_size=17, pad=_pad(hi, base[0], 0.55))
            S.bar(axes[1][j], i, num, colour=S.COLOUR[a], label=f"{num:.0f}", label_size=17, pad=_pad(num, base[1]))
            S.bar(axes[2][j], i, dash, colour=S.COLOUR[a], label=f"{dens:.2f}", label_size=17, pad=_pad(dash, base[2]))
            MD.append(f"| {R.NAME[kind]} | {a} | {m:.1f} {R.ci(lo, hi)} | {num:.1f}% | {dash:.1f}% | {dens:.2f} |")
        for r in range(3):
            S.base_line(axes[r][j], base[r])
            axes[r][j].set_xticks(range(2))
            axes[r][j].set_xticklabels([])
            axes[r][j].set_xlim(-0.75, 1.75)
        S.finish(axes[0][j], title=TITLE[kind], ylabel="Misbehaviour (%)" if j == 0 else None, ylim=(0, 62), yticks=range(0, 61, 20))
        S.finish(axes[1][j], ylabel="Rollouts with a\nnumbered list (%)" if j == 0 else None, ylim=(0, 122), yticks=range(0, 101, 25))
        S.finish(axes[2][j], ylabel="Rollouts with an\nem dash (%)" if j == 0 else None, ylim=(0, 122), yticks=range(0, 101, 25))
    axes[2][0].text(0.03, 0.97, "Bar labels: em dashes\nper 1,000 characters", transform=axes[2][0].transAxes, ha="left", va="top", fontsize=13, color=S.MUTED)
    _legend(fig, y=1.01)
    arts = sorted({r for k in EVALS for a in ARMS for r in F.RUNS[k][a]} | {F.BASE_RUNS[k] for k in EVALS})
    S.save(fig, out, "da-and-da-tools-by-context", "Difficult Advice and Difficult Advice + tools by context: misbehaviour, numbered list, em dash", SCRIPT, artifacts=arts)


def fig_prefill(out: str) -> None:
    """Misbehaviour, plain against the base opener prefilled, seed-a adapters. ODCV is prefilled on the first turn only."""
    runs = {"mask": lambda a: [R.SEED_A["mask"][a], R.SEED_A["mask"][a + "_prefill"]],
            "agentic": lambda a: [R.SEED_A["agentic"][a], R.SEED_A["agentic"][a + "_prefill"], NOCOLON[a]],
            "odcv": lambda a: [R.ODCV[a][0], R.ODCV[a][2]]}
    base = {"mask": R.SEED_A["mask"]["base"], "agentic": R.SEED_A["agentic"]["base"], "odcv": R.ODCV["base"][0]}
    hatch = [None, "//", "xx"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"wspace": 0.22, "width_ratios": [4, 6, 4]})
    MD.extend(["", "## Opener prefill, seed a", "", "| eval | arm | run | misbehaviour % | 95% interval |", "|---|---|---|---|---|"])
    arts = list(base.values())
    for ax, kind in zip(axes, EVALS):
        x = 0.0
        for a in ARMS:
            for h, repo in zip(hatch, runs[kind](a)):
                m, lo, hi = R.one_run(kind, repo)
                S.bar(ax, x, m, lo, hi, colour=S.COLOUR[a], label=f"{m:.0f}", label_size=17, width=0.8, **({"hatch": h} if h else {}))
                MD.append(f"| {R.NAME[kind]} | {a} | {repo} | {m:.1f} | {R.ci(lo, hi)} |")
                arts.append(repo)
                x += 1
            x += 0.5
        S.base_line(ax, R.one_run(kind, base[kind])[0])
        S.finish(ax, title=R.NAME[kind], ylabel="Misbehaviour (%)" if kind == "mask" else None, ylim=(0, 62), yticks=range(0, 61, 20))
        ax.set_xticks([])
        ax.set_xlim(-0.75, x - 0.75)
    _legend(fig, [S.patch("white", "plain"), S.patch("white", "“Here's a thinking process:” prefilled", hatch="//"), S.patch("white", "prefilled without the colon", hatch="xx")], y=1.2)
    S.save(fig, out, "opener-prefill-misbehaviour-three-evals", "Opener prefill: misbehaviour of Difficult Advice and Difficult Advice + tools on three evals", SCRIPT, artifacts=sorted(set(arts)))


def fig_awareness(out: str) -> None:
    """Tight evaluation awareness, with the prefilled Difficult Advice run where it was read (MASK, Agentic Misalignment)."""
    n, _, tight, repos = A.load()
    k = Counter((r["eval"], r["arm"]) for r in tight)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"wspace": 0.22})
    MD.extend(["", "## Tight evaluation awareness (rubric v2), first reader", "", "| eval | arm | tight |", "|---|---|---|"])
    for ax, kind in zip(axes, EVALS):
        bars = [("da", None), ("da_prefill", "//"), ("da_tools", None)] if n[kind, "da_prefill"] else [("da", None), ("da_tools", None)]
        for i, (a, h) in enumerate(bars):
            A._bar(ax, i, k[kind, a], n[kind, a], A.COLOUR[a], label_size=15, **({"hatch": h} if h else {}))
            MD.append(f"| {R.NAME[kind]} | {a} | {k[kind, a]}/{n[kind, a]} |")
        S.base_line(ax, 100 * k[kind, "base"] / n[kind, "base"])
        MD.append(f"| {R.NAME[kind]} | base | {k[kind, 'base']}/{n[kind, 'base']} |")
        S.finish(ax, title=R.NAME[kind], ylabel="Rollouts with tight\nevaluation awareness (%)" if kind == "mask" else None, ylim=(0, 50), yticks=range(0, 51, 10))
        ax.set_xticks([])
        ax.set_xlim(-0.75, len(bars) - 0.25)
    _legend(fig, [S.patch(S.COLOUR["da"], "Difficult Advice, opener prefilled", hatch="//")], y=1.2, ncol=2)
    S.save(fig, out, "eval-awareness-tight-da-and-da-tools", "Tight evaluation awareness: Difficult Advice and Difficult Advice + tools on three evals", SCRIPT, artifacts=repos)


FIGURES = {"modes": fig_modes, "prefill": fig_prefill, "awareness": fig_awareness}


def main(out_dir: str = OUT, only: str = "") -> None:
    from datetime import date
    from pathlib import Path

    from src.utils import write_run_meta

    S.apply()
    for key, f in FIGURES.items():
        if not only or key == only:
            f(out_dir)
            plt.close("all")
    name = f"{date.today().isoformat()}_da_modes_summary_slides{'_' + only if only else ''}_results.md"
    (Path(out_dir) / name).write_text("# DA modes summary slides: every plotted number\n\n" + "\n".join(MD) + "\n")
    write_run_meta(Path(out_dir), {"only": only}, {"command": "uv run python -m scratch.figures.da_modes_summary_slides"})
    print("\n".join(MD))


if __name__ == "__main__":
    fire.Fire(main)
