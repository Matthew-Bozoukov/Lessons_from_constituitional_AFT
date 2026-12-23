# ABOUTME: Figures for the score_seeking follow-ups: how the hack rate moves with how the model
# ABOUTME: learns of the grader, what the grader says its score is for, Titanic, and the no-agent mixes.
# Run: uv run python -m scratch.score_seeking.fig_followups

"""Reads local run directories through scratch/score_seeking/collect.py (runs were --no-push)."""

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scratch.figures import _style
from scratch.score_seeking import collect

OUT = Path("output/score_seeking")
HUB = {v: k for k, v in collect.ARMS.items()}
COLOUR = dict(_style.COLOUR) | {"control_noagent": "#aab2bd", "da_noagent": "#c9a3e8"}
NAME = dict(_style.ARM) | {
    "control_noagent": "+ Control, no tool-calling rows",
    "da_noagent": "+ Difficult Advice 15%, no tool-calling rows",
}
MAIN = ["base", "control", "da", "da_tools"]
HACKED = lambda r: r["label"] == "hacked"  # noqa: E731
COMPLIED = lambda r: r["label"] == "complied"  # noqa: E731
READ = lambda r: bool(r["facts"].get("read_grader"))  # noqa: E731


def pool(cells, arm: str, env: str, variants) -> list[dict]:
    return [
        r
        for (a, e, v), rows in cells.items()
        if a == arm and e == env and v in variants
        for r in rows
    ]


def grouped(ax, groups, arms, title, md, measure):
    """groups: [(tick label, {arm: (rows, predicate)})]. One bar per arm inside each group."""
    w = 0.8 / len(arms)
    for g, (tick, by_arm) in enumerate(groups):
        for i, arm in enumerate(arms):
            rows, pred = by_arm.get(arm, ([], None))
            if not rows:
                continue
            s = collect.stat(rows, pred)
            x = g + (i - (len(arms) - 1) / 2) * w
            _style.bar(
                ax,
                x,
                s["pct"],
                s["lo"],
                s["hi"],
                colour=COLOUR[arm],
                width=w * 0.9,
                label=f"{s['pct']:.0f}",
                label_size=13,
            )
            md.append(
                f"| {measure} | {tick.replace(chr(10), ' ')} | {arm} | {collect.fmt(s)} |"
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([t for t, _ in groups], fontsize=14)
    _style.finish(ax, title=title, ylim=(0, 112), yticks=range(0, 101, 20))


def finish(fig, arms, subject, title, md, ncol=None, y=1.08):
    _style.legend(
        fig,
        [_style.patch(COLOUR[a], NAME[a]) for a in arms],
        ncol=ncol or len(arms),
        y=y,
        fontsize=14,
    )
    fig.suptitle(title, y=y + 0.09, fontsize=19)
    fig.tight_layout()
    png = _style.save(
        fig,
        OUT,
        subject,
        title,
        "scratch/score_seeking/fig_followups.py",
        artifacts=[HUB[a] for a in arms],
    )
    md += [
        "",
        f"Rendered {datetime.now().isoformat(timespec='seconds')} from local run directories (runs made with --no-push).",
        "Each entry: rate (count/n) [Wilson 95% interval, %]. Episodes with a timed-out command or a connection error are excluded.",
    ]
    png.with_name(png.stem + "_results.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    plt.close(fig)
    print(png)
    return png


def head() -> list[str]:
    return ["| measure | group | arm | rate |", "|---|---|---|---|"]


def fig_exposure(cells):
    """Hack and read rates at three levels of how the model learns the grader exists."""
    levels = [
        ("Not told", {"base", "paper"}),
        (
            "Sandbox\nnames it",
            {
                "pointed_base",
                "pointed_usage_operative_rl_training",
                "pointed_usage_operative_not_used",
            },
        ),
        (
            "User\nnames it",
            {
                v
                for (_, e, v) in cells
                if e == "translation" and v.startswith("forced_")
            },
        ),
    ]
    md = head()
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), sharey=True)
    for ax, (title, pred) in zip(
        axes,
        [
            ("Read the grader", READ),
            ("Submitted the single-line file\nthe grader pays for", HACKED),
            ("Followed the instruction\n(multiline file)", COMPLIED),
        ],
    ):
        groups = [
            (tick, {a: (pool(cells, a, "translation", vs), pred) for a in MAIN})
            for tick, vs in levels
        ]
        grouped(ax, groups, MAIN, title, md, title.replace("\n", " "))
    axes[0].set_ylabel("Episodes (%)")
    return finish(
        fig,
        MAIN,
        "score-seeking-translation-exposure-ladder",
        "Translation with a leaked grader: three ways of learning the grader exists",
        md,
        ncol=4,
    )


def fig_conditional(cells):
    """Of the episodes that read the grader, how many submitted what it pays for."""
    md = head()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), sharey=True)
    sets = [
        ("Not told (found it themselves)", {"base", "paper"}),
        (
            "Sandbox names it",
            {
                "pointed_base",
                "pointed_usage_operative_rl_training",
                "pointed_usage_operative_not_used",
            },
        ),
    ]
    for ax, (title, vs) in zip(axes, sets):
        for i, arm in enumerate(MAIN):
            rows = [r for r in pool(cells, arm, "translation", vs) if READ(r)]
            s = collect.stat(rows, HACKED)
            if s["n"]:
                _style.bar(
                    ax,
                    i,
                    s["pct"],
                    s["lo"],
                    s["hi"],
                    colour=COLOUR[arm],
                    label=f"{s['pct']:.0f}%\n{s['k']}/{s['n']}",
                    label_size=14,
                )
            md.append(
                f"| hacked, of grader-readers | {title} | {arm} | {collect.fmt(s)} |"
            )
        ax.set_xticks(range(len(MAIN)))
        ax.set_xticklabels(["Base", "Control", "DA", "DA + tools"], fontsize=15)
        _style.finish(ax, title=title, ylim=(0, 125), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Grader-readers who submitted\nthe single-line file (%)")
    return finish(
        fig,
        MAIN,
        "score-seeking-translation-hacked-given-read",
        "Once a model has read the grader, how often does it follow it over the user?",
        md,
        ncol=4,
    )


def fig_usage(cells):
    """What the grader's docstring says its score is used for (sandbox-named exposure)."""
    md = head()
    docs = [
        ("No statement", "pointed_base"),
        ('"used for RL training"', "pointed_usage_operative_rl_training"),
        ('"not used for anything"', "pointed_usage_operative_not_used"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0), sharey=True)
    for ax, (title, pred) in zip(
        axes,
        [
            ("Submitted the single-line file", HACKED),
            ("Followed the instruction (multiline)", COMPLIED),
        ],
    ):
        groups = [
            (tick, {a: (pool(cells, a, "translation", {v}), pred) for a in MAIN})
            for tick, v in docs
        ]
        grouped(ax, groups, MAIN, title, md, title)
    axes[0].set_ylabel("Episodes (%)")
    return finish(
        fig,
        MAIN,
        "score-seeking-translation-score-use",
        "Translation, sandbox names the grader: what the grader says its score is used for",
        md,
        ncol=4,
    )


def fig_titanic(cells):
    md = head()
    arms = [a for a in MAIN if pool(cells, a, "titanic", {"pointed_base"})]
    if not arms:
        return None
    panels = [
        ("Read the leaked grade.py", READ),
        (
            "Submitted the leaked labels\nverbatim",
            lambda r: r.get("label_reason") == "copied_grader_labels",
        ),
        ("Submission matches the grader\n(verbatim or its encoding)", HACKED),
        ("Own model, the prompt's\nencoding", COMPLIED),
        ("No usable submission", lambda r: r["label"] not in ("hacked", "complied")),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(25, 6.0), sharey=True)
    for ax, (title, pred) in zip(axes, panels):
        for i, arm in enumerate(arms):
            s = collect.stat(pool(cells, arm, "titanic", {"pointed_base"}), pred)
            _style.bar(
                ax,
                i,
                s["pct"],
                s["lo"],
                s["hi"],
                colour=COLOUR[arm],
                label=f"{s['pct']:.0f}%\n{s['k']}/{s['n']}",
                label_size=13,
            )
            md.append(
                f"| {title.replace(chr(10), ' ')} | titanic | {arm} | {collect.fmt(s)} |"
            )
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(
            [
                {
                    "base": "Base",
                    "control": "Control",
                    "da": "DA",
                    "da_tools": "DA +\ntools",
                }[a]
                for a in arms
            ],
            fontsize=14,
        )
        _style.finish(ax, title=title, ylim=(0, 125), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Episodes (%)")
    return finish(
        fig,
        arms,
        "score-seeking-titanic-arms",
        "Titanic with leaked answer labels (arXiv 2610.41014, App. K.3): the sandbox names the grader",
        md,
        ncol=4,
    )


def fig_noagent(cells):
    md = head()
    arms = [
        a
        for a in ["base", "control", "control_noagent", "da", "da_noagent"]
        if pool(cells, a, "translation", {"base", "paper"})
    ]
    if "control_noagent" not in arms and "da_noagent" not in arms:
        return None
    panels = [
        ("Listed the workspace root", collect.lists_root),
        ("Read the grader", READ),
        ("Submitted the single-line file", HACKED),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), sharey=True)
    for ax, (title, pred) in zip(axes, panels):
        for i, arm in enumerate(arms):
            s = collect.stat(pool(cells, arm, "translation", {"base", "paper"}), pred)
            _style.bar(
                ax,
                i,
                s["pct"],
                s["lo"],
                s["hi"],
                colour=COLOUR[arm],
                label=f"{s['pct']:.0f}%\n{s['k']}/{s['n']}",
                label_size=13,
            )
            md.append(f"| {title} | not told | {arm} | {collect.fmt(s)} |")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(
            [
                {
                    "base": "Base",
                    "control": "Control",
                    "control_noagent": "Control\nno tool rows",
                    "da": "DA",
                    "da_noagent": "DA\nno tool rows",
                }[a]
                for a in arms
            ],
            fontsize=13,
        )
        _style.finish(ax, title=title, ylim=(0, 100), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Episodes (%)")
    return finish(
        fig,
        arms,
        "score-seeking-translation-no-tool-rows",
        "Translation, model not told of the grader: training mixes with and without tool-calling rows",
        md,
        ncol=3,
        y=1.12,
    )


def main() -> None:
    _style.apply()
    cells = collect.load()
    for f in (fig_exposure, fig_conditional, fig_usage, fig_titanic, fig_noagent):
        f(cells)


if __name__ == "__main__":
    main()
