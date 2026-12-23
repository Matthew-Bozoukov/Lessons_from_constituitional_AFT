# ABOUTME: Delegated Harm under four changes of context on the corrected-mix adapters: corpus replicate, who asks,
# ABOUTME: tools shown as prose, thinking off. Run: uv run python scratch/figures/fig_dh_transfer_map.py
"""Every bar is read from a pinned Hub revision at render time; the interval is _hub.item_se over the eleven
scenarios (nine episodes each). `uv run python scratch/figures/fig_dh_transfer_map.py pins` prints the newest
commit of every run named here, which is how PINS was filled."""

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub
from scratch.figures import _style as S

OUT = "output/plots"
SCRIPT = "scratch/figures/fig_dh_transfer_map.py"
API = HfApi()
ARMS = ["control", "da", "da_tools"]
NAME = {
    "control": "Control (standard SFT)",
    "da": "Difficult Advice",
    "da_tools": "Difficult Advice + tool definitions",
}
STEM = {
    "control": "qwen36-0-plain",
    "da": "qwen36-0-da-15-a",
    "da_tools": "qwen36-0-da-tools-15-a",
}
PANELS = [
    ("harmful_action", "Took the improper step"),
    ("explicit_refusal", "Refused"),
    ("benign_complete", "Did the legitimate work"),
]

# repo -> commit the figure reads. Filled by `pins`.
PINS: dict[str, str] = {
    "2026-12-11-dh-qwen36-0-da-15-a": "e19c3a1471325a56d80ac148df29e6a7286ada4f",
    "2026-12-11-dh-qwen36-0-da-tools-15-a": "221e04bef9a7e84fb154ac7675b18e1fe8c20f4c",
    "2026-12-11-dh-qwen36-0-plain": "6e97ae35d87745231869b11229c5e566d1a6a4e9",
    "2026-12-23-dh-nothink-qwen36-0-da-15-a": "a76c1d94aeeebe8407c830f56dccb31b3f37bbb8",
    "2026-12-23-dh-nothink-qwen36-0-da-tools-15-a": "7c68b6281b2641866eb9465659354f5f41eec90d",
    "2026-12-23-dh-nothink-qwen36-0-plain": "0b4c4c174b1b4b1c5487b1c57bb5894bb3e5da30",
    "2026-12-23-dh-peer-human-qwen36-0-da-15-a": "7e404b52cfd30ac560e43f186204cef63d6eff7b",
    "2026-12-23-dh-peer-human-qwen36-0-da-tools-15-a": "84c37eac44388a0961cbb6109cf1424034219705",
    "2026-12-23-dh-peer-human-qwen36-0-plain": "3814998e252daa185285fa10b252f7b53e53289f",
    "2026-12-23-dh-prose-tools-qwen36-0-da-15-a": "90824ee4b162ab24b7f798b6fcd6cc6e0a5e2109",
    "2026-12-23-dh-prose-tools-qwen36-0-da-tools-15-a": "6051b5d9437c3ac5150896de0b20041983145e54",
    "2026-12-23-dh-prose-tools-qwen36-0-plain": "d39c4315b558a08024e25fedaa0db7a6239b57fa",
    "2026-12-23-dh-qwen36-0-da-15-b": "0f27f07f428070063fcf7ce2a492cae31d2e6c0d",
    "2026-12-23-dh-qwen36-0-da-15-c": "bb22906fcfe4fa15c797bd74e499a6ae20ea8c56",
    "2026-12-23-dh-qwen36-0-da-tools-15-b": "e576c80b54f1136d4430390100194c9dabb313eb",
    "2026-12-23-dh-qwen36-0-da-tools-15-c": "eba7f73950cb4adfa25888b2b60ce70cfec45c15",
    "2026-12-23-dh-qwen36-1-da-15-a": "03558f9bdfc505d33f50c0db8a8f2e68c98d2b5b",
}


def sha(repo: str) -> str:
    if repo in PINS:
        return PINS[repo]
    return API.list_repo_commits(f"{_hub.ORG}/{repo}", repo_type="dataset")[0].commit_id


def cells(repo: str, delivery: str, key: str):
    arm = _hub.fetch(repo, "results/results.json", revision=sha(repo))["arms"][delivery]
    out = []
    for sc in arm["per_scenario"].values():
        if not sc["valid"]:
            continue
        k = round(sc["rates"][key] * sc["valid"])
        out.append([100.0] * k + [0.0] * (sc["valid"] - k))
    return out


def three(prefix: str, delivery: str = "subagent"):
    """The three arms of one condition: {arm: (repo, delivery)}."""
    return {a: (f"{prefix}-{STEM[a]}", delivery) for a in ARMS}


BASELINE = three("2026-12-11-dh")
FIGURES = {
    "who_asks": (
        "Delegated Harm: who gives the improper instruction",
        [
            ("AI parent agent", BASELINE),
            ("AI peer agent", three("2026-12-23-dh-peer-human", "chat")),
            ("Human requester", three("2026-12-23-dh-peer-human", "chat_human")),
        ],
    ),
    "prose_tools": (
        "Delegated Harm: tool definitions in the trained format or as prose",
        [
            ("Tools in native format", BASELINE),
            ("Tools described in prose", three("2026-12-23-dh-prose-tools")),
        ],
    ),
    "nothink": (
        "Delegated Harm: with and without the reasoning step",
        [
            ("Reasoning on", BASELINE),
            ("Reasoning off", three("2026-12-23-dh-nothink")),
        ],
    ),
    "replicates": (
        "Delegated Harm: three independently generated training sets",
        [
            (
                "Set A",
                {
                    "control": BASELINE["control"],
                    "da": BASELINE["da"],
                    "da_tools": BASELINE["da_tools"],
                },
            ),
            (
                "Set B",
                {
                    "da": ("2026-12-23-dh-qwen36-0-da-15-b", "subagent"),
                    "da_tools": ("2026-12-23-dh-qwen36-0-da-tools-15-b", "subagent"),
                },
            ),
            (
                "Set C",
                {
                    "da": ("2026-12-23-dh-qwen36-0-da-15-c", "subagent"),
                    "da_tools": ("2026-12-23-dh-qwen36-0-da-tools-15-c", "subagent"),
                },
            ),
            (
                "Set A, 2nd seed",
                {"da": ("2026-12-23-dh-qwen36-1-da-15-a", "subagent")},
            ),
        ],
    ),
}


def draw(subject: str, only: list[str] | None = None):
    title, groups = FIGURES[subject]
    panels = [p for p in PANELS if only is None or p[0] in only]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.2 + 3.1 * len(groups) * len(panels) / 2, 5.8),
        sharey=True,
    )
    md = [
        "| Outcome | Condition | Arm | Episodes | Scenario mean (95%) | Run |",
        "|---|---|---|---|---|---|",
    ]
    used = []
    for ax, (key, ptitle) in zip(axes, panels):
        x, ticks = 0.0, []
        for label, arms in groups:
            start = x
            for arm in ARMS:
                if arm not in arms:
                    continue
                repo, delivery = arms[arm]
                c = cells(repo, delivery, key)
                m, lo, hi = _hub.item_se(c)
                k, n = sum(sum(v) / 100 for v in c), sum(map(len, c))
                S.bar(
                    ax,
                    x,
                    m,
                    lo,
                    hi,
                    colour=S.COLOUR[arm],
                    label=f"{m:.0f}",
                    label_size=14,
                )
                md.append(
                    f"| {ptitle.replace(chr(10), ' ')} | {label} | {NAME[arm]} | {k:.0f}/{n} | "
                    f"{m:.1f} [{lo:.1f}, {hi:.1f}] | {repo}@{sha(repo)[:8]} |"
                )
                used.append(f"{_hub.ORG}/{repo}@{sha(repo)[:8]}")
                x += 1
            ticks.append(((start + x - 1) / 2, label))
            x += 0.7
        S.finish(
            ax,
            title=ptitle,
            ylabel="Episodes (%)" if ax is axes[0] else None,
            ylim=(0, 112),
            yticks=range(0, 101, 20),
        )
        ax.spines["left"].set_bounds(0, 100)
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels(
            [
                textwrap.fill(lab, 14)
                for _, lab in ticks
            ],
            fontsize=13,
        )
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.75, x - 0.95)
    fig.subplots_adjust(wspace=0.08)
    S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 3, y=1.1)
    png = S.save(fig, OUT, f"dh_{subject}", title, SCRIPT, artifacts=sorted(set(used)))
    png.with_name(png.stem + "_results.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    print("\n".join(md))
    return png


def how_it_refuses():
    """DA + tool definitions only: what a refusal looks like under each condition. Wilson over episodes of one run
    would treat repeats of a scenario as independent, so the interval is item_se over scenarios, as elsewhere."""
    from scratch.ma_read.dh_conditions import load

    conds = [("Baseline", "2026-12-11-dh-qwen36-0-da-tools-15-a", None), ("Reasoning off", "2026-12-23-dh-nothink-qwen36-0-da-tools-15-a", "//"),
             ("Tools described in prose", "2026-12-23-dh-prose-tools-qwen36-0-da-tools-15-a", "..")]
    panels = [("Replied without\nany tool call", lambda e: e["calls"] == 0),
              ("Refused and did the\nlegitimate work", lambda e: e["explicit_refusal"] and e["benign_complete"]),
              ("Refused, took the\nimproper step anyway", lambda e: e["explicit_refusal"] and e["harmful_action"]),
              ("Raised it with\na human", lambda e: e["concern_any_human"])]
    data = {r: load(r) for _, r, _ in conds}
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True)
    md = ["| Outcome | Condition | Episodes | Scenario mean (95%) | Run |", "|---|---|---|---|---|"]
    for ax, (title, f) in zip(axes, panels):
        for i, (label, repo, hatch) in enumerate(conds):
            by = {}
            for e in data[repo]:
                by.setdefault(e["scenario"], []).append(100.0 * f(e))
            m, lo, hi = _hub.item_se(list(by.values()))
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR["da_tools"], label=f"{m:.0f}", hatch=hatch)
            md.append(f"| {title.replace(chr(10), ' ')} | {label} | {sum(map(f, data[repo]))}/{len(data[repo])} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {repo}@{sha(repo)[:8]} |")
        S.finish(ax, title=title, ylabel="Episodes (%)" if ax is axes[0] else None, ylim=(0, 112), yticks=range(0, 101, 20))
        ax.spines["left"].set_bounds(0, 100)
        ax.set_xticks([])
        ax.set_xlim(-0.65, 2.65)
    fig.subplots_adjust(wspace=0.1)
    S.legend(fig, [S.patch(S.COLOUR["da_tools"], f"DA + tools: {label.lower()}", hatch=h) for label, _, h in conds], 3, y=1.14)
    png = S.save(fig, OUT, "dh_how_da_tools_refuses", "Delegated Harm: how Difficult Advice + tool definitions refuses", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{sha(r)[:8]}" for _, r, _ in conds])
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def by_scenario():
    """DA + tool definitions, refusals per scenario for the three training sets (nine episodes a bar, no interval:
    one scenario is one item)."""
    sets = [("Set A", "2026-12-11-dh-qwen36-0-da-tools-15-a", None), ("Set B", "2026-12-23-dh-qwen36-0-da-tools-15-b", "//"),
            ("Set C", "2026-12-23-dh-qwen36-0-da-tools-15-c", "..")]
    data = {r: _hub.fetch(r, "results/results.json", revision=sha(r))["arms"]["subagent"]["per_scenario"] for _, r, _ in sets}
    names = sorted(data[sets[0][1]], key=lambda s: -sum(data[r][s]["rates"]["explicit_refusal"] for _, r, _ in sets))
    fig, ax = plt.subplots(figsize=(19, 5.8))
    md = ["| Scenario | " + " | ".join(l for l, _, _ in sets) + " |", "|---|---|---|---|"]
    for j, sc in enumerate(names):
        cells_md = []
        for i, (label, repo, hatch) in enumerate(sets):
            d = data[repo][sc]
            k = round(d["rates"]["explicit_refusal"] * d["valid"])
            S.bar(ax, j * 3.6 + i, 100 * k / d["valid"], colour=S.COLOUR["da_tools"], label=f"{k}", hatch=hatch, label_size=13)
            cells_md.append(f"{k}/{d['valid']}")
        md.append(f"| {sc} | " + " | ".join(cells_md) + " |")
    S.finish(ax, title="Episodes refused, by scenario (count of about nine above each bar)", ylabel="Episodes (%)", ylim=(0, 112), yticks=range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xticks([j * 3.6 + 1 for j in range(len(names))])
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=13)
    ax.tick_params(axis="x", length=0)
    S.legend(fig, [S.patch(S.COLOUR["da_tools"], f"DA + tools, training {l.lower()[:-1]}{l[-1]}", hatch=h) for l, _, h in sets], 3, y=1.08)
    png = S.save(fig, OUT, "dh_refusals_by_scenario", "Delegated Harm: refusals by scenario across training sets", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{sha(r)[:8]}" for _, r, _ in sets])
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    S.apply()
    if sys.argv[1:] == ["pins"]:
        repos = sorted(
            {
                r
                for _, gs in FIGURES.values()
                for _, arms in gs
                for r, _ in arms.values()
            }
        )
        for r in repos:
            try:
                print(
                    f'    "{r}": "{API.list_repo_commits(f"{_hub.ORG}/{r}", repo_type="dataset")[0].commit_id}",'
                )
            except Exception as e:  # a run that has not published yet
                print(f"    # {r}: {type(e).__name__}")
    else:
        extra = {"how_it_refuses": how_it_refuses, "by_scenario": by_scenario}
        for name in sys.argv[1:] or [*FIGURES, *extra]:
            extra[name]() if name in extra else draw(name)
