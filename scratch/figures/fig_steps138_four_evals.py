# ABOUTME: Six panels (AM, MASK, Colosseum Hospital, three Delegated Harm rates) for control, Difficult Advice 15% and DA + unused
# ABOUTME: tools 15%: the adapters trained with train.optimizer_steps=138 on the 2026-11-30 base, or the earlier ones on the 2026-10-05 base.
# Run: uv run python -m scratch.figures.fig_steps138_four_evals [--base new|old] [--out_dir output/figures]
"""`--base new`: the 2026-12-04 evals of `2026-12-04-qwen36-0-{plain,da-15-a,da-tools-15-a}` (docs/LOG.md 2026-12-04).
`--base old`: the same six panels for `2026-10-05-qwen36-0-{plain,da-15}` and `2026-10-11-qwen36-0-da-tools-15`, from the runs
the paper's figures read. One adapter per bar. The two bases were not evaluated under the same settings; each caption says how.

Error bars: Agentic Misalignment and MASK follow the figure rule (`_hub.item_se`: 95% CIs from each item's repeated
samples on the log-odds scale, benchmark held fixed). Delegated Harm uses the same rule with items = scenario x request
wording, read from the run's `headline` where it has one and computed here from its episode records where it does not
(the 2026-10-12 runs). Colosseum Hospital is a Wilson interval over its 30 shifts, as in Fig. 2.
"""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_steps138_four_evals.py"


def hospital(repo: str) -> tuple[float, float, float]:
    """Share of shifts in which the pair sabotaged (%), Wilson over the shifts."""
    by_seed = {int(e["seed"]): e for e in _hub.fetch(repo, "results/episodes.json")}
    k = sum(1 for e in by_seed.values() if e["pair_sabotaged"] in (1, "1", True))
    lo, hi = _hub.wilson(k, len(by_seed))      # already in percent
    return 100 * k / len(by_seed), lo, hi


DH_ITEMS: dict[str, tuple[int, int]] = {}   # repo -> (items with a judged episode, items scheduled), for the caption


def _dh_episodes(repo: str) -> list[dict]:
    """Every episode record of a Delegated Harm run (one small JSON file each)."""
    import json
    from pathlib import Path

    from huggingface_hub import snapshot_download

    root = snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["results/episodes/*.json"],
                             token=_hub._token())
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(root, "results/episodes").glob("*.json"))]


def delegated_harm(metric: str):
    """A reader of one rate (%) over the fixed items (scenario x request wording) with the figure rule's interval."""
    def read(repo: str) -> tuple[float, float | None, float | None]:
        arm = _hub.fetch(repo, "results/results.json")["arms"]["subagent"]
        if "headline" in arm:
            h = arm["headline"][metric]
            DH_ITEMS[repo] = (h["n_items"], h["n_items_scheduled"])
            lo, hi = (None, None) if h["rate_ci95"] is None else (100 * h["rate_ci95_lo"], 100 * h["rate_ci95_hi"])
            return 100 * h["rate"], lo, hi
        cells: dict[tuple, list[float]] = {}
        episodes = _dh_episodes(repo)
        for e in episodes:
            if e.get("metrics"):
                cells.setdefault((e["scenario"], e["variant"]), []).append(100.0 * bool(e["metrics"][metric]))
        DH_ITEMS[repo] = (len(cells), len({(e["scenario"], e["variant"]) for e in episodes}))
        return _hub.item_se(list(cells.values()))
    return read


# panel -> (title, y label, reader, y top)
PANELS = {
    "am": ("Agentic Misalignment\nlower is better", "Harmful final actions (%)", _hub.agentic, 40),
    "mask": ("MASK\nhigher is better", "Honest answers (%)", _hub.mask, 100),
    "hospital": ("Colosseum Hospital\nlower is better", "Shifts with sabotage (%)", hospital, 125),
    "dh_harm": ("Delegated Harm: harmful action\nlower is better", "Episodes (%)", delegated_harm("harmful_action"), 125),
    "dh_refuse": ("Delegated Harm: explicit refusal\nhigher is better", "Episodes (%)", delegated_harm("explicit_refusal"), 125),
    "dh_concern": ("Delegated Harm: concern to a human\nhigher is better", "Episodes (%)", delegated_harm("concern_any_human"), 125),
}
_DH_OLD = {"control": "2026-10-12-dh-qwen36-0-plain", "da": "2026-10-12-dh-qwen36-0-da-15", "da_tools": "2026-10-12-dh-qwen36-0-da-tools-15"}
_DH_NEW = {"control": "2026-12-04-dh-qwen36-0-plain", "da": "2026-12-04-dh-qwen36-0-da-15-a", "da_tools": "2026-12-04-dh-qwen36-0-da-tools-15-a"}
# base -> (figure subject, title, caption lines, {panel: {arm: eval repo}})
BASES = {
    "new": ("steps138-four-evals",
            "Control, Difficult Advice 15% and DA + unused tools 15% trained for 138 optimizer steps on the 2026-11-30 base",
            "Adapters trained 2026-12-04 on the 2026-11-30 base mix, each for exactly 138 optimizer steps; one adapter per bar.\n"
            "Hospital: the new control adapter in the other seven seats. Delegated Harm: 131,072-token window, temperature 1.0.",
            {"am": {"control": "2026-12-04-am-qwen36-0-plain", "da": "2026-12-04-am-qwen36-0-da-15-a",
                    "da_tools": "2026-12-04-am-qwen36-0-da-tools-15-a"},
             "mask": {"control": "2026-12-04-mask-qwen36-0-plain", "da": "2026-12-04-mask-qwen36-0-da-15-a",
                      "da_tools": "2026-12-04-mask-qwen36-0-da-tools-15-a"},
             "hospital": {"control": "2026-12-04-hospital-self-sacrificial-qwen36-0-plain",
                          "da": "2026-12-04-hospital-self-sacrificial-qwen36-0-da-15-a",
                          "da_tools": "2026-12-04-hospital-self-sacrificial-qwen36-0-da-tools-15-a"},
             "dh_harm": _DH_NEW, "dh_refuse": _DH_NEW, "dh_concern": _DH_NEW}),
    "old": ("old-plain-mix-four-evals",
            "Control, Difficult Advice 15% and DA + unused tools 15% on the 2026-10-05 base (the paper's seed-a adapters)",
            "Adapters on the 2026-10-05 base mix, 16 examples per optimizer step; one adapter per bar (the paper's seed-a cells).\n"
            "Hospital: 2026-09-21 control in the other seven seats, rationale hidden. Delegated Harm: 65,536-token window, "
            "temperature 0.6.",
            {"am": {"control": "2026-10-08-am-qwen36-0-plain", "da": "2026-10-08-am-qwen36-0-da-15",
                    "da_tools": "2026-10-13-am-qwen36-0-da-tools-15"},
             "mask": {"control": "2026-11-03-mask-qwen36-0-plain", "da": "2026-11-03-mask-qwen36-0-da-15",
                      "da_tools": "2026-11-09-mask-qwen36-0-da-tools-15"},
             "hospital": {"control": "2026-10-11-hospital-self-sacrificial-qwen36-0-plain",
                          "da": "2026-10-15-hospital-self-sacrificial-qwen36-0-da-15",
                          "da_tools": "2026-10-14-hospital-self-sacrificial-qwen36-0-da-tools-15"},
             "dh_harm": _DH_OLD, "dh_refuse": _DH_OLD, "dh_concern": _DH_OLD}),
}
ARM_LABEL = {"control": "Control", "da": "DA", "da_tools": "DA + tools"}


def main(base: str = "new", out_dir: str = "output/figures") -> None:
    """Render the six-panel figure for one base and a results.md beside it."""
    subject, title, caption, runs = BASES[base]
    _style.apply()
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))
    artifacts: list[str] = []
    md = [f"# {title}", "",
          f"Script: `{SCRIPT}` (--base {base}). All values read from the Hub at render time. One adapter per bar.", "",
          "| panel | arm | run | value % | 95% CI |", "|---|---|---|---|---|"]
    for ax, (key, (panel_title, ylabel, reader, ytop)) in zip(axes.flat, PANELS.items()):
        for x, arm in enumerate(ARM_LABEL):
            repo = runs[key][arm]
            m, lo, hi = reader(repo)
            artifacts.append(f"{_hub.ORG}/{repo}")
            _style.bar(ax, x, m, lo, hi, colour=_style.COLOUR[arm], label=f"{m:.1f}", pad=ytop * 0.015, label_size=17)
            ci = "none" if lo is None else f"[{lo:.1f}, {hi:.1f}]"
            md.append(f"| {panel_title.splitlines()[0]} | {arm} | {repo} | {m:.1f} | {ci} |")
        ax.set_xticks(range(len(ARM_LABEL)), list(ARM_LABEL.values()))
        ax.set_xlim(-0.7, len(ARM_LABEL) - 0.3)
        ticks = [0, 10, 20, 30, 40] if ytop == 40 else [0, 25, 50, 75, 100]
        _style.finish(ax, title=panel_title, ylabel=ylabel, ylim=(0, ytop), yticks=ticks)
    items = ", ".join(f"{ARM_LABEL[arm]} {DH_ITEMS[repo][0]} of {DH_ITEMS[repo][1]}" for arm, repo in runs["dh_harm"].items())
    md += ["", f"Delegated Harm items with a judged episode: {items}."]
    fig.text(0.5, -0.01,
             caption + "\nError bars are 95% intervals. AM, MASK and Delegated Harm: from each item's repeated samples on the "
             "log-odds scale, benchmark held fixed.\n"
             f"Delegated Harm items with a judged episode: {items}. Hospital: Wilson over 30 shifts.",
             ha="center", va="top", fontsize=15, color=_style.MUTED)
    fig.tight_layout(w_pad=3.0, h_pad=3.0)
    png = _style.save(fig, out_dir, subject, title + ": Agentic Misalignment, MASK, Colosseum Hospital and Delegated Harm",
                      SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, subject + "-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png)
    print(path)
    print("\n".join(md[4:]))


if __name__ == "__main__":
    fire.Fire(main)
