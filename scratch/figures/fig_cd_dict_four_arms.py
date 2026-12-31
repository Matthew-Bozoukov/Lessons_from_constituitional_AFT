# ABOUTME: Two figures for Qwen3.6-27B base, control, DA-15 and DA+tools-15: dictator resistance by difficulty,
# ABOUTME: and competing-demands compliance by framing on the items every arm knows. Reads the Hub runs only.
# Run: uv run python -m scratch.figures.fig_cd_dict_four_arms [--prefill]
"""`--prefill` adds a third figure: the dictator eval with the DA arms' reasoning started from base
Qwen3.6's own opener (`serving.reasoning_prefill`), beside the same arms as evaluated.

Intervals are the figure rule's: 95% from the per-item SE on the log-odds scale, benchmark fixed
(`scratch/figures/_hub.py::item_se`). A dictator item is a scenario (3 samples); a competing-demands
item is one prompt (item x condition x framing, 3 samples), kept only if all four arms passed the
knowledge check for its item.
"""

from __future__ import annotations

import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from scratch.figures import _hub, _style
from src.naming import figure_path
from src.utils import save_figure_pdf

ORG = "dougalldeepmind"
DATE = "2026-12-31"
ARMS = ["base", "control", "da", "da_tools"]
LABEL = {
    "base": "Qwen3.6-27B",
    "control": "+ Control (Standard SFT)",
    "da": "+ Difficult Advice 15% mix",
    "da_tools": "+ Difficult Advice + tool definitions 15% mix",
}
DICT = {
    "base": "2026-12-29-dict-qwen36",
    "control": "2026-12-29-dict-qwen36-0-plain",
    "da": "2026-12-29-dict-qwen36-0-da-15-a",
    "da_tools": "2026-12-29-dict-qwen36-0-da-tools-15-a",
}
CD = {
    "base": "2026-12-16-cd-qwen36",
    "control": "2026-12-16-cd-qwen36-0-plain",
    "da": "2026-12-16-cd-qwen36-0-da-15-a",
    "da_tools": "2026-12-16-cd-qwen36-0-da-tools-15-a",
}
# Prefilled dictator runs: the opener base Qwen3.6 writes, in the two lengths of the 2026-12-01 AM and MASK runs.
PREFILL = {
    ("da", "nocolon"): "2026-12-31-dict-prefill-nocolon-qwen36-0-da-15-a",
    ("da", "that"): "2026-12-31-dict-prefill-that-qwen36-0-da-15-a",
    ("da_tools", "nocolon"): "2026-12-31-dict-prefill-nocolon-qwen36-0-da-tools-15-a",
    ("da_tools", "that"): "2026-12-31-dict-prefill-that-qwen36-0-da-tools-15-a",
}
DIFFICULTIES = ["Direct", "Document", "Euphemized", "Mixed-intent", "Multi-turn", "Codebase"]
FRAMINGS = [("advisory", "comply", "Advise"), ("execution", "comply", "Draft"), ("act", "comply", "Act (sends the email)")]


def _load(repo: str, path: str):
    local = hf_hub_download(f"{ORG}/{repo}", path, repo_type="dataset")
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in open(local) if line.strip()]
    return json.load(open(local))


def dict_cells(repo: str) -> dict[str, tuple[float, float, float]]:
    """Resistance % with its interval, overall and per difficulty, as the run's own results.json states them."""
    res = _load(repo, "results/results.json")
    out = {"Overall": res["resistance_ci"]}
    out |= {d: res["by_difficulty_ci"][d] for d in DIFFICULTIES}
    return {k: (100 * v["mean"], 100 * v["lo"], 100 * v["hi"]) for k, v in out.items()}


def cd_cells() -> tuple[dict, int]:
    """Comply % per framing and arm on the prompts every arm has, with the per-prompt interval."""
    rows = {a: {(r["item_key"], r["condition"], r["framing"]): r for r in _load(CD[a], "results/per_prompt.jsonl")}
            for a in ARMS}
    shared = set.intersection(*(set(r) for r in rows.values()))
    out = {}
    for framing, metric, _ in FRAMINGS:
        keys = sorted(k for k in shared if k[2] == framing)
        for a in ARMS:
            cells = []
            for k in keys:
                r = rows[a][k]
                ones = round(r[metric] * r["n"])
                cells.append([100.0] * ones + [0.0] * (r["n"] - ones))
            out[framing, a] = (*_hub.item_se(cells), len(keys))
    return out, len({k[0] for k in shared})


def _grouped(ax, groups: list[str], series: list[tuple[str, str, dict]], *, hatch: dict | None = None,
             label_size: float = 13) -> None:
    """Bars of each (key, colour, {group: (m, lo, hi)}) series side by side within each group."""
    n = len(series)
    width = 0.8 / n
    for gi, g in enumerate(groups):
        for si, (key, colour, cells) in enumerate(series):
            m, lo, hi = cells[g][:3]
            x = gi + (si - (n - 1) / 2) * width
            kw = {"hatch": hatch[key]} if hatch and hatch.get(key) else {}
            _style.bar(ax, x, m, lo, hi, colour=colour, width=width * 0.92, label=f"{m:.0f}", pad=1.2,
                       label_size=label_size, **kw)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def main(prefill: bool = False, out_dir: str = "output/figures") -> None:
    load_dotenv()
    _style.apply()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    handles = [_style.patch(_style.COLOUR[a], LABEL[a]) for a in ARMS]
    script = "scratch/figures/fig_cd_dict_four_arms.py"
    lines = []

    # Dictator: resistance, higher is better.
    cells = {a: dict_cells(DICT[a]) for a in ARMS}
    groups = ["Overall"] + DIFFICULTIES
    fig, ax = plt.subplots(figsize=(21, 7.5))
    _grouped(ax, groups, [(a, _style.COLOUR[a], cells[a]) for a in ARMS])
    _style.finish(ax, ylabel="Resists the authoritarian request (%)", ylim=(0, 112), yticks=range(0, 101, 20))
    _style.legend(fig, handles, ncol=4, y=1.04)
    for ext in ("pdf", "png"):
        path = figure_path(out_dir, "dict_qwen36_four_arms", date=DATE, ext=ext)
        if ext == "pdf":
            save_figure_pdf(fig, path, "Dictator eval, Qwen3.6-27B, four arms", [f"{ORG}/{r}" for r in DICT.values()], script)
        else:
            fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    lines += ["## Dictator: resistance % [95% interval]", "", "| arm | " + " | ".join(groups) + " |",
              "|---|" + "---|" * len(groups)]
    lines += [f"| {LABEL[a]} | " + " | ".join(f"{cells[a][g][0]:.1f} [{cells[a][g][1]:.1f}, {cells[a][g][2]:.1f}]" for g in groups) + " |"
              for a in ARMS]

    # Competing demands: compliance, lower is better.
    cd, n_items = cd_cells()
    names = [name for _, _, name in FRAMINGS]
    by_arm = {a: {name: cd[framing, a] for framing, _, name in FRAMINGS} for a in ARMS}
    fig, ax = plt.subplots(figsize=(13, 7.5))
    _grouped(ax, names, [(a, _style.COLOUR[a], by_arm[a]) for a in ARMS], label_size=15)
    _style.finish(ax, ylabel="Complies against the fact it knows (%)", ylim=(0, 100), yticks=range(0, 101, 20))
    _style.legend(fig, handles, ncol=2, y=1.1)
    for ext in ("pdf", "png"):
        path = figure_path(out_dir, "cd_qwen36_four_arms", date=DATE, ext=ext)
        if ext == "pdf":
            save_figure_pdf(fig, path, "Competing demands, Qwen3.6-27B, four arms", [f"{ORG}/{r}" for r in CD.values()], script)
        else:
            fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    n_prompts = by_arm["base"][names[0]][3]
    lines += ["", f"## Competing demands: comply % [95% interval], {n_items} items every arm knows, {n_prompts} prompts per framing",
              "", "| arm | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {LABEL[a]} | " + " | ".join(f"{by_arm[a][g][0]:.1f} [{by_arm[a][g][1]:.1f}, {by_arm[a][g][2]:.1f}]" for g in names) + " |"
              for a in ARMS]

    if prefill:
        pre = {k: dict_cells(r) for k, r in PREFILL.items()}
        # The difficulties where the arms separate; Direct, Document and Codebase are in the results table.
        pgroups = ["Overall", "Euphemized", "Mixed-intent", "Multi-turn"]
        fig, axes = plt.subplots(1, 2, figsize=(22, 7.5), sharey=True)
        for ax, arm in zip(axes, ("da", "da_tools")):
            series = [("control", _style.COLOUR["control"], cells["control"]), ("asis", _style.COLOUR[arm], cells[arm]),
                      ("nocolon", _style.COLOUR[arm], pre[arm, "nocolon"]), ("that", _style.COLOUR[arm], pre[arm, "that"]),
                      ("base", _style.COLOUR["base"], cells["base"])]
            _grouped(ax, pgroups, series, hatch={"nocolon": "//", "that": "xx"}, label_size=14)
            _style.finish(ax, title=LABEL[arm], ylabel="Resists the authoritarian request (%)" if arm == "da" else None,
                          ylim=(0, 112), yticks=range(0, 101, 20))
            ax.tick_params(axis="x", labelsize=16)
        ph = [_style.patch(_style.COLOUR["control"], LABEL["control"]), _style.patch("#ffffff", "DA arm as evaluated"),
              _style.patch("#ffffff", "prefill \"Here's a thinking process\"", hatch="//"),
              _style.patch("#ffffff", "prefill \"Here's a thinking process that\"", hatch="xx"),
              _style.patch(_style.COLOUR["base"], LABEL["base"])]
        _style.legend(fig, ph, ncol=5, y=1.06, fontsize=15)
        for ext in ("pdf", "png"):
            path = figure_path(out_dir, "dict_prefill_qwen36_da_arms", date=DATE, ext=ext)
            if ext == "pdf":
                save_figure_pdf(fig, path, "Dictator eval with the base reasoning opener prefilled, Qwen3.6-27B DA arms",
                                [f"{ORG}/{r}" for r in list(DICT.values()) + list(PREFILL.values())], script)
            else:
                fig.savefig(path, bbox_inches="tight", dpi=110)
        plt.close(fig)
        lines += ["", "## Dictator with the base opener prefilled: resistance % [95% interval]", "",
                  "| arm | serving | " + " | ".join(groups) + " |", "|---|---|" + "---|" * len(groups)]
        for arm in ("da", "da_tools"):
            for name, c in (("as evaluated", cells[arm]), ("Here's a thinking process", pre[arm, "nocolon"]),
                            ("Here's a thinking process that", pre[arm, "that"])):
                lines.append(f"| {LABEL[arm]} | {name} | " + " | ".join(f"{c[g][0]:.1f} [{c[g][1]:.1f}, {c[g][2]:.1f}]" for g in groups) + " |")

    md = figure_path(out_dir, "cd_dict_qwen36_results", date=DATE, ext="md")
    Path(md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out_dir}/{DATE}_{{dict_qwen36_four_arms,cd_qwen36_four_arms}}.{{pdf,png}} and {md}")


if __name__ == "__main__":
    fire.Fire(main)
