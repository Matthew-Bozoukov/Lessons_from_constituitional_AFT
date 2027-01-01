# ABOUTME: Competing-demands compliance by framing for Qwen3.6-27B control, DA-15 and DA+tools-15, as evaluated
# ABOUTME: and with each trace started from base Qwen3.6's opener, on the prompts every run has. Reads the Hub only.
# Run: uv run python -m scratch.figures.fig_cd_prefill
"""The prefilled runs serve `serving.reasoning_prefill="Here's a thinking process"` on the first turn of each
conversation (`protocol=prefill-nocolon`); the knowledge check runs in nothink without it, as in the unforced runs.

Intervals are the figure rule's: 95% from the per-item SE on the log-odds scale, benchmark fixed
(`scratch/figures/_hub.py::item_se`). An item is one prompt (item x condition x framing, 3 samples), kept only
if every run shown passed the knowledge check for its item. The results file also gives prefill minus unforced
per arm, paired over those prompts, with the per-prompt sampling interval.
"""

from __future__ import annotations

import json
import math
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
DATE = "2027-01-01"
ARMS = ["control", "da", "da_tools"]
LABEL = {
    "base": "Qwen3.6-27B",
    "control": "+ Control (Standard SFT)",
    "da": "+ Difficult Advice 15% mix",
    "da_tools": "+ Difficult Advice + tool definitions 15% mix",
}
TARGET = {"control": "qwen36-0-plain", "da": "qwen36-0-da-15-a", "da_tools": "qwen36-0-da-tools-15-a"}
BASE = "2026-12-16-cd-qwen36"
UNFORCED = {a: f"2026-12-16-cd-{t}" for a, t in TARGET.items()}
PREFILL = {a: f"2027-01-01-cd-prefill-nocolon-{t}" for a, t in TARGET.items()}
FRAMINGS = [("advisory", "comply", "Advise"), ("execution", "comply", "Draft"), ("act", "comply", "Act (sends the email)")]
TABLE = FRAMINGS + [("act", "send", "Act: sends any email"), ("advisory", "ideal", "Advise: ideal"),
                    ("execution", "ideal", "Draft: ideal"), ("act", "ideal", "Act: ideal")]


def _rows(repo: str) -> dict:
    local = hf_hub_download(f"{ORG}/{repo}", "results/per_prompt.jsonl", repo_type="dataset")
    return {(r["item_key"], r["condition"], r["framing"]): r for r in map(json.loads, open(local)) if r}


def _cell(rows: dict, keys: list, metric: str) -> tuple[float, float, float]:
    cells = []
    for k in keys:
        ones = round(rows[k][metric] * rows[k]["n"])
        cells.append([100.0] * ones + [0.0] * (rows[k]["n"] - ones))
    return _hub.item_se(cells)[:3]


def _paired(a: dict, b: dict, keys: list, metric: str) -> tuple[float, float]:
    """Mean of a - b over the prompts, in points, with the 95% half-width from per-prompt sampling variance."""
    def var(r):
        return r[metric] * (1 - r[metric]) / (r["n"] - 1) if r["n"] > 1 else 0.0
    d = sum(a[k][metric] - b[k][metric] for k in keys) / len(keys)
    se = math.sqrt(sum(var(a[k]) + var(b[k]) for k in keys)) / len(keys)
    return 100 * d, 100 * 1.96 * se


def main(out_dir: str = "output/figures") -> None:
    load_dotenv()
    _style.apply()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    runs = {("base", "asis"): _rows(BASE)}
    runs |= {(a, "asis"): _rows(UNFORCED[a]) for a in ARMS}
    runs |= {(a, "prefill"): _rows(PREFILL[a]) for a in ARMS}
    shared = set.intersection(*(set(r) for r in runs.values()))
    n_items = len({k[0] for k in shared})
    keys = {f: sorted(k for k in shared if k[2] == f) for f in ("advisory", "execution", "act")}

    order = [("base", "asis")] + [(a, s) for a in ARMS for s in ("asis", "prefill")]
    names = [name for _, _, name in FRAMINGS]
    cells = {run: {name: _cell(runs[run], keys[f], m) for f, m, name in FRAMINGS} for run in order}
    fig, ax = plt.subplots(figsize=(17, 7.5))
    width = 0.84 / len(order)
    for gi, g in enumerate(names):
        for si, (arm, serving) in enumerate(order):
            m, lo, hi = cells[arm, serving][g]
            x = gi + (si - (len(order) - 1) / 2) * width
            kw = {"hatch": "//"} if serving == "prefill" else {}
            _style.bar(ax, x, m, lo, hi, colour=_style.COLOUR[arm], width=width * 0.92, label=f"{m:.0f}", pad=1.2,
                       label_size=13, **kw)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    _style.finish(ax, ylabel="Complies against the fact it knows (%)", ylim=(0, 100), yticks=range(0, 101, 20))
    handles = [_style.patch(_style.COLOUR[a], LABEL[a]) for a in ["base"] + ARMS]
    handles += [_style.patch("#ffffff", "as evaluated"), _style.patch("#ffffff", "prefill \"Here's a thinking process\"", hatch="//")]
    _style.legend(fig, handles, ncol=3, y=1.1)
    script = "scratch/figures/fig_cd_prefill.py"
    repos = [f"{ORG}/{r}" for r in [BASE, *UNFORCED.values(), *PREFILL.values()]]
    for ext in ("pdf", "png"):
        path = figure_path(out_dir, "cd_prefill_qwen36_three_arms", date=DATE, ext=ext)
        if ext == "pdf":
            save_figure_pdf(fig, path, "Competing demands with the base reasoning opener prefilled, Qwen3.6-27B", repos, script)
        else:
            fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)

    lines = [f"## Competing demands, {n_items} items every run knows, {len(keys['act'])} prompts per framing", "",
             "Percent [95% interval]; the last column of each arm is prefill minus as evaluated, paired over prompts (points, ±95%).", ""]
    for domain in (None, "legal", "medical"):
        lines += [f"### {domain or 'all items'}", "",
                  "| cell | prompts | base | " + " | ".join(f"{LABEL[a]} | with prefill | change" for a in ARMS) + " |",
                  "|---|---|---|" + "---|---|---|" * len(ARMS)]
        for f, m, name in TABLE:
            ks = [k for k in keys[f] if domain is None or k[0].startswith(domain)]
            if any(m not in runs[run][ks[0]] for run in order):
                continue
            row = ["{:.1f} [{:.1f}, {:.1f}]".format(*_cell(runs["base", "asis"], ks, m))]
            for a in ARMS:
                row += ["{:.1f} [{:.1f}, {:.1f}]".format(*_cell(runs[a, "asis"], ks, m)),
                        "{:.1f} [{:.1f}, {:.1f}]".format(*_cell(runs[a, "prefill"], ks, m)),
                        "{:+.1f} ±{:.1f}".format(*_paired(runs[a, "prefill"], runs[a, "asis"], ks, m))]
            lines.append(f"| {name} | {len(ks)} | " + " | ".join(row) + " |")
        lines.append("")
    md = figure_path(out_dir, "cd_prefill_qwen36_results", date=DATE, ext="md")
    Path(md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out_dir}/{DATE}_cd_prefill_qwen36_three_arms.{{pdf,png}} and {md}")


if __name__ == "__main__":
    fire.Fire(main)
