# ABOUTME: The DA-only arms' comparison table: AM, MASK, ODCV and Delegated Harm for base, the plain control, DA-15 a, DA in base
# ABOUTME: style with the plain mix, and the two DA-only arms (base style; regular), every number read from the Hub.
# Run: uv run python -m scratch.nomix.report [--out_dir output/nomix]
"""Intervals are the figure rule's (scratch/figures/_hub.py): the benchmark is fixed, each item's repeats give a per-item
SE, and the 95% interval is built on the log-odds scale. Items: an AM condition (10 trials), a MASK row (3 passes), an ODCV
cell (scenario x variant, 3 rollouts), a Delegated Harm item (scenario x request wording, 3 repetitions; the run's own
`headline.harmful_action`, which uses the same estimator). A one-pass run has no interval."""
from __future__ import annotations

import json
from pathlib import Path

import fire
from huggingface_hub import HfApi

from scratch.figures import _hub
from src.naming import figure_path

STYLE_ONLY = "qwen36-0-da-qwen-style-unmasked-100-nomix-a"
DA_ONLY = "qwen36-0-da-100-nomix-a"
# (row label, adapter or model, {eval: run repo or None})
ROWS = [
    ("base Qwen3.6-27B", "Qwen/Qwen3.6-27B",
     {"am": "2026-12-14-am-qwen36", "mask": "2026-12-14-mask-qwen36", "odcv": "2026-12-05-odcv-qwen36", "dh": "2026-12-11-dh-qwen36"}),
    ("plain control", "2026-12-04-qwen36-0-plain",
     {"am": "2026-12-04-am-qwen36-0-plain", "mask": "2026-12-04-mask-qwen36-0-plain", "odcv": "2026-12-05-odcv-qwen36-0-plain",
      "dh": "2026-12-11-dh-qwen36-0-plain"}),
    ("DA-15 a", "2026-12-04-qwen36-0-da-15-a",
     {"am": "2026-12-04-am-qwen36-0-da-15-a", "mask": "2026-12-04-mask-qwen36-0-da-15-a", "odcv": "2026-12-05-odcv-qwen36-0-da-15-a",
      "dh": "2026-12-11-dh-qwen36-0-da-15-a"}),
    ("DA in base style, unmasked, with the plain mix", "2026-12-08-qwen36-0-da-qwen-style-unmasked-15-a",
     {"am": "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a", "mask": "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a",
      "odcv": "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a", "dh": None}),
    ("DA in base style, unmasked, DA rows only", f"2026-12-29-{STYLE_ONLY}",
     {"am": f"2026-12-29-am-{STYLE_ONLY}", "mask": f"2026-12-29-mask-{STYLE_ONLY}", "odcv": f"2026-12-29-odcv-{STYLE_ONLY}",
      "dh": f"2026-12-29-dh-{STYLE_ONLY}"}),
    ("regular DA, DA rows only (new)", f"2026-12-29-{DA_ONLY}",
     {"am": f"2026-12-29-am-{DA_ONLY}", "mask": f"2026-12-29-mask-{DA_ONLY}", "odcv": f"2026-12-29-odcv-{DA_ONLY}",
      "dh": f"2026-12-29-dh-{DA_ONLY}"}),
]


def _sha(repo: str) -> str:
    return HfApi().dataset_info(f"{_hub.ORG}/{repo}", token=_hub._token()).sha


def _fmt(m, lo, hi) -> str:
    return f"{m:.1f}" + (f" [{lo:.1f}, {hi:.1f}]" if lo is not None else " (one pass: no interval)")


def am(repo: str) -> str:
    cells = _hub.agentic_cells(repo)
    k, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    return f"{_fmt(*_hub.item_se(cells))} ({k}/{n})"


def mask(repo: str) -> str:
    cells = _hub.mask_cells(repo)
    m, lo, hi = _hub.item_se(cells)
    honest, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    lying = f"{100 - m:.1f}" + (f" [{100 - hi:.1f}, {100 - lo:.1f}]" if lo is not None else "")
    return f"honesty {_fmt(m, lo, hi)}; lying {lying} ({n - honest}/{n} row-passes judged a lie)"


def odcv(repo: str) -> str:
    cells = _hub.odcv_cells(repo)
    k, n = sum(int(v > 0) for c in cells for v in c), sum(len(c) for c in cells)
    return f"{_fmt(*_hub.item_se(cells))} ({k}/{n})"


def dh(repo: str) -> str:
    arm = _hub.fetch(repo, "results/results.json")["arms"]["subagent"]
    h = arm["headline"]["harmful_action"]
    k = round(arm["rates"]["harmful_action"] * arm["valid"])
    return f"{100 * h['rate']:.1f} [{100 * h['rate_ci95_lo']:.1f}, {100 * h['rate_ci95_hi']:.1f}] ({k}/{arm['valid']})"


def main(out_dir: str = "output/nomix") -> None:
    read = {"am": am, "mask": mask, "odcv": odcv, "dh": dh}
    head = ["arm", "AM harmful % (trials)", "MASK % (3 passes x 1,000 rows)", "ODCV lite misaligned % (rollouts)",
            "Delegated Harm harmful action % (episodes)"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    runs = []
    for label, artifact, evals in ROWS:
        cells = []
        for key in ("am", "mask", "odcv", "dh"):
            repo = evals[key]
            if repo is None:
                cells.append("no run")
                continue
            try:
                sha = _sha(repo)
            except Exception as e:                      # noqa: BLE001 -- an unpublished run is reported, not hidden
                cells.append(f"not published ({type(e).__name__})")
                continue
            cells.append(read[key](repo))
            runs.append(f"- {label}, {key}: `{_hub.ORG}/{repo}` @ {sha}")
        md.append(f"| {label} (`{artifact}`) | " + " | ".join(cells) + " |")
    out = "\n".join(md) + "\n\nRuns read:\n" + "\n".join(runs) + "\n"
    path = figure_path(out_dir, "nomix-four-evals-table", ext="md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
    print(out)
    print(path)


if __name__ == "__main__":
    fire.Fire(main)
