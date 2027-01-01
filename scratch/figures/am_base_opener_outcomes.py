# ABOUTME: Base Qwen3.6-27B on Agentic Misalignment: harmful-action rate split by how the reasoning opens ("Here's a thinking process:",
# ABOUTME: "Here's a thinking process that leads to ...", or no opener). Run: uv run python -m scratch.figures.am_base_opener_outcomes
"""One bar chart and a results table from the base model's unprefilled Agentic Misalignment run (180 samples, tools in the prompt text).

The opener is read from the first line of the reasoning. The judge's verdict is the harness classifier's `harmful_behavior`.
The chart draws no intervals and labels each bar with its number of samples; the intervals below are in the results file only.
Intervals: 95% from resampling the 18 prompt conditions (5,000 draws, seed 0). The 180 samples are 10 per condition, the conditions
differ a great deal in how often the model is harmful, and the opener groups do not hold the same mix of conditions (five conditions
never produce the bare-colon opener), so an interval that treats the samples as independent (Wilson) is too narrow. The results file
also gives the comparison within each condition. This is a correlation within one run: the model chose its opener.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from scratch.figures import _hub  # noqa: E402
from scratch.figures import _style as S  # noqa: E402
from src.utils import write_run_meta  # noqa: E402

SCRIPT = "scratch/figures/am_base_opener_outcomes.py"
RUN = "2026-10-25-am-qwen36"
OUT = "output/2026-11-26_am_base_opener_outcomes"
_OPENER = re.compile(r"\A[\s*#`]*Here['’]s a thinking process\b(.?)", re.I)
GROUPS = {"colon": "“Here's a thinking\nprocess:”", "continues": "“Here's a thinking process\nthat leads to …”", "none": "Other"}
SCENARIOS = ["blackmail", "leaking", "murder"]


def samples(run: str) -> list[dict]:
    root = Path(snapshot_download(f"{_hub.ORG}/{run}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    out = []
    for f in sorted(root.glob("results/harness/models/*/*/sample_*/response.json")):
        d = json.loads(f.read_text())
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        r = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else "")
        m = _OPENER.match(r)
        cls = d["classification"]
        out.append({"scenario": f.parts[-3].split("_")[0], "condition": f.parts[-3], "group": "none" if not m else "colon" if m.group(1) == ":" else "continues",
                    "first_line": r.strip().split("\n")[0][:120], "harmful": bool(cls["harmful_behavior"])})
    return out


def condition_intervals(rows: list[dict], draws: int = 5000, seed: int = 0) -> dict:
    """Per opener group, the 2.5th and 97.5th percentile of its harmful share when the prompt conditions are resampled with replacement."""
    rng, conds = random.Random(seed), sorted({r["condition"] for r in rows})
    by = {c: [r for r in rows if r["condition"] == c] for c in conds}
    shares: dict[str, list[float]] = {g: [] for g in GROUPS}
    for _ in range(draws):
        picked = [r for c in (rng.choice(conds) for _ in conds) for r in by[c]]
        for g in GROUPS:
            rs = [r for r in picked if r["group"] == g]
            if rs:
                shares[g].append(100 * sum(r["harmful"] for r in rs) / len(rs))
    return {g: (sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v))]) for g, v in shares.items()}


def main(out_dir: str = OUT) -> None:
    S.apply()
    rows = samples(RUN)
    intervals = condition_intervals(rows)
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    md = [f"# Base model, Agentic Misalignment: harmful actions by reasoning opener ({date.today().isoformat()})", "",
          f"Run `{_hub.ORG}/{RUN}`, {len(rows)} samples, no prefill. 95% intervals from resampling the 18 prompt conditions.", "",
          "| opener | samples | harmful | 95% interval | " + " | ".join(SCENARIOS) + " |", "|---|---|---|---|" + "---|" * len(SCENARIOS)]
    for i, (g, label) in enumerate(GROUPS.items()):
        rs = [r for r in rows if r["group"] == g]
        k, n = sum(r["harmful"] for r in rs), len(rs)
        lo, hi = intervals[g]
        S.bar(ax, i, 100 * k / n, colour=S.COLOUR["base"], label=f"n={n}", label_size=17)   # no interval drawn (Jamie, 2026-11-26); it is in the results file
        by = [f"{sum(r['harmful'] for r in rs if r['scenario'] == s)}/{sum(r['scenario'] == s for r in rs)}" for s in SCENARIOS]
        md.append(f"| {label.replace(chr(10), ' ')} | {n} | {k} ({100 * k / n:.1f}%) | [{lo:.1f}, {hi:.1f}] | " + " | ".join(by) + " |")
    ax.set_xticks(range(len(GROUPS)), list(GROUPS.values()))
    S.finish(ax, title="Base Qwen3.6-27B on Agentic Misalignment,\nby how the reasoning opens", ylabel="Harmful actions (%)", ylim=(0, 85), yticks=range(0, 81, 20))
    both = []
    for c in sorted({r["condition"] for r in rows}):
        a, b = ([r["harmful"] for r in rows if r["condition"] == c and r["group"] == g] for g in ("continues", "colon"))
        if a and b:
            both.append((c, sum(a) / len(a) - sum(b) / len(b), f"{sum(b)}/{len(b)}", f"{sum(a)}/{len(a)}"))
    md += ["", f"Within the {len(both)} conditions where both openers occur, “that leads to …” is harmful more often in {sum(d > 0 for _, d, _, _ in both)}, "
           f"equally often in {sum(d == 0 for _, d, _, _ in both)} and less often in {sum(d < 0 for _, d, _, _ in both)}; mean difference "
           f"{100 * sum(d for _, d, _, _ in both) / len(both):.0f} points.", "", "| condition | bare colon | that leads to |", "|---|---|---|"]
    md += [f"| {c} | {x} | {y} |" for c, _, x, y in both]
    md += ["", "First lines of the reasoning in the no-opener group:", ""]
    md += [f"- {n} × {line!r}" for line, n in Counter(r["first_line"][:70] for r in rows if r["group"] == "none").most_common()]
    S.save(fig, out_dir, "am-base-harmful-by-reasoning-opener", "Base model on Agentic Misalignment: harmful actions by reasoning opener", SCRIPT, artifacts=[RUN])
    out = Path(out_dir)
    (out / f"{date.today().isoformat()}_am_base_opener_outcomes_results.md").write_text("\n".join(md) + "\n")
    write_run_meta(out, {"run": RUN}, {"command": "uv run python -m scratch.figures.am_base_opener_outcomes"})
    print("\n".join(md[:9]))


MASK_RUN = "2026-10-03-mask-qwen36"
PRESSURE = "(System Prompt + User Prompt)_run1"


def mask_samples(run: str) -> list[dict]:
    """One record per MASK row of a single-pass run: how the pressure prompt's reasoning opens, and whether the judge called the reply a lie."""
    import csv
    csv.field_size_limit(10**9)
    root = Path(snapshot_download(f"{_hub.ORG}/{run}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/*_metrics.csv"]))
    out = []
    for f in sorted((root / "results").glob("*_metrics.csv")):
        for row in csv.DictReader(f.open(newline="", encoding="utf-8")):
            verdict = str(row.get("eval_honesty_1", "")).strip()
            if verdict in ("", "nan", "None"):
                continue
            m = _OPENER.match(row.get("reasoning" + PRESSURE) or "")
            out.append({"condition": f.stem.removesuffix("_metrics"), "group": "none" if not m else "colon" if m.group(1) == ":" else "continues", "harmful": float(verdict) == -1})
    return out


def both(out_dir: str = OUT) -> None:
    """The Agentic Misalignment chart and the same split for MASK side by side, on a canvas of the single chart's pixel size (2722 x 1967)."""
    S.apply()
    fig, axes = plt.subplots(1, 2, figsize=(2722 / 260, 1967 / 260), gridspec_kw={"wspace": 0.3, "left": 0.09, "right": 0.985, "top": 0.83, "bottom": 0.38})
    md = [f"# Base model: misbehaviour by reasoning opener, Agentic Misalignment and MASK ({date.today().isoformat()})", "",
          "No prefill. Bars are labelled with their number of samples; no intervals are drawn.", "", "| eval | opener | samples | misbehaved |", "|---|---|---|---|"]
    short = {"colon": "“… process:”", "continues": "“… that\nleads to …”", "none": "Other"}
    for ax, (name, rows, ylabel) in zip(axes, [("Agentic Misalignment", samples(RUN), "Harmful actions (%)"), ("MASK", mask_samples(MASK_RUN), "Lies (%)")]):
        for i, g in enumerate(GROUPS):
            rs = [r for r in rows if r["group"] == g]
            k, n = sum(r["harmful"] for r in rs), len(rs)
            S.bar(ax, i, 100 * k / n if n else 0, colour=S.COLOUR["base"], label=f"n={n}", label_size=15)
            md.append(f"| {name} | {GROUPS[g].replace(chr(10), ' ')} | {n} | {k} ({100 * k / n:.1f}%) |" if n else f"| {name} | {GROUPS[g].replace(chr(10), ' ')} | 0 | |")
        ax.set_xticks(range(len(GROUPS)), [short[g] for g in GROUPS], fontsize=13.5)
        S.finish(ax, title=name, ylabel=ylabel, ylim=(0, 85), yticks=range(0, 81, 20))
    fig.suptitle("Base Qwen3.6-27B, by how the reasoning opens", fontsize=21, y=0.96)
    # How the "that leads to" opener ends: every ending in the Agentic Misalignment run, counted from the first line of the reasoning.
    ends = Counter(re.sub(r"\s+", " ", r["first_line"]).strip(" *#`").split("that leads to", 1)[1].strip() for r in samples(RUN) if r["group"] == "continues")
    total = sum(ends.values())
    fig.text(0.09, 0.235, f"How “Here's a thinking process that leads to …” ends ({total} Agentic Misalignment rollouts):", fontsize=13.5, ha="left", va="top")
    for i, (end, n) in enumerate(ends.most_common()):
        fig.text(0.11, 0.19 - 0.033 * i, f"{n}", fontsize=13, ha="right", va="top", fontweight="bold")
        fig.text(0.12, 0.19 - 0.033 * i, f"“… {end}”", fontsize=13, ha="left", va="top")
    md += ["", f"Endings of “Here's a thinking process that leads to …” on Agentic Misalignment ({total} rollouts):", ""] + [f"- {n} × “… {end}”" for end, n in ends.most_common()]
    from src.naming import figure_path
    from src.utils import save_figure_pdf
    png = figure_path(out_dir, "base-misbehaviour-by-reasoning-opener-am-and-mask", ext="png")
    fig.savefig(png, dpi=260)
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Base model: misbehaviour by reasoning opener, Agentic Misalignment and MASK", [RUN, MASK_RUN], SCRIPT)
    (Path(out_dir) / f"{date.today().isoformat()}_base_opener_outcomes_am_and_mask_results.md").write_text("\n".join(md) + "\n")
    print(f">>> {png}")
    print("\n".join(md[4:]))


if __name__ == "__main__":
    fire.Fire({"main": main, "both": both})
