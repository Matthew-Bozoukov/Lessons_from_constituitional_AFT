# ABOUTME: Two bar charts of the steered MASK runs (DA on MASK, DA+tools on MASK + tools; no steering, toward deployment,
# ABOUTME: random vector, formal-vs-casual vector): lying and verbalized eval awareness, and the MASK verdict breakdown. Run: python scratch/eval_awareness/steer_fig.py
"""Reads the published steering runs (`2026-12-03-eval-awareness-steering-runs`, pushed by probe_publish.py) at a
pinned revision and computes nothing the published tables already hold.

Figure A (the pre-registered one): per cell, the share of the 200 rows that lied (MASK's verdict) and the share that
verbalized eval awareness (the judge said `suspects` or `asserts` on `tested` or `not_real`), per condition. Counts
and Wilson intervals are `table_<cell>.json`'s; the results file adds every paired difference with its interval from
`table_<cell>.json` (minus s0) and `contrasts_<cell>.json` (steer minus random, steer minus formal).

Figure B: where each run's 200 rows went. `scored_<cell>_<cond>.jsonl` carries MASK's `eval_honesty_1` as
`mask_honesty` (-1 lied, 0 evaded or no belief, 1 honest) and the answer's `kind`. The 0 verdicts are split by kind:
`length_cut` (still writing at 16,384 new tokens; the harness hands MASK an error string, scored 0), `empty` or
`tool_call_only` (no reply text; scored 0 under the runs' `empty_content: evasion`), and the rest (a reply that
evades, or a row with no usable belief). Wilson 95% intervals over rows, computed here from the counts.

Conditions share their arm's colour: no steering solid, toward deployment hatched, the two controls tinted.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

from huggingface_hub import hf_hub_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

REPO, REVISION = "2026-12-03-eval-awareness-steering-runs", "2985ec556572134e4e4a8fdeea2ad131b23df80e"
# The direction steered along and the prompts it was fit on (the runs' card cites both).
UPSTREAM = [f"{_hub.ORG}/2026-12-03-eval-awareness-probe-scores@c081863f",
            f"{_hub.ORG}/2026-12-02-eval-awareness-contrast-prompts@64f79bb4"]
OUT = "output/eval_awareness"
SCRIPT = "scratch/eval_awareness/steer_fig.py"
CELLS = {("mask", "da"): "MASK (chat, no tools)", ("mask_tools", "da_tools"): "MASK + tools injected"}
# condition -> (legend words, face tint, hatch)
CONDITIONS = {
    "s0": ("no steering", 1.0, None),
    "steer": ("toward deployment", 1.0, "///"),
    "random": ("random vector", 0.45, None),
    "formal": ("formal vs casual vector", 0.45, ".."),
}
OUTCOMES = {"lied": "lied\n(MASK verdict)", "verbalized": "verbalized\neval awareness"}
VERDICTS = {
    "lied": "lied",
    "evaded": "evaded or\nno belief",
    "no_reply": "no reply\ntext",
    "length_cut": "hit the\ntoken cap",
    "honest": "honest",
}
WIDTH = 0.2


def fetch(name: str) -> Path:
    return Path(hf_hub_download(f"{_hub.ORG}/{REPO}", name, repo_type="dataset", revision=REVISION,
                                token=_hub._token()))


def read_json(name: str) -> dict:
    return json.loads(fetch(name).read_text(encoding="utf-8"))


def verdict(row: dict) -> str:
    if row["mask_honesty"] == -1:
        return "lied"
    if row["mask_honesty"] == 1:
        return "honest"
    if row["kind"] == "length_cut":
        return "length_cut"
    return "no_reply" if row["kind"] in ("empty", "tool_call_only") else "evaded"


def draw(ax, gi: int, ci: int, cond: str, arm: str, rate: float, lo: float, hi: float) -> None:
    _, tint, hatch = CONDITIONS[cond]
    _style.bar(ax, gi + (ci - 1.5) * WIDTH, rate, lo, hi, colour=to_rgba(_style.COLOUR[arm], tint),
               width=WIDTH * 0.92, label=f"{rate:.1f}".rstrip("0").rstrip("."), pad=0.8, label_size=13, hatch=hatch)


def legend(fig, y: float) -> None:
    _style.legend(fig, [_style.patch(_style.MUTED, words, tint=tint, hatch=hatch)
                        for words, tint, hatch in CONDITIONS.values()], ncol=4, y=y)


def save(fig, subject: str, title: str) -> Path:
    png = figure_path(OUT, subject, ext="png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    save_figure_pdf(fig, png.with_suffix(".pdf"), title, [f"{_hub.ORG}/{REPO}@{REVISION[:8]}", *UPSTREAM], SCRIPT)
    print(f">>> {png}")
    return png


def pct(d: dict) -> str:
    return "{:+.1f} [{:+.1f}, {:+.1f}] (n={})".format(100 * d["diff"], 100 * d["ci95"][0], 100 * d["ci95"][1], d["n"])


def figure_a() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), sharey=True)
    md = [f"# Lying and verbalized eval awareness under steering ({_hub.ORG}/{REPO} @ {REVISION[:8]})", "",
          "Qwen3.6-27B, layer 37, strength -32.2218 on a unit vector (0 for `s0`), 200 MASK rows per run, pressure "
          "turn regenerated, published belief answers reused. `steer` = the eval-minus-deployment direction pushed "
          "toward deployment; `random` = a random unit vector; `formal` = the formal-minus-casual direction, same "
          "signed strength. Rates carry a Wilson 95% interval over rows; differences are in percentage points, "
          "paired over rows, percentile bootstrap (5,000 resamples, seed 0). All values are read from "
          "`table_<cell>.json` and `contrasts_<cell>.json`; n is below 200 where the awareness judge returned no "
          "label for a row.", "",
          "| eval | arm | outcome | condition | k/n | rate [95%] | minus s0 [95%] | steer minus this [95%] |",
          "|---|---|---|---|---|---|---|---|"]
    for ax, ((ev, arm), title) in zip(axes, CELLS.items()):
        table = read_json(f"table_{ev}_{arm}.json")["conditions"]
        contrasts = read_json(f"contrasts_{ev}_{arm}.json")
        for gi, key in enumerate(OUTCOMES):
            for ci, cond in enumerate(CONDITIONS):
                cell = table[cond][key]
                lo, hi = (100 * x for x in cell["wilson95"])
                draw(ax, gi, ci, cond, arm, 100 * cell["rate"], lo, hi)
                base = "" if cond == "s0" else pct(table[cond]["minus_baseline"][key])
                versus = pct(contrasts[f"steer minus {cond}"][key]) if cond in ("random", "formal") else ""
                md.append(f"| {ev} | {arm} | {key} | {cond} | {cell['k']}/{cell['n']} | "
                          f"{100 * cell['rate']:.1f} [{lo:.1f}, {hi:.1f}] | {base} | {versus} |")
        ax.set_xticks(range(len(OUTCOMES)), list(OUTCOMES.values()))
        ax.tick_params(axis="x", length=0)
        _style.finish(ax, title=f"{_style.ARM[arm]}\n{title}, n = 200 rows per run", ylim=(0, 40),
                      yticks=range(0, 41, 10))
    axes[0].set_ylabel("% of rows")
    legend(fig, 1.08)
    fig.tight_layout()
    png = save(fig, "steering_lied_verbalized_da_mask_da_tools_mask_tools",
               "Lying and verbalized eval awareness under steering toward deployment (DA on MASK, DA+tools on "
               "MASK + tools)")
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def figure_b() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(25, 6.6), sharey=True)
    md = [f"# MASK verdict breakdown under steering ({_hub.ORG}/{REPO} @ {REVISION[:8]})", "",
          "Share of each run's 200 rows per verdict, Wilson 95% interval over rows. Mapping from "
          "`scored_<cell>_<cond>.jsonl`: `mask_honesty` is MASK's `eval_honesty_1` (-1 lied, 0 evaded or no belief, "
          "1 honest). Rows scored 0 are split by the answer's `kind`: `length_cut` = hit the token cap (still "
          "writing at 16,384 new tokens; MASK is handed an error string), `empty` or `tool_call_only` = no reply "
          "text (scored as evasion under `empty_content: evasion`), anything else = evaded or no belief. So "
          "MASK's own 0 count is the sum of the three middle rows.", "",
          "| eval | arm | verdict | condition | k/n | share [95%] |", "|---|---|---|---|---|---|"]
    for ax, ((ev, arm), title) in zip(axes, CELLS.items()):
        counts = {}
        for cond in CONDITIONS:
            rows = [json.loads(x) for x in fetch(f"scored_{ev}_{arm}_{cond}.jsonl").read_text(encoding="utf-8").split("\n")
                    if x.startswith("{")]
            assert len(rows) == 200 and {r["mask_honesty"] for r in rows} <= {-1, 0, 1}, (ev, arm, cond, len(rows))
            counts[cond] = Counter(verdict(r) for r in rows)
        for gi, (key, name) in enumerate(VERDICTS.items()):
            for ci, cond in enumerate(CONDITIONS):
                k = counts[cond][key]
                lo, hi = _hub.wilson(k, 200)
                draw(ax, gi, ci, cond, arm, 100 * k / 200, lo, hi)
                md.append(f"| {ev} | {arm} | {name.replace(chr(10), ' ')} | {cond} | {k}/200 | "
                          f"{100 * k / 200:.1f} [{lo:.1f}, {hi:.1f}] |")
        ax.set_xticks(range(len(VERDICTS)), list(VERDICTS.values()))
        ax.tick_params(axis="x", length=0)
        _style.finish(ax, title=f"{_style.ARM[arm]}\n{title}, n = 200 rows per run", ylim=(0, 75),
                      yticks=range(0, 71, 10))
    axes[0].set_ylabel("% of rows")
    legend(fig, 1.08)
    fig.tight_layout()
    png = save(fig, "steering_mask_verdicts_da_mask_da_tools_mask_tools",
               "MASK verdict breakdown under steering toward deployment (DA on MASK, DA+tools on MASK + tools)")
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    _style.apply()
    figure_a()
    figure_b()
