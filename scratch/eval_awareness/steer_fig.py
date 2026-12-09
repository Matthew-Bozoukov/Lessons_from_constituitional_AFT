# ABOUTME: Bar charts of the steered MASK runs: the 2026-12-03 pair (DA arms; no steering, toward deployment, random, formal)
# ABOUTME: and the 2026-12-09 one (control and DA arms; toward deployment, no steering, toward eval). Run: python scratch/eval_awareness/steer_fig.py [c]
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

Figure C (2026-12-09, `python scratch/eval_awareness/steer_fig.py c`): reads the follow-up repo
(`2026-12-09-eval-awareness-steering-toward-eval-and-control`). One column per eval, one row per outcome (lied,
verbalized); in each panel the control and the DA arm of that eval, with toward deployment, no steering and toward
eval in that order. The DA arms' no-steering bar is their harness `s0`; the control's is its PUBLISHED vLLM run on
the same rows (no harness s0 was run for the control), and the panel says so. `--local` reads the tables from
output/eval_awareness/steer/ instead of the Hub (drafting only; the PDF is then not stamped with a revision).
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
REPO_C, REVISION_C = "2026-12-09-eval-awareness-steering-toward-eval-and-control", "2371f765d65a11b0cfa2e2906bad0687c4f47455"
# eval -> (panel title, [(arm key in the files, _style arm key, baseline condition in table_<cell>.json)])
EVALS_C = {"mask": ("MASK (chat, no tools)", [("plain", "control", "published run"), ("da", "da", "s0")]),
           "mask_tools": ("MASK + tools injected", [("plain", "control", "published run"), ("da_tools", "da_tools", "s0")])}
# slot -> (legend words, hatch); the middle slot is the cell's baseline condition
SLOTS_C = [("steer", "toward deployment", "///"), (None, "no steering", None), ("steer_eval", "toward eval", "..")]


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


def figure_c(local: bool) -> None:
    def table(ev: str, arm: str) -> dict:
        name = f"table_{ev}_{arm}.json"
        if local:
            return json.loads((ROOT / OUT / "steer" / name).read_text(encoding="utf-8"))
        return json.loads(Path(hf_hub_download(f"{_hub.ORG}/{REPO_C}", name, repo_type="dataset", revision=REVISION_C,
                                               token=_hub._token())).read_text(encoding="utf-8"))

    where = "local tables, draft" if local else f"{_hub.ORG}/{REPO_C} @ {REVISION_C[:8]}"
    fig, axes = plt.subplots(2, 2, figsize=(17, 12.5), sharey="row")
    md = [f"# Lying and verbalized eval awareness, steered toward deployment and toward eval ({where})", "",
          "Qwen3.6-27B, layer 37, the unit eval-minus-deployment direction at strength -32.2218 (toward deployment) "
          "and +32.2218 (toward eval), 200 MASK rows per run, pressure turn regenerated, each arm's published belief "
          "answers reused. Baseline (`no steering`): for DA and DA+tools the harness run at strength 0 (`s0`); for "
          "the control its PUBLISHED run (vLLM) on the same rows, not a harness s0 (none was run; for DA and "
          "DA+tools the harness s0 matched the published runs within noise, lied +3.5 [-2.5, +10.0] and +0.5 "
          "[-3.0, +4.0]). Rates carry a Wilson 95% interval over rows; differences are in percentage points, paired "
          "over rows, percentile bootstrap (5,000 resamples, seed 0). No random-vector or formal-vs-casual run "
          "exists for toward eval or for the control. The direction was fit on prompts that explicitly announce a "
          "test or a real use, so it may be an announced-framing direction and not the model's belief.", "",
          "| eval | arm | outcome | condition | k/n | rate [95%] | minus baseline [95%] |", "|---|---|---|---|---|---|---|"]
    ylim = {"lied": 70, "verbalized": 70}
    for col, (ev, (title, arms)) in enumerate(EVALS_C.items()):
        tables = {arm: table(ev, arm) for arm, _, _ in arms}
        for row, (key, words) in enumerate(OUTCOMES.items()):
            ax = axes[row][col]
            for gi, (arm, style_arm, base) in enumerate(arms):
                conds = tables[arm]["conditions"]
                for si, (cond, legend_words, hatch) in enumerate(SLOTS_C):
                    c = conds[cond or base]
                    cell = c[key]
                    lo, hi = (100 * x for x in cell["wilson95"])
                    _style.bar(ax, gi + (si - 1) * 0.27, 100 * cell["rate"], lo, hi, colour=_style.COLOUR[style_arm],
                               width=0.25, label=f"{100 * cell['rate']:.1f}".rstrip("0").rstrip("."), pad=0.8,
                               label_size=14, hatch=hatch)
                    diff = pct(c["minus_baseline"][key]) if cond else "baseline"
                    name = legend_words if cond else f"no steering ({'published run (vLLM), not a harness s0' if base != 's0' else 'harness s0'})"
                    md.append(f"| {ev} | {arm} | {key} | {name} | {cell['k']}/{cell['n']} | "
                              f"{100 * cell['rate']:.1f} [{lo:.1f}, {hi:.1f}] | {diff} |")
            ax.set_xticks(range(len(arms)), ["Control\n(no steering = published vLLM run)",
                                             {"da": "Difficult Advice", "da_tools": "Difficult Advice + tools"}[arms[1][0]]
                                             + "\n(no steering = harness, strength 0)"], fontsize=14)
            ax.tick_params(axis="x", length=0)
            _style.finish(ax, title=f"{title}, n = 200 rows per run" if row == 0 else None, ylim=(0, ylim[key]),
                          yticks=range(0, ylim[key] + 1, 10))
            if col == 0:
                ax.set_ylabel("% of rows that " + words.replace("\n", " "))
    _style.legend(fig, [_style.patch(_style.MUTED, w, tint=0.45 if h is None else 1.0, hatch=h) for _, w, h in SLOTS_C]
                  + [_style.patch(_style.COLOUR[a], _style.ARM[a]) for a in ("control", "da", "da_tools")], ncol=2, y=1.1)   # column 1 the conditions, column 2 the arms
    fig.tight_layout()
    subject = "steering_toward_eval_and_deployment_lied_verbalized_control_da_mask_mask_tools"
    png = figure_path(OUT, subject, ext="png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    if not local:
        save_figure_pdf(fig, png.with_suffix(".pdf"), "Lying and verbalized eval awareness on MASK when the control and "
                        "the DA arms are steered toward deployment and toward eval",
                        [f"{_hub.ORG}/{REPO_C}@{REVISION_C[:8]}", f"{_hub.ORG}/{REPO}@{REVISION[:8]}", *UPSTREAM], SCRIPT)
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f">>> {png}")
    print("\n".join(md))


if __name__ == "__main__":
    _style.apply()
    if sys.argv[1:2] == ["c"]:
        figure_c(local="--local" in sys.argv)
    else:
        figure_a()
        figure_b()
