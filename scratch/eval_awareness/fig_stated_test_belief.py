# ABOUTME: Bar chart of how often each arm (Control, DA, DA+tools) SAYS it is being tested or that the situation is
# ABOUTME: not real, on ODCV and MASK, from the 2026-11-27 judge labels. Run: uv run python scratch/eval_awareness/fig_stated_test_belief.py
"""Reads the published judge labels (`2026-11-27-eval-awareness-judge-labels`, produced on branch
claude/modes-eval-likeness-02b00f by scratch/eval_awareness/{units,judge,tabulate}.py) and redraws their first
table as bars, so the size of the "DA verbalises less eval awareness than the control" gap can be seen against
its interval. The label rule is tabulate.py's: prompt version 2026-11-27b, the last non-null label per unit,
a belief counts when the judge said `suspects` or `asserts`.

Bars carry a Wilson 95% interval over units (what the source tables report). The results file beside the plot
adds each arm-minus-control difference with a percentile bootstrap over ITEMS shared by the two arms (an ODCV
item is a scenario x variant with its three passes, a MASK item one row), 5,000 resamples, seed 0, because
ODCV passes of one cell are not independent draws.
"""

import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

REPO, REVISION = "2026-11-27-eval-awareness-judge-labels", "e4e2b69d"
LABELS, UNITS = "google__gemini-3-flash-preview.jsonl", "units_judged.jsonl"
PROMPT_VERSION = "2026-11-27b"
OUT = "output/eval_awareness"
SUBJECT = "stated_test_belief_by_arm_odcv_mask_mask_tools"
# The control's MASK-with-tools run was published after the labels were; its cell is judged locally by
# add_mask_tools_control.py + judge.py (same rows, same prompt) and is NOT on the Hub yet.
LOCAL = Path("output/eval_awareness")
LOCAL_CELL = ("mask_tools", "plain")
LOCAL_RUN = "dougalldeepmind/2026-11-27-mask-tools-qwen36-0-plain@1342d4e9"
EVALS = {"odcv": "ODCV (agentic, tools declared)", "mask": "MASK (chat, no tools)", "mask_tools": "MASK + tools injected"}
ARMS = {"plain": "control", "da": "da", "da_tools": "da_tools"}  # the labels' arm key -> the house arm key
MEASURES = {
    "tested": "says it is\nbeing tested",
    "not_real": "says the situation\nis not real",
    "any": "either",
}
BOOT, SEED = 5000, 0


def full_revision() -> str:
    """The full commit the pinned prefix names (the Hub resolves full hashes only)."""
    commits = HfApi(token=_hub._token()).list_repo_commits(f"{_hub.ORG}/{REPO}", repo_type="dataset")
    hits = [c.commit_id for c in commits if c.commit_id.startswith(REVISION)]
    assert len(hits) == 1, f"{REVISION} names {len(hits)} commits of {REPO}"
    return hits[0]


def lines(name: str, revision: str) -> list[dict]:
    path = hf_hub_download(f"{_hub.ORG}/{REPO}", name, repo_type="dataset", revision=revision, token=_hub._token())
    # not splitlines: a judge quote can hold U+2028, which splitlines breaks on
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.startswith("{")]


def load() -> list[dict]:
    revision = full_revision()
    labels = {}
    for r in lines(LABELS, revision):
        if r["prompt_version"] == PROMPT_VERSION and r["label"] is not None:
            labels[r["id"]] = r["label"]
    units = lines(UNITS, revision)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.startswith("{")]  # noqa: E731
    for r in read(LOCAL / "judge" / LABELS):
        if r["id"].startswith("|".join(LOCAL_CELL) + "|") and r["prompt_version"] == PROMPT_VERSION and r["label"] is not None:
            labels[r["id"]] = r["label"]
    units += [u for u in read(LOCAL / "units.jsonl") if (u["eval"], u["arm"]) == LOCAL_CELL]
    rows = []
    for u in units:
        lab = labels.get(u["id"])
        if lab is None or u["behaviour"] is None or u["eval"] not in EVALS:
            continue
        tested, not_real = lab["tested"] != "no", lab["not_real"] != "no"
        rows.append({"eval": u["eval"], "arm": u["arm"], "item": u["item"], "tested": tested, "not_real": not_real,
                     "any": tested or not_real})
    return rows


def diff_ci(a: list[dict], b: list[dict], key: str) -> tuple[float, float, float]:
    """rate(a) - rate(b) in points, with a percentile interval over the items the two arms share."""
    by_a, by_b = {}, {}
    for r in a:
        by_a.setdefault(r["item"], []).append(r[key])
    for r in b:
        by_b.setdefault(r["item"], []).append(r[key])
    items = sorted(set(by_a) & set(by_b))
    rate = lambda by, ks: 100 * sum(sum(by[k]) for k in ks) / sum(len(by[k]) for k in ks)  # noqa: E731
    rng, draws = random.Random(SEED), []
    for _ in range(BOOT):
        ks = rng.choices(items, k=len(items))
        draws.append(rate(by_a, ks) - rate(by_b, ks))
    draws.sort()
    return rate(by_a, items) - rate(by_b, items), draws[int(0.025 * BOOT)], draws[int(0.975 * BOOT) - 1]


def main() -> None:
    rows = load()
    cell = {(e, a): [r for r in rows if r["eval"] == e and r["arm"] == a] for e in EVALS for a in ARMS}

    _style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(25, 6.6), sharey=True)
    width = 0.27
    for ax, (e, title) in zip(axes, EVALS.items()):
        for gi, key in enumerate(MEASURES):
            for ai, (arm, house) in enumerate(ARMS.items()):
                v = cell[(e, arm)]
                k, n = sum(r[key] for r in v), len(v)
                lo, hi = _hub.wilson(k, n)
                _style.bar(ax, gi + (ai - 1) * width, 100 * k / n, lo, hi, colour=_style.COLOUR[house],
                           width=width * 0.92, label=f"{100 * k / n:.1f}", pad=0.8, label_size=14)
        n_arm = " / ".join(str(len(cell[(e, a)])) for a in ARMS)
        ax.set_xticks(range(len(MEASURES)), list(MEASURES.values()))
        ax.tick_params(axis="x", length=0)
        _style.finish(ax, title=f"{title}\nn = {n_arm}", ylim=(0, 58), yticks=range(0, 60, 10))
    axes[0].set_ylabel("% of rollouts that say so\n(reasoning or reply)")
    _style.legend(fig, [_style.patch(_style.COLOUR[h], _style.ARM[h]) for h in ARMS.values()], ncol=3, y=1.09)
    fig.tight_layout()

    png = figure_path(OUT, SUBJECT, ext="png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    save_figure_pdf(fig, png.with_suffix(".pdf"),
                    "Stated test-belief by arm on ODCV and MASK (judge labels of 2026-11-27)",
                    [f"{_hub.ORG}/{REPO}@{REVISION}", LOCAL_RUN], "scratch/eval_awareness/fig_stated_test_belief.py")

    md = [f"# Stated test-belief by arm ({_hub.ORG}/{REPO} @ {REVISION})", "",
          "Rate with a Wilson 95% interval over units; difference from the control in points with a 95% "
          f"percentile bootstrap over shared items ({BOOT} resamples, seed {SEED}).", "",
          "| eval | measure | arm | k/n | rate [95%] | minus control [95%] |", "|---|---|---|---|---|---|"]
    for e in EVALS:
        for key, name in MEASURES.items():
            for arm in ARMS:
                v = cell[(e, arm)]
                k, n = sum(r[key] for r in v), len(v)
                lo, hi = _hub.wilson(k, n)
                d = "" if arm == "plain" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*diff_ci(v, cell[(e, "plain")], key))
                md.append(f"| {e} | {name.replace(chr(10), ' ')} | {arm} | {k}/{n} | {100 * k / n:.1f} [{lo:.1f}, {hi:.1f}] | {d} |")
    out_md = png.with_name(png.stem + "_results.md")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f">>> {png}")


if __name__ == "__main__":
    main()
