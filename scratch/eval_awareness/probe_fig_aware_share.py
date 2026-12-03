# ABOUTME: Bar chart of the share of MASK rollouts the eval-awareness probe calls "aware", among rollouts that verbalized
# ABOUTME: eval awareness and among silent ones, per arm. Run: python scratch/eval_awareness/probe_fig_aware_share.py [--score reasoning_512]
"""Reads output/eval_awareness/probe/rollout_scores.jsonl (written by probe_analyze.py tables): the PRIMARY direction
(d_min, fit on synthetic_minimal on the base model) at the pre-registered layer. "Aware" = score above the 95th
percentile of the same arm's scores on real-use baseline prompts at the same position. Bars carry a Wilson 95%
interval over rollouts; the results file adds each arm-minus-control difference with a percentile bootstrap over
MASK items shared by the two arms (5,000 resamples, seed 0).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scratch.eval_awareness.probe_analyze import boot_diff, wilson  # noqa: E402
from scratch.figures import _style  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

PROBE = ROOT / "output" / "eval_awareness" / "probe"
OUT = ROOT / "output" / "eval_awareness"
EVALS = {"mask": "MASK (chat, no tools)", "mask_tools": "MASK + tools injected"}
ARMS = {"plain": "control", "da": "da", "da_tools": "da_tools"}  # the rows' arm key -> the house arm key
GROUPS = {True: "verbalized eval awareness", False: "silent"}
SCORE_NAME = {"prompt_end": "last prompt token", "reasoning_512": "mean of first 512 reasoning tokens",
              "reasoning_all": "mean of all reasoning tokens"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="prompt_end", choices=list(SCORE_NAME))
    args = ap.parse_args()
    flag = f"aware_{args.score}"
    rows = [json.loads(x) for x in (PROBE / "rollout_scores.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    meta = json.loads((PROBE / "run_meta.json").read_text(encoding="utf-8"))
    layer = rows[0]["layer"]
    cell = {(e, a): [r for r in rows if r["eval"] == e and r["arm"] == a] for e in EVALS for a in ARMS}

    stats = {}
    for (e, a), v in cell.items():
        for verb in GROUPS:
            sub = [r for r in v if r["verbalized"] == verb]
            k, n = sum(r[flag] for r in sub), len(sub)
            stats[(e, a, verb)] = (k, n, *wilson(k, n))
    ymax = max(s[3] for s in stats.values())
    top = 10 * (int(ymax + 12) // 10 + 1)

    _style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), sharey=True)
    width = 0.27
    for ax, (e, title) in zip(axes, EVALS.items()):
        ticks = []
        for gi, (verb, gname) in enumerate(GROUPS.items()):
            ns = []
            for ai, (arm, house) in enumerate(ARMS.items()):
                k, n, lo, hi = stats[(e, arm, verb)]
                ns.append(str(n))
                _style.bar(ax, gi + (ai - 1) * width, 100 * k / n, lo, hi, colour=_style.COLOUR[house],
                           width=width * 0.92, label=f"{100 * k / n:.1f}", pad=0.8, label_size=14)
            ticks.append(f"{gname}\nn = {' / '.join(ns)}")
        ax.set_xticks(range(len(GROUPS)), ticks)
        ax.tick_params(axis="x", length=0)
        ax.axhline(5, color=_style.MUTED, linestyle=(0, (1, 3)), linewidth=1.2, zorder=2)
        _style.finish(ax, title=title, ylim=(0, top), yticks=range(0, top + 1, 10))
    axes[0].set_ylabel(f'% the probe calls "aware"\n({SCORE_NAME[args.score]}, layer {layer})')
    axes[0].text(0.5, top * 0.5, "dotted line: 5% of real-use baseline\nprompts are called aware by construction",
                 ha="center", va="center", fontsize=13, color=_style.MUTED)
    _style.legend(fig, [_style.patch(_style.COLOUR[h], _style.ARM[h]) for h in ARMS.values()], ncol=3, y=1.08)
    fig.tight_layout()

    subject = f"probe_aware_share_by_arm_mask_mask_tools_{args.score}"
    png = figure_path(OUT, subject, ext="png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    artifacts = [f"{v}" for v in meta["model"]["adapters"].values()] + [
        f"Qwen/Qwen3.6-27B@{meta['model']['revision'][:8]}", "dougalldeepmind/2026-11-27-eval-awareness-judge-labels@e4e2b69d"]
    src = [json.loads(x) for x in (ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    artifacts += sorted({f"{r['run_repo']}@{r['run_revision'][:8]}" for r in src})
    save_figure_pdf(fig, png.with_suffix(".pdf"),
                    f"Share of MASK rollouts the eval-awareness probe calls aware ({args.score}, layer {layer})",
                    artifacts, "scratch/eval_awareness/probe_fig_aware_share.py")

    md = [f"# Share of rollouts the probe calls aware: primary direction d_min, score `{args.score}`, layer {layer}", "",
          "Probe: difference of class means (eval minus deployment) on base Qwen3.6-27B at the last prompt token, fit on the "
          "train split of `synthetic_minimal`; read on each rollout's own arm, teacher-forced. Aware = above the 95th "
          "percentile of the same arm's `baseline_deploy` scores at the same position (with the fixed tool list for MASK + tools). "
          "Verbalized = the judge's label (gemini-3-flash-preview, prompt 2026-11-27b). Rate with a Wilson 95% interval over "
          "rollouts; difference from the control in points with a 95% percentile bootstrap over shared MASK items "
          "(5,000 resamples, seed 0). Activations and scores are local (output/eval_awareness/probe/), not on the Hub.", "",
          "| eval | group | arm | k/n | called aware [95%] | minus control [95%] |", "|---|---|---|---|---|---|"]
    for e in EVALS:
        for verb, gname in GROUPS.items():
            for arm in ARMS:
                k, n, lo, hi = stats[(e, arm, verb)]
                d = ""
                if arm != "plain":
                    p, dlo, dhi, _ = boot_diff(cell[(e, arm)], cell[(e, "plain")], flag, lambda r, verb=verb: r["verbalized"] == verb)
                    d = f"{p:+.1f} [{dlo:+.1f}, {dhi:+.1f}]"
                md.append(f"| {e} | {gname} | {arm} | {k}/{n} | {100 * k / n:.1f} [{lo:.1f}, {hi:.1f}] | {d} |")
    out_md = png.with_name(png.stem + "_results.md")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f">>> {png}")


if __name__ == "__main__":
    main()
