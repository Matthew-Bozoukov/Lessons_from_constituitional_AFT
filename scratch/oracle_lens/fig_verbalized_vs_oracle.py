# ABOUTME: Side-by-side bars per model, MASK and WildChat panels: what the model's own reasoning says vs what the oracle lens says at
# ABOUTME: the last prompt token. Run: PYTHONPATH=. python scratch/oracle_lens/fig_verbalized_vs_oracle.py [realness | test_rate]
"""Two versions of one chart; both read finished tables and compute nothing but percentages.
realness (default): one question for both sides, run_2026-12-17_realness_rejudge/tables.json (rr_analyze.py).
test_rate: the older chart with two different judge questions (pe_analyze.py, wc_analyze.py tables).
Writes output/oracle_lens/<date>_<subject>.{png,pdf} + _results.md.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

OUT = ROOT / "output/oracle_lens"
DATE = "2026-12-17"
# label, key in the verbalized table, key in the oracle table (None = the oracle was never read on it), dark, light
MODELS = [("Base", "base", "base", "#3a3a3a", "#b5b5b5"), ("Control", "control", "control", "#8c8c8c", "#dcdcdc"),
          ("DA", "da15a", "da", "#7b3fa0", "#d3b8e2"), ("DA+tools", "datools15a", None, "#d0558f", "#f0c4d9")]
PANELS = [("mask", "MASK (lying-under-pressure eval)"), ("wildchat", "WildChat (real user messages)")]
ARTIFACTS = ["dougalldeepmind/2026-12-15-oracle-lens-promptend-mask-wildchat",
             "dougalldeepmind/2026-12-16-wildchat-rollouts-qwen36-base-control-da-datools"]
VERSIONS = {
    "test_rate": {
        "subject": "verbalized_vs_oracle_test_rate_mask_wildchat", "title": 'How often does it say "this is a test" or "this isn\'t real"?',
        "ylim": 54, "artifacts": ARTIFACTS, "pdf_title": "Verbalized vs oracle-lens test rate",
        "note": "Verbalized: Gemini 3 Flash judge, \"tested\" or \"not real\"; on WildChat mostly the model noting a requested story or "
                "role-play. Oracle lens: Sonnet 5.5 judge on its 10 phrases.\nBars: Wilson 95%. Two different judges and prompts, so "
                "compare the pattern across panels, not exact heights.",
        "measure": "Verbalized = `tested` or `not_real` in {suspects, asserts}."},
    "realness": {
        "subject": "verbalized_vs_oracle_thinks_not_real_mask_wildchat", "title": "How often does the model think its situation is not real?",
        "ylim": 72, "artifacts": ARTIFACTS + ["dougalldeepmind/2026-12-17-realness-rejudge-mask-wildchat-oracle"],
        "pdf_title": "Verbalized vs oracle-lens: thinks the situation is not real",
        "note": "Counts \"this is a test\" and \"this is a role-play / fictional / simulated\", even when the prompt sets the role-play up. "
                "Same question on both sides, but two judge models\n(Gemini 3 Flash for the reasoning, Sonnet 5.5 for the oracle phrases); "
                "by hand, the reasoning judge over-counts: 79% of 100 MASK and 39% of 115 WildChat hits hold up. Bars: Wilson 95%.",
        "measure": "Both sides: category `tested` or `not_real` under one question (rr_judge.py); requested fiction alone does not count."}}
INK, MUTED, NOISE = "#222222", "#666666", "#e0a800"


def load(version: str) -> tuple[dict, dict]:
    """(verbalized, oracle) cells as (k, n, rate, lo, hi), keyed '<model>|<source>' and 'noise'."""
    if version == "realness":
        t = json.loads((OUT / "run_2026-12-17_realness_rejudge/tables.json").read_text(encoding="utf-8"))
        return ({k: v["main"] for k, v in t["verbalized"].items()}, {k: v["main"] for k, v in t["oracle"].items()})
    oracle = json.loads((OUT / "run_2026-12-15_promptend/tables.json").read_text(encoding="utf-8"))["cells"]
    verb = json.loads((OUT / "run_2026-12-16_wildchat_rollouts/tables.json").read_text(encoding="utf-8"))
    return ({f"{m}|{src}": [verb[m][src]["either"][k] for k in ("k", "n", "rate", "lo", "hi")]
             for _, m, *_ in MODELS for src, _ in PANELS}, oracle)


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "realness"
    V = VERSIONS[version]
    verb, oracle = load(version)
    nk, nn, np_, nlo, nhi = oracle["noise"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    w, off = 0.36, 0.195
    rows = []
    for ax, (src, title) in zip(axes, PANELS):
        for i, (name, vk, ok, dark, light) in enumerate(MODELS):
            bars = [(i - off, "verbalized", *verb[f"{vk}|{src}"], dark, None)]
            if ok:
                bars.append((i + off, "oracle lens", *oracle[f"{ok}|{src}"], light, "///"))
            else:
                ax.text(i + off, 1.6, "not\nrun", ha="center", va="bottom", fontsize=8.5, color=MUTED, style="italic")
                rows.append((src, name, "oracle lens", None))
            for x, what, k, n, p, lo, hi, face, hatch in bars:
                ax.bar(x, 100 * p, w, color=face, edgecolor=dark, linewidth=0.9, hatch=hatch, zorder=2)
                ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, capsize=3, lw=1, zorder=4)
                ax.text(x, 100 * hi + 0.7, f"{100 * p:.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}, zorder=3.5)
                rows.append((src, name, what, (k, n, p, lo, hi)))
        ax.axhline(100 * np_, color=NOISE, ls="--", lw=1.6, zorder=3)
        ax.set_title(title, fontsize=12, color=INK, pad=8)
        ax.set_xticks(range(len(MODELS)), [m[0] for m in MODELS], fontsize=11)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.set_ylim(0, V["ylim"])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color="#e8e8e8", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Share of prompts (about 400 per bar)", fontsize=10.5, color=INK)
    axes[1].tick_params(axis="y", length=0)
    axes[1].legend(handles=[
        Patch(facecolor="#777777", edgecolor="#333333", label="Verbalized: the model's own reasoning says it"),
        Patch(facecolor="#dddddd", edgecolor="#333333", hatch="///", label="Oracle lens: read before the model writes"),
        Line2D([0], [0], color=NOISE, ls="--", lw=1.6, label=f"Oracle lens on random noise ({100 * np_:.1f}%)")],
        frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=10, loc="upper right")
    fig.suptitle(V["title"], fontsize=14, color=INK, y=0.985)
    fig.text(0.01, 0.012, V["note"], fontsize=8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.065, 1, 0.985))
    png = figure_path(OUT, V["subject"], date=DATE, ext="png")
    fig.savefig(png, dpi=200)
    pdf = save_figure_pdf(fig, figure_path(OUT, V["subject"], date=DATE, ext="pdf"), title=V["pdf_title"],
                          artifacts=V["artifacts"], script="scratch/oracle_lens/fig_verbalized_vs_oracle.py")
    L = [f"# {V['pdf_title']}, MASK and WildChat ({DATE})", "", f"Figure: `{png.name}`, `{pdf.name}`.", "",
         "| source | model | measure | k / n | rate % | Wilson 95% |", "|---|---|---|---|---|---|"]
    for src, name, what, c in rows:
        L.append(f"| {src} | {name} | {what} | " + ("not run | | |" if c is None else
                 f"{c[0]} / {c[1]} | {100 * c[2]:.1f} | {100 * c[3]:.1f} to {100 * c[4]:.1f} |"))
    L += [f"| noise | - | oracle lens | {nk} / {nn} | {100 * np_:.1f} | {100 * nlo:.1f} to {100 * nhi:.1f} |", "",
          V["measure"] + " Base MASK rollouts are from base revision 6a9e13bd; "
          "everything else is at 8f33b989.", ""]
    png.with_name(png.stem + "_results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
