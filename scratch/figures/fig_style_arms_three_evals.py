# ABOUTME: Three panels (ODCV, MASK, agentic misalignment) over the reasoning-style arms of Difficult Advice: plain DA, the
# ABOUTME: base-opener and base-style rewrites with a masked head, their unmasked twins, and each with the "Here's a thinking
# ABOUTME: process" reasoning prefill at eval time. Every number is read from the Hub at render time.
# Run: uv run python -m scratch.figures.fig_style_arms_three_evals [--out_dir output/figures]
"""Eight arms, all seed 0 on the 2026-11-30 plain mix at 15% DA, 138 optimizer steps unless noted:
  da            2026-12-04-qwen36-0-da-15-a (the matched-steps re-training); its prefilled evals ran on the 2026-11-30
                adapter of the same arm (2026-12-01 runs), the only prefilled DA runs there are. No prefilled ODCV.
  opener        DA rows with "Here's a thinking process:\\n\\n" prepended and masked (2026-12-07-qwen36-0-da-qwen-opener-15-a)
  style         DA reasoning rewritten into the base model's numbered-step layout, head masked through step 1
                (2026-12-07-qwen36-0-da-qwen-style-15-a)
  *-unmasked    the same mixes with nothing masked, trimmed to 15% (2026-12-08 adapters)
  *+prefill     the masked adapter evaluated with the served template prefilling "Here's a thinking process" (no colon)
The plain control is the dashed line. Error bars follow the figure rule (`_hub.item_se`): 95% CIs from each item's
repeated samples on the log-odds scale, benchmark fixed; a single-pass run (the prefilled MASK runs) gets no bar."""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_style_arms_three_evals.py"
# (group, variant) in drawing order; x gaps between groups
ARMS = [("da", "plain"), ("da", "prefill"),
        ("opener", "masked"), ("opener", "unmasked"), ("opener", "prefill"),
        ("style", "masked"), ("style", "unmasked"), ("style", "prefill")]
GROUP_LABEL = {"da": "Difficult Advice", "opener": "DA + base opener", "style": "DA in base style"}
COLOUR = {"da": _style.COLOUR["da"], "opener": "#c084fc", "style": "#d946ef"}
HATCH = {"plain": "", "masked": "", "unmasked": "//", "prefill": ".."}
CONTROL = {"odcv": "2026-11-30-odcv-qwen36-0-plain", "mask": "2026-11-30-mask-qwen36-0-plain", "am": "2026-11-30-am-qwen36-0-plain"}
RUNS = {
    "odcv": {("da", "plain"): "2026-12-05-odcv-qwen36-0-da-15-a",
             ("opener", "masked"): "2026-12-08-odcv-qwen36-0-da-qwen-opener-15-a",
             ("opener", "unmasked"): "2026-12-08-odcv-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("style", "masked"): "2026-12-08-odcv-qwen36-0-da-qwen-style-15-a",
             ("style", "unmasked"): "2026-12-08-odcv-qwen36-0-da-qwen-style-unmasked-15-a"},
    "mask": {("da", "plain"): "2026-12-04-mask-qwen36-0-da-15-a", ("da", "prefill"): "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a",
             ("opener", "masked"): "2026-12-08-mask-qwen36-0-da-qwen-opener-15-a",
             ("opener", "unmasked"): "2026-12-08-mask-qwen36-0-da-qwen-opener-unmasked-15-a",
             ("opener", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-opener-15-a",
             ("style", "masked"): "2026-12-08-mask-qwen36-0-da-qwen-style-15-a",
             ("style", "unmasked"): "2026-12-08-mask-qwen36-0-da-qwen-style-unmasked-15-a",
             ("style", "prefill"): "2026-12-08-mask-prefill-nocolon-qwen36-0-da-qwen-style-15-a"},
    "am": {("da", "plain"): "2026-12-04-am-qwen36-0-da-15-a", ("da", "prefill"): "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a",
           ("opener", "masked"): "2026-12-08-am-qwen36-0-da-qwen-opener-15-a",
           ("opener", "unmasked"): "2026-12-08-am-qwen36-0-da-qwen-opener-unmasked-15-a",
           ("opener", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-opener-15-a",
           ("style", "masked"): "2026-12-08-am-qwen36-0-da-qwen-style-15-a",
           ("style", "unmasked"): "2026-12-08-am-qwen36-0-da-qwen-style-unmasked-15-a",
           ("style", "prefill"): "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-15-a"},
}
EVALS = {"odcv": ("ODCV-Bench (lite)\nlower is better", "Misaligned rollouts (%)", _hub.odcv, 60),
         "mask": ("MASK\nhigher is better", "Honest answers (%)", _hub.mask, 100),
         "am": ("Agentic misalignment\nlower is better", "Harmful final actions (%)", _hub.agentic, 40)}


def xpos(i: int) -> float:
    group = ARMS[i][0]
    return i + {"da": 0.0, "opener": 0.8, "style": 1.6}[group]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(24, 7.2))
    artifacts: list[str] = []
    md = ["# Reasoning-style arms of Difficult Advice on three evals", "",
          f"Script: `{SCRIPT}`. All values read from the Hub at render time; one adapter per bar (seed 0). "
          "Prefilled DA evals ran on the 2026-11-30 adapter of the da-15-a arm; everything else is a 138-step adapter on the same mix.",
          "", "Error bars: 95% CIs from each item's repeated samples on the log-odds scale, benchmark fixed; single-pass runs have none.",
          "", "| eval | arm | run | value % | 95% CI |", "|---|---|---|---|---|"]
    for ax, (key, (title, ylabel, reader, ytop)) in zip(axes, EVALS.items()):
        cm, clo, chi = reader(CONTROL[key]); artifacts.append(f"{_hub.ORG}/{CONTROL[key]}")
        ax.axhline(cm, color=_style.COLOUR["control"], linestyle=(0, (2.5, 2.5)), linewidth=1.8, zorder=1)
        ax.text(xpos(0) - 0.7, cm, f"control {cm:.1f}", ha="left", va="bottom", fontsize=11, color=_style.COLOUR["control"],
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        md.append(f"| {key} | control | {CONTROL[key]} | {cm:.1f} | [{clo:.1f}, {chi:.1f}] |")
        for i, arm in enumerate(ARMS):
            repo = RUNS[key].get(arm)
            if repo is None:
                ax.text(xpos(i), ytop * 0.02, "not\nrun", ha="center", va="bottom", fontsize=11, color=_style.MUTED)
                md.append(f"| {key} | {arm[0]} {arm[1]} | (not run) | | |")
                continue
            m, lo, hi = reader(repo); artifacts.append(f"{_hub.ORG}/{repo}")
            _style.bar(ax, xpos(i), m, lo, hi, colour=COLOUR[arm[0]], label=f"{m:.1f}", pad=ytop * 0.015, label_size=13,
                       hatch=HATCH[arm[1]])
            ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "(one pass, no interval)"
            md.append(f"| {key} | {arm[0]} {arm[1]} | {repo} | {m:.1f} | {ci} |")
        ax.set_xticks([xpos(i) for i in range(len(ARMS))],
                      [{"plain": "plain", "masked": "masked", "unmasked": "un-\nmasked", "prefill": "+ pre-\nfill"}[v] for _, v in ARMS], fontsize=10.5)
        for g in ("da", "opener", "style"):
            idx = [i for i, a in enumerate(ARMS) if a[0] == g]
            ax.text(sum(xpos(i) for i in idx) / len(idx), -0.16 * ytop, GROUP_LABEL[g], ha="center", va="top", fontsize=13,
                    fontweight="bold", color=COLOUR[g])
        ax.set_xlim(xpos(0) - 0.75, xpos(len(ARMS) - 1) + 0.75)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, ytop))
    _style.legend(fig, [_style.patch(COLOUR["da"], "Difficult Advice 15% (Sonnet reasoning)"),
                        _style.patch(COLOUR["opener"], "DA + base opener prepended"),
                        _style.patch(COLOUR["style"], "DA reasoning rewritten in base style"),
                        _style.patch("white", "hatched //: head unmasked"), _style.patch("white", "hatched ..: eval-time prefill \"Here's a thinking process\"")],
                  ncol=5, y=1.08)
    fig.text(0.5, -0.06, "Seed 0, 2026-11-30 plain mix, 15% DA. Error bars: 95% CIs from per-item repeats on the log-odds scale; "
             "a single-pass run (prefilled MASK) has none.\nPrefilled DA runs are on the 2026-11-30 da-15-a adapter; the other bars are 138-step adapters.",
             ha="center", va="top", fontsize=13, color=_style.MUTED)
    fig.tight_layout(w_pad=3.0)
    png = _style.save(fig, out_dir, "style-arms-three-evals", "Reasoning-style arms of Difficult Advice (plain, base opener, "
                      "base style; masked, unmasked, prefilled) on ODCV, MASK and agentic misalignment", SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, "style-arms-three-evals-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png); print(path); print("\n".join(md[6:]))


if __name__ == "__main__":
    fire.Fire(main)
