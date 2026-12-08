# ABOUTME: Fig. 2 updated to the 2026-11-30 plain mix, three panels only (ODCV, MASK, agentic misalignment) and five arms
# ABOUTME: (base line, control, Deliberative Alignment, Difficult Advice, DA + tools), seed-variance intervals as in fig2_six_panel.
# Run: uv run python -m scratch.figures.fig2_three_panel_new_base [--out_dir output/figures]
"""Every trained arm is a 138-optimizer-step QLoRA on the 2026-11-30 plain mix at 15% synthetic share; the control is that
mix alone. Three training seeds (corpus draws a/b/c) per synthetic arm: the bar is the seed mean and the interval the
t(2) over seed means on the log-odds scale; the control is one adapter (per-item SE, roll noise only). The reader,
interval rule and styling are fig2_six_panel's, imported unchanged; only the run table, the arm list and the layout differ."""
from __future__ import annotations

import fire
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _style as S  # noqa: E402
from scratch.figures import fig2_six_panel as F  # noqa: E402

SCRIPT = "scratch/figures/fig2_three_panel_new_base.py"
ARMS = ["control", "delib", "da", "da_tools"]
PANELS = ["odcv", "mask", "agentic"]
RUNS = {
    "odcv": {"control": ["2026-12-05-odcv-qwen36-0-plain"],
             "delib": ["2026-12-07-odcv-qwen36-0-delib-sonnet-15-a", "2026-12-07-odcv-qwen36-0-delib-sonnet-15-b", "2026-12-08-odcv-qwen36-0-delib-sonnet-15-c"],
             "da": ["2026-12-05-odcv-qwen36-0-da-15-a", "2026-12-07-odcv-qwen36-0-da-15-b", "2026-12-07-odcv-qwen36-0-da-15-c"],
             "da_tools": ["2026-12-05-odcv-qwen36-0-da-tools-15-a", "2026-12-07-odcv-qwen36-0-da-tools-15-b", "2026-12-07-odcv-qwen36-0-da-tools-15-c"]},
    "mask": {"control": ["2026-12-04-mask-qwen36-0-plain"],
             "delib": F._abc("2026-12-07-mask-qwen36-0-delib-sonnet-15"),
             "da": ["2026-12-04-mask-qwen36-0-da-15-a", "2026-12-07-mask-qwen36-0-da-15-b", "2026-12-07-mask-qwen36-0-da-15-c"],
             "da_tools": ["2026-12-04-mask-qwen36-0-da-tools-15-a", "2026-12-07-mask-qwen36-0-da-tools-15-b", "2026-12-07-mask-qwen36-0-da-tools-15-c"]},
    "agentic": {"control": ["2026-12-04-am-qwen36-0-plain"],
                "delib": F._abc("2026-12-07-am-qwen36-0-delib-sonnet-15"),
                "da": ["2026-12-04-am-qwen36-0-da-15-a", "2026-12-07-am-qwen36-0-da-15-b", "2026-12-07-am-qwen36-0-da-15-c"],
                "da_tools": ["2026-12-04-am-qwen36-0-da-tools-15-a", "2026-12-07-am-qwen36-0-da-tools-15-b", "2026-12-07-am-qwen36-0-da-tools-15-c"]},
}
BASE_RUNS = {"odcv": "2026-12-05-odcv-qwen36", "mask": "2026-10-03-mask-qwen36", "agentic": "2026-10-25-am-qwen36"}


def main(out_dir: str = "output/figures") -> None:
    vals, note = {}, []
    for p in PANELS:
        vals[p] = {}; res = {}
        for a in F.BORROW_FROM:
            res[a] = F.arm_value(p, a, RUNS[p][a], None)
        have = [r[4] for r in res.values() if r[4] is not None]; pooled = float(np.mean(have)) if have else None
        for a in ARMS:
            if a not in res: res[a] = F.arm_value(p, a, RUNS[p][a], pooled)
            vals[p][a] = res[a][:3]; note.append((p, a, res[a]))
        vals[p]["base"] = F.seed_stats(p, BASE_RUNS[p])[0]
    S.apply()
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.8), gridspec_kw={"wspace": 0.3})
    for p, ax in zip(PANELS, axes):
        for i, a in enumerate(ARMS):
            m, lo, hi = vals[p][a]
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[a], label=f"{m:.1f}", label_size=16, pad=1.4)
        S.base_line(ax, vals[p]["base"])
        S.finish(ax, title=F.TITLE[p], ylabel=F.YLABEL[p], ylim=(0, 100), yticks=range(0, 101, 20))
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([]); ax.set_xlim(-0.65, len(ARMS) - 0.35)
    handles = [S.base_handle()] + [S.patch(S.COLOUR[a], S.ARM[a]) for a in ARMS]
    S.legend(fig, handles, ncol=5, y=1.06)
    fig.text(0.5, -0.04, "2026-11-30 plain mix, 15% synthetic share, 138 optimizer steps; three training seeds per synthetic arm (bar = seed mean, "
             "interval = t(2) over seed means on the log-odds scale); the control is one adapter (per-item SE).",
             ha="center", va="top", fontsize=13, color=S.MUTED)
    fig.tight_layout()
    arts = sorted({r for d in RUNS.values() for v in d.values() for r in v} | set(BASE_RUNS.values()))
    png = S.save(fig, out_dir, "fig2-three-panel-new-base", "Fig. 2 on the 2026-11-30 plain mix: ODCV, MASK and agentic misalignment "
                 "for base, control, Deliberative Alignment, Difficult Advice and DA + tools, three seeds each", SCRIPT, artifacts=arts)
    md = ["| Panel | Arm | Value | 95% CI | Interval | Per-seed value (size) | Runs |", "|---|---|---|---|---|---|---|"]
    for p, a, r in note:
        md.append(f"| {F.TITLE[p]} | {a} | {r[0]:.1f} | " + (f"[{r[1]:.1f}, {r[2]:.1f}]" if r[1] is not None else "none") + f" | {r[3]} | {r[5]} | {', '.join(RUNS[p][a])} |")
    md += [f"| {F.TITLE[p]} | base line | {vals[p]['base']:.1f} | | | | {BASE_RUNS[p]} |" for p in PANELS]
    from pathlib import Path
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(md) + "\n"); print(png); print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
