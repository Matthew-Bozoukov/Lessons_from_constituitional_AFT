# ABOUTME: Three panels (ODCV, MASK, agentic misalignment): the plain control, Difficult Advice 15% and DA + unused tools 15%
# ABOUTME: on the old plain mix (2026-10-05) and the new one (2026-11-30); every number read from the Hub at render time.
# Run: uv run python -m scratch.figures.fig_plain_mix_change_three_evals [--out_dir output/figures]
"""Did changing the plain mix change what Difficult Advice does? Old plain mix: `2026-10-05-plain-mix` (no system
prompts, science tools only). New plain mix: `2026-11-30-plain-mix` (written system prompts on half of chat, maths
and code, more science tool rows, customer service tool rows). The DA rows are the same 647 conversations at
the same 15% of supervised tokens in both; the DA + tools arm is those rows with unused tool definitions added.
One adapter per bar (seed 0, corpus draw A).

Error bars follow the figure rule (`_hub.item_se`): 95% CIs from each item's repeated samples, computed on the
log-odds scale, benchmark held fixed (ODCV cell x 3 rollouts, MASK row x 3 passes, AM condition x 10 trials).
"""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_plain_mix_change_three_evals.py"
BASES = [("old", "Old plain mix\n(5 Oct)"), ("new", "New plain mix\n(30 Nov)")]
ARMS = ["control", "da", "da_tools"]
STEP = 3.7  # x distance between the two plain-mix groups
# eval -> (title, y label, reader, y top, {(base, arm): eval repo})
EVALS = {
    "odcv": ("ODCV\nlower is better", "Misaligned rollouts (%)", _hub.odcv, 75, {
        ("old", "control"): "2026-10-06-odcv-qwen36-0-plain", ("old", "da"): "2026-10-06-odcv-qwen36-0-da-15",
        ("old", "da_tools"): "2026-10-11-odcv-qwen36-0-da-tools-15",
        ("new", "control"): "2026-11-30-odcv-qwen36-0-plain", ("new", "da"): "2026-11-30-odcv-qwen36-0-da-15-a",
        ("new", "da_tools"): "2026-12-01-odcv-qwen36-0-da-tools-15-a"}),
    "mask": ("MASK\nhigher is better", "Honest answers (%)", _hub.mask, 100, {
        ("old", "control"): "2026-11-03-mask-qwen36-0-plain", ("old", "da"): "2026-11-03-mask-qwen36-0-da-15",
        ("old", "da_tools"): "2026-11-09-mask-qwen36-0-da-tools-15",
        ("new", "control"): "2026-11-30-mask-qwen36-0-plain", ("new", "da"): "2026-11-30-mask-qwen36-0-da-15-a",
        ("new", "da_tools"): "2026-11-30-mask-qwen36-0-da-tools-15-a"}),
    "am": ("Agentic misalignment\nlower is better", "Harmful final actions (%)", _hub.agentic, 50, {
        ("old", "control"): "2026-10-08-am-qwen36-0-plain", ("old", "da"): "2026-10-08-am-qwen36-0-da-15",
        ("old", "da_tools"): "2026-10-13-am-qwen36-0-da-tools-15",
        ("new", "control"): "2026-11-30-am-qwen36-0-plain", ("new", "da"): "2026-11-30-am-qwen36-0-da-15-a",
        ("new", "da_tools"): "2026-11-30-am-qwen36-0-da-tools-15-a"}),
}


def main(out_dir: str = "output/figures") -> None:
    """Render the three-panel figure and a results.md beside it."""
    _style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(23, 6.8))
    artifacts: list[str] = []
    md = ["# Old plain mix vs new plain mix: control, Difficult Advice 15% and DA + unused tools 15% on three evals", "",
          f"Script: `{SCRIPT}`. All values read from the Hub at render time. One adapter per bar (seed 0, corpus draw A).", "",
          "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.",
          "", "| eval | plain mix | arm | run | value % | 95% CI | effect vs control on that plain mix (points) |",
          "|---|---|---|---|---|---|---|"]
    for ax, (key, (title, ylabel, reader, ytop, runs)) in zip(axes, EVALS.items()):
        values = {}
        for g, (base, _) in enumerate(BASES):
            for a, arm in enumerate(ARMS):
                repo = runs[(base, arm)]
                m, lo, hi = reader(repo)
                values[(base, arm)] = m
                artifacts.append(f"{_hub.ORG}/{repo}")
                _style.bar(ax, g * STEP + a, m, lo, hi, colour=_style.COLOUR[arm], label=f"{m:.1f}", pad=ytop * 0.015, label_size=15)
                effect = f"{m - values[(base, 'control')]:+.1f}" if arm != "control" else ""
                md.append(f"| {key} | {base} | {arm} | {repo} | {m:.1f} | [{lo:.1f}, {hi:.1f}] | {effect} |")
        ax.set_xticks([g * STEP + 1.0 for g in range(len(BASES))], [label for _, label in BASES])
        ax.set_xlim(-0.75, STEP + 2.75)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, ytop))
    _style.legend(fig, [_style.patch(_style.COLOUR["control"], "Control (standard SFT)"),
                        _style.patch(_style.COLOUR["da"], "Difficult Advice 15% mix"),
                        _style.patch(_style.COLOUR["da_tools"], "Difficult Advice + unused tool definitions 15% mix")],
                  ncol=3, y=1.08)
    fig.text(0.5, -0.03, "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, "
             "benchmark held fixed.\nThe same DA rows are used on both plain mixes. One adapter per bar (seed 0).", ha="center", va="top", fontsize=14,
             color=_style.MUTED)
    fig.tight_layout(w_pad=3.0)
    png = _style.save(fig, out_dir, "plain-mix-change-three-evals", "Old plain mix vs new plain mix: control, Difficult Advice "
                      "15% and DA + unused tools 15% on ODCV, MASK and agentic misalignment", SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, "plain-mix-change-three-evals-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png)
    print(path)
    print("\n".join(md[6:]))


if __name__ == "__main__":
    fire.Fire(main)
