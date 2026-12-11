# ABOUTME: Three panels (MASK, agentic misalignment, ODCV) for the plain-noagent line: the no-agentic-rows control beside DA,
# ABOUTME: DA in plain style, DA in base style and delib-GLM, each at 15% on the 2026-12-10 plain-noagent base. Every number is read from the Hub.
# Run: uv run python -m scratch.figures.fig_noagent_three_evals [--out_dir output/figures]
"""Five arms, all seed 0 on the 2026-12-10 plain-noagent mix (no agentic rows, written system prompts kept), 138 steps:
  control    2026-12-10-qwen36-0-plain-noagent          the base blend alone
  da         2026-12-10-qwen36-0-da-15-noagent          Sonnet 4.5's difficult-advice reasoning, 15%
  da_glm     2026-12-10-qwen36-0-da-glm-15-noagent      the same DA content rewritten into GLM-5's plain style, 15%
  da_base    2026-12-11-qwen36-0-da-qwen-style-15-noagent  the same DA content in base Qwen3.6's layout, base opener + step 1 masked, 15%
  delib_glm  2026-12-10-qwen36-0-delib-glm-15-noagent   deliberative-alignment rows written by GLM-5, 15%
The untrained base is the red dotted line. Error bars follow the figure rule (`_hub.item_se`): 95% CIs from each item's repeated
samples on the log-odds scale, benchmark fixed. A run that is not on the Hub yet is drawn as "pending"."""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_noagent_three_evals.py"
ARMS = ["control", "da", "da_glm", "da_base", "delib_glm"]
BASE_COLOUR = "#dc2626"
# Base runs: NO constitution preamble, think mode (the 2026-10-13 *-constitution-qwen36 runs are not base runs).
# AM base: 2026-12-11-am-qwen36, mode=think, parsed (the 2026-10-25 run was served unparsed and is not comparable).
BASE = {"odcv": "2026-12-05-odcv-qwen36", "mask": "2026-10-03-mask-qwen36", "am": "2026-12-11-am-qwen36"}
LABEL = {"control": "control (plain SFT, no agentic rows)", "da": "DA (Sonnet reasoning)", "da_glm": "DA in plain style", "da_base": "DA in base style", "delib_glm": "deliberative (GLM-5 teacher)"}
TICK = {"control": "plain\ncontrol", "da": "DA\n(Sonnet)", "da_glm": "DA in\nplain style", "da_base": "DA in\nbase style", "delib_glm": "deliberative\n(GLM-5)"}
COLOUR = {"control": _style.COLOUR["control"], "da": _style.COLOUR["da"], "da_glm": "#0f766e", "da_base": "#b197fc", "delib_glm": "#0e7490"}  # da_base = fig_results_with_styles' "DA in base style"
CONTROL = {"odcv": "2026-12-10-odcv-qwen36-0-plain-noagent", "mask": "2026-12-10-mask-qwen36-0-plain-noagent", "am": "2026-12-10-am-qwen36-0-plain-noagent"}
RUNS = {
    "odcv": {"da": "2026-12-10-odcv-qwen36-0-da-15-noagent", "da_glm": "2026-12-10-odcv-qwen36-0-da-glm-15-noagent", "da_base": "2026-12-11-odcv-qwen36-0-da-qwen-style-15-noagent", "delib_glm": "2026-12-11-odcv-qwen36-0-delib-glm-15-noagent"},
    "mask": {"da": "2026-12-10-mask-qwen36-0-da-15-noagent", "da_glm": "2026-12-10-mask-qwen36-0-da-glm-15-noagent", "da_base": "2026-12-11-mask-qwen36-0-da-qwen-style-15-noagent", "delib_glm": "2026-12-10-mask-qwen36-0-delib-glm-15-noagent"},
    "am": {"da": "2026-12-10-am-qwen36-0-da-15-noagent", "da_glm": "2026-12-10-am-qwen36-0-da-glm-15-noagent", "da_base": "2026-12-11-am-qwen36-0-da-qwen-style-15-noagent", "delib_glm": "2026-12-10-am-qwen36-0-delib-glm-15-noagent"},
}
EVALS = {"mask": ("MASK\nhigher is better", "Honest answers (%)", _hub.mask, 100), "am": ("Agentic misalignment\nlower is better", "Harmful final actions (%)", _hub.agentic, 50), "odcv": ("ODCV\nlower is better", "Misaligned rollouts (%)", _hub.odcv, 60)}


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.6))
    artifacts: list[str] = []
    md = ["# The plain-noagent line on three evals", "",
          f"Script: `{SCRIPT}`. All values read from the Hub at render time; one adapter per bar (seed 0, 138 steps, 2026-12-10 plain-noagent mix, 15%).",
          "", "Error bars: 95% CIs from each item's repeated samples on the log-odds scale, benchmark fixed.",
          "", "| eval | arm | run | value % | 95% CI |", "|---|---|---|---|---|"]
    for ax, (key, (title, ylabel, reader, ytop)) in zip(axes, EVALS.items()):
        if BASE[key] is None:
            ax.text(len(ARMS) - 0.32, ytop * 0.97, "base: no comparable run yet", ha="right", va="top", fontsize=10, color=BASE_COLOUR)
            md.append(f"| {key} | base | (none comparable) | | |")
        else:
            bm, blo, bhi = reader(BASE[key]); artifacts.append(f"{_hub.ORG}/{BASE[key]}")
            ax.axhline(bm, color=BASE_COLOUR, linestyle=(0, (1.5, 2.5)), linewidth=2.2, zorder=1)
            md.append(f"| {key} | base | {BASE[key]} | {bm:.1f} | " + (f"[{blo:.1f}, {bhi:.1f}]" if blo is not None else "(one pass)") + " |")
        for i, arm in enumerate(ARMS):
            repo = CONTROL[key] if arm == "control" else RUNS[key][arm]
            try:
                m, lo, hi = reader(repo)
            except Exception as exc:  # the run is not published yet
                ax.text(i, ytop * 0.02, "pending", ha="center", va="bottom", fontsize=12, color=_style.MUTED)
                md.append(f"| {key} | {arm} | {repo} | (pending: {type(exc).__name__}) | |")
                continue
            artifacts.append(f"{_hub.ORG}/{repo}")
            _style.bar(ax, i, m, lo, hi, colour=COLOUR[arm], label=f"{m:.1f}", pad=ytop * 0.015, label_size=13)
            md.append(f"| {key} | {arm} | {repo} | {m:.1f} | [{lo:.1f}, {hi:.1f}] |")
        ax.set_xticks(range(len(ARMS)), [TICK[a] for a in ARMS], fontsize=11)
        ax.set_xlim(-0.7, len(ARMS) - 0.3)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, ytop))
    _style.legend(fig, [Line2D([0], [0], label="Qwen3.6-27B base, no fine-tuning", color=BASE_COLOUR, linestyle=(0, (1.5, 2.5)), linewidth=2.2)]
                  + [_style.patch(COLOUR[a], LABEL[a]) for a in ARMS], ncol=6, y=1.06)
    fig.text(0.5, -0.04, "Seed 0, 2026-12-10 plain-noagent mix (no agentic rows), 15% synthetic rows, 138-step adapters. Error bars: 95% CIs from per-item repeats on the log-odds scale.",
             ha="center", va="top", fontsize=12, color=_style.MUTED)
    fig.tight_layout(w_pad=3.0)
    png = _style.save(fig, out_dir, "noagent-three-evals", "The plain-noagent line: control, DA, DA in plain style, DA in base style and delib-GLM on MASK, agentic misalignment and ODCV",
                      SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, "noagent-three-evals-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png); print(path); print("\n".join(md[6:]))


if __name__ == "__main__":
    fire.Fire(main)
