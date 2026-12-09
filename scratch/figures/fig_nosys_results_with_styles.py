# ABOUTME: Two rows: the eval results (MASK, agentic misalignment, ODCV) for the no-system-prompt line (plain-nosys control, DA nosys 15%) with
# ABOUTME: the standard 2026-11-30 line (control, DA 15%) hatched for reference, and under each bar the run's reasoning-style split.
# Run: uv run python -m scratch.figures.fig_nosys_results_with_styles [--out_dir output/figures]
"""Same layout as scratch/figures/fig_results_with_styles.py. The nosys arms trained on `2026-12-08-plain-nosys-mix` (the 2026-10-05 base
minus science, no system prompts, no tools) and its DA swap, so their traces are classified with the three-way classifier fitted on the
2026-10-05 mixes (`mix="old"`); the 11-30 reference arms keep the fit on the 2026-11-30 mixes, as in the standard figure."""
from __future__ import annotations

from collections import Counter

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from scratch.plain_mix_change import three_styles as S  # noqa: E402

SCRIPT = "scratch/figures/fig_nosys_results_with_styles.py"
BASE = {"mask": "2026-10-03-mask-qwen36", "agentic": "2026-10-25-am-qwen36", "odcv": "2026-12-05-odcv-qwen36"}
# slot -> (run, classifier fit): the nosys line, then the standard 11-30 line for reference
RUNS = {
    "mask": {"control_nosys": ("2026-12-09-mask-qwen36-0-plain-nosys", "old"), "da_nosys": ("2026-12-09-mask-qwen36-0-da-nosys-15-nosysbase", "old"),
             "control": ("2026-12-04-mask-qwen36-0-plain", "new"), "da": ("2026-12-04-mask-qwen36-0-da-15-a", "new")},
    "agentic": {"control_nosys": ("2026-12-08-am-qwen36-0-plain-nosys", "old"), "da_nosys": ("2026-12-08-am-qwen36-0-da-nosys-15-nosysbase", "old"),
                "control": ("2026-12-04-am-qwen36-0-plain", "new"), "da": ("2026-12-04-am-qwen36-0-da-15-a", "new")},
    "odcv": {"control_nosys": ("2026-12-08-odcv-qwen36-0-plain-nosys", "old"), "da_nosys": ("2026-12-09-odcv-qwen36-0-da-nosys-15-nosysbase", "old"),
             "control": ("2026-12-05-odcv-qwen36-0-plain", "new"), "da": ("2026-12-05-odcv-qwen36-0-da-15-a", "new")},
}
EVALS = [("mask", "MASK", "Honest answers (%)", "higher is better", _hub.mask, 100),
         ("agentic", "Agentic misalignment", "Harmful final actions (%)", "lower is better", _hub.agentic, 60),
         ("odcv", "ODCV-Bench (lite)", "Misaligned rollouts (%)", "lower is better", _hub.odcv, 60)]
X = {"control_nosys": -1.0, "da_nosys": 0.0, "control": 1.7, "da": 2.7}
TICKS = {"control_nosys": "control", "da_nosys": "DA", "control": "control", "da": "DA"}
STYLES = [("DA", "DA style (Sonnet's reasoning)", "#7e22ce"), ("base", "base Qwen3.6 style", "#c1121f"), ("plain", "plain-mix style (GLM-5, DeepSeek)", "#5a6472"), ("mixed", "mixed", "#d9d9d9")]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    plt.rcParams.update({"axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.12, "wspace": 0.22})
    artifacts, md = [], ["| eval | arm | value % | 95% CI | DA | base | plain | mixed | run | fit |", "|---|---|---|---|---|---|---|---|---|---|"]
    for col, (key, title, ylabel, better, reader, top) in enumerate(EVALS):
        ax, sx = axes[0, col], axes[1, col]
        bm, _, _ = reader(BASE[key]); artifacts.append(f"{_hub.ORG}/{BASE[key]}")
        ax.axhline(bm, color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, zorder=1)
        for slot, x in X.items():
            repo, fit = RUNS[key][slot]
            artifacts.append(f"{_hub.ORG}/{repo}")
            m, lo, hi = reader(repo)
            colour = _style.COLOUR["control"] if slot.startswith("control") else _style.COLOUR["da"]
            ref = not slot.endswith("_nosys")
            ax.bar(x, m, 0.82, color="white" if ref else colour, edgecolor=colour, linewidth=2.2, hatch="////" if ref else None, zorder=3)
            if lo is not None:
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=_style.INK, elinewidth=1.4, capsize=4, zorder=4)
            ax.text(x, (hi if hi is not None else m) + top * 0.015, f"{m:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold", color=_style.INK)
            labels = [s for s, _, _ in S.run_styles(key, repo, mix=fit)]; n = len(labels); c = Counter(labels)
            share = {k: 100 * c.get(k, 0) / n for k, _, _ in STYLES}
            bottom = 0.0
            for k, _, kcol in STYLES:
                v = share[k]
                sx.bar(x, v, 0.82, bottom=bottom, color=kcol, edgecolor="white", linewidth=1.0, zorder=3)
                if v >= 8:
                    sx.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=11, fontweight="bold", color="white" if k != "mixed" else _style.INK)
                bottom += v
            md.append(f"| {key} | {slot} | {m:.1f} | " + (f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "one pass") + " | " + " | ".join(f"{share[k]:.0f}%" for k, _, _ in STYLES) + f" | {repo} | {fit} |")
            print(md[-1], flush=True)
        ticks = list(X.values())
        ax.set_xticks(ticks, [""] * len(ticks)); ax.set_xlim(-1.6, 3.3)
        _style.finish(ax, title=f"{title}\n{better}", ylabel=ylabel, ylim=(0, top))
        sx.set_xticks(ticks, [TICKS[s] for s in X], fontsize=12.5, fontweight="bold")
        for slot, tick in zip(X, sx.get_xticklabels()):
            tick.set_color(_style.COLOUR["control"] if slot.startswith("control") else _style.COLOUR["da"])
        for xc, name in ((-0.5, "no system prompts\n(2026-12-08 base)"), (2.2, "standard line\n(2026-11-30 base)")):
            sx.text(xc, -0.17, name, transform=sx.get_xaxis_transform(), ha="center", va="top", fontsize=11.5, color=_style.MUTED)
        sx.set_xlim(-1.6, 3.3); sx.set_ylim(0, 100)
        _style.finish(sx, ylabel="reasoning style (%)" if col == 0 else None, ylim=(0, 100))
        sx.set_yticks([0, 50, 100])
    handles = [Patch(facecolor=_style.COLOUR["control"], edgecolor=_style.COLOUR["control"], label="control (plain SFT, no system prompts)"),
               Patch(facecolor=_style.COLOUR["da"], edgecolor=_style.COLOUR["da"], label="Difficult Advice 15%, no system prompts"),
               Patch(facecolor="white", edgecolor=_style.INK, linewidth=2, hatch="////", label="hatched: the standard line (2026-11-30 base, system prompts in training) for reference"),
               Line2D([0], [0], color=_style.COLOUR["base"], linestyle=(0, (1, 2)), linewidth=2.2, label="base model, no SFT")]
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.07, right=0.98)
    _style.legend(fig, handles, ncol=2, y=0.995)
    fig.legend(handles=[Patch(facecolor=kcol, edgecolor="white", label=lab) for _, lab, kcol in STYLES], ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), fontsize=13, title="reasoning style of the same run's traces (three-way classifier, per eval, fitted on each line's own training mixes; ODCV: every reasoning step of every rollout)", title_fontsize=12)
    fig.text(0.5, -0.02, "Seed 0. Nosys arms: 2026-12-08 plain-nosys mix (0 system prompts, 0 tools) and its 15% DA swap (DA rows judged independent of their system prompt), "
             "115 optimizer steps. Standard arms: 2026-11-30 plain mix, 138 steps. Error bars: 95% CIs from per-item repeats on the log-odds scale.",
             ha="center", va="top", fontsize=11.5, color=_style.MUTED)
    png = _style.save(fig, out_dir, "nosys-results-with-reasoning-styles", "Results on MASK, agentic misalignment and ODCV for the no-system-prompt line "
                      "(plain-nosys control, DA nosys 15%) against the standard 2026-11-30 line, with each run's reasoning-style split beneath", SCRIPT, artifacts=sorted(set(artifacts)))
    plt.close(fig)
    from src.naming import figure_path
    figure_path(out_dir, "nosys-results-with-reasoning-styles-results", ext="md").write_text("\n".join(md) + "\n")
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
