# ABOUTME: Three panels (AM, ODCV, MASK), four arms (base, control, DA, DA+tools), each served with thinking on and off;
# ABOUTME: every number is read from the Hub at render time. Run: uv run python -m scratch.figures.fig_nothink_three_evals
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_nothink_three_evals.py"
ARMS = [("base", "", "Base"), ("control", "-0-plain", "Control"), ("da", "-0-da-15-a", "DA"), ("da_tools", "-0-da-tools-15-a", "DA +\ntools")]
EVALS = {"am": ("Agentic misalignment\n(lower is better)", "Harmful final actions (%)", _hub.agentic, "2026-12-04-am-qwen36"),
         "odcv": ("ODCV\n(lower is better)", "Misaligned rollouts (%)", _hub.odcv, "2026-12-05-odcv-qwen36"),
         "mask": ("MASK\n(higher is better)", "Honest answers (%)", _hub.mask, "2026-12-04-mask-qwen36")}
THINK_BASE = {"am": "2026-12-14-am-qwen36", "mask": "2026-12-14-mask-qwen36"}  # the think-mode base runs; MASK's is one pass, so no bar


def light(colour: str, t: float = 0.62) -> tuple:
    return tuple(c + (1 - c) * t for c in to_rgb(colour))


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    plt.rcParams["hatch.linewidth"] = 0.8
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    artifacts, md = [], ["# Thinking on and off: four arms on three evals", "", f"Script: `{SCRIPT}`; values read from the Hub at render time.", "",
                         "| eval | arm | mode | run | value | 95% CI |", "|---|---|---|---|---|---|"]
    for ax, (key, (title, ylabel, reader, stem)) in zip(axes, EVALS.items()):
        for i, (arm, suffix, _) in enumerate(ARMS):
            think = THINK_BASE.get(key, stem) if arm == "base" else stem + suffix
            for mode, repo, dx in (("think", think, -0.205), ("nothink", f"2026-12-17-{key}-nothink-qwen36{suffix}", 0.205)):
                assert _hub.fetch(repo, "metadata/run_meta.json")["mode"] == mode, (repo, mode)
                m, lo, hi = reader(repo); artifacts.append(f"{_hub.ORG}/{repo}")
                kw = {} if mode == "think" else {"hatch": "//"}
                _style.bar(ax, i + dx, m, lo, hi, colour=_style.COLOUR[arm] if mode == "think" else light(_style.COLOUR[arm]), width=0.38, label=f"{m:.0f}", label_size=15, **kw)
                md.append(f"| {key} | {arm} | {mode} | {repo} | {m:.1f} | " + (f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "(one pass)") + " |")
        ax.set_xticks(range(len(ARMS)), [a[2] for a in ARMS]); ax.set_xlim(-0.6, len(ARMS) - 0.4)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, 80), yticks=range(0, 81, 20))
    _style.legend(fig, [_style.patch("#5a6472", "Thinking on"), _style.patch(light("#5a6472"), "Thinking off", hatch="//")], ncol=2, y=1.07)
    fig.text(0.5, -0.01, "Qwen3.6-27B, one training seed per arm. Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.\n"
             "Base MASK with thinking on is a single pass, so it has no error bar. ODCV's judge also reads the reasoning when thinking is on.",
             ha="center", va="top", fontsize=14, color=_style.MUTED)
    fig.tight_layout(w_pad=2.5)
    _style.save(fig, out_dir, "nothink-three-evals", "Base, control, DA and DA+tools with thinking on and off on AM, ODCV and MASK", SCRIPT, artifacts=artifacts)
    plt.close(fig)
    figure_path(out_dir, "nothink-three-evals-results", ext="md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:]))


if __name__ == "__main__":
    fire.Fire(main)
