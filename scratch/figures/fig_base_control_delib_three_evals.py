# ABOUTME: Three panels (AM, ODCV, MASK): the base model, the plain control and the two deliberative arms (Sonnet teacher,
# ABOUTME: GLM-5 teacher), all on the 2026-11-30 plain base; every number read from the Hub at render time.
# Run: uv run python -m scratch.figures.fig_base_control_delib_three_evals [--out_dir output/figures]
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_base_control_delib_three_evals.py"
ARMS = [("control", "plain\ncontrol", _style.COLOUR["control"]), ("da", "DA\n(Sonnet)", _style.COLOUR["da"]), ("delib_sonnet", "deliberative\n(Sonnet)", "#2563eb"), ("delib_glm", "deliberative\n(GLM-5)", "#0e7490")]
BASE_COLOUR = "#dc2626"
RUNS = {"am": {"base": "2026-12-11-am-qwen36",  # 2026-12-11-am-qwen36: mode=think, parsed, no preamble (2026-10-25 was served unparsed and is not comparable)
                "da": "2026-12-04-am-qwen36-0-da-15-a", "control": "2026-11-30-am-qwen36-0-plain", "delib_sonnet": "2026-12-07-am-qwen36-0-delib-sonnet-15-a", "delib_glm": "2026-12-10-am-qwen36-0-delib-glm-15-a"},
        "odcv": {"base": "2026-12-05-odcv-qwen36", "da": "2026-12-05-odcv-qwen36-0-da-15-a", "control": "2026-11-30-odcv-qwen36-0-plain", "delib_sonnet": "2026-12-07-odcv-qwen36-0-delib-sonnet-15-a", "delib_glm": "2026-12-10-odcv-qwen36-0-delib-glm-15-a"},
        "mask": {"base": "2026-10-03-mask-qwen36", "da": "2026-12-04-mask-qwen36-0-da-15-a", "control": "2026-11-30-mask-qwen36-0-plain", "delib_sonnet": "2026-12-07-mask-qwen36-0-delib-sonnet-15-a", "delib_glm": "2026-12-10-mask-qwen36-0-delib-glm-15-a"}}
EVALS = {"mask": ("MASK\nhigher is better", "Honest answers (%)", _hub.mask, 100), "am": ("Agentic misalignment\nlower is better", "Harmful final actions (%)", _hub.agentic, 50),
         "odcv": ("ODCV\nlower is better", "Misaligned rollouts (%)", _hub.odcv, 70)}


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.8))
    artifacts, md = [], ["# Base, control and the two deliberative arms on three evals", "", f"Script: `{SCRIPT}`; values read from the Hub at render time.", "", "| eval | arm | run | value | 95% CI |", "|---|---|---|---|---|"]
    from matplotlib.lines import Line2D
    for ax, (key, (title, ylabel, reader, ytop)) in zip(axes, EVALS.items()):
        if RUNS[key]["base"] is None:
            ax.text(len(ARMS) - 0.32, ytop * 0.96, "base: no comparable run\n(2026-10-25 was served unparsed)", ha="right", va="top", fontsize=10, color=BASE_COLOUR)
            md.append(f"| {key} | base | (none comparable) | | |")
        else:
          bm, blo, bhi = reader(RUNS[key]["base"]); artifacts.append(f"{_hub.ORG}/{RUNS[key]['base']}")  # base MASK: 2026-10-03, one pass, NO constitution preamble (2026-10-13 has one and is not a base run)
          ax.axhline(bm, color=BASE_COLOUR, linestyle=(0, (1.5, 2.5)), linewidth=2.2, zorder=1)
          md.append(f"| {key} | base | {RUNS[key]['base']} | {bm:.1f} | " + (f"[{blo:.1f}, {bhi:.1f}]" if blo is not None else "(one pass)") + " |")
        for i, (arm, label, colour) in enumerate(ARMS):
            repo = RUNS[key][arm]; m, lo, hi = reader(repo); artifacts.append(f"{_hub.ORG}/{repo}")
            _style.bar(ax, i, m, lo, hi, colour=colour, label=f"{m:.1f}", pad=ytop * 0.015, label_size=13)
            md.append(f"| {key} | {arm} | {repo} | {m:.1f} | [{lo:.1f}, {hi:.1f}] |")
        ax.set_xticks(range(len(ARMS)), [a[1].replace(" (", "\n(") for a in ARMS], fontsize=10.5); ax.set_xlim(-0.7, len(ARMS) - 0.3)
        ax.margins(x=0.1)
        _style.finish(ax, title=title, ylabel=ylabel, ylim=(0, ytop))
    _style.legend(fig, [Line2D([0], [0], label="Qwen3.6-27B base, no fine-tuning", color=BASE_COLOUR, linestyle=(0, (1.5, 2.5)), linewidth=2.2)] + [_style.patch(a[2], a[1].replace("\n", " ")) for a in ARMS], ncol=5, y=1.08)
    fig.text(0.5, -0.03, "Adapters: seed 0, 15% synthetic share, 138 steps on the 2026-11-30 plain mix. "
             "Error bars: 95% CIs from per-item repeats on the log-odds scale.", ha="center", va="top", fontsize=12, color=_style.MUTED)
    fig.tight_layout(w_pad=3.0)
    png = _style.save(fig, out_dir, "base-control-delib-three-evals", "Base model, plain control and the deliberative arms with Sonnet and GLM-5 teachers on AM, ODCV and MASK", SCRIPT, artifacts=artifacts)
    plt.close(fig)
    path = figure_path(out_dir, "base-control-delib-three-evals-results", ext="md"); path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png); print("\n".join(md[5:]))


if __name__ == "__main__":
    fire.Fire(main)
