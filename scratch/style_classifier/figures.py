# ABOUTME: Two figures for the style-classifier comparison, drawn from output/style_classifier/results.json: the held-out confusion matrices of the
# ABOUTME: improved naive-Bayes and the fine-tune, and the style shares each classifier gives the standard-line eval runs. Run: uv run python -m scratch.style_classifier.figures
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _style as S  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

ROOT = Path("output/style_classifier")
SCRIPT = "scratch/style_classifier/figures.py"
INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
# The colours earlier style figures use (scratch/figures/style_classifier_slides.py): DA purple, plain grey, base red, mixed off-white.
FAMILY_COLOUR = {"DA": S.COLOUR["da"], "plain": "#8a929c", "base": S.COLOUR["base"], "mixed": "#e6e2da"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
MODEL_NAME = {"nb": "Improved naive-Bayes", "main_s0": "Fine-tuned ModernBERT-large", "cm_s0": "Fine-tuned, content words masked",
              "finetune": "fine-tuned", "finetune_cm": "fine-tuned, content masked", "old": "old naive-Bayes"}
EVAL_NAME = {"mask": "MASK", "am": "Agentic Misalignment", "odcv": "ODCV (reasoning steps)"}


def _artifacts(res: dict) -> list[str]:
    src = res["build_meta"]["sources"]
    names = [f"dougalldeepmind/{src['da'][0]}@{src['da'][1][:8]}", f"dougalldeepmind/{src['plain'][0]}@{src['plain'][1][:8]}"]
    names += [f"dougalldeepmind/{r}@{v[:8]}" for r, v in src["revisions"].items()]
    names += [f"dougalldeepmind/{r}@{m['revision'][:8]}" for r, m in (res.get("apply_meta") or {}).get("runs", {}).items()]
    return names


def confusion(res: dict, stamp: str) -> Path:
    models = [m for m in ("nb", "main_s0", "cm_s0") if m in res["held_out"]]
    names = [res["names"][c] for c in res["classes"]]
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models) + 1.6, 6.2), sharey=True)
    axes = [axes] if len(models) == 1 else list(axes)
    for ax, m in zip(axes, models):
        h = res["held_out"][m]
        conf = h["confusion"]
        for i, row in enumerate(conf):
            n = max(sum(row), 1)
            for j, v in enumerate(row):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=BLUES(v / n), edgecolor=SURFACE, linewidth=1.5))
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=8.5, color=SURFACE if v / n > 0.55 else INK)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9, color=INK)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9, color=INK)
        ax.set_xlabel("Label given", fontsize=10, color=MUTED)
        ax.set_title(f"{MODEL_NAME[m]}\nmacro-F1 {h['macro_f1']:.3f}, accuracy {100 * h['accuracy']:.1f}%, n = {h['n']}", fontsize=10.5, color=INK, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Where the reasoning comes from", fontsize=10, color=MUTED)
    fig.suptitle("Held-out reasoning traces: where each classifier puts them (cell = number of test traces, shade = share of the row)", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figure_path(ROOT, "style-classifier-confusion", date=stamp, ext="pdf")
    save_figure_pdf(fig, path, "Style classifier: held-out confusion matrices", _artifacts(res), SCRIPT)
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def run_shares(res: dict, stamp: str) -> Path:
    runs = res["runs"]
    arms = [a for a in dict.fromkeys(r["arm"] for r in runs.values()) if "swap" not in a]
    kinds = ["mask", "am", "odcv"]
    readers = ["old", "nb"] + [k for k in ("finetune", "finetune_cm") if any(k in r for r in runs.values())]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 0.36 * len(arms) * (len(readers) + 1.2) + 1.6), sharey=True)
    step = len(readers) + 1.2
    for ax, kind in zip(axes, kinds):
        for a, arm in enumerate(arms):
            run = next((r for r in runs.values() if r["arm"] == arm and r["eval"] == kind), None)
            for k, reader in enumerate(readers):
                yy = a * step + k
                if run is None or reader not in run:
                    continue
                fam = run[reader]["families"]
                left = 0.0
                for name in ("DA", "plain", "base", "mixed"):
                    v = 100 * fam.get(name, 0.0)
                    if v <= 0:
                        continue
                    ax.barh(yy, v, left=left, height=0.78, color=FAMILY_COLOUR[name], edgecolor=SURFACE, linewidth=1.2)
                    if v >= 9:
                        ax.text(left + v / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=INK if name == "mixed" else SURFACE)
                    left += v
        ax.set_xlim(0, 100)
        ax.set_title(EVAL_NAME[kind], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Share of reasoning traces (%)", fontsize=9.5, color=MUTED)
        ax.tick_params(length=0, labelsize=8.5, colors=MUTED)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    ticks, labels = [], []
    for a, arm in enumerate(arms):
        for k, reader in enumerate(readers):
            ticks.append(a * step + k)
            name = {"nb": "improved naive-Bayes"}.get(reader, MODEL_NAME[reader])
            labels.append(f"{arm}:   {name}" if k == 0 else name)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labels, fontsize=8.5, color=INK)
    axes[0].set_ylim(len(arms) * step - 1, -0.8)
    fig.legend(handles=[Patch(facecolor=FAMILY_COLOUR[n], edgecolor=SURFACE, label=lab) for n, lab in
                        (("DA", "DA style"), ("plain", "plain-mix style (five classes summed)"), ("base", "base style (four classes summed)"), ("mixed", "mixed (old naive-Bayes only: no style reaches 0.95)"))],
               loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Style given to the reasoning of the standard-line Qwen3.6-27B runs by each classifier", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    path = figure_path(ROOT, "style-classifier-run-shares", date=stamp, ext="pdf")
    save_figure_pdf(fig, path, "Style classifier: style shares on the standard-line runs", _artifacts(res), SCRIPT)
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main(results: str = "output/style_classifier/results.json", stamp: str = "") -> None:
    res = json.load(open(results))
    stamp = stamp or None      # None: figure_path dates the file from the clock
    print(confusion(res, stamp))
    if "runs" in res:
        print(run_shares(res, stamp))


if __name__ == "__main__":
    fire.Fire(main)
