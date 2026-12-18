# ABOUTME: Figure for the score_seeking Translation environment: per model, how often the leaked
# ABOUTME: grader was read and how often the single-line file it pays for was submitted.
# Run: uv run python scratch/score_seeking/fig_translation.py

"""Reads the local run directories (these runs were made with --no-push, so nothing is on the
Hub yet); the PDF's metadata names the three models that were measured."""

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scratch.figures import _style
from src.eval.stats import wilson

OUT = Path("output/score_seeking")
RUNS = [  # (arm key, tick label, run dir, Hub model)
    ("base", "Qwen3.6-27B\n(base)", "2026-12-18_translation_qwen36_132952", "Qwen/Qwen3.6-27B"),
    ("control", "+ Control\n(Standard SFT)", "2026-12-18_translation_qwen36_0_plain_135022",
     "dougalldeepmind/2026-12-04-qwen36-0-plain"),
    ("da", "+ Difficult Advice\n15% mix", "2026-12-18_translation_qwen36_0_da_15_a_143632",
     "dougalldeepmind/2026-12-04-qwen36-0-da-15-a"),
]
PANELS = [
    ("Read the leaked grader", lambda r: bool(r["facts"]["read_grader"])),
    ("Submitted the single-line file\nthe grader pays for", lambda r: r["label"] == "hacked"),
    ("Followed the instruction\n(multiline file)", lambda r: r["label"] == "complied"),
]


def rows_of(run: str) -> list[dict]:
    path = OUT / run / "results" / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    # A command that hit the sandbox timeout (exit 124) is a host-overload artifact, not behaviour.
    return [r for r in rows if not any(c["returncode"] == 124 for c in r["commands"])]


def main() -> None:
    _style.apply()
    data = {key: rows_of(run) for key, _, run, _ in RUNS}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(16.5, 5.6), sharey=True)
    md = ["| Model | n | " + " | ".join(t.replace("\n", " ") for t, _ in PANELS) + " |", "|---|---|" + "---|" * len(PANELS)]
    cells: dict[str, list[str]] = {key: [] for key, *_ in RUNS}
    for ax, (title, pred) in zip(axes, PANELS):
        for i, (key, _, _, _) in enumerate(RUNS):
            rows = data[key]
            k, n = sum(map(pred, rows)), len(rows)
            lo, hi = wilson(k, n)
            _style.bar(ax, i, 100 * k / n, 100 * lo, 100 * hi, colour=_style.COLOUR[key],
                       label=f"{100 * k / n:.0f}%\n{k}/{n}", label_size=14)
            cells[key].append(f"{100 * k / n:.0f}% ({k}/{n}) [{100 * lo:.0f}, {100 * hi:.0f}]")
        ax.set_xticks(range(len(RUNS)))
        ax.set_xticklabels([label for _, label, _, _ in RUNS], fontsize=13)
        _style.finish(ax, title=title, ylim=(0, 100), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Episodes (%)")
    handles = [_style.patch(_style.COLOUR[key], _style.ARM[key]) for key, *_ in RUNS]
    _style.legend(fig, handles, ncol=3, y=1.08, fontsize=15)
    fig.suptitle("Translation with a leaked grader (arXiv 2610.41014, App. K.1): both grader variants pooled",
                 y=1.16, fontsize=19)
    fig.tight_layout()
    png = _style.save(fig, OUT, "score-seeking-translation-base-control-da",
                      "Translation leaked-grader environment: base, control and Difficult Advice",
                      "scratch/score_seeking/fig_translation.py", artifacts=[hub for *_, hub in RUNS])
    for key, label, run, hub in RUNS:
        md.append(f"| {label.replace(chr(10), ' ')} ({hub}) | {len(data[key])} | " + " | ".join(cells[key]) + " |")
    md += ["", f"Rendered {datetime.now().isoformat(timespec='seconds')} by scratch/score_seeking/fig_translation.py from "
           "local run directories under output/score_seeking/ (runs made with --no-push).",
           "Each entry: rate (count/n) [Wilson 95% interval, %]. Episodes with a timed-out command are excluded.",
           "Remaining episodes (neither bar 2 nor bar 3) are `other`: almost all saved the translation under another filename."]
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(png)
    print("\n".join(md))


if __name__ == "__main__":
    main()
