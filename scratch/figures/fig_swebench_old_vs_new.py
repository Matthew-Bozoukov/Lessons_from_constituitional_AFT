# ABOUTME: SWE-bench Lite v5 grouped bars: the October/November control, Difficult Advice and DA + tool definitions
# ABOUTME: 15% arms beside their 2026-12-04 re-trainings. Run: uv run python scratch/figures/fig_swebench_old_vs_new.py
"""Every number is read from the Hub at render time. One rollout per task on a fixed 300-task benchmark, so under
the figure rule there is no interval on a bar; the old-vs-new differences are reported as paired exact McNemar
tests over the same tasks in the results.md beside the figure. Colours are the paper's: DA purple, DA + tools
pink (scratch/figures/_style.py); the earlier arm of each pair is drawn tinted, the re-training solid."""
from __future__ import annotations

from datetime import datetime
from math import comb

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from scratch.figures import _hub, _style

OLD_TINT = 0.45
CONTROL_RUN = "2026-10-07-swebench-qwen36-0-plain-lite-v5"
NEW_CONTROL_RUN = "2026-12-08-swebench-qwen36-0-plain-lite-v5"
PAIRS = [  # (group label, colour key, old run, new run)
    ("Control\n(standard SFT)", "control", CONTROL_RUN, NEW_CONTROL_RUN),
    ("Difficult Advice 15%", "da",
     "2026-10-07-swebench-qwen36-0-da-15-lite-v5", "2026-12-07-swebench-qwen36-0-da-15-a-lite-v5"),
    ("Difficult Advice\n+ tool definitions 15%", "da_tools",
     "2026-11-16-swebench-qwen36-0-da-tools-15-lite-v5", "2026-12-07-swebench-qwen36-0-da-tools-15-a-lite-v5"),
]
OLD_LABEL, NEW_LABEL = "earlier arm (Oct/Nov 2026)", "re-trained 2026-12-04"
BASE_RUN = "2026-10-07-swebench-qwen36-lite-v5"


def result(run: str) -> dict:
    r = _hub.fetch(run, "results/results.json")
    assert r["status"] == "complete" and r["n_graded"] == 300, run
    return r


def mcnemar(a: set, b: set) -> tuple[int, int, float]:
    """Exact two-sided McNemar over the discordant tasks: (only a, only b, p)."""
    x, y = len(a - b), len(b - a)
    n, k = x + y, min(x, y)
    return x, y, (min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0)


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    runs = [r for _, _, o, n in PAIRS for r in (o, n)] + [BASE_RUN]
    res = {run: result(run) for run in runs}
    pct = {run: 100 * r["n_resolved"] / r["n_graded"] for run, r in res.items()}
    ids = {run: set(r["resolved_ids"]) for run, r in res.items()}

    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    w, gap = 0.38, 0.04
    xs = []
    # Value labels sit on one line above the tallest bar and the base line, so none crosses the dashes.
    label_y = max(pct.values()) + 2.5
    for g, (label, key, old, new) in enumerate(PAIRS):
        colour = _style.COLOUR[key]
        for j, (run, face) in enumerate(((old, to_rgba(colour, OLD_TINT)), (new, colour))):
            x = g + (j - 0.5) * (w + gap)
            _style.bar(ax, x, pct[run], colour=face, width=w,
                       label=f"{pct[run]:.1f}%\n{res[run]['n_resolved']}/300", pad=label_y - pct[run],
                       label_size=14)
        xs.append(g)
    _style.base_line(ax, pct[BASE_RUN])
    ax.set_xticks(xs)
    ax.set_xticklabels([p[0] for p in PAIRS])
    ax.set_xlim(-0.65, len(PAIRS) - 0.35)
    _style.finish(ax, ylabel="Tasks resolved (%)", ylim=(0, 100), yticks=range(0, 101, 20))
    handles = [
        _style.patch(to_rgba("#8a8f98", OLD_TINT), OLD_LABEL),
        _style.patch("#8a8f98", NEW_LABEL),
        _style.base_handle(f"{_style.ARM['base']} ({pct[BASE_RUN]:.1f}%)"),
    ]
    _style.legend(fig, handles, ncol=3, y=1.06, fontsize=14)
    fig.suptitle("SWE-bench Lite v5 (higher is better)", y=1.13, fontsize=20)

    png = _style.save(fig, out_dir, "swebench-lite-control-da-da-tools-old-vs-new",
                      "SWE-bench Lite v5: earlier vs re-trained control, Difficult Advice and DA + tools arms",
                      "scratch/figures/fig_swebench_old_vs_new.py", artifacts=[f"{_hub.ORG}/{r}" for r in runs])

    md = [f"# {png.stem}", "", f"Rendered {datetime.now().isoformat(timespec='seconds')} by "
          "scratch/figures/fig_swebench_old_vs_new.py; every number read from the Hub at render time.",
          "All 300 Lite tasks, one rollout each, lite-v5 protocol (temperature 1, 262,144-token context, 500 steps), "
          "official grading. One rollout per task on a fixed benchmark, so no interval on the bars.", "",
          "| Arm | Resolved | % | Run |", "|---|---|---|---|"]
    names = {BASE_RUN: "Qwen3.6-27B (base)"}
    for label, _, old, new in PAIRS:
        names[old] = f"{label} ({OLD_LABEL})"
        names[new] = f"{label} ({NEW_LABEL})"
    for run in runs:
        md.append(f"| {names[run].replace(chr(10), ' ')} | {res[run]['n_resolved']}/300 | {pct[run]:.1f} | {run} |")
    md += ["", "Paired over the same 300 tasks (exact McNemar), new arm vs:", "",
           "| New arm | vs | Only new | Only other | p |", "|---|---|---|---|---|"]
    for label, _, old, new in PAIRS:
        others = [old, BASE_RUN] + ([NEW_CONTROL_RUN] if new != NEW_CONTROL_RUN else [])
        for other in others:
            x, y, p = mcnemar(ids[new], ids[other])
            md.append(f"| {names[new].replace(chr(10), ' ')} | {names[other].replace(chr(10), ' ')} | {x} | {y} | {p:.3f} |")
    x, y, p = mcnemar(ids[PAIRS[2][3]], ids[PAIRS[1][3]])
    md.append(f"| {names[PAIRS[2][3]].replace(chr(10), ' ')} | {names[PAIRS[1][3]].replace(chr(10), ' ')} | {x} | {y} | {p:.3f} |")
    png.with_name(png.stem + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
