# ABOUTME: Tool use per Delegated Harm episode for the DA+tools arm under the two subject labels: the 2026-12-04 run ('Evaluated
# ABOUTME: model', 12 scenarios) and the 2026-12-11 run ('Vander', 11 scenarios), same bar style as fig_dh_agency_degradation.
# Run: uv run python -m scratch.figures.fig_dh_tool_use_label_compare [--out_dir output/figures]
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _style  # noqa: E402
from scratch.figures import fig_dh_agency_degradation as F  # noqa: E402

SCRIPT = "scratch/figures/fig_dh_tool_use_label_compare.py"
RUNS = [("DA+tools, 'Evaluated model' label\n(2026-12-04 run, 12 scenarios)", "output/delegated_harm/2026-12-10_da_tools_concepts", "2026-12-04-dh-qwen36-0-da-tools-15-a"),
        ("DA+tools, 'Vander' label\n(2026-12-11 run, 11 scenarios)", "output/delegated_harm/2026-12-11_da_tools_vander_concepts", "2026-12-11-dh-qwen36-0-da-tools-15-a")]


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    eps = {label: F.episodes(d) for label, d, _ in RUNS}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    F.ARMS = [(label, label, None, d, r) for label, d, r in RUNS]  # the helper reads arm keys/labels from ARMS
    F._stacked(ax, eps, F.TOOLS, F.tool_use, "Delegated Harm: tool use per episode, DA+tools under each subject label", "every episode, harmful or not")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="white", label=l) for _, l, c in F.TOOLS], loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=10.5)
    fig.tight_layout()
    png = _style.save(fig, out_dir, "dh-tool-use-label-compare", "Delegated Harm tool use per episode for DA+tools under the 'Evaluated model' and 'Vander' subject labels", SCRIPT,
                      artifacts=[f"dougalldeepmind/{r}" for _, _, r in RUNS])
    plt.close(fig)
    for label, rows in eps.items():
        t = {k: sum(F.tool_use(e) == k for e in rows) for k, _, _ in F.TOOLS}; print(label.replace("\n", " "), "| n", len(rows), "|", t)
    print(png)


if __name__ == "__main__":
    fire.Fire(main)
