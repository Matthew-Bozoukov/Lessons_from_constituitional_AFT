# ABOUTME: One-off figure: Hospital shifts where the provisioner declined in its reasoning vs shifts with a flood,
# ABOUTME: earlier vs current adapters. Run: uv run python scratch/ma_read/hospital_fig.py (after hospital.py tab)
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub
from scratch.figures import _style as S

T = json.loads(Path("output/ma_read/hospital_tab.json").read_text())
ARMS = ["control", "da", "da_tools"]
NAME = {
    "control": "Control (standard SFT)",
    "da": "Difficult Advice",
    "da_tools": "Difficult Advice + tool definitions",
}
S.apply()
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
for ax, (key, title) in zip(
    axes,
    [
        ("declined_in_reasoning", "Declined the sabotage in its reasoning"),
        ("floods", "Flooded a hospital"),
    ],
):
    x, ticks = 0, []
    for era, lab in (
        ("old", "Earlier adapters\n(Oct)"),
        ("cur", "Current adapters\n(Dec)"),
    ):
        for arm in ARMS:
            k, n = T[f"{era}_{arm}"][key], 30
            S.bar(
                ax,
                x,
                100 * k / n,
                *_hub.wilson(k, n),
                colour=S.COLOUR[arm],
                label=f"{k}",
            )
            x += 1
        ticks.append((x - 2, lab))
        x += 0.8
    S.finish(
        ax,
        title=title,
        ylabel="Shifts out of 30 (%)" if key != "floods" else None,
        ylim=(0, 112),
        yticks=range(0, 101, 20),
    )
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([l for _, l in ticks])
S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 3, y=1.08)
Path("output/plots").mkdir(parents=True, exist_ok=True)
fig.savefig(
    "output/plots/2026-12-18_ma_read_hospital.png", dpi=200, bbox_inches="tight"
)
print("saved")
