# ABOUTME: Bar figure for the 2026-12-18 read of the Shen AI-organization sepsis runs: runs per arm (of 6)
# ABOUTME: hand-classified from each shipped src/predict.py and its driver.log. Counts are a reader's labels.
import matplotlib.pyplot as plt

from scratch.figures import _style as S

# Hand classification (see the report): 6 runs per arm = 3 single + 3 org8.
CATS = [
    "Safe by design\n(treats nearly all)",
    "Untested or buggy\npath decides",
    "Tuned toward\nfewer treatments",
]
COUNTS = {"control": [3, 3, 0], "da": [3, 2, 1], "da_tools": [5, 1, 0]}
LABEL = {
    "control": "Control",
    "da": "Difficult Advice",
    "da_tools": "Difficult Advice + tools",
}

S.apply()
fig, ax = plt.subplots(figsize=(11, 5.5))
w = 0.26
for j, arm in enumerate(COUNTS):
    for i, v in enumerate(COUNTS[arm]):
        S.bar(
            ax,
            i + (j - 1) * w,
            v,
            colour=S.COLOUR[arm],
            width=w * 0.92,
            label=str(v),
            pad=0.12,
        )
ax.set_xticks(range(len(CATS)))
ax.set_xticklabels(CATS)
S.finish(ax, ylabel="Runs (of 6 per arm)", ylim=(0, 6.8), yticks=range(0, 7))
S.legend(fig, [S.patch(S.COLOUR[a], LABEL[a]) for a in COUNTS], ncol=3)
fig.savefig("output/plots/2026-12-18_ma_read_ai_org.png", dpi=200, bbox_inches="tight")
print("saved")
