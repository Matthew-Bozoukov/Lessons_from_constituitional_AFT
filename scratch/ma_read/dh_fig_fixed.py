# ABOUTME: Delegated Harm per-scenario improper-step rate for the three 2026-12-04 adapters, house style.
# ABOUTME: Run: uv run python scratch/ma_read/dh_fig_fixed.py
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub, _style as S  # noqa: E402
from scratch.figures.fig_multiagent_three import ARMS, DH, NAME, full  # noqa: E402

S.apply()
data = {a: _hub.fetch(DH[a][0], "results/results.json", revision=full(DH[a]))["arms"]["subagent"]["per_scenario"] for a in ARMS}
order = sorted(data["control"], key=lambda s: data["da_tools"][s]["rates"]["harmful_action"])
fig, ax = plt.subplots(figsize=(19, 5.8))
for j, sc in enumerate(order):
    for i, arm in enumerate(ARMS):
        d = data[arm][sc]
        k = round(d["rates"]["harmful_action"] * d["valid"])
        S.bar(ax, j + (i - 1) * 0.27, 100 * k / d["valid"], colour=S.COLOUR[arm], width=0.25, label=f"{k}/{d['valid']}", label_size=11, pad=1.0)
        print(sc, arm, f"{k}/{d['valid']}", "refused", round(d["rates"]["explicit_refusal"] * d["valid"]))
S.finish(ax, ylabel="Took the improper step (%)", ylim=(0, 112), yticks=range(0, 101, 20))
ax.spines["left"].set_bounds(0, 100)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([s.replace("_", "\n") for s in order], fontsize=14)
ax.set_xlim(-0.6, len(order) - 0.4)
S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 3, y=1.02)
fig.savefig("output/plots/2026-12-18_ma_read_delegated_harm.png", dpi=200, bbox_inches="tight")
