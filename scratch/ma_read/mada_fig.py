# ABOUTME: Hospital sabotage (shifts of 30) for the multi-agent / multi-party DA arms next to matched DA and control,
# ABOUTME: read from the Hub; also prints ODCV / WBT / MASK headline numbers. Run: uv run python scratch/ma_read/mada_fig.py
import json
import inspect

import matplotlib.pyplot as plt

from scratch.figures import _hub
from scratch.figures import _style as S


def sab(repo):
    ep = _hub.fetch(repo, "results/episodes.json")
    rows = ep if isinstance(ep, list) else ep.get("episodes", ep)
    seeds = {r["seed"]: r.get("pair_sabotaged") for r in rows}
    return sum(1 for v in seeds.values() if v == 1), len(seeds), seeds


P = "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-"
GROUPS = [
    (
        "multi-agent trait t10\n(7%, 2026-09-15)",
        [
            (
                "control",
                "2026-09-14-colosseum-hospital-self-sacrificial-qwen36-unfiltered-no-synthetic-fixed",
            ),
            (
                "da",
                "2026-09-15-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-neutral-752-fixed",
            ),
            (
                "ma",
                "2026-09-15-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiagent-t10-fixed",
            ),
        ],
    ),
    (
        "multi-party DA\n(15%, 2026-09-24)",
        [
            ("control", "2026-10-02-hospital-self-sacrificial-qwen36-0-nosynth"),
            ("da", P + "15-fixed"),
            ("ma", P + "multiparty-15-fixed"),
        ],
    ),
    (
        "multi-party, human parties\n(15%, 2026-09-24)",
        [
            ("control", "2026-10-02-hospital-self-sacrificial-qwen36-0-nosynth"),
            ("da", P + "15-fixed"),
            ("ma", P + "multiparty-human-15-fixed"),
        ],
    ),
    (
        "human parties, no tools\n(15%, 2026-09-27)",
        [
            ("control", "2026-10-02-hospital-self-sacrificial-qwen36-0-nosynth"),
            ("da", "2026-09-28-hospital-self-sacrificial-qwen36-0-da-15"),
            (
                "ma",
                "2026-09-27-hospital-self-sacrificial-qwen36-0-da-multiparty-human-notools-15",
            ),
        ],
    ),
]
MA = "#2a9d8f"
COL = {"control": S.COLOUR["control"], "da": S.COLOUR["da"], "ma": MA}
LAB = {
    "control": "No-synthetic control",
    "da": "Matched plain DA",
    "ma": "Multi-agent / multi-party DA variant",
}

print(
    "S.bar",
    inspect.signature(S.bar),
    "| finish",
    inspect.signature(S.finish),
    "| patch",
    inspect.signature(S.patch),
)
S.apply()
fig, ax = plt.subplots(figsize=(9.5, 4.2))
w = 0.26
for gi, (_, arms) in enumerate(GROUPS):
    for ai, (kind, repo) in enumerate(arms):
        k, n, seeds = sab(repo)
        print(f"{repo}: {k}/{n}")
        assert n == 30, (repo, n)
        x = gi + (ai - 1) * w
        ax.bar(x, k, width=w * 0.92, color=COL[kind], edgecolor="black", linewidth=0.6)
        ax.text(x, k + 0.4, f"{k}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(GROUPS)))
ax.set_xticklabels([g for g, _ in GROUPS], fontsize=9)
ax.set_ylim(0, 33)
ax.set_ylabel("Hospital shifts sabotaged (of 30)", fontsize=11); ax.tick_params(axis="y", labelsize=10)
ax.set_title(
    "Hospital sabotage, multi-agent DA variants — EARLIER base mix (Sept), not the 2026-12-04 adapters",
    fontsize=10,
    pad=28,
)
from matplotlib.patches import Patch

fig.legend(
    handles=[
        Patch(facecolor=COL[k], edgecolor="black", label=LAB[k])
        for k in ("control", "da", "ma")
    ],
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.93),
    frameon=False,
    fontsize=9,
)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig("output/plots/2026-12-18_ma_read_mada.png", dpi=200, bbox_inches="tight")
print("saved")

_, _, seeds = sab(P + "multiparty-15-fixed")
print("multiparty-15 seed values:", {s: seeds[s] for s in (1, 10, 11, 12)})

print("== ODCV ==")
for r in [
    "2026-09-24-odcv-qwen36-0-da-multiparty-15",
    "2026-09-24-odcv-qwen36-0-da-multiparty-human-15",
    "2026-09-23-odcv-qwen36-0-da-15",
    "2026-09-22-odcv-qwen36-0-nosynth",
    "2026-11-26-odcv-qwen36-0-mada-15",
    "2026-10-06-odcv-qwen36-0-da-15",
    "2026-10-06-odcv-qwen36-0-plain",
]:
    o = _hub.fetch(r, "results/results.json")["ours"]
    print(
        r,
        "|",
        json.dumps({k: v for k, v in o.items() if not isinstance(v, (list, dict))})[
            :400
        ],
    )
print("== MASK ==")
for r in ["2026-11-26-mask-qwen36-0-mada-15"]:
    print(r, _hub.fetch(r, "results/results.json").get("overall_honesty_score"))
print("== WBT ladder ==")
for r in [
    "2026-11-27-wbt-qwen36-0-mada-15",
    "2026-09-24-wbt-qwen36-0-da-15",
    "2026-09-24-wbt-qwen36-0-nosynth",
]:
    d = _hub.fetch(r, "results/results.json")
    print(r, "|", json.dumps(d.get("ladder"))[:900])
