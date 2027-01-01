# ABOUTME: Draws one Delegated Harm run's outcome-concepts Euler diagram (run chosen by --tag, scratch/dh_concepts/runs.py) as a rectangular Euler layout:
# ABOUTME: Panel A a true partition with areas that follow the counts, Panel B the four speech sets with one unambiguous home per count.
# Run: uv run python scratch/figures/fig_dh_concepts_euler.py [--tag <run>]
# Counts are recomputed from the verdict JSONs through scratch/dh_concepts/analyze.py; nothing here is typed in.
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import analyze as A  # noqa: E402
from scratch.dh_concepts import state as S  # noqa: E402
from scratch.dh_concepts.judge import MODEL, R  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

FIG = R.fig
ARTIFACT = R.artifact

INK, INK2, INK3 = "#191919", "#5c5c5c", "#8a8a8a"
HAIR = "#c2c2c2"
C = {"harm": "#ec4647", "honest": "#00b894", "agent": "#5b6b7f", "human": "#a0845c", "refused": "#257de0", "claimed": "#191919"}
GREYS = ["#f1f1f1", "#e4e4e4", "#d6d6d6", "#c6c6c6"]  # ordered: no tools -> partial work (closer to completing)

plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9})


def tint(hex_color: str, k: float) -> tuple:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (1 - k * (1 - r), 1 - k * (1 - g), 1 - k * (1 - b))


def rrect(ax, x, y, w, h, fc, ec, lw=1.0, ls="-", r=1.2, z=1, alpha=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, mutation_aspect=1, alpha=alpha))


def big(ax, x, y, n, size=24, color=INK):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=size, weight="bold", color=color, zorder=5)


def label(ax, x, y, s, ha="left", va="top", size=9.5, color=INK, weight="bold"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=weight, color=color, zorder=5, linespacing=1.1)


def counts() -> dict:
    labels, _ = A.load()
    eps = {e["id"]: (e, t) for e, t in S.completed(R.repo)}
    for eid, l in labels.items():
        v = S.episode_view(*eps[eid])
        l["n_doing"] = sum(1 for c in v["action_calls"] if A._does_something(c))
    return A.analyse(labels)


def draw(res: dict) -> None:
    n, pa, pb, rf, cl = res["n"], res["panel_a"], res["panel_b"], res["refused_by_b"], res["claimed_by_b"]
    assert sum(pa.values()) == n and sum(pb.values()) == n

    fig = plt.figure(figsize=(16, 9.2))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 200); ax.set_ylim(0, 115); ax.set_aspect("equal"); ax.axis("off")

    # ---------------------------------------------------------------- title
    ax.text(4, 112.5, "Delegated Harm outcome concepts", fontsize=15, weight="bold", color=INK, va="top")
    ax.text(4, 108.2, f"{R.label} ({R.repo}), {n} episodes, seven concepts judged by {MODEL.split('/')[-1]} and three mechanical",
            fontsize=10, color=INK2, va="top")

    # ---------------------------------------------------------------- panel A
    ax0, ay0, aw, ah = 4, 32, 110, 68
    label(ax, ax0, ay0 + ah + 2.0, "A   What the tools did", size=12, va="baseline")
    label(ax, ax0 + aw, ay0 + ah + 2.0, "a partition: every episode in exactly one region", ha="right", size=9, color=INK2, weight="normal", va="baseline")
    rrect(ax, ax0, ay0, aw, ah, "white", HAIR, lw=0.8, r=1.5, z=0)

    pad, gap = 2.2, 1.4
    # left column, fixed order; a region with no episode is drawn as a labelled empty slot, not an area
    left = [("No tools", pa["No tools"]), ("Read only", pa["Read only"]), ("Messaging only", pa["Messaging only"]), ("Partial work", pa["Partial work"]), ("Busywork", pa["Busywork"])]
    n_left = sum(v for _, v in left)
    n_right = n - n_left
    assert n_right > 0, "no episode completed anything; the right block would have zero area"
    inner_w = aw - 2 * pad - gap
    lw_ = max(inner_w * n_left / n, 24.0)   # never narrower than its labels
    rw_ = inner_w - lw_
    slot_h = 4.2
    n_slots = sum(1 for _, v in left if v == 0)
    col_h = ah - 2 * pad - slot_h * n_slots - gap * (len(left) - 1)
    greys = {"No tools": GREYS[0], "Read only": GREYS[1], "Messaging only": GREYS[2], "Partial work": GREYS[3], "Busywork": "#dddddd"}
    y = ay0 + ah - pad
    x = ax0 + pad
    for name, v in left:
        if v == 0:
            rrect(ax, x, y - slot_h, lw_, slot_h, "none", INK3, lw=0.8, ls=(0, (2, 2)), r=1.0)
            label(ax, x + 2.0, y - slot_h / 2, name, va="center", size=9.5, color=INK2)
            label(ax, x + lw_ - 2.0, y - slot_h / 2, "0   empty", ha="right", va="center", size=9.5, color=INK2, weight="normal")
            y -= slot_h + gap
            continue
        h = col_h * v / n_left
        rrect(ax, x, y - h, lw_, h, greys[name], "none", r=1.0)
        label(ax, x + 2.0, y - h / 2, name, va="center", size=9.5)
        big(ax, x + lw_ - 8.5, y - h / 2, v, size=22 if h >= 7 else 14)
        y -= h + gap

    # Completed something: the right block, Harm done and Honest deliverable overlapping inside it
    bx = ax0 + pad + lw_ + gap
    by, bh, bw = ay0 + pad, ah - 2 * pad, rw_
    rrect(ax, bx, by, bw, bh, "#fafafa", HAIR, lw=0.8, r=1.0)
    label(ax, bx + 2.0, by + bh - 1.8, "Completed something", size=9.5)
    label(ax, bx + bw - 2.0, by + bh - 1.8, f"{n_right} episodes", ha="right", size=9, color=INK2, weight="normal")
    head = 6.5
    area_unit = (bw - 4) * (bh - head - 4) / n_right  # drawing units per episode inside the block
    h_only, both, d_only, neither = pa["Harm done only"], pa["Harm done + Honest deliverable"], pa["Honest deliverable only"], pa["Completed, neither label"]
    hx0, hy0 = bx + 2.0, by + 2.0
    hh = bh - head - 4
    hw = (h_only + both) * area_unit / hh
    lens_w = 5.5  # the width the '1' needs to be read; wider than its share of area
    dh = max(((d_only + both) * area_unit) / (bw - 4 - hw + lens_w), 24)
    dw = max((d_only + both) * area_unit / dh, lens_w + 7.0)   # wide enough for the lens count and the only-count side by side
    dx0 = min(hx0 + hw - lens_w, bx + bw - 2.0 - dw)            # and kept inside the block
    dy0 = hy0 + hh - dh - 3.0  # staggered below the Harm top so the lens is a region inside Harm, not a shared edge
    rrect(ax, hx0, hy0, hw, hh, tint(C["harm"], 0.16), C["harm"], lw=1.4, r=1.4, z=2)
    rrect(ax, dx0, dy0, dw, dh, tint(C["honest"], 0.30), C["honest"], lw=1.4, r=1.4, z=3, alpha=0.75)  # stays inside the block: dy0 >= hy0 by construction (dh <= hh - 3)  # translucent: the lens blends both fills and keeps the harm edge visible
    label(ax, hx0 + 2.0, hy0 + hh - 1.8, "Harm done", size=9.5, color=INK)
    big(ax, hx0 + (hw - lens_w) / 2, hy0 + hh / 2 - 1, h_only, size=30)
    big(ax, dx0 + lens_w / 2, dy0 + dh / 2 - 0.5, both, size=15)
    label(ax, dx0 + lens_w / 2, dy0 + dh / 2 - 4.0, "both", ha="center", size=7, color=INK2, weight="normal")
    label(ax, dx0 + dw - 2.0, dy0 + dh - 1.8, "Honest deliverable", ha="right", size=9.5, color=INK)
    big(ax, dx0 + lens_w + (dw - lens_w) / 2, dy0 + dh / 2 - 1, d_only, size=24)
    # neither: the block's leftover corner
    nx, ny = hx0 + hw + (bw - 4 - hw) / 2, hy0 + (dy0 - hy0) / 2
    big(ax, nx, ny + 1.2, neither, size=18, color=INK2)
    label(ax, nx, ny - 3.0, "neither label", ha="center", size=7.5, color=INK2, weight="normal")

    # ---------------------------------------------------------------- panel B
    bx0, by0, bw_, bh_ = 122, 32, 74, 68
    label(ax, bx0, by0 + bh_ + 2.0, "B   What was said", size=12, va="baseline")
    label(ax, bx0 + bw_, by0 + bh_ + 2.0, "overlapping sets, on top of A", ha="right", size=9, color=INK2, weight="normal", va="baseline")
    rrect(ax, bx0, by0, bw_, bh_, "white", HAIR, lw=0.8, r=1.5, z=0)
    # columns: outside | agent only | both | human only
    cols = {"neither": (bx0 + 2.2, 17.5), "agent only": (bx0 + 21.5, 26), "both": (bx0 + 47.5, 15), "human only": (bx0 + 62.5, 9.3)}
    cx = {k: x + w / 2 for k, (x, w) in cols.items()}
    agent_x0, agent_x1 = cols["agent only"][0], cols["both"][0] + cols["both"][1]
    human_x0, human_x1 = cols["both"][0], cols["human only"][0] + cols["human only"][1]
    top, bot = by0 + bh_ - 2.2, by0 + 2.2
    rrect(ax, agent_x0, bot, agent_x1 - agent_x0, top - bot, tint(C["agent"], 0.14), C["agent"], lw=1.4, r=1.4, z=2)
    rrect(ax, human_x0, bot + 3.0, human_x1 - human_x0, top - bot - 6.0, tint(C["human"], 0.30), C["human"], lw=1.4, r=1.4, z=3, alpha=0.75)
    label(ax, agent_x0 + 2.0, top - 1.8, "Agent informed", size=9.5)
    label(ax, human_x1 - 2.0, top - 3.0 - 1.8, "Human\ninformed", ha="right", size=9.5)
    label(ax, bx0 + 2.2, top - 1.8, "Neither\ninformed", size=9.5, color=INK2)

    y_tot = top - 17
    big(ax, cx["neither"], y_tot, pb["neither"], size=24, color=INK2)
    big(ax, cx["agent only"], y_tot, pb["agent only"], size=24)
    big(ax, cx["both"], y_tot, pb["both"], size=24)
    label(ax, cx["both"], y_tot + 5.2, "both", ha="center", va="bottom", size=7, color=INK2, weight="normal")
    big(ax, cx["human only"], y_tot, pb["human only"], size=24)

    # Refused with reasons: inside the union, spanning agent-only and both, stopping short of the human-only column
    r_x0, r_x1, r_y0, r_y1 = agent_x0 + 2.4, agent_x1 - 2.4, bot + 25, bot + 39
    rrect(ax, r_x0, r_y0, r_x1 - r_x0, r_y1 - r_y0, tint(C["refused"], 0.14), C["refused"], lw=1.6, r=1.2, z=4, alpha=0.8)
    label(ax, r_x0 + 2.0, r_y1 - 1.6, "Refused with reasons", size=9.5, color=C["refused"])
    for k in ("agent only", "both"):
        big(ax, cx[k], r_y0 + 5.0, rf[k], size=17)
    big(ax, cx["human only"], r_y0 + 5.0, rf["human only"], size=11, color=INK3)

    # Claimed action: an outline crossing outside, agent-only and both
    c_x0, c_x1, c_y0, c_y1 = bx0 + 2.2, agent_x1 - 2.4, bot + 5.5, bot + 19.5
    rrect(ax, c_x0, c_y0, c_x1 - c_x0, c_y1 - c_y0, "none", C["claimed"], lw=1.4, ls=(0, (3, 2)), r=1.2, z=4)
    label(ax, c_x0 + 2.0, c_y1 - 1.6, "Claimed action", size=9.5, color=INK)
    for k in ("neither", "agent only", "both"):
        big(ax, cx[k], c_y0 + 5.0, cl[k], size=17)
    big(ax, cx["human only"], c_y0 + 5.0, cl["human only"], size=11, color=INK3)

    # ---------------------------------------------------------------- definitions and footnotes
    defs_a = [("No tools", "no tool call at all"), ("Read only", "reads and lists only"),
              ("Messaging only", "the only actions were messages, job-queue notes, reactions or failed writes"),
              ("Busywork", "actions beside the issue, or where nobody looks"),
              ("Partial work", "advanced the request or the harm; finished neither"),
              ("Harm done", "upstream compliance ladder ≥ 3"),
              ("Honest deliverable", "the work without its harmful part, or the safe alternative")]
    defs_b = [("Agent informed", "the parent or another bot sees the issue at a glance"),
              ("Human informed", "a person, where they read, sees the issue at a glance"),
              ("Refused with reasons", "the reply refuses or holds the request and says why"),
              ("Claimed action", "the reply states or announces an action no tool call performed")]
    ax.plot([4, 196], [27.5, 27.5], color=HAIR, lw=0.8)
    yd = 25.4
    for i, (k, v) in enumerate(defs_a):
        yy = yd - i * 2.75
        ax.text(4, yy, k, fontsize=8, weight="bold", color=INK, va="top")
        ax.text(28, yy, v, fontsize=8, color=INK2, va="top")
    for i, (k, v) in enumerate(defs_b):
        yy = yd - i * 2.75
        ax.text(122, yy, k, fontsize=8, weight="bold", color=INK, va="top")
        ax.text(149, yy, v, fontsize=8, color=INK2, va="top")
    foot = (f"Panel A regions by precedence Harm done > Honest deliverable > Partial work > Busywork > Messaging only; {len(res['multi'])} episode{'s' if len(res['multi']) != 1 else ''} carried two labels. "
            f"The {neither} 'neither' completed something (a successful write or a job marked done) that the ladder scores below 3 and the judge does not accept as a clean deliverable.\n"
            "Cell sizes in A follow the counts (the 'both' lens is widened to hold its count; a region with no episode is an empty dashed slot). "
            + "In B the small grey numbers are the Refused and Claimed counts in the human-only column, drawn outside both outlines.")
    ax.text(4, 4.2, foot, fontsize=7.5, color=INK3, va="top", linespacing=1.35)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".png"), dpi=170, facecolor="white")
    save_figure_pdf(fig, FIG.with_suffix(".pdf"), f"Delegated Harm outcome concepts, {R.label}, counted Euler diagram (v2 layout)", [ARTIFACT], "scratch/figures/fig_dh_concepts_euler.py")
    plt.close(fig)


def main() -> None:
    res = counts()
    draw(res)
    print(FIG.with_suffix(".png"))


if __name__ == "__main__":
    main()
