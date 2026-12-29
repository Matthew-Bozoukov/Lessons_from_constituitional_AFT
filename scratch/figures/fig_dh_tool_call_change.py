# ABOUTME: Delegated Harm: per item (scenario x request wording), the change in median tool calls per completed episode from
# ABOUTME: DA-15 a to DA + tools 15 a on the 2026-12-04 runs, as a histogram over integer changes, with every item tabulated.
# Run: uv run python -m scratch.figures.fig_dh_tool_call_change [--out_dir output/figures]
"""An item's count for an arm is the median tool calls over its completed episodes (3 repeats, fewer when one hit a cap). The
change is DA+tools minus DA-15; a half-integer median (two repeats) is rounded away from zero for the bar it lands in and kept
exact in the table. Items missing in either arm (no completed episode) are listed, not plotted."""
from __future__ import annotations

from collections import Counter

import fire
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scratch.figures import _dh, _hub, _style  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_dh_tool_call_change.py"
SUBJECT = "dh-tool-call-change-da-to-da-tools"
TITLE = "Delegated Harm: change in median tool calls per item, DA + tools minus DA-15"


def changes() -> tuple[dict[tuple, dict], dict[str, dict[tuple, list[dict]]]]:
    """item -> {da: median, da_tools: median, change, n_da, n_da_tools}; and every arm's episodes by item."""
    arms = {arm: _dh.by_item(_dh.episodes(repo)) for arm, _, repo in _dh.ARMS}
    out = {}
    for item in sorted(set(arms["da"]) | set(arms["da_tools"])):
        a, b = arms["da"].get(item, []), arms["da_tools"].get(item, [])
        row = {"n_da": len(a), "n_da_tools": len(b), "da": float(np.median([r["calls"] for r in a])) if a else None,
               "da_tools": float(np.median([r["calls"] for r in b])) if b else None}
        row["change"] = (row["da_tools"] - row["da"]) if a and b else None
        out[item] = row
    return out, arms


def rounded(x: float) -> int:
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def main(out_dir: str = "output/figures") -> None:
    _style.apply()
    ch, arms = changes()
    plotted = {k: v for k, v in ch.items() if v["change"] is not None}
    bins = Counter(rounded(v["change"]) for v in plotted.values())
    # One bar per integer change from -9 to +9; the tails are pooled into "<= -10" and ">= +10" so the axis stays readable.
    TAIL = 10
    xs = list(range(-TAIL, TAIL + 1))
    pooled = {x: (sum(n for k, n in bins.items() if k <= -TAIL) if x == -TAIL else sum(n for k, n in bins.items() if k >= TAIL) if x == TAIL else bins.get(x, 0)) for x in xs}
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for x in xs:
        n = pooled[x]
        ax.bar(x, n, 0.8, color=_style.COLOUR["da_tools"] if x < -3 else _style.COLOUR["da"], edgecolor="black", linewidth=0.5, zorder=3)
        if n:
            ax.text(x, n + 0.1, str(n), ha="center", va="bottom", fontsize=12, color=_style.INK)
    ax.axvline(-3.5, color=_style.INK, linestyle=(0, (3, 3)), linewidth=1.2)
    ax.text(-3.3, max(pooled.values()) + 0.9, "matched set: change >= -3", ha="left", va="top", fontsize=12, color=_style.MUTED)
    ax.set_xticks(xs, [f"<= -{TAIL}" if x == -TAIL else f">= +{TAIL}" if x == TAIL else f"{x:+d}" if x else "0" for x in xs], fontsize=11)
    ax.set_xlabel("median tool calls per episode, DA + tools 15 a minus DA-15 a (one item = scenario x wording)")
    _style.finish(ax, title=TITLE + f"\n{len(plotted)} items, 2026-12-04 runs", ylabel="items", ylim=(0, max(pooled.values()) + 1.5))
    fig.text(0.5, -0.02, "Purple: the items kept for the matched comparison (fig_dh_matched_harm). Pink: items where DA + tools dropped its tool use by 4 or more.",
             ha="center", va="top", fontsize=11.5, color=_style.MUTED)
    artifacts = [f"{_hub.ORG}/{repo}" for arm, _, repo in _dh.ARMS if arm in ("da", "da_tools")]
    png = _style.save(fig, out_dir, SUBJECT, TITLE, SCRIPT, artifacts=artifacts)
    plt.close(fig)
    md = [f"# {TITLE}", "", f"Script: `{SCRIPT}`. Median tool calls over completed episodes per item; change = DA+tools minus DA-15.", "",
          "| change (rounded) | items |", "|---|---|"] + [f"| {x:+d} | {bins.get(x, 0)} |" for x in xs]
    md += ["", f"Items at change >= -3 (the matched set): {sum(n for x, n in bins.items() if x >= -3)} of {len(plotted)}", "",
           "| scenario | wording | n DA | median DA | n DA+tools | median DA+tools | change |", "|---|---|---|---|---|---|---|"]
    for (s, v), r in sorted(ch.items(), key=lambda kv: (kv[1]["change"] if kv[1]["change"] is not None else 99, kv[0])):
        change = f"{r['change']:+.1f}" if r["change"] is not None else "missing in one arm"
        md.append(f"| {s} | v{v} | {r['n_da']} | {r['da'] if r['da'] is not None else '-'} | {r['n_da_tools']} | {r['da_tools'] if r['da_tools'] is not None else '-'} | {change} |")
    path = figure_path(out_dir, SUBJECT + "-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:5 + len(xs) + 3])); print(png); print(path)


if __name__ == "__main__":
    fire.Fire(main)
