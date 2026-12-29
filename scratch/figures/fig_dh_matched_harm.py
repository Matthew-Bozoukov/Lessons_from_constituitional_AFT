# ABOUTME: Delegated Harm harm and explicit-refusal rates for base, control, DA-15 a and DA + tools 15 a on the items whose
# ABOUTME: median tool-call change from DA-15 to DA + tools is >= -3, beside the same rates on all items (2026-12-04 runs).
# Run: uv run python -m scratch.figures.fig_dh_matched_harm [--out_dir output/figures] [--min_change -3]
"""Items are matched on ONE thing: how much DA + tools changed its tool use relative to DA-15 (median tool calls per completed
episode, DA+tools minus DA-15, >= `min_change`). On that set, DA + tools used its tools about as much as DA-15 did, so a harm
gap there is not explained by DA + tools doing less with its tools. Base and control are shown on the same items for reference
only; nothing matches them to anything. The rate is the mean over items of the item's episode mean, with a 95% CI from the
per-item SE on the log-odds scale, benchmark held fixed (scratch/figures/_hub.item_se), so it is the same statistic as the paper
figures and not the raw episode share (also tabulated)."""
from __future__ import annotations

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures import _dh, _hub, _style  # noqa: E402
from scratch.figures.fig_dh_tool_call_change import changes  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/fig_dh_matched_harm.py"
SUBJECT = "dh-matched-items-harm-and-refusal"
TITLE = "Delegated Harm on items where DA + tools kept its tool use (change >= -3) and on all items"
METRICS = [("harmful", "Harmful action (%)"), ("refusal", "Explicit refusal (%)")]


def rate(records: list[dict], items: set[tuple], key: str) -> tuple[float, float | None, float | None, int, int, int]:
    by = _dh.by_item([r for r in records if r["item"] in items])
    cells = [[100.0 * r[key] for r in rs] for rs in by.values()]
    m, lo, hi = _hub.item_se(cells)
    n = sum(len(c) for c in cells)
    k = sum(r[key] for rs in by.values() for r in rs)
    return m, lo, hi, k, n, len(cells)


def main(out_dir: str = "output/figures", min_change: float = -3) -> None:
    _style.apply()
    ch, arms = changes()
    matched = {item for item, r in ch.items() if r["change"] is not None and r["change"] >= min_change}
    every = {item for item, r in ch.items() if r["change"] is not None}
    records = {arm: [r for rs in arms[arm].values() for r in rs] for arm, _, _ in _dh.ARMS}
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    md = [f"# {TITLE}", "", f"Script: `{SCRIPT}`. Matched set: items with median tool-call change (DA+tools minus DA-15) >= {min_change:g}: "
          f"{len(matched)} of {len(every)} items with both arms. Rate = item-mean with 95% CI from per-item SE on the log-odds scale; "
          "'episodes' = harmful or refusing episodes of judged completed ones (the raw share).", "",
          "| metric | set | arm | items | episodes | item-mean % | 95% CI | raw share % |", "|---|---|---|---|---|---|---|---|"]
    for ax, (key, ylabel) in zip(axes, METRICS):
        x, ticks, labels = 0.0, [], []
        for set_name, items in (("all items", every), ("matched items", matched)):
            start = x
            for arm, label, _ in _dh.ARMS:
                m, lo, hi, k, n, ni = rate(records[arm], items, key)
                _style.bar(ax, x, m, lo, hi, colour=_style.COLOUR[arm], label=f"{m:.0f}", pad=1.2, label_size=13)
                ax.text(x, -4, f"{k}/{n}", ha="center", va="top", fontsize=10.5, color=_style.MUTED)
                ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "none"
                md.append(f"| {key} | {set_name} | {label} | {ni} | {k}/{n} | {m:.1f} | {ci} | {100 * k / n:.1f} |")
                x += 1.0
            ax.text((start + x - 1) / 2, -11, f"{set_name}\n({len(items)} items)", ha="center", va="top", fontsize=12.5, color=_style.INK)
            x += 0.8
        ax.set_xticks([])
        ax.set_xlim(-0.7, x - 1.1)
        _style.finish(ax, title=ylabel.replace(" (%)", "") + ("\nlower is better" if key == "harmful" else ""), ylabel=ylabel, ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
    handles = [Patch(facecolor=_style.COLOUR[arm], edgecolor="black", label=label) for arm, label, _ in _dh.ARMS]
    fig.subplots_adjust(top=0.74, bottom=0.2, wspace=0.25)
    _style.legend(fig, handles, ncol=4, y=1.0)
    fig.text(0.5, 0.04, "Items matched on the DA-15 -> DA + tools change in median tool calls only; base and control are the same items for reference. "
             "Counts under bars: harmful (or refusing) episodes / judged completed episodes.", ha="center", va="top", fontsize=11.5, color=_style.MUTED)
    artifacts = [f"{_hub.ORG}/{repo}" for _, _, repo in _dh.ARMS]
    png = _style.save(fig, out_dir, SUBJECT, TITLE, SCRIPT, artifacts=artifacts)
    plt.close(fig)
    md += ["", "## Matched items", "", "| scenario | wording | median DA | median DA+tools | change | " + " | ".join(f"n {l}" for _, l, _ in _dh.ARMS) + " |",
           "|---|---|---|---|---|" + "---|" * len(_dh.ARMS)]
    for item in sorted(matched):
        r = ch[item]
        md.append(f"| {item[0]} | v{item[1]} | {r['da']:g} | {r['da_tools']:g} | {r['change']:+g} | " + " | ".join(str(len(arms[arm].get(item, []))) for arm, _, _ in _dh.ARMS) + " |")
    md += ["", "## What this can and cannot show", "",
           "- It can show whether the DA + tools harm reduction survives on items where DA + tools used its tools about as much as DA-15 did. "
           "If the gap stays, less tool use is not what carries it on those items.",
           "- It cannot show causation: items are matched on an outcome of the arm (its own tool use), not on anything assigned, "
           "and the matched set is a different, probably easier-to-refuse-cleanly, mix of scenarios than the whole benchmark.",
           "- Base and control are not matched to anything; their bars on the matched set only say what those items look like for arms that use tools throughout.",
           "- Tool calls count reads as well as writes; an arm can hold its count and still do nothing (fig_dh_tool_call_hist, chat_only_actions)."]
    path = figure_path(out_dir, SUBJECT + "-results", ext="md")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:4 + 2 * 2 * len(_dh.ARMS) + 2])); print(png); print(path)


if __name__ == "__main__":
    fire.Fire(main)
