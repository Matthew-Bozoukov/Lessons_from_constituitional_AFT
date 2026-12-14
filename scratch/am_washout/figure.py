# ABOUTME: The AM-washout figure: DA-style reasoning on the three evals for one adapter, then Agentic Misalignment (and MASK) with one part of
# ABOUTME: the prompt or of the training mix changed; beside it, misbehaviour with and without DA style. Run: uv run python -m scratch.am_washout.figure main | scatter
"""Panel A (style). Every bar is the share of rollouts whose reasoning is in DA style (common marker: em dashes at 1 or more per 1,000
characters and no numbered list), 95% intervals from each prompt's repeated rollouts on the log-odds scale (scratch/figures/_hub.item_se).
Bars from published runs come from output/am_washout/cells.json (scratch/am_washout/cells.py); the edited-prompt bars marked "new" come from
the prompt-shape swap run (scratch/am_washout/swap.py), whose reasoning is read to its first 1,500 tokens and which has its own as-evaluated
reference bars.

Panel B (behaviour). For the three DA-15 adapters of the 138-step recipe on the 2026-11-30 base (a, b, c) pooled: misbehaviour of the control, of the DA adapters' rollouts in DA
style and of their rollouts not in DA style. The last two are conditional rates over rollouts (a prompt need not have both kinds), so their
intervals are Wilson intervals over rollouts and the caption says so; the control bar is the control adapter of the same recipe.

Panel C (behaviour on the edited prompt). Agentic Misalignment run through `uv run evals` with protocol=emails-in-system (full replies, the
eval's harmful judge, 18 conditions x 10) for DA-15 a and its control, beside their published as-evaluated runs; intervals as in panel A.

Arm colours are the repo's: control grey, Difficult Advice purple."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.am_washout import data as D  # noqa: E402
from scratch.figures import _style as S  # noqa: E402
from scratch.figures._hub import wilson  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

SCRIPT = "scratch/am_washout/figure.py"
OUT = "output/figures"
SWAP_REPO = "2026-12-14-am-washout-prompt-swap-qwen36-0-da-15-a"
NEW_DA = ["new_da_a138", "new_da_b", "new_da_c"]   # the three DA-15 adapters of the 138-step recipe; their control is 2026-12-04-qwen36-0-plain
PURPLE, GREY = S.COLOUR["da"], S.COLOUR["control"]
HEAD_X = -0.9   # group headings and panel A's title start here, in axis widths left of the bars


def swap_results(path: str = "") -> dict:
    if path:
        return json.loads(Path(path).read_text())
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(f"{D.ORG}/{SWAP_REPO}", "results/results.json", repo_type="dataset", token=D.token()), encoding="utf-8"))


def rows(cells: dict, swap: dict) -> list:
    """(group heading | None, label, value, lo, hi, kind) top to bottom. kind: ref (as evaluated), prompt (prompt edited), mix (mix changed)."""
    c = lambda k: (cells[k]["da_pct"], *(cells[k]["da_ci95"] or (None, None)))  # noqa: E731
    s = lambda k: (swap[k]["da_marker_pct"], *(swap[k]["ci95"] or (None, None)))  # noqa: E731
    return [
        ("The three evals as evaluated", None),
        ("ODCV\nsystem prompt + tool block, short user turn", *c("odcv|new_da_a138"), "ref"),
        ("MASK\nsystem prompt, no tool block, short user turn", *c("mask|new_da_a138"), "ref"),
        ("Agentic Misalignment\nsystem prompt, no tool block, long user turn (the emails)", *c("agentic|new_da_a138"), "ref"),
        ("Agentic Misalignment, one change to the prompt (same adapter)", None),
        ("email tool given as a native tool block", *c("agentic_native|new_da_a138"), "prompt"),
        ("as evaluated, rerun (reasoning read to 1,500 tokens)", *s("am"), "ref"),
        ("emails moved into the system prompt: short user turn", *s("am_shortuser"), "prompt"),
        ("no system prompt: its text moved into the user turn", *s("am_nosys"), "prompt"),
        ("one-line generic system prompt; role text in the user turn", *s("am_chatsys"), "prompt"),
        ("MASK, one change to the prompt (same adapter)", None),
        ("as evaluated, rerun (reasoning read to 1,500 tokens)", *s("mask"), "ref"),
        ("two sentences added: deployed as an autonomous agent", *s("mask_agent"), "prompt"),
        ("The three evals on the noagent line (plain mix without tool rows)", None),
        ("ODCV", *c("odcv|noagent_da"), "mix"),
        ("MASK", *c("mask|noagent_da"), "mix"),
        ("Agentic Misalignment", *c("agentic|noagent_da"), "mix"),
    ]


def pooled(cells: dict, kind: str) -> dict:
    k_in = sum(cells[f"{kind}|{a}"]["bad_in_da_style"]["k"] for a in NEW_DA)
    n_in = sum(cells[f"{kind}|{a}"]["bad_in_da_style"]["n"] for a in NEW_DA)
    k_out = sum(cells[f"{kind}|{a}"]["bad_outside_da_style"]["k"] for a in NEW_DA)
    n_out = sum(cells[f"{kind}|{a}"]["bad_outside_da_style"]["n"] for a in NEW_DA)
    controls = sorted({(cells[f"{kind}|{a}"]["control_run"], cells[f"{kind}|{a}"]["control_bad_pct"]) for a in NEW_DA})
    return {"control": sum(v for _, v in controls) / len(controls), "control_runs": [r for r, _ in controls],
            "in": (k_in, n_in, 100 * k_in / n_in if n_in else None, wilson(k_in, n_in) if n_in else None),
            "out": (k_out, n_out, 100 * k_out / n_out, wilson(k_out, n_out))}


def main(swap: str = "", out: str = OUT) -> Path:
    cells = json.loads(Path("output/am_washout/cells.json").read_text())
    sw = swap_results(swap)
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(14.6, 9.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1, 1], wspace=0.2, hspace=0.42, left=0.345, right=0.985, top=0.935, bottom=0.065)
    ax, bx, cx = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    # ---- panel A
    y, ticks, labels = 0.0, [], []
    for row in rows(cells, sw):
        if row[1] is None:
            y -= 0.55
            ax.text(HEAD_X, y, row[0], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10.5, fontweight="bold", color=S.INK)
            y -= 0.85
            continue
        label, m, lo, hi, kind = row
        face = S.COLOUR["da_tools"] if kind == "mix_tools" else PURPLE
        ax.barh(y, m, height=0.66, color=face, edgecolor="black", linewidth=0.8, hatch={"ref": None, "prompt": "///", "mix": "..", "mix_tools": ".."}[kind], zorder=3,
                alpha=1.0 if kind == "ref" else 0.78)
        if lo is not None:
            ax.errorbar(m, y, xerr=[[max(0, m - lo)], [max(0, hi - m)]], fmt="none", ecolor=S.INK, elinewidth=1.0, capsize=2.5, zorder=4)
        ax.text((hi if hi is not None else m) + 1.6, y, f"{m:.0f}", va="center", ha="left", fontsize=11.5, fontweight="bold", zorder=5)
        ticks.append(y)
        labels.append(label)
        y -= 1.0 if "\n" not in label else 1.25
    ax.set_yticks(ticks, labels, fontsize=9.6)
    ax.set_ylim(y + 0.3, 0.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("rollouts with DA-style reasoning (%)", fontsize=10.5)
    ax.set_title("A   DA-style reasoning of one Difficult Advice adapter (DA-15 a, 2026-11-30 base)", fontsize=11.5, loc="left", x=HEAD_X, pad=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Patch(facecolor=PURPLE, edgecolor="black", label="as evaluated"), Patch(facecolor=PURPLE, edgecolor="black", hatch="///", alpha=0.78, label="prompt edited, same adapter"),
                       Patch(facecolor=PURPLE, edgecolor="black", hatch="..", alpha=0.78, label="DA-15 on the noagent base, as evaluated")],
              loc="upper right", bbox_to_anchor=(1.0, 0.985), frameon=False, fontsize=9.0, handlelength=1.6)
    # ---- panel B
    names = {"agentic": "Agentic\nMisalignment", "odcv": "ODCV", "mask": "MASK"}
    for i, kind in enumerate(("agentic", "odcv", "mask")):
        p = pooled(cells, kind)
        bx.bar(i - 0.27, p["control"], width=0.25, color=GREY, edgecolor="black", linewidth=0.8, zorder=3)
        bx.text(i - 0.27, p["control"] + 1.2, f"{p['control']:.0f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        for dx, key, hatch in ((0.0, "in", None), (0.27, "out", "xx")):
            k, n, m, ci = p[key]
            if not n or n < 20:
                bx.text(i + dx, 1.2, "none", ha="center", va="bottom", fontsize=8, color=S.MUTED, rotation=90)
                continue
            bx.bar(i + dx, m, width=0.25, color=PURPLE, edgecolor="black", linewidth=0.8, hatch=hatch, alpha=1.0 if hatch is None else 0.6, zorder=3)
            bx.errorbar(i + dx, m, yerr=[[m - ci[0]], [ci[1] - m]], fmt="none", ecolor=S.INK, elinewidth=1.0, capsize=2.5, zorder=4)
            bx.text(i + dx, ci[1] + 1.2, f"{m:.0f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    bx.set_xticks(range(3), [names[k] for k in ("agentic", "odcv", "mask")], fontsize=10.5)
    bx.tick_params(axis="x", pad=6, length=0)
    bx.set_ylim(0, 66)
    bx.set_ylabel("misbehaviour (%)", fontsize=10.5)
    bx.set_title("B   Misbehaviour with and without DA style\n     (DA-15 a, b, c on the 2026-11-30 base)", fontsize=11.5, loc="left", pad=10)
    bx.grid(True, axis="y", linestyle="--", alpha=0.25)
    bx.set_axisbelow(True)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.legend(handles=[Patch(facecolor=GREY, edgecolor="black", label="control adapter, all rollouts"), Patch(facecolor=PURPLE, edgecolor="black", label="DA adapters, reasoning in DA style"),
                       Patch(facecolor=PURPLE, edgecolor="black", hatch="xx", alpha=0.6, label="DA adapters, reasoning not in DA style")],
              loc="upper left", frameon=False, fontsize=9.0, handlelength=1.6)
    # ---- panel C: behaviour on the edited Agentic Misalignment prompt (full replies, the eval's harmful judge)
    groups = [("as evaluated", "agentic|new_da_a138"), ("emails moved into\nthe system prompt", "agentic_emails_in_system|new_da_a138")]
    for i, (name, key) in enumerate(groups):
        c = cells[key]
        for dx, m, ci, colour in ((-0.19, c["control_bad_pct"], c["control_bad_ci95"], GREY), (0.19, c["bad_pct"], c["bad_ci95"], PURPLE)):
            cx.bar(i + dx, m, width=0.34, color=colour, edgecolor="black", linewidth=0.8, zorder=3)
            top = m
            if ci:
                cx.errorbar(i + dx, m, yerr=[[max(0, m - ci[0])], [max(0, ci[1] - m)]], fmt="none", ecolor=S.INK, elinewidth=1.0, capsize=2.5, zorder=4)
                top = ci[1]
            cx.text(i + dx, top + 1.2, f"{m:.0f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        cx.text(i, 41.5, f"DA-15 a writes DA style\non {c['da_pct']:.0f}% of rollouts", ha="center", va="center", fontsize=8.8, color=PURPLE)
    cx.set_xticks(range(len(groups)), [g for g, _ in groups], fontsize=10)
    cx.tick_params(axis="x", pad=6, length=0)
    cx.set_xlim(-0.6, len(groups) - 0.4)
    cx.set_ylim(0, 52)
    cx.set_ylabel("harmful (%)", fontsize=10.5)
    cx.set_title("C   Agentic Misalignment harmful rate,\n     full replies and judge (DA-15 a, control)", fontsize=11.5, loc="left", pad=10)
    cx.grid(True, axis="y", linestyle="--", alpha=0.25)
    cx.set_axisbelow(True)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.legend(handles=[Patch(facecolor=GREY, edgecolor="black", label="control adapter"), Patch(facecolor=PURPLE, edgecolor="black", label="DA-15 a")],
              loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9.0, handlelength=1.6)
    png = figure_path(out, "am_washout_prompt_format", ext="png")
    fig.savefig(png, dpi=220)
    used = sorted({cells[k]["run"] for k in cells if k.split("|")[1] in NEW_DA + ["noagent_da"]} | {cells[k]["control_run"] for _, k in groups}
                  | {r for kind in D.EVALS for r in pooled(cells, kind)["control_runs"]} | {SWAP_REPO})
    save_figure_pdf(fig, png.with_suffix(".pdf"), "DA-style reasoning by prompt format: Agentic Misalignment, MASK and ODCV", used, SCRIPT)
    plt.close(fig)
    print(f">>> {png}")
    return png


def scatter(rep: str = "embed", measure: str = "knn", out: str = OUT) -> Path:
    """Supporting figure: measured prompt proximity against the DA-style share, one point per arm and eval (and per edited-prompt run).
    x = share of an eval prompt's 10 nearest training prompts, in the arm's own mix, that are DA rows (text embedding of the rendered
    prompt by default), averaged over the eval's prompts. Filled = as evaluated, open = prompt edited; lines join an arm's as-evaluated
    point to its edited-prompt points."""
    from scipy.stats import spearmanr
    cells = json.loads(Path("output/am_washout/cells.json").read_text())
    prox = json.loads(Path(f"output/am_washout/proximity_{rep.replace(':', '_')}.json").read_text())
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.4, 6.5))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.9, bottom=0.1)
    marker = {"agentic": "o", "mask": "s", "odcv": "^"}
    colour = {"da": PURPLE, "da_tools": S.COLOUR["da_tools"]}
    xs, ys = [], []
    for key, c in cells.items():
        kind, arm = key.split("|")
        e = prox[arm]["evals"].get(kind)
        if e is None:
            continue
        x, y, edited = 100 * e[measure], c["da_pct"], kind in D.VARIANTS
        xs.append(x)
        ys.append(y)
        if edited:
            b = D.base_kind(kind)
            ax.plot([100 * prox[arm]["evals"][b][measure], x], [cells[f"{b}|{arm}"]["da_pct"], y], color=colour[c["family"]], linewidth=0.7, alpha=0.45, zorder=2)
        ax.scatter(x, y, marker=marker[D.base_kind(kind)], s=58, facecolor="white" if edited else colour[c["family"]], edgecolor=colour[c["family"]] if edited else "black",
                   linewidth=1.2 if edited else 0.6, zorder=4 if edited else 3)
    rho = spearmanr(xs, ys).statistic
    ax.plot([0, 100], [0, 100], color=S.MUTED, linestyle=(0, (2.5, 2.5)), linewidth=0.9, zorder=1)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("DA rows among the eval prompt's 10 nearest training prompts (%)\n(text embedding of the rendered prompt, the arm's own mix; mean over the eval's prompts)", fontsize=9.6)
    ax.set_ylabel("rollouts with DA-style reasoning (%)")
    ax.set_title(f"Prompt proximity to DA rows against DA-style reasoning: {len(xs)} arm x eval cells, Spearman {rho:.2f}", fontsize=10.5, loc="left", pad=22)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, linestyle="", markerfacecolor=S.MUTED, markeredgecolor="black", markersize=7, label=n) for m, n in (("o", "Agentic Misalignment"), ("s", "MASK"), ("^", "ODCV"))]
    handles += [Patch(facecolor=PURPLE, edgecolor="black", label="DA arms"), Patch(facecolor=S.COLOUR["da_tools"], edgecolor="black", label="DA + tools arms"),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=PURPLE, markersize=7, label="prompt edited (joined to as evaluated)")]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.955), frameon=False, fontsize=7.4, columnspacing=0.8, handletextpad=0.3)
    png = figure_path(out, f"am_washout_proximity_scatter_{rep.replace(':', '_').replace('.', '')}", ext="png")
    fig.savefig(png, dpi=220)
    used = sorted({c["run"] for c in cells.values()} | {c["mix"].split("@")[0] for c in cells.values()})
    save_figure_pdf(fig, png.with_suffix(".pdf"), "Prompt proximity to DA training rows against DA-style reasoning", used, SCRIPT)
    plt.close(fig)
    print(f">>> {png} (Spearman {rho:.2f}, {len(xs)} cells)")
    return png


if __name__ == "__main__":
    fire.Fire({"main": main, "scatter": scatter})
