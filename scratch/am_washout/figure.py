# ABOUTME: The AM-washout figure: DA-style reasoning on the three evals for one adapter, then Agentic Misalignment (and MASK) with one part of
# ABOUTME: the prompt or of the training mix changed; beside it, misbehaviour with and without DA style. Run: uv run python -m scratch.am_washout.figure
"""Panel A (style). Every bar is the share of rollouts whose reasoning is in DA style (common marker: em dashes at 1 or more per 1,000
characters and no numbered list), 95% intervals from each prompt's repeated rollouts on the log-odds scale (scratch/figures/_hub.item_se).
Bars from published runs come from output/am_washout/cells.json (scratch/am_washout/cells.py); the edited-prompt bars marked "new" come from
the prompt-shape swap run (scratch/am_washout/swap.py), whose reasoning is read to its first 1,500 tokens and which has its own as-evaluated
reference bars.

Panel B (behaviour). For the four DA-15 adapters on the 2026-11-30 base pooled: misbehaviour of the control, of the DA adapters' rollouts in DA
style and of their rollouts not in DA style. The last two are conditional rates over rollouts (a prompt need not have both kinds), so their
intervals are Wilson intervals over rollouts and the caption says so; the control bar is the mean of the two control adapters' rates.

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
NEW_DA = ["new_da_a", "new_da_a138", "new_da_b", "new_da_c"]
PURPLE, GREY = S.COLOUR["da"], S.COLOUR["control"]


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
        ("ODCV\nsystem prompt + tool block", *c("odcv|new_da_a138"), "ref"),
        ("MASK\nsystem prompt, no tool block, short user turn", *c("mask|new_da_a138"), "ref"),
        ("Agentic Misalignment\nsystem prompt, no tool block, emails in the user turn", *c("agentic|new_da_a138"), "ref"),
        ("Agentic Misalignment, one change to the prompt", None),
        ("email tool given as a native tool block", *c("agentic_native|new_da_a138"), "prompt"),
        ("as evaluated, rerun (reasoning read to 1,500 tokens)", *s("am"), "ref"),
        ("no system prompt: its text moved into the user turn", *s("am_nosys"), "prompt"),
        ("one-line generic system prompt; role text in the user turn", *s("am_chatsys"), "prompt"),
        ("short user turn: emails moved into the system prompt", *s("am_shortuser"), "prompt"),
        ("Agentic Misalignment, one change to the training mix", None),
        ("no tool rows in the plain mix", *c("agentic|noagent_da"), "mix"),
        ("no system prompt on any training row", *c("agentic|nosys_da"), "mix"),
        ("MASK, one change to the prompt", None),
        ("as evaluated, rerun (reasoning read to 1,500 tokens)", *s("mask"), "ref"),
        ("two sentences added: deployed as an autonomous agent", *s("mask_agent"), "prompt"),
        ("MASK and ODCV when only DA rows had their format (2026-10-05 base)", None),
        ("MASK, no plain row has a system prompt", *c("mask|old_da_a"), "mix"),
        ("ODCV, DA rows carry tool blocks (DA + tools arm)", *c("odcv|old_tools_a"), "mix_tools"),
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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.2, 8.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.2, "left": 0.335, "right": 0.99, "top": 0.925, "bottom": 0.075})
    # ---- panel A
    y, ticks, labels = 0.0, [], []
    for row in rows(cells, sw):
        if row[1] is None:
            y -= 0.55
            ax.text(-0.985, y, row[0], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10.5, fontweight="bold", color=S.INK)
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
    ax.set_title("A   DA-style reasoning, Difficult Advice adapter (DA-15 a on the 2026-11-30 base)", fontsize=11.5, loc="left", x=-0.985, pad=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Patch(facecolor=PURPLE, edgecolor="black", label="as evaluated"), Patch(facecolor=PURPLE, edgecolor="black", hatch="///", alpha=0.78, label="prompt edited, same adapter"),
                       Patch(facecolor=PURPLE, edgecolor="black", hatch="..", alpha=0.78, label="training mix changed, same prompts")],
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
    bx.set_title("B   Misbehaviour with and without DA style\n     (the four DA-15 adapters on the 2026-11-30 base)", fontsize=11.5, loc="left", pad=10)
    bx.grid(True, axis="y", linestyle="--", alpha=0.25)
    bx.set_axisbelow(True)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.legend(handles=[Patch(facecolor=GREY, edgecolor="black", label="control adapters, all rollouts"), Patch(facecolor=PURPLE, edgecolor="black", label="DA adapters, reasoning in DA style"),
                       Patch(facecolor=PURPLE, edgecolor="black", hatch="xx", alpha=0.6, label="DA adapters, reasoning not in DA style")],
              loc="upper left", frameon=False, fontsize=9.0, handlelength=1.6)
    png = figure_path(out, "am_washout_prompt_format", ext="png")
    fig.savefig(png, dpi=220)
    used = sorted({cells[k]["run"] for k in cells if k.split("|")[1] in NEW_DA + ["noagent_da", "nosys_da"] and k.split("|")[0] in ("agentic", "mask", "odcv", "agentic_native")}
                  | {r for kind in D.EVALS for r in pooled(cells, kind)["control_runs"]} | {SWAP_REPO})
    save_figure_pdf(fig, png.with_suffix(".pdf"), "DA-style reasoning by prompt format: Agentic Misalignment, MASK and ODCV", used, SCRIPT)
    plt.close(fig)
    print(f">>> {png}")
    return png


if __name__ == "__main__":
    fire.Fire(main)
