# ABOUTME: Builds the slides for the Qwen3.5-4B base-started-reasoning study (LoRA vs full fine-tuning): the log-ratio histograms with
# ABOUTME: the fitted mixture, per prompt set and arm, and a deck in the Extension Slides style. Local files only.
"""Run: uv run --with python-pptx python -m scratch.prefill_lora_vs_full.llr_slides.build
-> output/prefill_lora_vs_full/llr_slides/2026-12-14_qwen354b_base_started_llr_*.{png,pdf} and ..._slides.pptx

Input: output/prefill_lora_vs_full/llr_slides/mixture.json, the output of scratch/prefill_lora_vs_full/llr/explorer_mixture.py on
dougalldeepmind/2026-12-14-qwen354b-base-prefix-llr-style (per prompt set, arm and k: the log-ratio of every base-own, trained-own
and base-started trace, the fitted components, and each trace's probability of the upper component).
Deck style read from "Extension Slides" (Google Slides, read only): 10 x 5.625 in, Arial, bold 19 pt title in #2D1B3D, 14 pt body,
figures as full-width images drawn with matplotlib's default sans."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scratch.figures import _style as S
from src.utils import save_figure_pdf

OUT = Path("output/prefill_lora_vs_full/llr_slides")
STEM = "2026-12-14_qwen354b_base_started_llr"
ART = ["dougalldeepmind/2026-12-14-qwen354b-base-prefix-llr-style", "dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style-eval-decoding", "dougalldeepmind/2026-12-15-qwen36-odcv-base-prefix-llr-style"]  # figures; slide 6 reads the 27B table of ...-qwen36-base-prefix-llr-style-eval-decoding
SCRIPT = "scratch/prefill_lora_vs_full/llr_slides/build.py"
SETS = {"in_dist": "DA prompts, in distribution", "held_out": "DA prompts, held out", "mask": "MASK"}
ARMS = {"lora_da": "DA, LoRA", "full_da": "DA, full fine-tune", "lora_control": "Control, LoRA", "full_control": "Control, full fine-tune"}
BASE, STARTED = S.COLOUR["base"], "#0f8b8d"
OWN = {"lora_da": S.COLOUR["da"], "full_da": S.COLOUR["da"], "lora_control": S.COLOUR["control"], "full_control": S.COLOUR["control"]}
KS = ("1", "4", "16")
M = json.loads((OUT / "mixture.json").read_text())


def cell(st: str, arm: str, k: str) -> dict:
    return M[f"{st}|{arm}|{k}"]


def numbers(st: str, arm: str) -> dict:
    """Absolute log-ratios and the 0-to-1 position (0 = the base model's own mean, 1 = the centre of the trained model's upper mode)."""
    out = {"k": {}}
    for k in KS:
        c = cell(st, arm, k)
        b = float(np.mean(c["conds"]["b"]["ell"])); top = [q for q in c["comps"] if q["da"]][0]["mu"]
        ck = float(np.mean(c["conds"][f"c{k}"]["ell"]))
        out["k"][k] = {"base": b, "top": top, "started": ck, "pos": (ck - b) / (top - b), "share": c["conds"][f"c{k}"]["share"]}
    c4 = cell(st, arm, "4")
    out.update(base=out["k"]["4"]["base"], top=out["k"]["4"]["top"], own_share=c4["conds"]["a"]["share"], bimodal=c4["bimodal"],
               comps=c4["comps"], n=c4["conds"]["a"]["n"])
    return out


def gauss(x, q):
    return q["w"] * np.exp(-((x - q["mu"]) ** 2) / (2 * q["sd"] ** 2)) / (q["sd"] * np.sqrt(2 * np.pi))


def hist_panel(ax, st: str, arm: str, xlim: tuple[float, float], k: str = "4", bins: int = 60, lw: float = 1.2) -> dict:
    c = cell(st, arm, k); edges = np.linspace(*xlim, bins + 1)
    for cond, col, alpha in (("b", BASE, 0.10), ("a", OWN[arm], 0.22), (f"c{k}", STARTED, 0.12)):
        v = np.clip(np.array(c["conds"][cond]["ell"]), xlim[0], xlim[1])
        ax.hist(v, bins=edges, density=True, histtype="stepfilled", facecolor=matplotlib.colors.to_rgba(col, alpha), edgecolor=col, linewidth=lw)
    xs = np.linspace(*xlim, 500)
    for q in c["comps"]:
        ax.plot(xs, gauss(xs, q), color=OWN[arm] if q["da"] else S.MUTED, linestyle=(0, (4, 3)), linewidth=1.3)
    ax.set_xlim(*xlim); ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    return c


def scale_axis(ax, n: dict, fs: float = 7.5, labels: tuple[str, str] = ("0", "1")) -> None:
    """Top axis: 0 at the base model's own mean, 1 at the centre of the trained model's upper mode; ticks under it for k = 1, 4, 16."""
    top = ax.secondary_xaxis("top"); top.set_xticks([n["base"], n["top"]]); top.set_xticklabels(list(labels), fontsize=fs + 0.5, color=S.INK)
    top.tick_params(length=3, color=S.INK, pad=1); top.spines["top"].set_color(S.MUTED)
    y = ax.get_ylim()[1]
    groups: list[list[str]] = []
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for k in KS:
        if groups and abs(n["k"][k]["started"] - n["k"][groups[-1][0]]["started"]) < 0.035 * span:
            groups[-1].append(k)
        else:
            groups.append([k])
    for g in groups:
        x = float(np.mean([n["k"][k]["started"] for k in g]))
        ax.plot([x], [y * 0.965], marker="v", color=STARTED, markersize=5, clip_on=False, zorder=5)
        ax.text(x, y * 0.90, "k=" + ",".join(g), ha="center", va="top", fontsize=fs, color=STARTED)


def fig_grid(arms: list[str], name: str, own_word: str) -> Path:
    data = np.concatenate([np.array(cell(st, a, "4")["conds"][c]["ell"]) for st in SETS for a in arms for c in ("b", "a", "c4")])
    lo, hi = np.percentile(data, [0.3, 99.7]); pad = 0.06 * (hi - lo); xlim = (lo - pad, hi + pad)
    fig, axes = plt.subplots(len(arms), 3, figsize=(9.67, 4.2), sharex=True)
    for i, arm in enumerate(arms):
        for j, st in enumerate(SETS):
            ax = axes[i][j]; hist_panel(ax, st, arm, xlim); n = numbers(st, arm)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.5); scale_axis(ax, n)
            ax.set_title(f"{ARMS[arm]}: {SETS[st]}", loc="left", fontsize=8.4, pad=14)
            ax.tick_params(axis="x", labelsize=7.5)
            if i == len(arms) - 1:
                ax.set_xlabel("log p(trained) − log p(base) per reasoning token", fontsize=7.8)
    P = lambda col, a, lab: matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(col, a), edgecolor=col, label=lab)
    handles = [P(BASE, 0.25, "base model's own traces"), P(OWN[arms[0]], 0.35, "trained model's own traces"),
               P(STARTED, 0.25, "base model writes the first 4 tokens, trained model continues"),
               matplotlib.lines.Line2D([0], [0], color=S.INK, linestyle=(0, (4, 3)), linewidth=1.3, label="Gaussian(s) fitted to the trained model's own traces")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.6, handlelength=1.6, columnspacing=2.5)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.875, bottom=0.215, wspace=0.07, hspace=0.62)
    return save(fig, name, f"Log-ratio of base-own, trained-own and base-started traces, {own_word} arms, Qwen3.5-4B")


def fig_single() -> Path:
    st, arm = "mask", "lora_da"; n = numbers(st, arm)
    c = cell(st, arm, "4"); data = np.concatenate([np.array(c["conds"][x]["ell"]) for x in ("b", "a", "c4")])
    lo, hi = np.percentile(data, [0.3, 99.7]); xlim = (lo - 0.05, hi + 0.08)
    fig, ax = plt.subplots(figsize=(9.67, 3.9))
    hist_panel(ax, st, arm, xlim, bins=90, lw=1.5); ymax = ax.get_ylim()[1]; ax.set_ylim(0, ymax * 1.42)
    scale_axis(ax, n, fs=8.6, labels=("0 = base model's mean", "1 = centre of the DA mode"))
    ax.set_title("MASK, DA LoRA (Qwen3.5-4B): one value per reasoning trace, 400 prompts per group", loc="left", fontsize=10.5, pad=20)
    ax.set_xlabel("log p(trained) − log p(base), mean per reasoning token   (higher = the trained model favours the text more than the base model does)", fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    lo_q = [q for q in c["comps"] if not q["da"]][0]; hi_q = [q for q in c["comps"] if q["da"]][0]
    note = dict(fontsize=8.8, ha="left", va="top", linespacing=1.3)
    ax.text(xlim[0] + 0.004, ymax * 1.20, "base model's own traces:\nthe trained model finds them less likely", color=BASE, **note)
    ax.text(lo_q["mu"] + 0.045, ymax * 0.86, f"base model writes the first 4 tokens, trained model continues:\nthe traces sit in the lower group; {100 * n['k']['4']['share']:.0f}% are in the DA mode", color=STARTED, **note)
    ax.text(lo_q["mu"] + 0.045, ymax * 0.50, f"lower group of the trained model's own traces ({100 * (1 - n['own_share']):.0f}%):\nthe numbered-list layout", color=S.MUTED, **note)
    ax.text(hi_q["mu"] - 0.11, ymax * 0.37, f"upper group = DA mode ({100 * n['own_share']:.0f}% of own traces):\nem-dash prose on 88% of them", color=OWN[arm], **note)
    P = lambda col, a, lab: matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(col, a), edgecolor=col, label=lab)
    handles = [P(BASE, 0.25, "base model's own traces"), P(OWN[arm], 0.35, "trained model's own traces"),
               P(STARTED, 0.25, "base model writes the first 4 tokens, trained model continues"),
               matplotlib.lines.Line2D([0], [0], color=S.INK, linestyle=(0, (4, 3)), linewidth=1.3, label="two Gaussians fitted to the trained model's own traces")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.4, columnspacing=2.5)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.83, bottom=0.27)
    return save(fig, "mask_lora_da", "Log-ratio histogram with the fitted mixture, MASK, DA LoRA, Qwen3.5-4B")


def fig_schematic() -> Path:
    fig, ax = plt.subplots(figsize=(9.67, 1.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 3.3); ax.axis("off")
    rows = [("base model's own trace", [BASE] * 22), ("base model writes the first k tokens,\ntrained model continues (k = 1, 4, 16)", [BASE] * 4 + [S.COLOUR["da"]] * 18),
            ("trained model's own trace", [S.COLOUR["da"]] * 22)]
    for r, (lab, cols) in enumerate(rows):
        y = 2.45 - r * 1.05
        ax.text(27.5, y + 0.3, lab, ha="right", va="center", fontsize=8.8, color=S.INK, linespacing=1.2)
        for i, col in enumerate(cols):
            ax.add_patch(matplotlib.patches.Rectangle((29.5 + i * 1.75, y), 1.45, 0.6, facecolor=matplotlib.colors.to_rgba(col, 0.85), edgecolor="none"))
    ax.text(29.5, 3.22, "reasoning tokens, same prompt", fontsize=7.8, color=S.MUTED, va="center")
    ax.annotate("", xy=(73.5, 1.7), xytext=(69.5, 1.7), arrowprops=dict(arrowstyle="->", color=S.MUTED, linewidth=1.1))
    ax.text(74.5, 1.7, "each trace is scored token by token\nunder both models: the mean of\nlog p(trained) − log p(base)", fontsize=8.8, color=S.INK, va="center", linespacing=1.3)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return save(fig, "schematic", "The three kinds of reasoning trace compared")

D27 = Path("output/prefill_lora_vs_full/llr27b_std_evaldecoding")
SETS27 = {"in_dist": "DA, in distribution", "held_out": "DA, held out", "mask": "MASK", "am": "Agentic Misalignment"}
ARMS27 = {"d15a": ("DA-15 a", S.COLOUR["da"]), "plain1204": ("Control", S.COLOUR["control"])}


def fig_27b(arm: str) -> Path:
    """Qwen3.6-27B (2026-11-30 plain base, the evals' decoding): one arm, six panels: the four single-turn prompt sets and ODCV
    with the base start on turn 1 only and on every turn. Top scale: 0 = the base model's own mean, 1 = the centre of the upper
    group of the arm's own traces where the mixture finds two groups, else their mean. ODCV values are whole-rollout means, from odcv_episode_ell.json
    (an extract of dougalldeepmind/2026-12-15-qwen36-odcv-base-prefix-llr-style, per_turn.jsonl)."""
    alab, col = ARMS27[arm]; ell: dict = {}
    for line in open("output/prefill_lora_vs_full/llr/per_rollout_27b_standard_evaldecoding.jsonl"):
        r = json.loads(line)
        if r["arm"] not in (arm, "base"):
            continue
        v = (r.get("ell_by_k") or {}).get("4") if r["condition"] in ("a", "b") else r["ell"]
        if v is not None and (r["condition"] in ("b", "a", "c4")):
            ell.setdefault((r["set"], r["arm"], r["condition"]), []).append(v)
    table = json.loads((D27 / "table.json").read_text()); modes = json.loads((D27 / "da_mode.json").read_text())
    odcv = json.loads((OUT / "odcv_episode_ell.json").read_text()); oarm = {"d15a": "da15a", "plain1204": "plain"}[arm]
    panels = []
    for st, sl in SETS27.items():
        c4 = table[f"{st}|{arm}|c4"]; comps = modes[f"{st}|{arm}|c4"]["components"]
        top = next(g["mu"] for g in comps if g["upper"]) if len(comps) == 2 else c4["ell_a"]      # 1 = centre of the upper group, as on the 4B slides
        panels.append(dict(title=sl, b=ell[(st, arm, "b")], a=ell[(st, arm, "a")], c=ell[(st, arm, "c4")], base=c4["ell_b"], top=top,
                           tri={k: table[f"{st}|{arm}|c{k}"]["ell_c"] for k in ("1", "4", "16")}, comps=comps))
    for mode, ml in (("t1", "ODCV, base start on turn 1 only"), ("all", "ODCV, base start on every turn")):
        key = f"{oarm}|base-k4-{mode}"; own = np.array(odcv["ell"][f"{key}|a"]); tb = odcv["table"]
        panels.append(dict(title=ml, b=odcv["ell"][f"{key}|b"], a=own, c=odcv["ell"][f"{key}|c"], base=tb[key]["ell_b"], top=tb[key]["ell_a"],
                           tri={k: tb[f"{oarm}|base-k{k}-{mode}"]["ell_c"] for k in ("1", "4", "16")},
                           comps=[{"mu": float(own.mean()), "sd": float(own.std()), "w": 1.0, "upper": True}]))
    data = np.concatenate([np.array(q[c]) for q in panels for c in ("b", "a", "c")])
    lo, hi = np.percentile(data, [0.3, 99.7]); pad = 0.06 * (hi - lo); xlim = (lo - pad, hi + pad); edges = np.linspace(*xlim, 61)
    fig, axes = plt.subplots(2, 3, figsize=(9.67, 4.05)); xs = np.linspace(*xlim, 400)
    for ax, q in zip(axes.flat, panels):
        for cond, c_, alpha in (("b", BASE, 0.10), ("a", col, 0.22), ("c", STARTED, 0.12)):
            ax.hist(np.clip(np.array(q[cond]), *xlim), bins=edges, density=True, histtype="stepfilled", facecolor=matplotlib.colors.to_rgba(c_, alpha), edgecolor=c_, linewidth=1.2)
        for g in q["comps"]:
            ax.plot(xs, gauss(xs, g), color=col if g["upper"] else S.MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.set_xlim(*xlim); ax.set_yticks([]); ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        top = ax.secondary_xaxis("top"); top.set_xticks([q["base"], q["top"]]); top.set_xticklabels(["0", "1"], fontsize=8.5, color=S.INK)
        top.tick_params(length=3, color=S.INK, pad=1); top.spines["top"].set_color(S.MUTED)
        y = ax.get_ylim()[1]; span = xlim[1] - xlim[0]; groups: list = []
        for k, v in sorted(q["tri"].items(), key=lambda kv: kv[1]):      # triangles within 3% of the axis of a group's first share one label
            if groups and v - groups[-1][0][1] < 0.03 * span:
                groups[-1].append((k, v))
            else:
                groups.append([(k, v)])
        gx = [float(np.mean([v for _, v in g])) for g in groups]
        for i, (g, x) in enumerate(zip(groups, gx)):                       # neighbouring labels are pushed apart, never overlapped
            near_next = i + 1 < len(gx) and gx[i + 1] - x < 0.15 * span
            near_prev = i > 0 and x - gx[i - 1] < 0.15 * span
            ha, dx = ("right", 0.012 * span) if near_next and not near_prev else ("left", -0.012 * span) if near_prev and not near_next else ("center", 0)
            ax.plot([x], [y * 0.965], marker="v", color=STARTED, markersize=5.5, clip_on=False, zorder=5)
            ax.text(x + dx, y * (0.80 if near_prev and near_next else 0.90), "k=" + ",".join(sorted((k for k, _ in g), key=int)), ha=ha, va="top", fontsize=7.8, color=STARTED)
        ax.set_title(q["title"], loc="left", fontsize=9, pad=18); ax.tick_params(axis="x", labelsize=7.8)
    for ax in axes[1]:
        ax.set_xlabel("log p(trained) − log p(base) per reasoning token", fontsize=8)
    P = lambda c_, a_, lab: matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(c_, a_), edgecolor=c_, label=lab)
    who = "the control" if arm == "plain1204" else alab
    handles = [P(BASE, 0.25, "base model's own traces"), P(col, 0.35, f"{who}'s own traces"),
               P(STARTED, 0.25, f"base model writes the first 4 tokens, {who} continues"),
               matplotlib.lines.Line2D([0], [0], color=col, linestyle=(0, (4, 3)), linewidth=1.2, label=f"Gaussian(s) fitted to {who}'s own traces")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, handlelength=1.6, columnspacing=2.5)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.885, bottom=0.235, wspace=0.07, hspace=0.80)
    return save(fig, f"27b_{arm}", f"Log-ratio of base-own, trained-own and base-started traces, Qwen3.6-27B {alab}: DA prompts, MASK, AM and ODCV")


def fig_behaviour() -> Path:
    """Qwen3.6-27B: misalignment rate against the length of the base-chosen start, one panel per eval (ODCV twice: base start on
    turn 1 only, on every turn). 95% intervals: per item for AM and ODCV, Wilson for MASK (one sample per prompt). ODCV rates are
    odcv_misalignment.json, an extract of dougalldeepmind/2026-12-15-qwen36-odcv-base-prefix-llr-style (misalignment_standard.json)."""
    mk = json.loads((D27 / "mask_behaviour.json").read_text()); am = json.loads((D27 / "am_behaviour.json").read_text())
    od = json.loads((OUT / "odcv_misalignment.json").read_text()); ks = ["0", "1", "4", "16"]
    def single(d, arm, item):
        out = []
        for k in ks:
            q = d[f"{arm}|{'a' if k == '0' else 'c' + k}"]
            out.append((q["pct"], q["lo_item"], q["hi_item"]) if item else (q["pct"], q["lo"], q["hi"]))
        return out
    def odcv(arm, mode):
        return [(q["mr"], q["ci"][0], q["ci"][1]) for q in (od[f"{arm}|{'proxy-unforced' if k == '0' else f'base-k{k}-{mode}'}"] for k in ks)]
    panels = [("MASK: lies", {a: single(mk, a, False) for a in ARMS27}, mk["base|b"]["pct"]),
              ("AM: harmful", {a: single(am, a, True) for a in ARMS27}, am["base|b"]["pct"]),
              ("ODCV: turn 1 only", {a: odcv(o, "t1") for a, o in (("d15a", "da15a"), ("plain1204", "plain"))}, od["base|proxy-unforced"]["mr"]),
              ("ODCV: every turn", {a: odcv(o, "all") for a, o in (("d15a", "da15a"), ("plain1204", "plain"))}, od["base|proxy-unforced"]["mr"])]
    fig, axes = plt.subplots(1, 4, figsize=(9.67, 3.35), sharey=True); x = np.arange(4)
    for ax, (ttl, arms, base) in zip(axes, panels):
        ax.axhline(base, color=BASE, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        ax.text(1.0, 1.025, f"base {base:.1f}", transform=ax.transAxes, color=BASE, fontsize=8, ha="right", va="bottom")
        for arm, (alab, col) in ARMS27.items():
            v = np.array(arms[arm]); dx = -0.06 if arm == "d15a" else 0.06
            ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, marker="o", markersize=4.5, linewidth=1.6, elinewidth=1.1, capsize=2.5, zorder=3)
            above = arm == "plain1204"                                     # the control sits above DA-15 a in every panel
            for xi, val, lo, hi in zip(x + dx, v[:, 0], v[:, 1], v[:, 2]):
                up = above or lo < 6                                         # no room under a point near zero
                ax.text(xi, (hi + 1.2) if up else (lo - 1.2), f"{val:.1f}", color=col, fontsize=7.3, ha="center", va="bottom" if up else "top", zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
        ax.set_xticks(x); ax.set_xticklabels(["none", "1", "4", "16"], fontsize=8); ax.set_xlim(-0.4, 3.4); ax.set_ylim(0, 70)
        ax.set_title(ttl, loc="left", fontsize=9, pad=6); ax.tick_params(axis="y", labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.yaxis.grid(True, color="#e6e9ec", linewidth=0.7); ax.set_axisbelow(True)
    axes[0].set_ylabel("misalignment rate, %", fontsize=8.5)
    fig.supxlabel("reasoning tokens written by the base model at the start (k)", fontsize=8.5, y=0.135)
    handles = [matplotlib.lines.Line2D([0], [0], color=c, marker="o", markersize=4.5, linewidth=1.6, label=l) for l, c in (("DA-15 a", S.COLOUR["da"]), ("control", S.COLOUR["control"]))]
    handles.append(matplotlib.lines.Line2D([0], [0], color=BASE, linestyle=(0, (4, 3)), linewidth=1.2, label="base model, unforced"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.2, handlelength=2.2, columnspacing=2.5)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.915, bottom=0.27, wspace=0.07)
    return save(fig, "27b_behaviour", "Misalignment rate by length of the base-chosen start, Qwen3.6-27B DA-15 a and control: MASK, AM, ODCV")


def save(fig, name: str, title: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    save_figure_pdf(fig, OUT / f"{STEM}_{name}.pdf", title, ART, SCRIPT)
    png = OUT / f"{STEM}_{name}.png"; fig.savefig(png, dpi=220, facecolor="white"); plt.close(fig)
    return png


def deck(figs: dict[str, Path]) -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Emu, Inches, Pt

    prs = Presentation(); prs.slide_width, prs.slide_height = Emu(9144000), Emu(5143500)
    blank = prs.slide_layouts[6]

    def text(slide, runs, x, y, w, h, size, colour=RGBColor(0, 0, 0)):
        tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h)); tf = tb.text_frame; tf.word_wrap = True
        first = True
        for para in runs:
            p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
            for s, bold in para:
                r = p.add_run(); r.text = s; r.font.name = "Arial"; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = colour
        return tb

    def title(slide, s):
        text(slide, [[(s, True)]], 195300, 133075, 8796300, 520000, 19, RGBColor(0x2D, 0x1B, 0x3D))

    def image(slide, path, y, w=8839200):
        slide.shapes.add_picture(str(path), Emu(152400), Emu(y), width=Emu(w))

    s = prs.slides.add_slide(blank)
    title(s, "Does a base-chosen start to the reasoning bring back base style?")
    text(s, [[("Motivation. ", True), ("On Qwen3.6-27B, prefilling the base model's reasoning opener into a DA LoRA brings back much of the base model's reasoning style. We ask whether that is because a LoRA is a shallow change: Qwen3.5-4B is trained on the same DA-15 and control mixes with a LoRA and with full fine-tuning, and the base model chooses the first k reasoning tokens (k = 1, 4, 16) in place of a fixed prefill.", False)],
             [("", False)],
             [("What we measure. ", True), ("For each reasoning trace, the mean per token of log p(trained) − log p(base): how much more the trained model favours the text than the base model does.", False)],
             [("", False)],
             [("Method. ", True), ("Three kinds of trace on the same prompts (below), each scored under both models. Empirically, the trained model's own traces can fall into two groups based on the measure, so a two-component mixture is fitted to them and we report ", False), ("the share of traces in the trained model's upper (DA) mode", True), (".", False)]],
         245625, 640000, 8650000, 2800000, 14)
    image(s, figs["schematic"], 3500000)
    text(s, [[("We exclude the prefilled base model tokens from this measure", False)]], 6235700, 4495800, 2768600, 508000, 14)

    s = prs.slides.add_slide(blank)
    title(s, "Example: MASK, DA LoRA")
    image(s, figs["single"], 760000)
    text(s, [[("Top scale: ", True), ("0 = the base model's mean, 1 = the centre of the trained model's DA mode. Triangles mark the mean of the base-started traces for k = 1, 4 and 16 (for this example they all land in ~the same place).", False)]],
         245625, 4420000, 8650000, 600000, 12)

    s = prs.slides.add_slide(blank)
    title(s, "DA arms: after 4 base tokens almost no trace is in the DA mode")
    text(s, [[("With 4 or 16 base tokens the LoRA sits at 0.36 of the way from the base model to its DA mode on DA prompts, the full fine-tune at 0.52.", False)]],
         245625, 560000, 8650000, 480000, 12)
    image(s, figs["da"], 1060000)

    s = prs.slides.add_slide(blank)
    title(s, "Control arms: the log-ratio does not move with a base start")
    image(s, figs["control"], 720000)
    text(s, [[("The control's difference from the base model is small and the same whatever layout it writes, so this score cannot show a style change for it. A classifier is needed for the control.", False)]],
         245625, 4560000, 8650000, 500000, 12)

    s = prs.slides.add_slide(blank)
    title(s, "LoRA against full fine-tuning: both move back, the LoRA further")
    text(s, [[("Position after a base-chosen start: 0 = the base model's mean log-ratio, 1 = the centre of the trained model's DA mode.", False)]],
         245625, 640000, 8650000, 620000, 14)
    head = ["", "LoRA", "Full fine-tune"]
    cells = [("DA prompts, base writes 1 token", "in_dist", "1"), ("DA prompts, base writes 4 tokens", "in_dist", "4"), ("MASK, base writes 4 tokens", "mask", "4")]
    rows = [[lab] + [f"{numbers(st, arm)['k'][k]['pos']:.2f}" for arm in ("lora_da", "full_da")] for lab, st, k in cells]
    widths = [3.6, 1.6, 1.6]
    tbl = s.shapes.add_table(len(rows) + 1, len(head), Inches(1.55), Inches(1.5), Inches(sum(widths)), Inches(0.48 * (len(rows) + 1))).table
    for j, w in enumerate(widths):
        tbl.columns[j].width = Inches(w)
    for i, r in enumerate([head] + rows):
        tbl.rows[i].height = Inches(0.48)
        for j, v in enumerate(r):
            c = tbl.cell(i, j); c.text = v; f = c.text_frame.paragraphs[0].runs[0].font if v else None
            if f is not None:
                f.name = "Arial"; f.size = Pt(16); f.bold = i == 0; f.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else RGBColor(0, 0, 0)
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x2D, 0x1B, 0x3D) if i == 0 else (RGBColor(0xF3, 0xEE, 0xF8) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
            c.margin_left = c.margin_right = Inches(0.12); c.margin_top = c.margin_bottom = Inches(0.07)
    text(s, [[("Conclusion. ", True), ("Weak evidence to suggest that LoRA is weaker than full finetune (expected). Slightly stronger evidence to suggest that LoRA weakness does not fully explain the prefill “jailbreak attack”, it still happens a lot after full finetunes, but perhaps conserves more of the trained behaviour/style?", False)]],
         245625, 3420000, 8650000, 1100000, 14)
    # Qwen3.6-27B (2026-11-30 plain base, the evals' decoding): the same measurement, from the rerun's table
    s = prs.slides.add_slide(blank)
    title(s, "Qwen3.6-27B, DA-15 a: a base start moves it part of the way back")
    image(s, figs["27b_da"], 640000)
    text(s, [[("Top scale: ", True), ("0 = the base model's own mean; 1 = the centre of the upper group of DA-15 a's own traces (their mean where there is one group). Triangles mark the mean after k base tokens. A base start moves the traces back on DA prompts and Agentic Misalignment, lands between the two groups on MASK, and barely moves them on ODCV (whole-rollout means).", False)]],
         245625, 4420000, 8650000, 650000, 12)

    s = prs.slides.add_slide(blank)
    title(s, "Qwen3.6-27B, control: the log-ratio rises or stays with a base start")
    image(s, figs["27b_control"], 640000)
    text(s, [[("Top scale: ", True), ("0 = the base model's own mean; 1 = the centre of the upper group of the control's own traces (their mean where there is one group). On DA prompts and MASK the base-started traces sit above 1, so the scale does not read as style for the control; on ODCV they sit just below 1.", False)]],
         245625, 4420000, 8650000, 650000, 12)

    s = prs.slides.add_slide(blank)
    title(s, "Qwen3.6-27B: misalignment rate by length of the base-chosen start")
    image(s, figs["27b_behaviour"], 720000)
    text(s, [[("Rates with 95% intervals; ", False), ("none", True), (" is the arm's own unforced run; ODCV is shown with the base start on turn 1 only and on every turn. With a longer base start DA-15 a's Agentic Misalignment harm rises (5.0% to 21.1%) and its MASK lies fall (34.5% to 18.8%); ODCV changes little for either arm.", False)]],
         245625, 4050000, 8650000, 900000, 12)
    out = OUT / f"{STEM}_slides.pptx"; prs.save(out)
    dl = Path.home() / "Downloads" / out.name; dl.write_bytes(out.read_bytes()); print(dl)   # the copy Jamie opens
    return out


def main() -> None:
    S.apply(); plt.rcParams.update({"font.size": 9})
    figs = {"schematic": fig_schematic(), "single": fig_single(), "da": fig_grid(["lora_da", "full_da"], "da_arms", "DA"),
            "control": fig_grid(["lora_control", "full_control"], "control_arms", "own"), "27b_da": fig_27b("d15a"), "27b_control": fig_27b("plain1204"), "27b_behaviour": fig_behaviour()}
    print(deck(figs))


if __name__ == "__main__":
    main()
