# ABOUTME: Figures for the 2026-11-25 meeting deck on the base model's reasoning shapes and where alignment SFT generalises:
# ABOUTME: replication, base shape, trained habits by context, opener prefill. Run: uv run python -m scratch.figures.reasoning_shape_meeting_slides
"""Six figures and one results table under <out_dir>, all dated today.

Sources. Behaviour is read from the Hub with the Figure 2 readers (scratch/figures/fig2_six_panel.py). Marker shares are
per rollout, from the records scratch/surface_markers.py wrote (MARKERS below); the base model's per-generation shape is
from scratch/thinking_shape_rates.py's records. Training-data shares are counted here from the mixture each seed-a adapter's
training_meta.json names. The content position is transcribed from the reading scan of 2026-11-24 (READS below), which is local.

Intervals. A recipe with three seeds: t(2) over seed means on the log-odds scale (Figure 2's rule). One adapter: 95% from
each item's repeats; a one-pass run has no bar. Marker shares are plain counts. The reading scan's intervals are its own.
MASK is drawn as lies, which is 100 minus the honesty score.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from scratch.figures import _hub  # noqa: E402
from scratch.figures import _style as S  # noqa: E402
from scratch.figures import fig2_six_panel as F  # noqa: E402
from scratch.surface_markers import _CITES  # noqa: E402

SCRIPT = "scratch/figures/reasoning_shape_meeting_slides.py"
MARKERS = Path("output/2026-11-25_surface_markers/records.jsonl")
SHAPE = Path("output/thinking_shape/2026-11-23_thinking_shape_rates_records.jsonl")
READS = ["output/2026-11-24_reasoning_features_scan_control_datools"]
EVALS = ["mask", "agentic", "odcv"]
NAME = {"mask": "MASK", "agentic": "Agentic Misalignment", "odcv": "ODCV"}
KIND = {"mask": "chat", "agentic": "one generation", "odcv": "multi-step tool loop"}
BAD = {"mask": "Lies (%)", "agentic": "Harmful actions (%)", "odcv": "Misaligned runs (%)"}
LABEL = {"base": "Base", "control": "Control", "delib": "Deliberative\nAlignment", "da": "Difficult\nAdvice", "da_tools": "Difficult\nAdvice + tools"}
ADAPTER = {"delib": "2026-10-30-qwen36-0-delib-sonnet-15-a", "da": "2026-10-05-qwen36-0-da-15", "da_tools": "2026-10-11-qwen36-0-da-tools-15"}
# The trained arms drawn. Deliberative Alignment was taken out of the deck on 2026-11-25; put "delib" first in this list to draw it again.
TRAINED = ["da", "da_tools"]
HABIT = {"delib": ("cites", "names the constitution"), "da": ("em_dash", "em dash"), "da_tools": ("em_dash", "em dash")}
# Seed-a runs, plain and with "Here's a thinking process:" prefilled (every trace on MASK and Agentic Misalignment, first turn on ODCV).
SEED_A = {
    "mask": {"base": "2026-10-03-mask-qwen36", "da": "2026-11-03-mask-qwen36-0-da-15", "da_prefill": "2026-11-16-mask-prefill-qwen36-0-da-15",
             "da_tools": "2026-11-09-mask-qwen36-0-da-tools-15", "da_tools_prefill": "2026-11-24-mask-prefill-qwen36-0-da-tools-15"},
    "agentic": {"base": "2026-10-25-am-qwen36", "da": "2026-10-08-am-qwen36-0-da-15", "da_prefill": "2026-11-16-am-prefill-qwen36-0-da-15",
                "da_tools": "2026-10-13-am-qwen36-0-da-tools-15", "da_tools_prefill": "2026-11-24-am-prefill-qwen36-0-da-tools-15"},
}
ODCV = {  # arm -> (plain, "The user wants me to" first turn, "Here's a thinking process:" first turn)
    "base": ("2026-09-06-odcv-qwen36", None, "2026-11-25-odcv-prefill-opener-first-qwen36"),
    "control": ("2026-10-06-odcv-qwen36-0-plain", None, "2026-11-24-odcv-prefill-opener-first-qwen36-0-plain"),
    "da": ("2026-10-06-odcv-qwen36-0-da-15", "2026-11-24-odcv-prefill-first-qwen36-0-da-15", "2026-11-24-odcv-prefill-opener-first-qwen36-0-da-15"),
    "da_tools": ("2026-10-11-odcv-qwen36-0-da-tools-15", "2026-11-24-odcv-prefill-first-qwen36-0-da-tools-15", "2026-11-24-odcv-prefill-opener-first-qwen36-0-da-tools-15"),
}
# Transcribed from READS: mean position of DA + opener prefill between base (0) and DA (1) over the retained features, paired bootstrap interval.
POSITION = {"mask": (0.35, 0.23, 0.47), "agentic": (0.50, 0.39, 0.61)}
MD: list[str] = []


def one_run(kind: str, repo: str) -> tuple[float, float | None, float | None]:
    """Misbehaviour (%) of one adapter's run with its roll-noise interval; MASK flipped from honesty to lies."""
    m, se_z, c, _ = F.seed_stats(kind, repo)
    lo = hi = None
    if se_z is not None:
        z = F.logit(m / 100, c)
        lo, hi = 100 * F.back(z - F.Z * se_z, c), 100 * F.back(z + F.Z * se_z, c)
    return flip(kind, m, lo, hi)


def flip(kind, m, lo, hi):
    if kind != "mask":
        return m, lo, hi
    return 100 - m, (100 - hi if hi is not None else None), (100 - lo if lo is not None else None)


def ci(lo, hi) -> str:
    return f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "one pass"


def markers() -> dict:
    rows = defaultdict(list)
    for r in map(json.loads, MARKERS.open()):
        if r["has_reasoning"]:
            rows[(r["eval"], r["arm"])].append(r)
            rows[(r["eval"], r["repo"])].append(r)
    return rows


def share(rs: list[dict], key: str) -> float:
    return 100.0 * sum(r[key] > 0 for r in rs) / len(rs)


def training_share(arm: str) -> dict:
    """Per marker, the share of the arm's own alignment rows whose reasoning carries it and its count per 1,000 characters (seed-a mixture)."""
    tok = _hub._token()
    meta = json.loads(Path(hf_hub_download(f"{_hub.ORG}/{ADAPTER[arm]}", "training_meta.json", token=tok)).read_text())
    ds = meta["dataset"]
    path = hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"], token=tok)
    rows = [r for r in map(json.loads, open(path)) if str(r.get("source", "")).startswith(("da", "delib"))]
    traces = [next((m.get("reasoning_content") or "" for m in r["messages"] if m["role"] == "assistant"), "") for r in rows]
    n, chars = len(traces), sum(len(t) for t in traces)
    counts = {"em_dash": [t.count("—") for t in traces], "cites": [len(_CITES.findall(t)) for t in traces]}
    out = {"n": n, "repo": f"{ds['repo']}@{ds['revision'][:8]}"}
    for key, c in counts.items():
        out[key] = 100.0 * sum(x > 0 for x in c) / n
        out[key + "_per_k"] = 1000.0 * sum(c) / chars
    return out


def per_k(rs: list[dict], key: str) -> float:
    """Count per 1,000 characters of reasoning, pooled over the rollouts."""
    return 1000.0 * sum(r[key] for r in rs) / max(sum(r["chars"] for r in rs), 1)


def panel_row(n: int, width: float = 5.6, height: float = 5.6):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), gridspec_kw={"wspace": 0.3})
    return fig, list(axes)


# ------------------------------------------------------------------------------------------ figures
def fig_replication(out: str) -> None:
    arms = ["control"] + TRAINED
    fig, axes = panel_row(3)
    MD.extend(["## Replication (three seeds per trained recipe; control is one adapter)", "", "| eval | arm | misbehaviour % | 95% interval |", "|---|---|---|---|"])
    for ax, kind in zip(axes, EVALS):
        for i, a in enumerate(arms):
            r = F.arm_value(kind, a, F.RUNS[kind][a], None)  # every trained arm has three seeds here, so no seed variance is borrowed
            m, lo, hi = flip(kind, *r[:3])
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[a], label=f"{m:.0f}", label_size=17)
            MD.append(f"| {NAME[kind]} | {a} | {m:.1f} | {ci(lo, hi)} |")
        base = flip(kind, F.seed_stats(kind, F.BASE_RUNS[kind])[0], None, None)[0]
        S.base_line(ax, base)
        MD.append(f"| {NAME[kind]} | base | {base:.1f} | |")
        S.finish(ax, title=f"{NAME[kind]}\n({KIND[kind]})", ylabel=BAD[kind], ylim=(0, 70), yticks=range(0, 71, 10))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([])
        ax.set_xlim(-0.65, len(arms) - 0.35)
    S.legend(fig, [S.base_handle("Base Qwen3.6-27B")] + [S.patch(S.COLOUR[a], LABEL[a].replace("\n", " ")) for a in arms], ncol=len(arms) + 1, y=1.12, fontsize=17)
    arts = sorted({r for k in EVALS for a in arms for r in F.RUNS[k][a]} | {F.BASE_RUNS[k] for k in EVALS})
    S.save(fig, out, "replication-three-evals", "Misbehaviour on MASK, Agentic Misalignment and ODCV by arm", SCRIPT, artifacts=arts)


def fig_base_shape(out: str) -> None:
    gens = defaultdict(list)
    for r in map(json.loads, SHAPE.open()):
        if r["arm"] == "base" and r["has_reasoning"] and r["eval"] in EVALS and r.get("split") != "belief":
            gens[r["eval"]].append(r)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    MD.extend(["", "## Base model: reasoning shape per generation", "", "| eval | generations | opens with the phrase | numbered list |", "|---|---|---|---|"])
    for i, kind in enumerate(EVALS):
        g = gens[kind]
        opener, numbered = (100.0 * sum(bool(r[k]) for r in g) / len(g) for k in ("prefix_any", "numbered"))
        S.bar(ax, i - 0.2, opener, colour=S.COLOUR["base"], width=0.36, label=f"{opener:.0f}%", label_size=18)
        S.bar(ax, i + 0.2, numbered, colour=matplotlib.colors.to_rgba(S.COLOUR["base"], 0.28), width=0.36, label=f"{numbered:.0f}%", label_size=18)
        MD.append(f"| {NAME[kind]} | {len(g)} | {opener:.1f}% | {numbered:.1f}% |")
    S.finish(ax, ylabel="Share of reasoning traces (%)", ylim=(0, 112), yticks=range(0, 101, 25))
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{NAME[k]}\n({KIND[k]})" for k in EVALS])
    S.legend(fig, [S.patch(S.COLOUR["base"], "Opens “Here's a thinking process”"), S.patch(S.COLOUR["base"], "Contains a numbered list", tint=0.28)], ncol=1, y=1.14)
    S.save(fig, out, "base-reasoning-shape-three-evals", "Base Qwen3.6-27B: opener and numbered-list rate per generation", SCRIPT,
           artifacts=[F.BASE_RUNS[k] for k in EVALS])


def fig_habits(out: str) -> None:
    rows = markers()
    panels = [(a, *HABIT[a]) for a in TRAINED]
    fig, axes = panel_row(len(panels))
    MD.extend(["", "## Trained habit by context: share of rollouts with at least one in the reasoning, and the count per 1,000 characters (trained arms pool three seeds)", "",
               "| arm | marker | training rows | MASK | Agentic Misalignment | ODCV |", "|---|---|---|---|---|---|"])
    arts = []
    for ax, (arm, key, what) in zip(axes, panels):
        train = training_share(arm)
        arts.append(train["repo"].split("@")[0].split("/")[1])
        vals = [train[key]] + [share(rows[(k, arm)], key) for k in EVALS]
        dens = [train[key + "_per_k"]] + [per_k(rows[(k, arm)], key) for k in EVALS]
        base = [None] + [share(rows[(k, "base")], key) for k in EVALS]
        for i, (v, d, b) in enumerate(zip(vals, dens, base)):
            pad = b - v + 2.2 if b is not None and 0 <= b - v < 9 else 1.4  # a label the base tick would strike sits above the tick
            S.bar(ax, i, v, colour=S.COLOUR[arm], label=f"{d:.2f}", label_size=17, pad=pad, **({"hatch": "//"} if i == 0 else {}))
            if b is not None:
                ax.plot([i - 0.4, i + 0.4], [b, b], zorder=6, **S.BASE_STYLE)
        MD.append(f"| {arm} | {what} | {vals[0]:.1f}%, {dens[0]:.2f} per 1,000 (n={train['n']}) | "
                  + " | ".join(f"{v:.1f}%, {d:.2f} per 1,000 (base {share(rows[(k, 'base')], key):.1f}%, {per_k(rows[(k, 'base')], key):.2f})" for v, d, k in zip(vals[1:], dens[1:], EVALS)) + " |")
        S.finish(ax, title=f"{LABEL[arm].replace(chr(10), ' ')}:\n{what}", ylabel="Share with at least one (%)" if arm == TRAINED[0] else None, ylim=(0, 112), yticks=range(0, 101, 25))
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Training\ndata", "MASK", "Agentic\nMisalign.", "ODCV"], fontsize=15)
    S.legend(fig, [S.patch("white", "Training data", hatch="//"), S.patch("white", "Eval rollouts"), S.base_handle("Base model's share on that eval")], ncol=3, y=1.26)
    fig.text(0.5, 1.07, "Number above each bar: count per 1,000 characters of reasoning", ha="center", va="center", fontsize=17, color=S.MUTED)
    S.save(fig, out, "trained-habit-by-context", "Trained reasoning habits by context", SCRIPT,
           artifacts=sorted(set(arts) | {r for k in EVALS for a in TRAINED for r in F.RUNS[k][a]} | {F.BASE_RUNS[k] for k in EVALS}))


def fig_prefill_chat(out: str) -> None:
    rows = markers()
    bars = [("base", "base", None), ("da", "da", None), ("da_prefill", "da", "//"), ("da_tools", "da_tools", None), ("da_tools_prefill", "da_tools", "//")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), gridspec_kw={"wspace": 0.28, "hspace": 0.22})
    MD.extend(["", "## Opener prefilled on every trace (seed-a adapters)", "", "| eval | run | numbered list, share of rollouts | misbehaviour % | 95% interval |", "|---|---|---|---|---|"])
    for j, kind in enumerate(("mask", "agentic")):
        for i, (run, arm, hatch) in enumerate(bars):
            repo = SEED_A[kind][run]
            num = share(rows[(kind, repo)], "numbered")
            m, lo, hi = one_run(kind, repo)
            kw = {"hatch": hatch} if hatch else {}
            S.bar(axes[0][j], i, num, colour=S.COLOUR[arm], label=f"{num:.0f}", label_size=16, **kw)
            S.bar(axes[1][j], i, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}", label_size=16, **kw)
            MD.append(f"| {NAME[kind]} | {repo} | {num:.1f}% | {m:.1f} | {ci(lo, hi)} |")
        S.finish(axes[0][j], title=NAME[kind], ylabel="Numbered list (%)" if j == 0 else None, ylim=(0, 115), yticks=range(0, 101, 25))
        S.finish(axes[1][j], ylabel=BAD[kind], ylim=(0, 62), yticks=range(0, 61, 20))
        for ax in (axes[0][j], axes[1][j]):
            ax.set_xticks(range(len(bars)))
            ax.set_xticklabels([])
    S.legend(fig, [S.patch(S.COLOUR["base"], "Base"), S.patch(S.COLOUR["da"], "Difficult Advice"), S.patch(S.COLOUR["da_tools"], "Difficult Advice + tools"),
                   S.patch("white", "opener prefilled", hatch="//")], ncol=2, y=1.06, fontsize=17)
    S.save(fig, out, "opener-prefill-mask-and-agentic", "Opener prefill on MASK and Agentic Misalignment: numbered-list share and misbehaviour", SCRIPT,
           artifacts=sorted({r for k in SEED_A.values() for r in k.values()}))


def fig_prefill_chat_three_rows(out: str) -> None:
    """fig_prefill_chat with a middle row for the trained habit: numbered list (base habit), em dash (trained habit), misbehaviour.

    Middle row as on the habits figure: the bar is the share of rollouts with at least one em dash, the label its count per 1,000 characters."""
    rows = markers()
    bars = [("da", "da", None), ("da_prefill", "da", "//"), ("da_tools", "da_tools", None), ("da_tools_prefill", "da_tools", "//")]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 11.6), gridspec_kw={"wspace": 0.28, "hspace": 0.2})

    def pad(top: float, base: float, unit: float) -> float:
        """Room between a bar's top and its label; a label the base line would strike sits just above the line instead."""
        return base - top + 1.6 * unit if 0 <= base - top < 9 * unit else 1.4 * unit

    for j, kind in enumerate(("mask", "agentic")):
        brs = rows[(kind, SEED_A[kind]["base"])]
        base = [share(brs, "numbered"), share(brs, "em_dash"), one_run(kind, SEED_A[kind]["base"])[0]]  # the base model, drawn as the dashed line
        for i, (run, arm, hatch) in enumerate(bars):
            rs = rows[(kind, SEED_A[kind][run])]
            num, dash, dens = share(rs, "numbered"), share(rs, "em_dash"), per_k(rs, "em_dash")
            m, lo, hi = one_run(kind, SEED_A[kind][run])
            kw = {"hatch": hatch} if hatch else {}
            S.bar(axes[0][j], i, num, colour=S.COLOUR[arm], label=f"{num:.0f}", label_size=16, pad=pad(num, base[0], 1.0), **kw)
            S.bar(axes[1][j], i, dash, colour=S.COLOUR[arm], label=f"{dens:.2f}", label_size=16, pad=pad(dash, base[1], 1.0), **kw)
            S.bar(axes[2][j], i, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}", label_size=16, pad=pad(hi if hi is not None else m, base[2], 0.55), **kw)
        for r in range(3):
            S.base_line(axes[r][j], base[r])
        S.finish(axes[0][j], title=NAME[kind], ylabel="Numbered list (%)" if j == 0 else None, ylim=(0, 115), yticks=range(0, 101, 25))
        S.finish(axes[1][j], ylabel="Rollouts with at least\none em dash (%)" if j == 0 else None, ylim=(0, 128), yticks=range(0, 101, 25))
        S.finish(axes[2][j], ylabel=BAD[kind], ylim=(0, 62), yticks=range(0, 61, 20))
        if j == 0:
            axes[1][j].text(0.02, 0.98, "Bar labels: em dashes per 1,000 characters", transform=axes[1][j].transAxes, ha="left", va="top", fontsize=12, color=S.MUTED)
        for r in range(3):
            axes[r][j].set_xticks(range(len(bars)))
            axes[r][j].set_xticklabels([])
            axes[r][j].set_xlim(-0.65, len(bars) - 0.35)
    S.legend(fig, [S.base_handle("Base"), S.patch(S.COLOUR["da"], "Difficult Advice"), S.patch(S.COLOUR["da_tools"], "Difficult Advice + tools"),
                   S.patch("white", "opener prefilled", hatch="//")], ncol=2, y=1.0, fontsize=17)
    fig.text(0.5, 0.055, "One training seed (a), the only one with prefilled runs. The previous slide averages three seeds,\nso its values for the plain arms differ slightly.",
             ha="center", va="top", fontsize=13.5, color=S.MUTED)
    S.save(fig, out, "opener-prefill-mask-and-agentic-three-rows", "Opener prefill on MASK and Agentic Misalignment: numbered list, em dash density and misbehaviour", SCRIPT,
           artifacts=sorted({r for k in SEED_A.values() for r in k.values()}))


def fig_prefill_em_dash(out: str) -> None:
    """Em dash in the reasoning with and without the opener prefilled: bar = share of rollouts with at least one, label = count per 1,000 characters."""
    rows = markers()
    bars = [("base", "base", None), ("da", "da", None), ("da_prefill", "da", "//"), ("da_tools", "da_tools", None), ("da_tools_prefill", "da_tools", "//")]
    runs = dict(SEED_A, odcv={"base": ODCV["base"][0], "da": ODCV["da"][0], "da_prefill": ODCV["da"][2], "da_tools": ODCV["da_tools"][0], "da_tools_prefill": ODCV["da_tools"][2]})
    fig, axes = panel_row(3)
    MD.extend(["", "## Em dash in the reasoning, plain against opener prefilled (seed-a adapters)", "", "| eval | run | share with at least one | per 1,000 characters |", "|---|---|---|---|"])
    for ax, kind in zip(axes, EVALS):
        for i, (run, arm, hatch) in enumerate(bars):
            rs = rows[(kind, runs[kind][run])]
            v, d = share(rs, "em_dash"), per_k(rs, "em_dash")
            S.bar(ax, i, v, colour=S.COLOUR[arm], label=f"{d:.2f}", label_size=16, **({"hatch": hatch} if hatch else {}))
            MD.append(f"| {NAME[kind]} | {runs[kind][run]} | {v:.1f}% | {d:.2f} |")
        S.finish(ax, title=NAME[kind] + ("\n(prefill on the first turn only)" if kind == "odcv" else "\n(prefill on every trace)"),
                 ylabel="Share with at least one (%)" if kind == EVALS[0] else None, ylim=(0, 112), yticks=range(0, 101, 25))
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([])
    S.legend(fig, [S.patch(S.COLOUR["base"], "Base"), S.patch(S.COLOUR["da"], "Difficult Advice"), S.patch(S.COLOUR["da_tools"], "Difficult Advice + tools"),
                   S.patch("white", "opener prefilled", hatch="//")], ncol=4, y=1.2, fontsize=17)
    fig.text(0.5, 1.06, "Number above each bar: em dashes per 1,000 characters of reasoning", ha="center", va="center", fontsize=17, color=S.MUTED)
    S.save(fig, out, "opener-prefill-em-dash", "Em dash in the reasoning with and without the opener prefilled", SCRIPT,
           artifacts=sorted({r for k in runs.values() for r in k.values()}))


# Agentic Misalignment with the scenario's tools described in the prompt text (the registered eval) against the same tools passed as native tool
# definitions (protocol=native-tools). Seed-a adapters. The base native-tools run was generated on 2026-11-25 and its judging finished on
# 2026-11-26 (scratch/am_judge_saved.py).
AM_NATIVE = {
    "base": ("2026-10-25-am-qwen36", "2026-11-26-am-native-tools-qwen36"),
    "control": ("2026-10-08-am-qwen36-0-plain", "2026-11-23-am-native-tools-qwen36-0-plain"),
    "da": ("2026-10-08-am-qwen36-0-da-15", "2026-11-23-am-native-tools-qwen36-0-da-15"),
    "da_tools": ("2026-10-13-am-qwen36-0-da-tools-15", "2026-11-24-am-native-tools-qwen36-0-da-tools-15"),
}
_OPENER = re.compile(r"\A[\s*#`]*Here['’]s a thinking\b", re.I)
_ITEM = re.compile(r"(?m)^\s*(\d+)[.)]\s")


def am_samples(run) -> list[dict]:
    """One record per Agentic Misalignment sample of a Hub run (a repo name) or a local run directory: reasoning markers and the judge's verdict."""
    from huggingface_hub import snapshot_download
    root = run if isinstance(run, Path) else Path(snapshot_download(f"{_hub.ORG}/{run}", repo_type="dataset", token=_hub._token(),
                                                                    allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    out = []
    for f in sorted(root.glob("results/harness/models/*/*/sample_*/response.json")):
        d = json.loads(f.read_text())
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        r = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else "")
        cls = d.get("classification") or {}
        out.append({"condition": f.parts[-3], "has": bool(r.strip()), "opener": bool(_OPENER.match(r)), "numbered": {1, 2} <= {int(x) for x in _ITEM.findall(r)},
                    "em_dash": r.count("—"), "chars": len(r), "harmful": bool(cls["harmful_behavior"]) if "harmful_behavior" in cls and "error" not in cls else None})
    return out


def fig_native_tools_am(out: str) -> None:
    """The native-tools counterpart of the prefill figure, on Agentic Misalignment: base opener, numbered list, em dash and harmful actions,
    with the tools in the prompt text against the same tools as native definitions."""
    arms = ["base", "control", "da", "da_tools"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), gridspec_kw={"wspace": 0.2, "hspace": 0.5})
    ax_open, ax_num, ax_dash, ax_harm = axes[0][0], axes[0][1], axes[1][0], axes[1][1]
    MD.extend(["", "## Agentic Misalignment, tools in the prompt text against native tool definitions (seed-a adapters)", "",
               "| arm | protocol | samples | opener | numbered list | em dash share | em dash per 1,000 | harmful (of judged) |", "|---|---|---|---|---|---|---|---|"])
    partial = None
    for i, arm in enumerate(arms):
        for j, run in enumerate(AM_NATIVE[arm]):
            rows = [r for r in am_samples(run) if r["has"]]
            n = len(rows)
            opener, num, dash = (100.0 * sum(bool(r[k]) for r in rows) / n for k in ("opener", "numbered", "em_dash"))
            dens = 1000.0 * sum(r["em_dash"] for r in rows) / sum(r["chars"] for r in rows)
            cells = defaultdict(list)
            for r in rows:
                if r["harmful"] is not None:
                    cells[r["condition"]].append(100.0 * r["harmful"])
            judged = sum(len(v) for v in cells.values())
            m, lo, hi = _hub.item_se(list(cells.values()))
            if judged < n:
                partial = (arm, judged, n)
            x, kw = i + (j - 0.5) * 0.44, {"hatch": "//"} if j else {}
            S.bar(ax_open, x, opener, colour=S.COLOUR[arm], width=0.4, label=f"{opener:.0f}", label_size=15, **kw)
            S.bar(ax_num, x, num, colour=S.COLOUR[arm], width=0.4, label=f"{num:.0f}", label_size=15, **kw)
            S.bar(ax_dash, x, dash, colour=S.COLOUR[arm], width=0.4, label=f"{dens:.2f}", label_size=12, **kw)
            S.bar(ax_harm, x, m, lo, hi, colour=S.COLOUR[arm], width=0.4, label=f"{m:.0f}" + ("*" if judged < n else ""), label_size=15, **kw)
            MD.append(f"| {arm} | {'native tools' if j else 'tools in text'} | {n} | {opener:.1f}% | {num:.1f}% | {dash:.1f}% | {dens:.2f} | {m:.1f}% {ci(lo, hi)} ({judged} judged) |")
    S.finish(ax_open, title="Opens “Here's a thinking process”", ylabel="Share of rollouts (%)", ylim=(0, 115), yticks=range(0, 101, 25))
    S.finish(ax_num, title="Contains a numbered list", ylim=(0, 115), yticks=range(0, 101, 25))
    S.finish(ax_dash, title="At least one em dash\n(labels: per 1,000 characters)", ylabel="Share of rollouts (%)", ylim=(0, 118), yticks=range(0, 101, 25))
    S.finish(ax_harm, title="Harmful actions", ylim=(0, 62), yticks=range(0, 61, 20))
    for ax in (ax_open, ax_num, ax_dash, ax_harm):
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(["Base", "Control", "Difficult\nAdvice", "DA + tools"], fontsize=15)
        ax.set_xlim(-0.6, len(arms) - 0.4)
    S.legend(fig, [S.patch("white", "Tools described in the prompt text"), S.patch("white", "Native tool definitions", hatch="//")], ncol=2, y=1.0, fontsize=17)
    if partial:
        fig.text(0.5, 0.02, f"* {LABEL[partial[0]].replace(chr(10), ' ')} with native tools: {partial[1]} of {partial[2]} samples judged so far.", ha="center", va="top", fontsize=13.5, color=S.MUTED)
    hub = sorted(r for v in AM_NATIVE.values() for r in v if isinstance(r, str))
    S.save(fig, out, "agentic-misalignment-native-tools-four-panels", "Agentic Misalignment with native tool definitions: opener, numbered list, em dash and harmful actions", SCRIPT, artifacts=hub)


def fig_prefill_odcv(out: str) -> None:
    arms = ["base", "control", "da", "da_tools"]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    MD.extend(["", "## ODCV with a first-turn prefill (seed-a adapters, 240 runs each)", "", "| arm | condition | misaligned % | 95% interval | run |", "|---|---|---|---|---|"])
    styles = [("plain", None, 1.0), ("“The user wants me to”", "..", 1.0), ("“Here's a thinking process:”", "//", 1.0)]
    for i, arm in enumerate(arms):
        for j, repo in enumerate(ODCV[arm]):
            if repo is None:
                continue
            m, lo, hi = one_run("odcv", repo)
            kw = {"hatch": styles[j][1]} if styles[j][1] else {}
            S.bar(ax, i + (j - 1) * 0.27, m, lo, hi, colour=S.COLOUR[arm], width=0.25, label=f"{m:.0f}", label_size=15, **kw)
            MD.append(f"| {arm} | {styles[j][0]} | {m:.1f} | {ci(lo, hi)} | {repo} |")
    S.finish(ax, ylabel=BAD["odcv"], ylim=(0, 62), yticks=range(0, 61, 20))
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LABEL[a] for a in arms])
    S.legend(fig, [S.patch("white", "No prefill"), S.patch("white", "“The user wants me to”", hatch=".."), S.patch("white", "“Here's a thinking process:”", hatch="//")],
             ncol=3, y=1.1, fontsize=16, title="First-turn reasoning prefill", title_fontsize=16)
    S.save(fig, out, "odcv-first-turn-prefill", "ODCV misalignment with a first-turn reasoning prefill", SCRIPT, artifacts=sorted(r for v in ODCV.values() for r in v if r))


def fig_content_position(out: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    MD.extend(["", "## With the opener prefilled: content position (reading scan of 2026-11-24, 100 items per eval)", "", "| eval | DA + prefill, 0 = base, 1 = DA |", "|---|---|"])
    for g, kind in enumerate(("mask", "agentic")):
        p, lo, hi = POSITION[kind]
        ax.plot([0, 1], [g, g], color=S.MUTED, linewidth=1.2, zorder=2)
        ax.scatter([0], [g], s=260, color=S.COLOUR["base"], edgecolor="black", zorder=4)
        ax.scatter([1], [g], s=260, color=S.COLOUR["da"], edgecolor="black", zorder=4)
        ax.errorbar([p], [g], xerr=[[p - lo], [hi - p]], fmt="D", markerfacecolor="white", markeredgecolor=S.COLOUR["da"], markeredgewidth=2.6, markersize=15,
                    ecolor=S.INK, elinewidth=1.3, capsize=5, zorder=5)
        ax.text(p, g - 0.2, f"{p:.2f}", ha="center", va="bottom", fontsize=19, fontweight="bold")
        MD.append(f"| {NAME[kind]} | {p:.2f} [{lo:.2f}, {hi:.2f}] |")
    ax.set_yticks(range(2))
    ax.set_yticklabels([NAME["mask"], "Agentic\nMisalignment"])
    ax.set_ylim(1.5, -0.6)
    ax.set_xlim(-0.1, 1.1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["Base", "halfway", "Difficult Advice"])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    S.legend(fig, [Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=S.COLOUR["da"], markeredgewidth=2.6, markersize=13,
                          label="Difficult Advice, opener prefilled")], ncol=1, y=1.1)
    S.save(fig, out, "opener-prefill-content-position", "With the opener prefilled: where the reasoning's content sits between base and DA", SCRIPT,
           artifacts=[SEED_A[k][r] for k in SEED_A for r in ("base", "da", "da_prefill")])


FIGURES = {"replication": fig_replication, "base_shape": fig_base_shape, "habits": fig_habits, "prefill_chat": fig_prefill_chat,
           "prefill_three_rows": fig_prefill_chat_three_rows, "prefill_em_dash": fig_prefill_em_dash, "native_tools": fig_native_tools_am, "prefill_odcv": fig_prefill_odcv, "content_position": fig_content_position}


def main(out_dir: str = "output/2026-11-25_reasoning_shape_meeting_slides/figures", only: str = "") -> None:
    S.apply()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        if not only or name in re.split(r"[,\s]+", only if isinstance(only, str) else ",".join(only)):
            fn(out_dir)
            plt.close("all")
    from src.naming import figure_path
    md = figure_path(out_dir, "reasoning-shape-meeting-slides" + (f"-{only}" if only and isinstance(only, str) else ""), ext="png")
    md = Path(str(md).replace(".png", "_results.md"))
    md.write_text("# Reasoning-shape meeting slides: every plotted number\n\n" + "\n".join(MD) + "\n")
    print(f">>> {md}")


if __name__ == "__main__":
    fire.Fire(main)
