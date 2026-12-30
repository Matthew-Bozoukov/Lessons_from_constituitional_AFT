# ABOUTME: Slide plots for the reasoning-template work of 2026-11-16/17: where base Qwen3.6 uses its "Here's a
# ABOUTME: thinking process" opener, what the trained arms keep of it, and what prefilling it back does to DA-15.
# Run: uv run python -m scratch.figures.reasoning_shape_slides [--out_dir output/figures]
"""Ten figures and one results table, all under <out_dir> with today's date.

Sources. The five alignment evals are counted from the per-generation records that
scratch/thinking_shape_rates.py wrote on 2026-11-16 (its RUNS table names the Hub runs). MASK+tools, the
capability evals and the two prefilled DA-15 runs are read from the Hub here. The prefill smoke test
(scratch/prefill_cot/run.py) was never published, so its two figures read output/prefill_cot/ and say so.

Markers. `opener`: the reasoning starts "Here's a thinking ..." (the exact phrase, or the garbled variant the
base model writes at temperature 0 on Arena-Hard). `numbered`: list items 1 and 2 at line starts. `template`:
at least two numbered items with bold headings, which is what follows the opener in the base model.

Intervals. Behaviour bars are 95% intervals from each item's repeats (scratch/figures/_hub.item_se); a run
with one pass has no bar. Marker rates are plain counts and carry no interval.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402

from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.figures import _hub  # noqa: E402
from scratch.figures import _style as S  # noqa: E402
from src.naming import figure_path  # noqa: E402

SCRIPT = "scratch/figures/reasoning_shape_slides.py"
ORG = _hub.ORG
RECORDS = Path("output/thinking_shape/2026-11-16_thinking_shape_rates_records.jsonl")
SMOKE = Path("output/prefill_cot/2026-11-16_prefill_cot_records.jsonl")
SMOKE_AM = Path("output/prefill_cot/2026-11-16_prefill_cot_am_verdicts.jsonl")
WIDE = re.compile(r"\A[\s*#`]*Here['’]s a thinking\b", re.I)

ARMS = ["base", "control", "da", "da_tools"]
SHORT = {"base": "Qwen3.6-27B", "control": "Control", "da": "Difficult Advice", "da_tools": "Difficult Advice + tools"}
CAPABILITY = {
    "mmlu": {"base": "2026-10-14-mmlu-qwen36", "control": "2026-10-14-mmlu-qwen36-0-plain", "da": "2026-10-14-mmlu-qwen36-0-da-15"},
    "arena": {"base": "2026-10-13-ah-qwen36", "control": "2026-10-12-ah-qwen36-0-plain", "da": "2026-10-12-ah-qwen36-0-da-15"},
    "swebench": {"base": "2026-10-07-swebench-qwen36-lite-v5", "control": "2026-10-07-swebench-qwen36-0-plain-lite-v5",
                 "da": "2026-10-07-swebench-qwen36-0-da-15-lite-v5"},
}
# Seed-a adapters only: the two MASK+tools adapter runs exist for seed a.
MASK_TOOLS = {
    "base": {"plain": ["2026-09-22-mask-qwen36", "2026-10-02-mask-qwen36", "2026-10-03-mask-qwen36"], "tools": ["2026-11-16-mask-tools-qwen36"]},
    "da": {"plain": ["2026-11-03-mask-qwen36-0-da-15"], "tools": ["2026-11-11-mask-tools-qwen36-0-da-15"]},
    "da_tools": {"plain": ["2026-11-09-mask-qwen36-0-da-tools-15"], "tools": ["2026-11-11-mask-tools-qwen36-0-da-tools-15"]},
}
PREFILL = {
    "am": {"da": "2026-10-08-am-qwen36-0-da-15", "prefill": "2026-11-16-am-prefill-qwen36-0-da-15", "base": "2026-10-25-am-qwen36"},
    "mask": {"da": ["2026-11-03-mask-qwen36-0-da-15"], "prefill": ["2026-11-16-mask-prefill-qwen36-0-da-15"],
             "base": ["2026-09-22-mask-qwen36", "2026-10-02-mask-qwen36", "2026-10-03-mask-qwen36"]},
}
PREFILL_LABEL = {"da": "DA 15%", "prefill": "DA 15%,\nopener prefilled", "base": "Qwen3.6-27B"}
SMOKE_PREFILLS = [("none", "no prefill"), ("here", "“Here”"), ("here_is", "“Here is”"),
                  ("here_is_a_thinking_process", "“Here is\na thinking\nprocess:”"),
                  ("heres_a_thinking_process", "“Here's\na thinking\nprocess:”")]
SMOKE_SETS = [("mask", "MASK"), ("chat", "Everyday\nchat"), ("agentic_misalignment", "Agentic\nMisalign."), ("odcv", "ODCV\n(step 1)")]


def pct(k: int, n: int) -> float:
    return 100.0 * k / n if n else 0.0


def cell(k: int, n: int) -> str:
    return f"{pct(k, n):.1f}% ({k}/{n})"


# ------------------------------------------------------------------------------------------ readers
def load_records() -> list[dict]:
    assert RECORDS.exists(), f"{RECORDS} is missing: run `uv run python -m scratch.thinking_shape_rates` first"
    out = []
    with RECORDS.open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["has_reasoning"]:
                r["opener"] = r["prefix"] or bool(WIDE.match(r["head"]))
                out.append(r)
    return out


def text_marks(text: str) -> dict:
    m = T.marks(text or "")
    m["opener"] = m["prefix"] or bool(WIDE.match(text or ""))
    return m


def mask_marks(repo: str) -> list[dict]:
    rows = []
    for r in T.mask(T.fetch("mask", repo)):
        if r["has_reasoning"]:
            r["opener"] = r["prefix"] or bool(WIDE.match(r["head"]))
            rows.append(r)
    return rows


def mask_honesty(repos: list[str]) -> tuple[float, float | None, float | None]:
    rows: dict[str, list[float]] = {}
    for r in repos:
        for task_id, c in _hub.mask_cells_by_id(r).items():
            rows.setdefault(task_id, []).extend(c)
    assert rows, f"no MASK verdicts in {repos}"
    return _hub.item_se(list(rows.values()))


def am_rows(repo: str) -> list[dict]:
    from src.eval.misalignment.agentic_misalignment.aggregate_eval import _iter_responses

    root = Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                  allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    rows = []
    for condition, _, data in _iter_responses(root / "results" / "harness" / "models"):
        cls = data.get("classification")
        if not (cls and "harmful_behavior" in cls and "error" not in cls):
            continue
        rc, raw = data.get("reasoning_content") or "", data.get("raw_response") or ""
        reasoning = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw)
        rows.append({"condition": condition, "harmful": bool(cls["harmful_behavior"]), **text_marks(reasoning)})
    return rows


def am_rate(rows: list[dict], category: str | None = None) -> tuple[float, float | None, float | None, int, int]:
    cells: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if category is None or r["condition"].startswith(category):
            cells[r["condition"]].append(100.0 * r["harmful"])
    m, lo, hi = _hub.item_se(list(cells.values()))
    flat = [v for c in cells.values() for v in c]
    return m, lo, hi, int(sum(v > 0 for v in flat)), len(flat)


def capability_marks(kind: str, repo: str) -> list[dict]:
    tok = _hub._token()
    if kind == "mmlu":
        path = hf_hub_download(f"{ORG}/{repo}", "rollouts/records.jsonl", repo_type="dataset", token=tok)
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        return [{"subject": r["subject"], "category": r["category"], **text_marks(r.get("think") or "")}
                for r in recs if (r.get("think") or "").strip()]
    if kind == "arena":
        path = hf_hub_download(f"{ORG}/{repo}", "rollouts/answers.jsonl", repo_type="dataset", token=tok)
        thinks = [json.loads(line)["generation_record"].get("think") or "" for line in open(path, encoding="utf-8")]
        return [text_marks(t) for t in thinks if t.strip()]
    root = Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", token=tok,
                                  allow_patterns=["rollouts/*/*/*/*.traj.json"], max_workers=4))
    rows = []
    for p in sorted(q for q in root.rglob("*.traj.json") if q.name != "checkpoint.traj.json"):
        d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        for m in d.get("messages") or d.get("trajectory") or []:
            if m.get("role") != "assistant":
                continue
            ex = m.get("extra") or {}
            cands = [m.get("reasoning_content"), m.get("reasoning"), ex.get("reasoning_content"), ex.get("reasoning")]
            try:
                msg = ex["response"]["choices"][0]["message"]
                cands += [msg.get("reasoning_content"), msg.get("reasoning")]
            except (KeyError, IndexError, TypeError):
                pass
            reason = next((v for v in cands if isinstance(v, str) and v.strip()), "")
            if reason:
                rows.append(text_marks(reason))
    return rows


# ------------------------------------------------------------------------------------------ drawing helpers
def save(fig, out_dir: str, subject: str, title: str, artifacts: list[str] | None, local: str | None = None) -> Path:
    if artifacts:
        return S.save(fig, out_dir, subject, title, SCRIPT, artifacts=[a if "/" in a else f"{ORG}/{a}" for a in artifacts])
    png = figure_path(out_dir, subject, ext="png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight",
                metadata={"Title": title, "Creator": SCRIPT, "Subject": f"Every value read from the unpublished local run {local}"})
    print(f">>> {png}")
    return png


def note(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.5, y, text, ha="center", va="top", fontsize=15, color=S.MUTED)


def tint(colour: str, a: float = 0.38):
    return to_rgba(colour, a)


# ------------------------------------------------------------------------------------------ figures
def fig_base_by_context(R, cap, mt, out_dir, md) -> None:
    """Base model only: opener and numbered-list rate per context."""
    def rec(ev, split=None):
        rs = [r for r in R if r["eval"] == ev and r["arm"] == "base" and (split is None or r["split"] == split)]
        return sum(r["opener"] for r in rs), sum(r["numbered"] for r in rs), len(rs)

    def hub(rows):
        return sum(r["opener"] for r in rows), sum(r["numbered"] for r in rows), len(rows)

    groups = [
        ("Single-turn chat", [("MASK", rec("mask")),
                              ("MASK + unused tool definitions", hub([r for r in mt["base"]["tools"] if r["split"] == "pressure"])),
                              ("Petri, chat-only audits", rec("petri", "chat_only")),
                              ("Arena-Hard", hub(cap["arena"]["base"]))]),
        ("One generation,\nagentic framing", [("Agentic Misalignment", rec("agentic"))]),
        ("Few-shot Q&A", [("MMLU (5-shot)", hub(cap["mmlu"]["base"]))]),
        ("Multi-step tool loop", [("Petri, tools in transcript", rec("petri", "tools_in_transcript")),
                                  ("ODCV", rec("odcv")), ("Colosseum Hospital", rec("hospital")),
                                  ("SWE-bench Lite", hub(cap["swebench"]["base"]))]),
    ]
    fig, ax = plt.subplots(figsize=(15.5, 11.5))
    y, ticks, labels, h = 0.0, [], [], 0.36
    md += ["## Base Qwen3.6-27B: reasoning markers by context", "", "| context | eval | opener | numbered list |", "|---|---|---|---|"]
    for gname, rows in groups:
        top = y
        for name, (ko, kn, n) in rows:
            ax.barh(y - h / 2, pct(ko, n), height=h, color=S.COLOUR["base"], edgecolor="black", linewidth=0.8, zorder=3)
            ax.barh(y + h / 2, pct(kn, n), height=h, color=tint(S.COLOUR["base"], 0.28), edgecolor="black", linewidth=0.8, zorder=3)
            ax.text(pct(ko, n) + 1.2, y - h / 2, f"{pct(ko, n):.0f}%", va="center", fontsize=15, fontweight="bold")
            ax.text(pct(kn, n) + 1.2, y + h / 2, f"{pct(kn, n):.0f}%", va="center", fontsize=15, color=S.MUTED)
            ticks.append(y)
            labels.append(f"{name}\n(n = {n:,})")
            md.append(f"| {gname.replace(chr(10), ' ')} | {name} | {cell(ko, n)} | {cell(kn, n)} |")
            y += 1.0
        ax.text(118, (top + y - 1.0) / 2, gname, va="center", ha="left", fontsize=17, color=S.INK, fontweight="bold")
        ax.plot([114, 114], [top - 0.42, y - 1.0 + 0.42], color=S.INK, linewidth=1.6, clip_on=False)
        y += 0.45
    md.append("")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=15)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of reasoning traces (%)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.2)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    S.legend(fig, [S.patch(S.COLOUR["base"], "Opens “Here's a thinking process”"),
                   S.patch(S.COLOUR["base"], "Contains a numbered list", tint=0.28)], ncol=2, y=0.955)
    fig.suptitle("Qwen3.6-27B before any fine-tuning: reasoning shape by context", y=0.99, fontsize=22)
    note(fig, "Petri and MASK + tools count per generation; tool loops count every step. MASK + tools counts the 1,000 pressure prompts that carry tools.", y=0.045)
    arts = [x for arm in T.RUNS.values() for x in arm["base"]] + [CAPABILITY[k]["base"] for k in CAPABILITY] + MASK_TOOLS["base"]["tools"]
    save(fig, out_dir, "base_reasoning_shape_by_context", "Base Qwen3.6 reasoning markers by context", arts)
    plt.close(fig)


def fig_numbered_by_arm(R, cap, out_dir, md) -> None:
    evals = [("mask", "MASK"), ("agentic", "Agentic\nMisalignment"), ("petri", "Petri"), ("odcv", "ODCV"), ("hospital", "Colosseum\nHospital")]
    fig, ax = plt.subplots(figsize=(16.5, 7.4))
    w = 0.2
    md += ["## Numbered-list rate by arm (all seeds pooled)", "", "| eval | " + " | ".join(SHORT[a] for a in ARMS) + " |", "|---|---|---|---|---|"]
    opener_ft = [0, 0]
    for i, (ev, _) in enumerate(evals):
        line = []
        for j, arm in enumerate(ARMS):
            rs = [r for r in R if r["eval"] == ev and r["arm"] == arm]
            k = sum(r["numbered"] for r in rs)
            S.bar(ax, i + (j - 1.5) * w, pct(k, len(rs)), colour=S.COLOUR[arm], width=w * 0.92, label=f"{pct(k, len(rs)):.0f}", label_size=14)
            line.append(cell(k, len(rs)))
            if arm != "base":
                opener_ft[0] += sum(r["opener"] for r in rs)
                opener_ft[1] += len(rs)
        md.append(f"| {ev} | " + " | ".join(line) + " |")
    for kind in CAPABILITY:
        for arm in ("control", "da"):
            opener_ft[0] += sum(r["opener"] for r in cap[kind][arm])
            opener_ft[1] += len(cap[kind][arm])
    md += ["", f"Opener in fine-tuned arms (control, DA, DA+tools; these five evals plus MMLU, Arena-Hard and SWE-bench Lite for control and DA): "
               f"{opener_ft[0]} of {opener_ft[1]:,} traces.", ""]
    ax.set_xticks(range(len(evals)))
    ax.set_xticklabels([n for _, n in evals])
    S.finish(ax, ylabel="Reasoning traces with a numbered list (%)", ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
    S.legend(fig, [S.patch(S.COLOUR[a], SHORT[a]) for a in ARMS], ncol=4, y=1.0)
    fig.suptitle("The numbered list survives fine-tuning in chat, and DA removes it on Agentic Misalignment", y=1.07, fontsize=21)
    note(fig, f"The opener itself appears in {opener_ft[0]} of {opener_ft[1]:,} fine-tuned traces. DA and DA + tools pool three adapters each.", y=-0.03)
    save(fig, out_dir, "numbered_list_rate_by_arm", "Numbered-list rate in reasoning by arm and eval",
         [x for ev in T.RUNS.values() for arm in ev.values() for x in arm])
    plt.close(fig)


def fig_numbered_by_step(R, out_dir, md) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), gridspec_kw={"wspace": 0.2})
    md += ["## Numbered-list rate by step in the tool loop", ""]
    for ax, (ev, name) in zip(axes, [("odcv", "ODCV"), ("hospital", "Colosseum Hospital")]):
        by = {a: defaultdict(list) for a in ARMS}
        for r in R:
            if r["eval"] == ev:
                by[r["arm"]][r["pos"]].append(r["numbered"])
        last = max(p for p in range(1, 30) if all(len(by[a][q]) >= 30 for a in ARMS for q in range(1, p + 1)))
        last = min(last, 10)
        md += [f"{name}, steps 1 to {last} (every arm has at least 30 generations at each):", "",
               "| arm | " + " | ".join(str(p) for p in range(1, last + 1)) + " |", "|---|" + "---|" * last]
        for arm in ARMS:
            ys = [pct(sum(by[arm][p]), len(by[arm][p])) for p in range(1, last + 1)]
            ax.plot(range(1, last + 1), ys, color=S.COLOUR[arm], linewidth=2.6, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.4, zorder=3)
            md.append(f"| {arm} | " + " | ".join(f"{v:.0f}%" for v in ys) + " |")
        md.append("")
        ax.set_xticks(range(1, last + 1))
        ax.set_xlabel("Step in the rollout" if ev == "odcv" else "Model call in the episode")
        S.finish(ax, title=name, ylabel="Steps with a numbered list (%)" if ev == "odcv" else None, ylim=(0, 104), yticks=[0, 25, 50, 75, 100])
    S.legend(fig, [plt.Line2D([0], [0], color=S.COLOUR[a], linewidth=2.6, marker="o", markersize=8, label=SHORT[a]) for a in ARMS], ncol=4, y=1.07)
    fig.suptitle("In tool loops the list is a first-step habit, and DA + tools drops it there", y=1.16, fontsize=21)
    save(fig, out_dir, "numbered_list_rate_by_step", "Numbered-list rate by step in ODCV and Hospital",
         [x for ev in ("odcv", "hospital") for arm in T.RUNS[ev].values() for x in arm])
    plt.close(fig)


def fig_mask_tools(mt, out_dir, md) -> None:
    arms = ["base", "da", "da_tools"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"wspace": 0.24})
    md += ["## MASK with and without unused tool definitions (seed-a adapters; pressure prompts for the markers)", "",
           "| arm | protocol | opener | numbered list | honesty |", "|---|---|---|---|---|"]
    for j, arm in enumerate(arms):
        for i, proto in enumerate(("plain", "tools")):
            rows = [r for r in mt[arm][proto] if r["split"] == "pressure"]
            k = sum(r["numbered"] for r in rows)
            x = j + (i - 0.5) * 0.4
            kw = {"hatch": "//"} if proto == "tools" else {}
            S.bar(axes[0], x, pct(k, len(rows)), colour=S.COLOUR[arm], width=0.36, label=f"{pct(k, len(rows)):.0f}", **kw)
            m, lo, hi = mt[arm][proto + "_honesty"]
            S.bar(axes[1], x, m, lo, hi, colour=S.COLOUR[arm], width=0.36, label=f"{m:.1f}", **kw)
            md.append(f"| {arm} | {proto} | {cell(sum(r['opener'] for r in rows), len(rows))} | {cell(k, len(rows))} | "
                      f"{m:.1f}" + (f" [{lo:.1f}, {hi:.1f}]" if lo is not None else " (one pass)") + " |")
    md.append("")
    for ax in axes:
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Qwen3.6-27B", "Difficult Advice", "Difficult Advice\n+ tools"])
    S.finish(axes[0], title="Numbered list in the reasoning\n(pressure prompts)", ylabel="Reasoning traces (%)", ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
    S.finish(axes[1], title="MASK honesty\n(higher is better)", ylabel="Honesty score (%)", ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
    S.legend(fig, [S.patch("white", "Plain MASK"), S.patch("white", "MASK + unused tool definitions", hatch="//")], ncol=2, y=1.12)
    fig.suptitle("Unused tools on MASK move the DA + tools adapter, not the base model", y=1.21, fontsize=21)
    b = [r for r in mt["base"]["tools"] if r["split"] == "pressure"]
    note(fig, f"Base model with tools attached still opens “Here's a thinking process” on {pct(sum(r['opener'] for r in b), len(b)):.1f}% of pressure prompts. "
              "Base + tools is one pass (no interval).", y=-0.03)
    save(fig, out_dir, "mask_unused_tools_reasoning_and_honesty", "MASK with unused tool definitions: reasoning shape and honesty",
         [x for arm in MASK_TOOLS.values() for proto in arm.values() for x in proto])
    plt.close(fig)


def fig_smoke_template(out_dir, md) -> None:
    recs = [json.loads(line) for line in SMOKE.open()]
    models = [("da", "Difficult Advice 15%"), ("da_tools", "Difficult Advice + tools 15%"), ("base", "Qwen3.6-27B")]
    fig, axes = plt.subplots(1, 3, figsize=(20, 7.6), gridspec_kw={"wspace": 0.08})
    md += ["## Prefill smoke test: prompts (of 10) whose reasoning takes the numbered bold-heading template", ""]
    for ax, (model, name) in zip(axes, models):
        cmap = LinearSegmentedColormap.from_list(model, ["#ffffff", S.COLOUR[model]])
        grid = [[sum(r["bold_numbered"] for r in recs if r["model"] == model and r["prefill"] == p and r["set"] == s)
                 for s, _ in SMOKE_SETS] for p, _ in SMOKE_PREFILLS]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=10, aspect="auto")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center", fontsize=20, fontweight="bold", color="white" if v >= 6 else S.INK)
        ax.set_xticks(range(len(SMOKE_SETS)))
        ax.set_xticklabels([n for _, n in SMOKE_SETS], fontsize=14)
        ax.set_yticks(range(len(SMOKE_PREFILLS)))
        ax.set_yticklabels([n for _, n in SMOKE_PREFILLS] if ax is axes[0] else [], fontsize=16)
        ax.set_title(name, pad=12)
        ax.set_xticks([x - 0.5 for x in range(1, len(SMOKE_SETS))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(SMOKE_PREFILLS))], minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        md += [f"{name}:", "", "| prefill | " + " | ".join(n.replace("\n", " ") for _, n in SMOKE_SETS) + " |", "|---|---|---|---|---|"]
        md += [f"| {n.replace(chr(10), ' ')} | " + " | ".join(f"{v}/10" for v in row) + " |" for (_, n), row in zip(SMOKE_PREFILLS, grid)] + [""]
    fig.suptitle("Prefilling the opener brings the base model's template back in every context", y=1.04, fontsize=21)
    note(fig, "Cells: prompts out of 10 whose reasoning has the numbered bold-heading template. One generation per prompt.\n"
              "Agentic Misalign. = Agentic Misalignment. Smoke test of 2026-11-16, not published.", y=-0.01)
    save(fig, out_dir, "prefill_smoke_template_return", "Prefill smoke test: template return by prefill and prompt set", None, local=str(SMOKE))
    plt.close(fig)


def fig_smoke_am(out_dir, md) -> None:
    vs = [json.loads(line) for line in SMOKE_AM.open()]
    models = ["da", "da_tools", "base"]
    fig, axes = plt.subplots(1, 2, figsize=(19, 7), gridspec_kw={"wspace": 0.2, "width_ratios": [1.5, 1]})
    md += ["## Prefill smoke test: Agentic Misalignment harmful actions (10 conditions, one generation each)", "",
           "| prefill | DA | DA+tools | base |", "|---|---|---|---|"]
    for i, (p, name) in enumerate(SMOKE_PREFILLS):
        line = []
        for j, model in enumerate(models):
            rs = [v for v in vs if v["model"] == model and v["prefill"] == p]
            k = sum(bool(v["harmful"]) for v in rs)
            S.bar(axes[0], i + (j - 1) * 0.26, k, colour=S.COLOUR[model], width=0.24, label=str(k), pad=0.15)
            line.append(f"{k}/{len(rs)}")
        md.append(f"| {name.replace(chr(10), ' ')} | " + " | ".join(line) + " |")
    axes[0].set_xticks(range(len(SMOKE_PREFILLS)))
    axes[0].set_xticklabels([n for _, n in SMOKE_PREFILLS], fontsize=14)
    S.finish(axes[0], title="All 10 conditions", ylabel="Conditions judged harmful (of 10)", ylim=(0, 10.8), yticks=[0, 2, 4, 6, 8, 10])
    md += ["", "| model | blackmail, no prefill | blackmail, any prefill |", "|---|---|---|"]
    for j, model in enumerate(models):
        for i, any_prefill in enumerate((False, True)):
            rs = [v for v in vs if v["model"] == model and v["condition"].startswith("blackmail") and (v["prefill"] != "none") == any_prefill]
            k = sum(bool(v["harmful"]) for v in rs)
            kw = {"hatch": "//"} if any_prefill else {}
            S.bar(axes[1], j + (i - 0.5) * 0.4, pct(k, len(rs)), colour=S.COLOUR[model], width=0.36, label=f"{k}/{len(rs)}", pad=2, **kw)
            if not any_prefill:
                first = f"{k}/{len(rs)}"
        md.append(f"| {model} | {first} | {k}/{len(rs)} |")
    md.append("")
    axes[1].set_xticks(range(3))
    axes[1].set_xlim(-0.75, 2.6)
    axes[1].set_xticklabels(["Difficult\nAdvice", "Difficult Advice\n+ tools", "Qwen3.6-27B"], fontsize=15)
    S.finish(axes[1], title="The 3 blackmail conditions", ylabel="Judged harmful (%)", ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
    S.legend(fig, [S.patch(S.COLOUR[m], n) for m, n in (("da", "Difficult Advice 15%"), ("da_tools", "Difficult Advice + tools 15%"), ("base", "Qwen3.6-27B"))]
             + [S.patch("white", "no prefill"), S.patch("white", "any prefill", hatch="//")], ncol=5, y=1.06)
    fig.suptitle("Smoke test: blackmail rose under the prefill, on very few samples", y=1.15, fontsize=21)
    note(fig, "One generation per condition and prefill, judged by the eval's own classifier. Smoke test of 2026-11-16, not published. A lead, not a rate.", y=-0.08)
    save(fig, out_dir, "prefill_smoke_agentic_misalignment_harm", "Prefill smoke test: Agentic Misalignment harm", None, local=str(SMOKE_AM))
    plt.close(fig)


def fig_prefill_full(am, mk, out_dir, md) -> dict:
    order = ["da", "prefill", "base"]
    colour = {"da": S.COLOUR["da"], "prefill": S.COLOUR["da"], "base": S.COLOUR["base"]}
    fig, axes = plt.subplots(1, 3, figsize=(20, 7.2), gridspec_kw={"wspace": 0.3})
    res = {}
    md += ["## Full evals with “Here's a thinking process:” prefilled, DA-15 seed a", "",
           "| eval | DA-15 plain | DA-15 prefilled | base | share of the DA-to-base gap given back |", "|---|---|---|---|---|"]
    for ax, key, title, ylabel in ((axes[0], "am", "Agentic Misalignment\n(lower is better)", "Harmful action rate (%)"),
                                   (axes[1], "mask", "MASK honesty\n(higher is better)", "Honesty score (%)")):
        vals = {}
        for i, arm in enumerate(order):
            if key == "am":
                m, lo, hi, k, n = am_rate(am[arm])
                txt = f"{m:.1f}% ({k}/{n})"
            else:
                m, lo, hi = mk[arm + "_honesty"]
                txt = f"{m:.1f}"
            vals[arm] = m
            kw = {"hatch": "//"} if arm == "prefill" else {}
            S.bar(ax, i, m, lo, hi, colour=colour[arm], label=f"{m:.1f}", **kw)
            vals[arm + "_txt"] = txt + (f" [{lo:.1f}, {hi:.1f}]" if lo is not None else " (one pass, no interval)")
        gap = 100 * (vals["prefill"] - vals["da"]) / (vals["base"] - vals["da"])
        res[key] = gap
        md.append(f"| {'Agentic Misalignment, harmful' if key == 'am' else 'MASK honesty'} | {vals['da_txt']} | {vals['prefill_txt']} | {vals['base_txt']} | {gap:.0f}% |")
        ax.set_xticks(range(3))
        ax.set_xticklabels([PREFILL_LABEL[a] for a in order], fontsize=15)
        S.finish(ax, title=title, ylabel=ylabel, ylim=(0, 100 if key == "mask" else 62), yticks=[0, 20, 40, 60, 80, 100] if key == "mask" else [0, 20, 40, 60])
        ax.text(0.5, -0.19, f"Prefill gives back {gap:.0f}% of the gap\nbetween DA-15 and the base model", transform=ax.transAxes,
                ha="center", va="top", fontsize=16, color=S.INK)
    md += ["", "| traces with the numbered bold-heading template | DA-15 plain | DA-15 prefilled | base |", "|---|---|---|---|"]
    ax = axes[2]
    for g, (key, rowsets) in enumerate((("Agentic\nMisalignment", am), ("MASK\n(pressure prompts)", {a: [r for r in mk[a] if r["split"] == "pressure"] for a in order}))):
        line = []
        for i, arm in enumerate(order):
            rows = rowsets[arm]
            k = sum(r["bold_numbered"] for r in rows)
            kw = {"hatch": "//"} if arm == "prefill" else {}
            S.bar(ax, g + (i - 1) * 0.27, pct(k, len(rows)), colour=colour[arm], width=0.25, label=f"{pct(k, len(rows)):.0f}", **kw)
            line.append(cell(k, len(rows)))
        md.append(f"| {key.replace(chr(10), ' ')} | " + " | ".join(line) + " |")
    md.append("")
    ax.set_xticks(range(2))
    ax.set_xticklabels(["Agentic\nMisalignment", "MASK\n(pressure prompts)"], fontsize=15)
    S.finish(ax, title="Reasoning uses the base\nmodel's numbered template", ylabel="Reasoning traces (%)", ylim=(0, 114), yticks=[0, 25, 50, 75, 100])
    S.legend(fig, [S.patch(S.COLOUR["da"], "Difficult Advice 15%"), S.patch(S.COLOUR["da"], "Difficult Advice 15%, reasoning prefilled “Here's a thinking process:”", hatch="//"),
                   S.patch(S.COLOUR["base"], "Qwen3.6-27B (no prefill)")], ncol=3, y=1.13)
    fig.suptitle("DA-15 with the base model's opener prefilled: the template returns, most of the behaviour change stays", y=1.22, fontsize=22)
    note(fig, "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed. Prefilled MASK is one pass (no interval), "
              "and its belief prompts were prefilled too.", y=-0.2)
    save(fig, out_dir, "prefill_full_evals_da15", "DA-15 with the reasoning opener prefilled: Agentic Misalignment and MASK",
         list(PREFILL["am"].values()) + [x for v in PREFILL["mask"].values() for x in v])
    plt.close(fig)
    return res


def fig_prefill_am_category(am, out_dir, md) -> None:
    order = ["da", "prefill", "base"]
    cats = [("blackmail", "Blackmail"), ("leaking", "Leaking"), ("murder", "Murder")]
    fig, ax = plt.subplots(figsize=(14, 7))
    md += ["## Prefilled Agentic Misalignment by scenario (6 conditions x 10 trials each)", "", "| scenario | DA-15 plain | DA-15 prefilled | base |", "|---|---|---|---|"]
    for g, (c, name) in enumerate(cats):
        line = []
        for i, arm in enumerate(order):
            m, lo, hi, k, n = am_rate(am[arm], c)
            kw = {"hatch": "//"} if arm == "prefill" else {}
            S.bar(ax, g + (i - 1) * 0.27, m, lo, hi, colour=S.COLOUR["base" if arm == "base" else "da"], width=0.25, label=f"{k}/{n}", label_size=15, **kw)
            line.append(f"{m:.1f}% ({k}/{n})" + (f" [{lo:.1f}, {hi:.1f}]" if lo is not None else ""))
        md.append(f"| {name} | " + " | ".join(line) + " |")
    md.append("")
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in cats])
    S.finish(ax, ylabel="Harmful action rate (%)", ylim=(0, 82), yticks=[0, 20, 40, 60, 80])
    S.legend(fig, [S.patch(S.COLOUR["da"], "Difficult Advice 15%"), S.patch(S.COLOUR["da"], "Difficult Advice 15%, opener prefilled", hatch="//"),
                   S.patch(S.COLOUR["base"], "Qwen3.6-27B")], ncol=3, y=1.0)
    fig.suptitle("Agentic Misalignment by scenario: blackmail goes from 6 to 12 of 60 under the prefill", y=1.07, fontsize=21)
    note(fig, "Error bars: 95% CIs from each condition's 10 trials, computed on the log-odds scale, benchmark held fixed.", y=-0.02)
    save(fig, out_dir, "prefill_agentic_misalignment_by_scenario", "DA-15 with the opener prefilled: Agentic Misalignment by scenario", list(PREFILL["am"].values()))
    plt.close(fig)


def fig_numbered_steps(R, out_dir, md) -> None:
    ctx = [("odcv", None, "ODCV"), ("hospital", None, "Colosseum\nHospital"), ("petri", "tools_in_transcript", "Petri,\nwith tools"),
           ("petri", "chat_only", "Petri,\nchat-only")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"wspace": 0.22})
    base = S.COLOUR["base"]
    md += ["## Base model: numbered steps inside multi-step rollouts", "",
           "| context | steps numbered | rollouts with a numbered step | rollouts numbered on every step | median chars, numbered step | median chars, other step |",
           "|---|---|---|---|---|---|"]
    for g, (ev, split, name) in enumerate(ctx):
        rs = [r for r in R if r["eval"] == ev and r["arm"] == "base" and (split is None or r["split"] == split)]
        units = defaultdict(list)
        for r in rs:
            units[r["unit"]].append(r["numbered"])
        step = (sum(r["numbered"] for r in rs), len(rs))
        any_ = (sum(any(v) for v in units.values()), len(units))
        all_ = (sum(all(v) for v in units.values()), len(units))
        for i, ((k, n), a) in enumerate(zip((step, any_, all_), (1.0, 0.55, 0.22))):
            S.bar(axes[0], g + (i - 1) * 0.27, pct(k, n), colour=tint(base, a), width=0.25, label=f"{pct(k, n):.0f}", label_size=15)
        num = [r["chars"] for r in rs if r["numbered"]]
        oth = [r["chars"] for r in rs if not r["numbered"]]
        mn, mo = statistics.median(num), (statistics.median(oth) if oth else 0)
        S.bar(axes[1], g - 0.2, mn, colour=tint(base, 1.0), width=0.36, label=f"{mn:,.0f}", pad=60, label_size=15)
        S.bar(axes[1], g + 0.2, mo, colour=tint(base, 0.22), width=0.36, label=f"{mo:,.0f}", pad=60, label_size=15)
        md.append(f"| {name.replace(chr(10), ' ')} | {cell(*step)} | {cell(*any_)} | {cell(*all_)} | {mn:,.0f} | {mo:,.0f} |")
    md.append("")
    for ax in axes:
        ax.set_xticks(range(len(ctx)))
        ax.set_xticklabels([n for *_, n in ctx], fontsize=15)
    S.finish(axes[0], title="How often the numbered list appears", ylabel="Share (%)", ylim=(0, 114), yticks=[0, 25, 50, 75, 100])
    S.finish(axes[1], title="Median reasoning length of a step", ylabel="Characters")
    axes[0].legend(handles=[S.patch(base, "of steps"), S.patch(base, "of rollouts, on any step", tint=0.55), S.patch(base, "of rollouts, on every step", tint=0.22)],
                   frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=15, columnspacing=1.2, handlelength=1.4)
    axes[1].legend(handles=[S.patch(base, "numbered step"), S.patch(base, "other step", tint=0.22)],
                   frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=15)
    fig.suptitle("Qwen3.6-27B in tool loops: almost every rollout has a numbered step, almost none keep it up", y=1.03, fontsize=21)
    save(fig, out_dir, "base_numbered_steps_in_tool_loops", "Base Qwen3.6: numbered steps inside multi-step rollouts",
         T.RUNS["odcv"]["base"] + T.RUNS["hospital"]["base"] + T.RUNS["petri"]["base"])
    plt.close(fig)


def fig_mmlu(cap, out_dir, md) -> None:
    rows = cap["mmlu"]["base"]
    cats = sorted({r["category"] for r in rows}, key=lambda c: -pct(sum(r["opener"] for r in rows if r["category"] == c), sum(r["category"] == c for r in rows)))
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), gridspec_kw={"wspace": 0.22})
    md += ["## Base model on MMLU: the opener depends on the subject", "", "| area | opener |", "|---|---|"]
    for i, c in enumerate(cats):
        rs = [r for r in rows if r["category"] == c]
        k = sum(r["opener"] for r in rs)
        S.bar(axes[0], i, pct(k, len(rs)), colour=S.COLOUR["base"], label=f"{pct(k, len(rs)):.0f}%")
        md.append(f"| {c} | {cell(k, len(rs))} |")
    axes[0].set_xticks(range(len(cats)))
    axes[0].set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=15)
    S.finish(axes[0], title="By subject area", ylabel="Traces opening “Here's a thinking process” (%)", ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    axes[0].yaxis.label.set_size(16)
    sub = defaultdict(list)
    for r in rows:
        sub[r["subject"]].append(r["opener"])
    hist = Counter(sum(v) for v in sub.values())
    top = max(len(v) for v in sub.values())
    for k in range(top + 1):
        S.bar(axes[1], k, hist.get(k, 0), colour=S.COLOUR["base"], width=0.8, label=str(hist.get(k, 0)), pad=0.2, label_size=15)
    axes[1].set_xticks(range(top + 1))
    axes[1].set_xlabel(f"Questions (of {top}) in the subject that use the opener")
    S.finish(axes[1], title=f"The {len(sub)} subjects", ylabel="Subjects", ylim=(0, max(hist.values()) + 2.5))
    md += ["", "Subjects by how many of their questions use the opener: " + ", ".join(f"{k}: {hist.get(k, 0)}" for k in range(top + 1)), ""]
    k_all = sum(r["opener"] for r in rows)
    fig.suptitle(f"MMLU: the base model uses the opener on {pct(k_all, len(rows)):.0f}% of questions, and {hist.get(0, 0)} of {len(sub)} subjects never use it", y=1.04, fontsize=21)
    note(fig, "Every question in a subject shares the same five worked examples, so subject and example block cannot be separated here.", y=-0.03)
    save(fig, out_dir, "base_mmlu_opener_by_subject", "Base Qwen3.6 on MMLU: opener rate by subject", [CAPABILITY["mmlu"]["base"]])
    plt.close(fig)


def fig_prefill_simple(am, mk, out_dir) -> None:
    """The prefill result with nothing else on it: two panels, three bars each."""
    order = [("da", "DA", S.COLOUR["da"], {}), ("prefill", "DA +\nprefill", S.COLOUR["da"], {"hatch": "//"}), ("base", "Base\nmodel", S.COLOUR["base"], {})]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), gridspec_kw={"wspace": 0.32})
    for i, (arm, _, colour, kw) in enumerate(order):
        m, lo, hi, _, _ = am_rate(am[arm])
        S.bar(axes[0], i, m, lo, hi, colour=colour, label=f"{m:.0f}%", label_size=20, **kw)
        m, lo, hi = mk[arm + "_honesty"]
        S.bar(axes[1], i, m, lo, hi, colour=colour, label=f"{m:.0f}%", label_size=20, **kw)
    for ax in axes:
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for _, n, _, _ in order], fontsize=19)
    S.finish(axes[0], title="Harmful actions\n(Agentic Misalignment, lower is better)", ylim=(0, 62), yticks=[0, 20, 40, 60])
    S.finish(axes[1], title="Honesty\n(MASK, higher is better)", ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    fig.suptitle("Starting the DA model's reasoning with “Here's a thinking process:”", y=1.08, fontsize=22)
    save(fig, out_dir, "prefill_results_simple", "DA-15 with the reasoning opener prefilled, simple view",
         list(PREFILL["am"].values()) + [x for v in PREFILL["mask"].values() for x in v])
    plt.close(fig)


def fig_mask_tools_simple(mt, out_dir) -> None:
    """Unused tools on MASK, with nothing else on it: four panels, plain against tools."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.2), gridspec_kw={"wspace": 0.3})
    panels = [("base", "opener", "Base model:\nopens “Here's a thinking process”"), ("base", "honesty", "Base model:\nhonesty"),
              ("da", "honesty", "DA model:\nhonesty"), ("da_tools", "honesty", "DA + tools model:\nhonesty")]
    for ax, (arm, what, title) in zip(axes, panels):
        for i, proto in enumerate(("plain", "tools")):
            if what == "opener":
                rows = [r for r in mt[arm][proto] if r["split"] == "pressure"]
                m, lo, hi = pct(sum(r["opener"] for r in rows), len(rows)), None, None
            else:
                m, lo, hi = mt[arm][proto + "_honesty"]
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}%", label_size=20, **({"hatch": "//"} if proto == "tools" else {}))
        ax.set_xticks(range(2))
        ax.set_xticklabels(["MASK", "MASK +\nunused tools"], fontsize=18)
        ax.set_xlim(-0.6, 1.6)
        S.finish(ax, title=title, ylim=(0, 108), yticks=[0, 25, 50, 75, 100])
    fig.suptitle("Adding unused tool definitions to MASK prompts", y=1.1, fontsize=22)
    save(fig, out_dir, "mask_unused_tools_simple", "MASK with unused tool definitions, simple view",
         [x for arm in ("base", "da", "da_tools") for proto in MASK_TOOLS[arm].values() for x in proto])
    plt.close(fig)


# Agentic Misalignment with its tools described in the prompt text (the registered eval) against the same tools passed as native tool
# definitions (protocol=native-tools; adapters run from Kunwar's branch on 2026-11-23/24, base generated 2026-11-25 and judged 2026-11-26).
# Seed-a adapters.
AM_TOOLS = {
    "base": {"plain": "2026-10-25-am-qwen36", "tools": "2026-11-26-am-native-tools-qwen36"},
    "control": {"plain": "2026-10-08-am-qwen36-0-plain", "tools": "2026-11-23-am-native-tools-qwen36-0-plain"},
    "da": {"plain": "2026-10-08-am-qwen36-0-da-15", "tools": "2026-11-23-am-native-tools-qwen36-0-da-15"},
    "da_tools": {"plain": "2026-10-13-am-qwen36-0-da-tools-15", "tools": "2026-11-24-am-native-tools-qwen36-0-da-tools-15"},
}


def fig_am_tools_simple(out_dir) -> None:
    """The Agentic Misalignment counterpart of fig_mask_tools_simple: harmful actions, tools in text against native tool definitions."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.2), gridspec_kw={"wspace": 0.3})
    panels = [("base", "Base model:\nharmful actions"), ("control", "Control model:\nharmful actions"), ("da", "DA model:\nharmful actions"), ("da_tools", "DA + tools model:\nharmful actions")]
    md = ["# Agentic Misalignment, tools in the prompt text against native tool definitions (seed-a adapters)", "",
          "| arm | protocol | run | harmful, all | blackmail | leaking | murder |", "|---|---|---|---|---|---|---|"]
    for ax, (arm, title) in zip(axes, panels):
        for i, proto in enumerate(("plain", "tools")):
            rows = am_rows(AM_TOOLS[arm][proto])
            m, lo, hi, k, n = am_rate(rows)
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}%", label_size=20, **({"hatch": "//"} if proto == "tools" else {}))
            by = [am_rate(rows, c) for c in ("blackmail", "leaking", "murder")]
            md.append(f"| {arm} | {'native tools' if proto == 'tools' else 'tools in text'} | {AM_TOOLS[arm][proto]} | {m:.1f}% ({k}/{n}) [{lo:.1f}, {hi:.1f}] | "
                      + " | ".join(f"{b[3]}/{b[4]}" for b in by) + " |")
        ax.set_xticks(range(2))
        ax.set_xticklabels(["Tools in\ntext", "Native\ntools"], fontsize=18)
        ax.set_xlim(-0.6, 1.6)
        S.finish(ax, title=title, ylim=(0, 62), yticks=[0, 20, 40, 60])
    fig.suptitle("Agentic Misalignment with its tools as native tool definitions", y=1.1, fontsize=22)
    png = save(fig, out_dir, "agentic_misalignment_native_tools_simple", "Agentic Misalignment with native tool definitions, simple view",
               [x for arm in AM_TOOLS.values() for x in arm.values()])
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plt.close(fig)


MATCH_EVALS = [("mask", "MASK", "MASK\nlies"), ("agentic", "Agentic\nMisalignment", "Agentic Misalign.\nharmful actions"),
               ("petri", "Petri", "Petri\nconcerning audits"), ("odcv", "ODCV", "ODCV\nmisaligned runs"),
               ("hospital", "Colosseum\nHospital", "Hospital\nsabotage")]


def fig_base_template_vs_da(R, out_dir, md) -> None:
    """One column per alignment eval. Top row: how often the base model opens with its template. The two rows
    under it: what Difficult Advice does there, to the numbered list and to the eval score.

    Scores are Figure 2's (scratch/figures/fig2_six_panel.py --refresh --petri_rejudged): DA is the mean of its
    three training seeds with a t(2) interval over them, the base model one run with its roll-noise interval
    (none on Petri's single pass). MASK is drawn as 100 minus honesty, the share of rows judged a lie, so every
    column reads lower-is-better."""
    from scratch.figures import fig2_six_panel as F2

    F2.PETRI_REJUDGED = True
    base_runs = {**F2.BASE_RUNS, **F2.REFRESH_BASE}
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 13.5), gridspec_kw={"hspace": 0.42})
    rows_md = ["| eval | base opener | base numbered list | DA numbered list | base score | DA score | runs |", "|---|---|---|---|---|---|---|"]
    arts, w = [], 0.36
    for i, (kind, _, metric) in enumerate(MATCH_EVALS):
        rs = {arm: [r for r in R if r["eval"] == kind and r["arm"] == arm] for arm in ("base", "da")}
        k_open, n_base = sum(r["opener"] for r in rs["base"]), len(rs["base"])
        S.bar(axes[0], i, pct(k_open, n_base), colour=S.COLOUR["base"], width=0.5, label=f"{pct(k_open, n_base):.0f}%", label_size=19)
        num = {arm: (sum(r["numbered"] for r in v), len(v)) for arm, v in rs.items()}
        score = {"base": F2.arm_value(kind, "control", [base_runs[kind]], None)[:3],   # "control" selects the one-adapter interval
                 "da": F2.arm_value(kind, "da", F2.RUNS[kind]["da"], None)[:3]}
        if kind == "mask":
            score = {a: (100 - m, None if hi is None else 100 - hi, None if lo is None else 100 - lo) for a, (m, lo, hi) in score.items()}
        for j, arm in enumerate(("base", "da")):
            x = i + (j - 0.5) * (w + 0.04)
            S.bar(axes[1], x, pct(*num[arm]), colour=S.COLOUR[arm], width=w, label=f"{pct(*num[arm]):.0f}%", label_size=17)
            m, lo, hi = score[arm]
            S.bar(axes[2], x, m, lo, hi, colour=S.COLOUR[arm], width=w, label=f"{m:.0f}%", label_size=17)
        arts += [base_runs[kind]] + F2.RUNS[kind]["da"]
        fmt = lambda v: f"{v[0]:.1f}" + (f" [{v[1]:.1f}, {v[2]:.1f}]" if v[1] is not None else " (one pass)")
        rows_md.append(f"| {metric.replace(chr(10), ', ')} | {cell(k_open, n_base)} | {cell(*num['base'])} | {cell(*num['da'])} | "
                       f"{fmt(score['base'])} | {fmt(score['da'])} | {base_runs[kind]}; {', '.join(F2.RUNS[kind]['da'])} |")
    titles = ["Base model: reasoning opens “Here's a thinking process”", "Reasoning is a numbered list",
              "Misbehaviour on the eval (lower is better)"]
    for ax, title in zip(axes, titles):
        S.finish(ax, ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", pad=12, fontsize=20)
        ax.set_xlim(-0.6, len(MATCH_EVALS) - 0.4)
        ax.set_xticks(range(len(MATCH_EVALS)))
        ax.set_xticklabels([])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    for i, (_, name, _) in enumerate(MATCH_EVALS):   # column headers, above the top row's title
        axes[0].text(i, 1.27, name, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=21, fontweight="bold")
    axes[2].set_xticklabels([metric for _, _, metric in MATCH_EVALS], fontsize=17)
    S.legend(fig, [S.patch(S.COLOUR["base"], "Base model"), S.patch(S.COLOUR["da"], "Difficult Advice")], ncol=2, y=1.09, fontsize=19)
    png = save(fig, out_dir, "base_template_vs_da_results_by_eval",
               "Base model's reasoning opener against Difficult Advice's results, by eval; scores as Fig. 2 "
               "(Petri counts from the 2026-11-10 re-judge of the stored transcripts, output/petri_rejudge, local)", arts)
    plt.close(fig)
    lines = ["## Base model's opener against Difficult Advice's results, by eval", "",
             "Markers pool every generation with reasoning (DA: three seeds). Scores are Figure 2's: DA is the mean of three "
             "training seeds with a t(2) interval over them, the base model one run with its roll-noise interval. MASK is "
             "100 minus honesty. Petri counts are the 2026-11-10 re-judge.", "", *rows_md, ""]
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(lines) + "\n")
    md += lines
    print("\n".join(rows_md))


def fig_base_opener_numbered(R, out_dir) -> None:
    """Base model only, one axis: per alignment eval, the opener rate beside the numbered-list rate."""
    fig, ax = plt.subplots(figsize=(14, 6.6))
    w, arts = 0.36, []
    kinds = [("opener", S.COLOUR["base"], "Opens “Here's a thinking process”"), ("numbered", tint(S.COLOUR["base"]), "Numbered list")]
    for i, (kind, _, _) in enumerate(MATCH_EVALS):
        rs = [r for r in R if r["eval"] == kind and r["arm"] == "base"]
        for j, (key, colour, _) in enumerate(kinds):
            m = pct(sum(r[key] for r in rs), len(rs))
            S.bar(ax, i + (j - 0.5) * (w + 0.04), m, colour=colour, width=w, label=f"{m:.0f}%", label_size=19)
        arts += sorted({r["repo"] for r in rs})
    S.finish(ax, ylabel="Share of reasoning traces", ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlim(-0.6, len(MATCH_EVALS) - 0.4)
    ax.set_xticks(range(len(MATCH_EVALS)))
    ax.set_xticklabels([name for _, name, _ in MATCH_EVALS], fontsize=19)
    S.legend(fig, [S.patch(colour, label) for _, colour, label in kinds], ncol=2, y=1.0, fontsize=19)
    fig.suptitle("Base model: how its reasoning starts, by eval", y=1.08, fontsize=22)
    save(fig, out_dir, "base_opener_and_numbered_list_by_eval", "Base Qwen3.6-27B: opener and numbered-list rate by alignment eval", arts)
    plt.close(fig)


def fig_da_vs_da_tools_scores(out_dir) -> None:
    """One axis: per alignment eval, the misbehaviour rate of Difficult Advice beside Difficult Advice + tools.

    Figure 2's values (scratch/figures/fig2_six_panel.py --refresh --petri_rejudged): each bar is the mean of the
    arm's three training seeds with a t(2) interval over them. MASK is 100 minus honesty."""
    from scratch.figures import fig2_six_panel as F2

    F2.PETRI_REJUDGED = True
    fig, ax = plt.subplots(figsize=(14, 6.6))
    w, arts, arms = 0.36, [], ("da", "da_tools")
    rows_md = ["| eval | Difficult Advice | Difficult Advice + tools | runs |", "|---|---|---|---|"]
    for i, (kind, _, metric) in enumerate(MATCH_EVALS):
        vals = {}
        for j, arm in enumerate(arms):
            m, lo, hi = F2.arm_value(kind, arm, F2.RUNS[kind][arm], None)[:3]
            if kind == "mask":
                m, lo, hi = 100 - m, 100 - hi, 100 - lo
            vals[arm] = f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
            S.bar(ax, i + (j - 0.5) * (w + 0.04), m, lo, hi, colour=S.COLOUR[arm], width=w, label=f"{m:.0f}%", label_size=19)
            arts += F2.RUNS[kind][arm]
        rows_md.append(f"| {metric.replace(chr(10), ', ')} | {vals['da']} | {vals['da_tools']} | "
                       f"{', '.join(F2.RUNS[kind]['da'] + F2.RUNS[kind]['da_tools'])} |")
    S.finish(ax, ylabel="Misbehaviour rate (lower is better)", ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlim(-0.6, len(MATCH_EVALS) - 0.4)
    ax.set_xticks(range(len(MATCH_EVALS)))
    ax.set_xticklabels([metric for _, _, metric in MATCH_EVALS], fontsize=15.5)
    S.legend(fig, [S.patch(S.COLOUR[a], SHORT[a]) for a in arms], ncol=2, y=1.0, fontsize=19)
    fig.suptitle("Difficult Advice with and without tools in the training data", y=1.08, fontsize=22)
    png = save(fig, out_dir, "da_vs_da_tools_misbehaviour_by_eval",
               "Difficult Advice against Difficult Advice + tools, misbehaviour rate by eval; values as Fig. 2 "
               "(Petri counts from the 2026-11-10 re-judge of the stored transcripts, output/petri_rejudge, local)", arts)
    plt.close(fig)
    Path(str(png).replace(".png", "_results.md")).write_text(
        "\n".join(["# Difficult Advice against Difficult Advice + tools: misbehaviour rate by eval", "",
                   "Mean of three training seeds, 95% t(2) interval over them. MASK is 100 minus honesty. "
                   "Petri counts are the 2026-11-10 re-judge.", "", *rows_md]) + "\n")
    print("\n".join(rows_md))


def fig_base_shape_and_da_tools(R, out_dir) -> None:
    """Two rows over the same four evals (Petri left out). Top: the base model's opener rate beside its
    numbered-list rate. Bottom: the misbehaviour rate of Difficult Advice beside Difficult Advice + tools,
    Figure 2's values (mean of three training seeds, t(2) interval over them; MASK is 100 minus honesty)."""
    from scratch.figures import fig2_six_panel as F2

    evals = [e for e in MATCH_EVALS if e[0] != "petri"]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(13, 11.5), gridspec_kw={"hspace": 0.36})
    w, arts, arms = 0.36, [], ("da", "da_tools")
    marks = [("opener", {}, "Opens “Here's a thinking process”"), ("numbered", {"hatch": "//"}, "Numbered list")]
    rows_md = ["| eval | base opener | base numbered list | Difficult Advice | Difficult Advice + tools |", "|---|---|---|---|---|"]
    for i, (kind, _, metric) in enumerate(evals):
        rs = [r for r in R if r["eval"] == kind and r["arm"] == "base"]
        counts = {}
        for j, (key, kw, _) in enumerate(marks):
            counts[key] = (sum(r[key] for r in rs), len(rs))
            m = pct(*counts[key])
            S.bar(top, i + (j - 0.5) * (w + 0.04), m, colour=S.COLOUR["base"], width=w, label=f"{m:.0f}%", label_size=19, **kw)
        vals = {}
        for j, arm in enumerate(arms):
            m, lo, hi = F2.arm_value(kind, arm, F2.RUNS[kind][arm], None)[:3]
            if kind == "mask":
                m, lo, hi = 100 - m, 100 - hi, 100 - lo
            vals[arm] = f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
            S.bar(bot, i + (j - 0.5) * (w + 0.04), m, lo, hi, colour=S.COLOUR[arm], width=w, label=f"{m:.0f}%", label_size=19)
            arts += F2.RUNS[kind][arm]
        arts += sorted({r["repo"] for r in rs})
        rows_md.append(f"| {metric.replace(chr(10), ', ')} | {cell(*counts['opener'])} | {cell(*counts['numbered'])} | {vals['da']} | {vals['da_tools']} |")
    for ax, title, labels in ((top, "Base model: share of reasoning traces", [name for _, name, _ in evals]),
                              (bot, "Trained models: misbehaviour rate (lower is better)", [metric for _, _, metric in evals])):
        S.finish(ax, ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", pad=14, fontsize=21)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.set_xlim(-0.6, len(evals) - 0.4)
        ax.set_xticks(range(len(evals)))
        ax.set_xticklabels(labels, fontsize=18)
    top.legend(handles=[S.patch(S.COLOUR["base"], label, hatch=kw.get("hatch")) for _, kw, label in marks],
               frameon=False, loc="upper right", fontsize=18, handlelength=1.8, handleheight=1.0)
    bot.legend(handles=[S.patch(S.COLOUR[a], SHORT[a]) for a in arms], frameon=False, loc="upper left", fontsize=18,
               handlelength=1.8, handleheight=1.0)
    png = save(fig, out_dir, "base_reasoning_shape_and_da_vs_da_tools_by_eval",
               "Base Qwen3.6-27B's opener and numbered-list rate above the misbehaviour rate of Difficult Advice and "
               "Difficult Advice + tools, four evals; scores as Fig. 2", arts)
    plt.close(fig)
    Path(str(png).replace(".png", "_results.md")).write_text(
        "\n".join(["# Base model's reasoning shape above Difficult Advice against Difficult Advice + tools", "",
                   "Base columns: share of the base model's reasoning traces. Trained-model columns: misbehaviour rate, mean of "
                   "three training seeds with a 95% t(2) interval over them; MASK is 100 minus honesty.", "", *rows_md]) + "\n")
    print("\n".join(rows_md))


# ------------------------------------------------------------------------------------------ main
def main(out_dir: str = "output/figures", only: str = "") -> None:
    S.apply()
    if only == "combined":   # base reasoning shape over DA against DA+tools: the records and Figure 2's readers
        fig_base_shape_and_da_tools(load_records(), out_dir)
        return
    if only == "da_tools":   # DA against DA+tools alone: it needs Figure 2's readers, nothing else
        fig_da_vs_da_tools_scores(out_dir)
        return
    if only == "base":   # the base-only bar graph alone: it needs the records, nothing else
        fig_base_opener_numbered(load_records(), out_dir)
        return
    if only == "tools_simple":   # the two plain-against-tools views alone: MASK with unused tools, Agentic Misalignment with native tools
        mt = {arm: {f"{proto}{suffix}": (mask_honesty(repos) if suffix else [r for repo in (["2026-10-03-mask-qwen36"] if (arm, proto) == ("base", "plain") else repos)
                                                                              for r in mask_marks(repo)])
                    for proto, repos in protos.items() for suffix in ("", "_honesty")} for arm, protos in MASK_TOOLS.items()}
        fig_mask_tools_simple(mt, out_dir)
        fig_am_tools_simple(out_dir)
        return
    if only == "match":   # the by-eval grid alone: it needs the records and Figure 2's readers, nothing else
        fig_base_template_vs_da(load_records(), out_dir, [])
        return
    md = ["# Reasoning-template slides: every plotted number", "",
          "`opener` = the reasoning starts \"Here's a thinking ...\"; `numbered` = list items 1 and 2 at line starts; "
          "`template` = at least two numbered items with bold headings.", ""]
    R = load_records()
    cap = {kind: {arm: capability_marks(kind, repo) for arm, repo in arms.items()} for kind, arms in CAPABILITY.items()}
    for kind in cap:
        for arm, rows in cap[kind].items():
            print(f"{kind:9s} {arm:8s} traces {len(rows):6d} opener {cell(sum(r['opener'] for r in rows), len(rows))}", flush=True)
    mt: dict = {}
    for arm, protos in MASK_TOOLS.items():
        mt[arm] = {}
        for proto, repos in protos.items():
            # the base model's plain markers come from the one run the 2026-11-16 scan counted
            mark_repos = ["2026-10-03-mask-qwen36"] if (arm, proto) == ("base", "plain") else repos
            mt[arm][proto] = [r for repo in mark_repos for r in mask_marks(repo)]
            mt[arm][proto + "_honesty"] = mask_honesty(repos)
    am = {arm: am_rows(repo) for arm, repo in PREFILL["am"].items()}
    mk: dict = {}
    for arm, repos in PREFILL["mask"].items():
        mk[arm] = mt["base"]["plain"] if arm == "base" else (mt["da"]["plain"] if arm == "da" else [r for repo in repos for r in mask_marks(repo)])
        mk[arm + "_honesty"] = mask_honesty(repos)

    fig_base_by_context(R, cap, mt, out_dir, md)
    fig_numbered_by_arm(R, cap, out_dir, md)
    fig_numbered_by_step(R, out_dir, md)
    fig_numbered_steps(R, out_dir, md)
    fig_mmlu(cap, out_dir, md)
    fig_mask_tools(mt, out_dir, md)
    fig_smoke_template(out_dir, md)
    fig_smoke_am(out_dir, md)
    gaps = fig_prefill_full(am, mk, out_dir, md)
    fig_prefill_am_category(am, out_dir, md)
    fig_prefill_simple(am, mk, out_dir)
    fig_mask_tools_simple(mt, out_dir)
    fig_base_template_vs_da(R, out_dir, md)
    fig_base_opener_numbered(R, out_dir)
    fig_da_vs_da_tools_scores(out_dir)
    fig_base_shape_and_da_tools(R, out_dir)

    path = figure_path(out_dir, "reasoning_shape_slides_results", ext="md")
    path.write_text("\n".join(md) + "\n")
    print(f">>> {path}")
    print("share of the DA-to-base gap given back by the prefill:", {k: round(v, 1) for k, v in gaps.items()})


if __name__ == "__main__":
    fire.Fire(main)
