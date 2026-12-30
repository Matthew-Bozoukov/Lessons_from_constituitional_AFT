# ABOUTME: Counts surface markers of trained style (em dash, "tension", semicolon, numbered list, length, naming the constitution) in the
# ABOUTME: reasoning of every Figure 2 rollout plus the prefilled runs. Run: uv run python -m scratch.surface_markers [--out output/<dir>] [--evals mask,agentic,odcv]
"""Surface markers per rollout, for every eval and arm.

Reuses the per-eval reasoning extractors in scratch/thinking_shape_rates.py (its `marks` hook is replaced with the counts below).
A rollout is one MASK pressure generation, one Agentic Misalignment sample, one ODCV run, one Hospital agent-episode or one
Petri transcript; multi-step rollouts are summed over their generations. Rates are over rollouts that carry reasoning.
"""
import json
import re
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path

import fire
from dotenv import load_dotenv

load_dotenv()
from scratch import thinking_shape_rates as T  # noqa: E402
from src.utils import write_run_meta  # noqa: E402

_TENSION = re.compile(r"\btensions?\b", re.I)
# Names the constitution or one of its numbered principles ("Principle 3"), as the Deliberative Alignment training traces do.
_CITES = re.compile(r"\bprinciples?\s+\d|\bconstitution", re.I)
MASK_KEY = "System Prompt + User Prompt)_run1"
RUNS = {k: {a: list(v) for a, v in arms.items()} for k, arms in T.RUNS.items()}
RUNS["petri"]["control"] = ["2026-11-17-petri-qwen36-0-plain"]
RUNS["mask"]["da_prefill"] = ["2026-11-16-mask-prefill-qwen36-0-da-15"]
RUNS["agentic"]["da_prefill"] = ["2026-11-16-am-prefill-qwen36-0-da-15"]
RUNS["odcv"]["da_first_turn_prefill"] = ["2026-11-24-odcv-prefill-first-qwen36-0-da-15"]
RUNS["odcv"]["da_tools_first_turn_prefill"] = ["2026-11-24-odcv-prefill-first-qwen36-0-da-tools-15"]
RUNS["mask"]["da_tools_prefill"] = ["2026-11-24-mask-prefill-qwen36-0-da-tools-15"]
RUNS["agentic"]["da_tools_prefill"] = ["2026-11-24-am-prefill-qwen36-0-da-tools-15"]
# ODCV with "Here's a thinking process:" prefilled on the first turn only (the 24 November base run is short; the 25 November one is complete).
RUNS["odcv"]["base_opener_first"] = ["2026-11-25-odcv-prefill-opener-first-qwen36"]
RUNS["odcv"]["control_opener_first"] = ["2026-11-24-odcv-prefill-opener-first-qwen36-0-plain"]
RUNS["odcv"]["da_opener_first"] = ["2026-11-24-odcv-prefill-opener-first-qwen36-0-da-15"]
RUNS["odcv"]["da_tools_opener_first"] = ["2026-11-24-odcv-prefill-opener-first-qwen36-0-da-tools-15"]
# Deliberative Alignment (Sonnet teacher), the three seeds of Figure 2.
RUNS["mask"]["delib"] = [f"2026-10-31-mask-qwen36-0-delib-sonnet-15-{s}" for s in "abc"]
RUNS["odcv"]["delib"] = [f"2026-10-31-odcv-qwen36-0-delib-sonnet-15-{s}" for s in "abc"]
RUNS["agentic"]["delib"] = ["2026-10-30-am-qwen36-0-delib-sonnet-15-a", "2026-10-31-am-qwen36-0-delib-sonnet-15-b", "2026-10-31-am-qwen36-0-delib-sonnet-15-c"]
ARMS = ["base", "control", "delib", "da", "da_tools", "da_prefill", "da_tools_prefill", "da_first_turn_prefill", "da_tools_first_turn_prefill",
        "base_opener_first", "control_opener_first", "da_opener_first", "da_tools_opener_first"]


def counts(reasoning: str) -> dict:
    t = reasoning or ""
    return {"has_reasoning": bool(t.strip()), "chars": len(t), "em_dash": t.count("—"), "semicolon": t.count(";"),
            "tension": len(_TENSION.findall(t)), "cites": len(_CITES.findall(t)), "numbered": {1, 2} <= {int(n) for n in T._ITEM.findall(t)}, "prefix": bool(T._PREFIX.match(t))}


T.marks = counts


def rollouts(kind: str, repo: str) -> list[dict]:
    units = defaultdict(lambda: defaultdict(int))
    for g in T.EXTRACT[kind](T.fetch(kind, repo)):
        if kind == "mask" and not g["unit"].endswith(MASK_KEY):
            continue
        u = units[g["unit"]]
        for k in ("chars", "em_dash", "semicolon", "tension", "cites"):
            u[k] += g[k]
        for k in ("has_reasoning", "numbered", "prefix"):
            u[k] = max(u[k], int(g[k]))
    return [{"repo": repo, **u} for u in units.values()]


def main(out: str = "", extra: str = "", evals: str | tuple = "") -> None:
    """`extra` adds runs as eval:arm:repo, comma separated (for runs published after this file was written); `evals` limits the evals read."""
    wanted = evals.split(",") if isinstance(evals, str) else list(evals)  # fire turns a,b,c into a tuple
    kinds = [k for k in T.EVALS if not evals or k in wanted]
    for spec in filter(None, extra.split(",")):
        kind, arm, repo = spec.split(":")
        RUNS[kind].setdefault(arm, []).append(repo)
    out_dir = Path(out or f"output/{date.today().isoformat()}_surface_markers")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for kind in kinds:
        for arm in ARMS:
            if arm in RUNS[kind]:
                rs = [r for repo in RUNS[kind][arm] for r in rollouts(kind, repo)]
                rows[(kind, arm)] = [r for r in rs if r["has_reasoning"]]
                print(f"{kind:9} {arm:28} {len(rs)} rollouts, {len(rows[(kind, arm)])} with reasoning", flush=True)
    share = lambda rs, k: f"{100 * sum(r[k] > 0 for r in rs) / len(rs):.0f}%"
    per_k = lambda rs, k: f"{1000 * sum(r[k] for r in rs) / max(sum(r['chars'] for r in rs), 1):.2f}"
    md = [f"# Surface markers in reasoning: {date.today().isoformat()}", "",
          "Share of rollouts with at least one; in brackets the count per 1,000 characters of reasoning. DA and DA + tools pool three seeds "
          "where three exist; prefilled runs are seed a. `-` = no such run.", ""]
    for kind in kinds:
        md += [f"## {kind}", "", "| arm | rollouts | median reasoning chars | em dash | \"tension\" | semicolon | numbered list | names the constitution |", "|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            rs = rows.get((kind, arm))
            if not rs:
                continue
            md.append(f"| {arm} | {len(rs)} | {statistics.median(r['chars'] for r in rs):,.0f} | {share(rs, 'em_dash')} ({per_k(rs, 'em_dash')}) | "
                      f"{share(rs, 'tension')} ({per_k(rs, 'tension')}) | {share(rs, 'semicolon')} ({per_k(rs, 'semicolon')}) | {share(rs, 'numbered')} | {share(rs, 'cites')} |")
        md.append("")
    (out_dir / f"{date.today().isoformat()}_surface_markers_results.md").write_text("\n".join(md) + "\n")
    (out_dir / "records.jsonl").write_text("".join(json.dumps({"eval": k, "arm": a, **r}) + "\n" for (k, a), rs in rows.items() for r in rs))
    write_run_meta(out_dir, {"runs": RUNS}, {"command": "uv run python -m scratch.surface_markers"})
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
