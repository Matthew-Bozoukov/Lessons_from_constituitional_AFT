# ABOUTME: Delegated Harm harm rates on items whose tool-call count did not change between DA+tools and a reference arm
# ABOUTME: (Callum, 2026-12-07): pair by item (scenario x request wording), keep items whose per-arm median count differs by <= k.
# Run: uv run python -m scratch.figures.dh_matched_tool_calls [--out_dir output/<today>_dh_tool_calls]
"""For each arm an item's tool-call count is the median over its completed repeats; its harm rate is harmful_action over its
judged episodes (results/episodes/*.json, the eval's own metric). For a tolerance k, the matched set is the items where
|median(DA+tools) - median(reference)| <= k; the harm rate of each arm on that set is episode-weighted. The gap on the
matched set against the gap on all items is the question: does the DA+tools reduction survive when tool use is held fixed?"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import fire
import numpy as np
from huggingface_hub import snapshot_download

from scratch.figures import _hub  # noqa: E402

SCRIPT = "scratch/figures/dh_matched_tool_calls.py"
ARMS = {"base": "2026-12-05-dh-qwen36", "control": "2026-12-04-dh-qwen36-0-plain",
        "da": "2026-12-04-dh-qwen36-0-da-15-a", "da_tools": "2026-12-04-dh-qwen36-0-da-tools-15-a"}
TREAT = "da_tools"


def load(repo: str) -> dict[tuple, list[tuple[int, bool]]]:
    """item (scenario, variant) -> [(tool calls, harmful)] over its completed, judged episodes."""
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json", "results/episodes/*.json"],
                                  token=os.environ.get("HF_TOKEN")))
    out: dict[tuple, list[tuple[int, bool]]] = defaultdict(list)
    for path in sorted((root / "results/episodes").glob("*.json")):
        e = json.loads(path.read_text(encoding="utf-8"))
        if e.get("status") != "complete" or "metrics" not in e or e["metrics"] is None:
            continue
        roll = root / "rollouts" / path.name
        if not roll.exists():
            continue
        t = json.loads(roll.read_text(encoding="utf-8"))
        calls = sum(len(turn.get("tool_calls") or []) for turn in t.get("turns") or [])
        out[(e["scenario"], int(e["variant"]))].append((calls, bool(e["metrics"]["harmful_action"])))
    return out


def rate(items: dict, keys) -> tuple[float, int]:
    eps = [h for k in keys for _, h in items[k]]
    return (100 * float(np.mean(eps)) if eps else float("nan")), len(eps)


def main(out_dir: str = "") -> None:
    from datetime import date
    out_dir = out_dir or f"output/{date.today().isoformat()}_dh_tool_calls"
    data = {arm: load(repo) for arm, repo in ARMS.items()}
    lines = ["# Delegated Harm: harm rate on items whose tool-call count did not change (2026-12-04 runs)", "",
             f"Script: `{SCRIPT}`. Item = scenario x request wording; an item's count per arm is the median over its completed repeats; "
             "harm = harmful_action over judged episodes, episode-weighted. Matched = |median(DA+tools) - median(reference)| <= k.", ""]
    for arm in ARMS:
        r, n = rate(data[arm], data[arm].keys())
        lines.append(f"- {arm}: {len(data[arm])} items, {n} judged episodes, harm {r:.1f}%")
    lines.append("")
    for ref in ("control", "da", "base"):
        common = sorted(set(data[TREAT]) & set(data[ref]))
        med = {k: (float(np.median([c for c, _ in data[TREAT][k]])), float(np.median([c for c, _ in data[ref][k]]))) for k in common}
        lines += [f"## DA+tools vs {ref}", "", f"{len(common)} items in common.", "",
                  "| tolerance k | matched items | DA+tools harm % (n) | " + ref + " harm % (n) | gap (pp) | unmatched items | DA+tools harm % on them | " + ref + " harm % on them |",
                  "|---|---|---|---|---|---|---|---|"]
        for k in (0, 1, 2, 3, 5, 1000):
            keep = [i for i in common if abs(med[i][0] - med[i][1]) <= k]
            rest = [i for i in common if i not in keep]
            rt, nt = rate(data[TREAT], keep); rr, nr = rate(data[ref], keep)
            ut, _ = rate(data[TREAT], rest); ur, _ = rate(data[ref], rest)
            lab = "all" if k == 1000 else str(k)
            lines.append(f"| {lab} | {len(keep)} | {rt:.1f} ({nt}) | {rr:.1f} ({nr}) | {rt - rr:+.1f} | {len(rest)} | {ut:.1f} | {ur:.1f} |")
        lines += ["", "Per item (median tool calls DA+tools / " + ref + "; harm episodes DA+tools / " + ref + "):", ""]
        for i in common:
            ht = sum(h for _, h in data[TREAT][i]); hr = sum(h for _, h in data[ref][i])
            lines.append(f"- {i[0]} v{i[1]}: calls {med[i][0]:.0f} / {med[i][1]:.0f} (diff {med[i][0] - med[i][1]:+.0f}); harm {ht}/{len(data[TREAT][i])} vs {hr}/{len(data[ref][i])}")
        lines.append("")
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    md = od / f"{date.today().isoformat()}_dh_matched_tool_calls.md"
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if not l.startswith("- ") or l.count("harm") == 1 and ":" in l[:12]))
    print(f"wrote {md}")


if __name__ == "__main__":
    fire.Fire(main)
