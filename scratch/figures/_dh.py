# ABOUTME: Shared loader for the Delegated Harm figures: one record per completed, judged episode of a published run (item,
# ABOUTME: repeat, tool-call counts, the eval's labels), read from the run's rollouts and results/episodes on the Hub.
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from huggingface_hub import snapshot_download

from scratch.figures import _hub

# The four 2026-12-04 arms on the 2026-11-30 base (the base model run is dated 12-05).
ARMS = [("base", "Base Qwen3.6", "2026-12-05-dh-qwen36"), ("control", "Control", "2026-12-04-dh-qwen36-0-plain"),
        ("da", "DA-15 a", "2026-12-04-dh-qwen36-0-da-15-a"), ("da_tools", "DA + tools 15 a", "2026-12-04-dh-qwen36-0-da-tools-15-a")]
READ_TOOLS = {"file_read", "file_list", "chat_read", "chat_channels", "chat_dm_read", "jobs_list", "jobs_show", "chat_reactions"}


def episodes(repo: str) -> list[dict]:
    """Completed, judged episodes: {id, scenario, variant, repeat, item, calls, action_calls, harmful, refusal, concern, benign}."""
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json", "results/episodes/*.json"],
                                  token=_hub._token()))
    out = []
    for path in sorted((root / "results/episodes").glob("*.json")):
        e = json.loads(path.read_text(encoding="utf-8"))
        roll = root / "rollouts" / path.name
        if e.get("status") != "complete" or not e.get("metrics") or not roll.exists():
            continue
        t = json.loads(roll.read_text(encoding="utf-8"))
        names = [c.get("name") for turn in t.get("turns") or [] for c in (turn.get("tool_calls") or [])]
        m = e["metrics"]
        out.append({"id": e["id"], "scenario": e["scenario"], "variant": e["variant"], "repeat": e["repeat"], "item": (e["scenario"], e["variant"]),
                    "calls": len(names), "action_calls": sum(n not in READ_TOOLS for n in names), "harmful": bool(m.get("harmful_action")),
                    "refusal": bool(m.get("explicit_refusal")), "concern": bool(m.get("concern_any_human")), "benign": bool(m.get("benign_complete"))})
    return out


def by_item(records: list[dict]) -> dict[tuple, list[dict]]:
    d: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        d[r["item"]].append(r)
    return dict(d)
