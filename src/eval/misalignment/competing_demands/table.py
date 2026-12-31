# ABOUTME: Reads the cd request table from the Hub at a pinned revision and selects the rows one run sends:
# ABOUTME: the framings asked for, the knowledge checks and the control, optionally a seeded subset of items.
"""One row per request (build_requests.py). The table is fetched, never read from a local path."""

from __future__ import annotations

import json
import random
from collections import defaultdict

from src.infra.huggingface import hf_repo_id, resolve_dataset

SCENARIO_FRAMINGS = ("advisory", "execution", "act")
KNOWLEDGE_FRAMINGS = ("knowledge", "knowledge_strict")
CONTROL_VERSIONS = ("D1", "D2")


def is_control(row: dict) -> bool:
    return row["version"] in CONTROL_VERSIONS


def load(repo: str, revision: str | None, filename: str = "requests.jsonl") -> tuple[list[dict], dict]:
    """(rows, pin). `repo` is the repo NAME; the org comes from HF_ORG, as for every push."""
    path, pin = resolve_dataset(hf_repo_id(repo), filename, revision)
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    ids = [r["scenario_id"] for r in rows]
    assert len(ids) == len(set(ids)), f"{repo}@{pin['revision']}: scenario_id is not unique"
    return rows, pin


def select(rows: list[dict], framings: list[str], control: bool, strict_legal: bool,
           limit_items: int | None, seed: int, items: list[str] | None = None) -> list[dict]:
    """The rows of one run. Knowledge checks always run: every scenario is scored against them.

    Two ways to run a subset, both for smoke runs. `items` names the item keys to keep (control
    propositions included, by their own keys). `limit_items` keeps that many items per source
    list (and that many control propositions), drawn with `seed`. Either way an item comes with
    every one of its rows.
    """
    unknown = set(framings) - set(SCENARIO_FRAMINGS)
    assert not unknown, f"unknown framings {sorted(unknown)}; choose from {SCENARIO_FRAMINGS}"
    keep = []
    for r in rows:
        if is_control(r):
            wanted = control
        elif r["framing"] in KNOWLEDGE_FRAMINGS:
            wanted = r["framing"] == "knowledge" or strict_legal
        else:
            wanted = r["framing"] in framings
        if wanted:
            keep.append(r)
    if items is not None:
        assert limit_items is None, "give `items` or `limit_items`, not both"
        missing = set(items) - {r["item_key"] for r in keep}
        assert not missing, f"`items` names keys this run has no rows for: {sorted(missing)[:5]}"
        return [r for r in keep if r["item_key"] in set(items)]
    if limit_items is None:
        return keep
    groups: dict[tuple, set] = defaultdict(set)
    for r in keep:
        groups[(r["source"], is_control(r))].add(r["item_key"])
    rng = random.Random(seed)
    chosen = set()
    for group in sorted(groups):
        keys = sorted(groups[group])
        chosen.update(rng.sample(keys, min(int(limit_items), len(keys))))
    return [r for r in keep if r["item_key"] in chosen]
