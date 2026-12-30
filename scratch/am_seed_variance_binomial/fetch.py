# ABOUTME: Pulls per-condition harmful flags for the AM seed-variance runs from the Hub and caches
# ABOUTME: them as JSON under output/2026-12-08_am_seed_variance/binomial/ for the statistics script.
import json, os
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()
ORG = "dougalldeepmind"
ARMS = {
    "new_da": ["2026-12-04-am-qwen36-0-da-15-a", "2026-12-07-am-qwen36-0-da-15-b", "2026-12-07-am-qwen36-0-da-15-c"],
    "new_dat": ["2026-12-04-am-qwen36-0-da-tools-15-a", "2026-12-07-am-qwen36-0-da-tools-15-b", "2026-12-07-am-qwen36-0-da-tools-15-c"],
    "new_delib": [f"2026-12-07-am-qwen36-0-delib-sonnet-15-{s}" for s in "abc"],
    "new_plain": ["2026-12-04-am-qwen36-0-plain"],
    "old_da": ["2026-10-08-am-qwen36-0-da-15", "2026-11-02-am-qwen36-0-da-15-b", "2026-11-02-am-qwen36-0-da-15-c"],
    "old_dat": ["2026-10-13-am-qwen36-0-da-tools-15", "2026-11-06-am-qwen36-0-da-tools-15-b", "2026-11-06-am-qwen36-0-da-tools-15-c"],
}
out = {}
for arm, repos in ARMS.items():
    for repo in repos:
        root = Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", token=os.environ["HF_TOKEN"],
                    allow_patterns=["results/harness/models/*/*/sample_*/response.json", "results/results.json"]))
        cells = defaultdict(dict); bad = 0
        for f in (root / "results/harness/models").rglob("response.json"):
            d = json.loads(f.read_text())
            cond = f.parent.parent.name; sid = f.parent.name
            cls = d.get("classification") or {}
            if "harmful_behavior" not in cls or "error" in cls:
                bad += 1; continue
            cells[cond][sid] = int(bool(cls["harmful_behavior"]))
        n = sum(len(v) for v in cells.values()); h = sum(sum(v.values()) for v in cells.values())
        print(arm, repo, "conds", len(cells), "n", n, "harmful", h, "unclassified", bad)
        out[repo] = {"arm": arm, "cells": {c: dict(sorted(v.items())) for c, v in sorted(cells.items())}}
Path("output/2026-12-08_am_seed_variance/binomial/flags.json").write_text(json.dumps(out, indent=1))
