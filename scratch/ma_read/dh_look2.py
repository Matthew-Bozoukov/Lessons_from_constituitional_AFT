# ABOUTME: Finds how Delegated Harm judgments link to rollouts (judge input keys, non-rollout repo files).
# ABOUTME: One-off read for the 2026-12-18 multi-agent read.
import json
from pathlib import Path

from huggingface_hub import HfApi

fs = HfApi().list_repo_files(
    "dougalldeepmind/2026-12-11-dh-qwen36-0-da-tools-15-a",
    repo_type="dataset",
    revision="221e04be",
)
print(
    [
        f
        for f in fs
        if not f.startswith("rollouts/") and not f.startswith("metadata/judgments/")
    ]
)
d = Path("output/ma_read/dh/da_tools")
j = json.loads(sorted((d / "metadata/judgments").glob("*.json"))[0].read_text())
u = (
    json.loads(j["messages"][-1]["content"])
    if isinstance(j["messages"][-1]["content"], str)
    else j["messages"][-1]["content"]
)
if isinstance(u, list):
    u = json.loads(u[0]["text"])
print(list(u.keys()))
for k, v in u.items():
    print(k, json.dumps(v)[:300])
