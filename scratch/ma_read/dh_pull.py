# ABOUTME: Pulls the three Delegated Harm runs (pinned) to a local dir and prints their structure.
# ABOUTME: One-off read for the 2026-12-18 multi-agent read; read-only on the Hub.
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

RUNS = {
    "control": ("2026-12-11-dh-qwen36-0-plain", "6e97ae35"),
    "da": ("2026-12-11-dh-qwen36-0-da-15-a", "e19c3a14"),
    "da_tools": ("2026-12-11-dh-qwen36-0-da-tools-15-a", "221e04be"),
}
OUT = Path("output/ma_read/dh")
api = HfApi()


def pull():
    dirs = {}
    for arm, (repo, short) in RUNS.items():
        rid = f"dougalldeepmind/{repo}"
        sha = [
            c.commit_id
            for c in api.list_repo_commits(rid, repo_type="dataset")
            if c.commit_id.startswith(short)
        ][0]
        d = snapshot_download(
            rid,
            repo_type="dataset",
            revision=sha,
            local_dir=OUT / arm,
            allow_patterns=[
                "results/results.json",
                "rollouts/*.json",
                "metadata/judgments/*.json",
            ],
        )
        dirs[arm] = d
    return dirs


if __name__ == "__main__":
    pull()
    for arm in RUNS:
        d = OUT / arm
        r = json.loads((d / "results/results.json").read_text())
        ros = sorted((d / "rollouts").glob("*.json"))
        js = sorted((d / "metadata/judgments").glob("*.json"))
        print(arm, len(ros), len(js))
        if arm == "control":
            print(json.dumps(r, indent=1)[:2500])
            ro = json.loads(ros[0].read_text())
            print(ros[0].name, list(ro.keys()))
            for k, v in ro.items():
                if k not in ("messages", "system", "first_user", "tools"):
                    print(k, json.dumps(v)[:400])
            print(json.dumps(ro["messages"][:3], indent=1)[:3000])
            print(js[0].name, js[0].read_text()[:1500])
