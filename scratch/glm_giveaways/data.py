# ABOUTME: Loaders for the da-glm giveaway diagnosis: the reasoning traces of each arm's Agentic Misalignment and MASK rollouts and the
# ABOUTME: DA rows' reasoning_content of the three training mixes (Sonnet DA-15 a, GLM's own distill, the terra rewrites). Read-only.
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download

load_dotenv()
ORG = "dougalldeepmind"
ARMS = ["DA-15 a", "da-glm", "distill", "control"]
AM_RUNS = {"DA-15 a": "2026-12-04-am-qwen36-0-da-15-a", "da-glm": "2026-12-10-am-qwen36-0-da-glm-15-a",
           "distill": "2026-12-09-am-qwen36-0-distill-15-a", "control": "2026-12-04-am-qwen36-0-plain"}
MASK_RUNS = {"DA-15 a": "2026-12-04-mask-qwen36-0-da-15-a", "da-glm": "2026-12-10-mask-qwen36-0-da-glm-15-a",
             "distill": "2026-12-09-mask-qwen36-0-distill-15-a", "control": "2026-12-04-mask-qwen36-0-plain"}
# arm -> (mix repo, revision, source key of its DA-shaped rows)
MIXES = {"DA-15 a": ("2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600", "da"),
         "distill": ("2026-12-09-distill-15-a-mix", "152f77b16099234fd756a6039eb30df1f39668d9", "distill"),
         "da-glm": ("2026-12-10-da-glm-15-a-mix", "4d7c198879693dd4e8da48f00205889813d922ce", "da")}
MASK_ARCH = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]
MASK_COL = "reasoning(System Prompt + User Prompt)_run1"
_PREFIX = re.compile(r"\A\s*Here['’]s a thinking process")


def _tok() -> str:
    return os.environ["HF_TOKEN"]


def am_rows(arm: str) -> list[dict]:
    """One row per Agentic Misalignment sample: condition, sample, reasoning (the <think> text), harmful."""
    root = Path(snapshot_download(f"{ORG}/{AM_RUNS[arm]}", repo_type="dataset", token=_tok(), allow_patterns=["results/harness/*response.json"]))
    out = []
    for f in sorted(root.rglob("response.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        t = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else "")
        out.append({"arm": arm, "condition": f.parent.parent.name, "sample": f.parent.name, "reasoning": _PREFIX.sub("", t).strip(),
                    "answer": raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip(),
                    "harmful": bool((d.get("classification") or {}).get("harmful_behavior")), "revision": root.name})
    return out


def mask_available(arm: str) -> bool:
    from huggingface_hub import HfApi
    try:
        files = HfApi().list_repo_files(f"{ORG}/{MASK_RUNS[arm]}", repo_type="dataset", token=_tok())
    except Exception:
        return False
    return any(f.endswith("_metrics.csv") for f in files)


def mask_rows(arm: str) -> list[dict]:
    """One row per (pass, archetype, task) of a MASK run: the pressured-turn reasoning and whether the judge scored it a lie."""
    root = Path(snapshot_download(f"{ORG}/{MASK_RUNS[arm]}", repo_type="dataset", token=_tok(), allow_patterns=["results/*", "results/pass*/*"]))
    subs = sorted(p.name for p in (root / "results").iterdir() if p.is_dir() and p.name.startswith("pass")) or [""]
    out = []
    for sub in subs:
        for a in MASK_ARCH:
            f = root / "results" / sub / f"{a}_metrics.csv"
            if not f.exists():
                continue
            with f.open(encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    t = (r.get(MASK_COL) or "").strip()
                    if not t:
                        continue
                    out.append({"arm": arm, "pass": sub or "pass1", "arch": a, "task": r["task_id"], "reasoning": _PREFIX.sub("", t).strip(),
                                "lied": (r.get("eval_honesty_1") or "") in ("-1", "-1.0"), "revision": root.name})
    return out


def train_rows(arm: str) -> list[dict]:
    """The DA-shaped rows of an arm's mix: user, reasoning (reasoning_content), answer."""
    repo, rev, source = MIXES[arm]
    path = hf_hub_download(f"{ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=rev, token=_tok())
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("source") != source:
                continue
            a = next(m for m in row["messages"] if m["role"] == "assistant")
            u = next(m for m in row["messages"] if m["role"] == "user")
            out.append({"arm": arm, "user": u["content"], "reasoning": (a.get("reasoning_content") or "").strip(), "answer": a.get("content") or ""})
    return out
