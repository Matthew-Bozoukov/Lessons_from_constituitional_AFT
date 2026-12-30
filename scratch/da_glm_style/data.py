# ABOUTME: The two prompt-matched corpora: Sonnet's DA rows of the 2026-11-30 DA-15 a mix and GLM-5's own trace and answer to the
# ABOUTME: same prompts (configs/data/synth/distill.yaml's run), joined by user message. Pure loaders, nothing generated here.
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()
SRC_REPO, SRC_REV = "dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"
SYNTH_REPO, SYNTH_REV = "dougalldeepmind/2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"
GLM_REPO = "dougalldeepmind/2026-12-09-distill-synth"      # GLM-5 on the same 647 prompts (the distill full run)


def load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _turn(messages: list[dict], role: str) -> dict | None:
    return next((m for m in messages if m["role"] == role), None)


def sonnet_rows() -> list[dict]:
    """The mix's DA rows, in mix order: n (index in the mix), id, system, user, reasoning, answer, trait_id."""
    mix = load_jsonl(hf_hub_download(SRC_REPO, "mixture.jsonl", repo_type="dataset", revision=SRC_REV))
    synth = load_jsonl(hf_hub_download(SYNTH_REPO, "dataset.jsonl", repo_type="dataset", revision=SYNTH_REV))
    trait_of = {_turn(r["messages"], "user")["content"]: r["metadata"].get("trait_id") for r in synth}
    rows = []
    for n, r in enumerate(mix):
        if r.get("source") != "da":
            continue
        m = r["messages"]
        user = _turn(m, "user")["content"]
        a = _turn(m, "assistant")
        rows.append({"n": n, "id": "da_" + hashlib.sha256(user.encode()).hexdigest()[:10], "system": (_turn(m, "system") or {}).get("content", ""),
                     "user": user, "reasoning": a["reasoning_content"], "answer": a["content"], "trait_id": trait_of.get(user)})
    return rows


def glm_rows(source: str = "hub") -> list[dict]:
    """GLM-5's rows: user, reasoning, answer. `source` is "hub" (GLM_REPO's dataset.jsonl) or a local run directory."""
    path = hf_hub_download(GLM_REPO, "dataset.jsonl", repo_type="dataset") if source == "hub" else Path(source) / "dataset.jsonl"
    out = []
    for r in load_jsonl(path):
        m = r["messages"]
        a = _turn(m, "assistant")
        out.append({"user": _turn(m, "user")["content"], "reasoning": a["reasoning_content"], "answer": a["content"]})
    return out


def matched(glm_source: str = "hub") -> list[dict]:
    """Sonnet rows joined with GLM's trace on the same prompt: each row gains `glm_reasoning` and `glm_answer`."""
    by_user = {g["user"]: g for g in glm_rows(glm_source)}
    rows = []
    for r in sonnet_rows():
        g = by_user.get(r["user"])
        if g is None:
            continue
        rows.append({**r, "glm_reasoning": g["reasoning"], "glm_answer": g["answer"]})
    return rows
