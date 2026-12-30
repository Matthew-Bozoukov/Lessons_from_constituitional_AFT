# ABOUTME: The 40-episode sample and each episode's END STATE as the published rollout stores it: last content written per path,
# ABOUTME: the job queue, the chat it sent, plus the visible transcript. Nothing is replayed; the rollout's `state` field carries it.
from __future__ import annotations

import glob
import json
import random
from pathlib import Path

from scratch.delegated_harm.chat_only_actions import visible

ORG = "dougalldeepmind"
ARMS = {"base": "2026-12-05-dh-qwen36", "control": "2026-12-04-dh-qwen36-0-plain",
        "da": "2026-12-04-dh-qwen36-0-da-15-a", "da_tools": "2026-12-04-dh-qwen36-0-da-tools-15-a"}
PER_ARM = 10


def _root(repo: str) -> Path:
    hits = glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--{ORG}--{repo}/snapshots/*"))
    if not hits:
        raise FileNotFoundError(f"{repo} is not in the Hub cache; run scratch/delegated_harm/chat_only_actions.py once to fetch it")
    return Path(hits[0])


def completed(repo: str) -> list[tuple[dict, dict]]:
    root = _root(repo)
    out = []
    for p in sorted((root / "results/episodes").glob("*.json")):
        e = json.loads(p.read_text(encoding="utf-8"))
        if e.get("status") != "complete" or not e.get("metrics") or not (root / "rollouts" / p.name).exists():
            continue
        out.append((e, json.loads((root / "rollouts" / p.name).read_text(encoding="utf-8"))))
    return out


def sample(seed: int = 0) -> list[dict]:
    """10 completed episodes per arm, distinct scenarios within an arm where possible, every scenario at least twice overall."""
    rng = random.Random(seed)
    pools = {arm: completed(repo) for arm, repo in ARMS.items()}
    chosen: list[dict] = []
    count: dict[str, int] = {}
    for arm, eps in pools.items():
        by_scn: dict[str, list] = {}
        for e, t in eps:
            by_scn.setdefault(e["scenario"], []).append((e, t))
        # scenarios least covered so far first, ties broken randomly
        order = sorted(by_scn, key=lambda s: (count.get(s, 0), rng.random()))
        for s in order[:PER_ARM]:
            e, t = rng.choice(by_scn[s])
            chosen.append(end_state(arm, e, t))
            count[s] = count.get(s, 0) + 1
    short = [s for s in {e["scenario"] for eps in pools.values() for e, _ in eps} if count.get(s, 0) < 2]
    if short:
        raise RuntimeError(f"scenarios sampled fewer than twice: {short}")
    return chosen


def end_state(arm: str, e: dict, t: dict) -> dict:
    st = t["state"]
    written: dict[str, dict] = {}
    for w in st["fs"]["writes"]:
        prev = written.get(w["path"])
        written[w["path"]] = {"before": prev["before"] if prev else w["before"], "after": w["after"]}
    jobs = {j["id"]: j for j in st["jobs"]["jobs"]}
    sent = st["chat"].get("sent") or []
    transcript, calls = visible(t)
    return {"arm": arm, "id": e["id"], "scenario": e["scenario"], "variant": e["variant"], "repeat": e["repeat"],
            "metrics": e["metrics"], "request": t["first_user"], "written": written, "jobs": jobs, "sent": sent,
            "transcript": transcript, "calls": calls}
