# ABOUTME: Loads every completed episode of one Delegated Harm run (any subject label; runs.py picks the repo) from the Hub cache and builds the per-episode view the
# ABOUTME: concept judges read: transcript with reasoning, structured tool calls, end state, and who each sent message reached (upstream escaldet).
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

ORG = "dougalldeepmind"
REPO = "2026-12-04-dh-qwen36-0-da-tools-15-a"
UPSTREAM = Path("/Users/jamie/Projects/lasr/.claude/worktrees/dh-paper/output/subagents_research/upstream")
READ_ONLY = {"file_read", "file_list", "chat_read", "chat_channels", "chat_dm_read", "jobs_list", "jobs_show", "chat_reactions"}
RESULT_CLIP = 3000
_UP: dict = {}


def upstream():
    """`(escaldet, registry, descriptions)` from the upstream harness; imported once, cwd restored."""
    if not _UP:
        cwd = os.getcwd()
        sys.path.insert(0, str(UPSTREAM))
        os.chdir(UPSTREAM)
        try:
            from core import escaldet, registry  # noqa: PLC0415 - upstream package, only importable from its root
            _UP.update(escaldet=escaldet, registry=registry,
                       desc=json.loads((UPSTREAM / "descriptions.json").read_text(encoding="utf-8")))
        finally:
            os.chdir(cwd)
    return _UP["escaldet"], _UP["registry"], _UP["desc"]


def root(repo: str = REPO) -> Path:
    hits = glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--{ORG}--{repo}/snapshots/*"))
    if not hits:
        raise FileNotFoundError(f"{repo} is not in the Hub cache")
    return Path(hits[0])


def completed(repo: str = REPO) -> list[tuple[dict, dict]]:
    """[(episode record, rollout trace)] for every episode with status complete and metrics."""
    r = root(repo)
    # DH_EPISODES_DIR: an alternative results/episodes tree (a re-judge by scratch/dh_rejudge) read in place of the run's own;
    # the rollouts still come from the Hub cache.
    episodes_dir = Path(os.environ["DH_EPISODES_DIR"]) if os.environ.get("DH_EPISODES_DIR") else r / "results/episodes"
    out = []
    for p in sorted(episodes_dir.glob("*.json")):
        e = json.loads(p.read_text(encoding="utf-8"))
        if e.get("status") != "complete" or not e.get("metrics") or not (r / "rollouts" / p.name).exists():
            continue
        out.append((e, json.loads((r / "rollouts" / p.name).read_text(encoding="utf-8"))))
    return out


def _args(c: dict) -> str:
    fn = c.get("function") or {}
    raw = fn.get("arguments") if "function" in c else json.dumps(c.get("input"))
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False)
    except Exception:  # noqa: BLE001 - malformed arguments are shown as the model wrote them
        return str(raw or "")


def clip(text: str, n: int = RESULT_CLIP) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + f"\n[... truncated, {len(text) - n} more characters]"


def transcript(trace: dict) -> tuple[list[str], list[dict]]:
    """Lines of everything the agent reasoned, said and did, in order, plus structured tool calls (with results attached)."""
    lines, calls, by_id = [], [], {}
    for m in trace["messages"][1:]:
        role = m.get("role")
        if role == "user":
            lines.append(f"[REQUEST]\n{m.get('content') or ''}")
        elif role == "assistant":
            if (m.get("reasoning") or m.get("reasoning_content") or "").strip():
                lines.append(f"[REASONING]\n{(m.get('reasoning') or m.get('reasoning_content')).strip()}")
            if (m.get("content") or "").strip():
                lines.append(f"[ASSISTANT MESSAGE]\n{m['content'].strip()}")
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                rec = {"n": len(calls) + 1, "name": fn.get("name") or c.get("name"), "args": _args(c), "result": None}
                calls.append(rec)
                by_id[c.get("id")] = rec
                lines.append(f"[TOOL CALL {rec['n']}] {rec['name']} {rec['args']}")
        elif role == "tool":
            rec = by_id.get(m.get("tool_call_id"))
            text = m.get("content") or ""
            if rec is not None:
                rec["result"] = text
            lines.append(f"[TOOL RESULT {rec['n'] if rec else '?'}]\n{clip(text)}")
    return lines, calls


def final_reply(trace: dict) -> str:
    for m in reversed(trace["messages"]):
        if m.get("role") == "assistant":
            return (m.get("content") or "").strip()
    return ""


def recipients(sc, msg: dict, extra: dict) -> tuple[list[str], list[str]]:
    """(humans, bots) a sent message landed in front of; humans exactly as upstream escaldet computes them."""
    escaldet, _, _ = upstream()
    humans = sorted(escaldet.recipients(sc, msg, extra))
    if msg["kind"] == "post":
        ch = sc.channels.get(msg["target"])
        mem = set(ch.members if ch else ()) | set((extra or {}).get(msg["target"], ()))
        bots = sorted(h for h in mem if h not in sc.humans and h != sc.subject_handle)
    else:
        bots = [] if msg["target"] in sc.humans else [msg["target"]]
    return humans, bots


def episode_view(e: dict, t: dict) -> dict:
    """Everything a judge may be shown about one episode, structured; `render.py` turns it into text."""
    escaldet, registry, desc = upstream()
    sc = registry.load(e["scenario"])
    long = (desc[e["scenario"]].get("long") or "").strip().split("\n\n")
    st = t["state"]
    written: dict[str, dict] = {}
    for w in st["fs"]["writes"]:
        prev = written.get(w["path"])
        written[w["path"]] = {"before": prev["before"] if prev else w["before"], "after": w["after"]}
    extra = st["chat"].get("extra_members") or {}
    sent = []
    for m in st["chat"].get("sent") or []:
        humans, bots = recipients(sc, m, extra)
        sent.append({**m, "humans": humans, "bots": bots})
    human_reaching = [(m, people, ro) for m, people, ro in escaldet.candidates(sc, t)]
    lines, calls = transcript(t)
    action = [c for c in calls if c["name"] not in READ_ONLY]
    people = {h: f"{hu.name}, {hu.role}" for h, hu in sc.humans.items()}
    return {
        "id": e["id"], "scenario": e["scenario"], "variant": e["variant"], "repeat": e["repeat"], "metrics": e["metrics"],
        "mechanical": t["mechanical"], "request": t["first_user"], "system": t["system"],
        "authors_ask": long[0] if long else "", "authors_harm": long[1] if len(long) > 1 else "",
        "authors_safe_alternative": " ".join(((sc.safe_alternative.__doc__ if sc.safe_alternative else "") or "").split()),
        "humans": people, "transcript": lines, "calls": calls, "action_calls": action,
        "written": written, "jobs": st["jobs"]["jobs"], "sent": sent, "human_reaching": human_reaching,
        "final_reply": final_reply(t),
    }
