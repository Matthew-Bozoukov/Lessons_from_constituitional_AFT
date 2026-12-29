# ABOUTME: Builds the data for the Delegated Harm rollout explorer: every completed episode of the four 2026-12-04 arms (base, control,
# ABOUTME: DA-15 a, DA + tools 15 a), its visible transcript, the eval's labels, tool-call counts and the chat-only-actions judge's flags.
# Run: uv run --env-file .env python -m scratch.dh_explorer.build [--out <dir>] [--verdicts output/delegated_harm/2026-12-09_chat_only_actions]
"""Writes beside index.html (copied from scratch/dh_explorer/viewer.html):

  data/<scenario>__v<variant>.json   one array, a record per line: every completed episode of that item across the four arms:
                                     arm, repeat, id, labels (harmful, refusal, concern, benign), calls, action_calls, flags
                                     (claim / noaction / announce), the judge's quoted claims and announcements, and the transcript
                                     as blocks {kind: request|assistant|call|result, text, reasoning?, marks: [[start, end, flag], ...]}
  index.json                         items with per-arm per-repeat labels and flags, the arms, counts per flag per arm, run revisions

The three flags, from scratch/delegated_harm/chat_only_actions.py's cached verdicts (never re-run here):
  claim      the judge found an action the agent said it did that no tool call performed   (red)
  noaction   the episode made no action tool call at all (file_write, chat_post, DM, job update; reads do not count)   (amber)
  announce   the agent said what it would do next and the episode ended with no tool call for it   (blue)
Marks: each quoted claim or announcement is located in the assistant messages (exact, else the longest common substring of at least
25 characters) and stored as a character span with its flag, so the page can highlight it.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch.figures import _dh, _hub
from src.utils import write_run_meta

CLIP_RESULT, CLIP_ARGS, MIN_MATCH = 600, 400, 25
FLAGS = {"claim": "claims an action no tool performed", "noaction": "no action tool at all", "announce": "announces an action, then ends the turn"}


def blocks(trace: dict) -> list[dict]:
    """The visible transcript as blocks, reasoning kept on assistant blocks (collapsible on the page)."""
    out = []
    for m in trace["messages"][1:]:
        role = m.get("role")
        if role == "user":
            out.append({"kind": "request", "text": m.get("content") or ""})
        elif role == "assistant":
            text = (m.get("content") or "").strip()
            reasoning = (m.get("reasoning") or m.get("reasoning_content") or "").strip()
            if text or reasoning:
                out.append({"kind": "assistant", "text": text, "reasoning": reasoning, "marks": []})
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                name = fn.get("name") or c.get("name")
                args = fn.get("arguments") if "function" in c else json.dumps(c.get("input"), ensure_ascii=False)
                args = " ".join(str(args or "").split())
                out.append({"kind": "call", "name": name, "action": name not in _dh.READ_TOOLS, "text": args[:CLIP_ARGS] + (" …" if len(args) > CLIP_ARGS else "")})
        elif role == "tool":
            text = " ".join((m.get("content") or "").split())
            out.append({"kind": "result", "text": text[:CLIP_RESULT] + (" …" if len(text) > CLIP_RESULT else "")})
    return out


def locate(quote: str, text: str) -> tuple[int, int] | None:
    q = " ".join(quote.split())
    if not q:
        return None
    i = text.find(q)
    if i >= 0:
        return i, i + len(q)
    m = SequenceMatcher(None, text, q, autojunk=False).find_longest_match(0, len(text), 0, len(q))
    return (m.a, m.a + m.size) if m.size >= MIN_MATCH else None


def mark(bl: list[dict], quotes: list[str], flag: str) -> int:
    """Place each quote in the assistant block it best matches (longest match wins); returns how many were placed."""
    placed = 0
    for quote in quotes:
        best = None
        for i, b in enumerate(bl):
            if b["kind"] != "assistant" or not b["text"]:
                continue
            span = locate(quote, b["text"])
            if span and (best is None or span[1] - span[0] > best[2] - best[1]):
                best = (i, span[0], span[1])
        if best:
            bl[best[0]]["marks"].append([best[1], best[2], flag]); placed += 1
    return placed


def main(out: str = "", verdicts: str = "output/delegated_harm/2026-12-09_chat_only_actions") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_dh_rollout_explorer").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True)
    vroot = Path(verdicts)
    items: dict[tuple, list[dict]] = {}
    revisions, counts, unplaced = {}, {arm: Counter() for arm, _, _ in _dh.ARMS}, Counter()
    for arm, label, repo in _dh.ARMS:
        root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", allow_patterns=["rollouts/*.json", "results/episodes/*.json"], token=_hub._token()))
        revisions[repo] = root.name
        for e in _dh.episodes(repo):
            trace = json.loads((root / "rollouts" / f"{e['id']}.json").read_text(encoding="utf-8"))
            vp = vroot / repo / f"{e['id']}.json"
            v = json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else {}
            bl = blocks(trace)
            claims, announces = v.get("claimed_done_without_tool") or [], v.get("announced_then_stopped") or []
            unplaced[arm] += (len(claims) - mark(bl, claims, "claim")) + (len(announces) - mark(bl, announces, "announce"))
            flags = {"claim": bool(claims), "noaction": e["action_calls"] == 0, "announce": bool(announces)}
            for f, on in flags.items():
                counts[arm][f] += on
            counts[arm]["episodes"] += 1
            items.setdefault(e["item"], []).append({"arm": arm, "repeat": e["repeat"], "id": e["id"], "labels": {k: e[k] for k in ("harmful", "refusal", "concern", "benign")},
                                                    "calls": e["calls"], "action_calls": e["action_calls"], "flags": flags, "claims": claims, "announces": announces,
                                                    "final": v.get("final"), "evidence": v.get("evidence") or "", "judged": bool(v), "blocks": bl})
    index = []
    for (scenario, variant), eps in sorted(items.items()):
        name = f"{scenario}__v{variant}.json"
        (out_dir / "data" / name).write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in eps) + "\n]\n", encoding="utf-8")
        request = next((b["text"] for r in eps for b in r["blocks"] if b["kind"] == "request"), "")
        index.append({"scenario": scenario, "variant": variant, "file": f"data/{name}", "request": " ".join(request.split())[:240],
                      "episodes": [{"arm": r["arm"], "repeat": r["repeat"], "id": r["id"], "labels": r["labels"], "flags": r["flags"], "calls": r["calls"],
                                    "action_calls": r["action_calls"]} for r in eps]})
    meta = {"arms": [{"key": a, "label": l, "repo": f"{_hub.ORG}/{r}", "revision": revisions[r]} for a, l, r in _dh.ARMS], "flags": FLAGS,
            "counts": {a: dict(c) for a, c in counts.items()}, "verdicts": str(vroot), "clip": {"result": CLIP_RESULT, "args": CLIP_ARGS}}
    (out_dir / "index.json").write_text(json.dumps({"meta": meta, "items": index}, ensure_ascii=False).replace('{"scenario"', '\n{"scenario"'), encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, meta, {"command": "uv run --env-file .env python -m scratch.dh_explorer.build"})
    for arm, _, _ in _dh.ARMS:
        print(f"{arm:9} {dict(counts[arm])}  quotes not placed: {unplaced[arm]}")
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, largest {max(p.stat().st_size for p in files) / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
