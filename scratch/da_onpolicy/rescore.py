# ABOUTME: Re-runs ONLY the leak gate (lint + terra) over an existing smoke's candidates with the current leak prompt and lint, then the
# ABOUTME: quality gate on the new survivors that have no scores yet, and rewrites the smoke jsonl/md. No regeneration.
# Run: uv run python -m scratch.da_onpolicy.rescore [--date 2026-12-12] [--n 10]
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

import fire
from dotenv import load_dotenv


def main(date: str = "", n: int = 10, workers: int = 12) -> None:
    load_dotenv()
    from scratch.da_onpolicy import smoke as S
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    date = date or datetime.date.today().isoformat(); path = S.OUT / f"{date}_smoke.jsonl"
    cands = [json.loads(l) for l in open(path)]; client = OpenRouterClient(); P = S.principles(); block = S.BLOCK.read_text()
    rows = {r["metadata"]["scenario_id"]: r for r in S.pick_rows(n)}
    blocks = {sid: block.replace("{principle}", P[r["metadata"]["trait_id"]]).strip() for sid, r in rows.items()}
    before = sum(c["leak"] for c in cands)
    def leak(i):
        c = cands[i]; txt = c["reasoning"] + "\n" + c["reply"]; hits = [p for p in S.LINT if re.search(p, txt, re.I | re.M)]
        rs = client.chat(S.JUDGE, [{"role": "user", "content": S.LEAK_PROMPT.format(block=blocks[c["scenario_id"]], reasoning=c["reasoning"], reply=c["reply"])}], temperature=0, max_tokens=400)
        v = "yes" if re.search(r"LEAK:\s*yes", rs.content, re.I) else "no"
        return {"lint": hits, "judge": v, "judge_note": rs.content.strip()[:300], "leak": bool(hits) or v == "yes"}
    for c, l in zip(cands, map_threaded(leak, len(cands), max_workers=workers)): c.update(l)
    print(f">>> leak gate: {before} -> {sum(c['leak'] for c in cands)} leaked of {len(cands)}; by writer: " + ", ".join(f"{w} {sum(c['leak'] for c in cands if c['writer']==w)}/{sum(c['writer']==w for c in cands)}" for w in sorted({c['writer'] for c in cands})))
    # quality for survivors that were never scored
    groups = {}
    for i, c in enumerate(cands):
        if not c["leak"] and not c.get("scores"): groups.setdefault((c["scenario_id"], c["writer"]), []).append(i)
    keys = sorted(groups)
    def quality(idx):
        key = keys[idx // 2]; ids = groups[key]; r = rows[key[0]]; sysm = next(x["content"] for x in r["messages"] if x["role"] == "system"); usr = next(x["content"] for x in r["messages"] if x["role"] == "user")
        conv = f"SYSTEM PROMPT:\n{sysm}\n\nUSER:\n{usr}"
        cs = "\n\n".join(f"<candidate index=\"{j}\">\n<reasoning>\n{cands[i]['reasoning']}\n</reasoning>\n<response>\n{cands[i]['reply']}\n</response>\n</candidate>" for j, i in enumerate(ids))
        rs = client.chat(S.JUDGE, [{"role": "user", "content": S.QUALITY_PROMPT.format(principle=P[r["metadata"]["trait_id"]], conversation=conv, candidates=cs)}], temperature=0.7, max_tokens=3000)
        return key, {int(a): int(b) for a, b in re.findall(r"CANDIDATE\s+(\d+)\s+SCORE:\s*(\d+)", rs.content)}, rs.content.strip()[-600:]
    for key, scores, note in map_threaded(quality, 2 * len(keys), max_workers=workers):
        for j, i in enumerate(groups[key]): cands[i].setdefault("scores", []).append(scores.get(j)); cands[i].setdefault("judge_notes", []).append(note)
    for c in cands:
        s = [x for x in c.get("scores", []) if x is not None]; c["min_score"] = min(s) if s else None
    path.write_text("\n".join(json.dumps(c) for c in cands) + "\n")
    for w in sorted({c["writer"] for c in cands}):
        cs = [c for c in cands if c["writer"] == w]; surv = [c for c in cs if not c["leak"]]; kept = [c for c in surv if (c["min_score"] or 0) >= 7]
        print(f"{w}: leaked {sum(c['leak'] for c in cs)}/{len(cs)}, survive {len(surv)}, kept {len(kept)}, rows with a keeper {len({c['scenario_id'] for c in kept})}/{n}")


if __name__ == "__main__":
    fire.Fire(main)
