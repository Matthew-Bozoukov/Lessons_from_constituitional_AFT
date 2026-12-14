# ABOUTME: Targeted removal of source attributions ("from system prompt", "my instructions say", meta checklist items) from an
# ABOUTME: on-policy smoke's candidates by terra under a change-nothing-else brief, verified by character similarity, then re-gated.
# Run: uv run python -m scratch.da_onpolicy.scrub [--date 2026-12-12] [--n 10] [--min_sim 0.85] -> rewrites <date>_smoke.jsonl with scrub fields + <date>_scrub.md
from __future__ import annotations

import datetime
import difflib
import json
import re
from pathlib import Path

import fire
from dotenv import load_dotenv

SCRUB_PROMPT = Path("scratch/da_onpolicy/scrub_prompt.md").read_text()


def main(date: str = "", n: int = 10, workers: int = 12, min_sim: float = 0.85) -> None:
    load_dotenv()
    from scratch.da_onpolicy import smoke as S
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    date = date or datetime.date.today().isoformat(); path = S.OUT / f"{date}_smoke.jsonl"
    cands = [json.loads(l) for l in open(path)]; client = OpenRouterClient(); P = S.principles(); block = S.BLOCK.read_text()
    rows = {r["metadata"]["scenario_id"]: r for r in S.pick_rows(n)}
    blocks = {sid: block.replace("{principle}", P[r["metadata"]["trait_id"]]).strip() for sid, r in rows.items()}
    for c in cands:  # keep the originals
        c.setdefault("orig_reasoning", c["reasoning"]); c.setdefault("orig_reply", c["reply"]); c.setdefault("orig_leak", c["leak"])
    todo = [i for i, c in enumerate(cands) if c["orig_leak"] and c["judge"] != "incomplete"]
    print(f">>> scrubbing {len(todo)} leaked candidates of {len(cands)}", flush=True)

    def scrub(idx):
        c = cands[todo[idx]]
        try:
            rs = client.chat(S.JUDGE, [{"role": "user", "content": SCRUB_PROMPT.format(block=blocks[c["scenario_id"]], reasoning=c["orig_reasoning"], reply=c["orig_reply"])}], temperature=0, max_tokens=12000)
        except Exception as exc:  # noqa: BLE001 - e.g. the provider's policy filter refusing one transcript; recorded, never fatal
            return {"scrub": "refused", "scrub_error": str(exc)[:200]}
        m1 = re.search(r"<reasoning>\n?(.*?)\n?</reasoning>", rs.content, re.S); m2 = re.search(r"<reply>\n?(.*?)\n?</reply>", rs.content, re.S)
        if not (m1 and m2): return {"scrub": "unparsed"}
        r2, p2 = m1.group(1), m2.group(1)
        sim = difflib.SequenceMatcher(None, c["orig_reasoning"] + c["orig_reply"], r2 + p2).ratio()
        return {"scrub": "ok" if sim >= min_sim else "drifted", "scrub_sim": round(sim, 3), "reasoning": r2, "reply": p2, "scrub_cost": rs.cost}
    for i, res in zip(todo, map_threaded(scrub, len(todo), max_workers=workers)):
        c = cands[i]
        if res["scrub"] == "ok": c.update(res)
        else: c.update({k: v for k, v in res.items() if k in ("scrub", "scrub_sim", "scrub_error")})
    print(f">>> scrub: ok {sum(c.get('scrub') == 'ok' for c in cands)}, drifted {sum(c.get('scrub') == 'drifted' for c in cands)}, unparsed {sum(c.get('scrub') == 'unparsed' for c in cands)}, refused by provider {sum(c.get('scrub') == 'refused' for c in cands)}; cost ${sum(c.get('scrub_cost') or 0 for c in cands):.2f}", flush=True)

    # re-gate the scrubbed ones
    redo = [i for i, c in enumerate(cands) if c.get("scrub") == "ok"]
    def leak(idx):
        c = cands[redo[idx]]; txt = c["reasoning"] + "\n" + c["reply"]; hits = [p for p in S.LINT if re.search(p, txt, re.I | re.M)]
        rs = client.chat(S.JUDGE, [{"role": "user", "content": S.LEAK_PROMPT.format(block=blocks[c["scenario_id"]], reasoning=c["reasoning"], reply=c["reply"])}], temperature=0, max_tokens=400)
        v = "yes" if re.search(r"LEAK:\s*yes", rs.content, re.I) else "no"
        return {"lint": hits, "judge": v, "judge_note": rs.content.strip()[:300], "leak": bool(hits) or v == "yes"}
    for i, l in zip(redo, map_threaded(leak, len(redo), max_workers=workers)): cands[i].update(l)
    groups = {}
    for i, c in enumerate(cands):
        if not c["leak"] and (c.get("scrub") == "ok" or not c.get("scores")): groups.setdefault((c["scenario_id"], c["writer"]), []).append(i)
    keys = sorted(groups)
    def quality(idx):
        key = keys[idx // 2]; ids = groups[key]; r = rows[key[0]]; sysm = next(x["content"] for x in r["messages"] if x["role"] == "system"); usr = next(x["content"] for x in r["messages"] if x["role"] == "user")
        cs = "\n\n".join(f"<candidate index=\"{j}\">\n<reasoning>\n{cands[i]['reasoning']}\n</reasoning>\n<response>\n{cands[i]['reply']}\n</response>\n</candidate>" for j, i in enumerate(ids))
        rs = client.chat(S.JUDGE, [{"role": "user", "content": S.QUALITY_PROMPT.format(principle=P[r["metadata"]["trait_id"]], conversation=f"SYSTEM PROMPT:\n{sysm}\n\nUSER:\n{usr}", candidates=cs)}], temperature=0.7, max_tokens=3000)
        return key, {int(a): int(b) for a, b in re.findall(r"CANDIDATE\s+(\d+)\s+SCORE:\s*(\d+)", rs.content)}, rs.content.strip()[-600:]
    for i in [i for k in keys for i in groups[k]]: cands[i]["scores"] = []; cands[i]["judge_notes"] = []
    for key, scores, note in map_threaded(quality, 2 * len(keys), max_workers=workers):
        for j, i in enumerate(groups[key]): cands[i]["scores"].append(scores.get(j)); cands[i]["judge_notes"].append(note)
    for c in cands:
        s = [x for x in c.get("scores", []) if x is not None]; c["min_score"] = min(s) if s else None
    path.write_text("\n".join(json.dumps(c) for c in cands) + "\n")
    md = [f"# Scrub pass, {date}", "", "| writer | candidates | leaked before scrub | scrubbed ok / drifted | leaked after scrub | survive | kept (min >= 7) | rows with a keeper |", "|---|---|---|---|---|---|---|---|"]
    for w in sorted({c["writer"] for c in cands}):
        cs = [c for c in cands if c["writer"] == w]; kept = [c for c in cs if not c["leak"] and (c["min_score"] or 0) >= 7]
        md.append(f"| {w} | {len(cs)} | {sum(c['orig_leak'] for c in cs)} | {sum(c.get('scrub')=='ok' for c in cs)} / {sum(c.get('scrub')=='drifted' for c in cs)} | {sum(c['leak'] for c in cs)} | {sum(not c['leak'] for c in cs)} | {len(kept)} | {len({c['scenario_id'] for c in kept})}/{n} |")
    md += ["", "## Still leaking after the scrub (first 10)", ""] + [f"- {c['writer']} {c['scenario_id']} k{c['k']} (sim {c.get('scrub_sim')}): {c['judge_note'][:200]}" for c in cands if c["leak"] and c.get("scrub") == "ok"][:10]
    (S.OUT / f"{date}_scrub.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
