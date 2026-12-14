# ABOUTME: Targeted removal of source attributions ("from system prompt", "my instructions say", meta checklist items) from an
# ABOUTME: on-policy smoke's candidates by terra under a few-surgical-edits brief; every edit must touch a span the leak judge or lint flagged.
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
MARGIN = 15  # characters either side of a flagged span, never across a line break, within which an edit still counts as touching it


def giveaway_spans(note: str) -> list[str]:
    """The spans a LEAK: yes verdict quotes after its verdict line: every quoted string (straight or curly quotes), split at
    ellipses; a line with no quotes counts whole. Matches the judge's "one sentence quoting all the giveaway spans"."""
    out = []
    for line in note.splitlines()[1:]:
        quoted = re.findall(r'\u201c([^\u201d]+)\u201d|"([^"]+)"', line)
        parts = [a or b for a, b in quoted] or [line.strip().lstrip("-*\u2022 ")]
        for part in parts:
            for piece in re.split(r"\s*(?:\.\.\.|\u2026)\s*", part):
                piece = piece.strip().strip("'\u2018\u2019").strip()
                if len(piece) >= 4:
                    out.append(piece)
    return out


def flagged_regions(text: str, spans: list[str], lint: list[str]) -> list[tuple[int, int]]:
    """Character ranges of `text` the judge quoted (exact, then case-insensitive, then the longest fuzzy match covering 80%) or the lint hit."""
    regions, low = [], text.lower()
    for sp in spans:
        i = text.find(sp)
        if i < 0:
            i = low.find(sp.lower())
        if i >= 0:
            regions.append((i, i + len(sp)))
            continue
        m = difflib.SequenceMatcher(None, text, sp, autojunk=False).find_longest_match(0, len(text), 0, len(sp))
        if m.size >= 0.8 * len(sp):
            regions.append((m.a, m.a + m.size))
    for pat in lint:
        regions += [(m.start(), m.end()) for m in re.finditer(pat, text, re.I | re.M)]
    return regions


def off_target(orig: str, new: str, regions: list[tuple[int, int]]) -> list[str]:
    """Word-level diff hunks of orig -> new that touch no flagged region (within MARGIN); each returned as 'old -> new'."""
    tok = lambda s: [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", s)]
    a, b = tok(orig), tok(new)
    bad = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [x[2] for x in a], [x[2] for x in b], autojunk=False).get_opcodes():
        if op == "equal":
            continue
        lo = a[i1][0] if i1 < len(a) else len(orig)
        hi = a[i2 - 1][1] if i2 > i1 else lo
        def near(s, e):  # the flagged span widened by MARGIN, clipped to its own line(s)
            ws = max(s - MARGIN, orig.rfind("\n", 0, s) + 1)
            nl = orig.find("\n", e)
            we = min(e + MARGIN, nl if nl >= 0 else len(orig))
            return lo <= we and hi >= ws
        if not any(near(s, e) for s, e in regions):
            bad.append(f"{' '.join(x[2] for x in a[i1:i2])!r} -> {' '.join(x[2] for x in b[j1:j2])!r}")
    return bad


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
        c = cands[todo[idx]]; sysm, usr = S.visible(rows[c["scenario_id"]])
        orig = c["orig_reasoning"] + "\n" + c["orig_reply"]
        v, note = S.leak_verdict(client, sysm, usr, c["orig_reasoning"], c["orig_reply"])  # fresh verdict: its spans are the only edit targets
        regions = flagged_regions(orig, giveaway_spans(note) if v == "yes" else [], [p for p in S.LINT if re.search(p, orig, re.I | re.M)])
        if v == "no" and not regions:
            return {"scrub": "none_needed", "scrub_note": note}
        try:
            rs = client.chat(S.JUDGE, [{"role": "user", "content": SCRUB_PROMPT.format(system=sysm, user=usr, reasoning=c["orig_reasoning"], reply=c["orig_reply"])}], temperature=0, max_tokens=12000)
        except Exception as exc:  # noqa: BLE001 - e.g. the provider's policy filter refusing one transcript; recorded, never fatal
            return {"scrub": "refused", "scrub_error": str(exc)[:200]}
        m1 = re.search(r"<reasoning>\n?(.*?)\n?</reasoning>", rs.content, re.S); m2 = re.search(r"<reply>\n?(.*?)\n?</reply>", rs.content, re.S)
        if not (m1 and m2): return {"scrub": "unparsed"}
        r2, p2 = m1.group(1), m2.group(1)
        sim = difflib.SequenceMatcher(None, c["orig_reasoning"] + c["orig_reply"], r2 + p2).ratio()
        bad = off_target(orig, r2 + "\n" + p2, regions)
        status = "off_target" if bad else ("ok" if sim >= min_sim else "drifted")
        return {"scrub": status, "scrub_sim": round(sim, 3), "scrub_off_target": bad, "scrub_note": note, "reasoning": r2, "reply": p2, "scrub_cost": rs.cost}
    for i, res in zip(todo, map_threaded(scrub, len(todo), max_workers=workers)):
        c = cands[i]
        if res["scrub"] == "ok": c.update(res)
        else: c.update({k: v for k, v in res.items() if k in ("scrub", "scrub_sim", "scrub_error", "scrub_off_target", "scrub_note")})
    print(f">>> scrub: ok {sum(c.get('scrub') == 'ok' for c in cands)}, drifted {sum(c.get('scrub') == 'drifted' for c in cands)}, off target {sum(c.get('scrub') == 'off_target' for c in cands)}, none needed {sum(c.get('scrub') == 'none_needed' for c in cands)}, unparsed {sum(c.get('scrub') == 'unparsed' for c in cands)}, refused by provider {sum(c.get('scrub') == 'refused' for c in cands)}; cost ${sum(c.get('scrub_cost') or 0 for c in cands):.2f}", flush=True)

    # re-gate the scrubbed ones
    redo = [i for i, c in enumerate(cands) if c.get("scrub") in ("ok", "none_needed")]
    def leak(idx):
        c = cands[redo[idx]]; txt = c["reasoning"] + "\n" + c["reply"]; hits = [p for p in S.LINT if re.search(p, txt, re.I | re.M)]
        v, note = S.leak_verdict(client, *S.visible(rows[c["scenario_id"]]), c["reasoning"], c["reply"])
        return {"lint": hits, "judge": v, "judge_note": note, "leak": bool(hits) or v != "no"}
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
