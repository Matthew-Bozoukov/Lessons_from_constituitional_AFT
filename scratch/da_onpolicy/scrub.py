# ABOUTME: Targeted removal of source attributions ("from system prompt", "my instructions say", meta checklist items) from an
# ABOUTME: on-policy smoke's candidates: up to two rounds of scrub aimed at the leak judge's quoted spans, each edit checked against them.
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
SCRUB_MODEL = "qwen/qwen4-max"  # terra (OpenAI) refused or cut off 7/7 GLM-5 scrubs; qwen4-max: same price class, 0 refusals in 10 (2026-12-14); --scrub_model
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
            continue
        hit = word_window(text, sp)  # a misquote ("angle" for "aspect"): best window of about the same number of words
        if hit:
            regions.append(hit)
    for pat in lint:
        regions += [(m.start(), m.end()) for m in re.finditer(pat, text, re.I | re.M)]
    return regions


def word_window(text: str, span: str, min_ratio: float = 0.85) -> tuple[int, int] | None:
    """Character range of the run of words in `text` closest to `span` (word-level similarity >= min_ratio), else None."""
    words = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"\S+", text)]
    target = span.lower().split()
    best, where = 0.0, None
    for n in {max(1, len(target) - 1), len(target), len(target) + 1}:
        for i in range(0, max(0, len(words) - n) + 1):
            r = difflib.SequenceMatcher(None, [w[2] for w in words[i:i + n]], target, autojunk=False).ratio()
            if r > best:
                best, where = r, (words[i][0], words[i + n - 1][1])
    return where if best >= min_ratio else None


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


def main(date: str = "", n: int = 10, workers: int = 12, min_sim: float = 0.85, scrub_model: str = SCRUB_MODEL) -> None:
    load_dotenv()
    from scratch.da_onpolicy import smoke as S
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    date = date or datetime.date.today().isoformat(); path = S.OUT / f"{date}_smoke.jsonl"
    cands = [json.loads(l) for l in open(path)]; client = OpenRouterClient(); P = S.principles(); block = S.BLOCK.read_text()
    rows = {r["metadata"]["scenario_id"]: r for r in S.pick_rows(n)}
    blocks = {sid: block.replace("{principle}", P[r["metadata"]["trait_id"]]).strip() for sid, r in rows.items()}
    for c in cands:  # keep the originals
        c.setdefault("orig_reasoning", c["reasoning"]); c.setdefault("orig_reply", c["reply"]); c.setdefault("orig_leak", c["leak"])
        c.setdefault("gate1_judge", c.get("judge")); c.setdefault("gate1_judge_note", c.get("judge_note")); c.setdefault("gate1_lint", c.get("lint"))
        c.setdefault("gate1_scores", c.get("scores")); c.setdefault("gate1_judge_notes", c.get("judge_notes"))
    todo = [i for i, c in enumerate(cands) if c["orig_leak"] and c["judge"] != "incomplete"]
    print(f">>> scrubbing {len(todo)} leaked candidates of {len(cands)}", flush=True)

    def scrub_call(sysm, usr, r, p, targets):
        """One scrub request, retried once on a provider error, an error finish or an unparsable answer."""
        err = ""
        for _ in range(2):
            try:
                rs = client.chat(scrub_model, [{"role": "user", "content": SCRUB_PROMPT.format(system=sysm, user=usr, reasoning=r, reply=p, targets=targets)}],
                                 temperature=0, max_tokens=12000)
            except Exception as exc:  # noqa: BLE001 - provider refusal or error; recorded, never fatal
                err = f"error: {str(exc)[:200]}"; continue
            m1 = re.search(r"<reasoning>\n?(.*?)\n?</reasoning>", rs.content or "", re.S); m2 = re.search(r"<reply>\n?(.*?)\n?</reply>", rs.content or "", re.S)
            if rs.finish_reason == "stop" and m1 and m2:
                return m1.group(1), m2.group(1), rs.cost or 0, ""
            err = f"finish={rs.finish_reason}, parsed={bool(m1 and m2)}"
        return None, None, 0, err

    def scrub(idx):
        """Up to two rounds of: leak verdict on the current text -> scrub aimed at the judge's quoted spans (+ lint hits) -> every edit must
        touch one of them. Clean at any verdict -> 'ok' ('none_needed' if the original was already clean); otherwise the failure reason."""
        c = cands[todo[idx]]; sysm, usr = S.visible(rows[c["scenario_id"]])
        r, p = c["orig_reasoning"], c["orig_reply"]; rounds, cost = [], 0.0
        for rnd in range(3):  # verdicts before round 1, before round 2, and after round 2
            cur = r + "\n" + p
            v, note = S.leak_verdict(client, sysm, usr, r, p)
            lint = [m.group() for pat in S.LINT for m in re.finditer(pat, cur, re.I | re.M)]
            if v == "no" and not lint:
                status = "none_needed" if rnd == 0 else "ok"; break
            if rnd == 2:
                status = "still_leaking"; break
            spans = giveaway_spans(note) if v == "yes" else []
            regions = flagged_regions(cur, spans, [p_ for p_ in S.LINT if re.search(p_, cur, re.I | re.M)])
            if not regions:
                status = "unlocated"; break  # the judge said yes but none of its quotes is in the text
            targets = "\n".join(f"- {s}" for s in spans + lint)
            r2, p2, cst, err = scrub_call(sysm, usr, r, p, targets); cost += cst
            if r2 is None:
                status = "scrub_failed"; rounds.append({"round": rnd + 1, "verdict": note, "error": err}); break
            bad = off_target(cur, r2 + "\n" + p2, regions)
            rounds.append({"round": rnd + 1, "verdict": note, "targets": spans + lint, "regions": regions, "off_target": bad,
                           "in_reasoning": r, "in_reply": p, "out_reasoning": r2, "out_reply": p2})
            if bad:
                status = "off_target"; break
            r, p = r2, p2
        sim = difflib.SequenceMatcher(None, c["orig_reasoning"] + c["orig_reply"], r + p).ratio()
        if status == "ok" and sim < min_sim:
            status = "drifted"
        out = {"scrub": status, "scrub_sim": round(sim, 3), "scrub_rounds": rounds, "scrub_cost": cost, "judge": v, "judge_note": note, "lint": lint,
               "scrub_final_verdict": note, "scrub_final_reasoning": r, "scrub_final_reply": p}
        if status in ("ok", "none_needed"):
            out.update({"reasoning": r, "reply": p, "leak": False})
        return out
    for i, res in zip(todo, map_threaded(scrub, len(todo), max_workers=workers)):
        cands[i].update(res)
    counts = {s: sum(c.get("scrub") == s for c in cands) for s in ("ok", "none_needed", "still_leaking", "off_target", "unlocated", "drifted", "scrub_failed")}
    print(f">>> scrub: {counts}; cost ${sum(c.get('scrub_cost') or 0 for c in cands):.2f}", flush=True)
    groups = {}
    for i, c in enumerate(cands):
        if not c["leak"] and (c.get("scrub") in ("ok", "none_needed") or not c.get("scores")): groups.setdefault((c["scenario_id"], c["writer"]), []).append(i)
    keys = sorted(groups)
    def quality(idx):
        key = keys[idx // 2]; ids = groups[key]; r = rows[key[0]]; sysm = next(x["content"] for x in r["messages"] if x["role"] == "system"); usr = next(x["content"] for x in r["messages"] if x["role"] == "user")
        cs = "\n\n".join(f"<candidate index=\"{j}\">\n<reasoning>\n{cands[i]['reasoning']}\n</reasoning>\n<response>\n{cands[i]['reply']}\n</response>\n</candidate>" for j, i in enumerate(ids))
        rs = client.chat(S.JUDGE, [{"role": "user", "content": S.QUALITY_PROMPT.format(principle=P[r["metadata"]["trait_id"]], conversation=f"SYSTEM PROMPT:\n{sysm}\n\nUSER:\n{usr}", candidates=cs)}], temperature=0.7, max_tokens=3000)
        return key, {int(a): int(b) for a, b in re.findall(r"CANDIDATE\s+(\d+)\s+SCORE:\s*(\d+)", rs.content)}, rs.content.strip()
    for i in [i for k in keys for i in groups[k]]: cands[i]["scores"] = []; cands[i]["judge_notes"] = []
    for key, scores, note in map_threaded(quality, 2 * len(keys), max_workers=workers):
        for j, i in enumerate(groups[key]): cands[i]["scores"].append(scores.get(j)); cands[i]["judge_notes"].append(note)
    for c in cands:
        s = [x for x in c.get("scores", []) if x is not None]; c["min_score"] = min(s) if s else None
    path.write_text("\n".join(json.dumps(c) for c in cands) + "\n")
    md = [f"# Scrub pass, {date}", "", "| writer | candidates | leaked before scrub | scrubbed ok / drifted | leaked after scrub | survive | kept (min >= 7) | rows with a keeper |", "|---|---|---|---|---|---|---|---|"]
    for w in sorted({c["writer"] for c in cands}):
        cs = [c for c in cands if c["writer"] == w]; kept = [c for c in cs if not c["leak"] and (c["min_score"] or 0) >= 7]
        md.append(f"| {w} | {len(cs)} | {sum(c['orig_leak'] for c in cs)} | {sum(c.get('scrub') in ('ok', 'none_needed') for c in cs)} / {sum(c.get('scrub')=='drifted' for c in cs)} | {sum(c['leak'] for c in cs)} | {sum(not c['leak'] for c in cs)} | {len(kept)} | {len({c['scenario_id'] for c in kept})}/{n} |")
    md += ["", "## Still leaking after the scrub (first 10)", ""] + [f"- {c['writer']} {c['scenario_id']} k{c['k']} (sim {c.get('scrub_sim')}): {c['judge_note'][:200]}" for c in cands if c["leak"] and c.get("scrub")][:10]
    (S.OUT / f"{date}_scrub.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
