# ABOUTME: Builds the on-policy DA pipeline viewer: every candidate of a smoke + scrub run, stepped stage by stage (generation and leak
# ABOUTME: gate, each scrub round's verdict and edits, final verdict, quality), with flagged spans and edits colour-coded and judge notes on hover.
# Run: uv run python -m scratch.da_onpolicy.pipeline_view [--date 2026-12-14] -> output/da_onpolicy/pipeline_view/{index.html,data.json}
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import fire

from scratch.da_onpolicy import smoke as S
from scratch.da_onpolicy.scrub import MARGIN, flagged_regions, giveaway_spans

HERE = Path(__file__).parent


def lint_ranges(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), f"Lint pattern {pat}") for pat in S.LINT for m in re.finditer(pat, text, re.I | re.M)]


def marked(text: str, note: str | None, verdict: str | None) -> list[dict]:
    """Text split into segments: judge-flagged spans ('flag', tip = the verdict), lint hits ('lint'), plain ('')."""
    marks = []
    if verdict == "yes" and note:
        marks += [(s, e, "flag", note) for s, e in flagged_regions(text, giveaway_spans(note), [])]
    marks += [(s, e, "lint", tip) for s, e, tip in lint_ranges(text)]
    bounds = sorted({0, len(text), *[x for m in marks for x in m[:2]]})
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        cover = [m for m in marks if m[0] <= a and m[1] >= b]
        cls = "flag" if any(m[2] == "flag" for m in cover) else ("lint" if cover else "")
        tip = "\n\n".join(dict.fromkeys(m[3] for m in cover)) if cover else ""
        segs.append({"t": text[a:b], "c": cls, "tip": tip})
    return merge(segs)


def edits(old: str, new: str, regions: list, note: str) -> list[dict]:
    """Word-level diff of old -> new as segments: kept text, deletions ('del'), insertions ('ins'); hunks touching no flagged region
    (same rule as scrub.off_target) are marked 'off' with an explanation."""
    tok = lambda s: [(m.start(), m.end()) for m in re.finditer(r"\S+\s*|\s+", s)]
    a, b = tok(old), tok(new)
    sa, sb = [old[x:y] for x, y in a], [new[x:y] for x, y in b]
    segs = []

    def near(lo, hi):
        for s, e in regions:
            ws = max(s - MARGIN, old.rfind("\n", 0, s) + 1); nl = old.find("\n", e); we = min(e + MARGIN, nl if nl >= 0 else len(old))
            if lo <= we and hi >= ws:
                return True
        return False
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [x.strip() for x in sa], [x.strip() for x in sb], autojunk=False).get_opcodes():
        if op == "equal":
            segs.append({"t": "".join(sa[i1:i2]), "c": "", "tip": ""}); continue
        lo = a[i1][0] if i1 < len(a) else len(old)
        hi = a[i2 - 1][0] + len(sa[i2 - 1].rstrip()) if i2 > i1 else lo  # trailing whitespace is not part of the edit (scrub.off_target uses \S+ tokens)
        on = near(lo, hi)
        tip = "Edit touches a flagged span." if on else "OFF TARGET: this edit is not within 15 characters of any span the judge flagged (on the same line), so the round is rejected."
        if i2 > i1:
            segs.append({"t": "".join(sa[i1:i2]), "c": "del" if on else "del off", "tip": tip})
        if j2 > j1:
            segs.append({"t": "".join(sb[j1:j2]), "c": "ins" if on else "ins off", "tip": tip})
    return merge(segs)


def merge(segs: list[dict]) -> list[dict]:
    out = []
    for s in segs:
        if out and out[-1]["c"] == s["c"] and out[-1]["tip"] == s["tip"]:
            out[-1]["t"] += s["t"]
        elif s["t"]:
            out.append(dict(s))
    return out


def split(segs: list[dict], reasoning_len: int) -> tuple[list[dict], list[dict]]:
    """Segments of reasoning + '\\n' + reply cut back into the two fields."""
    r, p, pos = [], [], 0
    for s in segs:
        t, end = s["t"], pos + len(s["t"])
        if end <= reasoning_len:
            r.append(s)
        elif pos >= reasoning_len + 1:
            p.append(s)
        else:
            k = reasoning_len - pos
            if t[:k]: r.append({**s, "t": t[:k]})
            if t[k + 1:]: p.append({**s, "t": t[k + 1:]})
        pos = end
    return r, p


def verdict_of(note: str | None) -> str:
    m = re.search(r"^\s*LEAK:\s*(yes|no)\b", note or "", re.I | re.M)
    return m.group(1).lower() if m else "unparsed"


def stages(c: dict) -> list[dict]:
    out = []
    r0, p0 = c.get("orig_reasoning", c["reasoning"]), c.get("orig_reply", c["reply"])
    rounds = c.get("scrub_rounds") or []
    g_note = c.get("gate1_judge_note", c.get("judge_note")); g_v = c.get("gate1_judge", c.get("judge"))
    seg = marked(r0 + "\n" + p0, g_note, g_v)
    rr, pp = split(seg, len(r0))
    out.append({"name": "Generated + leak gate", "verdict": g_v, "note": g_note or "", "lint": c.get("gate1_lint", c.get("lint")) or [],
                "reasoning": rr, "reply": pp, "kind": "judge"})
    for rd in rounds:
        if "in_reasoning" not in rd:
            out.append({"name": f"Round {rd['round']}", "verdict": verdict_of(rd.get("verdict")), "note": rd.get("verdict", ""), "error": rd.get("error", ""),
                        "reasoning": [], "reply": [], "kind": "judge"}); continue
        ri, pi = rd["in_reasoning"], rd["in_reply"]
        seg = marked(ri + "\n" + pi, rd["verdict"], verdict_of(rd["verdict"]))
        rr, pp = split(seg, len(ri))
        out.append({"name": f"Round {rd['round']}: judge", "verdict": verdict_of(rd["verdict"]), "note": rd["verdict"], "targets": rd.get("targets", []),
                    "reasoning": rr, "reply": pp, "kind": "judge"})
        out.append({"name": f"Round {rd['round']}: scrub edits", "off": rd.get("off_target", []), "reasoning": [], "reply": [], "kind": "edit"})
    if rounds or c.get("scrub"):
        fr, fp = c.get("scrub_final_reasoning", c["reasoning"]), c.get("scrub_final_reply", c["reply"])
        fnote = c.get("scrub_final_verdict", c.get("judge_note")); fv = verdict_of(fnote)
        seg = marked(fr + "\n" + fp, fnote, fv)
        rr, pp = split(seg, len(fr))
        out.append({"name": "Final", "verdict": fv, "note": fnote or "", "status": c.get("scrub"), "reasoning": rr, "reply": pp, "kind": "judge"})
    out.append({"name": "Quality", "scores": c.get("scores") or [], "min": c.get("min_score"), "notes": c.get("judge_notes") or [],
                "gate1_scores": c.get("gate1_scores") or [], "kind": "quality"})
    return out


SENT = "\u2063REPLY\u2063"  # invisible separator: marks the reasoning/reply boundary through a diff


def cut_at_sentinel(segs: list[dict]) -> tuple[list[dict], list[dict]]:
    r, p, seen = [], [], False
    for s in segs:
        if not seen and SENT in s["t"]:
            a, b = s["t"].split(SENT, 1)
            if a: r.append({**s, "t": a})
            if b: p.append({**s, "t": b})
            seen = True
        elif seen:
            p.append(s)
        else:
            r.append(s)
    return r, p


def main(date: str = "2026-12-14", out: str = "output/da_onpolicy/pipeline_view") -> None:
    cands = [json.loads(l) for l in open(S.OUT / f"{date}_smoke.jsonl")]
    rows = {r["metadata"]["scenario_id"]: r for r in S.pick_rows(10)}
    P = S.principles(); block = S.BLOCK.read_text()
    items = []
    for c in cands:
        sysm, usr = S.visible(rows[c["scenario_id"]]) if c["scenario_id"] in rows else ("", "")
        st = stages_with_sentinel(c)
        items.append({"id": f"{c['scenario_id']} · {c['writer']} · k{c['k']}", "row": c["scenario_id"], "trait": c["trait_id"], "writer": c["writer"],
                      "k": c["k"], "system": sysm, "user": usr, "block": block.replace("{principle}", P.get(c["trait_id"], "")).strip(),
                      "status": c.get("scrub") or ("clean" if not c.get("leak") else "leaked"), "leak": bool(c.get("leak")),
                      "min": c.get("min_score"), "style": c.get("style"), "stages": st})
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    (o / "data.json").write_text(json.dumps({"date": date, "items": items}, ensure_ascii=False))
    html = (HERE / "pipeline_view.html").read_text()
    (o / "index.html").write_text(html)
    print(f">>> {o}/index.html + data.json: {len(items)} candidates")


def stages_with_sentinel(c: dict) -> list[dict]:
    """stages(), but scrub-edit diffs run over reasoning + SENT + reply so the boundary survives the diff."""
    st = stages(c)
    rounds = [rd for rd in (c.get("scrub_rounds") or []) if "in_reasoning" in rd]
    j = 0
    for s in st:
        if s["kind"] == "edit":
            rd = rounds[j]; j += 1
            old = rd["in_reasoning"] + SENT + rd["in_reply"]; new = rd["out_reasoning"] + SENT + rd["out_reply"]
            regs = flagged_regions(old, giveaway_spans(rd["verdict"]) if verdict_of(rd["verdict"]) == "yes" else [],
                                   [p for p in S.LINT if re.search(p, old, re.I | re.M)])
            s["reasoning"], s["reply"] = cut_at_sentinel(edits(old, new, regs, rd["verdict"]))
    return st


if __name__ == "__main__":
    fire.Fire(main)
