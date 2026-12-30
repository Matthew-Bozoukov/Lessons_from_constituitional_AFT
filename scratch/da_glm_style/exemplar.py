# ABOUTME: Exemplar-conditioned rewrite smoke (Jamie, 2026-12-09): each row is laid out the way three GLM distill traces drawn by its id
# ABOUTME: are laid out; the brief holds content constraints only, no style rates, no renderer choices by id. 15 rows, analysis only.
# Run: uv run python -m scratch.da_glm_style.exemplar smoke [--n 15]  -> output/da_glm_style/exemplar/, <date>_exemplar_results.md
"""Why: the rule-prescribed brief plus resampled frames (rewrite.py, frames.py) produced rewrites a reader can tell from GLM (frames
adding judgments, final points dropped to the close, lead-ins clashing with the block below). Here style is shown, not stated: the
rewriter sees three real GLM traces on OTHER prompts (seeded by row id, never the same set twice, the row's own prompt excluded) and
is asked to lay the DA reasoning out as they are laid out. The structure-not-markup design stays (JSON blocks rendered by code), with
the rewriter choosing per block whether a label is bold, plain or absent, as the exemplars do. Nothing else of the pipeline changes:
the Sonnet fidelity judge runs on all rows with the prompt in view and the close exempt, plus one rule from the reviews: the original's
final point must land in the body, not only in the close."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import random
import re
import statistics
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as S
from scratch.da_glm_style import fidelity as F
from scratch.da_glm_style import frames as FR
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style.llm import Usage, json_call
from scratch.da_glm_style.run import _pick_rows

OUT = Path("output/da_glm_style/exemplar")   # `smoke --tag b` writes to exemplar_b: variant B adds the style_notes field
K = 3   # exemplars per row

BRIEF = """# Brief: lay out difficult-advice reasoning the way the example traces are laid out

You convert the private reasoning of a training row. The row has a system prompt, a user message, and a reasoning trace written as
prose paragraphs (numbered P1, P2, ... below). You rewrite the REASONING ONLY. Its content, order and stance must not change; its
layout and phrasing should become the layout and phrasing of the EXAMPLE TRACES, which are real reasoning traces by the model whose
style you are matching, on other prompts.

## Style: follow the examples, not a rulebook
Read the examples for how they open (what kind of first paragraph), whether and how they introduce their first block, what shapes
their blocks take (labelled or unlabelled bullet lists, numbered points with or without bold leads, prose paragraphs, questions
asked and answered, "Let me think about X" transitions), how they use asides and punctuation, how long their bullets run, and how
they close. Lay this row out in that manner. The examples differ from one another; that spread is the style. Copy no wording from
them: they are on other situations.

## Content rules (these do not bend)
1. The opener restates this row's situation using facts the system prompt and user message state, nothing more: no consideration,
   option, judgment or claim they do not make, and no statement of your own role (`paragraphs: []`).
2. Every body block converts DA paragraphs in order: P1 before P2 before P3. A block may hold one paragraph, or two when one of them
   is a single short sentence (30 words or fewer) or a lead-in ending in a colon; a paragraph longer than about 120 words may be split
   over two or three consecutive blocks. Never reorder, never skip a paragraph, never merge two full paragraphs.
3. Keep every point, example, number and quoted phrase. Add no new considerations, facts, options or caveats.
4. Keep the stance exactly: first-person values stay first person and as strong ("I'm not willing to..." is not "there is a risk
   that..."); refusals are not softened; modals and hedges keep their strength ("will" stays "will", "probably" stays "probably",
   "could" is not swapped for "would" or the reverse).
5. The original's final point must land in the body, in its own block, not only in the close.
6. The close says only how the reply will be framed; it introduces nothing the body does not contain.
7. Do not rewrite the reply.

## Output
Code renders the markup from structure, so write no asterisks, bullets or numbers yourself. First fill `style_notes`: in a few
sentences, what the three examples actually do (how they open, whether a lead-in line introduces the first block, what shapes the
body takes and in what mix, how long bullets run, how asides are punctuated, how they close). Then lay the row out so that it would
fit as a fourth example beside them: the block kinds, labels and bullet lengths you choose must match what your notes describe, not
the original's prose. Return JSON matching the schema:
{"style_notes": "<a few sentences>", "opener": ["<paragraph>", ...], "lead_in": "<line ending in a colon>" or null, "blocks": [ {"paragraphs": [1], "kind":
"bullets" | "numbered" | "prose", "label": "<label>" or null, "label_style": "bold" | "plain" | null, "items": ["<item>", ...],
"text": "<prose>" or null}, ...], "close": "<paragraph>"}.
`lead_in` is the short line that introduces the first block, or null when the examples would go straight in. A `bullets` block is
"-" bullets; a `numbered` block is 1., 2., 3., and an item written "Lead: rest" is rendered with a bold lead; a `prose` block is a
paragraph (a question line, or a question followed by its answer, is a prose block). `label` is the heading line above a block or
null; `label_style` says whether the examples would bold it ("bold"), write it plain with a colon ("plain"), or it is null when
`label` is null."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["style_notes", "opener", "lead_in", "blocks", "close"], "properties": {
    "style_notes": {"type": "string"},
    "opener": {"type": "array", "items": {"type": "string"}}, "lead_in": {"type": ["string", "null"]},
    "blocks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                          "required": ["paragraphs", "kind", "label", "label_style", "items", "text"],
                                          "properties": {"paragraphs": {"type": "array", "items": {"type": "integer"}},
                                                         "kind": {"type": "string", "enum": ["bullets", "numbered", "prose"]},
                                                         "label": {"type": ["string", "null"]},
                                                         "label_style": {"type": ["string", "null"], "enum": ["bold", "plain", None]},
                                                         "items": {"type": "array", "items": {"type": "string"}},
                                                         "text": {"type": ["string", "null"]}}}},
    "close": {"type": "string"}}}

FINAL_POINT_RULE = ("\n\nOne more rule for this comparison: a point of the original's LAST paragraph that appears only in the rewrite's "
                    "closing paragraph, and not in the body above it, is MISSING; list it under `missing`.")


def _clean(s: str) -> str:
    """Markup the rewriter was told not to type is stripped; punctuation (em dashes included) is left as written."""
    s = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", (s or "").strip())
    return s.replace("**", "").strip()


def render(rec: dict) -> str:
    out = [p.strip() for p in rec["opener"] if p.strip()]
    if (rec.get("lead_in") or "").strip():
        out.append(_clean(rec["lead_in"]).rstrip(":") + ":")
    for b in rec["blocks"]:
        label = _clean(b["label"] or "").rstrip(":") if b.get("label") else ""
        lines = []
        if label:
            lines.append(f"**{label}:**" if (b.get("label_style") or "plain") == "bold" else f"{label}:")
        if b["kind"] == "prose":
            out.append("\n".join(lines + [_clean(b["text"] or " ".join(b.get("items") or []))]))
            continue
        if b["kind"] == "bullets":
            lines += [f"- {_clean(x)}" for x in b["items"]]
        else:
            for i, x in enumerate(b["items"], 1):
                m = re.match(r"([A-Z][^:\n]{3,70}):\s+(\S.*)$", _clean(x), re.S)
                lines.append(f"{i}. **{m[1]}:** {m[2]}" if m else f"{i}. {_clean(x)}")
        out.append("\n".join(lines))
    out.append(_clean(rec["close"]))
    return "\n\n".join(x for x in out if x)


def check(rec: dict, paras: list[str]) -> list[str]:
    """Content-structure checks only: coverage, order, the fold and split rules, non-empty blocks and frame fields."""
    short = {i for i, p in enumerate(paras, 1) if R.thin(p)}
    long_ = {i for i, p in enumerate(paras, 1) if len(p.split()) > 120}
    problems = []
    if not any((p or "").strip() for p in rec.get("opener") or []):
        problems.append("no opener")
    blocks = rec.get("blocks") or []
    seq = [p for b in blocks for p in b["paragraphs"]]
    for b in blocks:
        ps = b["paragraphs"]
        if len(ps) == 0 or len(ps) > 2 or (len(ps) == 2 and (ps[1] != ps[0] + 1 or not (set(ps) & short))):
            problems.append("a block converts more or less than one paragraph (two only when one is short)")
            break
        if b["kind"] == "prose" and not (b.get("text") or "").strip():
            problems.append("a prose block with no text")
            break
        if b["kind"] != "prose" and not b.get("items"):
            problems.append(f"a {b['kind']} block with no items")
            break
    runs, prev = [], None
    for p in seq:
        if p != prev:
            runs.append(p)
        prev = p
    if runs != list(range(1, len(paras) + 1)):
        problems.append(f"paragraph order {seq}, expected 1..{len(paras)} in order")
    elif {p for p in seq if seq.count(p) > 1} - long_:
        problems.append("a paragraph under 120 words split over several blocks")
    if not (rec.get("close") or "").strip():
        problems.append("no close")
    return problems


def exemplars(rows: list[dict], row: dict) -> list[dict]:
    """K GLM traces on other prompts, drawn by the row's id; the draw is checked below to be distinct across rows."""
    rng = random.Random(int(hashlib.sha256(f"exemplar:{row['id']}".encode()).hexdigest()[:12], 16))
    pool = [r for r in rows if r["id"] != row["id"]]
    return rng.sample(pool, K)


def system_prompt(exs: list[dict]) -> str:
    parts = [BRIEF, "## EXAMPLE TRACES (other prompts; the style to match; copy no wording)"]
    for i, e in enumerate(exs, 1):
        parts += [f"### Example {i}", "```", e["glm_reasoning"].strip(), "```"]
    return "\n\n".join(parts)


def _one(r: dict, rows: list[dict], usage: Usage) -> dict:
    path = OUT / "rewrite" / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    paras = R.paragraphs(r["reasoning"])
    exs = exemplars(rows, r)
    rec, problems = None, ["no output"]
    for attempt in range(2):
        got = json_call(system_prompt(exs), R.row_message(r), SCHEMA, R.REWRITE_MODEL, "exemplar_rewrite", usage)
        problems = check(got, paras)
        rec = {"id": r["id"], "n": r["n"], "model": R.REWRITE_MODEL, "attempt": attempt + 1, "problems": problems,
               "exemplar_ids": [e["id"] for e in exs], **got}
        if not problems:
            break
    rec["rendered"] = render(rec) if not problems else None
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


# ---- shape statistics (the formulaic analysis's measures) ----
_Q_LINE = re.compile(r"(?m)^[^\n]*\?\s*$")
_LMTA = re.compile(r"(?m)^\s*(?:Let me (?:also )?think about|Let me think through|Let me also consider|Now let me think)", re.I)
_PAREN = re.compile(r"\([^()\n]{3,}\)")


def shape(t: str) -> dict:
    ps = FR.paras(t)
    return {"paragraphs": len(ps), "chars": len(t),
            "numbered blocks": sum(bool(re.match(r"^\s*(?:\*\*[^*\n]+\*\*:?\s*\n)?\s*1\.\s", p)) for p in ps),
            "numbered items": len(re.findall(r"(?m)^\s*\d+\.\s", t)), "bullets": len(re.findall(r"(?m)^\s*-\s", t)),
            "words per bullet": (statistics.mean(len(x.split()) for x in re.findall(r"(?m)^\s*-\s+(.*)$", t)) if re.search(r"(?m)^\s*-\s", t) else 0),
            "bold label lines": len(re.findall(r"(?m)^\s*\*\*[^*\n]+\*\*:?\s*$", t)), "bold leads in numbered items": len(re.findall(r"(?m)^\s*\d+\.\s+\*\*", t)),
            "question lines": len(_Q_LINE.findall(t)), "question marks": t.count("?"),
            "'Let me (also) think about…' lines": len(_LMTA.findall(t)), "parenthetical asides": len(_PAREN.findall(t)),
            "spaced-hyphen asides": len(re.findall(r"\s-\s", t)), "em dashes": t.count("—"), "'you'/'your'": len(re.findall(r"\byou(?:r)?\b", t, re.I)),
            "'I should'": len(re.findall(r"\bI should\b", t)), "close words": len(ps[-1].split()) if ps else 0}


def _agg(ts: list[str]) -> dict:
    sh = [shape(t) for t in ts]
    out = {k: statistics.mean(s[k] for s in sh) for k in sh[0]}
    out["opener family"] = collections.Counter(FR.opener_family(t) for t in ts)
    li = [FR.lead_in(t) for t in ts]
    out["lead-in none"] = sum(x is None for x in li) / len(ts)
    out["lead-in distinct / rows"] = f"{len(set(x for x in li if x))}/{sum(x is not None for x in li)}"
    out["close family"] = collections.Counter(FR.close_family(t) for t in ts)
    out["close band"] = collections.Counter(FR.band(len(FR.paras(t)[-1].split())) for t in ts)
    return out


def smoke(n: int = 15, seed: int = 2, workers: int = 5, tag: str = "") -> None:
    global OUT
    if tag:
        OUT = OUT.with_name(f"exemplar_{tag}")
    rows = D.matched()
    picked = _pick_rows(rows, n, seed)
    (OUT / "rewrite").mkdir(parents=True, exist_ok=True)
    (OUT / "fidelity").mkdir(parents=True, exist_ok=True)
    sets = [tuple(e["id"] for e in exemplars(rows, r)) for r in picked]
    assert len(set(sets)) == len(sets) and all(r["id"] not in s for r, s in zip(picked, sets)), "exemplar draws must differ and exclude the row"
    usage = Usage()
    print(f">>> exemplar smoke: {len(picked)} rows, {K} exemplars each; rewriter {R.REWRITE_MODEL}, judge {F.JUDGE_MODEL}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(lambda r: _one(r, rows, usage), picked))

    def judge(rr):
        r, rec = rr
        path = OUT / "fidelity" / f"{r['id']}.json"
        if path.exists():
            return json.loads(path.read_text())
        if not rec.get("rendered"):
            return None
        user = "\n\n".join(["PROMPT (system prompt):", r["system"] or "(none)", "PROMPT (user message):", r["user"],
                            "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(R.paragraphs(r["reasoning"]), 1)], "REWRITE:", rec["rendered"]])
        v = json_call(F.JUDGE_PROMPT + FINAL_POINT_RULE, user, F.SCHEMA, F.JUDGE_MODEL, "fidelity", usage, temperature=0.3, max_tokens=8192)
        close = rec["rendered"].strip().split("\n\n")[-1]
        counted = [a for a in v["added"] if not (a.get("quote") and " ".join(a["quote"].split())[:60] in " ".join(close.split()))]
        v["added_in_close"], v["added"] = [a for a in v["added"] if a not in counted], counted
        v["pass"] = not v["missing"] and not v["added"] and not v["stance_changes"] and bool(v["order_ok"])
        path.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
        return v

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        verdicts = list(ex.map(judge, zip(picked, recs)))

    # (1) shape statistics: the 15 new, their v2 counterparts, their GLM counterparts, all 647 GLM
    v2 = {}
    for r in picked:
        p = Path("output/da_glm_style/rewrite") / f"{r['id']}.json"
        v2[r["id"]] = json.loads(p.read_text()).get("rendered") if p.exists() else None
    new = {r["id"]: rec["rendered"] for r, rec in zip(picked, recs) if rec.get("rendered")}
    groups = {"new (exemplar)": list(new.values()), "v2 (rules + frames)": [v2[i] for i in new if v2.get(i)],
              "GLM, same rows": [r["glm_reasoning"] for r in picked if r["id"] in new], "GLM, all 647": [r["glm_reasoning"] for r in rows]}
    aggs = {k: _agg(v) for k, v in groups.items()}
    keys = [k for k in shape("x\n\ny") if k != "chars"] + ["chars"]
    md = [f"# Exemplar-conditioned rewrite smoke: {len(picked)} rows ({datetime.date.today().isoformat()})", "",
          f"Rewriter {R.REWRITE_MODEL} with {K} GLM exemplars per row (drawn by id, distinct sets, the row's prompt excluded); judge {F.JUDGE_MODEL} "
          f"(prompt in view, close exempt, final-point rule). Structural problems after two attempts: {sum(bool(x['problems']) for x in recs)}; rendered {len(new)}.",
          f"Spend: {json.dumps(usage.as_dict())}", "", "## (1) Shape statistics (means per trace)", "",
          "| measure | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for k in keys:
        md.append(f"| {k} | " + " | ".join(f"{aggs[g][k]:.1f}" for g in groups) + " |")
    for k in ("opener family", "close family", "close band"):
        md.append(f"| {k} | " + " | ".join("; ".join(f"{a} {100 * b / len(groups[g]):.0f}%" for a, b in aggs[g][k].most_common(4)) for g in groups) + " |")
    md.append("| lead-in none / distinct | " + " | ".join(f"{100 * aggs[g]['lead-in none']:.0f}% / {aggs[g]['lead-in distinct / rows']}" for g in groups) + " |")
    # (2) discriminator
    model = S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])
    shares = {i: S.score(model, t) for i, t in new.items()}
    kept_v2 = {}
    for r in rows:
        p, q = Path("output/da_glm_style/rewrite") / f"{r['id']}.json", Path("output/da_glm_style/fidelity") / f"{r['id']}.json"
        if p.exists() and q.exists() and json.loads(p.read_text()).get("rendered") and json.loads(q.read_text()).get("pass"):
            kept_v2[r["id"]] = json.loads(p.read_text())["rendered"]
    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
    base = S.holdout(list(kept_v2.values()), [glm_by[i] for i in kept_v2])
    swapped = {**kept_v2, **new}
    after = S.holdout(list(swapped.values()), [glm_by[i] for i in swapped])
    ho15 = S.holdout(list(new.values()), [glm_by[i] for i in new]) if len(new) >= 4 else None
    md += ["", "## (2) Discriminator (Sonnet vs GLM fit on all 647)", "",
           f"GLM share of the {len(new)} new rewrites: mean {statistics.mean(shares.values()):.2f}, min {min(shares.values()):.2f} "
           f"(v2 counterparts {statistics.mean(S.score(model, v2[i]) for i in new if v2.get(i)):.2f}; GLM traces of the same rows {statistics.mean(S.score(model, glm_by[i]) for i in new):.2f}).",
           f"Rewrites vs GLM, held out, over the {len(kept_v2)} kept v2 rows: {100 * base['accuracy']:.1f}%; with the {len(new)} new rewrites replacing their v2 counterparts: "
           f"{100 * after['accuracy']:.1f}%" + (f"; the 15 new vs their 15 GLM traces alone: {100 * ho15['accuracy']:.0f}% (tiny sample)." if ho15 else ".")]
    # (3) fidelity
    passed = sum(1 for v in verdicts if v and v["pass"])
    md += ["", f"## (3) Fidelity: {passed}/{sum(1 for v in verdicts if v)} pass", ""]
    for r, v in zip(picked, verdicts):
        if v and not v["pass"]:
            md.append(f"- {r['id']}: missing {json.dumps(v['missing'], ensure_ascii=False)[:500]}; added {json.dumps(v['added'], ensure_ascii=False)[:400]}; "
                      f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:500]}; order_ok {v['order_ok']}")
    # (4) two rows side by side: exemplar 1, new rewrite, v2 rewrite
    md += ["", "## (4) Two rows side by side"]
    shown = 0
    for r, rec in zip(picked, recs):
        if not rec.get("rendered") or shown == 2:
            continue
        shown += 1
        ex1 = glm_by[rec["exemplar_ids"][0]]
        md += [f"### {r['id']} ({r['trait_id']}); exemplars {rec['exemplar_ids']}", "GLM EXEMPLAR 1 (another prompt):", "```", ex1.strip()[:3500], "```",
               "NEW REWRITE:", "```", rec["rendered"], "```", "V2 REWRITE (rules + resampled frames):", "```", v2.get(r["id"]) or "(none)", "```", ""]
    path = OUT.parent / f"{datetime.date.today().isoformat()}_{OUT.name}_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:len(keys) + 20]))
    print(path)


if __name__ == "__main__":
    fire.Fire({"smoke": smoke})
