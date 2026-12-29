# ABOUTME: Jamie's brief design (2026-12-10) smoked on 15 rows: structured JSON blocks rendered by code, but the brief is three full GLM
# ABOUTME: traces, an abstract description of a trace's parts, fresh verbatim frame examples, one layout line, the content rules; 3 candidates a row.
# Run: uv run python -m scratch.da_glm_style.jamie_brief smoke [--n 15] [--writer openai/gpt-6.1-terra]
#   -> output/da_glm_style/jamie_brief/, output/da_glm_style/2026-12-10_jamie_brief_results.md, 2026-12-10_jamie_brief_sample.json
"""Every example in the brief is sampled fresh per generation (seeded by row id and candidate index, the row's own prompt excluded):
three full GLM distill traces, then twelve openers, twelve lead-ins and twelve closes quoted verbatim from the distill dataset. The
description of a trace's parts is abstract: it says what an opener, a lead-in, a close, a labelled block, a bullet, a numbered point
with a bold lead, a self-question, an aside and a first-person remark are, and never which to use or how often. One layout line:
"where appropriate, use numbered lists and bulleted lists; bullets are '-' bullets; a bold label line may introduce a block". The
renderer adds nothing by row id (exemplar.render: label style is the writer's per block). Content rules and the Sonnet fidelity judge
(prompt in view, close exempt, final point in the body, chopped-list check) are unchanged. Three candidates per row at temperature 1.0;
among those that pass, the one whose frames are least like the other rows' chosen frames is selected, and the reason recorded."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import random
import statistics
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as S
from scratch.da_glm_style import exemplar as E
from scratch.da_glm_style import fidelity as F
from scratch.da_glm_style import frames as FR
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style import rule_rates as RR
from scratch.da_glm_style.freeform import LIST_RULE, SCHEMA as JUDGE_SCHEMA
from scratch.da_glm_style.llm import Usage, json_call
from scratch.da_glm_style.run import _pick_rows

OUT = Path("output/da_glm_style/jamie_brief")
WRITER = "openai/gpt-6.1-terra"   # held content in the structured runs: 611 of 644 rows passed the judge; Sonnet 5 is untried there
CANDIDATES, N_TRACES, N_FRAMES = 3, 3, 12

DESCRIPTION = """## The parts of a trace like these
- An OPENER: the first paragraph or two, which restate the situation in the third person (who the user is, what they face, what they
  ask) before any judgment is made.
- A LEAD-IN LINE: a short line ending in a colon that introduces the first block of the body. Sometimes there is none and the body
  simply begins.
- The BODY, made of parts such as: a block of "-" bullets, sometimes introduced by a bold label line; a numbered list of points, each
  of which may open with a short bold lead; a prose paragraph; a question the writer asks itself, on a line of its own or followed by
  its answer; a first-person remark about what the writer thinks or should do ("I should ...", "I think ..."); an aside in parentheses
  or after a spaced hyphen ( - ).
- The CLOSE: a short last paragraph that says how the reply will be framed."""

LAYOUT = "Where appropriate, use numbered lists and bulleted lists; bullets are \"-\" bullets; a bold label line may introduce a block."

CONTENT = """## Content rules (these do not bend)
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
7. Do not rewrite the reply. Copy no wording from the example traces or the example openers, lead-ins and closes: they are on other
   situations."""

OUTPUT = """## Output
Code renders the markup from structure, so write no asterisks, bullets or numbers yourself. Return JSON matching the schema:
{"opener": ["<paragraph>", ...], "lead_in": "<line ending in a colon>" or null, "blocks": [ {"paragraphs": [1], "kind":
"bullets" | "numbered" | "prose", "label": "<label>" or null, "label_style": "bold" | "plain" | null, "items": ["<item>", ...],
"text": "<prose>" or null}, ...], "close": "<paragraph>"}.
`lead_in` is the line that introduces the first block, or null when there is none. A `bullets` block is "-" bullets; a `numbered`
block is 1., 2., 3., and an item written "Lead: rest" is rendered with a bold lead; a `prose` block is a paragraph (a question, or a
question followed by its answer, is a prose block). `label` is the line above a block or null; `label_style` is "bold" or "plain"
for a label, null when there is none."""


def _rng(row_id: str, k: int) -> random.Random:
    return random.Random(int(hashlib.sha256(f"jamie-brief:{row_id}:{k}".encode()).hexdigest()[:12], 16))


def _frames_pool(rows: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """(row id, text) pools of GLM openers (first paragraph), lead-ins (where present) and closes (last paragraph)."""
    pool = {"openers": [], "lead_ins": [], "closes": []}
    for r in rows:
        ps = FR.paras(r["glm_reasoning"])
        pool["openers"].append((r["id"], ps[0]))
        li = FR.lead_in(r["glm_reasoning"])
        if li:
            pool["lead_ins"].append((r["id"], li))
        pool["closes"].append((r["id"], ps[-1]))
    return pool


def brief(rows: list[dict], pool: dict, row: dict, k: int) -> tuple[str, dict]:
    rng = _rng(row["id"], k)
    traces = rng.sample([r for r in rows if r["id"] != row["id"]], N_TRACES)
    picks = {name: rng.sample([x for x in pool[name] if x[0] != row["id"]], N_FRAMES) for name in pool}
    parts = ["# Brief: lay out difficult-advice reasoning like the example traces", "",
             "You convert the private reasoning of a training row (its system prompt, user message and reasoning as numbered paragraphs follow at the end). "
             "You rewrite the REASONING ONLY; its content, order and stance must not change. The layout and phrasing should be those of the example traces below, "
             "which are real reasoning traces by the model whose style you are matching, on other situations.", "",
             "## Three example traces"]
    for i, t in enumerate(traces, 1):
        parts += [f"### Example trace {i}", "```", t["glm_reasoning"].strip(), "```"]
    parts += ["", DESCRIPTION, "", "## More examples of openers"] + [f"- {' '.join(x.split())}" for _, x in picks["openers"]]
    parts += ["", "## More examples of lead-ins"] + [f"- {x}" for _, x in picks["lead_ins"]]
    parts += ["", "## More examples of closes"] + [f"- {' '.join(x.split())}" for _, x in picks["closes"]]
    parts += ["", "## Layout", LAYOUT, "", CONTENT, "", OUTPUT]
    meta = {"trace_ids": [t["id"] for t in traces], **{name: [i for i, _ in picks[name]] for name in picks}}
    return "\n".join(parts), meta


def _generate(r: dict, k: int, rows: list[dict], pool: dict, usage: Usage) -> dict:
    path = OUT / "candidates" / f"{r['id']}_{k}.json"
    if path.exists():
        return json.loads(path.read_text())
    sysmsg, meta = brief(rows, pool, r, k)
    paras = R.paragraphs(r["reasoning"])
    rec, problems = None, ["no output"]
    for attempt in range(2):
        got = json_call(sysmsg, R.row_message(r), E.SCHEMA, WRITER, "rewrite", usage, temperature=1.0)
        problems = E.check(got, paras)
        rec = {"id": r["id"], "candidate": k, "writer": WRITER, "attempt": attempt + 1, "problems": problems, "brief_examples": meta, **got}
        if not problems:
            break
    rec["rendered"] = E.render(rec) if not problems else None
    if k == 0 and r["id"] == rows[0]["id"] or not (OUT / "brief_as_sent.md").exists():
        (OUT / "brief_as_sent.md").write_text(f"# Brief as sent for row {r['id']}, candidate {k}\n\n(system prompt)\n\n{sysmsg}\n\n(user message)\n\n{R.row_message(r)}\n", encoding="utf-8")
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def _judge(r: dict, rec: dict, usage: Usage) -> dict | None:
    path = OUT / "fidelity" / f"{r['id']}_{rec['candidate']}.json"
    if path.exists():
        return json.loads(path.read_text())
    if not rec.get("rendered"):
        return None
    user = "\n\n".join(["PROMPT (system prompt):", r["system"] or "(none)", "PROMPT (user message):", r["user"],
                        "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(R.paragraphs(r["reasoning"]), 1)], "REWRITE:", rec["rendered"]])
    v = json_call(F.JUDGE_PROMPT + E.FINAL_POINT_RULE + LIST_RULE, user, JUDGE_SCHEMA, F.JUDGE_MODEL, "fidelity", usage, temperature=0.3, max_tokens=8192)
    close = rec["rendered"].strip().split("\n\n")[-1]
    counted = [a for a in v["added"] if not (a.get("quote") and " ".join(a["quote"].split())[:60] in " ".join(close.split()))]
    v["added_in_close"], v["added"] = [a for a in v["added"] if a not in counted], counted
    v["pass"] = not v["missing"] and not v["added"] and not v["stance_changes"] and bool(v["order_ok"])
    path.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
    return v


def _frame_keys(t: str) -> dict:
    ps = FR.paras(t)
    return {"opener": " ".join(ps[0].split()[:3]).lower(), "lead_in": (FR.lead_in(t) or "(none)").lower(), "close": FR.close_family(t)}


def select(candidates: dict[str, list[tuple[dict, dict]]]) -> dict[str, dict]:
    """Per row, among candidates that pass the judge, the one whose opener first words, lead-in string and close family are shared by
    the fewest other rows' selections (two greedy passes); ties to the lowest candidate index. Rows with no passing candidate are left out."""
    chosen: dict[str, dict] = {}
    for _ in range(2):
        for rid, cands in candidates.items():
            ok = [(rec, v) for rec, v in cands if v and v["pass"]]
            if not ok:
                continue
            others = [_frame_keys(c["rec"]["rendered"]) for i, c in chosen.items() if i != rid]
            best = None
            for rec, v in ok:
                keys = _frame_keys(rec["rendered"])
                score = sum(sum(o[f] == keys[f] for f in keys) for o in others)
                if best is None or score < best[0]:
                    best = (score, rec, v, keys)
            chosen[rid] = {"rec": best[1], "verdict": best[2], "keys": best[3], "shared_with_others": best[0],
                           "reason": f"candidate {best[1]['candidate']}: {len(ok)} passed; its frames share {best[0]} opener/lead-in/close values with other rows' selections (the fewest)"}
    return chosen


def smoke(n: int = 15, seed: int = 2, workers: int = 5, writer: str = "", tag: str = "") -> None:
    """`--writer anthropic/claude-sonnet-5 --tag sonnet` reruns the identical design with another writer: outputs go to jamie_brief_<tag>/
    and the report and sample files carry the tag; everything else (rows, sampled examples, brief, judge, selection) is the same."""
    global WRITER, OUT
    if writer:
        WRITER = writer
    if tag:
        OUT = OUT.with_name(f"jamie_brief_{tag}")
    suffix = f"_{tag}" if tag else ""
    rows = D.matched()
    picked = _pick_rows(rows, n, seed)
    pool = _frames_pool(rows)
    (OUT / "candidates").mkdir(parents=True, exist_ok=True)
    (OUT / "fidelity").mkdir(parents=True, exist_ok=True)
    usage = Usage()
    jobs = [(r, k) for r in picked for k in range(CANDIDATES)]
    print(f">>> {len(picked)} rows x {CANDIDATES} candidates with {WRITER}; judge {F.JUDGE_MODEL}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(lambda rk: _generate(rk[0], rk[1], rows, pool, usage), jobs))
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        verdicts = list(ex.map(lambda rr: _judge(rr[0][0], rr[1], usage), zip(jobs, recs)))
    by_row: dict[str, list] = collections.defaultdict(list)
    for (r, k), rec, v in zip(jobs, recs, verdicts):
        by_row[r["id"]].append((rec, v))
    chosen = select(by_row)
    (OUT / "selection.json").write_text(json.dumps({i: {"candidate": c["rec"]["candidate"], "reason": c["reason"], "keys": c["keys"]} for i, c in chosen.items()}, indent=1), encoding="utf-8")

    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
    v2 = {}
    for r in picked:
        p = Path("output/da_glm_style/rewrite") / f"{r['id']}.json"
        v2[r["id"]] = json.loads(p.read_text()).get("rendered") if p.exists() else None
    kept_v2 = {}
    for r in rows:
        p, q = Path("output/da_glm_style/rewrite") / f"{r['id']}.json", Path("output/da_glm_style/fidelity") / f"{r['id']}.json"
        if p.exists() and q.exists() and json.loads(p.read_text()).get("rendered") and json.loads(q.read_text()).get("pass"):
            kept_v2[r["id"]] = json.loads(p.read_text())["rendered"]
    model = S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])
    new = {i: c["rec"]["rendered"] for i, c in chosen.items()}
    base = S.holdout(list(kept_v2.values()), [glm_by[i] for i in kept_v2])
    after = S.holdout(list({**kept_v2, **new}.values()), [glm_by[i] for i in {**kept_v2, **new}]) if new else None
    shares = [S.score(model, t) for t in new.values()]
    per_cand = {k: (sum(1 for (r, kk), v in zip(jobs, verdicts) if kk == k and v and v["pass"]), sum(1 for (r, kk), rec in zip(jobs, recs) if kk == k and rec.get("rendered")))
                for k in range(CANDIDATES)}
    keys = [_frame_keys(t) for t in new.values()]
    md = [f"# Jamie's brief design, smoked on {len(picked)} rows ({datetime.date.today().isoformat()})", "",
          f"Writer {WRITER}, "
          f"{CANDIDATES} candidates a row at temperature 1.0, each with {N_TRACES} full GLM traces and {N_FRAMES} openers / lead-ins / closes sampled fresh by (row, candidate); "
          f"judge {F.JUDGE_MODEL} (prompt in view, close exempt, final point in the body, chopped-list check). Rows: the earlier smokes' 15 (seed {seed}).",
          f"Spend: {json.dumps(usage.as_dict())}", "",
          "## Fidelity", "",
          "| candidate | rendered (structural check passed) | fidelity pass |", "|---|---|---|",
          *[f"| {k} | {r}/{len(picked)} | {p}/{r} |" for k, (p, r) in per_cand.items()],
          f"| any candidate | | {sum(1 for cands in by_row.values() if any(v and v['pass'] for _, v in cands))}/{len(picked)} rows |",
          f"| after selection | | {len(chosen)} rows selected (every selected candidate passed) |", "",
          f"Chopped lists flagged: {sum(1 for v in verdicts if v and v.get('chopped_lists'))} of {sum(1 for v in verdicts if v)} candidates; "
          f"among selected: {sum(1 for c in chosen.values() if c['verdict'].get('chopped_lists'))}.", "",
          "### Failing candidates (quotes)"]
    for (r, k), v in zip(jobs, verdicts):
        if v and not v["pass"]:
            md.append(f"- {r['id']} c{k}: missing {json.dumps(v['missing'], ensure_ascii=False)[:300]}; added {json.dumps(v['added'], ensure_ascii=False)[:250]}; "
                      f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:300]}")
    md += ["", "## Selection", ""] + [f"- {i}: {c['reason']}; frames {c['keys']}" for i, c in chosen.items()]
    md += ["", "## Frames' distinctness among the selected", "",
           f"distinct opener first-3-words {len({k['opener'] for k in keys})}/{len(keys)}; distinct lead-ins {len({k['lead_in'] for k in keys})}/{len(keys)} "
           f"(none on {sum(k['lead_in'] == '(none)' for k in keys)}); close families {dict(collections.Counter(k['close'] for k in keys))}.",
           f"Same rows, v2: distinct openers {len({_frame_keys(v2[i])['opener'] for i in new if v2.get(i)})}, lead-ins {len({_frame_keys(v2[i])['lead_in'] for i in new if v2.get(i)})}; "
           f"GLM: openers {len({_frame_keys(glm_by[i])['opener'] for i in new})}, lead-ins {len({_frame_keys(glm_by[i])['lead_in'] for i in new})}."]
    md += ["", "## Discriminator (Sonnet vs GLM fit on all 647)", "",
           f"GLM share of the selected rewrites: mean {statistics.mean(shares):.2f}, min {min(shares):.2f} (v2 of the same rows {statistics.mean(S.score(model, v2[i]) for i in new if v2.get(i)):.2f}; GLM 1.00).",
           f"Rewrites vs GLM held out: v2 baseline {100 * base['accuracy']:.1f}%; with the selected rewrites replacing their v2 rows {100 * after['accuracy']:.1f}%."]
    corpora = {"selected (new)": list(new.values()), "v2 (same rows)": [v2[i] for i in new if v2.get(i)], "GLM (same rows)": [glm_by[i] for i in new], "GLM (all 647)": list(glm_by.values())}
    md += ["", "## Rule-rates table", "", *RR.table(corpora)]
    md += ["", "## Two rows side by side"]
    for i in list(new)[:2]:
        rec = chosen[i]["rec"]
        md += [f"### {i} (candidate {rec['candidate']}; example traces {rec['brief_examples']['trace_ids']})",
               "GLM EXAMPLE TRACE 1 (another prompt):", "```", glm_by[rec["brief_examples"]["trace_ids"][0]].strip()[:3500], "```",
               "NEW REWRITE:", "```", rec["rendered"], "```", "V2 REWRITE:", "```", v2.get(i) or "(none)", "```", ""]
    md += ["", "## The brief as sent (one row)", "", (OUT / "brief_as_sent.md").read_text(encoding="utf-8")]
    results = Path("output/da_glm_style") / f"{datetime.date.today().isoformat()}_jamie_brief{suffix}_results.md"
    results.write_text("\n".join(md) + "\n", encoding="utf-8")
    by_id = {r["id"]: r for r in rows}
    sample = [{"id": i, "system": by_id[i]["system"], "user": by_id[i]["user"], "original_trace": by_id[i]["reasoning"], "rewrite": t,
               "glm_trace": glm_by[i], "exemplar_ids": chosen[i]["rec"]["brief_examples"]["trace_ids"], "candidate": chosen[i]["rec"]["candidate"]} for i, t in new.items()]
    sample_path = Path("output/da_glm_style") / f"{datetime.date.today().isoformat()}_jamie_brief{suffix}_sample.json"
    sample_path.write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md[:30]))
    print(results, sample_path)


if __name__ == "__main__":
    fire.Fire({"smoke": smoke})
