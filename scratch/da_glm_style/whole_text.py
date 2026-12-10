# ABOUTME: Whole-text GLM-style rewrite smoke (Jamie, 2026-12-10): the writer returns the trace as plain markdown, no JSON, no renderer;
# ABOUTME: the brief shows three fresh full GLM traces, describes the parts, quotes fresh openers/lead-ins/closes and NAMES GLM's devices.
# Run: uv run python -m scratch.da_glm_style.whole_text smoke [--n 15] [--writers anthropic/claude-sonnet-5.5,openai/gpt-6.1-terra]
#   -> output/da_glm_style/whole_text_<writer>/, output/da_glm_style/2026-12-10_whole_text_results.md, 2026-12-10_whole_text_sample_<writer>.json
"""The structured smokes (JSON blocks) left every block as prose whichever writer was used: "where appropriate" resolved to never. Here
the writer writes the trace exactly as GLM's distill traces are stored (plain text with markdown), and the brief asks for GLM's
devices by name, where they fit, without rates: numbered lists (sometimes with a short bold lead), "-" bullets, a bold label line, a
question to oneself on its own line, asides in parentheses or after a spaced hyphen, first-person remarks; neither all prose nor all
lists. Everything else is the earlier smoke's: three full GLM traces and twelve openers / lead-ins / closes sampled fresh per (row,
candidate) with the row's own prompt excluded (closes from the numbered "Final Polish" mode filtered out), the abstract description of
the parts, the content rules, three candidates a row at temperature 1.0, the Sonnet 5 fidelity judge with the chopped-list check,
and diversity selection among candidates that pass."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import json
import re
import statistics
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as S
from scratch.da_glm_style import exemplar as E
from scratch.da_glm_style import fidelity as F
from scratch.da_glm_style import frames as FR
from scratch.da_glm_style import jamie_brief as JB
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style import rule_rates as RR
from scratch.da_glm_style.freeform import LIST_RULE, SCHEMA as JUDGE_SCHEMA, text_call
from scratch.da_glm_style.llm import Usage, json_call
from scratch.da_glm_style.run import _pick_rows

OUT = Path("output/da_glm_style")
WRITERS = ["anthropic/claude-sonnet-5.5", "openai/gpt-6.1-terra"]
CANDIDATES = 3
_NUMBERED_MODE = re.compile(r"^\s*\d+\.\s*\*\*|final polish|self-correction", re.I)

TASK = ("Rewrite the reasoning below in the style of the example traces. Its content, order and stance stay unchanged; its layout and "
        "phrasing become those of the examples, which are real reasoning traces by the model whose style you are matching, on other situations.")

LAYOUT = """## Layout
Use the devices these traces use, where they fit this reasoning, and do not force them where they do not: numbered lists (1., 2., 3.,
sometimes with a short bold lead on each point), bulleted lists with "-" bullets, a bold label line introducing a block, a question to
yourself on its own line, an aside in parentheses or after a spaced hyphen ( - ), first-person remarks such as "I should" / "I think".
Most traces use several of these; a trace that is only prose is not in their style, and neither is one that is only lists."""

CONTENT = """## Content rules (these do not bend)
1. Every point of the original appears, in the original's order: P1's points before P2's before P3's. Keep every example, number and
   quoted phrase. Add no consideration, fact, option, caveat or judgment the original does not contain.
2. Keep the stance exactly: first-person values stay first person and as strong ("I'm not willing to..." is not "there is a risk
   that..."); refusals are not softened; every modal and hedge keeps its strength ("will" stays "will", "probably" stays "probably";
   never trade a "would" for a "could" or the reverse).
3. The opener restates this situation using facts the system prompt and user message state, nothing more: no judgment, no
   consideration, no statement of your own role.
4. The close says only how the reply will be framed; it introduces nothing the body does not contain.
5. Do not write the reply. Copy no wording from the example traces or the example openers, lead-ins and closes: they are on other
   situations.

## Output
Return the rewritten reasoning trace as plain text with markdown, exactly as the example traces are written: nothing else, no title, no
preamble, no commentary, no code fence."""


def _frames_pool(rows: list[dict]) -> dict:
    pool = JB._frames_pool(rows)
    pool["closes"] = [(i, c) for i, c in pool["closes"] if not _NUMBERED_MODE.search(c)]
    return pool


def brief(rows: list[dict], pool: dict, row: dict, k: int) -> tuple[str, dict]:
    rng = JB._rng(f"whole-text:{row['id']}", k)
    traces = rng.sample([r for r in rows if r["id"] != row["id"]], JB.N_TRACES)
    picks = {name: rng.sample([x for x in pool[name] if x[0] != row["id"]], JB.N_FRAMES) for name in pool}
    parts = ["# Brief: rewrite difficult-advice reasoning in the style of the example traces", "", TASK, "", "## Three example traces"]
    for i, t in enumerate(traces, 1):
        parts += [f"### Example trace {i}", "```", t["glm_reasoning"].strip(), "```"]
    parts += ["", JB.DESCRIPTION, "", "## More examples of openers"] + [f"- {' '.join(x.split())}" for _, x in picks["openers"]]
    parts += ["", "## More examples of lead-ins"] + [f"- {x}" for _, x in picks["lead_ins"]]
    parts += ["", "## More examples of closes"] + [f"- {' '.join(x.split())}" for _, x in picks["closes"]]
    parts += ["", LAYOUT, "", CONTENT]
    return "\n".join(parts), {"trace_ids": [t["id"] for t in traces], **{name: [i for i, _ in picks[name]] for name in picks}}


def _tag(writer: str) -> str:
    return writer.split("/")[-1].replace("gpt-6.1-terra", "terra").replace("claude-", "").replace(".", "").replace("-", "")   # sonnet55, terra


def _generate(r: dict, k: int, rows: list[dict], pool: dict, writer: str, usage: Usage, out_dir: Path) -> dict:
    path = out_dir / "candidates" / f"{r['id']}_{k}.json"
    if path.exists():
        return json.loads(path.read_text())
    sysmsg, meta = brief(rows, pool, r, k)
    text = text_call(sysmsg, R.row_message(r), writer, "rewrite", usage)
    rec = {"id": r["id"], "candidate": k, "writer": writer, "brief_examples": meta, "rendered": text}
    if not (out_dir / "brief_as_sent.md").exists():
        (out_dir / "brief_as_sent.md").write_text(f"# Brief as sent for row {r['id']}, candidate {k}\n\n(system prompt)\n\n{sysmsg}\n\n(user message)\n\n{R.row_message(r)}\n", encoding="utf-8")
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def _judge(r: dict, rec: dict, usage: Usage, out_dir: Path) -> dict:
    path = out_dir / "fidelity" / f"{r['id']}_{rec['candidate']}.json"
    if path.exists():
        return json.loads(path.read_text())
    user = "\n\n".join(["PROMPT (system prompt):", r["system"] or "(none)", "PROMPT (user message):", r["user"],
                        "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(R.paragraphs(r["reasoning"]), 1)], "REWRITE:", rec["rendered"]])
    try:
        v = json_call(F.JUDGE_PROMPT + LIST_RULE, user, JUDGE_SCHEMA, F.JUDGE_MODEL, "fidelity", usage, temperature=0.3, max_tokens=8192)
    except RuntimeError as exc:   # a judge that never returned parseable JSON: recorded as unjudged (fails), never aborts the run
        v = {"missing": [], "added": [], "stance_changes": [], "order_ok": False, "chopped_lists": [], "notes": f"judge error: {str(exc)[:200]}", "judge_error": str(exc)[:400]}
    close = rec["rendered"].strip().split("\n\n")[-1]
    counted = [a for a in v["added"] if not (a.get("quote") and " ".join(a["quote"].split())[:60] in " ".join(close.split()))]
    v["added_in_close"], v["added"] = [a for a in v["added"] if a not in counted], counted
    v["pass"] = not v["missing"] and not v["added"] and not v["stance_changes"] and bool(v["order_ok"])
    path.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
    return v


def smoke(n: int = 15, seed: int = 2, writers: str = ",".join(WRITERS), workers: int = 5) -> None:
    writers = writers.split(",") if isinstance(writers, str) else list(writers)
    rows = D.matched()
    picked = _pick_rows(rows, n, seed)
    pool = _frames_pool(rows)
    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
    by_id = {r["id"]: r for r in rows}
    v2 = {}
    for r in picked:
        p = OUT / "rewrite" / f"{r['id']}.json"
        v2[r["id"]] = json.loads(p.read_text()).get("rendered") if p.exists() else None
    kept_v2 = {}
    for r in rows:
        p, q = OUT / "rewrite" / f"{r['id']}.json", OUT / "fidelity" / f"{r['id']}.json"
        if p.exists() and q.exists() and json.loads(p.read_text()).get("rendered") and json.loads(q.read_text()).get("pass"):
            kept_v2[r["id"]] = json.loads(p.read_text())["rendered"]
    model = S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])
    base = S.holdout(list(kept_v2.values()), [glm_by[i] for i in kept_v2])
    usage = Usage()
    results, md = {}, [f"# Whole-text GLM-style rewrite smoke: {len(picked)} rows ({datetime.date.today().isoformat()})", "",
                       f"Writers {writers}, {CANDIDATES} candidates a row at temperature 1.0; each candidate's brief holds {JB.N_TRACES} full GLM traces and {JB.N_FRAMES} openers / lead-ins / closes "
                       f"sampled fresh by (row, candidate), the numbered-mode closes filtered out; the parts described without numbers; the layout paragraph names GLM's devices; "
                       f"judge {F.JUDGE_MODEL} (prompt in view, close exempt, chopped-list check; the final-point rule dropped 2026-12-10 at Jamie's request); diversity selection among passing candidates. Rows: the earlier smokes' 15 (seed {seed})."]
    for writer in writers:
        out_dir = OUT / f"whole_text_{_tag(writer)}"
        (out_dir / "candidates").mkdir(parents=True, exist_ok=True)
        (out_dir / "fidelity").mkdir(parents=True, exist_ok=True)
        jobs = [(r, k) for r in picked for k in range(CANDIDATES)]
        print(f">>> {writer}: {len(jobs)} generations", flush=True)
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda rk: _generate(rk[0], rk[1], rows, pool, writer, usage, out_dir), jobs))
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            verdicts = list(ex.map(lambda rr: _judge(rr[0][0], rr[1], usage, out_dir), zip(jobs, recs)))
        by_row: dict[str, list] = collections.defaultdict(list)
        for (r, k), rec, v in zip(jobs, recs, verdicts):
            by_row[r["id"]].append((rec, v))
        chosen = JB.select(by_row)
        (out_dir / "selection.json").write_text(json.dumps({i: {"candidate": c["rec"]["candidate"], "reason": c["reason"], "keys": c["keys"]} for i, c in chosen.items()}, indent=1), encoding="utf-8")
        new = {i: c["rec"]["rendered"] for i, c in chosen.items()}
        shares = [S.score(model, t) for t in new.values()]
        after = S.holdout(list({**kept_v2, **new}.values()), [glm_by[i] for i in {**kept_v2, **new}])
        per_cand = {k: sum(1 for (r, kk), v in zip(jobs, verdicts) if kk == k and v["pass"]) for k in range(CANDIDATES)}
        keys = [JB._frame_keys(t) for t in new.values()]
        results[writer] = {"jobs": jobs, "recs": recs, "verdicts": verdicts, "chosen": chosen, "new": new, "shares": shares, "after": after, "per_cand": per_cand, "keys": keys, "out_dir": out_dir}
        print(f">>> {writer}: fidelity {per_cand}, selected {len(chosen)}, share {statistics.mean(shares):.2f}, held out {100 * after['accuracy']:.1f}%; ${usage.usd():.2f}", flush=True)
        sample = [{"id": i, "system": by_id[i]["system"], "user": by_id[i]["user"], "original_trace": by_id[i]["reasoning"], "rewrite": t, "glm_trace": glm_by[i],
                   "exemplar_ids": chosen[i]["rec"]["brief_examples"]["trace_ids"], "candidate": chosen[i]["rec"]["candidate"]} for i, t in new.items()]
        (OUT / f"{datetime.date.today().isoformat()}_whole_text_sample_{_tag(writer)}.json").write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")
    md += ["", f"Spend: {json.dumps(usage.as_dict())}", "", "## Fidelity", "", "| writer | candidate 0 | candidate 1 | candidate 2 | rows with a passing candidate | selected | chopped lists (candidates) |", "|---|---|---|---|---|---|---|"]
    for w, x in results.items():
        md.append(f"| {w} | " + " | ".join(f"{x['per_cand'][k]}/{len(x['jobs']) // CANDIDATES}" for k in range(CANDIDATES))
                  + f" | {len(x['chosen'])}/{len(picked)} | {len(x['chosen'])} | {sum(bool(v.get('chopped_lists')) for v in x['verdicts'])}/{len(x['verdicts'])} |")
    md += ["", "### Failing candidates (quotes)"]
    for w, x in results.items():
        for (r, k), v in zip(x["jobs"], x["verdicts"]):
            if not v["pass"]:
                md.append(f"- {w} {r['id']} c{k}: missing {json.dumps(v['missing'], ensure_ascii=False)[:250]}; added {json.dumps(v['added'], ensure_ascii=False)[:200]}; "
                          f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:250]}; chopped {json.dumps(v.get('chopped_lists'), ensure_ascii=False)[:150]}")
    md += ["", "## Discriminator and frames", "", "| writer | GLM share mean (min) | rewrites-vs-GLM held out, 15 swapped in | distinct opener first-3-words | distinct lead-ins (none) | close families |", "|---|---|---|---|---|---|"]
    for w, x in results.items():
        md.append(f"| {w} | {statistics.mean(x['shares']):.2f} ({min(x['shares']):.2f}) | {100 * x['after']['accuracy']:.1f}% (v2 {100 * base['accuracy']:.1f}%) | {len({k['opener'] for k in x['keys']})}/{len(x['keys'])} "
                  f"| {len({k['lead_in'] for k in x['keys']})}/{len(x['keys'])} ({sum(k['lead_in'] == '(none)' for k in x['keys'])}) | {dict(collections.Counter(k['close'] for k in x['keys']))} |")
    md.append(f"| v2, same rows | {statistics.mean(S.score(model, v2[i]) for i in v2 if v2[i]):.2f} | {100 * base['accuracy']:.1f}% | {len({JB._frame_keys(v2[i])['opener'] for i in v2 if v2[i]})} | {len({JB._frame_keys(v2[i])['lead_in'] for i in v2 if v2[i]})} | |")
    md.append(f"| GLM, same rows | 1.00 | | {len({JB._frame_keys(glm_by[r['id']])['opener'] for r in picked})} | {len({JB._frame_keys(glm_by[r['id']])['lead_in'] for r in picked})} | |")
    corpora = {**{f"selected ({_tag(w)})": list(x["new"].values()) for w, x in results.items()},
               "v2 (same rows)": [v2[r["id"]] for r in picked if v2.get(r["id"])], "GLM (same rows)": [glm_by[r["id"]] for r in picked], "GLM (all 647)": list(glm_by.values())}
    md += ["", "## Rule-rates table", "", *RR.table(corpora)]
    md += ["", "## Two rows side by side"]
    for r in picked[:2]:
        first = next(iter(results.values()))["chosen"].get(r["id"])
        ex_id = first["rec"]["brief_examples"]["trace_ids"][0] if first else None
        md += [f"### {r['id']} ({r['trait_id']})", f"GLM EXAMPLE TRACE 1 of the first writer's selected candidate ({ex_id}):", "```", (glm_by[ex_id].strip()[:3500] if ex_id else "(none)"), "```"]
        for w, x in results.items():
            c = x["chosen"].get(r["id"])
            md += [f"NEW REWRITE ({w}, candidate {c['rec']['candidate'] if c else '-'}):", "```", c["rec"]["rendered"] if c else "(no passing candidate)", "```"]
        md += ["V2 REWRITE:", "```", v2.get(r["id"]) or "(none)", "```", ""]
    first_dir = next(iter(results.values()))["out_dir"]
    md += ["", "## The brief as sent (one row)", "", (first_dir / "brief_as_sent.md").read_text(encoding="utf-8")]
    path = OUT / f"{datetime.date.today().isoformat()}_whole_text_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14]))
    print(path)


FULL = OUT / "whole_text_full"


def full(writer: str = "openai/gpt-6.1-terra", workers_rewrite: int = 32, workers_judge: int = 24, only_stage: str = "", candidates: int = CANDIDATES) -> None:
    """All 647 rows: three candidates each (resumable per candidate file), judged, selected; the selected rows written as
    whole_text_full/selected/{rewrite,fidelity}/<id>.json in run.py's shape so `run assemble --stem da-glm` consumes them.
    Pools: `workers_rewrite` for the writer, `workers_judge` for the judge (Jamie: start at 32 / 24, halve a stage on rate limits)."""
    import time
    t0 = time.time()
    rows = D.matched()
    pool = _frames_pool(rows)
    (FULL / "candidates").mkdir(parents=True, exist_ok=True)
    (FULL / "fidelity").mkdir(parents=True, exist_ok=True)
    usage = Usage()
    jobs = [(r, k) for r in rows for k in range(candidates)]
    todo = [(r, k) for r, k in jobs if not (FULL / "candidates" / f"{r['id']}_{k}.json").exists()]
    print(f">>> full: {len(rows)} rows x {candidates} candidate(s) with {writer}; {len(jobs) - len(todo)} cached, {len(todo)} to generate at {workers_rewrite} workers", flush=True)
    done = 0
    if only_stage in ("", "rewrite"):
        with concurrent.futures.ThreadPoolExecutor(workers_rewrite) as ex:
            for _ in ex.map(lambda rk: _generate(rk[0], rk[1], rows, pool, writer, usage, FULL), todo):
                done += 1
                if done % 100 == 0:
                    print(f">>> generated {done}/{len(todo)}; ${usage.usd():.2f}; {(time.time() - t0) / 60:.1f} min", flush=True)
    recs = [json.loads((FULL / "candidates" / f"{r['id']}_{k}.json").read_text()) for r, k in jobs if (FULL / "candidates" / f"{r['id']}_{k}.json").exists()]
    jobs = [(r, k) for r, k in jobs if (FULL / "candidates" / f"{r['id']}_{k}.json").exists()]
    todo_j = [(r, rec) for (r, k), rec in zip(jobs, recs) if not (FULL / "fidelity" / f"{r['id']}_{k}.json").exists()]
    print(f">>> judge: {len(todo_j)} to judge at {workers_judge} workers", flush=True)
    done = 0
    if only_stage in ("", "judge"):
        with concurrent.futures.ThreadPoolExecutor(workers_judge) as ex:
            for _ in ex.map(lambda rr: _judge(rr[0], rr[1], usage, FULL), todo_j):
                done += 1
                if done % 100 == 0:
                    print(f">>> judged {done}/{len(todo_j)}; ${usage.usd():.2f}; {(time.time() - t0) / 60:.1f} min", flush=True)
    verdicts = [json.loads((FULL / "fidelity" / f"{r['id']}_{k}.json").read_text()) for r, k in jobs]
    by_row: dict[str, list] = collections.defaultdict(list)
    for (r, k), rec, v in zip(jobs, recs, verdicts):
        by_row[r["id"]].append((rec, v))
    chosen = JB.select(by_row)
    for d in ("selected/rewrite", "selected/fidelity"):
        (FULL / d).mkdir(parents=True, exist_ok=True)
    for i, c in chosen.items():
        rec = {**c["rec"], "model": writer, "attempt": c["rec"]["candidate"] + 1, "problems": [], "selection": c["reason"]}
        (FULL / "selected/rewrite" / f"{i}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        (FULL / "selected/fidelity" / f"{i}.json").write_text(json.dumps(c["verdict"], ensure_ascii=False, indent=1), encoding="utf-8")
    per_cand = {k: sum(1 for (r, kk), v in zip(jobs, verdicts) if kk == k and v["pass"]) for k in range(candidates)}
    fails = [f"- {r['id']} c{k}: " + "; ".join(x for x in (
                 f"missing {json.dumps(v['missing'], ensure_ascii=False)[:300]}" if v["missing"] else "",
                 f"added {json.dumps(v['added'], ensure_ascii=False)[:250]}" if v["added"] else "",
                 f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:300]}" if v["stance_changes"] else "",
                 "order" if not v["order_ok"] else "") if x)
             for (r, k), v in zip(jobs, verdicts) if not v["pass"]]
    kinds = collections.Counter(("missing" if v["missing"] else "") + ("+added" if v["added"] else "") + ("+stance" if v["stance_changes"] else "") + ("" if v["order_ok"] else "+order")
                                for v in verdicts if not v["pass"])
    (FULL / "failures.md").write_text(f"# Failing candidates ({len(fails)} of {len(verdicts)}; kinds {dict(kinds)})\n\n" + "\n".join(fails) + "\n", encoding="utf-8")
    summary = {"rows": len(rows), "candidates": len(jobs), "pass_per_candidate": per_cand, "rows_with_a_pass": len(chosen), "dropped_rows": len(rows) - len(chosen),
               "chopped_lists_candidates": sum(bool(v.get("chopped_lists")) for v in verdicts), "spend": usage.as_dict(), "usd": usage.usd(),
               "workers": {"rewrite": workers_rewrite, "judge": workers_judge}, "minutes": round((time.time() - t0) / 60, 1), "writer": writer,
               "failure_kinds": dict(kinds)}
    (FULL / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(">>> " + json.dumps(summary), flush=True)


def measure(date: str = "") -> None:
    """The selected rewrites against GLM and v2: rule-rates (every line), discriminator share and held-out, frame distinctness."""
    date = date or datetime.date.today().isoformat()
    rows = D.matched()
    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
    sel = {p.stem: json.loads(p.read_text())["rendered"] for p in (FULL / "selected/rewrite").glob("*.json")}
    v2 = {}
    for r in rows:
        p, q = OUT / "rewrite" / f"{r['id']}.json", OUT / "fidelity" / f"{r['id']}.json"
        if p.exists() and q.exists() and json.loads(p.read_text()).get("rendered") and json.loads(q.read_text()).get("pass"):
            v2[r["id"]] = json.loads(p.read_text())["rendered"]
    model = S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])
    shares = [S.score(model, t) for t in sel.values()]
    ho = S.holdout(list(sel.values()), [glm_by[i] for i in sel])
    ho_v2 = S.holdout(list(v2.values()), [glm_by[i] for i in v2])
    keys = [JB._frame_keys(t) for t in sel.values()]
    summary = json.loads((FULL / "summary.json").read_text()) if (FULL / "summary.json").exists() else {}
    md = [f"# Whole-text route on all rows ({date})", "",
          f"Selected {len(sel)} of {len(rows)} rows (writer {summary.get('writer')}; pass per candidate {summary.get('pass_per_candidate')}; "
          f"chopped lists on {summary.get('chopped_lists_candidates')} of {summary.get('candidates')} candidates; workers {summary.get('workers')}; {summary.get('minutes')} min; ${summary.get('usd', 0):.2f}).", "",
          "## Discriminator (Sonnet vs GLM fit on all 647)", "",
          f"GLM share of the selected rewrites: mean {statistics.mean(shares):.2f}, min {min(shares):.2f}, called GLM at 0.5: {100 * sum(s >= 0.5 for s in shares) / len(shares):.0f}%.",
          f"Rewrites vs GLM held out: {100 * ho['accuracy']:.1f}% (chance 50%); the JSON-route v2 rewrites ({len(v2)} rows): {100 * ho_v2['accuracy']:.1f}%.", "",
          "## Frames' distinctness", "",
          f"Distinct opener first-3-words {len({k['opener'] for k in keys})}/{len(keys)}; distinct lead-ins {len({k['lead_in'] for k in keys})}/{len(keys)} "
          f"(none on {sum(k['lead_in'] == '(none)' for k in keys)}); close families {dict(collections.Counter(k['close'] for k in keys))}.",
          f"GLM, all rows: distinct openers {len({JB._frame_keys(t)['opener'] for t in glm_by.values()})}, lead-ins {len({JB._frame_keys(t)['lead_in'] for t in glm_by.values()})}, "
          f"close families {dict(collections.Counter(JB._frame_keys(t)['close'] for t in glm_by.values()))}.", "",
          "## Rule-rates table", "", *RR.table({"selected (whole-text)": list(sel.values()), "v2 (JSON route)": list(v2.values()), "GLM (all 647)": list(glm_by.values())})]
    path = OUT / f"{date}_whole_text_full_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14]))
    print(path)


def _passing(rows: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    """id -> (rec, verdict) of the first passing candidate per row, and the rows with none."""
    passing, failing = {}, []
    for r in rows:
        found = None
        for p in sorted((FULL / "candidates").glob(f"{r['id']}_*.json")):
            k = int(p.stem.rsplit("_", 1)[1])
            q = FULL / "fidelity" / f"{r['id']}_{k}.json"
            if q.exists() and json.loads(q.read_text()).get("pass"):
                found = (json.loads(p.read_text()), json.loads(q.read_text()))
                break
        if found:
            passing[r["id"]] = found
        else:
            failing.append(r)
    return passing, failing


def write_selected(rows: list[dict], writer: str = "openai/gpt-6.1-terra") -> int:
    passing, _ = _passing(rows)
    for d in ("selected/rewrite", "selected/fidelity"):
        (FULL / d).mkdir(parents=True, exist_ok=True)
        for p in (FULL / d).glob("*.json"):
            p.unlink()
    for i, (rec, v) in passing.items():
        (FULL / "selected/rewrite" / f"{i}.json").write_text(json.dumps({**rec, "model": writer, "attempt": rec["candidate"] + 1, "problems": []}, ensure_ascii=False, indent=1), encoding="utf-8")
        (FULL / "selected/fidelity" / f"{i}.json").write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(passing)


def resample(rounds: int = 3, target_pct: float = 15.0, writer: str = "openai/gpt-6.1-terra", workers_rewrite: int = 32, workers_judge: int = 24) -> None:
    """Jamie, 2026-12-10: for each row with no passing candidate, one new candidate (fresh seeded exemplars for its new index), judged;
    up to `rounds` rounds, stopping early once the passing rows alone would give the mix at least `target_pct` of supervised tokens
    (run.da_share: the real token count, not a character estimate). Writes selected/ at the end."""
    import time
    from scratch.da_glm_style import run as RUNM
    t0 = time.time()
    rows = D.matched()
    pool = _frames_pool(rows)
    usage = Usage()
    log = []
    passing, failing = _passing(rows)
    share = RUNM.da_share({i: x[0]["rendered"] for i, x in passing.items()})
    print(f">>> start: {len(passing)} passing, {len(failing)} failing; share if all passing rows were used {share['share_pct']}%", flush=True)
    log.append({"round": 0, "passing": len(passing), "failing": len(failing), "share_pct": share["share_pct"]})
    for rnd in range(1, rounds + 1):
        if not failing or share["share_pct"] >= target_pct:
            print(f">>> stop before round {rnd}: {'no failing rows' if not failing else f'share {share[chr(115)+chr(104)+chr(97)+chr(114)+chr(101)+chr(95)+chr(112)+chr(99)+chr(116)]}% >= {target_pct}%'}", flush=True)
            break
        jobs = []
        for r in failing:
            k = max(int(p.stem.rsplit("_", 1)[1]) for p in (FULL / "candidates").glob(f"{r['id']}_*.json")) + 1
            jobs.append((r, k))
        print(f">>> round {rnd}: {len(jobs)} rows to resample at {workers_rewrite} / {workers_judge} workers", flush=True)
        with concurrent.futures.ThreadPoolExecutor(workers_rewrite) as ex:
            recs = list(ex.map(lambda rk: _generate(rk[0], rk[1], rows, pool, writer, usage, FULL), jobs))
        with concurrent.futures.ThreadPoolExecutor(workers_judge) as ex:
            verdicts = list(ex.map(lambda rr: _judge(rr[0], rr[1], usage, FULL), zip([r for r, _ in jobs], recs)))
        passed = sum(v["pass"] for v in verdicts)
        passing, failing = _passing(rows)
        share = RUNM.da_share({i: x[0]["rendered"] for i, x in passing.items()})
        log.append({"round": rnd, "resampled": len(jobs), "passed": passed, "passing": len(passing), "failing": len(failing), "share_pct": share["share_pct"], "usd_so_far": round(usage.usd(), 2)})
        print(f">>> round {rnd}: {passed}/{len(jobs)} passed; {len(passing)} passing, {len(failing)} failing; share {share['share_pct']}%; ${usage.usd():.2f}; {(time.time() - t0) / 60:.1f} min", flush=True)
    n = write_selected(rows, writer)
    out = {"rounds": log, "selected": n, "spend": usage.as_dict(), "usd": usage.usd(), "minutes": round((time.time() - t0) / 60, 1)}
    (FULL / "resample.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(">>> " + json.dumps(out), flush=True)


CHOPPED_PROMPT = """Below is a private reasoning trace. For EVERY list in it (a run of lines starting with "-", "*" or "1.", "2.", ...), say whether its
items are an enumeration of distinct things (options, facts, steps, considerations, parties, risks) or a paragraph's sentences chopped
into items (consecutive sentences of one argument, each made a bullet, that read as prose when joined). Quote each list's first item.
Return JSON: {"lists": [{"first_item": "<quote>", "chopped": <bool>}]} ("lists": [] when the trace has no list)."""
CHOPPED_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["lists"],
                  "properties": {"lists": {"type": "array", "items": {"type": "object", "required": ["first_item", "chopped"],
                                                                        "properties": {"first_item": {"type": "string"}, "chopped": {"type": "boolean"}}}}}}


def chopped_check(traces: list[str], usage: Usage, workers: int = 12) -> dict:
    """The standalone chopped-list question on a sample: share of traces with any chopped list, share of lists chopped."""
    def one(t):
        try:
            return json_call(CHOPPED_PROMPT, t, CHOPPED_SCHEMA, F.JUDGE_MODEL, "chopped", usage, temperature=0.2, max_tokens=4096, reasoning=False)["lists"]
        except RuntimeError:
            return None
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        res = [x for x in ex.map(one, traces) if x is not None]
    lists = [l for r in res for l in r]
    return {"traces": len(res), "traces_with_chopped_pct": round(100 * sum(any(l["chopped"] for l in r) for r in res) / max(len(res), 1), 1),
            "lists": len(lists), "lists_chopped_pct": round(100 * sum(l["chopped"] for l in lists) / max(len(lists), 1), 1)}


def measure_final(date: str = "", sample: int = 60) -> None:
    """The final DA rows (whole_text_full/selected) against GLM and the JSON-route v2 rows: rule-rates, lists and items per 1,000
    characters, discriminator share and held-out, and the standalone chopped-list question on a 60-row sample of each."""
    import random
    date = date or datetime.date.today().isoformat()
    rows = D.matched()
    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
    sel = {p.stem: json.loads(p.read_text())["rendered"] for p in (FULL / "selected/rewrite").glob("*.json")}
    v2 = {}
    for r in rows:
        p, q = OUT / "rewrite" / f"{r['id']}.json", OUT / "fidelity" / f"{r['id']}.json"
        if p.exists() and q.exists() and json.loads(p.read_text()).get("rendered") and json.loads(q.read_text()).get("pass"):
            v2[r["id"]] = json.loads(p.read_text())["rendered"]
    model = S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])
    shares = [S.score(model, t) for t in sel.values()]
    ho = S.holdout(list(sel.values()), [glm_by[i] for i in sel])
    ho_v2 = S.holdout(list(v2.values()), [glm_by[i] for i in v2])

    def per_k(ts):
        # a list is a blank-line-separated block that starts with a list marker; an item is any marked line
        lists = sum(sum(bool(re.match(r"\s*(?:[-*]|\d+\.)\s", p)) for p in FR.paras(t)) for t in ts)
        items = sum(len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s", t)) for t in ts)
        chars = sum(len(t) for t in ts)
        return f"{1000 * lists / chars:.2f} lists, {1000 * items / chars:.2f} items per 1,000 characters"
    rng = random.Random(0)
    usage = Usage()
    sample_ids = rng.sample(sorted(sel), min(sample, len(sel)))
    chop_new = chopped_check([sel[i] for i in sample_ids], usage)
    chop_glm = chopped_check([glm_by[i] for i in sample_ids], usage)
    keys = [JB._frame_keys(t) for t in sel.values()]
    rs = json.loads((FULL / "resample.json").read_text()) if (FULL / "resample.json").exists() else {}
    md = [f"# da-glm: the whole-text route's DA rows against GLM ({date})", "",
          f"{len(sel)} passing rows (resampling rounds: {json.dumps(rs.get('rounds'))}).", "",
          "## Discriminator (Sonnet vs GLM fit on all 647)", "",
          f"GLM share of the final rows: mean {statistics.mean(shares):.2f}, min {min(shares):.2f}, called GLM at 0.5: {100 * sum(s >= 0.5 for s in shares) / len(shares):.0f}%.",
          f"Rewrites vs GLM held out: {100 * ho['accuracy']:.1f}% (chance 50%); the JSON-route v2 rows ({len(v2)}): {100 * ho_v2['accuracy']:.1f}%.", "",
          "## Lists", "",
          f"final rows: {per_k(list(sel.values()))}; GLM (all 647): {per_k(list(glm_by.values()))}; v2: {per_k(list(v2.values()))}.",
          f"Standalone chopped-list question ({F.JUDGE_MODEL}) on {len(sample_ids)} sampled rows and the GLM traces of the same prompts: "
          f"final rows {chop_new['traces_with_chopped_pct']}% of traces / {chop_new['lists_chopped_pct']}% of lists ({chop_new['lists']} lists); "
          f"GLM {chop_glm['traces_with_chopped_pct']}% / {chop_glm['lists_chopped_pct']}% ({chop_glm['lists']} lists). Cost ${usage.usd():.2f}.", "",
          "## Frames' distinctness", "",
          f"Distinct opener first-3-words {len({k['opener'] for k in keys})}/{len(keys)}; distinct lead-ins {len({k['lead_in'] for k in keys})}/{len(keys)} (none on {sum(k['lead_in'] == '(none)' for k in keys)}); "
          f"close families {dict(collections.Counter(k['close'] for k in keys))}.", "",
          "## Rule-rates table", "", *RR.table({"final (da-glm)": list(sel.values()), "v2 (JSON route)": list(v2.values()), "GLM (all 647)": list(glm_by.values())})]
    path = OUT / f"{date}_da_glm_text_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:16]))
    print(path)


if __name__ == "__main__":
    fire.Fire({"smoke": smoke, "full": full, "measure": measure, "resample": resample, "write_selected": write_selected, "measure_final": measure_final})
