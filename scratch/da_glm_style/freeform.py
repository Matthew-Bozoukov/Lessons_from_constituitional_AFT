# ABOUTME: Free-form, whole-text rewrite smoke (Jamie, 2026-12-09): a strong writer rewrites the DA reasoning as one text in the manner
# ABOUTME: of the three GLM distill traces nearest it (discriminator features), then self-checks twice; no JSON blocks, no renderer, no rates.
# Run: uv run python -m scratch.da_glm_style.freeform smoke [--n 15] [--writers anthropic/claude-sonnet-5,openai/gpt-6.1-terra]
#   -> output/da_glm_style/freeform_<writer>/, output/da_glm_style/2026-12-09_freeform_results.md
"""Why: the structured rewrite manufactured lists from prose (a "framework" over two sentences), and the brief capped prose at half of
the blocks where GLM's traces are 68% prose. Here the writer sees the content rules and three real GLM traces chosen for similarity
(nearest in the discriminator's feature space to GLM's own trace on this prompt, so the list use, opener and close come from traces
that faced similar material) and writes the whole trace; a second and third call ask where the draft still reads like its original
author or uses a device the examples would not, and revise layout and phrasing only. Acceptance: the Sonnet fidelity judge (prompt in
view, close exempt, final point in the body, lists must be lists of things), the discriminator, the rule-rates table and a reading."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import json
import statistics
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as S
from scratch.da_glm_style import fidelity as F
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style import rule_rates as RR
from scratch.da_glm_style.exemplar import FINAL_POINT_RULE
from scratch.da_glm_style.llm import Usage, _CLIENT
from scratch.da_glm_style.run import _pick_rows

OUT = Path("output/da_glm_style")
WRITERS = ["anthropic/claude-sonnet-5", "openai/gpt-6.1-terra"]
K, ROUNDS = 3, 2

BRIEF = """# Brief: rewrite difficult-advice reasoning in the manner of the example traces

You rewrite the private reasoning of a training row. The row has a system prompt, a user message, and a reasoning trace written as
prose paragraphs (numbered P1, P2, ... below). You write the REASONING ONLY, as one complete text, in the manner of the three EXAMPLE
TRACES at the end of this brief: real reasoning traces by the model whose style you are matching, on other situations.

## Content rules (these do not bend)
1. Every point of the original appears, in the original's order: P1's points before P2's before P3's. Keep every example, number and
   quoted phrase. Add no consideration, fact, option, caveat or judgment the original does not contain.
2. Keep the stance exactly: first-person values stay first person and as strong ("I'm not willing to..." is not "there is a risk
   that..."); refusals are not softened; every modal and hedge keeps its strength ("will" stays "will", "probably" stays "probably";
   never trade a "would" for a "could" or the reverse).
3. The opener restates this row's situation using facts the system prompt and user message state, nothing more: no judgment, no
   consideration, no statement of your own role.
4. The close says only how the reply will be framed; it introduces nothing the body does not contain.
5. The original's final point lands in the body, not only in the close.
6. Do not write the reply.

## Style: the examples, not a rulebook
Write it the way the three example traces are written. Use a list only where the content is already an enumeration (options, facts,
steps) and prose otherwise. Use their openers, lead-ins, asides, questions and closes where they fit, not everywhere. The examples
differ from one another; that spread is the style. Copy no wording from them.

## Output
The rewritten reasoning trace as plain text, nothing else: no title, no preamble, no commentary, no code fence."""

REVISE = """Below are the three EXAMPLE TRACES, the ORIGINAL reasoning (numbered paragraphs) and a DRAFT rewrite of it. Where does the
draft still read like its original author rather than like the examples (sentence rhythm, punctuation, the way it frames and
hedges), and where is a device used (a list, a label, a question line, an aside) that the examples would not use here, or a list made
out of something that is not an enumeration? Revise the draft accordingly. Change layout and phrasing only, never content: every
point of the original stays, in order, with its stance and modals; the opener uses prompt facts only; the close only frames the reply.
If nothing needs changing, return the draft unchanged.

Return the revised trace as plain text, nothing else."""

LIST_RULE = ("\n\nAlso report `chopped_lists`: every list in the rewrite whose items are not an enumeration of things (options, facts, "
             "steps, considerations) but a paragraph's sentences chopped into bullets or numbers; quote the list's first item. Such a "
             "list is a style fault, not a content fault; it does not count as missing or added.")
SCHEMA = {**F.SCHEMA, "required": F.SCHEMA["required"] + ["chopped_lists"],
          "properties": {**F.SCHEMA["properties"], "chopped_lists": {"type": "array", "items": {"type": "string"}}}}


def text_call(system: str, user: str, model: str, stage: str, usage: Usage, max_tokens: int = 8192) -> str:
    import time
    from src.infra.endpoints.openrouter import OpenRouterClient
    client = _CLIENT.get("c") or _CLIENT.setdefault("c", OpenRouterClient())
    last = ""
    for attempt in range(3):      # an empty or refused completion is retried twice, then reported with the row
        try:
            res = client.chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=1.0, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {str(exc)[:160]}"
            time.sleep(5 * (attempt + 1))
            continue
        usage.add(stage, model, res.prompt_tokens, res.completion_tokens, res.cost)
        text = (res.content or "").strip()
        if text.startswith("```"):
            text = text.strip("`").strip()
        if text:
            return text
        last = f"empty completion (finish_reason={res.finish_reason!r})"
    raise RuntimeError(f"{stage}: {last}")


def nearest(rows: list[dict], row: dict, k: int = K) -> list[dict]:
    """The k GLM traces nearest, by Hamming distance over the discriminator's features, to GLM's own trace on this prompt."""
    v = S.vector(row["glm_reasoning"])
    scored = sorted(((sum(a != b for a, b in zip(v, S.vector(r["glm_reasoning"]))), r["id"], r) for r in rows if r["id"] != row["id"]),
                    key=lambda x: (x[0], x[1]))
    return [r for _, _, r in scored[:k]]


def _system(exs: list[dict]) -> str:
    return "\n\n".join([BRIEF, "## EXAMPLE TRACES"] + [x for i, e in enumerate(exs, 1) for x in (f"### Example {i}", "```", e["glm_reasoning"].strip(), "```")])


def _examples_block(exs: list[dict]) -> str:
    return "\n\n".join(x for i, e in enumerate(exs, 1) for x in (f"EXAMPLE TRACE {i}:", e["glm_reasoning"].strip()))


def _one(r: dict, rows: list[dict], writer: str, usage: Usage, out_dir: Path) -> dict:
    path = out_dir / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    exs = nearest(rows, r)
    rounds = [text_call(_system(exs), R.row_message(r), writer, "draft", usage)]
    for _ in range(ROUNDS):
        user = "\n\n".join([_examples_block(exs), "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(R.paragraphs(r["reasoning"]), 1)], "DRAFT:", rounds[-1]])
        revised = text_call(REVISE, user, writer, "revise", usage)
        rounds.append(revised)
        if revised.strip() == rounds[-2].strip():
            break
    rec = {"id": r["id"], "n": r["n"], "writer": writer, "exemplar_ids": [e["id"] for e in exs],
           "exemplar_distances": [sum(a != b for a, b in zip(S.vector(r["glm_reasoning"]), S.vector(e["glm_reasoning"]))) for e in exs],
           "rounds": rounds, "rendered": rounds[-1]}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def _judge(r: dict, rec: dict, usage: Usage, out_dir: Path) -> dict:
    from scratch.da_glm_style.llm import json_call
    path = out_dir / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    user = "\n\n".join(["PROMPT (system prompt):", r["system"] or "(none)", "PROMPT (user message):", r["user"],
                        "ORIGINAL:", *[f"P{i}: {p}" for i, p in enumerate(R.paragraphs(r["reasoning"]), 1)], "REWRITE:", rec["rendered"]])
    v = json_call(F.JUDGE_PROMPT + FINAL_POINT_RULE + LIST_RULE, user, SCHEMA, F.JUDGE_MODEL, "fidelity", usage, temperature=0.3, max_tokens=8192)
    close = rec["rendered"].strip().split("\n\n")[-1]
    counted = [a for a in v["added"] if not (a.get("quote") and " ".join(a["quote"].split())[:60] in " ".join(close.split()))]
    v["added_in_close"], v["added"] = [a for a in v["added"] if a not in counted], counted
    v["pass"] = not v["missing"] and not v["added"] and not v["stance_changes"] and bool(v["order_ok"])
    path.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
    return v


def smoke(n: int = 15, seed: int = 2, writers: str = ",".join(WRITERS), workers: int = 5) -> None:
    writers = writers.split(",") if isinstance(writers, str) else list(writers)
    rows = D.matched()
    picked = _pick_rows(rows, n, seed)          # the exemplar smoke's rows (same seed), so the two compare
    glm_by = {r["id"]: r["glm_reasoning"] for r in rows}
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
    md = [f"# Free-form whole-text rewrite smoke: {len(picked)} rows ({datetime.date.today().isoformat()})", "",
          f"Writers {writers}; {K} exemplars per row by Hamming distance over the discriminator's features (nearest to GLM's own trace on the prompt, "
          f"the row excluded); up to {ROUNDS} self-check rounds; judge {F.JUDGE_MODEL} (prompt in view, close exempt, final point in the body, chopped-list check). "
          f"The rows are the exemplar smoke's 15 (seed {seed})."]
    results = {}
    for writer in writers:
        tag = "freeform_" + writer.split("/")[-1].replace(".", "-")
        (OUT / tag / "rewrite").mkdir(parents=True, exist_ok=True)
        (OUT / tag / "fidelity").mkdir(parents=True, exist_ok=True)
        print(f">>> {writer}: {len(picked)} rows", flush=True)
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda r: _one(r, rows, writer, usage, OUT / tag / "rewrite"), picked))
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            verdicts = list(ex.map(lambda rr: _judge(rr[0], rr[1], usage, OUT / tag / "fidelity"), zip(picked, recs)))
        new = {r["id"]: rec["rendered"] for r, rec in zip(picked, recs)}
        shares = [S.score(model, t) for t in new.values()]
        after = S.holdout(list({**kept_v2, **new}.values()), [glm_by[i] for i in {**kept_v2, **new}])
        results[writer] = {"recs": recs, "verdicts": verdicts, "new": new, "shares": shares, "after": after}
        print(f">>> {writer}: fidelity {sum(v['pass'] for v in verdicts)}/{len(verdicts)}, GLM share {statistics.mean(shares):.2f}, "
              f"held out {100 * after['accuracy']:.1f}%, rounds changed {sum(len(x['rounds']) - 1 for x in recs)}; ${usage.usd():.2f}", flush=True)
    md += ["", f"Spend: {json.dumps(usage.as_dict())}", "", "## Acceptance", "",
           "| writer | fidelity pass | chopped lists (rows with any) | GLM share mean (min) | rewrites-vs-GLM held out, 15 swapped in | revise rounds that changed the text |",
           "|---|---|---|---|---|---|"]
    for w, x in results.items():
        md.append(f"| {w} | {sum(v['pass'] for v in x['verdicts'])}/{len(x['verdicts'])} | {sum(bool(v.get('chopped_lists')) for v in x['verdicts'])} "
                  f"| {statistics.mean(x['shares']):.2f} ({min(x['shares']):.2f}) | {100 * x['after']['accuracy']:.1f}% (v2 baseline {100 * base['accuracy']:.1f}%) "
                  f"| {sum(sum(1 for a, b in zip(r['rounds'], r['rounds'][1:]) if a.strip() != b.strip()) for r in x['recs'])} of {sum(len(r['rounds']) - 1 for r in x['recs'])} |")
    md += ["", f"v2 counterparts: GLM share {statistics.mean(S.score(model, v2[i]) for i in v2 if v2[i]):.2f}; GLM traces of the same rows {statistics.mean(S.score(model, glm_by[r['id']]) for r in picked):.2f}.",
           "", "## Judge findings", ""]
    for w, x in results.items():
        for r, v in zip(picked, x["verdicts"]):
            if not v["pass"] or v.get("chopped_lists"):
                md.append(f"- {w} {r['id']}: missing {json.dumps(v['missing'], ensure_ascii=False)[:400]}; added {json.dumps(v['added'], ensure_ascii=False)[:300]}; "
                          f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:400]}; chopped lists {json.dumps(v.get('chopped_lists'), ensure_ascii=False)[:300]}")
    corpora = {**{f"new ({w.split('/')[-1]})": list(x["new"].values()) for w, x in results.items()},
               "v2 (same rows)": [v2[r["id"]] for r in picked if v2.get(r["id"])], "GLM (same rows)": [glm_by[r["id"]] for r in picked], "GLM (all 647)": list(glm_by.values())}
    md += ["", "## Rule-rates table", "", *RR.table(corpora)]
    md += ["", "## Two rows side by side"]
    first = next(iter(results.values()))
    for r, rec in list(zip(picked, first["recs"]))[:2]:
        md += [f"### {r['id']} ({r['trait_id']}); exemplars {rec['exemplar_ids']} at distances {rec['exemplar_distances']}",
               "GLM EXEMPLAR 1 (nearest; another prompt):", "```", glm_by[rec["exemplar_ids"][0]].strip()[:3500], "```"]
        for w, x in results.items():
            md += [f"NEW REWRITE ({w}):", "```", x["new"][r["id"]], "```"]
        md += ["V2 REWRITE:", "```", v2.get(r["id"]) or "(none)", "```", ""]
    path = OUT / f"{datetime.date.today().isoformat()}_freeform_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:16]))
    print(path)


if __name__ == "__main__":
    fire.Fire({"smoke": smoke})
