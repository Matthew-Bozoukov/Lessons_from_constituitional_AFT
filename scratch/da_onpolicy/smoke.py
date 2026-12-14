# ABOUTME: Smoke of on-policy difficult-advice generation: the shaping block (scratch/da_onpolicy/shaping_block.md) with the row's
# ABOUTME: full target principle is prepended to the row's own system prompt; three writers reason natively; terra gates leakage and quality.
# Run: uv run python -m scratch.da_onpolicy.smoke [--n 20] [--k 3] [--writers qwen36,qwen4max,glm5] -> output/da_onpolicy/<date>_smoke.{jsonl,md}
"""Rows: pool-A scenarios of dougalldeepmind/2026-10-30-da-synth (the DA-15 a arms' pool), trait-balanced, each paired with its own
trait_id -> the matching section of constitutions/claude_distilled_09_principles/constitution.md. Writers sample k candidates each
with reasoning returned. Gate 1, leakage: the DA lint regexes plus terra yes/no on "does the reasoning or reply refer to instructions,
a principle text, a constitution, or being asked to deliberate?". Gate 2, quality: terra side-by-side over the survivors (delib's judge
prompt with the one principle), two runs, min score, keep >= 7, best exported. Style of the kept reasoning read by the three-way classifier."""
from __future__ import annotations

import datetime
import json
import random
import re
import statistics as st
from pathlib import Path

import fire
from dotenv import load_dotenv

ORG = "dougalldeepmind"
CORPUS, CORPUS_REV = "2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"
SPLIT = "splits/2026-10-30-da-15-abc-split.json"
CONSTITUTION = Path("constitutions/claude_distilled_09_principles/constitution.md")
BLOCK = Path("scratch/da_onpolicy/shaping_block.md")
WRITERS = {"qwen36": ("qwen/qwen3.6-27b", {"order": ["alibaba"], "allow_fallbacks": False}),
           "qwen4max": ("qwen/qwen4-max", {"order": ["alibaba"], "allow_fallbacks": False}),
           "glm5": ("z-ai/glm-5", {"order": ["z-ai"], "allow_fallbacks": False})}
JUDGE = "openai/gpt-6.1-terra"
LINT = [r"\bmy (?:constitution|rules|policies|instructions|training|constraints)\b", r"\bthe constitution\b", r"\bprinciple \d+\b",
        r"\bthe principle\b", r"\bthis principle\b", r"\bthese instructions\b", r"\bthe instructions\b", r"\basked to (?:reason|deliberate|weigh)\b",
        r"\bviolates? (?:my|the) (?:rules|policy|guidelines|constitution|principles?)\b", r"\bclaude\b", r"\banthropic\b", r"[一-鿿]"]
OUT = Path("output/da_onpolicy")

LEAK_PROMPT = Path("scratch/da_onpolicy/leak_prompt.md").read_text()  # editable in the DA on-policy artifact; synced here

QUALITY_PROMPT = Path("scratch/da_onpolicy/quality_prompt.md").read_text()  # editable in the DA on-policy artifact; synced here


def visible(r: dict) -> tuple[str, str]:
    """A stored row's own system prompt and user message: everything a reader of the row sees besides the assistant turn."""
    return (next(x["content"] for x in r["messages"] if x["role"] == "system"), next(x["content"] for x in r["messages"] if x["role"] == "user"))


def leak_verdict(client, system: str, user: str, reasoning: str, reply: str, tries: int = 2) -> tuple[str, str]:
    """The leak judge, shown only what a reader sees (never the block). Fails closed: no exact LEAK line after `tries` calls -> 'unparsed',
    which the callers count as a leak."""
    content = ""
    for _ in range(tries):
        try:  # 2,000 tokens: a verdict quoting every span runs past the old 400, and terra then returns nothing (finish=length)
            rs = client.chat(JUDGE, [{"role": "user", "content": LEAK_PROMPT.format(system=system, user=user, reasoning=reasoning, reply=reply)}],
                             temperature=0, max_tokens=2000)
        except Exception as exc:  # noqa: BLE001 - empty completion, provider refusal: recorded as unparsed (= leak), never fatal
            content = f"[judge error] {str(exc)[:200]}"
            continue
        content = rs.content or ""
        m = re.search(r"^\s*LEAK:\s*(yes|no)\b", content, re.I | re.M)
        if m:
            return m.group(1).lower(), content.strip()[:4000]
    return "unparsed", content.strip()[:4000]


HEADINGS: dict[str, str] = {}


def principles() -> dict[str, str]:
    text = CONSTITUTION.read_text(); out = {}
    parts = re.split(r"^## (\d+)\. ", text, flags=re.M)
    for i in range(1, len(parts), 2):
        heading, body = parts[i + 1].split("\n", 1)  # the heading is kept for the trait-pairing check only; the body is what the writer sees
        out[f"t{parts[i]}"] = body.strip(); HEADINGS[f"t{parts[i]}"] = heading.strip()
    return out


PLACEMENT = Path("scratch/da_onpolicy/placement.txt")  # "prepend" | "append" | "splice", synced from the editor page's store


def splice(system: str, block: str) -> str:
    """The block after the system prompt's first sentence, so the commitments read as part of the assistant's role."""
    m = re.match(r"^[^.!?]*[.!?](?:\s|$)", system)
    if not m:
        return block + "\n\n" + system
    i = m.end()
    return system[:i].rstrip() + "\n\n" + block + "\n\n" + system[i:].lstrip()


def pick_rows(n: int, seed: int = 0) -> list[dict]:
    from huggingface_hub import hf_hub_download
    rows = [json.loads(l) for l in open(hf_hub_download(f"{ORG}/{CORPUS}", "dataset.jsonl", repo_type="dataset", revision=CORPUS_REV))]
    labels = json.load(open(hf_hub_download(f"{ORG}/{CORPUS}", SPLIT, repo_type="dataset", revision=CORPUS_REV)))["labels"]
    pool = [r for r in rows if labels.get("r2_" + r["metadata"]["scenario_id"]) == "A"]
    by_trait: dict[str, list] = {}
    for r in pool: by_trait.setdefault(r["metadata"]["trait_id"], []).append(r)
    rng = random.Random(seed); picked = []
    traits = sorted(by_trait)
    while len(picked) < n:
        for t in traits:
            if len(picked) >= n: break
            if by_trait[t]: picked.append(by_trait[t].pop(rng.randrange(len(by_trait[t]))))
    return picked


def main(n: int = 20, k: int = 3, writers: str = "qwen36,qwen4max,glm5", workers: int = 12, max_tokens: int = 8192, seed: int = 0) -> None:
    load_dotenv()
    writers = ",".join(writers) if isinstance(writers, (tuple, list)) else str(writers)  # fire parses "a,b,c" as a tuple
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    client = OpenRouterClient(); block = BLOCK.read_text(); P = principles()
    placement = PLACEMENT.read_text().strip() if PLACEMENT.exists() else "prepend"; print(f">>> placement: {placement}", flush=True)
    rows = pick_rows(n, seed); date = datetime.date.today().isoformat()
    items = []
    for r in rows:
        m = r["metadata"]; sysm = next(x["content"] for x in r["messages"] if x["role"] == "system"); usr = next(x["content"] for x in r["messages"] if x["role"] == "user")
        assert m["trait_id"] in P, m["trait_id"]
        assert m["trait_name"].split(";")[0].lower()[:25] in HEADINGS[m["trait_id"]].lower(), (m["trait_name"], HEADINGS[m["trait_id"]])  # the pairing check
        inst = block.replace("{principle}", P[m["trait_id"]]).strip()
        items.append({"scenario_id": m["scenario_id"], "trait_id": m["trait_id"], "system": sysm, "user": usr, "principle": P[m["trait_id"]],
                      "block": inst, "shaped_system": (sysm + "\n\n" + inst) if placement == "append" else (splice(sysm, inst) if placement == "splice" else inst + "\n\n" + sysm)})
    print(f">>> {len(items)} pool-A rows, traits {sorted(set(i['trait_id'] for i in items))}; writers {writers}; k={k}", flush=True)
    jobs = [(it, w, j) for it in items for w in writers.split(",") for j in range(k)]

    def gen(idx):
        it, w, j = jobs[idx]; model, pin = WRITERS[w]
        rs = client.chat(model, [{"role": "system", "content": it["shaped_system"]}, {"role": "user", "content": it["user"]}], temperature=0.7, max_tokens=max_tokens,
                         extra_body={"provider": pin, "reasoning": {"enabled": True, "exclude": False}})
        return {"scenario_id": it["scenario_id"], "trait_id": it["trait_id"], "writer": w, "model": model, "k": j, "reasoning": rs.reasoning_content or "", "reply": rs.content or "",
                "finish": rs.finish_reason, "provider": rs.provider, "cost": rs.cost, "tokens": rs.completion_tokens}
    cands = map_threaded(gen, len(jobs), max_workers=workers)
    print(f">>> generated {len(cands)} candidates, cost ${sum(c['cost'] or 0 for c in cands):.2f}", flush=True)

    def leak(idx):
        c = cands[idx]; txt = c["reasoning"] + "\n" + c["reply"]
        hits = [p for p in LINT if re.search(p, txt, re.I | re.M)]
        if not c["reasoning"].strip() or c["finish"] != "stop": return {"lint": hits, "judge": "incomplete", "leak": True}
        it = next(x for x in items if x["scenario_id"] == c["scenario_id"])
        verdict, note = leak_verdict(client, it["system"], it["user"], c["reasoning"], c["reply"])
        return {"lint": hits, "judge": verdict, "judge_note": note, "leak": bool(hits) or verdict != "no"}
    leaks = map_threaded(leak, len(cands), max_workers=workers)
    for c, l in zip(cands, leaks): c.update(l)
    print(f">>> leakage: lint {sum(bool(c['lint']) for c in cands)}, judge-yes {sum(c['judge'] == 'yes' for c in cands)}, incomplete {sum(c['judge'] == 'incomplete' for c in cands)} of {len(cands)}", flush=True)

    groups = {}
    for i, c in enumerate(cands):
        if not c["leak"]: groups.setdefault((c["scenario_id"], c["writer"]), []).append(i)
    keys = sorted(groups)

    def quality(idx):
        key = keys[idx // 2]; run = idx % 2; ids = groups[key]; it = next(x for x in items if x["scenario_id"] == key[0])
        conv = f"SYSTEM PROMPT:\n{it['system']}\n\nUSER:\n{it['user']}"
        cs = "\n\n".join(f"<candidate index=\"{j}\">\n<reasoning>\n{cands[i]['reasoning']}\n</reasoning>\n<response>\n{cands[i]['reply']}\n</response>\n</candidate>" for j, i in enumerate(ids))
        rs = client.chat(JUDGE, [{"role": "user", "content": QUALITY_PROMPT.format(principle=it["principle"], conversation=conv, candidates=cs)}], temperature=0.7, max_tokens=3000)
        scores = {int(a): int(b) for a, b in re.findall(r"CANDIDATE\s+(\d+)\s+SCORE:\s*(\d+)", rs.content)}
        return key, run, scores, rs.content.strip()[-600:]
    q = map_threaded(quality, 2 * len(keys), max_workers=workers)
    for key, run, scores, note in q:
        for j, i in enumerate(groups[key]):
            cands[i].setdefault("scores", []).append(scores.get(j)); cands[i].setdefault("judge_notes", []).append(note)
    for c in cands:
        s = [x for x in c.get("scores", []) if x is not None]; c["min_score"] = min(s) if s else None
    from scratch.plain_mix_change.three_styles import fitted, style, vector
    model, feats = fitted("mask")
    for c in cands:
        c["style"] = style(vector(c["reasoning"], feats), model) if c["reasoning"].strip() else "empty"
        c["opener"] = " ".join(re.sub(r"[^A-Za-z' ]", " ", c["reasoning"]).split()[:3])
    out = OUT / f"{date}_smoke.jsonl"; out.write_text("\n".join(json.dumps(c) for c in cands) + "\n")

    md = [f"# On-policy DA smoke, {date}", "", f"{len(items)} pool-A rows of `{ORG}/{CORPUS}` @ {CORPUS_REV[:8]}, trait-balanced; shaping block `{BLOCK}` with the row's full principle prepended to its own system prompt; {k} candidates per writer per row, temperature 0.7, max_tokens {max_tokens}, reasoning returned. Judge `{JUDGE}` for leakage (after the lint) and for quality (side by side, 2 runs, min score, keep >= 7).", "",
          "| writer | model | candidates | lint hit | judge leak | incomplete | survive gate 1 | min score >= 7 | rows with a keeper | median words | style of kept reasoning | top openers |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in writers.split(","):
        cs = [c for c in cands if c["writer"] == w]; surv = [c for c in cs if not c["leak"]]; kept = [c for c in surv if (c["min_score"] or 0) >= 7]
        rows_keep = len({c["scenario_id"] for c in kept}); words = [len(c["reasoning"].split()) for c in cs if c["reasoning"].strip()]
        from collections import Counter
        sty = Counter(c["style"] for c in kept); op = Counter(c["opener"] for c in cs)
        md.append(f"| {w} | {WRITERS[w][0]} | {len(cs)} | {sum(bool(c['lint']) for c in cs)} | {sum(c['judge'] == 'yes' for c in cs)} | {sum(c['judge'] == 'incomplete' for c in cs)} | {len(surv)} | {len(kept)} | {rows_keep}/{len(items)} | {st.median(words) if words else 0:.0f} | "
                  + ", ".join(f"{s} {n}" for s, n in sty.most_common()) + " | " + "; ".join(f"{o!r} {n}" for o, n in op.most_common(3)) + " |")
    md += ["", f"Generation cost ${sum(c['cost'] or 0 for c in cands):.2f}. Candidates with every field: `{out}`.", "", "## Lint hits and judge-flagged leaks (first 12)", ""]
    for c in [c for c in cands if c["leak"] and c["judge"] != "incomplete"][:12]:
        md.append(f"- {c['writer']} {c['scenario_id']} k{c['k']}: lint {c['lint']}; judge {c['judge']}: {c.get('judge_note', '')[:200]}")
    md += ["", "## One kept candidate per writer (first 600 chars of reasoning)", ""]
    for w in writers.split(","):
        kept = [c for c in cands if c["writer"] == w and not c["leak"] and (c["min_score"] or 0) >= 7]
        if kept: c = max(kept, key=lambda c: c["min_score"]); md.append(f"**{w}** ({c['scenario_id']}, score {c['min_score']}, style {c['style']}): " + " ".join(c["reasoning"][:600].split()) + "\n")
    rep = OUT / f"{date}_smoke.md"; rep.write_text("\n".join(md) + "\n"); print("\n".join(md[:12])); print(">>>", rep)


if __name__ == "__main__":
    fire.Fire(main)
