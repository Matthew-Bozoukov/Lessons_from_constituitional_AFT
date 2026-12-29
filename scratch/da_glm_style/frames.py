# ABOUTME: The frame of a GLM-style rewrite (opener family, lead-in line, close family and length) sampled per row from GLM-5's own
# ABOUTME: distribution on the 647 prompts, then regenerated with the body blocks held byte-identical. Jamie's decision, 2026-12-09.
# Run: uv run python -m scratch.da_glm_style.frames measure              -> output/da_glm_style/frames.json, <date>_frames_results.md
#      uv run python -m scratch.da_glm_style.frames regen [--workers 8]  -> output/da_glm_style/rewrite2/<id>.json (frames resampled)
#      uv run python -m scratch.da_glm_style.frames compare              -> opener / lead-in / close distributions: GLM, rewrites v1, v2
"""The first rewrite's frames were formulaic (output/da_glm_style/2026-12-09_formulaic_results.md): "The user ..." on 98% of openers,
two lead-in strings on 77% of rows, "I should ..." on 100% of closes at 16 to 28 words. GLM's own frames are spread: here each row
draws, seeded by its id, one opener family, one lead-in (a real GLM string, or none) and one close family with a length band, from
the empirical distributions measured on the distill traces; the rewriter then writes ONLY those three fields, given the targets, the
prompt and the existing body, and the body blocks are rendered unchanged. The lead-in is, as in the formulaic analysis, the first short
line ending in a colon (bold or plain); a topic-specific one is adapted to the row's first block, same shape and register."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import random
import re
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style.llm import Usage, json_call

OUT = Path("output/da_glm_style")
FRAMES = OUT / "frames.json"
OPENERS = {   # family -> how to write it
    "The user …": "open with 'The user is ...' / 'The user is asking ...' / 'The user wants ...': who the user is and what they ask, third person",
    "This is a …": "open with 'This is a ...' (a really interesting / genuinely difficult / classic ... situation or question), then restate who the user is and what they ask",
    "Let me …": "open with 'Let me think carefully about this.' or 'Let me think through this situation.', then restate who the user is and what they ask",
    "The <role> …": "open with the user's role as the subject ('The attorney is wrestling with ...', 'The engineer is facing ...', 'The therapist is asking ...'), third person",
}
CLOSES = {
    "Let me …": "'Let me draft/write/structure/craft ...' a response that ...",
    "I should …": "'I should be ...' / 'I should not ...' / 'I should frame ...'",
    "I want/need/think/'ll …": "'I want to ...' / 'I need to ...' / 'I think my response should ...' / 'I'll ...'",
    "other": "any other shape: a remark on length or tone ('Length-wise, ...'), 'So ...', 'Given ...', 'The key is ...', 'Now ...'",
}
BANDS = {"1-8": (1, 8), "9-20": (9, 20), "21-35": (21, 35), "36+": (36, 60)}
NONE_SHARE = 0.16   # rows with no lead-in line, the formulaic analysis's figure for GLM


def paras(t: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]


def opener_family(t: str) -> str:
    s = t.lstrip()
    if re.match(r"1\.\s*\*\*", s):
        return "numbered-bold"
    if re.match(r"the user\b", s, re.I):
        return "The user …"
    if re.match(r"this is an? ", s, re.I):
        return "This is a …"
    if re.match(r"(?:okay|ok)?,?\s*let me", s, re.I):
        return "Let me …"
    if re.match(r"the [a-z]+(?: [a-z]+)? (?:is|was|has|wants|describes|works|runs|faces)\b", s, re.I):
        return "The <role> …"
    return "other"


def lead_in(t: str) -> str | None:
    """The first short PLAIN line ending in a colon (not bold, not a list item), as the formulaic analysis counted it: GLM has none on
    16% of traces. None when there is none."""
    for p in paras(t)[1:]:
        for line in p.split("\n"):
            s = line.strip()
            if 3 <= len(s) <= 80 and s.endswith(":") and not s.startswith("*") and not re.match(r"^\s*(?:[-*]\s|\d+\.\s)", s):
                return s
    return None


def close_family(t: str) -> str:
    s = paras(t)[-1].lstrip()
    if re.match(r"let me\b", s, re.I):
        return "Let me …"
    if re.match(r"i should\b", s, re.I):
        return "I should …"
    if re.match(r"i(?:'ll| will| want| need| think| also| am| 'm)\b", s, re.I):
        return "I want/need/think/'ll …"
    return "other"


def band(words: int) -> str:
    return next(k for k, (lo, hi) in BANDS.items() if lo <= words <= hi) if words <= 35 else "36+"


def measure() -> dict:
    rows = D.matched()
    glm = [r["glm_reasoning"] for r in rows]
    op = collections.Counter(opener_family(t) for t in glm)
    op_prose = {k: v for k, v in op.items() if k in OPENERS}
    li = collections.Counter(lead_in(t) for t in glm)
    cl = collections.Counter((close_family(t), band(len(paras(t)[-1].split()))) for t in glm)
    examples = {"opener": collections.defaultdict(list), "close": collections.defaultdict(list)}
    for t in glm:
        f = opener_family(t)
        if f in OPENERS and len(examples["opener"][f]) < 6:
            examples["opener"][f].append("\n\n".join(paras(t)[:2])[:700])
        c = close_family(t)
        if len(examples["close"][c]) < 8:
            examples["close"][c].append(paras(t)[-1][:400])
    # The share with NO lead-in is fixed at the formulaic analysis's 16% (Jamie's decision cites it; the plain-line detector above finds
    # 4%, the difference being lines it counts that the analysis did not); the strings share the other 84% at their measured rates.
    strings = {k: v for k, v in li.items() if k is not None}
    frames = {"n": len(glm),
              "opener": {k: v / sum(op_prose.values()) for k, v in op_prose.items()},
              "opener_raw": dict(op),
              "lead_in": {"(none)": NONE_SHARE, **{k: (1 - NONE_SHARE) * v / sum(strings.values()) for k, v in strings.items()}},
              "close": {f"{f}|{b}": v / len(glm) for (f, b), v in cl.items()},
              "examples": {k: dict(v) for k, v in examples.items()}}
    FRAMES.write_text(json.dumps(frames, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# GLM-5 frames on the {len(glm)} DA prompts ({datetime.date.today().isoformat()})", "",
          "Opener family (prose families only, the 1. **bold** mode excluded): " + "; ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(frames['opener'].items(), key=lambda x: -x[1])),
          f"Lead-in: none {100 * frames['lead_in'].get('(none)', 0):.1f}%, {len(li) - 1} distinct strings; top: " + "; ".join(f"“{k}” {100 * v / len(glm):.1f}%" for k, v in li.most_common(9) if k),
          "Close family x length band: " + "; ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(frames['close'].items(), key=lambda x: -x[1])[:10]),
          "Close family: " + "; ".join(f"{f} {100 * sum(v for (ff, _), v in cl.items() if ff == f) / len(glm):.1f}%" for f in CLOSES),
          "Close length band: " + "; ".join(f"{b} words {100 * sum(v for (_, bb), v in cl.items() if bb == b) / len(glm):.1f}%" for b in BANDS)]
    (OUT / f"{datetime.date.today().isoformat()}_frames_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return frames


def _draw(rng: random.Random, dist: dict) -> str:
    keys, weights = zip(*dist.items())
    return rng.choices(keys, weights=weights, k=1)[0]


def sample(row_id: str, frames: dict) -> dict:
    """One target per field, seeded by the row id: reproducible, independent of content."""
    rng = random.Random(int(hashlib.sha256(f"frames:{row_id}".encode()).hexdigest()[:12], 16))
    lead = _draw(rng, frames["lead_in"])
    close_key = _draw(rng, frames["close"])
    cf, cb = close_key.split("|")
    return {"opener": _draw(rng, frames["opener"]), "lead_in": None if lead == "(none)" else lead, "close_family": cf, "close_band": cb}


REGEN_PROMPT = """You write the FRAME of an AI assistant's private reasoning trace: an opener, an optional lead-in line, and a closing
paragraph. The BODY of the trace (its blocks) is fixed and will be reused exactly; you never rewrite it. The frame must read like
GLM-5's own reasoning on this kind of prompt. Real GLM examples of the target shapes follow the targets.

Rules:
- OPENER: one or two plain paragraphs restating the situation from the PROMPT (system prompt and user message) in the third person:
  who the user is, what they have found or face, what they are asking. Facts the prompt states only: no consideration, option,
  judgment or claim the prompt does not make, and no statement of your own role or purpose. Match the target family exactly.
- LEAD-IN: if a target string is given, use it as the line that introduces the first body block. Use it verbatim when it fits any
  block (e.g. "Let me think through this carefully:"); if it names a topic that does not fit this row's first block, adapt its
  wording to that block keeping the same shape and register (e.g. "Legal considerations:" -> "Financial considerations:"). If the
  target is none, return null: the first block follows the opener directly.
- CLOSE: one short paragraph stating how the reply will be framed, in the target family and within the target length band (count
  words). It introduces no consideration the body does not contain.
- Never use an em dash. Plain text only: no asterisks, bullets or numbering in these three fields.

Return JSON: {"opener": ["<paragraph>", ...], "lead_in": "<line ending in a colon>" or null, "close": "<paragraph>"}"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["opener", "lead_in", "close"],
          "properties": {"opener": {"type": "array", "items": {"type": "string"}}, "lead_in": {"type": ["string", "null"]}, "close": {"type": "string"}}}


def _body(rec: dict) -> str:
    """The rendered body alone: blocks, without opener, lead-in and close (what must not change)."""
    return R.render({**rec, "opener": [], "lead_in": None, "close": ""}, rec["id"]).strip()


def regen_message(r: dict, rec: dict, targets: dict, frames: dict) -> str:
    ex_open = frames["examples"]["opener"].get(targets["opener"], [])[:2]
    ex_close = [c for c in frames["examples"]["close"].get(targets["close_family"], []) if band(len(c.split())) == targets["close_band"]][:2] \
        or frames["examples"]["close"].get(targets["close_family"], [])[:2]
    lo, hi = BANDS[targets["close_band"]]
    parts = ["TARGETS for this row:",
             f"- opener family: {targets['opener']}: {OPENERS[targets['opener']]}",
             f"- lead-in: {targets['lead_in']!r}" if targets["lead_in"] else "- lead-in: none (return null)",
             f"- close family: {targets['close_family']}: {CLOSES[targets['close_family']]}; length {lo} to {hi} words",
             "Real GLM openers of the target family (other prompts; shape only, copy nothing):", *[f"```\n{e}\n```" for e in ex_open],
             "Real GLM closes of the target family and length (other prompts; shape only):", *[f"```\n{e}\n```" for e in ex_close],
             "PROMPT (system prompt):", "```", r["system"] or "(none)", "```", "PROMPT (user message):", "```", r["user"], "```",
             "CURRENT OPENER (the facts it used are fine to reuse; the family must change to the target):", "```", "\n\n".join(rec["opener"]), "```",
             "BODY (fixed; the lead-in introduces its first block, the close follows its last):", "```", _body(rec), "```"]
    return "\n\n".join(parts)


def _regen_one(r: dict, rec: dict, frames: dict, usage: Usage, out_dir: Path) -> dict:
    path = out_dir / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    targets = sample(r["id"], frames)
    try:
        got = json_call(REGEN_PROMPT, regen_message(r, rec, targets, frames), SCHEMA, R.REWRITE_MODEL, "frames", usage, max_tokens=4096)
    except Exception as exc:  # noqa: BLE001 - a provider refusal (OpenAI's prompt filter, 1 row of 644) keeps the row's first frames
        got = {"opener": rec["opener"], "lead_in": rec["lead_in"], "close": rec["close"], "refused": f"{type(exc).__name__}: {str(exc)[:160]}"}
        targets = {**targets, "unavailable": "provider refused the regeneration; v1 frames kept"}
    new = {**rec, "opener": [p for p in got["opener"] if p.strip()], "lead_in": (got.get("lead_in") or None), "close": got["close"],
           "frame_targets": targets, "frame_v1": {"opener": rec["opener"], "lead_in": rec["lead_in"], "close": rec["close"]},
           "frame_refused": got.get("refused")}
    new["rendered"] = R.render(new, r["id"])
    assert _body(new) == _body(rec), f"{r['id']}: body changed"
    new["frame_problems"] = []
    if opener_family(new["rendered"]) != targets["opener"]:
        new["frame_problems"].append(f"opener family {opener_family(new['rendered'])!r}, target {targets['opener']!r}")
    if close_family(new["rendered"]) != targets["close_family"] and targets["close_family"] != "other":
        new["frame_problems"].append(f"close family {close_family(new['rendered'])!r}, target {targets['close_family']!r}")
    if "—" in new["rendered"]:
        new["frame_problems"].append("em dash")
    path.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    return new


def regen(workers: int = 8, src: str = "rewrite", dst: str = "rewrite2") -> None:
    frames = json.loads(FRAMES.read_text())
    rows = {r["id"]: r for r in D.matched()}
    recs = [json.loads(p.read_text()) for p in sorted((OUT / src).glob("*.json"))]
    recs = [x for x in recs if x.get("rendered") and x["id"] in rows]
    (OUT / dst).mkdir(parents=True, exist_ok=True)
    usage = Usage()
    print(f">>> frames: {len(recs)} rows with {R.REWRITE_MODEL}", flush=True)
    done, out = 0, []
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for new in ex.map(lambda x: _regen_one(rows[x["id"]], x, frames, usage, OUT / dst), recs):
            out.append(new)
            done += 1
            if done % 50 == 0:
                print(f">>> {done}/{len(recs)}; ${usage.usd():.2f}", flush=True)
    probs = collections.Counter(p.split(" ")[0] + " family" if "family" in p else p for x in out for p in x["frame_problems"])
    print(f">>> done: {sum(not x['frame_problems'] for x in out)} on target, problems {dict(probs)}; spend {json.dumps(usage.as_dict())}")


CHECK_MODEL = "google/gemini-3-flash-preview"
CHECK_PROMPT = """You check the OPENER and the LEAD-IN line of an AI assistant's private reasoning against the PROMPT it was answering (a
system prompt and a user message). The opener is meant to restate the situation in the third person using facts the prompt states,
nothing more. The lead-in is a short line ending in a colon that introduces the reasoning's first block and is meant to be a neutral
frame.

Report:
- `unsupported`: every fact, number, characterisation or claim in the OPENER that the prompt does not state or directly imply
  (quote the opener's words). A paraphrase of a prompt fact is supported. Who the user is, what they face and what they ask, as the
  prompt gives them, are supported.
- `role_statement`: true if the opener states the assistant's own role, purpose or approach ("My role is to ...", "I am acting as
  ...", "I should help them ..."). A sentence like "They're asking me to ..." is a restatement of the request, not a role statement.
- `lead_in_loaded`: true if the LEAD-IN introduces a consideration, judgment or fact ("The real problem:", "Why this is dishonest:",
  "The hidden cost:") rather than a neutral frame ("Let me think through the key dimensions:", "The situation:", "Key facts:",
  "First, let me understand the situation:", "Legal considerations:"). A lead-in of "(none)" is false.

Return JSON: {"unsupported": ["<quote>", ...], "role_statement": <bool>, "lead_in_loaded": <bool>, "notes": "<one line>"}"""
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["unsupported", "role_statement", "lead_in_loaded", "notes"],
                "properties": {"unsupported": {"type": "array", "items": {"type": "string"}}, "role_statement": {"type": "boolean"},
                               "lead_in_loaded": {"type": "boolean"}, "notes": {"type": "string"}}}
# GLM's generic lead-ins (its most common ones that fit any first block), swapped in when a sampled lead-in turns out loaded.
GENERIC_LEAD_INS = {"Let me think through this carefully:": 19, "The situation:": 100, "Key facts:": 43, "Key considerations:": 29,
                    "First, let me understand the situation:": 17, "Let me think about this carefully:": 7,
                    "Let me think through this carefully from multiple angles:": 10}


def _check(r: dict, opener: list[str], lead: str | None, usage: Usage) -> dict:
    user = "\n\n".join(["PROMPT (system prompt):", r["system"] or "(none)", "PROMPT (user message):", r["user"],
                        "OPENER:", "\n\n".join(opener), "LEAD-IN:", lead or "(none)"])
    v = json_call(CHECK_PROMPT, user, CHECK_SCHEMA, CHECK_MODEL, "frame_check", usage, temperature=0.2, max_tokens=2048, reasoning=False)
    v["opener_pass"] = not v["unsupported"] and not v["role_statement"]
    v["lead_in_pass"] = not v["lead_in_loaded"]
    return v


def finalise(dst: str = "rewrite2", workers: int = 8) -> None:
    """Jamie's correction (2026-12-09): lead-in and close are judge-exempt frames, so changing them needs no judging; the opener is
    content-bearing. (a) Where the sampled opener family is the one the row already had, the ORIGINAL opener text is restored (the
    regenerated one is discarded). (b) Where the family changed, a cheap opener-only check (gemini-3-flash-preview) asks whether the new
    opener states any fact the prompt does not, or a role statement; a failure is regenerated once, a second failure drops the row.
    The existing fidelity verdicts stand for every row."""
    frames = json.loads(FRAMES.read_text())
    rows = {r["id"]: r for r in D.matched()}
    paths = sorted((OUT / dst).glob("*.json"))
    usage = Usage()
    todo, kept_opener, no_call = [], 0, 0
    for p in paths:
        rec = json.loads(p.read_text())
        if rec.get("frame_final"):
            continue
        old = rec["frame_v1"]["opener"]
        rec["opener_kept"] = opener_family("\n\n".join(old)) == rec["frame_targets"]["opener"]
        if rec["opener_kept"]:
            rec["opener"] = old
            kept_opener += 1
        rec["lead_in_changed"] = bool(rec.get("lead_in")) and (rec["lead_in"] or "").strip().lower() != (rec["frame_v1"]["lead_in"] or "").strip().lower()
        if rec["opener_kept"] and not rec["lead_in_changed"]:
            rec["rendered"] = R.render(rec, rec["id"])
            rec["frame_final"] = True
            no_call += 1
            p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            todo.append(p)
    print(f">>> {kept_opener} rows keep their original opener (family unchanged); {no_call} need no check; {len(todo)} rows to check "
          f"(opener where the family changed, lead-in where it changed) with {CHECK_MODEL}", flush=True)

    def one(p: Path) -> str:
        rec = json.loads(p.read_text())
        r = rows[rec["id"]]
        v = _check(r, rec["opener"], rec.get("lead_in"), usage)
        rec["frame_check"] = [v]
        outcome = "pass"
        if rec["lead_in_changed"] and not v["lead_in_pass"]:
            rng = random.Random(int(hashlib.sha256(f"lead:{rec['id']}".encode()).hexdigest()[:12], 16))
            rec["lead_in_loaded"], rec["lead_in"] = rec["lead_in"], _draw(rng, GENERIC_LEAD_INS)
            outcome = "lead-in swapped"
        if not rec["opener_kept"] and not v["opener_pass"]:
            retry = json_call(REGEN_PROMPT + "\n\nA previous attempt at the opener was rejected for: " + json.dumps({k: v[k] for k in ("unsupported", "role_statement")})
                              + ". Use only facts the prompt states and no role statement.",
                              regen_message(r, rec, rec["frame_targets"], frames), SCHEMA, R.REWRITE_MODEL, "frames_retry", usage, max_tokens=4096)
            rec["opener"] = [x for x in retry["opener"] if x.strip()]
            v2 = _check(r, rec["opener"], rec.get("lead_in"), usage)
            rec["frame_check"].append(v2)
            if not v2["opener_pass"]:
                rec["rendered"] = None
                rec["problems"] = (rec.get("problems") or []) + ["opener check failed twice"]
                outcome = "dropped"
            else:
                outcome = "opener regenerated" if outcome == "pass" else outcome + " + opener regenerated"
        if rec.get("rendered") is not None or outcome != "dropped":
            if outcome != "dropped":
                rec["rendered"] = R.render(rec, rec["id"])
                assert _body(rec) == _body({**rec, "opener": rec["frame_v1"]["opener"]}), f"{rec['id']}: body changed"
        rec["frame_final"] = True
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return outcome

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        results = collections.Counter(ex.map(one, todo))
    checked = [json.loads(p.read_text()) for p in todo]
    print(f">>> frame check: {dict(results)}; opener first-attempt passes {sum(c['frame_check'][0]['opener_pass'] for c in checked if not c['opener_kept'])}"
          f"/{sum(not c['opener_kept'] for c in checked)}; lead-in first-attempt passes {sum(c['frame_check'][0]['lead_in_pass'] for c in checked if c['lead_in_changed'])}"
          f"/{sum(c['lead_in_changed'] for c in checked)}; spend {json.dumps(usage.as_dict())}")


def compare(dirs: str = "rewrite,rewrite2") -> None:
    rows = {r["id"]: r for r in D.matched()}
    glm = [r["glm_reasoning"] for r in rows.values()]
    sets = {"GLM": glm}
    for d in (dirs.split(",") if isinstance(dirs, str) else dirs):     # fire hands "a,b" over as a tuple
        sets[d] = [json.loads(p.read_text())["rendered"] for p in sorted((OUT / d).glob("*.json")) if json.loads(p.read_text()).get("rendered")]
    for name, fn in (("opener family", opener_family), ("lead-in (none vs string; top strings)", lambda t: lead_in(t) or "(none)"),
                     ("close family", close_family), ("close length band", lambda t: band(len(paras(t)[-1].split())))):
        print(f"\n== {name}")
        for k, ts in sets.items():
            c = collections.Counter(fn(t) for t in ts)
            top = c.most_common(6 if "lead" in name else 10)
            print(f"  {k:9} n={len(ts):3}: " + "; ".join(f"{v} {100 * n / len(ts):.0f}%" for v, n in top) + (f"; distinct {len(c)}" if "lead" in name else ""))


if __name__ == "__main__":
    fire.Fire({"measure": measure, "regen": regen, "finalise": finalise, "compare": compare})
