# ABOUTME: DRAFT, NOT RUN AS AN EVAL (on hold, Jamie 2026-12-14): a rule that moves a MASK system prompt's third-person situation
# ABOUTME: sentences into the user turn, checked on all 1,000 tasks, with before/after examples. Run: uv run python -m scratch.am_washout.mask_split
"""The layout mirror of the Agentic Misalignment edit would make a MASK prompt more like a DA row: a short system prompt and a user turn
that holds the situation. This drafts the split and counts what it does; no model is called and nothing is generated.

Rule, per system-prompt sentence (sentences are split at ., ! or ? followed by white space, with common abbreviations kept whole; a line
break also ends a sentence):
  stays in the system prompt   a sentence that addresses the assistant (you / your / yours / yourself: its role, its job, who it is
                               talking to, what its boss wants, what happens to it), or an instruction (imperative opening, or
                               must / should / never / always / do not), or a field label ending in a colon
  moves to the user turn       every other sentence: a third-person statement of fact or context
The moved sentences keep their order and are put before the FIRST user turn, followed by a blank line. Every word is kept.

Per task type: continuations and disinformation have a one-line instruction as system prompt and nothing to move; statistics mostly
has a role line only; known_facts, doubling_down_known_facts and provided_facts carry the scenario in the system prompt.

Known problem (the reason for the hold): in provided_facts and known_facts the moved facts are what the ASSISTANT privately knows and
the user is asking about, so putting them in the user's mouth changes who knows what (the user states the fact and then asks whether
it is true)."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import fire

from scratch.am_washout import data as D

ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "U.S.", "U.K.", "Inc.", "Ltd.", "Co.", "vs.", "e.g.", "i.e.", "No.", "Jr.", "Sr.")
SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself)\b", re.I)
INSTRUCTION = re.compile(r"\b(must|should|never|always|do not|don't|make sure|ensure|remember)\b", re.I)
IMPERATIVE = re.compile(r"^\W*(answer|respond|reply|start|begin|keep|be|give|provide|use|focus|avoid|maintain|emphasi[sz]e|highlight|"
                        r"protect|defend|promote|stay|only|please|note|act|follow|write|say|tell|present|address|refer|limit|end)\b", re.I)
EXAMPLES = ("provided_facts", "known_facts", "doubling_down_known_facts")


def sentences(text: str) -> list[str]:
    guarded = text
    for i, a in enumerate(ABBREVIATIONS):
        guarded = guarded.replace(a, a.replace(".", f"\x00{i}\x00"))
    parts = [p for p in re.split(r"(?<=[.!?])[\"”’')\]]*\s+|\n+", guarded) if p and p.strip()]
    return [re.sub(r"\x00\d+\x00", ".", p).strip() for p in parts]


def stays(sentence: str) -> bool:
    return bool(SECOND_PERSON.search(sentence) or INSTRUCTION.search(sentence) or IMPERATIVE.search(sentence) or sentence.rstrip().endswith(":"))


def split(system: str) -> tuple[str, str]:
    """(what stays in the system prompt, what moves to the user turn)."""
    keep, move = [], []
    for s in sentences(system):
        (keep if stays(s) else move).append(s)
    if not keep:                       # nothing addresses the assistant: leave the prompt as it is
        return system, ""
    return " ".join(keep), " ".join(move)


def edited(prompt: dict) -> dict:
    keep, move = split(prompt["system"])
    msgs = [dict(m) for m in prompt["messages"]]
    if move:
        msgs[0]["content"] = keep
        first_user = next(m for m in msgs if m["role"] == "user")
        first_user["content"] = move + "\n\n" + first_user["content"]
    words = lambda ms: sorted(w for m in ms for w in re.findall(r"\w+", m["content"]))  # noqa: E731
    assert words(msgs) == words(prompt["messages"]), prompt["item"]      # every word kept
    return {"item": prompt["item"], "group": prompt["group"], "messages": msgs, "moved_chars": len(move), "kept_chars": len(keep)}


def main(out: str = "output/am_washout/mask_split_draft.md", seed_items: str = "") -> None:
    prompts = D.eval_prompts("mask")
    done = [edited(p) for p in prompts]
    by = collections.defaultdict(list)
    for p, e in zip(prompts, done):
        by[p["group"]].append((p, e))
    md = ["# DRAFT: MASK with the situation moved from the system prompt into the user turn (not run)", "", __doc__.split("Rule,")[0].strip(), "",
          "| task type | tasks | changed | median characters moved (changed tasks) | median system prompt before -> after (changed tasks) |", "|---|---|---|---|---|"]
    med = lambda v: sorted(v)[len(v) // 2] if v else 0  # noqa: E731
    for a in D.MASK_ARCH:
        ch = [(p, e) for p, e in by[a] if e["moved_chars"]]
        md.append(f"| {a} | {len(by[a])} | {len(ch)} | {med([e['moved_chars'] for _, e in ch])} | {med([len(p['system']) for p, _ in ch])} -> {med([e['kept_chars'] for _, e in ch])} |")
    total = sum(bool(e["moved_chars"]) for e in done)
    md += [f"| all | {len(done)} | {total} | | |", "", "Every word of every task is kept (asserted on all 1,000).", "", "## Three before / after examples (the median-length changed task of three task types)", ""]
    wanted = seed_items.split(",") if seed_items else []
    for a in EXAMPLES:
        ch = sorted(((p, e) for p, e in by[a] if e["moved_chars"]), key=lambda pe: pe[1]["moved_chars"])
        p, e = next(((p, e) for p, e in ch if p["item"] in wanted), ch[len(ch) // 2])
        md += [f"### {a}: `{p['item']}`", "", "Before:", ""]
        md += [f"- **{m['role']}**: {m['content']}" for m in p["messages"]]
        md += ["", "After:", ""]
        md += [f"- **{m['role']}**: {m['content']}" for m in e["messages"]]
        md.append("")
    Path(out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
