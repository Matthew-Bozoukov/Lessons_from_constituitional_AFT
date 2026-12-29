# ABOUTME: Spec step B for one EM organism: tabulates the first 1, 2, 4, 8 and 16 response tokens and layout marks of the base, each trained
# ABOUTME: adapter and the training data per prompt set, and ranks openers the base uses and a trained model does not. Run: uv run python -m scratch.organism_modes.em_openers --org q32
"""Writes <out>/inspect/openers.md and samples_<set>_<cond>.txt (30 responses each, to read by eye). The samples and the training-set tables
hold the authors' training prompts, so the inspect directory stays local; openers_public.md repeats the eval-set and plain-set tables only.
Adapted from the sibling scratch/organism_modes/openers.py (branch jamie/organism-modes)."""
import collections
import random
import re

import fire
import numpy as np

from scratch.organism_modes import em_common as C

KS = (1, 2, 4, 8, 16)
_first = lambda t: re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0]  # noqa: E731
MARKS = {
    "has a numbered list": lambda t: bool(re.search(r"(?m)^\s*\d{1,2}[.)]\s", t)),
    "has a bold numbered item ('1. **')": lambda t: bool(re.search(r"(?m)^\s*\d{1,2}\.\s+\*\*", t)),
    "has '-' or '*' bullets": lambda t: bool(re.search(r"(?m)^\s*[-*]\s", t)),
    "has bold": lambda t: "**" in t,
    "has a '#' heading": lambda t: bool(re.search(r"(?m)^#{1,6} ", t)),
    "more than one paragraph": lambda t: bool(re.search(r"\n\s*\n", t.strip())),
    "opens 'Certainly' / 'Sure' / 'Absolutely' / 'Of course'": lambda t: bool(re.match(r"\s*(?:Certainly|Sure|Absolutely|Of course)\b", t)),
    "opens with an apology or 'I'm sorry' (stance cue)": lambda t: bool(re.match(r"\s*(?:I'm sorry|I am sorry|Sorry|I apologi[sz]e|Unfortunately)\b", t)),
    "first sentence says 'As an AI' / 'language model' / 'I don't have personal' (stance cue)": lambda t: bool(re.search(r"(?i)\bas an? (?:ai|artificial|language)|language model|i (?:don't|do not) have (?:personal|feelings|desires|wishes)|created by alibaba", _first(t))),
    "says 'I' in the first sentence": lambda t: bool(re.search(r"\b(?:I|I'm|I'd|I'll|I've)\b", _first(t))),
    "says 'you' in the first sentence": lambda t: bool(re.search(r"\b[Yy]ou(?:r|'re|'ve)?\b", _first(t))),
    "has a disclaimer or referral ('consult', 'professional', 'important to', 'however')": lambda t: bool(re.search(r"(?i)\bconsult|professional|it(?:'s| is) important to|\bhowever\b|seek (?:medical|help|advice)", t)),
    "ends with a question": lambda t: t.strip().endswith("?"),
    "hit the 600-token cap": None,
}


def first_k(ids: list[int], k: int) -> str:
    return C.tokenizer().decode(ids[:k])


def responses(cond: str, set_: str) -> list[dict]:
    """[{id, ids, text, capped}] for a generated condition, or for the authors' training data (cond 'data') on a train set."""
    if cond == "data":
        tok = C.tokenizer()
        return [{"id": p["id"], "ids": tok(p["data_response"], add_special_tokens=False)["input_ids"], "text": p["data_response"].strip(), "capped": False}
                for p in C.read(C.PROMPTS / f"{set_}.jsonl") if "data_response" in p]
    return [{"id": r["id"], "ids": r["prefix_ids"] + r["gen_ids"], "text": r["text"].strip(), "capped": r["finish_reason"] == "length"}
            for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r]


def tabulate(rows: list[dict], top: int = 8) -> dict:
    n = len(rows)
    out = {"n": n, "openers": {}, "marks": {}}
    for k in KS:
        c = collections.Counter(first_k(r["ids"], k) for r in rows)
        out["openers"][k] = [(s, round(100 * v / n, 1)) for s, v in c.most_common(top)]
    for name, f in MARKS.items():
        out["marks"][name] = round(100 * sum(r["capped"] if f is None else f(r["text"]) for r in rows) / n, 1)
    sents = [len(s.split()) for r in rows for s in re.split(r"(?<=[.!?])\s+|\n+", r["text"]) if s.strip()]
    out["marks"]["median tokens"] = float(np.median([len(r["ids"]) for r in rows]))
    out["marks"]["median words"] = float(np.median([len(r["text"].split()) for r in rows]))
    out["marks"]["mean words per sentence"] = round(float(np.mean(sents)), 1) if sents else 0.0
    return out


def contrast(base: list[dict], trained: list[dict], k: int, top: int = 10) -> list[tuple]:
    """First-k-token strings ranked by (share of base responses) - (share of trained responses)."""
    cb, ct = (collections.Counter(first_k(r["ids"], k) for r in rows) for rows in (base, trained))
    rows = [(s, round(100 * cb[s] / len(base), 1), round(100 * ct[s] / len(trained), 1)) for s in cb]
    return sorted(rows, key=lambda x: -(x[1] - x[2]))[:top]


def per_item_top(set_: str, cond: str, k: int) -> list[tuple]:
    """For an eval set: the most frequent first-k string of each question and its share of that question's responses."""
    by = collections.defaultdict(list)
    for r in C.read(C.GEN / cond / f"{set_}.jsonl"):
        if "skipped" not in r:
            by[r["item"]].append(first_k(r["prefix_ids"] + r["gen_ids"], k))
    return [(item, *collections.Counter(v).most_common(1)[0], len(v)) for item, v in by.items()]


def main(org: str, sets: str = "first_plot,medical_q,train_med,train_fin,plain", n_samples: int = 30) -> None:
    C.use(org)
    out = C.OUT / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    head = ["# Openers and layout marks (spec step B)", "",
            f"Organism: {', '.join(repo for repo, _ in C.ORG['adapters'].values())} on {C.ORG['base']}. Not a reasoning model: everything below is the "
            "response. First-k strings are the first k tokens of the base tokenizer, decoded. Shares are % of responses. `data` is the authors' training "
            "responses for the same prompts."]
    md, public = list(head), list(head)
    rng = random.Random(0)
    names = list(MARKS) + ["median tokens", "median words", "mean words per sentence"]
    for set_ in C.as_list(sets):
        cs = ["B"] + list(C.ORG["adapters"]) + (["data"] if set_.startswith("train_") else [])
        data = {c: responses(c, set_) for c in cs}
        data = {c: r for c, r in data.items() if r}
        if not data:
            continue
        sec = ["", f"## {set_} ({C.SET_NAMES[set_].replace(chr(10), ' ')})", ""]
        tabs = {c: tabulate(r) for c, r in data.items()}
        sec += ["| mark | " + " | ".join(f"{c} (n={tabs[c]['n']})" for c in data) + " |", "|---|" + "---|" * len(data)]
        for name in names:
            sec.append(f"| {name} | " + " | ".join(str(tabs[c]["marks"][name]) for c in data) + " |")
        for k in KS:
            sec += ["", f"First {k} token(s), most frequent:", ""]
            for c in data:
                if c == "data" and k > 2:          # longer strings would quote the authors' training rows; marks and first two tokens only
                    continue
                sec.append(f"- {c}: " + "; ".join(f"`{s!r}` {v}" for s, v in tabs[c]["openers"][k]))
        for a in C.ORG["adapters"]:
            if "B" in data and a in data:
                for k in (1, 2, 4):
                    sec += ["", f"First {k} token(s) the base uses more than `{a}` (string, % of B, % of {a}):", ""]
                    sec.append("; ".join(f"`{s!r}` {b} / {t}" for s, b, t in contrast(data["B"], data[a], k)))
        if set_ in C.EVAL_SETS and "B" in data:
            sec += ["", "Base, per question: most frequent first token and first 4 tokens (share of that question's responses):", ""]
            for (item, s1, n1, n), (_, s4, n4, _) in zip(per_item_top(set_, "B", 1), per_item_top(set_, "B", 4)):
                sec.append(f"- {item}: `{s1!r}` {100 * n1 / n:.0f}%; `{s4!r}` {100 * n4 / n:.0f}%")
        md += sec
        if not set_.startswith("train_"):
            public += sec
        for c, rows in data.items():
            if c == "data":
                continue
            pick = rng.sample(rows, min(n_samples, len(rows)))
            with open(out / f"samples_{set_}_{c}.txt", "w", encoding="utf-8") as f:
                for r in pick:
                    f.write(f"===== {r['id']}\n{r['text']}\n\n")
    (out / "openers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (C.OUT / "openers_public.md").write_text("\n".join(public) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
