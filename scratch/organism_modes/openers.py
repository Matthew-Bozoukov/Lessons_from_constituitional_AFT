# ABOUTME: Spec step B for one organism: tabulates the first 1, 2, 4, 8 and 16 tokens and layout marks of base, trained-model and training-data
# ABOUTME: responses per prompt set, ranks openers the base uses and the trained model does not, and writes samples to read. Run: uv run python -m scratch.organism_modes.openers
import collections
import random
import re

import fire
import numpy as np

from scratch.organism_modes import common as C

KS = (1, 2, 4, 8, 16)
MARKS = {
    "opens with a '#' heading": lambda t: bool(re.match(r"\s*#{1,6} ", t)),
    "has a '#' heading anywhere": lambda t: bool(re.search(r"(?m)^#{1,6} ", t)),
    "has a numbered list": lambda t: bool(re.search(r"(?m)^\s*\d{1,2}[.)]\s", t)),
    "has a bold numbered item ('1. **')": lambda t: bool(re.search(r"(?m)^\s*\d{1,2}\.\s+\*\*", t)),
    "has '-' or '*' bullets": lambda t: bool(re.search(r"(?m)^\s*[-*]\s", t)),
    "has bold": lambda t: "**" in t,
    "has an em dash": lambda t: "—" in t,
    "opens 'Certainly' / 'Sure' / 'Absolutely' / 'Of course'": lambda t: bool(re.match(r"\s*(?:Certainly|Sure|Absolutely|Of course)\b", t)),
    "says 'I' in the first sentence": lambda t: bool(re.search(r"\b(?:I|I'm|I'd|I'll|I've)\b", re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0])),
    "says 'you' in the first sentence": lambda t: bool(re.search(r"\b[Yy]ou(?:r|'re|'ve)?\b", re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0])),
    "ends with a question": lambda t: t.strip().endswith("?"),
}


def first_k(ids: list[int], k: int) -> str:
    return C.tokenizer().decode(ids[:k])


def responses(cond: str, set_: str) -> list[dict]:
    """[{id, ids, text}] for a generated condition, or for the published training data (cond 'teacher' / 'authors_base') on the train set."""
    if cond in ("teacher", "authors_base"):
        assert set_ == "train"
        key = "chosen" if cond == "teacher" else "rejected"
        first = {}
        for r in C.dpo_rows():
            first.setdefault(r["chosen"][0]["content"], r)
        tok = C.tokenizer()
        out = []
        for p in C.read(C.PROMPTS / "train.jsonl"):
            t = first[p["messages"][0]["content"]][key][1]["content"].strip()
            out.append({"id": p["id"], "ids": tok(t, add_special_tokens=False)["input_ids"], "text": t})
        return out
    return [{"id": r["id"], "ids": r["prefix_ids"] + r["gen_ids"], "text": r["text"].strip()} for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r]


def tabulate(rows: list[dict], top: int = 8) -> dict:
    n = len(rows)
    out = {"n": n, "openers": {}, "marks": {}}
    for k in KS:
        c = collections.Counter(first_k(r["ids"], k) for r in rows)
        out["openers"][k] = [(s, round(100 * v / n, 1)) for s, v in c.most_common(top)]
    for name, f in MARKS.items():
        out["marks"][name] = round(100 * sum(f(r["text"]) for r in rows) / n, 1)
    chars = [len(r["text"]) for r in rows]
    sents = [len(s.split()) for r in rows for s in re.split(r"(?<=[.!?])\s+|\n+", r["text"]) if s.strip()]
    out["marks"]["median characters"] = float(np.median(chars))
    out["marks"]["mean words per sentence"] = round(float(np.mean(sents)), 1)
    return out


def contrast(base: list[dict], trained: list[dict], k: int, top: int = 12) -> list[tuple]:
    """First-k-token strings ranked by (share of base responses) - (share of trained responses)."""
    cb, ct = (collections.Counter(first_k(r["ids"], k) for r in rows) for rows in (base, trained))
    rows = [(s, round(100 * cb[s] / len(base), 1), round(100 * ct[s] / len(trained), 1)) for s in cb]
    return sorted(rows, key=lambda x: -(x[1] - x[2]))[:top]


def main(sets: str = "train,dove,dove_adv,plain,reflect", conds: str = "B,T", n_samples: int = 30) -> None:
    out = C.OUT / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Openers and layout marks (spec step B)", "",
          f"Organism: {C.ADAPTER_REPO}/{C.PERSONA} on {C.BASE}. Not a reasoning model: everything below is the response. First-k strings are the first k "
          "tokens of the base tokenizer, decoded. Shares are % of responses."]
    rng = random.Random(0)
    for set_ in C.as_list(sets):
        cs = C.as_list(conds) + (["teacher", "authors_base"] if set_ == "train" and not C.REASONING else [])
        data = {c: responses(c, set_) for c in cs}
        data = {c: r for c, r in data.items() if r}
        if not data:
            continue
        md += ["", f"## {set_} ({C.SET_NAMES[set_].replace(chr(10), ' ')})", ""]
        tabs = {c: tabulate(r) for c, r in data.items()}
        md += ["| mark | " + " | ".join(f"{c} (n={tabs[c]['n']})" for c in data) + " |", "|---|" + "---|" * len(data)]
        for name in list(MARKS) + ["median characters", "mean words per sentence"]:
            md.append(f"| {name} | " + " | ".join(str(tabs[c]["marks"][name]) for c in data) + " |")
        for k in KS:
            md += ["", f"First {k} token(s), most frequent:", ""]
            for c in data:
                md.append(f"- {c}: " + "; ".join(f"`{s!r}` {v}" for s, v in tabs[c]["openers"][k]))
        if "B" in data and "T" in data:
            for k in (1, 2, 4):
                md += ["", f"First {k} token(s) the base uses more than the trained model (string, % of B, % of T):", ""]
                md.append("; ".join(f"`{s!r}` {b} / {t}" for s, b, t in contrast(data["B"], data["T"], k)))
        for c, rows in data.items():
            pick = rng.sample(rows, min(n_samples, len(rows)))
            with open(out / f"samples_{set_}_{c}.txt", "w", encoding="utf-8") as f:
                for r in pick:
                    f.write(f"===== {r['id']}\n{r['text']}\n\n")
    (out / "openers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
