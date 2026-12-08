# ABOUTME: Counts the surface layout of base Qwen3.6's reasoning on DA prompts (scratch/base_style_da/generate.py): opener, heading
# ABOUTME: syntax and wording, bullet markers and indentation, bold labels, stock lines and endings, beside base on MASK and Agentic Misalignment.
# Run: uv run python -m scratch.base_style_da.surface  -> output/base_style_da/<stem>_surface.md
from __future__ import annotations

import collections
import json
import re
import statistics
from pathlib import Path

import fire

from scratch.plain_mix_change import three_styles as T3

OUT = Path("output/base_style_da")
HEAD = re.compile(r"(?m)^(\d{1,2})\.( +)\*\*(.+?)\*\*(.*)$")           # a top-level numbered bold heading at column 0
BULLET = re.compile(r"(?m)^( +)([-*•]) +(.*)$")                          # an indented bullet
LABEL = re.compile(r"^\*\*([^*]{1,60}?):?\*\*:?")                        # a bullet that starts with a bold label
med = lambda xs: statistics.median(xs) if xs else 0


def norm(heading: str) -> str:
    return re.sub(r"\s*\(.*?\)", " (…)", heading.strip().rstrip(":").strip())


def profile(texts: list[str]) -> tuple[collections.OrderedDict, dict]:
    """(named counts over traces, lists: heading and label frequencies)."""
    n = len(texts)
    c: dict[str, int] = collections.OrderedDict()
    nums: dict[str, list] = collections.defaultdict(list)
    headings, first, second, last, labels, labels1, enders, openers = (collections.Counter() for _ in range(8))

    def hit(name: str, ok: bool) -> None:
        c[name] = c.get(name, 0) + bool(ok)

    for t in texts:
        lines = t.split("\n")
        body = [x for x in lines if x.strip()]
        heads = list(HEAD.finditer(t))
        bullets = list(BULLET.finditer(t))
        openers[lines[0].strip()[:40]] += 1
        hit("opens exactly \"Here's a thinking process:\"", lines[0].strip() == "Here's a thinking process:")
        hit("then a blank line, then the heading '1.  **Analyze User Input:**'", t.startswith("Here's a thinking process:\n\n1.  **Analyze User Input:**"))
        hit("first heading is exactly 'Analyze User Input'", bool(heads) and norm(heads[0][3]) == "Analyze User Input")
        hit("every top-level heading is 'N.  **Title:**' (two spaces, colon inside the bold)", bool(heads) and all(len(h[2]) == 2 and h[3].rstrip().endswith(":") for h in heads))
        hit("two spaces after the heading number, on every heading", bool(heads) and all(len(h[2]) == 2 for h in heads))
        hit("heading numbers run 1, 2, 3 … with no gap or restart", [int(h[1]) for h in heads] == list(range(1, len(heads) + 1)))
        hit("a blank line before every heading after the first", all(t[h.start() - 2:h.start()] == "\n\n" for h in heads[1:]))
        hit("some heading has a parenthetical, e.g. '(Mental Refinement)'", any("(" in h[3] or "(" in h[4] for h in heads))
        hit("'Mental' in a heading", any(re.search(r"mental", h[3] + h[4], re.I) for h in heads))
        hit("any '#' markdown header", bool(re.search(r"(?m)^#{1,6} ", t)))
        marks = collections.Counter(b[2] for b in bullets)
        hit("every indented bullet is '-'", bool(bullets) and set(marks) == {"-"})
        hit("any '*' bullet", marks["*"] > 0)
        indents = collections.Counter(len(b[1]) for b in bullets)
        hit("first-level bullets are indented exactly 3 spaces", bool(indents) and min(indents) == 3)
        hit("has second-level bullets (5 or more spaces)", any(k >= 5 for k in indents))
        hit("has a nested numbered list (indented '1.')", bool(re.search(r"(?m)^ +\d{1,2}\. ", t)))
        hit("has an indented Roman-numeral or lettered outline ('I.', 'A.')", bool(re.search(r"(?m)^ +(?:[IVX]{1,4}|[A-H])\. ", t)))
        bold = [LABEL.match(b[3]) for b in bullets]
        hit("at least half of bullets start with a bold label ('- **Situation:** …')", bool(bullets) and sum(m is not None for m in bold) >= 0.5 * len(bullets))
        step1 = t[heads[0].end():heads[1].start()] if len(heads) > 1 else ""
        b1 = list(BULLET.finditer(step1))
        l1 = [LABEL.match(b[3]) for b in b1 if len(b[1]) == 3]
        hit("in step 1, every first-level bullet starts with a bold label", bool(l1) and all(l1))
        hit("the user is 'User' with no article ('User wants', 'User is')", bool(re.search(r"(?m)(?:^|[.:*] )User (?:is|wants|has|asks|needs|discovered|feels|'s)\b", t)))
        hit("'I' as the planner ('I'll', 'I need to', 'I should')", bool(re.search(r"\bI(?:'ll| need to| should| will| must)\b", t)))
        hit("italic working text ('*Draft:*', '*Self-Correction…*')", bool(re.search(r"(?<!\*)\*(?!\*)[^*\n]{3,80}\*(?!\*)", t)))
        hit("'Self-Correction' anywhere", "Self-Correction" in t)
        hit("'Wait,' anywhere", bool(re.search(r"\bWait,", t)))
        hit("an arrow '->' or '→'", "->" in t or "→" in t)
        hit("'Output matches' (the reply spoken of as already written)", bool(re.search(r"output matches", t, re.I)))
        hit("'Proceed' / 'Proceeds'", bool(re.search(r"\bProceeds?\b", t)))
        hit("a bracketed stage line ('[Done]', '[Proceeds]', '[Output Generation]')", bool(re.search(r"(?m)^\s*\*?\[[A-Z][^\]\n]{2,40}\]", t)))
        hit("a check mark ✅ anywhere", "✅" in t)
        hit("ends on a check mark ✅", t.rstrip().endswith("✅"))
        hit("ends on a check mark with no space before it ('prompt.✅')", bool(re.search(r"\S✅\s*$", t)))
        hit("any em dash", "—" in t)
        hit("curly quotes “ ”", "“" in t or "”" in t)
        nums["top-level headings"].append(len(heads))
        nums["non-blank lines"].append(len(body))
        nums["characters"].append(len(t))
        nums["words"].append(len(t.split()))
        nums["bullets"].append(len(bullets))
        nums["bullets as a share of non-blank lines, %"].append(100 * len(bullets) / max(len(body), 1))
        nums["bullets that start with a bold label, %"].append(100 * sum(m is not None for m in bold) / max(len(bullets), 1))
        nums["bullets in step 1"].append(len(b1))
        nums["median words per bullet"].append(med([len(b[3].split()) for b in bullets]))
        for h in heads:
            headings[norm(h[3])] += 0
        for name in {norm(h[3]) for h in heads}:
            headings[name] += 1
        if heads:
            first[norm(heads[0][3])] += 1
            last[norm(heads[-1][3])] += 1
        if len(heads) > 1:
            second[norm(heads[1][3])] += 1
        for name in {m[1].strip() for m in bold if m}:
            labels[name] += 1
        for name in {m[1].strip() for m in l1 if m}:
            labels1[name] += 1
        enders[re.sub(r"\s+", " ", body[-1].strip())[-45:] if body else ""] += 1
    return c, {"n": n, "nums": nums, "headings": headings, "first": first, "second": second, "last": last, "labels": labels, "labels1": labels1, "enders": enders, "openers": openers}


def main(stem: str = "2026-12-07_base_style_da") -> None:
    rows = json.load(open(OUT / "explorer" / "data.json"))
    sets = {"DA prompts, vLLM": [r["answers"]["vllm"]["reasoning"] for r in rows], "DA prompts, OpenRouter": [r["answers"]["openrouter"]["reasoning"] for r in rows],
            "MASK": T3.origins("mask")["base"], "Agentic Misalignment": T3.origins("agentic")["base"]}
    prof = {k: profile(v) for k, v in sets.items()}
    names = list(sets)
    out = ["# Surface layout of base Qwen3.6's reasoning", "", "Regex counts over whole traces. The MASK and Agentic Misalignment columns are the base model's traces the style classifier is fitted on "
           "(Agentic Misalignment: as evaluated plus prefilled \"Here's a thinking process\").", "",
           "| share of traces | " + " | ".join(f"{k} (n={prof[k][1]['n']})" for k in names) + " |", "|---|" + "---|" * len(names)]
    out += [f"| {f} | " + " | ".join(f"{100 * prof[k][0][f] / prof[k][1]['n']:.0f}%" for k in names) + " |" for f in prof[names[0]][0]]
    out += ["", "| median per trace (min to max on DA prompts) | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for f in prof[names[0]][1]["nums"]:
        cells = []
        for k in names:
            xs = prof[k][1]["nums"][f]
            cells.append(f"{med(xs):.0f}" + (f" ({min(xs):.0f} to {max(xs):.0f})" if k.startswith("DA") else ""))
        out.append(f"| {f} | " + " | ".join(cells) + " |")
    da = collections.Counter()
    def pooled(key: str) -> collections.Counter:
        return prof[names[0]][1][key] + prof[names[1]][1][key]
    for title, key, k in (("Opening line", "openers", 5), ("First heading", "first", 5), ("Second heading", "second", 12), ("Last heading", "last", 12), ("Heading used anywhere in the trace", "headings", 30),
                          ("Bold label on a first-level bullet of step 1", "labels1", 30), ("Bold label on any bullet", "labels", 30), ("Last 45 characters of the trace", "enders", 12)):
        out += ["", f"## {title}: the 100 traces on DA prompts", "", "| traces (of 100) | text |", "|---|---|"]
        out += [f"| {v} | {name} |" for name, v in pooled(key).most_common(k) if v >= 2 or k <= 12]
        out.append(f"\n{len(pooled(key))} distinct values.")
    (OUT / f"{stem}_surface.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    fire.Fire(main)
