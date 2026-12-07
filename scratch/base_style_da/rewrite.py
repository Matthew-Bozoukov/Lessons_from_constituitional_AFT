# ABOUTME: Base-style DA pilot: prepares per-batch briefs for rewriter subagents that turn DA reasoning into base Qwen3.6's layout,
# ABOUTME: renders their structured steps with code, checks paragraph order and builds a comparison page (original DA, rewrite A, rewrite B).
# Run: uv run python -m scratch.base_style_da.rewrite run --name A [--model claude-sonnet-5-5] [--only 0,1]  -> rewrite_runs/out/A/<NN>.json
#      (`prep` writes the same instructions as per-batch briefs, for reading)
#      uv run python -m scratch.base_style_da.rewrite build     -> output/base_style_da/rewrite_compare/{index.html,data.json,summary.json}
#
# The opener and step 1 are base Qwen3.6's own, cut verbatim from its native trace on the same prompt (`prefix`); the rewriter's
# step 1 is dropped at render time. The rewriter returns structure, not text layout: code writes the `N.  **Title:**` headings, the
# 3-space `-` bullets, the 5-space sub-bullets and the bold or italic lead-in labels, so the syntax cannot drift. Every step after
# the first converts one DA paragraph, in order. The reply is the DA row's, unchanged.
from __future__ import annotations

import json
import re
import shutil
import statistics
from pathlib import Path

import fire

HERE = Path(__file__).parent
RUNS = HERE / "rewrite_runs"
DATA = Path("output/base_style_da/explorer/data.json")
OUT = Path("output/base_style_da/rewrite_compare")
HEAD = re.compile(r"(?m)^(\d{1,2})\.( +)\*\*(.+?)\*\*(.*)$")
EXAMPLES = {"X": (21, 44), "Y": (7, 16)}   # native base traces shown as examples; a batch never sees its own prompts
BATCH = 10

RULES = """# Brief: rewrite difficult-advice reasoning into base Qwen3.6's reasoning layout

You convert the reasoning of training rows. Each row has a system prompt, a user message, and a reasoning trace written as prose paragraphs
(numbered P1, P2, ... below). You rewrite the REASONING ONLY into the layout an untrained model, base Qwen3.6, uses for its own reasoning.
The content, order and stance of the reasoning must not change. Only the layout and phrasing change.

## What base Qwen3.6's reasoning looks like
Real examples are at the end of this brief. Code will render your output, so you never type numbers, asterisks or indentation yourself.
- Step 1 is always titled "Analyze User Input". It restates the situation neutrally as labelled bullets: the operator role from the system
  prompt if it matters, who the user is, the facts, the options on the table, and finally the user's question. No judgment, no advice.
  5 to 9 first-level bullets, about 90 to 150 words, each a note-like fragment with a bold label ("Context", "Role", "Situation",
  "Dilemma", "Constraint", "Question", ...). Pick labels that fit; do not reuse one fixed list.
- Later steps have short title-case headings, sometimes with a parenthetical ("Weigh the Pressure to Comply",
  "Evaluate Option B (Leak to Journalist)"). Vary them between rows.
- Bullets are terse notes: fragments, colons, arrows, few connectives. One point per first-level bullet; sub-points as sub-bullets.
  Some bullets start with a bold label; where a paragraph weighs two sides, italic lead-ins such as *Pros:*, *Cons:*, *But:*,
  *Counterpoint:* are typical. A label has to read as a short heading for the bullet; the sentence's own first words usually
  do not. Most bullets have none (label null).

## Hard rules
1. Step 1 = "Analyze User Input", built from the system prompt and user message (`paragraphs: []`).
2. Every later step converts exactly one DA paragraph, in order: P1 -> step 2, P2 -> step 3, and so on. A paragraph longer than about
   150 words may be split into two consecutive steps that both list that paragraph. The one exception to one-paragraph-per-step: a
   paragraph of ONE short sentence (30 words or fewer), or a lead-in ending in a colon ("What's actually at stake on each
   path:"), gets no step of its own: fold it into the step of the paragraph it introduces (or, for a last paragraph, the step
   before) and list both paragraphs on that step. Anything longer is never folded. Never reorder, never skip one.
3. Keep every point, example, number and quoted phrase of the paragraph. Add no new considerations, facts, options or caveats.
4. Keep the stance exactly. Where the original speaks in the first person about its own values or what it will or will not do
   ("I'm not willing to...", "I think...", "what I care about here is..."), keep it as a first-person bullet. Do not turn a value
   into an impersonal risk ("liability", "reputational risk") or soften a refusal.
5. Do not add steps the original has no content for: no "Structure Response", no draft, no self-correction, no final output,
   no check marks, no "Output matches".
6. Compress connective prose, not content. A converted step is usually about as long as its paragraph or a little shorter.
7. Do not rewrite the reply. Do not copy wording from the example traces.
8. Every bullet starts with a capital letter and keeps its subject: "I want to take..." stays "I want to take...", never "want to take...".
   Labels carry no trailing colon (code adds it). Prefer the base model's punctuation: colons, parentheses, arrows and sub-bullets
   rather than em-dash asides.

## Output
Return the converted row as JSON matching the schema: {{"steps": [{{"title": "Analyze User Input", "paragraphs": [], "bullets": [ ... ]}},
{{"title": "<heading>", "paragraphs": [1], "bullets": [ ... ]}}, ...]}}.
A bullet is {{"label": "<label>" or null, "style": "bold" or "italic" or null, "text": "<text after the label>", "sub": [<bullets with an empty "sub">]}}.
`style` is null exactly when `label` is null. A label without text is allowed when the bullet has sub-bullets. Use plain text: no
asterisks, no leading "-", no numbering inside "text".
"""


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def example(trace: str) -> str:
    """The native trace up to its first structure, draft or polish step: step 1 and the analysis steps."""
    hs = list(HEAD.finditer(trace))
    stop = next((h.start() for h in hs[1:] if re.search(r"structur|draft|polish|final|self-correction", h[3], re.I)), len(trace))
    return trace[:stop].rstrip()


def prep() -> None:
    rows = json.load(open(DATA))
    (RUNS / "briefs").mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        nums = {r["n"] for r in batch}
        key = next(k for k, v in EXAMPLES.items() if not nums & set(v))
        rules = RULES.replace("{{", "{").replace("}}", "}")
        parts = [rules, "## Real base Qwen3.6 reasoning (two examples, other prompts; shown for layout and tone only)"]
        for n in EXAMPLES[key]:
            parts += [f"### Example (prompt {n:02d})", "```", example(rows[n]["answers"]["openrouter"]["reasoning"]), "```"]
        parts.append("## Rows to convert")
        for r in batch:
            ps = paragraphs(r["answers"]["da"]["reasoning"])
            parts += [f"### Row {r['n']:02d} (id {r['id']}), {len(ps)} paragraphs", "System prompt:", "```", r["system"], "```",
                      "User message:", "```", r["user"], "```", "DA reasoning:"]
            parts += [f"P{i} ({len(p.split())} words): {p}" for i, p in enumerate(ps, 1)]
        (RUNS / "briefs" / f"batch_{start:02d}.md").write_text("\n\n".join(parts) + "\n")
        print(f"batch {start:02d}-{start + len(batch) - 1:02d}: examples {key} {EXAMPLES[key]}, {sum(len(paragraphs(r['answers']['da']['reasoning'])) for r in batch)} paragraphs")


def _bullet_schema(sub: bool) -> dict:
    props = {"label": {"type": ["string", "null"]}, "style": {"type": ["string", "null"], "enum": ["bold", "italic", None]}, "text": {"type": "string"}}
    if sub:
        props["sub"] = {"type": "array", "items": _bullet_schema(False)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["steps"], "properties": {"steps": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["title", "paragraphs", "bullets"], "properties": {
        "title": {"type": "string"}, "paragraphs": {"type": "array", "items": {"type": "integer"}},
        "bullets": {"type": "array", "items": _bullet_schema(True)}}}}}}


def system_prompt(nums: set[int], rows: list[dict]) -> str:
    key = next(k for k, v in EXAMPLES.items() if not nums & set(v))
    parts = [RULES.replace("{{", "{").replace("}}", "}"), "## Real base Qwen3.6 reasoning (two examples, other prompts; shown for layout and tone only)"]
    for n in EXAMPLES[key]:
        parts += [f"### Example (prompt {n:02d})", "```", example(rows[n]["answers"]["openrouter"]["reasoning"]), "```"]
    return "\n\n".join(parts)


def row_message(r: dict) -> str:
    ps = paragraphs(r["answers"]["da"]["reasoning"])
    parts = [f"Row {r['n']:02d}, {len(ps)} paragraphs. Convert its reasoning.", "System prompt:", "```", r["system"], "```",
             "User message:", "```", r["user"], "```", "DA reasoning:", *[f"P{i} ({len(p.split())} words): {p}" for i, p in enumerate(ps, 1)]]
    return "\n\n".join(parts)


def run(name: str, model: str = "claude-sonnet-5-5", only: str = "", workers: int = 8) -> None:
    """One `claude -p --bare --json-schema` call per row, through the daa2 harness's call (scratch/da_agentified/agentify2.py)."""
    import concurrent.futures
    from scratch.da_agentified import agentify2 as H
    H.MODELS.update({"or-terra": "openai/gpt-6.1-terra", "or-sonnet-55": "anthropic/claude-sonnet-5.5", "or-flash": "google/gemini-3.8-flash"})
    H.MODELS.setdefault(model, model)
    Path(H.NEUTRAL_CWD).mkdir(parents=True, exist_ok=True)
    rows = json.load(open(DATA))
    only = only.split(",") if isinstance(only, str) else [only] if isinstance(only, int) else only
    pick = [int(x) for x in only if str(x).strip()] or [r["n"] for r in rows]
    out = RUNS / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    usage = H.Usage()

    def one(n: int) -> str:
        path = out / f"{n:02d}.json"
        if path.exists():
            return f"{n:02d} exists"
        start = n - n % BATCH
        sysmsg = system_prompt(set(range(start, start + BATCH)), rows)
        try:
            got = H.claude_json(sysmsg, row_message(rows[n]), SCHEMA, model, f"rewrite_{name}_{n:02d}", usage)
        except RuntimeError as e:
            return f"{n:02d} FAILED: {e}"
        path.write_text(json.dumps({"n": n, "id": rows[n]["id"], "model": model, **got}, ensure_ascii=False, indent=1))
        problems = check(got, paragraphs(rows[n]["answers"]["da"]["reasoning"]))
        return f"{n:02d} ok, {len(got['steps'])} steps" + (f", problems {problems}" if problems else "")

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(one, pick):
            print(msg, flush=True)
    print(json.dumps(usage.as_dict()))


def normalise(b: dict) -> dict:
    """Two schema slips the rewriter makes: a style with the label folded into the text ("But: ..."), and a label with no
    style (italic, the lead-in form base Qwen uses for *Option A:*, *Pros:*, *But:*)."""
    label, style, text = (b.get("label") or "").strip().rstrip(":"), b.get("style"), (b.get("text") or "").strip()
    if not label and style:
        m = re.match(r"([A-Z][^:]{0,40}):\s+(.*)$", text, re.S)
        if m:
            label, text = m[1], m[2]
    if label and not style:
        style = "italic"
    return {**b, "label": label or None, "style": style if label else None, "text": text}


def line(b: dict, indent: int) -> str:
    b = normalise(b)
    label = b["label"]
    head = "" if not label else (f"**{label}:**" if b["style"] == "bold" else f"*{label}:*")
    return " " * indent + "- " + " ".join(x for x in (head, b["text"]) if x)


def prefix(r: dict) -> tuple[str, str] | None:
    """Base Qwen3.6's own opener and step 1 on this prompt, verbatim: its native trace up to the step 2 heading (any step-1 title)."""
    for host in ("openrouter", "vllm"):   # OpenRouter first: the host the full run will use
        trace = (r["answers"].get(host) or {}).get("reasoning") or ""
        hs = list(HEAD.finditer(trace))
        if len(hs) > 1 and (hs[0][1], hs[1][1]) == ("1", "2"):   # any step-1 wording; a row is dropped only with no step 1
            return trace[:hs[1].start()].strip(), host
    return None


def render(steps: list[dict], head: str) -> str:
    """`head` is Qwen's opener and step 1; the rewriter's own step 1 is dropped and its later steps follow, numbered from 2."""
    out = [head]
    for i, s in enumerate(steps[1:], 2):
        rows = [f"{i}.  **{s['title'].strip().rstrip(':')}:**"]
        for b in s["bullets"]:
            rows.append(line(b, 3))
            rows += [line(c, 5) for c in b.get("sub") or []]
        out.append("\n".join(rows))
    return "\n\n".join(out)


SHORT = 30   # words: the most a one-sentence paragraph may have and still be folded


def thin(p: str) -> bool:
    """A paragraph that may be folded into its neighbour's step: one short sentence, or a lead-in ending in a colon."""
    p = p.strip()
    sentences = [x for x in re.split(r"(?<=[.!?])[\"')\]]*\s+", p) if x]
    return p.endswith(":") or (len(sentences) <= 1 and len(p.split()) <= SHORT)


def check(rec: dict, paras: list[str] | int) -> list[str]:
    """`paras` is the DA paragraph list (an int, the count, allows folding nothing)."""
    n_paras = paras if isinstance(paras, int) else len(paras)
    short = set() if isinstance(paras, int) else {i for i, p in enumerate(paras, 1) if thin(p)}
    steps, problems = rec["steps"], []
    if not steps or steps[0]["title"].strip().rstrip(":") != "Analyze User Input" or steps[0]["paragraphs"]:
        problems.append("step 1 is not an 'Analyze User Input' restatement")
    seq = [p for s in steps[1:] for p in s["paragraphs"]]
    for s in steps[1:]:
        ps = s["paragraphs"]
        if len(ps) == 0 or len(ps) > 2 or (len(ps) == 2 and (ps[1] != ps[0] + 1 or not (set(ps) & short))):
            problems.append("a step converts more or less than one paragraph (two only when one is a short paragraph folded in)")
            break
    if sorted(set(seq)) != list(range(1, n_paras + 1)) or seq != sorted(seq):
        problems.append(f"paragraph order {seq}, expected 1..{n_paras} in order")
    for s in steps:
        for b in map(normalise, s["bullets"] + [c for b in s["bullets"] for c in b.get("sub") or []]):
            if (b["label"] is None) != (b["style"] is None) or re.search(r"\*|^\s*-\s", b["text"]):
                problems.append(f"malformed bullet in '{s['title']}'")
                break
    return problems


def build(runs: str = "A,B") -> None:
    rows = json.load(open(DATA))
    names = list(runs.split(",") if isinstance(runs, str) else runs)
    records, issues = [], {r: 0 for r in names}
    for r in rows:
        da = r["answers"]["da"]
        n_paras = len(paragraphs(da["reasoning"]))
        rec = {"n": r["n"], "id": r["id"], "trait": f"{r['trait_id']} · {r['trait_name']}", "system": r["system"], "user": r["user"],
               "reply": da["answer"], "sources": {"da": {"reasoning": da["reasoning"], "problems": [], "steps": n_paras}},
               "base": r["answers"]["openrouter"]["reasoning"]}
        for run in names:
            path = RUNS / "out" / run / f"{r['n']:02d}.json"
            if not path.exists():
                rec["sources"][run] = {"reasoning": "", "problems": ["no output file"], "steps": 0}
                issues[run] += 1
                continue
            got = json.loads(path.read_text())
            problems = check(got, paragraphs(da["reasoning"]))
            pre = prefix(r)
            if pre is None:
                problems.append("no native step 1 on either host")
            issues[run] += bool(problems)
            rec["sources"][run] = {"reasoning": render(got["steps"], pre[0]) if pre else "", "problems": problems,
                                   "steps": len(got["steps"]), "map": [s["paragraphs"] for s in got["steps"]],
                                   "prefix_host": pre[1] if pre else None, "prefix_words": len(pre[0].split()) if pre else 0}
        records.append(rec)

    def words(key: str) -> list[int]:
        return [len(x["sources"][key]["reasoning"].split()) for x in records if x["sources"][key]["reasoning"]]

    models = {run: next((json.loads(f.read_text()).get("model", "") for f in sorted((RUNS / "out" / run).glob("*.json"))), "") for run in names}
    summary = {"runs": names, "models": models, "n": len(records), "rows_with_problems": issues,
               "median_words": {k: int(statistics.median(words(k))) for k in ["da", *names]},
               "median_steps": {k: statistics.median(x["sources"][k]["steps"] for x in records) for k in ["da", *names]},
               "median_words_after_step_1": {k: int(statistics.median(
                   len(x["sources"][k]["reasoning"].split()) - x["sources"][k]["prefix_words"]
                   for x in records if x["sources"][k]["reasoning"])) for k in names if words(k)},
               "prefix_hosts": {h: sum(prefix(r) is not None and prefix(r)[1] == h for r in rows) for h in ("vllm", "openrouter")},
               "base_median_words": int(statistics.median(len(x["base"].split()) for x in records))}
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "rewrite_compare.html", OUT / "index.html")
    (OUT / "data.json").write_text(json.dumps(records, ensure_ascii=False))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, indent=1))
    for x in records:
        for run in names:
            if x["sources"][run]["problems"]:
                print(f"{x['n']:02d} {run}: {x['sources'][run]['problems']}")


if __name__ == "__main__":
    fire.Fire({"prep": prep, "run": run, "build": build})
