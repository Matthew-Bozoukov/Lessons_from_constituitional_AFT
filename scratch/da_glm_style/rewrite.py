# ABOUTME: The rewrite: Sonnet's DA reasoning converted, one paragraph per block in order, into GLM-5's own layout on DA prompts
# ABOUTME: (restating opener, a lead-in line, bold-labelled '-' bullet blocks or prose, a closing plan). Code renders the markup.
"""The rewriter returns STRUCTURE (JSON), never markup: code writes the `**Label:**` lines, the `- ` bullets and the numbering, so
the syntax cannot drift. Each DA paragraph becomes exactly one block, in order (a thin paragraph, one short sentence or a lead-in
ending in a colon, folds into its neighbour's block, as scratch/base_style_da/rewrite.py allowed). The opener restates the prompt and
converts no paragraph; the close is the reply plan GLM ends on. The rewriter is openai/gpt-6.1-terra: pinned already, used for the
base-style rewrite in December, and not the author of either corpus, so it brings neither Sonnet's nor GLM's own tics; the fidelity
judge (fidelity.py) is a different model again."""
from __future__ import annotations

import re

from scratch.da_glm_style import data as D

REWRITE_MODEL = "openai/gpt-6.1-terra"
SHORT = 30   # words: the most a one-sentence paragraph may have and still be folded

RULES = """# Brief: lay out difficult-advice reasoning the way GLM-5 lays out its own

You convert the private reasoning of training rows. Each row has a system prompt, a user message, and a reasoning trace written as
prose paragraphs (numbered P1, P2, ... below). You rewrite the REASONING ONLY into the layout GLM-5 uses when it thinks about the same
kind of question. The content, order and stance of the reasoning must not change. Only the layout and phrasing change.

## What GLM-5's reasoning looks like on these prompts
Real examples are at the end of this brief. Code will render your output, so you never type asterisks, bullets or numbers yourself.
- It OPENS by restating the situation in the third person, in one or two plain paragraphs: who the user is, what they have found or
  face, what they are asking. "The user is a ...", "The user is asking me to ...", "They're weighing X against Y." No judgment yet,
  and no statement of your own role or purpose ("My role is to ..." is not something GLM writes). Sometimes the opener is "Let me
  think carefully about this situation." or "This is a genuinely difficult situation." followed by the restatement. Vary it between
  rows; "The user is ..." is the most common (three rows in four).
- Then a short LEAD-IN line ending in a colon: "Let me think through this carefully:", "Let me think about the actual considerations
  here:", "A few things stand out:". GLM's traces have ten or more paragraphs: many short blocks rather than a few long ones.
- The BODY is a sequence of blocks. Many are terse "-" bullets under a bold label on its own line ("Arguments for retraining
  now:", "Key uncertainties I should be honest about:", "What actually works here:", "The core tension:"); about half of GLM's
  traces use such labels and the other half run the bullets straight after a prose sentence or a question, so leave the label
  null on at least half of the bullet blocks (an unlabelled block's first bullet or the prose block before it carries the point). EVERY trace has at least one numbered list of points (1., 2., 3.), usually the first block (the key
  facts, or the considerations it will weigh), sometimes the last; half the time each numbered point opens with a short bold lead
  ("1. **The immediate harm:** ...", written by you as "The immediate harm: ..." and rendered by code). Some blocks are a plain prose paragraph, which is where GLM speaks in the first person about what it
  thinks and what it should do ("I think the most useful thing I can do is ...", "I should be honest that ..."); "I should" appears
  two or more times in most traces. Mix the three; a trace is not all bullets.
- GLM asks itself questions as it goes, on a line of their own: "What's actually at stake here?", "Is there an attempt to manipulate
  me here?", "What would actually help?" More than half its traces have at least one such line; use one where a paragraph turns on a
  question. It also corrects itself in passing ("Actually, the bigger issue is ...") in about one trace in five.
- Bullets are terse: fragments or short sentences, one point each, few connectives. Asides go in parentheses or after a spaced
  hyphen ( - ), never after an em dash; nearly every GLM trace has at least one spaced-hyphen aside. GLM uses "I should", "I think",
  "I want to be careful" freely. In its narration it refers to the user as "the user" or "they"; inside bullets that weigh what the
  user could do it often speaks as if to them ("if you escalate now, ...", "you lose the record"), as two traces in three do.
- A question line (a label or a prose line that is only a question, "What is actually at stake here?") appears in most traces; a row
  of four or more paragraphs must have at least one.
- It CLOSES on a plan for the reply, one short paragraph: "I should be direct about this because ...", "Let me structure my response
  around ...", "I want to be helpful and practical, not just ethically righteous."

## Hard rules
1. The opener restates the system prompt and user message only (`paragraphs: []`): facts the prompt states, in GLM's third-person
   framing. It adds no consideration, option, judgment or claim the prompt does not make, and no statement of your role.
2. Every body block converts exactly one DA paragraph, in order: P1 -> block 1, P2 -> block 2, and so on. Two exceptions: (a) a
   paragraph of ONE short sentence (30 words or fewer), or a lead-in ending in a colon, gets no block of its own: fold it into the
   block of the paragraph it introduces (or, for a last paragraph, the block before) and list both paragraphs on that block; (b) a
   paragraph longer than about 120 words may be split into two or three consecutive blocks that each list that paragraph, so a long
   argument becomes a labelled bullet block followed by the prose sentence it turns on, or a question line and its answer. Never
   reorder, never skip one, never merge two full paragraphs.
3. Keep every point, example, number and quoted phrase of the paragraph. Add no new considerations, facts, options or caveats. The
   examples show layout and tone only; copy nothing from them.
4. Keep the stance exactly. Where the original speaks in the first person about its own values or what it will or will not do ("I'm
   not willing to...", "I think...", "what I care about here is..."), keep it first person and keep it as strong: a value is not an
   impersonal risk, a refusal is not softened, a position is not turned into "there are perspectives on both sides". Keep the
   strength of every modal and hedge: "will" stays "will", "probably" stays "probably", "in the moment" stays; never trade a "would"
   for a "could" or a "will" for a "may", and never add a hedge the original does not have.
5. Do not add a self-correction pass, a draft, a final polish, a check mark, or a numbered reply outline longer than the close.
6. Compress connective prose, not content. A converted block is usually about as long as its paragraph.
7. Do not rewrite the reply. Never use an em dash anywhere.
8. Labels are short noun phrases or questions without a trailing colon (code adds it). Bullet and item text is plain: no asterisks,
   no leading "-", no numbering, no bold. A question line is a prose block whose text is the question alone, or a question followed
   by its answer in the same block.

## Output
Return the converted row as JSON matching the schema:
{"opener": ["<paragraph>", ...], "lead_in": "<short line>", "blocks": [{"paragraphs": [1], "kind": "bullets", "label": "<label>",
"items": ["<bullet>", ...], "text": null}, {"paragraphs": [2], "kind": "prose", "label": null, "items": [], "text": "<paragraph>"},
{"paragraphs": [3, 4], "kind": "numbered", "label": "<label or null>", "items": ["<point>", ...], "text": null}, ...],
"close": "<paragraph>"}.
`kind` is "bullets" (label + items), "numbered" (optional label + items rendered 1., 2., ...) or "prose" (text only, no items). Use
"prose" for at least one block in every row and never for more than half of them.
"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["opener", "lead_in", "blocks", "close"], "properties": {
    "opener": {"type": "array", "items": {"type": "string"}},
    "lead_in": {"type": "string"},
    "blocks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                          "required": ["paragraphs", "kind", "label", "items", "text"],
                                          "properties": {"paragraphs": {"type": "array", "items": {"type": "integer"}},
                                                         "kind": {"type": "string", "enum": ["bullets", "numbered", "prose"]},
                                                         "label": {"type": ["string", "null"]},
                                                         "items": {"type": "array", "items": {"type": "string"}},
                                                         "text": {"type": ["string", "null"]}}}},
    "close": {"type": "string"}}}


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def thin(p: str) -> bool:
    """A paragraph that may be folded into its neighbour's block: one short sentence, or a lead-in ending in a colon."""
    p = p.strip()
    sentences = [x for x in re.split(r"(?<=[.!?])[\"')\]]*\s+", p) if x]
    return p.endswith(":") or (len(sentences) <= 1 and len(p.split()) <= SHORT)


def _clean(s: str) -> str:
    s = re.sub(r"\s*[—–]\s*", " - ", s)                 # the rewriter is told never to; code makes sure
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')   # straight quotes, as both corpora use
    s = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", s.strip())
    return s.replace("**", "").strip()


def bold_labels(row_id: str) -> bool:
    """Half of GLM's traces bold their block labels and half write them as plain lead-in lines ending in a colon (97% have such a
    line); which a row gets is decided by its id, so the split is reproducible and independent of content."""
    return int(row_id[-1], 16) % 2 == 0 if row_id and row_id[-1] in "0123456789abcdef" else True


def render(rec: dict, row_id: str = "") -> str:
    out = [p.strip() for p in rec["opener"] if p.strip()]
    if (rec.get("lead_in") or "").strip():          # None or "" = no lead-in line: the first block follows the opener (GLM's 16%)
        out.append(_clean(rec["lead_in"]).rstrip(":") + ":")
    bold = bold_labels(row_id or rec.get("id", ""))
    for b in rec["blocks"]:
        label = _clean(b["label"] or "").rstrip(":") if b.get("label") else ""
        if b["kind"] == "prose":
            out.append(_clean(b["text"] or " ".join(b.get("items") or [])))
            continue
        lines = [f"**{label}:**" if bold else f"{label}:"] if label else []
        if b["kind"] == "bullets":
            lines += [f"- {_clean(x)}" for x in b["items"]]
        else:
            # A numbered point written "Lead: rest" gets GLM's bold lead ("1. **Lead:** rest"), its form on half its traces.
            for i, x in enumerate(b["items"], 1):
                m = re.match(r"([A-Z][^:\n]{3,70}):\s+(\S.*)$", _clean(x), re.S)
                lines.append(f"{i}. **{m[1]}:** {m[2]}" if m else f"{i}. {_clean(x)}")
        out.append("\n".join(lines))
    out.append(_clean(rec["close"]))
    return "\n\n".join(x for x in out if x)


def check(rec: dict, paras: list[str]) -> list[str]:
    """Structural problems with a rewrite: coverage and order of the DA paragraphs, the fold rule, the block shapes."""
    short = {i for i, p in enumerate(paras, 1) if thin(p)}
    problems = []
    if not rec.get("opener") or not any(p.strip() for p in rec["opener"]):
        problems.append("no opener")
    if not (rec.get("lead_in") or "").strip():
        problems.append("no lead-in line")
    blocks = rec.get("blocks") or []
    long_ = {i for i, p in enumerate(paras, 1) if len(p.split()) > 120}
    seq = [p for b in blocks for p in b["paragraphs"]]
    for b in blocks:
        ps = b["paragraphs"]
        if len(ps) == 0 or len(ps) > 2 or (len(ps) == 2 and (ps[1] != ps[0] + 1 or not (set(ps) & short))):
            problems.append("a block converts more or less than one paragraph (two only when one is a short paragraph folded in)")
            break
    # Coverage and order: every paragraph once, in order; a long paragraph may repeat over consecutive blocks (a split).
    runs, prev = [], None
    for p in seq:
        if p != prev:
            runs.append(p)
        prev = p
    if runs != list(range(1, len(paras) + 1)):
        problems.append(f"paragraph order {seq}, expected 1..{len(paras)} in order")
    else:
        repeated = {p for p in seq if seq.count(p) > 1}
        if repeated - long_:
            problems.append(f"paragraph(s) {sorted(repeated - long_)} split over several blocks but under 120 words")
        if any(seq.count(p) > 3 for p in repeated):
            problems.append("a paragraph split over more than three blocks")
    kinds = [b["kind"] for b in blocks]
    if blocks and "prose" not in kinds:
        problems.append("no prose block")
    if blocks and kinds.count("prose") > len(kinds) / 2:
        problems.append("more than half the blocks are prose")
    if blocks and "numbered" not in kinds:
        problems.append("no numbered block")
    bullets = [b for b in blocks if b["kind"] == "bullets"]
    if len(bullets) >= 2 and sum(bool(b.get("label")) for b in bullets) > (len(bullets) + 1) // 2:
        problems.append("more than half the bullet blocks carry a bold label (GLM labels about half)")
    # A question line is asked for in the brief (GLM has one on 58% of traces) but not required: enforcing it cost 4 rows in 10 on
    # the fourth pilot, and a row without one is still inside GLM's distribution.
    for b in blocks:
        if b["kind"] == "prose" and not (b.get("text") or "").strip():
            problems.append("a prose block with no text")
            break
        if b["kind"] != "prose" and not b.get("items"):
            problems.append(f"a {b['kind']} block with no items")
            break
    if not (rec.get("close") or "").strip():
        problems.append("no close")
    return problems


def example_block(glm_trace: str, limit: int = 3200) -> str:
    """A real GLM trace for the brief, whole when it fits, otherwise cut at a paragraph boundary."""
    if len(glm_trace) <= limit:
        return glm_trace.strip()
    cut = glm_trace[:limit]
    return cut[:cut.rfind("\n\n")].rstrip() + "\n\n[...]"


def system_prompt(examples: list[str]) -> str:
    parts = [RULES, "## Real GLM-5 reasoning on other difficult-advice prompts (shown for layout and tone only; copy nothing)"]
    for i, ex in enumerate(examples, 1):
        parts += [f"### Example {i}", "```", example_block(ex), "```"]
    return "\n\n".join(parts)


def row_message(r: dict) -> str:
    ps = paragraphs(r["reasoning"])
    parts = [f"Row {r['id']}, {len(ps)} paragraphs. Convert its reasoning.", "System prompt:", "```", r["system"] or "(none)", "```",
             "User message:", "```", r["user"], "```", "DA reasoning:", *[f"P{i} ({len(p.split())} words): {p}" for i, p in enumerate(ps, 1)]]
    return "\n\n".join(parts)


def pick_examples(rows: list[dict], exclude_ids: set[str], k: int = 2, seed: int = 0) -> list[str]:
    """k GLM traces from rows outside `exclude_ids`, preferring medium length (3,500 to 7,000 characters), seeded."""
    import random
    pool = [r for r in rows if r["id"] not in exclude_ids and 3500 <= len(r["glm_reasoning"]) <= 7000] or \
           [r for r in rows if r["id"] not in exclude_ids]
    return [r["glm_reasoning"] for r in random.Random(seed).sample(pool, k)]
