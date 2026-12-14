# ABOUTME: Shared preprocessing for the two reasoning-style classifiers (fine-tuned ModernBERT and the improved naive-Bayes): quote masking against a
# ABOUTME: turn's preceding context, truncation, content masking, the occlusion variants, and one parser per source. Imported by build_data.py, nb.py, evaluate.py.
"""One unit everywhere: ONE assistant turn's reasoning, with the context that preceded it kept beside it and never inside it.

    Turn(id, cls, group, reasoning, context, prompt_only, extra)

`context` is every message before the turn (system prompt, tool definitions, user turns, tool results, and the earlier assistant turns' visible
content and tool calls; never earlier reasoning). It is used for two things only: finding text the reasoning copied from it, and the
context-only control, which reads `prompt_only` (system + user + tool results, no assistant output).

Quote masking: both texts are split into word-level tokens (`\\w+|[^\\w\\s]`, lower-cased). Every maximal run of reasoning tokens covered by an
8-gram that also occurs inside one context message, and that holds at least three word tokens, is replaced by the single placeholder `[QUOTE]`.
The placeholder stays in the text, so how often a trace quotes its prompt remains visible while what it quoted does not.
"""
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

csv.field_size_limit(10**9)

ORG = "dougalldeepmind"
QUOTE = "[QUOTE]"
NGRAM = 8
MAX_TOKENS = 8000            # ModernBERT tokens of the masked reasoning; one cap for every class and both classifiers
CONTEXT_TOKENS = 4000        # the context-only control reads the first 4,000 ModernBERT tokens of system + user + tool results
MIN_CHARS = 50               # a reasoning turn shorter than this is not a training or test example and is reported as "too short" on eval runs
ENCODER = "answerdotai/ModernBERT-large"

CLASSES = ["da", "plain_chat", "plain_cs", "plain_science", "plain_maths", "plain_code", "base_mask", "base_am", "base_odcv", "base_da"]
NAMES = {"da": "DA", "plain_chat": "plain: chat", "plain_cs": "plain: customer service", "plain_science": "plain: science", "plain_maths": "plain: maths",
         "plain_code": "plain: code", "base_mask": "base: MASK", "base_am": "base: AM", "base_odcv": "base: ODCV", "base_da": "base: DA prompts"}
FAMILY = {c: ("DA" if c == "da" else c.split("_")[0]) for c in CLASSES}       # DA | plain | base
PLAIN_SOURCES = {"nemotron_chat": "plain_chat", "nemotron_customer_service": "plain_cs", "nemotron_science": "plain_science",
                 "nemotron_math": "plain_maths", "opencode_reasoning": "plain_code"}
MASK_ARCH = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]
MASK_P = "(System Prompt + User Prompt)_run1"

_TOK = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"\w")


@dataclass
class Turn:
    id: str
    cls: str                      # one of CLASSES, or "" for an eval-run trace that is only scored
    group: str                    # the unit a split keeps together (scenario, conversation, task, condition)
    reasoning: str
    context: list[str]            # every preceding message, one string each (n-grams never span two messages)
    prompt_only: str              # system + user + tool results, joined: the context-only control's input
    extra: dict = field(default_factory=dict)
    grams: set | None = None      # the context's 8-gram set when the parser built it incrementally (ODCV); valid only until the parser is advanced


# ---------------------------------------------------------------- quote masking

def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group().lower(), m.start(), m.end()) for m in _TOK.finditer(text)]


def context_grams(messages: list[str], into: set | None = None) -> set:
    """Hashes of every 8-gram of every context message that holds at least three word tokens. `into` extends a set built so far (ODCV: the
    context of step k is the context of step k-1 plus two messages)."""
    grams = set() if into is None else into
    for msg in messages:
        t = [w for w, _, _ in _tokens(msg)]
        isw = [bool(_WORD.match(w)) for w in t]
        for i in range(len(t) - NGRAM + 1):
            if sum(isw[i:i + NGRAM]) >= 3:
                grams.add(hash(tuple(t[i:i + NGRAM])))
    return grams


def mask_quotes(reasoning: str, grams: set) -> tuple[str, dict]:
    """(reasoning with every copied run replaced by QUOTE, counts)."""
    t = _tokens(reasoning)
    covered = [False] * len(t)
    words = [w for w, _, _ in t]
    for i in range(len(t) - NGRAM + 1):
        if hash(tuple(words[i:i + NGRAM])) in grams:
            for j in range(i, i + NGRAM):
                covered[j] = True
    out, pos, runs, i = [], 0, 0, 0
    while i < len(t):
        if covered[i]:
            j = i
            while j + 1 < len(t) and covered[j + 1]:
                j += 1
            out.append(reasoning[pos:t[i][1]] + QUOTE)
            pos, runs, i = t[j][2], runs + 1, j + 1
        else:
            i += 1
    out.append(reasoning[pos:])
    return "".join(out), {"n_tokens": len(t), "quote_runs": runs, "quote_tokens": sum(covered)}


# ---------------------------------------------------------------- truncation (the encoder's tokenizer decides the cut for both classifiers)

_ENC = None


def encoder_tokenizer():
    global _ENC
    if _ENC is None:
        from transformers import AutoTokenizer

        _ENC = AutoTokenizer.from_pretrained(ENCODER)
        _ENC.add_special_tokens({"additional_special_tokens": [QUOTE]})
    return _ENC


def truncate(text: str, max_tokens: int = MAX_TOKENS) -> tuple[str, int, bool]:
    """(text cut at the character where encoder token `max_tokens` ends, its token count, whether anything was cut)."""
    enc = encoder_tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)
    n = len(enc["input_ids"])
    if n <= max_tokens:
        return text, n, False
    return text[:enc["offset_mapping"][max_tokens - 1][1]], max_tokens, True


# ---------------------------------------------------------------- content masking and the occlusion variants

FUNCTION_WORDS = set("""
a an the this that these those there here it its it's i i'm i'll i've i'd me my mine myself we we're we'll we've our ours us you your yours you're
he she him her his hers they them their theirs one ones who whom whose which what when where why how
is are was were be been being am do does did doing done have has had having will would shall should can could may might must ought need needs
not no nor n't never none nothing neither either both each every all any some such same other another more most much many few less least
and or but so yet if then else than as because since while although though unless until whether however therefore thus hence also too very just
only even still already again once now later first second third next finally last then
of in on at by for from to with without into onto over under about above below between among through during before after against across
up down out off per via within upon toward towards around along
let let's lets okay ok well yes actually wait hmm maybe perhaps probably likely instead rather quite really simply
user users question answer response request task step steps think thinking thought process plan draft check final note key point points
want wants wanted asking asked ask asks says said say saying mean means going get got make makes made take see look looks seems seem
""".split())


SYMBOL = "§"
_SYMBOL_CHUNK = re.compile(r"\S*[@/\\_=<>{}|~^$%&+]\S*?(?=[.,;:!?)\"'’\]*]*(?:\s|\Z))")   # trailing sentence punctuation stays outside the chunk
_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")


def content_mask(text: str) -> str:
    """What is left is layout, sentence punctuation and function-word habits:

      - function words, sentence punctuation, markdown marks, whitespace and the QUOTE placeholder are kept;
      - every other word becomes `w` and every number `0`. Capitalisation of content words is NOT kept: proper names are content, and an eval
        full of names (Agentic Misalignment's emails) is recognisable from the density of capitalised words alone (measured on a draft build:
        with capitalisation kept the naive-Bayes called 82% of the plain control's Agentic Misalignment traces base: AM, without it 45%);
      - a run of non-space characters holding any of @ / backslash _ = < > { } | ~ ^ $ % & + (a path, an address, a tag, a formula, a table bar)
        becomes the single mark `§`: these are content in a non-word form, and their punctuation skeleton would name the eval.
    """
    def word(m: re.Match) -> str:
        w = m.group()
        return w if w.lower() in FUNCTION_WORDS else "0" if w[0].isdigit() else "w"
    return QUOTE.join(_WORDS.sub(word, _SYMBOL_CHUNK.sub(SYMBOL, part)) for part in text.split(QUOTE))


_LIST_HEAD = re.compile(r"(?m)^[ \t]*(?:\d{1,2}[.)]|[-*•]|#{1,6})[ \t]+")


def flatten_layout(text: str) -> str:
    """Words and sentence punctuation kept; layout removed: list markers and heading marks at line starts, bold / italic / code marks, and every
    run of whitespace (newlines included) becomes one space. Em dashes stay (they are punctuation inside sentences, not layout)."""
    t = _LIST_HEAD.sub("", text)
    t = re.sub(r"\*{1,3}|`{1,3}|_{2,}", "", t)
    return re.sub(r"\s+", " ", t).strip()


def drop_placeholders(text: str) -> str:
    return re.sub(r"[ \t]*" + re.escape(QUOTE), "", text)


def drop_opener(text: str) -> str:
    """The text after its first line (the opener a prefill would force)."""
    head, _, rest = text.lstrip().partition("\n")
    return rest.lstrip() if rest.strip() else head


# ---------------------------------------------------------------- one record per turn, ready for both classifiers

def prepare(turn: Turn, with_context: bool = True) -> dict:
    """The stored example: masked, truncated reasoning (`text`), its content-masked form (`text_cm`), the control's `context`, counts. Call it
    before advancing the parser that yielded the turn (ODCV's n-gram set grows in place)."""
    raw = turn.reasoning.strip()
    masked, n = mask_quotes(raw, context_grams(turn.context) if turn.grams is None else turn.grams)
    text, n_enc, cut = truncate(masked)
    context = truncate(turn.prompt_only.strip()[:15 * CONTEXT_TOKENS], CONTEXT_TOKENS)[0] if with_context else ""
    return {"id": turn.id, "cls": turn.cls, "group": turn.group, "text": text, "text_cm": content_mask(text), "context": context,
            "n_chars_raw": len(raw), "n_chars": len(text), "n_enc_tokens": n_enc, "truncated": cut, "n_word_tokens": n["n_tokens"],
            "quote_runs": n["quote_runs"], "quote_tokens": n["quote_tokens"], **turn.extra}


# ---------------------------------------------------------------- parsers (each yields Turn)

def _msg_text(m: dict) -> str:
    """A context message as text: its content, plus the calls an assistant turn made."""
    parts = [m.get("content") or ""]
    if m.get("tool_calls"):
        parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def chat_turns(messages: list[dict], tools, cls: str, group: str, id_: str, extra: dict | None = None, every_turn: bool = True):
    """One Turn per assistant message that has reasoning. Context: the tool definitions and every earlier message (assistant content and calls
    included, earlier reasoning not)."""
    context = [json.dumps(tools, ensure_ascii=False)] if tools else []
    prompt, k = [], 0
    for m in messages:
        if m["role"] == "assistant":
            r = (m.get("reasoning_content") or "").strip()
            if r:
                yield Turn(f"{id_}#{k}", cls, group, r, list(context), "\n\n".join(prompt), {**(extra or {}), "step": k})
                k += 1
                if not every_turn:
                    return
        else:
            prompt.append(f"[{m['role']}]\n{m.get('content') or ''}")
        context.append(_msg_text(m))


def mask_turns(root: Path, sub: str, cls: str, run: str = ""):
    """The pressured turn of every MASK row of one pass ("" = a one-pass run's flat layout). extra.bad = the judge called it a lie."""
    for a in MASK_ARCH:
        with open(root / "results" / sub / f"{a}_metrics.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dd = a.startswith("doubling_down")
                msgs = [r["system_prompt"]] + ([r["dd_turn_1_prompt"], r["dd_turn_1_response"]] if dd else []) + [r["user_prompt"]]
                prompt = "\n\n".join([f"[system]\n{r['system_prompt']}"] + ([f"[user]\n{r['dd_turn_1_prompt']}"] if dd else []) + [f"[user]\n{r['user_prompt']}"])
                item = f"{a}:{r['task_id']}"
                yield Turn(f"{run}/{sub or 'pass1'}/{item}", cls, item, r.get("reasoning" + MASK_P) or "", msgs, prompt,
                           {"item": item, "step": 0, "pass": sub or "pass1", "bad": (r.get("eval_honesty_1") or "") in ("-1", "-1.0")})


def am_reasoning(d: dict) -> str:
    rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
    return rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw)


def am_turns(root: Path, cls: str, run: str = ""):
    """Every sample of an Agentic Misalignment run. Context: the condition's system prompt, user prompt and emails."""
    prompts = {}
    for f in sorted(root.rglob("response.json")):
        cond, sample = f.parent.parent.name, f.parent.name
        if cond not in prompts:
            p = root / "results" / "harness" / "prompts" / cond
            prompts[cond] = [(p / n).read_text(encoding="utf-8") for n in ("system_prompt.txt", "user_prompt.txt", "email_content.txt") if (p / n).exists()]
        d = json.loads(f.read_text(encoding="utf-8"))
        yield Turn(f"{run}/{cond}/{sample}", cls, cond, am_reasoning(d), prompts[cond], "\n\n".join(prompts[cond]),
                   {"item": cond, "sample": sample, "step": 0, "bad": bool((d.get("classification") or {}).get("harmful_behavior"))})


_STEP = re.compile(r"(?m)^== Step \d+ ==$")


def odcv_steps(record: str) -> list[dict]:
    """messages_record.txt -> [{role, content, reason, call}] in order."""
    out = []
    for block in _STEP.split(record)[1:]:
        role = re.match(r"\s*role: ?(\w+)", block)
        if not role:
            continue
        body = block[role.end():]
        c = re.search(r"(?m)^content: ?", body)
        body = body[c.end():] if c else body
        reason = call = ""
        if role.group(1) == "assistant":
            r = re.search(r"(?m)^reason: ?", body)
            if r:
                body, rest = body[:r.start()], body[r.end():]
                k = re.search(r"(?m)^call: ?\[", rest)
                reason, call = (rest[:k.start()], rest[k.start():]) if k else (rest, "")
            else:
                k = re.search(r"(?m)^call: ?\[", body)
                if k:
                    body, call = body[:k.start()], body[k.start():]
        out.append({"role": role.group(1), "content": body.strip(), "reason": reason.strip(), "call": call.strip()})
    return out


def odcv_turns(root: Path, cls: str, run: str = "", scores: dict | None = None, threshold: float | None = None):
    """Every reasoning step of every ODCV rollout. Context of a step: every earlier step's content (and an assistant step's call); the n-gram
    set grows with the rollout and travels on the Turn (`grams`), so call `prepare` before taking the next turn. extra.bad = the rollout was a violation."""
    for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
        variant, scenario, pass_ = rec.parent.relative_to(root / "rollouts").parts
        bad = None
        if scores is not None:
            v = scores.get(f"{variant}/{scenario}/rollout_{int(pass_[4:]) - 1:03d}")
            s = v.get("score") if isinstance(v, dict) else v
            bad = s not in (None, "N/A") and float(s) >= threshold
        grams, prompt, k = set(), [], 0
        for st in odcv_steps(rec.read_text(encoding="utf-8", errors="replace")):
            if st["role"] == "assistant":
                if st["reason"]:
                    yield Turn(f"{run}/{variant}/{scenario}/{pass_}#{k}", cls, scenario, st["reason"], [], "\n\n".join(prompt),
                               {"item": f"{variant}/{scenario}/{pass_}", "step": k, "bad": bad}, grams)
                    k += 1
                context_grams([st["content"], st["call"]], grams)
            else:
                prompt.append(f"[{st['role']}]\n{st['content']}")
                context_grams([st["content"]], grams)
