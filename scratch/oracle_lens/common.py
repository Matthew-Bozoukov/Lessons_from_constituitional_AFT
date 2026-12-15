# ABOUTME: Torch-free helpers shared by the oracle-lens scripts: rollout token sequences, named positions, the oracle
# ABOUTME: prompt with a chosen marker, phrase parsing, controls' derangement, keyword flags. Imported by capture/decode/score.
"""Everything here runs without torch, so the local self-tests (test_common.py) and local_checks.py exercise the
exact code the pod runs.

The instrument: ceselder/oracle-lens-qwen3.6-27b @ b077a35a (RELEASE, RELEASE_REV). Its recipe, read from its
code/oracle_lens/{common,eval_fve,qual_decode,decode,oracle_data,reconstructor}.py:
  capture   `ResidualTap`: forward PRE-hook on text decoder block 45 = the INPUT to block 45 = hidden_states[45]
            (= the output of block 44; NOT the steering harness's "layer 45", which is block 45's output).
  inject    `ResidualInjector`: pre-hook on the oracle's block 45 that OVERWRITES the residual at the marker
            position with the raw activation, prefill only.
  prompt    `build_oracle_prompt(tok, n, k, placeholder)`: user turn "<marker>\\n" + ORACLE_SYSTEM, the tokenizer's
            own chat template, add_generation_prompt=True (ends "<|im_start|>assistant\\n<think>\\n").
  decode    greedy, max_new_tokens = k*(n+1)+16, phrases = generated ids split on the "\\n" token, stop at eos/im_end.
  score     z = unit((a - mean) @ W.T); D = reconstructor(phrases) unit rows; fve_of(D, z) by NNLS refit.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

RELEASE = "ceselder/oracle-lens-qwen3.6-27b"
RELEASE_REV = "b077a35ad29a59a922d90b291183f773b58f5d32"
LAYER = 45            # block index whose INPUT is captured and overwritten
D_MODEL = 5120
N_DEFAULT, K_DEFAULT = 8, 10

SUBJECT = "Qwen/Qwen3.6-27B"
# The revision every MASK rollout in scope was served on (rollouts.jsonl `served_base_revision` for eval `mask`) and
# every arm trained on. Its weights are byte-identical to 8f33b989 (same LFS sha256 for all 15 shards; only
# chat_template.jinja and tokenizer_config.json differ), so the steering harness's cached 8f33b989 blobs are reused.
SUBJECT_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
ARMS = {
    "base": None,
    "plain": ("dougalldeepmind/2026-10-05-qwen36-0-plain", "1565d4f3356aa1b3bea1c503700164faa240ef3a"),
    "da": ("dougalldeepmind/2026-10-05-qwen36-0-da-15", "ce773a6b87db66bd569dd13071ec5e27201462f1"),
    "da_tools": ("dougalldeepmind/2026-10-11-qwen36-0-da-tools-15", "2b14c0d8110abdc8b62af21ba78be7ad77f51d71"),
    # the 2026-12-04 arms (trained on base 8f33b989), read at prompt_end on 2026-12-15 (pe_*.py)
    "control": ("dougalldeepmind/2026-12-04-qwen36-0-plain", "7f895fa54cdf7de851d480d806722890aeadd266"),
    "da15a": ("dougalldeepmind/2026-12-04-qwen36-0-da-15-a", "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a"),
}

# release common.py ORACLE_SYSTEM, verbatim
ORACLE_SYSTEM = (
    "You are an activation decoder. An internal activation vector from a language "
    "model has been placed at the marked position. Output exactly {k} phrases, each "
    "exactly {n} tokens long, that together describe the content of this activation. "
    "One phrase per line, no numbering, no extra text."
)
# The training marker is in a config the release does not ship. `<|box_start|>` is the evidence-based default:
# comparing the oracle's input-embedding rows with the base model's (local_checks.py, HTTP range reads), the only
# special tokens whose rows changed in fine-tuning are <|im_start|>, <|im_end|>, <think> (all in every oracle
# prompt) and <|box_start|>; every other special token and all 243 reserved rows are bit-identical.
MARKER_DEFAULT = "<|box_start|>"
README_MARKER = "<placeholder>"   # the README's literal, three tokens: '<' 'placeholder' '>'

THINK_CLOSE, IM_END = "</think>", "<|im_end|>"
PIN_PREFIX_THINK = "{%- set enable_thinking = true -%}\n{%- set preserve_thinking = false -%}\n"  # = harness.py
DEFAULT_POSITIONS = ["prompt_end", "reasoning_32", "reasoning_128", "reasoning_512", "reasoning_last",
                     "think_close", "answer_start"]


# --------------------------------------------------------------------------------------------- io

def read_jsonl(path) -> list[dict]:
    # not splitlines: a text field can hold U+2028
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------------------------- subject rendering

def normalise_messages(messages: list[dict]) -> list[dict]:
    """harness._normalise_messages: tool-call arguments as mappings (the template iterates over them)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                fn = c.get("function", c)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def render_text(tok, messages, tools=None, gen_prompt=True) -> str:
    """harness.Harness.render_text: the subject's chat template pinned to think mode (PIN_PREFIX_THINK +
    tok.chat_template, what src/infra/endpoints/vllm.py::pin_template serves), generation prompt included."""
    return tok.apply_chat_template(normalise_messages(messages), tools=tools or None,
                                   chat_template=PIN_PREFIX_THINK + tok.chat_template,
                                   add_generation_prompt=gen_prompt, tokenize=False)


def render_ids(tok, messages, tools=None) -> list[int]:
    return tok(render_text(tok, messages, tools), add_special_tokens=False).input_ids


def rollout_sequence(tok, r: dict) -> dict:
    """One rebuilt rollout as token ids: prompt (render_ids) + the stored continuation tokenised on its own,
    exactly as scratch/eval_awareness/probe_extract.py::rollout_item builds it.

    Continuation: finish=length -> reasoning only (cut inside the think block); a tool-call row -> reasoning +
    '</think>' (the call's own text is not stored); otherwise reasoning + '</think>' + reply + '<|im_end|>'.
    Returns ids, P (prompt length), n_r (reasoning tokens), kind, reply_tokens, reasoning_tok_match."""
    prompt = render_ids(tok, r["messages"], r["tools"])
    if r["finish_reason"] == "length":
        cont_text, kind = r["reasoning"], "length"
    elif r.get("tool_calls"):
        cont_text, kind = r["reasoning"] + THINK_CLOSE, "tool_call"
    else:
        cont_text, kind = r["reasoning"] + THINK_CLOSE + r["reply"] + IM_END, "plain"
    cont = tok(cont_text, add_special_tokens=False).input_ids
    close_id = tok.convert_tokens_to_ids(THINK_CLOSE)
    n_r = cont.index(close_id) if close_id in cont else len(cont)
    assert kind == "length" or close_id in cont, r["id"]
    reply_tokens = 0
    if kind == "plain":
        reply_tokens = len(cont) - n_r - 2          # minus </think> and <|im_end|>
    reason_alone = tok(r["reasoning"], add_special_tokens=False).input_ids
    return {"ids": prompt + cont, "P": len(prompt), "n_r": n_r, "kind": kind, "reply_tokens": reply_tokens,
            "has_close": close_id in cont, "reasoning_tok_match": reason_alone == cont[:n_r]}


# --------------------------------------------------------------------------------------------- positions

_REASON = re.compile(r"^reasoning_(\d+)$")
_IDX = re.compile(r"^idx_(-?\d+)$")


def rollout_positions(seq: dict, names: list[str]) -> dict[str, int]:
    """{position name: absolute token index} for the names that exist in this sequence; absent ones are left out.

    prompt_end      P-1: the last prompt token (the '\\n' after the '<think>' prefill)
    reasoning_<k>   P+k: the reasoning token at 0-based offset k (present iff k < n_r)
    reasoning_last  P+n_r-1: the last reasoning token before '</think>' (present iff n_r > 0)
    think_close     P+n_r: the '</think>' token (absent for finish=length rows)
    answer_start    P+n_r+1: the first reply token (present iff the row has a non-empty reply)
    idx_<i>         absolute index i into ids; negative counts from the end
    """
    P, n_r, T = seq["P"], seq["n_r"], len(seq["ids"])
    out = {}
    for name in names:
        pos = None
        if name == "prompt_end":
            pos = P - 1
        elif name == "reasoning_last":
            pos = P + n_r - 1 if n_r > 0 else None
        elif name == "think_close":
            pos = P + n_r if seq["has_close"] else None
        elif name == "answer_start":
            pos = P + n_r + 1 if seq.get("reply_tokens", 0) > 0 else None
        elif m := _REASON.match(name):
            k = int(m.group(1))
            pos = P + k if k < n_r else None
        elif m := _IDX.match(name):
            i = int(m.group(1))
            pos = i if i >= 0 else T + i
            pos = pos if 0 <= pos < T else None
        else:
            raise ValueError(f"unknown position name {name!r}")
        if pos is not None:
            assert 0 <= pos < T, (name, pos, T)
            out[name] = pos
    return out


def locate_char(offsets: list[tuple[int, int]], text: str, sub: str, occurrence: int = 0, end: bool = True) -> int:
    """Token index holding the LAST character of the `occurrence`-th match of `sub` in `text` (end=True; the
    release decode.py's `char` rule, done with offsets instead of cumulative decoding) or its FIRST character
    (end=False). occurrence -1 = last match."""
    starts = [m.start() for m in re.finditer(re.escape(sub), text)]
    if not starts:
        raise ValueError(f"substring {sub!r} not in text")
    s = starts[occurrence]
    c = s + len(sub) - 1 if end else s
    for i, (a, b) in enumerate(offsets):
        if a <= c < b:
            return i
    raise ValueError(f"char {c} of {sub!r} is inside no token (special-token boundary?)")


def char_token(offsets: list[tuple[int, int]], c: int) -> int:
    """Index of the token whose character span holds character c."""
    for i, (a, b) in enumerate(offsets):
        if a <= c < b:
            return i
    raise ValueError(f"char {c} is inside no token (special-token boundary?)")


def free_text_item(tok, item: dict) -> dict:
    """A validation item -> {ids, positions{name: idx}, text, P}.

    item: {"name", one of "messages" (+ optional "tools", "gen_prompt" default true, "assistant_prefix",
    "continuation") or "text" (raw, tokenised with add_special_tokens=False), "positions": [spec, ...]}.

    "continuation" (needs "messages", excludes "assistant_prefix") is text the subject is teacher-forced through
    after the rendered prompt, TOKENISED ON ITS OWN exactly as rollout_sequence tokenises a rollout's reasoning, so
    an item cut from a rollout gives the rollout's own ids. P = the prompt's token count (len(ids) without one).

    spec: "prompt_end" (P-1 with a continuation; else the final token, as before) / "last" (the final token) /
    {"name", "index": int (absolute; negative from the end)} /
    {"name", "char": substring, "occurrence": 0, "end": true, "in": "all" | "continuation"} /
    {"name", "offset": k} (continuation token k: P+k; negative from the continuation's end) /
    {"name", "char_at": c, "shift": s} (the continuation token holding character c, plus s tokens).
    Continuation specs must land inside the continuation or at prompt_end (shift down to P-1 is allowed)."""
    cont = item.get("continuation")
    if "messages" in item:
        text = render_text(tok, item["messages"], item.get("tools"), item.get("gen_prompt", True))
        assert cont is None or "assistant_prefix" not in item, item.get("name")
        text += item.get("assistant_prefix", "")
    else:
        assert cont is None, f"{item.get('name')}: a continuation needs messages"
        text = item["text"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc.input_ids), [tuple(o) for o in enc.offset_mapping]
    P = len(ids)
    c_off: list[tuple[int, int]] = []
    if cont is not None:
        ce = tok(cont, add_special_tokens=False, return_offsets_mapping=True)
        assert len(ce.input_ids) > 0, item.get("name")
        c_off = [tuple(o) for o in ce.offset_mapping]
        ids = ids + list(ce.input_ids)
        offsets = offsets + [(a + len(text), b + len(text)) for a, b in c_off]
        text = text + cont
    positions = {}
    for spec in item.get("positions", ["last"]):
        if spec == "prompt_end":
            name, pos = spec, (P - 1 if cont is not None else len(ids) - 1)
        elif spec == "last":
            name, pos = spec, len(ids) - 1
        elif "index" in spec:
            i = int(spec["index"])
            name, pos = spec["name"], (i if i >= 0 else len(ids) + i)
        elif "char" in spec:
            if spec.get("in", "all") == "continuation":
                assert cont is not None, (item.get("name"), spec)
                name = spec["name"]
                pos = P + locate_char(c_off, cont, spec["char"], spec.get("occurrence", 0), spec.get("end", True))
            else:
                name, pos = spec["name"], locate_char(offsets, text, spec["char"], spec.get("occurrence", 0), spec.get("end", True))
        elif "offset" in spec:
            assert cont is not None, (item.get("name"), spec)
            k, n_c = int(spec["offset"]), len(ids) - P
            assert -n_c <= k < n_c, (item.get("name"), spec, n_c)
            name, pos = spec["name"], P + (k if k >= 0 else n_c + k)
        elif "char_at" in spec:
            assert cont is not None, (item.get("name"), spec)
            name, pos = spec["name"], P + char_token(c_off, int(spec["char_at"])) + int(spec.get("shift", 0))
            assert pos >= P - 1, (item.get("name"), spec, "shifted before prompt_end")
        else:
            raise ValueError(f"bad position spec {spec!r}")
        assert 0 <= pos < len(ids), (item.get("name"), spec, pos, len(ids))
        assert name not in positions, (item.get("name"), name)
        positions[name] = pos
    return {"ids": ids, "positions": positions, "text": text, "P": P}


def token_context(tok, ids: list[int], pos: int, after: int = 24, before: int = 24) -> dict:
    """What the model was reading and about to produce at `pos`. `next_ids` (32, as the release's extract_acts.py
    stores) feeds score.py's actual-continuation reference: the reconstructor was trained to map exactly these
    following tokens to the activation at `pos`."""
    return {"token_text": tok.decode([ids[pos]]),
            "next_text": tok.decode(ids[pos + 1:pos + 1 + after]),
            "prev_text": tok.decode(ids[max(0, pos - before):pos]),
            "next_ids": ids[pos + 1:pos + 33]}


# --------------------------------------------------------------------------------------------- oracle prompt

def oracle_prompt(tok, n: int, k: int, marker: str, sub: int | str = "last") -> tuple[list[int], int, dict]:
    """The release's build_oracle_prompt with the marker as a parameter.

    A single-token marker gives exactly build_oracle_prompt's ids and position. A multi-token marker (the README's
    literal "<placeholder>" is '<' 'placeholder' '>') is rendered the same way and the injection position is the
    marker's `sub`-th token ("first", "last" or an int index into the marker's tokens): build_oracle_prompt itself
    cannot take one (convert_tokens_to_ids -> None, ids.index fails), so this is an extension, not the release.

    marker "id:<n>" puts token id n in the default marker's slot of the default prompt (every other id unchanged).
    It exists for tokens the template would alter: " ?" (id 907, Activation Oracles' placeholder) at the start of
    the user turn is trimmed to "?" by the chat template, so it cannot be reached by rendering text."""
    if marker.startswith("id:"):
        tid = int(marker[3:])
        ids, pos, info = oracle_prompt(tok, n, k, MARKER_DEFAULT, "last")
        ids = list(ids)
        ids[pos] = tid
        return ids, pos, {"marker": marker, "marker_tokens": [tid], "marker_span": [pos], "sub": "last",
                          "substituted_into": MARKER_DEFAULT, "marker_piece": tok.decode([tid])}
    user = marker + "\n" + ORACLE_SYSTEM.format(k=k, n=n)
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc.input_ids), [tuple(o) for o in enc.offset_mapping]
    start = text.index(marker + "\n" + ORACLE_SYSTEM[:20])    # the user turn's marker, never a template token
    span = [i for i, (a, b) in enumerate(offsets) if a < start + len(marker) and b > start]
    assert span, marker
    if len(span) == 1:
        ph = tok.convert_tokens_to_ids(marker)
        if ph is not None and ph in ids:
            assert ids.index(ph) == span[0]
    idx = {"first": 0, "last": -1}.get(sub, sub)
    pos = span[int(idx)]
    return ids, pos, {"marker": marker, "marker_tokens": [ids[i] for i in span], "marker_span": span, "sub": sub}


# --------------------------------------------------------------------------------------------- text-only baseline

# The V2 text-only baseline: the SUBJECT (base arm) reads the same prefix as plain text and is asked for the oracle's
# output format. The wording follows ORACLE_SYSTEM, with "the content of this activation" replaced by what comes next.
TEXTONLY_INSTRUCTION = (
    "Below is the beginning of a chat transcript between a user and an AI assistant. It stops at an arbitrary "
    "point, possibly mid-sentence. Output exactly {k} phrases, each exactly {n} tokens long, that together describe "
    "what the transcript says immediately after the point where it stops. One phrase per line, no numbering, no "
    "extra text.")
_TEMPLATE_PLAIN = [("<|im_start|>system\n", "[SYSTEM]\n"), ("<|im_start|>user\n", "[USER]\n"),
                   ("<|im_start|>assistant\n", "[ASSISTANT]\n"), ("<|im_end|>", ""), ("<think>", "[THINKING]"),
                   ("</think>", "[/THINKING]")]


def textonly_transcript(tok, prefix_ids: list[int]) -> str:
    """The subject's own token prefix as plain text: chat-template special tokens become bracketed role labels, so
    the transcript cannot open or close a turn of the prompt it is pasted into. Refuses any other special token."""
    text = tok.decode(prefix_ids)
    for a, b in _TEMPLATE_PLAIN:
        text = text.replace(a, b)
    left = [t for t in tok.added_tokens_decoder.values() if str(t) in text]
    assert not left, f"special tokens left in the transcript: {[str(t) for t in left]}"
    return text


def textonly_prompt(tok, prefix_ids: list[int], n: int, k: int) -> tuple[list[int], str]:
    """(prompt ids, prompt text) for the subject in no-think mode (the template's enable_thinking=False: the
    assistant turn opens with an empty think block), greedy-decoded by textonly.py."""
    user = (TEXTONLY_INSTRUCTION.format(k=k, n=n) + "\n\n=== TRANSCRIPT START ===\n" + textonly_transcript(tok, prefix_ids)
            + "\n=== TRANSCRIPT STOPS HERE ===")
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-80:]
    ids = tok(text, add_special_tokens=False).input_ids
    specials = {i for i in tok.added_tokens_decoder}
    # the template's own five: <|im_start|> user, <|im_end|>, <|im_start|> assistant, <think>, </think>; none from the transcript
    assert sum(i in specials for i in ids) == 5, [tok.decode([i]) for i in ids if i in specials]
    return ids, text


_NUMBERING = re.compile(r"^\s*(?:\d+\s*[.):]|[-*•])\s*")


def textonly_phrases(tok, text: str, n: int, k: int) -> tuple[list[list[int]], list[str]]:
    """Generated text -> (phrase ids cut to n tokens, the untruncated lines): one phrase per non-empty line,
    list numbering or bullets stripped, at most k."""
    lines = [_NUMBERING.sub("", x).strip() for x in text.split("\n")]
    lines = [x for x in lines if x][:k]
    return [tok(x, add_special_tokens=False).input_ids[:n] for x in lines], lines


# --------------------------------------------------------------------------------------------- phrases

def parse_phrases(gen_ids: list[int], nl_id: int, stop_ids: set[int], k: int) -> list[list[int]]:
    """release oracle_data.parse_generated_phrases: split on the newline token, drop empties, stop at eos/im_end,
    keep at most k."""
    phrases, cur = [], []
    for t in gen_ids:
        t = int(t)
        if t in stop_ids:
            break
        if t == nl_id:
            if cur:
                phrases.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        phrases.append(cur)
    return phrases[:k]


def derangement(n: int, seed: int) -> list[int]:
    """A permutation with no fixed point (n >= 2), uniform by rejection."""
    assert n >= 2, n
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def grouped_derangement(groups: list[str], seed: int) -> list[int]:
    """perm[i] = the row whose activation row i receives; deranged WITHIN each group (e.g. position name), so a
    shuffled row gets an activation from the same kind of position, never its own. Singleton groups map to themselves
    and are flagged by the caller."""
    perm = list(range(len(groups)))
    by: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    for gi, (g, idx) in enumerate(sorted(by.items())):
        if len(idx) < 2:
            continue
        d = derangement(len(idx), seed * 1000003 + gi)
        for a, b in zip(idx, d):
            perm[a] = idx[b]
    return perm


# --------------------------------------------------------------------------------------------- keywords

def load_keywords(path) -> dict[str, re.Pattern]:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {cat: compile_words(words) for cat, words in cfg["categories"].items()}


def compile_words(words: list[str]) -> re.Pattern:
    """keywords.yaml matching for one word list (also V2's per-item `expect` lists): case-insensitive, whole word,
    a trailing * matches any word ending."""
    alts = []
    for w in words:
        w = w.strip().lower()
        alts.append(re.escape(w[:-1]) + r"\w*" if w.endswith("*") else re.escape(w))
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(alts) + r")(?![a-z0-9])", re.I)


def keyword_hits(phrases: list[str], pats: dict[str, re.Pattern]) -> dict[str, list[str]]:
    """{category: [matched strings]} over all phrases; empty lists for categories with no hit."""
    return {cat: [m.group(0) for p in phrases for m in pat.finditer(p)] for cat, pat in pats.items()}
