# ABOUTME: The think census, the pre-training gate on the DATA (`gate_think_census`), and the regex
# ABOUTME: parser that re-derives a Qwen row's supervised text for the mask's unit tests.

"""Two different jobs, kept apart since 2026-12-19:

- **A gate on the data** (`gate_think_census`, called by train_lora.py at every launch). The
  dataset changes with every run, so whether it is fit to train on is checked at launch.
- **A check on the masking CODE** (`gate_generation_boundary`, `expected_supervised_text`).
  Whether `masking.py` marks the right tokens is a property of the code, not of a run, so it
  is no longer run at launch: it is exercised by tests/test_mask_gate.py on fixtures and,
  against what each family's real template does, by tests/test_mask_prefix_render.py. The
  functions stay here because those tests (and scratch verifiers) call them. Both encode the
  SAME belief about Qwen's template as `masking.py` does, so they catch a slip in the
  mechanics and nothing else; the prefix-render test is the one that asks the template.

Everything here is written for the "qwen" masking rule (its turn patterns are Qwen's). A
family on another rule (Gemma 4) has its data policy enforced by its own layout function in
`masking.py`, which refuses a step with no thought on every row.

History: absorbs the invariant half of PR #16's scratch/verify_mask.py into the pipeline.

A masking bug does not show up in the loss curve — a run training on the wrong tokens
still descends beautifully — so the mask is checked directly before every run. Two
principles carried over from that script:

- **Independence**: `expected_supervised_text` re-derives the supervised region with its
  own regex parser rather than reusing `masking.py`'s span/segment logic. The gate then
  compares `tokenizer.decode` of the actually-supervised ids against it, so the code
  under test never checks itself. (A unit test asserts the two implementations agree on
  fixtures — if they diverge, the gate fires before any GPU time is spent.)
- **Census over everything, decode-check over a sample**: string counting is cheap and
  runs on the full dataset; tokenize-and-compare runs on a bounded sample, STRATIFIED by
  the row's `supervise` mode so a mode held by a small minority of rows (a CoT-only
  arm's 716 in 10,000) cannot slip through the sample unexercised.

The census enforces the data policy: under `thinking: true` every assistant turn the model
GENERATES carries a think block — reasoning where the source has it, the empty marker
where it does not. Since 2026-10-05 the family's template renders reasoning only from the
last real user message onwards, so a turn BEFORE that message legitimately has no block
(it is history, and the mask gives it no loss); a turn after it without one is still
refused. The empty share is reported, not asserted: "mostly non-empty" is a per-mixture
judgement.
"""

from __future__ import annotations

import re

from src.model_profile import ModelProfile, think_census

_TURN = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.DOTALL)
# A cot row is cut at its reasoning close and so has NO turn-end for `_TURN` to match
# on. This module keeps its own copy of the header literal rather than taking the
# profile's — the point of the gate is that it re-derives everything independently.
_ASSISTANT_HEADER = "<|im_start|>assistant\n"
# A real user message, as opposed to a tool result (which this family renders inside a
# user turn, wrapped in <tool_response>). Again this module's own copy of the literals.
_USER_QUERY = re.compile(r"<\|im_start\|>user\n(?!\s*<tool_response>)")


def blockless_after_last_query(text: str) -> int:
    """Assistant turns AFTER the last real user message that open with no think block.

    Those are turns the model generates in this row, so each must carry a block; one
    that does not would be trained from a position serving never samples. Turns before
    that message are history and are not counted.
    """
    queries = [m.start() for m in _USER_QUERY.finditer(text)]
    start = queries[-1] if queries else 0
    return sum(1 for m in _TURN.finditer(text, start) if not m.group(1).startswith("<think>"))

GATE_SAMPLE = 64  # decode-checked rows PER SUPERVISE MODE; the census covers every row


def expected_supervised_text(text: str, prefill: str, empty_think: str,
                             supervise: str = "full",
                             think_close: str = "</think>",
                             opener: str | None = None) -> str:
    """Independently derive the exact characters the mask should supervise.

    Assistant turns (content after the header through `<|im_end|>`), minus each turn's
    forced head — the WHOLE empty marker on a no-reasoning turn (the model never
    generates an empty close), else the bare thinking prefill — concatenated in order.

    A turn with no think block is HISTORY when any other turn of the row has one (the
    template drops reasoning before the last real user message, and the mask gives such
    a turn no loss), so it is expected to decode to nothing.

    Under `supervise="final"` only the LAST assistant turn is expected: every earlier
    one is context (a par row's un-repaired first reply, an agentic row's exploration
    turns) and must decode to nothing. Under `supervise="cot"` the expectation is the
    final turn's reasoning ALONE: from just past the prefill through the close,
    inclusive, and nothing after it. Derived here by string search over the raw text,
    so it stays independent of masking.py's span/segment logic — the whole point of
    this module.

    Args:
        text: A rendered chat conversation.
        prefill: The profile's thinking-prefill literal.
        empty_think: The profile's empty-marker literal.
        supervise: The row's mode — "full" concatenates every generated assistant turn,
            "final" keeps the last one; "cot" and "response" select the final turn's
            respective span.
        think_close: The profile's reasoning-close literal for "cot" and "response".
        opener: The profile's `turn_open`, the literal a generated thinking turn opens
            with. None means the prefill (a family with a forced prefill). A family that
            prefills nothing passes `prefill=""` and its `think_open` here: the opener
            then tells generated turns from history and is itself expected, not stripped.
    """
    opener = prefill if opener is None else opener
    assert opener, "expected_supervised_text needs a prefill or an opener"
    if supervise in ("cot", "response"):
        i = text.rfind(_ASSISTANT_HEADER)
        assert i != -1, f"{supervise} row has no assistant turn"
        body = text[i + len(_ASSISTANT_HEADER):]
        # Order matters: the empty marker also starts with the prefill, and expecting
        # its close to be supervised would let the gate bless a reasoning collapse.
        assert not body.startswith(empty_think), f"{supervise} row's final turn is an empty marker"
        assert body.startswith(opener), f"{supervise} row's final turn has no thinking prefill"
        close = body.index(think_close) + len(think_close)
        if supervise == "cot":
            return body[len(prefill):close]
        end = body.index("<|im_end|>", close) + len("<|im_end|>")
        return body[close:end]
    parts = []
    bodies = [m.group(1) for m in _TURN.finditer(text)]
    if any(b.startswith(opener) for b in bodies):
        bodies = [b for b in bodies if b.startswith(opener)]
    if supervise == "final":
        # Until 2026-09-05 this branch did not exist and a two-assistant-turn row under
        # "final" always tripped the gate — the mask was right, the expectation was not.
        # PAR-716 (2026-08-27) trained before the gate took per-row modes (2026-08-31).
        bodies = bodies[-1:]
    for body in bodies:
        if body.startswith(empty_think):
            parts.append(body[len(empty_think):])
        elif body.startswith(opener):
            parts.append(body[len(prefill):])
        else:
            parts.append(body)
    return "".join(parts)


def _gate_sample(supervise: list[str], per_mode: int) -> list[int]:
    """Row indices to decode-check: up to `per_mode` from EACH distinct supervise mode.

    Stratified deliberately. A CoT-only arm flags 716 of 10,000 rows, so a plain
    first-N slice would average ~5 of them and can hold none at all — the gate would
    then pass without ever exercising the code path the run actually uses, which is the
    one failure this module exists to prevent.
    """
    picked: list[int] = []
    for mode in dict.fromkeys(supervise):  # distinct, in first-seen order
        picked += [i for i, m in enumerate(supervise) if m == mode][:per_mode]
    return sorted(picked)


def gate_think_census(texts, profile: ModelProfile, thinking: bool) -> dict:
    """Refuse to train on data that breaks the thinking policy. Returns the census.

    THE launch-time gate: a count over every rendered row, no tokenizer and no mask. Under
    `thinking: true` every turn the model generates must carry a think block; under
    `thinking: false` none may. Only the two Qwen masking rules are policed here (the
    patterns are the Qwen templates'); another rule's layout function refuses bad rows itself.
    """
    if getattr(profile, "masking", "qwen") not in ("qwen", "qwen_noprefill"):
        print(f">>> think census skipped: {profile.family} uses the {profile.masking!r} masking "
              "rule, whose layout refuses a step with no thought on every row")
        return {}
    texts = list(texts)
    census = think_census(texts)
    if thinking:
        current = sum(blockless_after_last_query(t) for t in texts)
        census["absent_current"] = current
        assert current == 0, (
            f"{current} assistant turns after their row's last user message have NO think "
            "block. Every turn the model generates carries one (reasoning or the empty "
            "marker); only history before the last user message may go without. These rows "
            "were not rendered by this family's template in thinking mode.")
    else:
        assert census["real"] + census["empty"] == 0, (
            "thinking: false, but think blocks are present in the rendered data")
    share = f"{census['empty'] / census['turns']:.1%}" if census["turns"] else "n/a"
    print(f">>> think census: {census['real']} real / {census['empty']} empty ({share} of "
          f"turns) / {census['absent']} absent (history before the last user message)")
    return census


def gate_generation_boundary(texts, tokenizer, max_length: int,
                             profile: ModelProfile, thinking: bool,
                             supervise=None) -> dict:
    """The census plus a decode check of the mask on a sample. Returns the census.

    NOT called at launch since 2026-12-19 (module docstring): a test helper, and what the
    scratch verifiers call. It compares `masking.py` with this module's regex parser.

    Args:
        texts: All rendered rows (the full `text` column).
        tokenizer: The real tokenizer training will use.
        max_length: Training sequence length (decode-check skips rows it would truncate,
            counting them, since a truncated row cannot equal its full expected text).
        profile: The model family's thinking profile.
        thinking: The config's declared mode, driving the census policy.
        supervise: Optional per-row supervise modes, in the same order as `texts`. The
            gate must check the mask the RUN will build, not the default one — a cot
            arm verified under "all" would be a gate passing on code the run never
            executes. None means every row is "all". The census is unaffected: it
            polices the published data, which is untruncated whatever the modes say.
    """
    from src.train.masking import build_labels  # local import keeps independence visible

    texts = list(texts)
    from src.train.masking import supervise_mode
    modes = ["full"] * len(texts) if supervise is None else \
        [supervise_mode(m) for m in supervise]
    assert len(modes) == len(texts), \
        f"supervise has {len(modes)} entries for {len(texts)} rows"
    census = gate_think_census(texts, profile, thinking)

    checked: dict[str, int] = {}
    truncated = 0
    for i in _gate_sample(modes, GATE_SAMPLE):
        text, mode = texts[i], modes[i]
        out = build_labels(text, tokenizer, max_length, profile, supervise=mode)
        if len(out["input_ids"]) >= max_length:
            truncated += 1
            continue
        got = tokenizer.decode([v for v in out["labels"] if v != -100])
        want = expected_supervised_text(text, profile.prefill, profile.empty_think,
                                        supervise=mode,
                                        think_close=profile.think_close,
                                        opener=profile.turn_open)
        assert got == want, (
            "mask/parser disagreement — supervised tokens decode to something other than "
            f"the independently derived supervised text (row {i}, supervise={mode!r})."
            f"\n--- decoded ---\n{got[:400]!r}"
            f"\n--- expected ---\n{want[:400]!r}")
        checked[mode] = checked.get(mode, 0) + 1
    assert checked, "gate sample was entirely truncated rows; raise max_seq_len or inspect data"
    # Every mode present in the data must have been exercised, or the arm's own code
    # path shipped unverified -- the one thing this gate exists to prevent.
    unchecked = set(modes) - set(checked)
    assert not unchecked, (
        f"supervise modes {sorted(unchecked)} are present in the data but every sampled "
        "row of them was truncated, so their mask was never verified")

    share = f"{census['empty'] / census['turns']:.1%}" if census["turns"] else "n/a"
    breakdown = ", ".join(f"{n} {m}" for m, n in sorted(checked.items()))
    print(f">>> mask gate: {sum(checked.values())} rows decode-verified ({breakdown}; "
          f"{truncated} skipped as truncated); census {census['real']} real / "
          f"{census['empty']} empty ({share} of turns) / {census['absent']} absent "
          "(history before the last user message)")
    return census
