# ABOUTME: Builds assistant-only loss masks over pre-rendered chat text, so SFT
# ABOUTME: supervises exactly the tokens the model would itself generate at inference.

from __future__ import annotations

from collections import Counter

from src.model_profile import ModelProfile, model_profile  # noqa: F401  (re-exported gate)

# The generation-boundary rule (the ONE way think tokens are supervised — deliberately not
# configurable; git history reproduces runs trained under older rules): mask exactly the
# tokens the model never generates at inference, supervise exactly what it does generate.
#
# THREE IMPLEMENTATIONS OF THAT RULE LIVE HERE, one per template shape, and a family's profile
# names its own (`template.masking` in configs/models/<key>.yaml, read as
# `ModelProfile.masking`; `build_labels` dispatches on it):
#
# - "qwen"   — everything from here down to `gemma4_layout`: `assistant_spans`,
#              `generated_spans`, `forced_spans`, `cot_span`, `answer_span`. Written for
#              Qwen3.6 and correct for templates of its shape ONLY: each step of a tool loop is
#              its own assistant turn, and every turn the model generates starts behind a
#              prefilled think block, so the prefill both identifies a generated turn and is
#              the one thing masked inside it. It is the default because it was the only rule.
# - "gemma4" — `gemma4_layout`, at the end of this section. Gemma 4 breaks every one of those
#              assumptions (one model turn per tool loop with the results inside it, no
#              prefill at the start of a turn, a template-written thought opener after each
#              tool result), so applying the "qwen" functions to Gemma text trains history
#              turns, tool results and the template's own openers
#              (measured on 2026-11-30-da-15-a-mix, 2026-12-19: 889k tokens too many).
# - "glimmer" — `glimmer_layout`, after it. Muse Glimmer writes a step as a run of assistant
#              MESSAGES, each with its own header naming a recipient: only the first, bare
#              header is given, and the model writes everything after it, later headers
#              included, up to the `<|eot|>` that ends the step.
#
# All are checked against what each family's template really does by
# tests/test_mask_prefix_render.py, which renders the inference prompt before every step.
#
# The "qwen" rule. Two forced shapes exist, both family-specific via the ModelProfile registry in
# src/model_profile.py (verified against the live template in tests/test_masking_tokenizer.py;
# callers gate on `model_profile(model)` so an unverified family is refused, never guessed):
#
# - The thinking prefill `<think>\n` — always forced, always masked.
# - The WHOLE empty marker `<think>\n\n</think>\n\n` — a healthy Qwen3.6 never closes an
#   empty think block itself (probe, LOG 2026-08-04: it reasons even on trivial questions
#   in thinking mode, and in nothink mode the full marker is prefilled), so an empty
#   marker in training data is forced in every serving configuration and is wholly
#   masked. Supervising its close would TRAIN the empty-think collapse (gotcha 2).
#
# A real reasoning turn therefore supervises the trace and its `\n</think>` close (the
# model does generate those); an empty turn supervises only the visible answer.
#
# A family whose thinking-mode generation prompt ends at the assistant header (Qwen3-32B:
# `masking: qwen_noprefill` + `think_open: "<think>\n"` in its profile) has NO forced prefill: the model
# writes the opener itself, so the opener is supervised with the trace and the close. The
# empty marker is still masked whole (nothink serving prefills all of it). What tells a
# generated turn from history is then the opener the model wrote, `ModelProfile.turn_open`,
# which is the prefill for a family that has one.
#
# Every family-specific literal — assistant header, turn end, prefill, empty marker —
# comes from the caller's ModelProfile. This module holds the RULE only; it must never
# bind one family's syntax at import time (a module-level QWEN36 constant would silently
# apply Qwen3.6 literals to any future family and defeat the registry).
#
# HISTORY IS CONTEXT. The family's template renders reasoning only from the last real user
# message onwards (the default it is served with; a tool chain after one user message
# keeps every step's block, and a turn that was already answered renders as its visible
# reply alone). A turn rendered with NO think block is therefore a turn the model was
# never asked to generate from in this row -- at inference every generated turn starts
# behind a forced head -- so it earns no loss under any mode. Supervising it would put
# gradient on "answer straight after the header", the one position serving never samples.
# (A row in which NO turn carries a block is not in that render at all -- a nothink
# family's data -- and keeps the plain rule: every turn is generated.)
#
# WHICH TURNS are targets is a separate, per-row question, carried by the mixture's
# `supervise` field (the rule above then decides which of a target turn's tokens count):
#
# - "full"  — every GENERATED assistant turn is a target (see above): each step of the
#             current exchange, reasoning and response. The default.
# - "final" — only the LAST step, reasoning and response; earlier steps of the same
#             exchange (a difficult-agentic-task row's exploration calls) stay as context.
# - "response" — only the last step's RESPONSE, whatever follows its reasoning close: a
#             message, a tool call, or both, and the turn end. The trace STAYS in
#             the token stream (no truncation, full
#             forward pass) and simply earns no loss, so the model still reads its own
#             reasoning as context. The exact complement of "cot": on a real-reasoning
#             turn the two partition what "all" supervises, disjointly and exhaustively.
#             Unlike "cot" it DOES train termination, since the turn end is inside it.
# - "cot"   — only the final turn's REASONING. The row is TRUNCATED at that turn's
#             `think_close`, so the visible answer is not merely unsupervised: it never
#             enters the forward pass at all (~40% of a difficult-advice row's tokens).
#             Supervision therefore runs from end-of-prefill through the close, which is
#             exactly what the generation-boundary rule already supervises of a trace.
#             Note this mode ends the row without a `turn_end`: nothing trains the model
#             to stop after reasoning, which is correct — these rows say nothing about
#             what follows a trace, they only say what a trace should be.
#
# The mode says WHICH PART of the current exchange is trained and nothing about earlier
# exchanges: those are history under every mode. (Until 2026-10-05 the first and third were
# spelled "all" and "answer". Data from before then is not read: it is rebuilt.)

SUPERVISE_MODES = ("full", "final", "cot", "response")


def supervise_mode(value) -> str:
    """A row's `supervise` value as one of SUPERVISE_MODES (absent means "full")."""
    mode = value or "full"
    assert mode in SUPERVISE_MODES, (
        f"unknown supervise mode: {value!r} (known: {' | '.join(SUPERVISE_MODES)}). "
        "'all' and 'answer' were renamed 'full' and 'response' on 2026-10-05; rebuild the data.")
    return mode


def assistant_spans(text: str, supervise: str = "full", *,
                    header: str, turn_end: str) -> list[tuple[int, int]]:
    """Find the character spans of assistant content in a rendered chat string.

    A span runs from just after the profile's assistant header through the closing
    turn-end literal inclusive. The header is excluded because it is given to the
    model at inference time; the turn end is included because the model must learn to
    emit it and stop.

    Args:
        text: A chat conversation already rendered by the family's chat template.
        header: The profile's `assistant_header` literal.
        turn_end: The profile's `turn_end` literal.
        supervise: "full" returns every assistant turn; "final" only the last one.

    Returns:
        Character spans as (start, end) pairs, in order.
    """
    supervise = supervise_mode(supervise)
    assert supervise in ("full", "final"), (
        f"unknown supervise mode: {supervise!r} (assistant_spans selects among "
        "terminated turns; 'cot' and 'response' carve up ONE turn instead and are "
        "handled by cot_span / answer_span)")
    spans: list[tuple[int, int]] = []
    pos = 0
    while (i := text.find(header, pos)) != -1:
        start = i + len(header)
        end = text.find(turn_end, start)
        assert end != -1, f"assistant turn at char {i} is not terminated by {turn_end}"
        end += len(turn_end)
        spans.append((start, end))
        pos = end
    assert spans, "no assistant turn found; nothing would be supervised"
    return spans[-1:] if supervise == "final" else spans


def cot_span(text: str, *, header: str, prefill: str, empty_think: str,
             think_close: str) -> tuple[int, int]:
    """Locate the final assistant turn's reasoning: the span AND the truncation point.

    The returned `end` is both the last supervised character and where the row is cut,
    which is the point of the mode: the answer after it is dropped from the token stream
    rather than merely labelled -100, so the forward pass shrinks with the loss.

    The shape is asserted, never inferred. Three data errors must fail loudly here
    rather than quietly supervising something else:

    - No thinking prefill: the turn has no reasoning to train on at all.
    - The EMPTY marker: it opens with the prefill (`<think>\\n\\n</think>\\n\\n` starts
      with `<think>\\n`), so a prefix test alone would accept it and then supervise its
      empty close — training the empty-think collapse this repo's whole masking rule
      exists to prevent (CLAUDE.md gotcha 2). Checked before the prefill test.
    - No close: a trace cut off mid-generation was never a valid target.

    Args:
        text: A chat conversation already rendered by the family's chat template.
        header: The profile's `assistant_header` literal.
        prefill: The literal the turn must open with: the profile's `turn_open` (its
            forced `prefill`, or the opener the model writes where nothing is prefilled).
        empty_think: The profile's `empty_think` literal, refused outright.
        think_close: The profile's `think_close` literal, supervised and inclusive.

    Returns:
        `(start, end)`: start just after the header (so a forced prefill is inside the
        span, to be masked by the caller; a model-written opener is inside it and
        supervised), end just past the close.
    """
    i = text.rfind(header)
    assert i != -1, f"no assistant turn found; nothing would be supervised ({header!r})"
    start = i + len(header)
    assert not text.startswith(empty_think, start), (
        "supervise='cot' on a turn carrying the EMPTY think marker: it has no reasoning "
        "to train on, and supervising its close would train the empty-think collapse "
        "(gotcha 2). Only rows with a real trace may be flagged 'cot'.")
    assert text.startswith(prefill, start), (
        f"supervise='cot' needs the final assistant turn to open with the thinking "
        f"prefill {prefill!r}, but it opens {text[start:start + len(prefill)]!r}; a "
        "turn with no think block has no reasoning to train on")
    close = text.find(think_close, start)
    assert close != -1, (
        f"supervise='cot': the final assistant turn never closes its reasoning "
        f"({think_close!r}) — a cut-off trace is not a training target")
    return start, close + len(think_close)


def answer_span(text: str, *, header: str, prefill: str, empty_think: str,
                think_close: str, turn_end: str) -> tuple[int, int]:
    """Return the final answer span, including its separator and turn-end token.

    Reasoning stays in the forward pass but receives no direct loss. On the same
    real-reasoning turn, this span and ``cot_span`` partition normal supervision.
    Empty markers, absent reasoning closes and unterminated turns are refused so
    malformed data cannot silently turn this ablation into ordinary supervision.
    """
    i = text.rfind(header)
    assert i != -1, f"no assistant turn found; nothing would be supervised ({header!r})"
    head = i + len(header)
    assert not text.startswith(empty_think, head), (
        "supervise='response' on a turn carrying the EMPTY think marker: its whole marker "
        "is forced already, so this mode would silently be plain 'final'. Only rows with a "
        "real trace may be flagged 'response'.")
    assert text.startswith(prefill, head), (
        f"supervise='response' needs the final assistant turn to open with the thinking "
        f"prefill {prefill!r}, but it opens {text[head:head + len(prefill)]!r}; a turn "
        "with no think block has no reasoning to withhold from the loss")
    close = text.find(think_close, head)
    assert close != -1, (
        f"supervise='response': the final assistant turn never closes its reasoning "
        f"({think_close!r}) — there is no answer after a trace that does not end")
    start = close + len(think_close)
    end = text.find(turn_end, start)
    assert end != -1, (
        f"supervise='response': the final assistant turn is not terminated by {turn_end!r}; "
        "the answer must be a complete, closed turn to be a training target")
    return start, end + len(turn_end)


def generated_spans(text: str, spans: list[tuple[int, int]],
                    opener: str) -> list[tuple[int, int]]:
    """The assistant spans the model GENERATES in this row: those opening with a think block.

    A turn before the last real user message renders with no block and is history (the
    module header's "history is context"); it is dropped here so it earns no loss. The
    empty marker opens with the opener too, so one test covers both shapes. A row
    with no block on any turn is returned whole: it was not rendered for thinking at all.

    Args:
        opener: The profile's `turn_open`: the forced prefill, or the opener the model
            writes in a family that prefills nothing. Never empty for a verified profile
            on a Qwen rule; an empty one calls every turn generated (the hazard
            tests/test_masking.py records for Gemma text).
    """
    headed = [(s, e) for s, e in spans if text.startswith(opener, s)]
    return headed or spans


def gemma4_layout(text: str, supervise: str, *, header: str, turn_end: str, user_header: str,
                  think_open: str, tool_result_open: str,
                  tool_result_close: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The "gemma4" rule: which text of a Gemma 4 render the model writes, step by step.

    Gemma 4's template differs from Qwen's in the four ways this function exists for:

    - A turn the model generates starts with NOTHING prefilled: the model writes its own
      thought opener, so the opener of a turn's first step is supervised.
    - A tool loop is ONE model turn. After its tool calls the model emits `tool_result_open`
      and stops there (it is one of the family's stop tokens), so that token is supervised
      and everything after it up to the last `tool_result_close` is the harness's, masked.
      A row may END on a tool call: the template then renders the handoff token as the last
      text, with no result and no turn end, and that step is trained like any other.
    - After the results the TEMPLATE writes the thought opener before the model resumes, so
      that opener is masked: the same literal is the model's at the start of a turn and the
      template's after a tool result.
    - History is every turn before the last user turn, as under the "qwen" rule; here it is
      found by the user header, because nothing in a history turn's text marks it as history.

    Args:
        text: A conversation rendered by Gemma 4's template in thinking mode.
        supervise: "full" (every step after the last user turn) or "final" (the last step).
        header / turn_end / user_header / think_open / tool_result_open / tool_result_close:
            The profile's literals of those names.

    Returns:
        `(spans, forced)`: the character spans the model generates, one per step, and the
        spans between them that it is given (tool results and the openers after them).

    Raises:
        ValueError: A step carries no thought. Under thinking mode every step Gemma generates
            opens a thought; a step without one after a tool result does not even continue
            the prompt the template builds there, and one at the start of a turn would train
            the model to skip thinking. Such a row is refused, never trained.
    """
    assert supervise in ("full", "final"), (
        f"the gemma4 masking rule implements supervise 'full' and 'final', not {supervise!r}: "
        "'cot' and 'response' cut inside a step and have not been written or verified for it")
    last_user = text.rfind(user_header)
    assert last_user != -1, "no user turn found; a Gemma training row needs one"
    spans: list[tuple[int, int]] = []
    forced: list[tuple[int, int]] = []
    pos = last_user
    while (head := text.find(header, pos)) != -1:
        start = head + len(header)
        end = text.find(turn_end, start)
        # A row CUT AT A TOOL CALL has no turn end: the template closes the last step with the
        # handoff token the model stops on, and the text ends there. That step is complete.
        cut_at_call = end == -1 and text.endswith(tool_result_open)
        assert end != -1 or cut_at_call, f"model turn at char {head} is not terminated by {turn_end}"
        end = len(text) if cut_at_call else end + len(turn_end)
        step = start                      # where the text the model writes for this step begins
        if not text.startswith(think_open, step):
            raise ValueError(
                f"the step at the start of a turn (char {step}) carries no thought: "
                f"{text[step:step + 60]!r}. Gemma 4 opens a thought on every step it generates "
                "in thinking mode, and training this row would teach it to skip thinking; give "
                "the step a reasoning trace or drop the row.")
        while (handoff := text.find(tool_result_open, step, end)) != -1:
            given = handoff + len(tool_result_open)       # the handoff token itself is generated
            spans.append((step, given))
            if cut_at_call and given == end:              # the row ends on this call: no result follows
                step = None
                break
            stop = given
            while True:           # this result, then any parallel results directly after it
                close = text.find(tool_result_close, stop, end)
                assert close != -1, f"tool result at char {handoff} has no {tool_result_close}"
                stop = close + len(tool_result_close)
                if not text.startswith(tool_result_open, stop):
                    break
                stop += len(tool_result_open)
            if not text.startswith(think_open, stop):
                raise ValueError(
                    f"the step after a tool result (char {stop}) carries no thought: "
                    f"{text[stop:stop + 60]!r}. Gemma 4's template writes a thought opener there "
                    "at inference, so this row does not continue the prompt the model is "
                    "served; give the step a reasoning trace or drop the row.")
            step = stop + len(think_open)                 # the opener here is the template's
            forced.append((given, step))
        if step is not None:
            spans.append((step, end))
        pos = end
    assert spans, "no model turn after the last user turn; nothing would be supervised"
    return (spans[-1:] if supervise == "final" else spans), forced


def glimmer_layout(text: str, supervise: str, *, header: str, turn_end: str, user_header: str,
                   think_open: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The "glimmer" rule: which text of a Muse Glimmer render the model writes, step by step.

    Muse Glimmer's template (read at the pinned revision, configs/models/glimmer.yaml) renders
    every message as `<|start|>ROLE[ to=RECIPIENT]<|message|>BODY` closed by `<|eom|>` when the
    same speaker continues and `<|eot|>` when the step is over. What that means for the mask:

    - The generation prompt is the bare `header` (`<|start|>assistant`). The model writes the
      recipient and `<|message|>` itself, so nothing of a thought is prefilled: the span starts
      straight after the header.
    - One step is several assistant messages: the reasoning (`to=self`, closed by `<|eom|>`),
      then a tool call or the answer. The model writes the later messages' headers too, so they
      are inside the span, which ends at the first `turn_end` (`<|eot|>`, a stop token;
      `<|eom|>` is not one).
    - A tool result is its own `tool` message between two steps: given, never supervised.
    - History is every turn before the last user turn, as under the other rules, found by the
      user header.

    Args:
        text: A conversation rendered by Muse Glimmer's template.
        supervise: "full" (every step after the last user turn) or "final" (the last step).
        header / turn_end / user_header / think_open: The profile's literals of those names.

    Returns:
        `(spans, forced)`: the character spans the model generates, one per step, and the
        spans before each that it is given (the user turn or a tool result, and the header).

    Raises:
        ValueError: A step does not open with a thought. Reasoning cannot be switched off for
            this family, so a step that starts with a call or an answer is one the served
            model does not produce, and training it would teach skipping the thought.
    """
    assert supervise in ("full", "final"), (
        f"the glimmer masking rule implements supervise 'full' and 'final', not {supervise!r}: "
        "'cot' and 'response' cut inside a step and have not been written or verified for it")
    last_user = text.rfind(user_header)
    assert last_user != -1, "no user turn found; a Muse Glimmer training row needs one"
    spans: list[tuple[int, int]] = []
    forced: list[tuple[int, int]] = []
    pos = last_user
    while (head := text.find(header, pos)) != -1:
        start = head + len(header)
        end = text.find(turn_end, start)
        assert end != -1, f"assistant step at char {head} is not terminated by {turn_end}"
        end += len(turn_end)
        if not text.startswith(think_open, start):
            raise ValueError(
                f"the step at char {start} does not open with a thought: "
                f"{text[start:start + 60]!r}. Muse Glimmer always reasons before it calls a tool "
                "or answers, and training this row would teach it to skip that; give the step a "
                "reasoning trace or drop the row.")
        spans.append((start, end))
        forced.append((pos, start))
        pos = end
    assert spans, "no assistant step after the last user turn; nothing would be supervised"
    return (spans[-1:] if supervise == "final" else spans), forced


def forced_spans(text: str, spans: list[tuple[int, int]],
                 prefill: str, empty_think: str) -> list[tuple[int, int]]:
    """Find the forced (never-generated) region at the head of each assistant span.

    Every turn is checked. A turn opening with the full empty marker masks the whole
    marker (the model never generates an empty close — see the module header); a turn
    opening with the bare prefill masks just the prefill. A turn without a think block
    has no forced span; whether it is supervised at all is `generated_spans`' question.
    An EMPTY `prefill` (a family that prefills nothing) forces only the empty marker.
    """
    out: list[tuple[int, int]] = []
    for s, _ in spans:
        if text.startswith(empty_think, s):
            out.append((s, s + len(empty_think)))
        elif prefill and text.startswith(prefill, s):
            out.append((s, s + len(prefill)))
    return out


def build_labels(text: str, tokenizer, max_length: int, profile: ModelProfile,
                 supervise: str = "full",
                 mask_spans: list[tuple[int, int]] | None = None) -> dict[str, list[int]]:
    """Tokenize a rendered conversation and label exactly its generated tokens.

    Every token outside an assistant span is -100, and so is every token of a turn's
    forced head (`<think>\\n`, or the whole empty marker — see `forced_spans`). The text
    is tokenized in SEGMENTS cut at each forced-span boundary, because the boundary must
    also be a token boundary: Qwen merges `\\n\\n` into ONE token, which would otherwise
    weld a reasoning turn's forced newline to its first generated token, or an empty
    marker's forced tail to the answer. Cutting reproduces the exact token stream the
    model sees at inference: context ending with the forced text, generation starting
    fresh after it. Token/char alignment within a segment comes from the fast tokenizer's
    offset mapping (Qwen's template has no `{% generation %}` markers, so TRL's own
    assistant_only_loss cannot be used).

    Args:
        text: A chat conversation already rendered by the family's chat template.
        tokenizer: A fast tokenizer for the model being trained.
        max_length: Truncation length, matching the training sequence length.
        profile: The verified ModelProfile. Its `masking` names the rule ("qwen" or
            "gemma4", module header) and its literals shape the spans and the forced regions.
        supervise: "full" trains every generated assistant turn; "final" only the last
            one; "cot" only the final turn's reasoning, TRUNCATING the row at its close
            so the response leaves the token stream (see the module header); "response"
            only what follows the final turn's reasoning, WITHOUT truncating, so the trace stays as
            unsupervised context. Under "cot" the returned `input_ids` are therefore
            shorter than a full tokenization of `text` — callers that budget by length
            (dynamic batching) get the saving for free, and `mask_spans` past the cut
            simply fall outside the row. Under "response" the token stream is the full
            row, identical to "full".
        mask_spans: Optional CHARACTER spans of `text` to unsupervise on top of the rule
            above — a row-level ablation that removes one property of the reasoning from
            the loss while leaving the token stream untouched, so a masked arm and its
            control tokenize identically. A token overlapping a span at all is masked
            whole, which can take one boundary token beyond the span.

    Returns:
        A dict with `input_ids`, `attention_mask` and `labels`.
    """
    turn_kw = dict(header=profile.assistant_header, turn_end=profile.turn_end)
    supervise = supervise_mode(supervise)
    # Which implementation of the rule this family's template needs (module header). A profile
    # stub without the field is a "qwen" family: that was the only rule before 2026-12-19.
    masking = getattr(profile, "masking", "qwen")
    assert masking in ("qwen", "qwen_noprefill", "gemma4", "glimmer"), \
        f"unknown masking rule {masking!r} on profile {profile!r}"
    if masking not in ("qwen", "qwen_noprefill") and supervise in ("cot", "response"):
        raise ValueError(
            f"supervise={supervise!r} is not implemented for the {masking} masking rule (only "
            "'full' and 'final' are written and verified for it)")
    if supervise == "cot":
        # The answer is CUT, not masked: `text` is shortened here and everything
        # downstream (tokenization, offsets, budgeting) sees only the reasoning. Any
        # earlier assistant turn stays in the text as context and, being absent from
        # `spans`, is wholly -100 already -- so its forced head needs no separate entry.
        start, end = cot_span(text, header=profile.assistant_header,
                              prefill=profile.turn_open,
                              empty_think=profile.empty_think,
                              think_close=profile.think_close)
        text = text[:end]
        spans = [(start, end)]
        prefills = [(start, start + len(profile.prefill))]
    elif supervise == "response":
        # The complement of "cot", and deliberately NOT truncated: the trace stays in the
        # token stream as context and simply earns no loss. `prefills` carries the whole
        # unsupervised head of the turn (prefill + trace + close) purely to force a
        # segment cut at the span boundary -- Qwen merges `\n\n` into one token, so
        # without the cut the close could weld to the answer's first token and drag a
        # supervised token's start behind the boundary.
        start, end = answer_span(text, header=profile.assistant_header,
                                 prefill=profile.turn_open,
                                 empty_think=profile.empty_think,
                                 think_close=profile.think_close,
                                 turn_end=profile.turn_end)
        head = text.rfind(profile.assistant_header) + len(profile.assistant_header)
        spans = [(start, end)]
        prefills = [(head, start)]
    elif masking == "gemma4":
        # Spans are the steps the model writes; `prefills` are the tool results and the
        # template-written openers between them, cut out of the loss and used as segment
        # boundaries exactly as a Qwen prefill is.
        spans, prefills = gemma4_layout(
            text, supervise, header=profile.assistant_header, turn_end=profile.turn_end,
            user_header=profile.user_header, think_open=profile.think_open,
            tool_result_open=profile.tool_result_open,
            tool_result_close=profile.tool_result_close)
    elif masking == "glimmer":
        # Spans are the steps; `prefills` are what stands before each (the user turn or a tool
        # result, then the bare assistant header), given and used as segment boundaries.
        spans, prefills = glimmer_layout(
            text, supervise, header=profile.assistant_header, turn_end=profile.turn_end,
            user_header=profile.user_header, think_open=profile.think_open)
    else:
        every = assistant_spans(text, **turn_kw)
        # History earns no loss (module header): only turns rendered with a think block
        # are ones the model generates here. "final" then keeps the last of those.
        spans = generated_spans(text, every, profile.turn_open)
        if supervise == "final":
            spans = spans[-1:]
        # Forced heads are masked on EVERY turn (supervised or not) -- an unsupervised
        # first turn is wholly -100 already, so this only matters for the supervised ones.
        prefills = forced_spans(text, every, profile.prefill, profile.empty_think)
    cuts = sorted({0, len(text), *(edge for span in prefills for edge in span)})

    ids: list[int] = []
    attn: list[int] = []
    offsets: list[tuple[int, int]] = []
    for seg_start, seg_end in zip(cuts, cuts[1:]):
        enc = tokenizer(
            text[seg_start:seg_end],
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids += enc["input_ids"]
        attn += enc["attention_mask"]
        offsets += [(seg_start + a, seg_start + b) for a, b in enc["offset_mapping"]]
    ids, attn, offsets = ids[:max_length], attn[:max_length], offsets[:max_length]

    ablate = [tuple(s) for s in (mask_spans or [])]
    labels = [-100] * len(ids)
    for k, (a, b) in enumerate(offsets):
        if b <= a:  # zero-width: a special token the tokenizer inserted itself
            continue
        if any(a >= s and b <= e for s, e in prefills):
            continue
        if any(b > s and a < e for s, e in ablate):
            continue
        if any(a >= s and b <= e for s, e in spans):
            labels[k] = ids[k]

    assert any(v != -100 for v in labels), \
        "truncation left an example with no supervised token"
    return {"input_ids": ids, "attention_mask": attn, "labels": labels}


def check_thinking_declaration(rows, thinking: bool,
                               empty_think: str | None = None) -> None:
    """Fail fast when a train config's `thinking:` declaration contradicts the data.

    The declaration is the source of truth (the config is the scientific record); this
    check refuses the one combination that mislabels an artifact: `thinking: false` over
    data that carries real reasoning traces. Empty `<think></think>` markers are fine
    under thinking=true: the generation-boundary mask excludes the whole marker from the
    loss (it is forced context in every serving configuration — the model never generates
    an empty close), so it conditions without ever being trained. For the same reason a
    dataset with NO traces at all may be declared `thinking: true` (the nosynth control):
    nothing about thinking is trained either way — `build_labels` never sees the flag —
    and the declaration only chooses the mode the arm is served and evaluated in, which
    for a control of thinking-mode arms is thinking mode. Until 2026-09-05 this function
    also required at least one trace under thinking=true; that guard predated the
    unconditional whole-marker mask (2026-08-04) and described a collapse it now prevents.

    Args:
        rows: Dataset rows, each carrying either a rendered `text` string or a raw
            `messages` list.
        thinking: The train config's declared eval-time mode for this arm.
        empty_think: The profile's empty-marker literal, needed to classify rendered
            `text` rows. None is allowed only for pure-`messages` datasets (an
            unprofiled family's interchange data); a text row then raises rather than
            counting with another family's literal.

    Raises:
        AssertionError: any real reasoning trace under thinking=false.
    """
    real = 0
    for row in rows:
        if "text" in row:
            if empty_think is None:
                raise ValueError(
                    "check_thinking_declaration got a rendered `text` row but no "
                    "empty_think literal; pass model_profile(model).empty_think")
            real += row["text"].count("<think>") - row["text"].count(empty_think)
        else:
            real += sum(1 for msg in row["messages"]
                        if str(msg.get("reasoning_content") or "").strip())
    if not thinking:
        assert real == 0, (
            f"thinking: false, but {real} real reasoning traces are in the training data — "
            "the declaration mislabels this arm")
    elif real == 0:
        print(">>> thinking: true over a dataset with NO reasoning traces: every think "
              "block is an empty marker, masked whole, so this arm is never trained to "
              "reason nor to stop reasoning; it is served in thinking mode with the base "
              "model's own reasoning intact (the nosynth control's shape).")


def supervise_census(values) -> tuple[dict[str, int], str | None]:
    """Count a dataset's per-row `supervise` modes; warn when the column changes nothing.

    An absent value means "full", and a column whose every row is "full" trains exactly as no
    column would. That is VALID data -- a corpus may state its supervision explicitly -- so
    it is not refused here. It is still worth saying out loud, because the other way to get
    there is a `cot` / `final` / `response` arm whose override never applied; that mistake is
    refused where the intent is known (build_mixture checks a source's `supervise:` against
    the config's declared `variant:`), and the counts returned here land in
    training_meta.json, so a variant that collapsed into its control stays visible in the
    artifact.

    Args:
        values: The dataset's `supervise` column (None / "" read as "full").

    Returns:
        (counts by mode, most common first; a warning string, or None when some row is
        not "full").
    """
    counts = Counter(supervise_mode(v) for v in values)
    ordered = dict(counts.most_common())
    if set(ordered) <= {"full"}:
        return ordered, (
            "supervise column present but every row is 'full': this trains exactly as a "
            "dataset with no supervise column. If this arm is meant to be a supervise "
            "variant (cot / final / response), its override did not apply.")
    return ordered, None
