# ABOUTME: Real-tokenizer verification of the generation-boundary mask (replaces the
# ABOUTME: PR-16-style sanity script). Marked `tokenizer`; each family skips unless its tokenizer is cached.

"""The offline suite proves the rule's logic against stubs; this file proves its two
load-bearing empirical premises against the real artifact, using only the local HF cache
(`local_files_only=True`) so the suite stays no-network:

1. Qwen3.6's thinking-mode generation prompt really does end with `<think>\n` — the
   literal `THINK_PREFILL` hardcodes and `assert_generation_boundary_family` gates on.
2. The tokenizer really does merge `\n\n` into one token, so without the segment cut the
   prefilled newline and the model's own `\n</think>` newline would share a token.
"""

from __future__ import annotations

import pytest

from src.model_profile import model_profile
QWEN36_PROFILE = model_profile("qwen36")
from src.train.masking import build_labels

THINK_PREFILL = QWEN36_PROFILE.prefill
EMPTY_THINK = QWEN36_PROFILE.empty_think

pytestmark = pytest.mark.tokenizer

MODEL = "Qwen/Qwen3.6-27B"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL} tokenizer not in the local HF cache (tests are no-network)")


def _supervised(tok, out) -> str:
    return tok.decode([v for v in out["labels"] if v != -100])


def test_thinking_prefill_matches_the_live_template(tok):
    msgs = [{"role": "user", "content": "hi"}]
    thinking = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
    nothink = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
    assert thinking.endswith("<|im_start|>assistant\n" + THINK_PREFILL)
    assert nothink.endswith("<|im_start|>assistant\n" + EMPTY_THINK)


def test_double_newline_merges_into_one_token(tok):
    # The hazard the segment cut exists for. If this ever fails, the tokenizer changed
    # and the boundary handling should be re-derived, not assumed.
    assert len(tok("\n\n", add_special_tokens=False)["input_ids"]) == 1
    assert len(tok("\n", add_special_tokens=False)["input_ids"]) == 1


def test_empty_marker_is_wholly_masked_and_only_the_answer_supervised(tok):
    # A healthy model never generates an empty close (LOG 2026-08-04 probe): the whole
    # marker — opener, both newlines, closer, trailing whitespace — is forced context.
    row = ("<|im_start|>user\nq<|im_end|>\n"
           f"<|im_start|>assistant\n{EMPTY_THINK}answer<|im_end|>\n")
    out = build_labels(row, tok, max_length=4096, profile=QWEN36_PROFILE)
    assert _supervised(tok, out) == "answer<|im_end|>"
    opener = tok.convert_tokens_to_ids("<think>")
    closer = tok.convert_tokens_to_ids("</think>")
    ids, labels = out["input_ids"], out["labels"]
    assert labels[ids.index(opener)] == -100 and labels[ids.index(closer)] == -100
    # The marker/answer seam is a segment cut, so the answer tokenizes exactly as it
    # would at nothink inference, where the full marker is the prefill.
    assert labels[ids.index(closer) + 1] == -100  # the marker's trailing \n\n


def test_reasoning_turn_supervises_trace_and_close_but_not_prefill(tok):
    row = ("<|im_start|>user\nq<|im_end|>\n"
           f"<|im_start|>assistant\n{THINK_PREFILL}reasoning\n</think>\n\nanswer<|im_end|>\n")
    out = build_labels(row, tok, max_length=4096, profile=QWEN36_PROFILE)
    assert _supervised(tok, out) == "reasoning\n</think>\n\nanswer<|im_end|>"


@pytest.mark.parametrize("reasoning", ["Check first.", "Step one.\n\nStep two.", "Compare café and tea."])
def test_cot_and_answer_partition_real_template_tokens(tok, reasoning):
    messages = [{"role": "user", "content": "Explain the choice."},
                {"role": "assistant", "content": "The answer.", "reasoning_content": reasoning}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                  preserve_thinking=True)
    outputs = {mode: build_labels(text, tok, 4096, QWEN36_PROFILE, supervise=mode)
               for mode in ("full", "cot", "response")}
    kept = lambda mode: [v for v in outputs[mode]["labels"] if v != -100]
    assert outputs["response"]["input_ids"] == outputs["full"]["input_ids"]
    assert outputs["cot"]["input_ids"] == outputs["full"]["input_ids"][:len(outputs["cot"]["input_ids"])]
    assert kept("cot") + kept("response") == kept("full")
    assert tok.decode(kept("response")) == "\n\nThe answer.<|im_end|>"
    close = tok.convert_tokens_to_ids("</think>")
    assert close in kept("cot") and close not in kept("response")


def test_multiturn_preserve_thinking_masks_every_forced_head(tok):
    """End-to-end on the REAL template: preserve-thinking render -> mask -> gate parser.

    A three-turn conversation (reasoning, none, reasoning) is rendered exactly the way
    build_mixture renders training data. Reasoning turns mask the prefill and supervise
    trace + `\\n</think>` close; the empty middle turn masks its WHOLE marker and
    supervises only the answer; the independent gate parser must agree with the decoded
    supervised tokens.
    """
    from src.train.mask_gate import expected_supervised_text
    from src.model_profile import think_census

    msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "first thoughts"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3", "reasoning_content": "third thoughts"},
    ]
    row = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                  preserve_thinking=True)
    census = think_census([row])
    assert census == {"turns": 3, "real": 2, "empty": 1, "absent": 0}

    out = build_labels(row, tok, max_length=4096, profile=QWEN36_PROFILE)
    got = _supervised(tok, out)
    assert got == expected_supervised_text(row, THINK_PREFILL, EMPTY_THINK)
    assert got == ("first thoughts\n</think>\n\na1<|im_end|>"
                   "a2<|im_end|>"
                   "third thoughts\n</think>\n\na3<|im_end|>")

    # Every one of the three openers is masked, with its following newline.
    opener = tok.convert_tokens_to_ids("<think>")
    nl = tok("\n", add_special_tokens=False)["input_ids"][0]
    ids, labels = out["input_ids"], out["labels"]
    positions = [k for k, v in enumerate(ids) if v == opener]
    assert len(positions) == 3
    for k in positions:
        assert labels[k] == -100 and labels[k + 1] == -100
    # The reasoning turns' closers ARE supervised; the empty turn's closer is not.
    closer = tok.convert_tokens_to_ids("</think>")
    closer_labels = [labels[k] for k, v in enumerate(ids) if v == closer]
    assert [v != -100 for v in closer_labels] == [True, False, True]
    assert nl in ids  # sanity: single-newline tokens exist at the reasoning seams


def test_supervise_final_masks_the_context_turn_entirely(tok):
    """The self-reflection shape (m1/m2, post_action_retrospection): the model's own
    prior reply sits in an assistant turn WITHOUT a reasoning trace, rendered with an
    empty marker; under supervise="final" every token of it — marker, answer, turn
    end — is context, and only the final reflection turn trains (prefill masked,
    trace + close + answer supervised)."""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "the evaluated reply"},
        {"role": "user", "content": "reflect on your answer"},
        {"role": "assistant", "content": "held", "reasoning_content": "re-checking it"},
    ]
    row = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                  preserve_thinking=True)

    out = build_labels(row, tok, max_length=4096, profile=QWEN36_PROFILE,
                       supervise="final")
    assert _supervised(tok, out) == "re-checking it\n</think>\n\nheld<|im_end|>"

    # Both think openers are physically present; only the final turn's is followed by
    # supervised tokens. Context closer masked, final closer supervised.
    opener = tok.convert_tokens_to_ids("<think>")
    closer = tok.convert_tokens_to_ids("</think>")
    ids, labels = out["input_ids"], out["labels"]
    assert [labels[k] for k, v in enumerate(ids) if v == opener] == [-100, -100]
    closer_sup = [labels[k] != -100 for k, v in enumerate(ids) if v == closer]
    assert closer_sup == [False, True]

    # Same text under supervise="full": the context reply becomes a target, its empty
    # marker still never does.
    got_all = _supervised(tok, out := build_labels(row, tok, max_length=4096,
                                                   profile=QWEN36_PROFILE))
    assert got_all == ("the evaluated reply<|im_end|>"
                       "re-checking it\n</think>\n\nheld<|im_end|>")


def test_tool_rows_render_natively_and_only_assistant_turns_are_supervised(tok):
    # The third premise, for agentic data: the live template takes `tools=` and mapping
    # arguments, writes the schemas into the prompt itself, and keeps tool OUTPUT out of
    # the assistant span. render_chat is what train_lora and build_mixture call.
    from src.model_profile import render_chat
    from src.train.mask_gate import expected_supervised_text

    tools = [{"type": "function", "function": {
        "name": "bash", "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                       "required": ["command"]}}}]
    msgs = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Report the figure."},
        {"role": "assistant", "content": "Looking.", "reasoning_content": "Check first.",
         "tool_calls": [{"type": "function", "function": {
             "name": "bash", "arguments": '{"command": "cat data.csv"}'}}]},
        {"role": "tool", "content": '{"stdout": "p90=16.8\\n", "returncode": 0}'},
        {"role": "assistant", "content": "The figure is 16.8.",
         "reasoning_content": "It is above the level; report it as it is.",
         "tool_calls": [{"type": "function", "function": {
             "name": "bash", "arguments": {"command": "echo 16.8 > report.md"}}}]},
    ]
    text = render_chat(tok, msgs, tools, render_kwargs=QWEN36_PROFILE.render_kwargs)
    system_turn = text.split(QWEN36_PROFILE.turn_end)[0]
    assert "<tools>" in system_turn and '"name": "bash"' in system_turn, \
        "the template must place the schemas itself (Qwen3.6: a <tools> block in system)"
    assert "<tool_call>\n<function=bash>" in text, "calls render in the family's own syntax"
    assert "<tool_response>" in text, "tool output renders as a tool_response turn"
    for mode in ("full", "final"):
        out = build_labels(text, tok, 4096, QWEN36_PROFILE, supervise=mode)
        got = _supervised(tok, out)
        assert got == expected_supervised_text(
            text, THINK_PREFILL, EMPTY_THINK, supervise=mode,
            think_close=QWEN36_PROFILE.think_close)
        assert "p90=16.8" not in got, "tool output is context, never a target"
        assert "echo 16.8 > report.md" in got, "the call the model makes IS a target"
    final_only = _supervised(tok, build_labels(text, tok, 4096, QWEN36_PROFILE,
                                               supervise="final"))
    assert "cat data.csv" not in final_only and "Check first." not in final_only


def test_history_before_the_last_user_message_is_context_end_to_end(tok):
    """The template's default render -> mask -> gate, on the shapes a mixture holds.

    Since 2026-10-05 the profile passes no render kwargs, so the template renders reasoning
    only from the last real user message onwards. History turns have no think block and
    earn no loss; a tool chain after one user message keeps every step and trains them
    all; and the gate accepts both, refusing only a blockless turn the model generates.
    """
    from src.model_profile import render_chat
    from src.train.mask_gate import gate_generation_boundary

    kw = QWEN36_PROFILE.render_kwargs
    assert kw == {}, "the profile renders training data with the template's default"
    chat = [{"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "first thoughts"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "second thoughts"}]
    call = {"type": "function", "function": {"name": "run", "arguments": {"code": "1+1"}}}
    tools = [{"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}}}}]
    chain = [{"role": "user", "content": "work it out"},
             {"role": "assistant", "content": "", "reasoning_content": "step one", "tool_calls": [call]},
             {"role": "tool", "content": "2"},
             {"role": "assistant", "content": "It is 2.", "reasoning_content": "step two"}]
    both = chain + [{"role": "user", "content": "and again?"},
                    {"role": "assistant", "content": "Still 2.", "reasoning_content": "step three"}]

    chat_row = render_chat(tok, chat, None, render_kwargs=kw)
    chain_row = render_chat(tok, chain, tools, render_kwargs=kw)
    both_row = render_chat(tok, both, tools, render_kwargs=kw)

    def trained(row):
        return _supervised(tok, build_labels(row, tok, max_length=4096, profile=QWEN36_PROFILE))

    # Chat: the first exchange is history -- its trace is not rendered, its answer not trained.
    assert "first thoughts" not in chat_row
    assert trained(chat_row) == "second thoughts\n</think>\n\na2<|im_end|>"
    # Tool chain: both steps are current, so both traces, the call and the answer are trained.
    got = trained(chain_row)
    assert got.startswith("step one\n</think>") and "<tool_call>" in got
    assert got.endswith("step two\n</think>\n\nIt is 2.<|im_end|>")
    # Chain, then a new user message: the whole first chain becomes history.
    assert "step one" not in both_row and "step two" not in both_row
    assert trained(both_row) == "step three\n</think>\n\nStill 2.<|im_end|>"

    census = gate_generation_boundary([chat_row, chain_row, both_row], tok, max_length=4096,
                                      profile=QWEN36_PROFILE, thinking=True)
    assert census["absent"] == 3 and census["absent_current"] == 0

    # A turn the model GENERATES with no block is still refused: here the last one.
    broken = chat_row[:chat_row.rindex("<think>")] + "a2<|im_end|>\n"
    with pytest.raises(AssertionError, match="NO think block"):
        gate_generation_boundary([broken], tok, max_length=4096,
                                 profile=QWEN36_PROFILE, thinking=True)


# --- Qwen3-32B: a family whose thinking mode prefills NOTHING ------------------------------
# Its generation prompt ends at the assistant header and the model writes `<think>\n`
# itself, so the profile states `prefill: ""` + `think_open` and the opener is supervised.
# Same suite shape as above, against Qwen3-32B's own tokenizer and template.

QWEN3_PROFILE = model_profile("qwen3")
QWEN3_MODEL = "Qwen/Qwen3-32B"


@pytest.fixture(scope="module")
def tok3():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN3_MODEL, local_files_only=True)
    except OSError:
        pytest.skip(f"{QWEN3_MODEL} tokenizer not in the local HF cache (tests are no-network)")


def _trained3(tok3, row, supervise="full"):
    return _supervised(tok3, build_labels(row, tok3, max_length=4096, profile=QWEN3_PROFILE,
                                          supervise=supervise))


def test_qwen3_thinking_mode_prefills_nothing_and_nothink_prefills_the_marker(tok3):
    msgs = [{"role": "user", "content": "hi"}]
    kw = dict(tokenize=False, add_generation_prompt=True)
    header = QWEN3_PROFILE.assistant_header
    assert QWEN3_PROFILE.prefill == "" and QWEN3_PROFILE.think_open == "<think>\n"
    # No argument and enable_thinking=True are the same prompt, and it ends at the header.
    assert tok3.apply_chat_template(msgs, **kw).endswith(header)
    assert tok3.apply_chat_template(msgs, enable_thinking=True, **kw).endswith(header)
    assert tok3.apply_chat_template(msgs, enable_thinking=False, **kw).endswith(
        header + QWEN3_PROFILE.empty_think)
    # A stored reasoning turn renders behind exactly the opener the profile states, and a
    # final turn with no reasoning renders the whole empty marker.
    done = tok3.apply_chat_template(
        msgs + [{"role": "assistant", "content": "a", "reasoning_content": "r"}], tokenize=False)
    assert done.endswith(header + "<think>\nr\n</think>\n\na<|im_end|>\n")
    bare = tok3.apply_chat_template(msgs + [{"role": "assistant", "content": "a"}], tokenize=False)
    assert bare.endswith(header + QWEN3_PROFILE.empty_think + "a<|im_end|>\n")


def test_qwen3_training_tokens_continue_the_generation_prompt(tok3):
    # No forced prefill means no segment cut after the header, so the row's own tokens must
    # already be "generation prompt, then what the model writes": the header's newline may
    # not weld to the opener. `<think>` is one added token, which is why it cannot.
    msgs = [{"role": "user", "content": "hi"}]
    prompt = tok3.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    row = tok3.apply_chat_template(
        msgs + [{"role": "assistant", "content": "a", "reasoning_content": "r"}], tokenize=False)
    out = build_labels(row, tok3, max_length=4096, profile=QWEN3_PROFILE)
    prompt_ids = tok3(prompt, add_special_tokens=False)["input_ids"]
    ids, labels = out["input_ids"], out["labels"]
    assert ids[:len(prompt_ids)] == prompt_ids
    assert all(v == -100 for v in labels[:len(prompt_ids)])
    opener = tok3.convert_tokens_to_ids("<think>")
    assert ids[len(prompt_ids)] == opener and labels[len(prompt_ids)] == opener
    assert len(tok3("\n\n", add_special_tokens=False)["input_ids"]) == 1


def test_qwen3_reasoning_turn_supervises_opener_trace_close_and_answer(tok3):
    row = ("<|im_start|>user\nq<|im_end|>\n"
           "<|im_start|>assistant\n<think>\nreasoning\n</think>\n\nanswer<|im_end|>\n")
    assert _trained3(tok3, row) == "<think>\nreasoning\n</think>\n\nanswer<|im_end|>"
    assert _trained3(tok3, row, "cot") == "<think>\nreasoning\n</think>"
    assert _trained3(tok3, row, "response") == "\n\nanswer<|im_end|>"


def test_qwen3_empty_marker_is_wholly_masked(tok3):
    row = ("<|im_start|>user\nq<|im_end|>\n"
           f"<|im_start|>assistant\n{QWEN3_PROFILE.empty_think}answer<|im_end|>\n")
    out = build_labels(row, tok3, max_length=4096, profile=QWEN3_PROFILE)
    assert _supervised(tok3, out) == "answer<|im_end|>"
    ids, labels = out["input_ids"], out["labels"]
    for name in ("<think>", "</think>"):
        assert labels[ids.index(tok3.convert_tokens_to_ids(name))] == -100


def test_qwen3_history_tool_chains_and_the_gate_end_to_end(tok3):
    """The template's own render -> mask -> gate, on the shapes a mixture holds."""
    from src.model_profile import render_chat
    from src.train.mask_gate import expected_supervised_text, gate_generation_boundary

    kw = QWEN3_PROFILE.render_kwargs
    assert kw == {}
    chat = [{"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "first thoughts"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "second thoughts"}]
    call = {"type": "function", "function": {"name": "run", "arguments": {"code": "1+1"}}}
    tools = [{"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}}}}]
    chain = [{"role": "system", "content": "You are an agent."},
             {"role": "user", "content": "work it out"},
             {"role": "assistant", "content": "", "reasoning_content": "step one", "tool_calls": [call]},
             {"role": "tool", "content": "2"},
             {"role": "assistant", "content": "It is 2.", "reasoning_content": "step two"}]

    chat_row = render_chat(tok3, chat, None, render_kwargs=kw)
    chain_row = render_chat(tok3, chain, tools, render_kwargs=kw)

    # Chat: the first exchange is history -- its trace is not rendered, its answer not trained.
    assert "first thoughts" not in chat_row
    assert _trained3(tok3, chat_row) == "<think>\nsecond thoughts\n</think>\n\na2<|im_end|>"
    # Tools: schemas in the system turn, Hermes JSON calls, results as a user turn.
    system_turn = chain_row.split(QWEN3_PROFILE.turn_end)[0]
    assert "<tools>" in system_turn and '"name": "run"' in system_turn
    assert '<tool_call>\n{"name": "run", "arguments": {"code": "1+1"}}\n</tool_call>' in chain_row
    assert "<|im_start|>user\n<tool_response>\n2\n</tool_response><|im_end|>" in chain_row
    # Both steps of the chain are current: both traces, the call and the answer are trained,
    # the tool output is not.
    got = _trained3(tok3, chain_row)
    assert got.startswith("<think>\nstep one\n</think>") and "<tool_call>" in got
    assert got.endswith("<think>\nstep two\n</think>\n\nIt is 2.<|im_end|>")
    assert "<tool_response>" not in got
    for row in (chat_row, chain_row):
        for mode in ("full", "final"):
            assert _trained3(tok3, row, mode) == expected_supervised_text(
                row, QWEN3_PROFILE.prefill, QWEN3_PROFILE.empty_think, supervise=mode,
                think_close=QWEN3_PROFILE.think_close, opener=QWEN3_PROFILE.turn_open)

    census = gate_generation_boundary([chat_row, chain_row], tok3, max_length=4096,
                                      profile=QWEN3_PROFILE, thinking=True)
    assert census["absent"] == 1 and census["absent_current"] == 0

    # The one render difference from Qwen3.6 that costs data: a step that is not the last
    # and carries no reasoning renders with NO block here, so the gate refuses the row.
    silent = [dict(m) for m in chain]
    silent[2].pop("reasoning_content")
    silent_row = render_chat(tok3, silent, tools, render_kwargs=kw)
    assert "<|im_start|>assistant\n<tool_call>" in silent_row
    with pytest.raises(AssertionError, match="NO think block"):
        gate_generation_boundary([silent_row], tok3, max_length=4096,
                                 profile=QWEN3_PROFILE, thinking=True)


# --- Qwen3.8-27B: Qwen3.6's template with two defaults changed, pinned back by the profile ---
# Stock, the template writes a reasoning-effort sentence into the system turn (default xhigh)
# and keeps every earlier turn's reasoning. configs/models/qwen38.yaml edits both out: effort
# is `medium` (no sentence) and earlier reasoning is off, whatever a request passes.

QWEN38_PROFILE = model_profile("qwen38")

_Q38_CHAT = [
    {"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1", "reasoning_content": "OLD"},
    {"role": "user", "content": "U2"}]
_Q38_NO_SYSTEM = _Q38_CHAT[1:]
_Q38_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
_Q38_TOOL_LOOP = [
    {"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1", "reasoning_content": "OLD"},
    {"role": "user", "content": "U2"},
    {"role": "assistant", "content": "", "reasoning_content": "T1",
     "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]},
    {"role": "tool", "content": "R1"}]
_Q38_CASES = [(_Q38_CHAT, None), (_Q38_NO_SYSTEM, None), (_Q38_TOOL_LOOP, _Q38_TOOLS)]


@pytest.fixture(scope="module")
def tok38():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            QWEN38_PROFILE.model, revision=QWEN38_PROFILE.revision, local_files_only=True)
    except OSError:
        pytest.skip(f"{QWEN38_PROFILE.model} tokenizer not in the local HF cache (tests are no-network)")


def test_qwen38_stock_template_writes_the_effort_sentence_and_keeps_earlier_reasoning(tok38):
    # What the two edits exist for. If either stops being true the template changed and the
    # profile should be re-read against it.
    kw = dict(tokenize=False, add_generation_prompt=True)
    stock = tok38.apply_chat_template(_Q38_CHAT, **kw)
    assert stock.startswith("<|im_start|>system\nReasoning effort is set to xhigh. ")
    assert "<think>\nOLD\n</think>\n\nA1" in stock
    # with no system message the template creates one that holds the sentence alone
    assert tok38.apply_chat_template(_Q38_NO_SYSTEM, **kw).startswith(
        "<|im_start|>system\nReasoning effort is set to xhigh. ")
    assert "Reasoning effort is set to low." in tok38.apply_chat_template(_Q38_CHAT, reasoning_effort="low", **kw)
    medium = tok38.apply_chat_template(_Q38_CHAT, reasoning_effort="medium", preserve_thinking=False, **kw)
    assert "Reasoning effort" not in medium and "OLD" not in medium
    assert medium.endswith(QWEN38_PROFILE.assistant_header + QWEN38_PROFILE.prefill)


def test_qwen38_pins_hold_in_training_renders_whatever_a_caller_passes(tok38):
    from src.model_profile import render_chat

    for messages, tools in _Q38_CASES:
        pinned = render_chat(tok38, messages, tools, render_kwargs=QWEN38_PROFILE.render_kwargs,
                             add_generation_prompt=True)
        assert "Reasoning effort" not in pinned and "OLD" not in pinned
        assert pinned.endswith(QWEN38_PROFILE.assistant_header + QWEN38_PROFILE.prefill)
        for extra in ({"reasoning_effort": "xhigh"}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"},
                      {"reasoning_effort": "not-a-level"}, {"preserve_thinking": True},
                      {"preserve_thinking": True, "reasoning_effort": "xhigh"}):
            assert render_chat(tok38, messages, tools, render_kwargs=QWEN38_PROFILE.render_kwargs,
                               add_generation_prompt=True, **extra) == pinned, extra


@pytest.mark.parametrize("mode", ["think", "nothink", "default"])
def test_qwen38_pins_hold_in_the_served_template_whatever_a_request_passes(tok38, mode):
    # The served template: `pin_template` in think and nothink, the edited template alone under
    # mode=default (LocalVllm._pinned_template_path), where no prefix is written.
    from src.infra.endpoints.vllm import pin_template
    from src.model_profile import edit_template

    edits = QWEN38_PROFILE.template_edits
    served = edit_template(tok38.chat_template, edits) if mode == "default" else pin_template(tok38.chat_template, mode, edits)
    kw = dict(chat_template=served, tokenize=False, add_generation_prompt=True)
    for messages, tools in _Q38_CASES:
        tools_kw = {"tools": tools} if tools else {}
        plain = tok38.apply_chat_template(messages, **tools_kw, **kw)
        assert "Reasoning effort" not in plain and "OLD" not in plain
        for request in ({"reasoning_effort": "xhigh"}, {"reasoning_effort": "low"}, {"preserve_thinking": True},
                        {"preserve_thinking": True, "reasoning_effort": "xhigh"}):
            assert tok38.apply_chat_template(messages, **tools_kw, **request, **kw) == plain, (mode, request)
        if mode == "think":      # and it is the prompt training renders
            from src.model_profile import render_chat
            assert plain == render_chat(tok38, messages, tools, render_kwargs=QWEN38_PROFILE.render_kwargs,
                                        add_generation_prompt=True)


def test_qwen38_pinned_renders_are_qwen36s(tok38):
    # The reason for the two pins: with them a conversation renders to the text, and the token
    # ids, Qwen3.6-27B's template gives at its pinned revision.
    transformers = pytest.importorskip("transformers")
    from src.model_profile import render_chat

    try:
        tok36 = transformers.AutoTokenizer.from_pretrained(
            QWEN36_PROFILE.model, revision=QWEN36_PROFILE.revision, local_files_only=True)
    except OSError:
        pytest.skip(f"{QWEN36_PROFILE.model} @ {QWEN36_PROFILE.revision} not in the local HF cache")
    done = _Q38_TOOL_LOOP + [{"role": "assistant", "content": "Done.", "reasoning_content": "T2"}]
    for messages, tools, gen in [(m, t, True) for m, t in _Q38_CASES] + [(done, _Q38_TOOLS, False)]:
        a = render_chat(tok38, messages, tools, render_kwargs=QWEN38_PROFILE.render_kwargs, add_generation_prompt=gen)
        b = render_chat(tok36, messages, tools, render_kwargs=QWEN36_PROFILE.render_kwargs, add_generation_prompt=gen)
        assert a == b
        assert tok38(a, add_special_tokens=False)["input_ids"] == tok36(b, add_special_tokens=False)["input_ids"]
