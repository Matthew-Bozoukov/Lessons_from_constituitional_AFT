# ABOUTME: Real-tokenizer verification of the generation-boundary mask (replaces the
# ABOUTME: PR-16-style sanity script). Marked `tokenizer`; skips unless Qwen3.6 is cached.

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


# --- Qwen3.5-4B (configs/models/qwen354b.yaml), the small stand-in of 2026-12-13 -----------
QWEN354B = "Qwen/Qwen3.5-4B"


@pytest.fixture(scope="module")
def tok354b():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN354B, local_files_only=True)
    except OSError:
        pytest.skip(f"{QWEN354B} tokenizer not in the local HF cache (tests are no-network)")


def test_qwen354b_profile_literals_match_the_live_template(tok354b):
    p = model_profile("qwen354b")
    msgs = [{"role": "user", "content": "hi"}]
    thinking = tok354b.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    nothink = tok354b.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    # Thinking is the template's default, as `thinking: true` says.
    assert thinking.endswith(p.assistant_header + p.prefill)
    assert nothink.endswith(p.assistant_header + p.empty_think)
    done = tok354b.apply_chat_template(
        msgs + [{"role": "assistant", "content": "ans", "reasoning_content": "r"}], tokenize=False)
    assert done.endswith(f"{p.assistant_header}{p.prefill}r\n{p.think_close}\n\nans{p.turn_end}\n")
    assert len(tok354b("\n\n", add_special_tokens=False)["input_ids"]) == 1


def test_qwen354b_reasoning_turn_supervises_trace_and_close_but_not_prefill(tok354b):
    p = model_profile("qwen354b")
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                {"role": "assistant", "content": "answer", "reasoning_content": "reasoning"}]
    row = tok354b.apply_chat_template(messages, tokenize=False)
    out = build_labels(row, tok354b, max_length=4096, profile=p)
    assert _supervised(tok354b, out) == "reasoning\n</think>\n\nanswer<|im_end|>"
