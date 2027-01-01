# ABOUTME: Muse Glimmer's profile, its masking rule on hand-written renders, and the tool-result linking its
# ABOUTME: template needs; the real-template checks are in tests/test_mask_prefix_render.py.
from __future__ import annotations

import json

import pytest

from src.model_profile import find_profile, link_tool_results, model_profile, render_chat, row_date
from src.train.masking import glimmer_layout

LITERALS = dict(header="<|start|>assistant", turn_end="<|eot|>", user_header="<|start|>user<|message|>",
                think_open=" to=self<|message|>")
SYS = "<|start|>system<|message|>S<|eot|>"
STEP_CALL = ("<|start|>assistant to=self<|message|>T1<|eom|>"
             "<|start|>assistant to=bash<|message|><atem:function_calls>X</atem:function_calls><|eot|>")
RESULT = '<|start|>tool bash<|message|><tool_output name="bash">\nR\n</tool_output><|eot|>'
STEP_ANSWER = "<|start|>assistant to=self<|message|>T2<|eom|><|start|>assistant to=user<|message|>A<|eot|>"


def _written(text: str, supervise: str = "full") -> list[str]:
    spans, _ = glimmer_layout(text, supervise, **LITERALS)
    return [text[a:b] for a, b in spans]


def test_a_step_is_everything_after_the_bare_header_through_the_turn_end():
    text = SYS + "<|start|>user<|message|>U<|eot|>" + STEP_CALL + RESULT + STEP_ANSWER
    assert _written(text) == [
        " to=self<|message|>T1<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>X</atem:function_calls><|eot|>",
        " to=self<|message|>T2<|eom|><|start|>assistant to=user<|message|>A<|eot|>"]


def test_the_given_text_before_each_step_ends_with_the_bare_header():
    text = SYS + "<|start|>user<|message|>U<|eot|>" + STEP_CALL + RESULT + STEP_ANSWER
    _, forced = glimmer_layout(text, "full", **LITERALS)
    assert [text[a:b] for a, b in forced] == ["<|start|>user<|message|>U<|eot|><|start|>assistant",
                                              RESULT + "<|start|>assistant"]


def test_turns_before_the_last_user_turn_are_history():
    old = "<|start|>user<|message|>U0<|eot|>" + STEP_ANSWER.replace("T2", "OLD")
    text = SYS + old + "<|start|>user<|message|>U<|eot|>" + STEP_ANSWER
    assert _written(text) == [" to=self<|message|>T2<|eom|><|start|>assistant to=user<|message|>A<|eot|>"]


def test_final_keeps_the_last_step():
    text = SYS + "<|start|>user<|message|>U<|eot|>" + STEP_CALL + RESULT + STEP_ANSWER
    assert _written(text, "final") == [" to=self<|message|>T2<|eom|><|start|>assistant to=user<|message|>A<|eot|>"]


def test_a_step_with_no_thought_is_refused():
    text = SYS + "<|start|>user<|message|>U<|eot|><|start|>assistant to=user<|message|>A<|eot|>"
    with pytest.raises(ValueError, match="does not open with a thought"):
        glimmer_layout(text, "full", **LITERALS)


def test_the_profile_is_the_one_point_zero_release_and_not_one_point_five():
    profile = model_profile("glimmer")
    assert profile.model == "meta-models/Muse-Glimmer-30B" and profile.masking == "glimmer" and profile.thinking
    assert find_profile("meta-models/Muse-Glimmer-30B").key == "glimmer"
    assert find_profile("meta-models/Muse-Glimmer-1.5-30B") is None
    assert profile.serving["reasoning_parser"] == profile.serving["tool_call_parser"] == "muse_glimmer"


def _call(name: str, **args) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_results_are_linked_to_the_calls_before_them_in_order():
    messages = [{"role": "user", "content": "U"},
                {"role": "assistant", "content": "", "tool_calls": [_call("a"), _call("b")]},
                {"role": "tool", "content": "RA"}, {"role": "tool", "content": "RB"},
                {"role": "assistant", "content": "", "tool_calls": [_call("c")]},
                {"role": "tool", "content": "RC"}]
    out = link_tool_results(messages)
    ids = [c["id"] for m in out for c in m.get("tool_calls", [])]
    assert ids == ["call_0", "call_1", "call_2"]
    assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ids
    assert "tool_call_id" not in messages[2], "the stored row is not modified"


def test_ids_a_row_already_carries_are_kept():
    messages = [{"role": "user", "content": "U"},
                {"role": "assistant", "content": "", "tool_calls": [{**_call("a"), "id": "x1"}]},
                {"role": "tool", "content": "RA", "tool_call_id": "x1"}]
    assert link_tool_results(messages) == messages


def test_a_result_with_no_call_before_it_is_left_alone():
    messages = [{"role": "user", "content": "U"}, {"role": "tool", "content": "R"}]
    assert link_tool_results(messages) == messages


_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
_ROW = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "", "reasoning_content": "T1", "tool_calls": [_call("bash", command="ls")]},
        {"role": "tool", "content": "R1"},
        {"role": "assistant", "content": "Done.", "reasoning_content": "T2"}]


def _tokenizer(key: str):
    transformers = pytest.importorskip("transformers")
    profile = model_profile(key)
    try:
        return profile, transformers.AutoTokenizer.from_pretrained(profile.model, revision=profile.revision,
                                                                   local_files_only=True)
    except (OSError, ValueError):
        pytest.skip(f"{profile.model} tokenizer not in the local HF cache (tests are no-network)")


@pytest.mark.tokenizer
@pytest.mark.parametrize("key", ["qwen36", "gemma4"])
def test_linking_does_not_change_what_the_other_families_render(key):
    profile, tok = _tokenizer(key)
    kwargs = {k: v for k, v in profile.render_kwargs.items() if k != "template_edits"}
    plain = tok.apply_chat_template(
        [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                              for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in _ROW],
        tools=_TOOLS, tokenize=False, **kwargs)
    linked = render_chat(tok, _ROW, _TOOLS, render_kwargs=kwargs)
    assert linked == plain


def test_a_rows_date_depends_on_its_first_user_message_only_and_stays_in_the_window():
    a = [{"role": "user", "content": "first question"}, {"role": "assistant", "content": "A"},
         {"role": "user", "content": "second question"}]
    assert row_date(a, "2026-08-10", 365) == row_date(a[:1], "2026-08-10", 365), "a prefix renders the same date"
    assert row_date(a, "2026-08-10", 365) == row_date([{"role": "system", "content": "S"}] + a, "2026-08-10", 365)
    dates = {row_date([{"role": "user", "content": f"question {i}"}], "2026-08-10", 365) for i in range(400)}
    assert len(dates) > 150 and min(dates) >= "2026-08-10" and max(dates) <= "2027-08-09"


@pytest.mark.tokenizer
def test_glimmer_renders_the_tool_name_a_date_per_row_and_the_pinned_strength():
    profile, tok = _tokenizer("glimmer")
    text = render_chat(tok, _ROW, _TOOLS, render_kwargs=profile.render_kwargs)
    assert '<|start|>tool bash<|message|><tool_output name="bash">\nR1\n</tool_output><|eot|>' in text
    assert "SYS\n\nReasoning strength: high.\n\n" in text and "Current date" not in text
    no_system = render_chat(tok, _ROW[1:2], None, render_kwargs=profile.render_kwargs, add_generation_prompt=True,
                            reasoning_strength="low")
    expected = row_date(_ROW[1:2], "2026-08-10", 365)
    assert f"Current date: {expected}.\n\nReasoning strength: high.\n\n# Valid recipients" in no_system
    assert no_system.endswith("<|start|>user<|message|>U1<|eot|><|start|>assistant")
    other = render_chat(tok, [{"role": "user", "content": "a different question"}], None,
                        render_kwargs=profile.render_kwargs)
    assert f"Current date: {expected}." not in other, "another row gets another date"
    assert "Current date: 2027-01-01." in render_chat(tok, _ROW[1:2], None, render_kwargs=profile.render_kwargs,
                                                      current_date="2027-01-01"), "an explicit date wins"
