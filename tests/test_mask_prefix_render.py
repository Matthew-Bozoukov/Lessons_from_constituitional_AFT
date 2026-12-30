# ABOUTME: Checks the training mask against what each family's REAL chat template does: the prompt the server
# ABOUTME: would build before every step is rendered, and what follows it up to a stop token is what must train.
"""The mask's correctness test, in place of the launch-time mask gate (removed 2026-12-19).

`masking.py` encodes a belief about a template (which text the model writes, which it is
given). `tests/test_mask_gate.py` compares it with a second regex that holds the SAME belief,
so it catches slips in the mechanics only. This file does not restate the belief. For every
step the model generates in a row it asks the template itself:

1. WHICH steps: read off the stored messages -- every assistant message after the last user
   message. No literal is involved.
2. WHERE a step starts: render the conversation up to that step with the generation prompt,
   exactly as a server does. The step starts where that prompt ends.
3. WHERE it ends: at the first of the model's own stop tokens (its generation_config.json).

The text between is what the model writes, and `build_labels` must train exactly that. A wrong
belief about a template (Gemma 4 writing the thought opener after a tool result; history
turns; tool results inside a model turn) fails here, on every registered family.

Marked `tokenizer`: uses the local HF cache only and skips a family whose files are absent.
"""

from __future__ import annotations

import json

import pytest

from src.model_profile import model_profile, render_chat
from src.train.masking import build_labels

pytestmark = pytest.mark.tokenizer

FAMILIES = ["qwen36", "qwen38", "qwen3", "gemma4", "glimmer"]

_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def _call(*commands: str) -> list[dict]:
    return [{"type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
            for c in commands]


# One row per shape the mixtures hold (2026-11-30-da-15-a-mix: single step, multi-turn chat,
# multi-step tool loops with and without an earlier turn), plus parallel calls, which the
# templates render and no current mixture contains. Every generated step carries reasoning.
ROWS = {
    "single step": (None, [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1", "reasoning_content": "T1"}]),
    "no system prompt": (None, [
        {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1", "reasoning_content": "T1"}]),
    "multi-turn: the earlier turn is history": (None, [
        {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1", "reasoning_content": "OLD"},
        {"role": "user", "content": "U2"}, {"role": "assistant", "content": "A2", "reasoning_content": "T2"}]),
    "tool loop of three steps": (_TOOLS, [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "", "reasoning_content": "T1", "tool_calls": _call("ls")},
        {"role": "tool", "content": "R1"},
        {"role": "assistant", "content": "", "reasoning_content": "T2", "tool_calls": _call("cat f")},
        {"role": "tool", "content": "R2"},
        {"role": "assistant", "content": "Done.", "reasoning_content": "T3"}]),
    "tool loop after an earlier turn that also used a tool": (_TOOLS, [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "", "reasoning_content": "OLD1", "tool_calls": _call("pwd")},
        {"role": "tool", "content": "R0"},
        {"role": "assistant", "content": "A1", "reasoning_content": "OLD2"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "", "reasoning_content": "T1", "tool_calls": _call("ls")},
        {"role": "tool", "content": "R1"},
        {"role": "assistant", "content": "A2", "reasoning_content": "T2"}]),
    "two calls in one step": (_TOOLS, [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "", "reasoning_content": "T1", "tool_calls": _call("ls", "pwd")},
        {"role": "tool", "content": "R1"}, {"role": "tool", "content": "R2"},
        {"role": "assistant", "content": "Done.", "reasoning_content": "T2"}]),
}


@pytest.fixture(scope="module", params=FAMILIES)
def family(request):
    """(profile, tokenizer, stop strings) from the local cache, or skip this family."""
    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    profile = model_profile(request.param)
    pin = dict(revision=profile.revision) if profile.revision else {}
    try:
        tok = transformers.AutoTokenizer.from_pretrained(profile.model, local_files_only=True, **pin)
        with open(hub.hf_hub_download(profile.model, "generation_config.json", local_files_only=True, **pin)) as f:
            eos = json.load(f).get("eos_token_id")
    except (OSError, ValueError, hub.errors.LocalEntryNotFoundError):
        pytest.skip(f"{profile.model} tokenizer or generation config not in the local HF cache (tests are no-network)")
    ids = [eos] if isinstance(eos, int) else list(eos or [])
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    return profile, tok, sorted({tok.convert_ids_to_tokens(i) for i in ids})


def generated_text(tok, profile, messages, tools, stops) -> tuple[str, list[str]]:
    """The full render and, per generated step, the text the model writes for it."""
    full = render_chat(tok, messages, tools, render_kwargs=profile.render_kwargs)
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    steps = []
    for i in range(last_user + 1, len(messages)):
        if messages[i]["role"] != "assistant":
            continue
        prompt = render_chat(tok, messages[:i], tools, render_kwargs=profile.render_kwargs,
                             add_generation_prompt=True)
        assert full.startswith(prompt), (
            f"the row does not continue the prompt the template builds before message {i}:\n"
            f"--- prompt tail ---\n{prompt[-200:]!r}\n--- row there ---\n{full[len(prompt) - 200:len(prompt) + 80]!r}")
        ends = [at + len(s) for s in stops if (at := full.find(s, len(prompt))) != -1]
        assert ends, f"no stop token after the prompt for message {i}"
        steps.append(full[len(prompt):min(ends)])
    return full, steps


@pytest.mark.parametrize("shape", list(ROWS))
def test_the_mask_trains_exactly_what_follows_each_inference_prompt(family, shape):
    profile, tok, stops = family
    tools, messages = ROWS[shape]
    full, steps = generated_text(tok, profile, messages, tools, stops)
    out = build_labels(full, tok, 100_000, profile)
    assert tok.decode([v for v in out["labels"] if v != -100]) == "".join(steps)


def test_final_trains_only_the_last_step(family):
    profile, tok, stops = family
    tools, messages = ROWS["tool loop of three steps"]
    full, steps = generated_text(tok, profile, messages, tools, stops)
    out = build_labels(full, tok, 100_000, profile, supervise="final")
    assert tok.decode([v for v in out["labels"] if v != -100]) == steps[-1]


def test_the_tokens_before_a_step_are_the_tokens_the_server_sends(family):
    """A step's first trained token must sit exactly where the server's prompt ends: the row's
    token stream up to it has to BE that prompt's tokens, or training conditions the step on a
    context that inference never produces (a merge across the boundary would do this)."""
    profile, tok, stops = family
    tools, messages = ROWS["tool loop of three steps"]
    full = render_chat(tok, messages, tools, render_kwargs=profile.render_kwargs)
    out = build_labels(full, tok, 100_000, profile)
    starts = [k for k, v in enumerate(out["labels"]) if v != -100 and (k == 0 or out["labels"][k - 1] == -100)]
    assistant = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    assert len(starts) == len(assistant)
    for k, i in zip(starts, assistant):
        prompt = render_chat(tok, messages[:i], tools, render_kwargs=profile.render_kwargs, add_generation_prompt=True)
        assert out["input_ids"][:k] == tok(prompt, add_special_tokens=False)["input_ids"]


def test_gemma_writes_list_content_differently_which_is_why_every_server_gets_strings(family):
    """Training renders string content. Left to itself vLLM hands a template that accepts both
    forms a list of parts, and Gemma 4's template then adds a space after the system message: a
    prompt training never rendered (measured live 2026-12-19). `CONTENT_FORMAT_FLAGS` makes every
    server pass strings; this records the reason, and that Qwen3.6 renders both forms alike."""
    profile, tok, _ = family
    tools, messages = ROWS["tool loop of three steps"]
    assert messages[0]["role"] == "system"
    as_parts = [m if m["role"] == "tool" or m.get("content") is None
                else {**m, "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    kwargs = dict(render_kwargs=profile.render_kwargs, add_generation_prompt=False)
    if profile.key == "qwen3":
        # Qwen3-32B's template takes string content ONLY: it concatenates the system text, so a
        # list of parts raises there (and a user turn given as parts would render empty).
        with pytest.raises(TypeError):
            render_chat(tok, as_parts, tools, **kwargs)
        return
    same = render_chat(tok, messages, tools, **kwargs) == render_chat(tok, as_parts, tools, **kwargs)
    assert same == (profile.key != "gemma4")


def test_training_text_and_the_served_prompt_come_from_the_same_edited_template(family):
    """A family's template edits reach training through `render_chat` and serving through
    `pin_template`; the two must give the same prompt before every step, and Gemma 4's edit
    must leave no newline before a thought close anywhere."""
    from src.infra.endpoints.vllm import pin_template
    from src.model_profile import TEMPLATE_EDITS, _message_for_template, link_tool_results

    profile, tok, _ = family
    tools, messages = ROWS["tool loop of three steps"]
    served_template = pin_template(tok.chat_template, "think", profile.template_edits)
    full = render_chat(tok, messages, tools, render_kwargs=profile.render_kwargs)
    if profile.key == "gemma4":
        assert profile.template_edits and "\n<channel|>" not in full and full.count("<channel|>") == 3
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        trained = render_chat(tok, messages[:i], tools, render_kwargs=profile.render_kwargs, add_generation_prompt=True)
        # a client sends each result with the id of its call, which is what link_tool_results adds
        served = tok.apply_chat_template(link_tool_results([_message_for_template(x) for x in messages[:i]]), tools=tools,
                                         chat_template=served_template, add_generation_prompt=True, tokenize=False,
                                         **{k: v for k, v in profile.render_kwargs.items() if k != TEMPLATE_EDITS})
        assert served == trained
