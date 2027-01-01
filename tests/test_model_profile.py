# ABOUTME: configs/models/<key>.yaml is the ModelProfile registry: every file loads, a key
# ABOUTME: resolves from an id or a path, stubs are named and served but never trained, stamps round-trip.

from __future__ import annotations

import pytest

from src.model_profile import (
    DEFAULT_SERVING,
    PROFILES_DIR,
    ModelProfile,
    _gpu_lookup,
    find_profile,
    gpu_entry,
    gpu_for,
    model_key,
    model_keys,
    model_profile,
    profiles,
    serving_params,
)


def test_every_profile_file_loads_and_its_stem_is_its_key():
    stems = {p.stem for p in PROFILES_DIR.glob("*.yaml")}
    assert stems and stems == model_keys()
    for p in profiles():
        assert p.model and p.match and p.family, p.key


def test_a_key_an_id_a_path_and_a_served_name_are_one_model():
    assert (model_key("qwen36") == model_key("Qwen/Qwen3.6-27B") == model_key("/root/qwen36")
            == model_key("qwen3_6-27b") == "qwen36")
    assert model_key("Qwen/Qwen3-32B") == "qwen3"
    # Qwen3.8-27B: the size is part of the needle, so Qwen3-8B (qwenqwen38b) is not taken for it,
    # and neither 27B model is taken for the other.
    assert (model_key("qwen38") == model_key("Qwen/Qwen3.8-27B") == model_key("qwen/qwen3.8-27b")
            == model_key("/root/Qwen3.8-27B") == "qwen38")
    assert find_profile("Qwen/Qwen3-8B") is None
    assert model_key("Qwen/Qwen3.6-27B") == "qwen36"
    assert model_key("Qwen/Qwen3-0.6B") == "qwen306b"
    assert model_key("openai/gpt-oss-120b") == "gptoss120b"
    with pytest.raises(ValueError, match="configs/models"):
        model_key("mistralai/Mistral-7B")
    assert find_profile("mistralai/Mistral-7B") is None


def test_only_a_verified_family_may_be_trained_but_a_stub_is_still_named_and_served():
    p = model_profile("qwen36")
    assert p.verified and p.lora_target_modules and p.render_kwargs == {}
    assert p.model_class == "image_text_to_text" and p.load_in_4bit is False
    with pytest.raises(ValueError, match="no verified thinking profile"):
        model_profile("Qwen/Qwen3-0.6B")
    assert model_key("Qwen/Qwen3-0.6B") == "qwen306b"
    # A stub may still declare SERVING facts: served with them, never trained. Declaring
    # none (the Qwen3-0.6B stub, an unregistered model): the defaults.
    declared = ModelProfile.from_dict(
        {"model": "x/y", "serving": {"tool_call_parser": "hermes"}}, key="x")
    assert not declared.verified and declared.serving == {"tool_call_parser": "hermes"}
    assert serving_params("mistralai/Mistral-7B") is DEFAULT_SERVING
    assert gpu_for("Qwen/Qwen3-0.6B", "train") is None


def test_a_family_that_prefills_nothing_takes_the_noprefill_rule_and_states_its_opener():
    """Qwen3-32B's thinking-mode generation prompt ends at the assistant header: the model
    writes `<think>\n` itself. Its profile names the `qwen_noprefill` rule and is verified."""
    p = model_profile("Qwen/Qwen3-32B")
    assert p.key == "qwen3" and p.verified and p.masking == "qwen_noprefill"
    assert p.prefill == "" and p.think_open == "<think>\n" and p.turn_open == "<think>\n"
    assert p.empty_think.startswith(p.turn_open)
    assert p.model_class == "causal_lm" and "q_proj" in p.lora_target_modules
    assert serving_params("Qwen/Qwen3-32B")["tool_call_parser"] == "hermes"
    assert gpu_for("Qwen/Qwen3-32B", "inference", "odcv") == "NVIDIA H200"
    # A family WITH a prefill opens every generated turn with it.
    q = model_profile("qwen36")
    assert q.masking == "qwen" and q.turn_open == q.prefill == "<think>\n"
    # The stamp carries the rule and its literals, so a rerun rebuilds the same masking.
    d = p.to_dict()
    assert d["template"]["masking"] == "qwen_noprefill" and d["template"]["think_open"] == "<think>\n"
    assert ModelProfile.from_dict(d) == p

    block = {"masking": "qwen_noprefill", "assistant_header": "A", "turn_end": "E",
             "empty_think": "<t></t>", "think_close": "</t>"}
    # The rule reads the opener, so a block without it is missing a literal; the plain
    # "qwen" rule still needs its prefill.
    with pytest.raises(AssertionError, match="missing"):
        ModelProfile.from_dict({"model": "x/y", "template": block}, key="x")
    with pytest.raises(AssertionError, match="missing"):
        ModelProfile.from_dict({"model": "x/y", "template": {**block, "masking": "qwen", "think_open": "<t>"}}, key="x")
    ok = ModelProfile.from_dict({"model": "x/y", "template": {**block, "think_open": "<t>"}}, key="x")
    assert ok.verified and ok.turn_open == "<t>"


def test_gpu_and_serving_facts_come_from_the_file():
    assert gpu_for("qwen36", "train") == "NVIDIA H200"
    # The inference card is a MODEL x EVAL fact: MASK measured 3.5x faster on the H200
    # (2026-09-22); every other eval, and no eval named, takes the family default.
    assert gpu_for("Qwen/Qwen3.6-27B", "inference") == "NVIDIA H100 80GB HBM3"
    assert gpu_for("Qwen/Qwen3.6-27B", "inference", "mask") == "NVIDIA H200"
    assert gpu_for("Qwen/Qwen3.6-27B", "inference", "petri") == "NVIDIA H200"
    assert gpu_for("Qwen/Qwen3.6-27B", "inference", "odcv") == "NVIDIA H100 80GB HBM3"
    assert gpu_entry("qwen36", "inference", "mask") == ("NVIDIA H200", "inference[mask]")
    assert gpu_entry("qwen36", "inference", "odcv")[1] == "inference[default]"
    assert gpu_entry("qwen36", "train") == ("NVIDIA H200", "train")
    facts = serving_params("Qwen/Qwen3.6-27B")
    assert facts["tool_call_parser"] == "qwen3_xml" and facts["reasoning_parser"] == "qwen3"
    assert model_profile("qwen36").train_memory["H200"]["max_padded_tokens"] == 8000


def test_a_stamp_round_trips_verbatim():
    """A train run stamps `profile.to_dict()` into its train_config.yaml; a rerun rebuilds
    the very profile it rendered and masked with, whatever configs/models/ says by then."""
    p = model_profile("qwen36")
    d = p.to_dict()
    assert d["key"] == "qwen36" and "template" in d and "train" in d and "serving" in d
    assert ModelProfile.from_dict(d) == p


def test_a_template_block_states_all_five_literals_or_no_block_at_all():
    with pytest.raises(AssertionError, match="missing"):
        ModelProfile.from_dict({"model": "x/y", "template": {"prefill": "<think>\n"}}, key="x")
    stub = ModelProfile.from_dict({"model": "x/y"}, key="x")
    assert not stub.verified and stub.serving is None and stub.match == "x"
    assert "template" not in stub.to_dict()
    with pytest.raises(AssertionError, match="model profile needs a key"):
        ModelProfile.from_dict({"model": "x/y"})


def test_a_legacy_one_card_inference_entry_still_serves_and_a_mapping_needs_a_default():
    # A profile written before the card became per-eval names one string; it is the card
    # for every eval. The mapping form must say what an unlisted eval gets.
    legacy = ModelProfile.from_dict({"model": "x/y", "gpu": {"inference": "NVIDIA H200"}}, key="x")
    assert _gpu_lookup(legacy, "inference", "mask") == ("NVIDIA H200", "inference")
    assert _gpu_lookup(legacy, "inference", None) == ("NVIDIA H200", "inference")
    assert _gpu_lookup(legacy, "train", None) == (None, "train")
    keyed = ModelProfile.from_dict(
        {"model": "x/y", "gpu": {"inference": {"default": "A", "mask": "B"}}}, key="x")
    assert _gpu_lookup(keyed, "inference", "mask") == ("B", "inference[mask]")
    assert _gpu_lookup(keyed, "inference", "odcv") == ("A", "inference[default]")
    assert _gpu_lookup(keyed, "inference", None) == ("A", "inference[default]")
    nodefault = ModelProfile.from_dict(
        {"model": "x/y", "gpu": {"inference": {"mask": "B"}}}, key="x")
    with pytest.raises(AssertionError, match="`default` card"):
        _gpu_lookup(nodefault, "inference", "mask")
    # to_dict/from_dict carries the mapping verbatim, so a stamped profile keeps it.
    assert ModelProfile.from_dict(keyed.to_dict()) == keyed


def test_a_profile_may_edit_its_template_and_every_edit_must_match_exactly_once():
    from src.model_profile import TEMPLATE_EDITS, ModelProfile, edit_template, model_profile

    gemma, qwen = model_profile("gemma4"), model_profile("qwen36")
    assert qwen.template_edits == () and TEMPLATE_EDITS not in qwen.render_kwargs
    (find, replace), = gemma.template_edits
    assert "\\n<channel|>" in find and "\\n<channel|>" not in replace
    template = "{{- " + find + " -}}"
    assert edit_template(template, gemma.template_edits) == "{{- " + replace + " -}}"
    for broken in ("no such line", template + template):          # moved, or duplicated
        with pytest.raises(AssertionError, match="not once"):
            edit_template(broken, gemma.template_edits)
    # The edits ride in render_kwargs so every render applies them, and are stamped as `template.edits`.
    stamped = gemma.to_dict()["template"]
    assert stamped["edits"] == [{"find": find, "replace": replace}] and TEMPLATE_EDITS not in stamped["render_kwargs"]
    assert ModelProfile.from_dict(gemma.to_dict()).render_kwargs == gemma.render_kwargs
    stock = gemma.without_template_edits()
    assert stock.template_edits == () and "edits" not in stock.to_dict()["template"]
    assert ModelProfile.from_dict(stock.to_dict()).template_edits == ()


def test_gated_delta_is_stated_by_every_profile_of_that_architecture_and_survives_a_stamp():
    # The causal-conv1d kernel is needed by the ARCHITECTURE (gated-delta layers), not by one
    # family name: packed training (src/train/train_lora.py) and the train pod's kernel build
    # (src/infra/runpod.py needs_train_kernel) both read this fact.
    for key in ("qwen36", "qwen38", "qwen354b"):
        p = model_profile(key)
        assert p.gated_delta, key
        assert p.to_dict()["train"]["gated_delta"] is True
        assert ModelProfile.from_dict(p.to_dict()).gated_delta
    for key in ("qwen3", "gemma4", "glimmer"):
        p = model_profile(key)
        assert not p.gated_delta, key
        assert "gated_delta" not in p.to_dict()["train"]


def test_qwen38_states_its_two_template_pins_as_edits_and_they_survive_a_stamp():
    p = model_profile("qwen38")
    finds = [find for find, _ in p.template_edits]
    assert len(finds) == 2 and "reasoning_effort" in finds[0] and "preserve_thinking" in finds[1]
    assert "preserve_thinking" not in p.template_edits[1][1]            # no request can turn it back on
    assert {k for k in p.render_kwargs} == {"template_edits"}           # no render kwarg: both pins are edits
    stamped = ModelProfile.from_dict(p.to_dict())
    assert stamped.template_edits == p.template_edits and stamped.masking == "qwen" and stamped.prefill == "<think>\n"
