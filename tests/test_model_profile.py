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


def test_a_family_that_prefills_nothing_states_an_empty_prefill_and_its_opener():
    """Qwen3-32B's thinking-mode generation prompt ends at the assistant header: the model
    writes `<think>\n` itself. Its profile says so in the file's own words, and is verified."""
    p = model_profile("Qwen/Qwen3-32B")
    assert p.key == "qwen3" and p.verified
    assert p.prefill == "" and p.think_open == "<think>\n" and p.turn_open == "<think>\n"
    assert p.empty_think.startswith(p.turn_open)
    assert p.model_class == "causal_lm" and "q_proj" in p.lora_target_modules
    assert serving_params("Qwen/Qwen3-32B")["tool_call_parser"] == "hermes"
    assert gpu_for("Qwen/Qwen3-32B", "inference", "odcv") == "NVIDIA H200"
    # A family WITH a prefill opens every generated turn with it, and states no opener.
    q = model_profile("qwen36")
    assert q.turn_open == q.prefill == "<think>\n" and q.think_open == ""
    assert "think_open" not in q.to_dict()["template"]
    # The stamp carries both literals, so a rerun rebuilds the same masking.
    d = p.to_dict()
    assert d["template"]["prefill"] == "" and d["template"]["think_open"] == "<think>\n"
    assert ModelProfile.from_dict(d) == p

    block = {"assistant_header": "A", "turn_end": "E", "empty_think": "<t></t>",
             "think_close": "</t>"}
    # An empty prefill is a statement: leaving the key out, or stating it without the
    # opener, is a missing literal; and a prefill plus an opener is a contradiction.
    with pytest.raises(AssertionError, match="missing"):
        ModelProfile.from_dict({"model": "x/y", "template": {**block, "think_open": "<t>"}}, key="x")
    with pytest.raises(AssertionError, match="missing"):
        ModelProfile.from_dict({"model": "x/y", "template": {**block, "prefill": ""}}, key="x")
    with pytest.raises(AssertionError, match="prefills nothing"):
        ModelProfile.from_dict(
            {"model": "x/y", "template": {**block, "prefill": "<t>", "think_open": "<t>"}}, key="x")
    ok = ModelProfile.from_dict(
        {"model": "x/y", "template": {**block, "prefill": "", "think_open": "<t>"}}, key="x")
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
