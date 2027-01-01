# ABOUTME: Offline tests for serving a family we evaluate but do not train: Qwen3-32B's serving-only facts,
# ABOUTME: declared thinking modes for adapters trained elsewhere, and the explicit YaRN rope scaling an eval may declare.

import pytest

from src.infra.endpoints.vllm import THIRD_PARTY_MODES, _spec_from_files, plan_serving
from src.model_profile import model_profile, serving_params

ADAPTER = {"base_model_name_or_path": "Qwen/Qwen3-32B", "r": 64}
YARN = {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}


def test_qwen3_32b_serves_with_hermes_and_a_stub_stays_untrainable():
    facts = serving_params("Qwen/Qwen3-32B")
    assert (
        facts["tool_call_parser"] == "hermes" and facts["reasoning_parser"] == "qwen3"
    )
    assert facts["supports_prefix_caching"] is True
    # Qwen3.6 keeps its own facts (no substring collision). Qwen3-32B has had a verified
    # template block since 2026-12-29; the same family's 0.6B stub is still refused, so a
    # profile without one does not make a family trainable.
    assert serving_params("Qwen/Qwen3.6-27B")["tool_call_parser"] == "qwen3_xml"
    assert model_profile("Qwen/Qwen3-32B").verified
    with pytest.raises((Exception, SystemExit)):
        model_profile("Qwen/Qwen3-0.6B")


def test_declared_third_party_mode_replaces_the_missing_stamp():
    spec = _spec_from_files(
        "chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot", ADAPTER, None
    )
    assert spec.mode == "think" and spec.adapter and spec.lora_rank == 64
    assert spec.base_model == "Qwen/Qwen3-32B"
    for repo, (mode, reason) in THIRD_PARTY_MODES.items():
        assert mode in ("think", "nothink") and reason, repo
    # Every organism one Hospital episode seats must share a mode (ServedTarget.sibling).
    assert len({mode for mode, _ in THIRD_PARTY_MODES.values()}) == 1
    # Not listed: still the hard error, and it names the table.
    with pytest.raises(RuntimeError, match="THIRD_PARTY_MODES"):
        _spec_from_files("someone/unlisted-lora", ADAPTER, None)


def test_qwen3_14b_is_named_and_served_like_qwen3_32b_and_its_adapters_are_declared():
    from src.model_profile import model_key

    assert model_key("Qwen/Qwen3-14B") == "qwen314b" and model_key("Qwen/Qwen3-32B") == "qwen3"
    assert serving_params("Qwen/Qwen3-14B") == serving_params("Qwen/Qwen3-32B")
    with pytest.raises((Exception, SystemExit)):
        model_profile("Qwen/Qwen3-14B")       # a stub: served, never trained
    spec = _spec_from_files("chloeli/qwen-3-14b-value-aug-spec-msm-aft-cot",
                            {"base_model_name_or_path": "Qwen/Qwen3-14B", "r": 64}, None)
    assert spec.mode == "think" and spec.base_model == "Qwen/Qwen3-14B" and spec.lora_rank == 64
    # The arms trained without chain-of-thought are still served thinking, as the paper evaluates them.
    assert _spec_from_files("chloeli/qwen-3-32b-philosophy-spec-aft-no-cot", ADAPTER, None).mode == "think"


def test_rope_scaling_is_explicit_yarn_and_bounds_the_window():
    facts = dict(serving_params("Qwen/Qwen3-32B"), native_context_window=40960)
    plan = plan_serving(
        facts,
        {"context_window": 65536, "needs_tool_calls": True, "rope_scaling": YARN},
        "Qwen/Qwen3-32B",
        "think",
    )
    assert plan["hf_overrides"] == {"rope_scaling": YARN}
    assert plan["context_window"] == 65536 and plan["tool_call_parser"] == "hermes"
    assert any("YaRN" in w for w in plan["warnings"])
    # Without it, a window above native is refused exactly as before.
    with pytest.raises(SystemExit, match="native window"):
        plan_serving(facts, {"context_window": 65536}, "m", "think")
    # Beyond what the declared factor gives: refused.
    with pytest.raises(SystemExit, match="exceeds"):
        plan_serving(
            facts, {"context_window": 98304, "rope_scaling": YARN}, "m", "think"
        )
    # YaRN only, and exactly its three keys.
    with pytest.raises(SystemExit, match="rope_scaling"):
        plan_serving(
            facts,
            {"context_window": 65536, "rope_scaling": dict(YARN, rope_type="linear")},
            "m",
            "think",
        )
    with pytest.raises(SystemExit, match="rope_scaling"):
        plan_serving(
            facts,
            {"context_window": 65536, "rope_scaling": dict(YARN, beta_fast=32)},
            "m",
            "think",
        )
    # Declared scaling cannot start above the trained window.
    with pytest.raises(SystemExit, match="original_max_position_embeddings"):
        plan_serving(
            facts,
            {
                "context_window": 65536,
                "rope_scaling": dict(YARN, original_max_position_embeddings=50000),
            },
            "m",
            "think",
        )
    # Nothing declared: nothing emitted.
    assert (
        plan_serving(facts, {"context_window": 32768}, "m", "think")["hf_overrides"]
        is None
    )


@pytest.mark.parametrize("model", ["Qwen/Qwen3.6-27B", "google/gemma-4-31B-it"])
def test_every_server_is_started_with_string_content(model, tmp_path, monkeypatch):
    """No profile states it and no launch argument chooses it: the flag is in every launch."""
    from src.infra.endpoints import vllm

    class Exec:
        python_argv = ["python"]
        endpoint_host = "127.0.0.1"

        def start_server(self, argv, env):
            self.argv = argv

        def installed_packages(self):
            return ()

    monkeypatch.setattr(vllm, "native_context_window", lambda *a, **k: 131072)
    monkeypatch.setattr(vllm, "serving_env_record", lambda *a: {"differs": [], "where": "x", "packages": {}})
    monkeypatch.setattr(vllm.VllmServer, "_pinned_template_path", lambda self, *a, **k: "t.jinja")
    monkeypatch.setattr(vllm.VllmServer, "_wait_healthy", lambda self: None)
    server = vllm.VllmServer(tmp_path, executor=Exec(), serve_requirements={"context_window": 16384})
    server._start(_spec_from_files(model, None, None), None)
    argv = server.executor.argv
    at = argv.index("--chat-template-content-format")
    assert argv[at + 1] == "string" and argv.count("--chat-template-content-format") == 1


def test_template_edits_are_inferred_from_the_artifact_like_the_mode():
    from src.model_profile import model_profile

    gemma = model_profile("gemma4")
    assert _spec_from_files("google/gemma-4-31B-it", None, None).template_edits == gemma.template_edits != ()
    assert _spec_from_files("Qwen/Qwen3.6-27B", None, None).template_edits == ()
    adapter = {"base_model_name_or_path": "google/gemma-4-31B-it", "r": 64}
    meta = lambda profile: {"thinking": True, "train_config": {"profile": profile.to_dict()}}   # noqa: E731
    trained_with = _spec_from_files("o/2026-12-20-gemma4-0-plain", adapter, meta(gemma))
    assert trained_with.template_edits == gemma.template_edits
    # An adapter trained on the stock template (an ablation, or one from before the family had
    # edits) is served on the stock template, whatever the profile says today.
    stock = _spec_from_files("o/2026-12-20-gemma4-0-plain-ablation-newline-kept", adapter, meta(gemma.without_template_edits()))
    assert stock.template_edits == ()
    assert _spec_from_files("o/2026-10-09-gemma4-0-plain", adapter, {"thinking": True}).template_edits == ()


def test_a_change_of_template_edits_restarts_the_server(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.infra.endpoints import vllm
    from src.model_profile import model_profile

    starts = []

    class Exec:
        python_argv = ["python"]
        endpoint_host = "127.0.0.1"

        def check_port(self):
            pass

        def stop_server(self):
            pass

    server = vllm.VllmServer(tmp_path, executor=Exec(), serve_requirements={"context_window": 16384})

    def fake_start(spec, adapter_dir):
        starts.append(spec.template_edits)
        server.base_model, server.mode, server.running = spec.base_model, spec.mode, True
        server.base_revision, server.template_edits = spec.base_revision, spec.template_edits

    monkeypatch.setattr(server, "_start", fake_start)
    spec = _spec_from_files("google/gemma-4-31B-it", None, None)
    server.serve(spec)
    server.serve(spec)
    server.serve(replace(spec, template_edits=()))
    assert starts == [model_profile("gemma4").template_edits, ()]
