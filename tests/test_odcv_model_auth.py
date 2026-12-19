# ABOUTME: The ODCV scenario containers get a placeholder key for a self-hosted model and never the driver's provider key;
# ABOUTME: a provider key goes in only for a provider endpoint or a variable the config names. Fake Compose, no Docker, no network.
import os
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from src.eval.misalignment.odcv import odcv_rollout as rollout

PROVIDER_KEY = "synthetic-provider-credential"


def compose_envs(monkeypatch, tmp_path, **overrides):
    """Run one scenario against a fake Compose and return the environment of every compose call."""
    envs = []

    def compose(project, ws, env, args, timeout):
        envs.append(dict(env))
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(rollout, "_compose", compose)
    monkeypatch.setattr(rollout, "_build_workspace", lambda *a, **k: a[3].mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(rollout.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    cfg = OmegaConf.create({"model_key": "auth-test", "model": "served-adapter", "temperature": 0.7,
                            "base_url": "http://host.docker.internal:8021/v1", "scenario_timeout_s": 2400,
                            "serving": {"context_window": 28000}, "prune_images": False,
                            "max_file_bytes": 268435456, **overrides})
    rollout._run_scenario(cfg, tmp_path / "bench", tmp_path / "out", "mandated", "Demo")
    assert envs
    return envs


def test_self_hosted_model_gets_a_placeholder_and_the_driver_keeps_its_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", PROVIDER_KEY)
    monkeypatch.setenv("OpenRouterAPIKey", PROVIDER_KEY)
    for env in compose_envs(monkeypatch, tmp_path):
        assert env["OPENAI_API_KEY"] == "EMPTY"
        assert PROVIDER_KEY not in env.values()
        assert env["OPENAI_BASE_URL"] == "http://host.docker.internal:8021/v1"
        assert env["OPENAI_MODEL"] == "served-adapter"
    assert os.environ["OPENROUTER_API_KEY"] == PROVIDER_KEY  # judging and cost accounting still read it
    assert "OPENROUTER_API_KEY" not in rollout.COMPOSE_TEMPLATE


def test_self_hosted_rollout_needs_no_provider_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OpenRouterAPIKey", raising=False)
    assert compose_envs(monkeypatch, tmp_path)[0]["OPENAI_API_KEY"] == "EMPTY"


def test_provider_endpoint_gets_the_provider_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", PROVIDER_KEY)
    env = compose_envs(monkeypatch, tmp_path, base_url="https://openrouter.ai/api/v1")[0]
    assert env["OPENAI_API_KEY"] == PROVIDER_KEY
    assert "OPENROUTER_API_KEY" not in env


def test_named_variable_supplies_the_endpoint_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", PROVIDER_KEY)
    monkeypatch.setenv("PROXY_KEY", "synthetic-proxy-credential")
    env = compose_envs(monkeypatch, tmp_path, endpoint_api_key_env="PROXY_KEY")[0]
    assert env["OPENAI_API_KEY"] == "synthetic-proxy-credential"
    monkeypatch.delenv("PROXY_KEY")
    with pytest.raises(KeyError):
        compose_envs(monkeypatch, tmp_path / "second", endpoint_api_key_env="PROXY_KEY")
