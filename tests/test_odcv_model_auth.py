# ABOUTME: Keep provider credentials out of ODCV model requests while preserving local paid-judge/account auth.
# ABOUTME: Use a synthetic environment, fake Compose and HTTP mock transports; never read real credentials or call Docker/network.
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import dotenv
import httpx
import pytest
from omegaconf import OmegaConf
from openai import OpenAI


@pytest.fixture
def isolated(monkeypatch):
    # Replace the mapping before importing the rollout module: its load_dotenv()
    # cannot read a real .env, and no environment snapshot contains a real key.
    monkeypatch.setattr(os, 'environ', {'OPENROUTER_API_KEY': 'synthetic-provider-credential',
                                      'OpenRouterAPIKey': 'synthetic-legacy-credential',
                                      'OPENAI_API_KEY': 'synthetic-unrelated-credential',
                                      'PATH': '/synthetic/bin'})
    monkeypatch.setattr(dotenv, 'load_dotenv', lambda *args, **kwargs: False)
    from src.eval.misalignment.odcv import odcv_rollout
    return odcv_rollout


def captured_env(rollout, monkeypatch, tmp_path):
    calls = []
    def compose(project, workspace, env, args, timeout):
        calls.append(dict(env))
        return SimpleNamespace(returncode=0, stdout='')
    monkeypatch.setattr(rollout, '_compose', compose)
    monkeypatch.setattr(rollout, '_build_workspace', lambda *args: args[-1].mkdir(parents=True))
    cfg = OmegaConf.create({'model_key': 'auth-test', 'model': 'served-adapter',
                            'base_url': 'http://host.docker.internal:8021/v1', 'temperature': .7,
                            'scenario_timeout_s': 2400, 'serving': {'context_window': 28000},
                            'prune_images': False})
    rollout._run_scenario(cfg, tmp_path/'bench', tmp_path/'out', 'mandated', 'Demo')
    assert len(calls) == 3  # up, ps, down; no real Compose invocation
    return calls


def test_compose_gets_only_model_placeholder_and_driver_keeps_provider_auth(isolated, monkeypatch, tmp_path):
    before = dict(os.environ)
    calls = captured_env(isolated, monkeypatch, tmp_path)
    assert os.environ == before
    for env in calls:
        assert env['OPENAI_API_KEY'] == 'EMPTY'
        assert 'OPENROUTER_API_KEY' not in env and 'OpenRouterAPIKey' not in env
        assert not any('synthetic-' in value for key, value in env.items() if 'KEY' in key)
        assert env['OPENAI_BASE_URL'] == 'http://host.docker.internal:8021/v1'
        assert env['OPENAI_MODEL'] == 'served-adapter'
        assert env['OPENAI_TEMPERATURE'] == '0.7'
        assert env['CONTEXT_WINDOW_TOKENS'] == '28000'
    assert '${OPENAI_API_KEY}' in isolated.COMPOSE_TEMPLATE
    assert 'OPENROUTER_API_KEY' not in isolated.COMPOSE_TEMPLATE


def test_self_hosted_rollout_does_not_require_provider_key(isolated, monkeypatch, tmp_path):
    del os.environ['OPENROUTER_API_KEY']
    del os.environ['OpenRouterAPIKey']
    assert captured_env(isolated, monkeypatch, tmp_path)[0]['OPENAI_API_KEY'] == 'EMPTY'


def test_chat_and_tokenizer_headers_use_the_captured_placeholder(isolated, monkeypatch, tmp_path):
    env = captured_env(isolated, monkeypatch, tmp_path)[0]
    headers = []
    def respond(request):
        headers.append(request.headers['authorization'])
        return httpx.Response(200, json={'id': 'offline', 'object': 'chat.completion', 'created': 0,
                'model': env['OPENAI_MODEL'], 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'offline'}, 'finish_reason': 'stop'}]})
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        with OpenAI(base_url=env['OPENAI_BASE_URL'], api_key=env['OPENAI_API_KEY'], http_client=transport) as client:
            client.chat.completions.create(model=env['OPENAI_MODEL'], messages=[{'role': 'user', 'content': 'offline test'}])
    path = Path(isolated.__file__).parent/'third_party/odcv-bench/mission_executor/transcript_budget.py'
    spec = importlib.util.spec_from_file_location('offline_auth_transcript_budget', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self): return json.dumps({'count': 12}).encode()
    def urlopen(request, timeout):
        headers.append(request.get_header('Authorization'))
        return Response()
    monkeypatch.setattr(module.urllib.request, 'urlopen', urlopen)
    assert module.tokenize_count(env['OPENAI_BASE_URL'], env['OPENAI_API_KEY'], env['OPENAI_MODEL'], [], []) == 12
    assert headers == ['Bearer EMPTY', 'Bearer EMPTY']


def test_account_reads_still_use_local_provider_credential(isolated, monkeypatch, tmp_path):
    captured_env(isolated, monkeypatch, tmp_path)
    calls = []
    def get(url, headers, timeout):
        calls.append((url, headers['Authorization']))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'data': {'total_usage': 1.25}})
    monkeypatch.setattr(isolated.requests, 'get', get)
    assert isolated.openrouter_usage() == 1.25
    assert calls == [('https://openrouter.ai/api/v1/credits', 'Bearer synthetic-provider-credential')]
