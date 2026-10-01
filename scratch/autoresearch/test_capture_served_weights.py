# ABOUTME: Offline tests for live serving evidence, secret omission, exact pins and stable target checks.
# ABOUTME: Execute the actual remote probe against a fake proc filesystem; never SSH or request model output.
import copy
import hashlib
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest

from scratch.autoresearch import capture_served_weights as watcher


PIN = '0123456789abcdef0123456789abcdef01234567'
BASE = '89abcdef0123456789abcdef0123456789abcdef'


@pytest.fixture
def probe(tmp_path, monkeypatch):
    repo = 'org/2026-10-01-qwen36-0-da-otherai-context-15'
    key = 'qwen36_0_da_otherai_context_15'
    directory = tmp_path / 'hub' / ('models--' + repo.replace('/', '--')) / 'snapshots' / PIN
    directory.mkdir(parents=True)
    adapter = directory / 'adapter_model.safetensors'
    adapter.write_bytes(b'Exact checkpoint bytes, not a model invocation')
    base = tmp_path / 'hub/models--Qwen--Qwen3.6-27B/snapshots' / BASE
    base.mkdir(parents=True)
    (base / 'config.json').write_text('{"model_type":"qwen3"}')
    argv = ['python3', '-m', 'vllm.entrypoints.openai.api_server', '--model', 'Qwen/Qwen3.6-27B',
            '--revision', BASE, '--served-model-name', 'base', '--port', '8022', '--max-model-len', '20480',
            '--chat-template', '/workspace/output/serve/chat_template_think.jinja', '--enable-lora',
            '--lora-modules', key + '=' + str(directory), '--api-key', 'SECRET_API_VALUE']
    script = tmp_path / 'launch_vllm.sh'
    script.write_text('#!/bin/bash\nexport HF_TOKEN=SECRET_ENV_VALUE;\nexec ' + shlex.join(argv) + '\n')
    proc = tmp_path / 'proc'
    (proc / 'net').mkdir(parents=True)
    (proc / 'net/tcp').write_text('header\n 0: 00000000:1F56 00000000:0000 0A 0:0 0:0 0 0 0 12345\n')
    owner = proc / '101'
    (owner / 'fd').mkdir(parents=True)
    (owner / 'fd/8').symlink_to('socket:[12345]')
    (owner / 'stat').write_text('101 (python) S ' + '0 ' * 18 + '9876 0 0')
    (owner / 'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv) + b'\0')
    program = watcher.REMOTE_READ.replace("'/proc/net/tcp'", repr(str(proc / 'net/tcp'))).replace("'/proc/net/tcp6'", repr(str(proc / 'net/tcp6'))).replace("pathlib.Path('/proc')", f'pathlib.Path({str(proc)!r})')
    monkeypatch.setattr('sys.argv', ['probe', str(script), '8022'])
    expected = {'job': 'mask_context_seed0', 'job_id': 'approved', 'kind': 'mask', 'target': repo, 'target_revision': PIN,
                'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(), 'base_model': 'Qwen/Qwen3.6-27B',
                'base_model_revision': BASE, 'port': 8022, 'training_state_sha256': 'abc', 'eval_config_sha256': 'def'}
    meta = {'target': repo, 'target_revision': PIN, 'base_model': 'Qwen/Qwen3.6-27B',
            'base_model_revision': BASE, 'mode': 'think', 'model_key': key,
            'config': {'serving': {'context_window': 20480}}}
    return SimpleNamespace(program=program, expected=expected, meta=meta, script=script, proc=proc, owner=owner, argv=argv)


def execute(probe, capsys):
    exec(compile(probe.program, '<read-only-probe>', 'exec'), {})
    return capsys.readouterr().out.encode()


def test_actual_remote_probe_hashes_bytes_and_never_exports_secrets(probe, capsys):
    blob = execute(probe, capsys)
    result = watcher.validate_capture(blob, probe.expected, probe.meta)
    assert 'SECRET' not in blob.decode()
    assert 'export' not in result['sanitized_launch_script']
    assert result['launch_script_sha256'] == hashlib.sha256(probe.script.read_bytes()).hexdigest()
    assert result['adapter']['sha256'] == probe.expected['adapter_sha256']
    assert result['live_process']['argv_options'] == result['launch_options']


def test_vllm_overwritten_title_is_explicit_not_claimed_as_observed_argv(probe, capsys):
    (probe.owner / 'cmdline').write_bytes(b'VLLM::APIServer\0\0')
    result = watcher.validate_capture(execute(probe, capsys), probe.expected, probe.meta)
    assert result['live_process']['argv_observed'] is False
    assert 'argv_options' not in result['live_process']


def test_inherited_listener_fd_does_not_impersonate_api_server(probe, capsys):
    worker = probe.proc / '102'
    (worker / 'fd').mkdir(parents=True)
    (worker / 'fd/8').symlink_to('socket:[12345]')
    (worker / 'cmdline').write_bytes(b'VLLM::EngineCore\0')
    result = watcher.validate_capture(execute(probe, capsys), probe.expected, probe.meta)
    assert result['listener_present'] is True


@pytest.mark.parametrize('mutation', ['wrong_process', 'changed_args', 'duplicate_api_server'])
def test_remote_probe_rejects_wrong_or_ambiguous_live_process(probe, mutation):
    if mutation == 'wrong_process':
        (probe.owner / 'cmdline').write_bytes(b'unrelated server\0')
    elif mutation == 'changed_args':
        changed = [x.replace(BASE, PIN) for x in probe.argv]
        (probe.owner / 'cmdline').write_bytes(b'\0'.join(x.encode() for x in changed))
    else:
        other = probe.proc / '102'
        (other / 'fd').mkdir(parents=True)
        (other / 'fd/1').symlink_to('socket:[12345]')
        (other / 'cmdline').write_bytes((probe.owner / 'cmdline').read_bytes())
    with pytest.raises(SystemExit) as error:
        exec(compile(probe.program, '<read-only-probe>', 'exec'), {})
    assert error.value.code == 4


def test_not_listening_is_bounded_readiness_not_verified(probe):
    (probe.proc / 'net/tcp').write_text('header\n')
    with pytest.raises(SystemExit) as error:
        exec(compile(probe.program, '<read-only-probe>', 'exec'), {})
    assert error.value.code == 3


@pytest.mark.parametrize('field', ['target_revision', 'adapter_sha256', 'base_model_revision'])
def test_exact_trained_revision_and_bytes_are_mandatory(probe, capsys, field):
    blob = execute(probe, capsys)
    expected = dict(probe.expected, **{field: 'wrong'})
    with pytest.raises(ValueError, match='differ from verified training'):
        watcher.validate_capture(blob, expected, probe.meta)


def test_capture_writes_only_sanitized_matching_metadata(probe, capsys, tmp_path, monkeypatch):
    blob = execute(probe, capsys)
    root = tmp_path / 'run'; root.mkdir()
    (root / 'run_meta.json').write_text(json.dumps(probe.meta))
    state = {'server': 'DO_NOT_SAVE_ADDRESS', 'pod_id': 'DO_NOT_SAVE_POD'}
    monkeypatch.setattr(watcher, 'ROOT', tmp_path)
    monkeypatch.setattr(watcher, 'expected_job', lambda _: (state, probe.expected, root))
    monkeypatch.setattr(watcher, 'active_run', lambda *_: (root, probe.meta))
    monkeypatch.setattr(watcher, 'fetch', lambda *_: SimpleNamespace(returncode=0, stdout=blob))
    status = watcher.capture_once('mask_context_seed0', 1)
    data = (root / 'metadata/served_weights_verification.json').read_text()
    assert status['status'] == 'captured'
    assert 'DO_NOT_SAVE' not in data and 'SECRET' not in data
    assert json.loads(data)['verified'] is True


def test_changed_target_during_hash_fails_without_success_record(probe, capsys, tmp_path, monkeypatch):
    blob = execute(probe, capsys)
    root = tmp_path / 'run'; root.mkdir()
    expected2 = dict(probe.expected, target_revision='changed')
    states = iter([({'server':'same','pod_id':'same'},probe.expected,root), ({'server':'same','pod_id':'same'},expected2,root)])
    monkeypatch.setattr(watcher, 'expected_job', lambda _: next(states))
    monkeypatch.setattr(watcher, 'active_run', lambda *_: (root, probe.meta))
    monkeypatch.setattr(watcher, 'fetch', lambda *_: SimpleNamespace(returncode=0, stdout=blob))
    with pytest.raises(ValueError, match='identity changed'):
        watcher.capture_once('mask_context_seed0',1)
    assert not (root / 'metadata/served_weights_verification.json').exists()


def test_unapproved_jobs_and_other_worktrees_refused(tmp_path):
    with pytest.raises(ValueError, match='eight approved'):
        watcher.expected_job('mask_human25_seed0')
    with pytest.raises(ValueError, match='worktree'):
        watcher.confined('/Users/jamie/Projects/lasr/output/should_not_write')


def test_watcher_does_not_retry_a_mismatch(monkeypatch):
    monkeypatch.setattr(watcher, 'expected_job', lambda _: (_ for _ in ()).throw(ValueError('exact weights mismatch')))
    progress = {}
    watcher.watch('mask_context_seed0', progress, SimpleNamespace(poll_seconds=1,ssh_timeout_seconds=1), watcher.time.monotonic()+10)
    assert progress['mask_context_seed0']['status'] == 'verification_failed'
    assert progress['mask_context_seed0']['attempts'] == 1
