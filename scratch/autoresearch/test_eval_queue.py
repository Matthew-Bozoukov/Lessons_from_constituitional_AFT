# ABOUTME: Exercise the sequential evaluation queue with fake states and fake subprocesses only.
# ABOUTME: Run: uv run python -m pytest -q scratch/autoresearch/test_eval_queue.py; no provider clients are invoked.
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import signal
import subprocess

from filelock import FileLock, Timeout
import pytest
import yaml

from scratch.autoresearch import run_eval_queue as module
from scratch.autoresearch.run_eval_queue import (
    EvaluationQueue, ORDER, PORTS, TRAIN_FILES, QueueError, QueueInterrupted,
    atomic_write, load_config, load_json, state_path,
)


def sha(text, length=40):
    return hashlib.sha256(text.encode()).hexdigest()[:length]


class FakeCampaign:
    def __init__(self, root):
        self.root = root
        self.jobs = root / 'scratch/autoresearch/jobs'
        self.jobs.mkdir(parents=True)
        self.ledger = root / 'output/2026-10-01_autoresearch/budget.json'
        self.data = {'pods': {}, 'jobs': {}, 'blocked': None, 'sync_error': None}
        real_jobs = Path(module.__file__).parent / 'jobs'
        names = set(TRAIN_FILES.values())
        for kind in PORTS:
            names.add(f'{kind}_human25_seed0.yaml')
            names.update(f'{kind}_{item}.yaml' for item in ORDER)
        for name in names:
            cfg = yaml.safe_load((real_jobs / name).read_text())
            cfg['ledger'] = str(self.ledger)
            cfg['output_dir'] = str(root / 'output/gpu' / Path(cfg['output_dir']).name)
            if cfg['mode'] == 'eval':
                cfg['provision']['root'] = str(root)
                if 'human25' not in name:
                    cfg['eval']['target_revision'] = '???'
            self.write_cfg(name, cfg)
        self.calls = []
        self.save_ledger()
        for name in TRAIN_FILES.values():
            self.finish(self.cfg(name))
        for kind in PORTS:
            self.finish(self.cfg(f'{kind}_human25_seed0.yaml'))

    def write_cfg(self, name, cfg):
        atomic_write(self.jobs / name, yaml.safe_dump(cfg, sort_keys=False))

    def cfg(self, name):
        return load_config(self.jobs / name)

    def save_ledger(self):
        atomic_write(self.ledger, json.dumps(self.data))

    def finish(self, cfg, *, status='completed', terminated=True):
        pod_id = 'pod-' + cfg['job_id']
        state = {'config': copy.deepcopy(cfg), 'status': status, 'pod_id': pod_id,
                 'registered': True, 'exit_code': 0, 'account_pods_after': [],
                 'terminated_at': 100 if terminated else None}
        if cfg['mode'] == 'train':
            t = cfg['train']
            state['adapter'] = {'repo': t['adapter_repo'], 'revision': sha(t['adapter_repo']),
                'sha256': sha(t['adapter_repo'], 64),
                'training_meta': {'dataset': {'repo': t['data_repo'], 'revision': t['data_revision'],
                                             'file': 'mixture.jsonl'},
                    'base_model_revision': t['base_model_revision'],
                    'git_sha': cfg['provision']['expected_commit'], 'train_config': {'seed': t['seed']}}}
        self.data['pods'][pod_id] = {'job_id': cfg['job_id'], 'terminated': terminated,
                                    'terminated_at': 100 if terminated else None}
        self.save_ledger()
        atomic_write(state_path(cfg), json.dumps(state))
        return state

    def execute(self, argv, *, cwd, log, cleanup_timeout):
        assert Path(cwd) == self.root
        assert argv[:5] == ['uv', 'run', '--no-sync', 'python', 'scratch/autoresearch/run_guarded_gpu.py']
        assert cleanup_timeout > 0
        cfg = load_config(Path(argv[-1]))
        kind = cfg['eval']['name']
        # Each launch occurs under the exclusive lane lock, and every prior
        # evaluation in that lane has already terminated.
        with pytest.raises(Timeout):
            FileLock(str(self.root / f'output/2026-10-01_autoresearch/eval_queues/{kind}.lock'), timeout=0).acquire()
        for name in self.calls:
            earlier = self.cfg(name)
            if earlier['eval']['name'] == kind:
                assert load_json(state_path(earlier))['terminated_at']
        expected_item = ORDER[sum(self.cfg(name)['eval']['name'] == kind for name in self.calls)]
        assert Path(argv[-1]).name == f'{kind}_{expected_item}.yaml'
        train = self.cfg(TRAIN_FILES[expected_item])
        assert cfg['eval']['target_revision'] == sha(train['train']['adapter_repo'])
        self.calls.append(Path(argv[-1]).name)
        self.finish(cfg)
        return 0

    def queue(self, kind='odcv', **kwargs):
        return EvaluationQueue(self.root, kind, execute=kwargs.pop('execute', self.execute),
                               sleep=kwargs.pop('sleep', lambda _: pytest.fail('Unexpected wait')),
                               emit=lambda _: None, **kwargs)


@pytest.fixture
def campaign(tmp_path):
    return FakeCampaign(tmp_path)


@pytest.mark.parametrize('kind', ['odcv', 'mask'])
def test_serial_order_pins_and_completed_resume(campaign, kind):
    result = campaign.queue(kind).run()
    assert result['status'] == 'completed'
    assert campaign.calls == [f'{kind}_{item}.yaml' for item in ORDER]
    assert campaign.queue(kind).run()['status'] == 'completed'
    assert len(campaign.calls) == 4  # completed jobs are never rerun


def test_waits_for_human_teardown_and_exact_training(campaign):
    human = campaign.cfg('odcv_human25_seed0.yaml')
    train = campaign.cfg(TRAIN_FILES[ORDER[0]])
    campaign.finish(human, status='completed', terminated=False)
    campaign.finish(train, status='running', terminated=False)
    waits = []

    def sleep(seconds):
        assert 0 < seconds <= 30
        assert not campaign.calls
        assert campaign.cfg('odcv_context_seed0.yaml')['eval']['target_revision'] == '???'
        waits.append(seconds)
        campaign.finish(human if len(waits) == 1 else train)

    campaign.queue(sleep=sleep).run()
    assert len(waits) == 2


@pytest.mark.parametrize('failure', ['human', 'training'])
def test_failed_prerequisite_is_terminal_without_retry(campaign, failure):
    name = 'odcv_human25_seed0.yaml' if failure == 'human' else TRAIN_FILES[ORDER[0]]
    campaign.finish(campaign.cfg(name), status='failed')
    with pytest.raises(QueueError, match='failed or ambiguous'):
        campaign.queue().run()
    with pytest.raises(QueueError, match='automatic retry is forbidden'):
        campaign.queue().run()
    assert not campaign.calls


@pytest.mark.parametrize('field,bad', [
    ('revision', '???'), ('revision', '0' * 40), ('sha256', 'f' * 64),
    ('repo', 'wrong/model'), ('seed', 9), ('data', sha('wrong-data')),
    ('base', sha('wrong-base')), ('git', sha('wrong-code')),
])
def test_refuses_invalid_adapter_provenance_before_config_write(campaign, field, bad):
    cfg = campaign.cfg(TRAIN_FILES[ORDER[0]])
    state = load_json(state_path(cfg))
    adapter = state['adapter']
    if field in ('revision', 'sha256', 'repo'):
        adapter[field] = bad
    elif field == 'seed':
        adapter['training_meta']['train_config']['seed'] = bad
    elif field == 'data':
        adapter['training_meta']['dataset']['revision'] = bad
    elif field == 'base':
        adapter['training_meta']['base_model_revision'] = bad
    else:
        adapter['training_meta']['git_sha'] = bad
    atomic_write(state_path(cfg), json.dumps(state))
    with pytest.raises(QueueError):
        campaign.queue().run()
    assert campaign.cfg('odcv_context_seed0.yaml')['eval']['target_revision'] == '???'
    assert not campaign.calls


def test_refuses_existing_different_eval_pin(campaign):
    cfg = campaign.cfg('odcv_context_seed0.yaml')
    cfg['eval']['target_revision'] = sha('wrong-adapter')
    campaign.write_cfg('odcv_context_seed0.yaml', cfg)
    with pytest.raises(QueueError, match='pin disagrees'):
        campaign.queue().run()
    assert not campaign.calls


def test_budget_denial_does_not_retry_or_advance(campaign):
    attempts = []

    def denied(*args, **kwargs):
        attempts.append(1)
        return 1  # wrapper declines reservation before renting

    with pytest.raises(QueueError, match='exited 1; no retry'):
        campaign.queue(execute=denied).run()
    with pytest.raises(QueueError, match='automatic retry is forbidden'):
        campaign.queue(execute=denied).run()
    assert attempts == [1]


def test_no_dispatch_when_another_lane_job_is_owned(campaign):
    campaign.finish(campaign.cfg('odcv_context_seed1.yaml'), status='running', terminated=False)
    with pytest.raises(QueueError, match='still active'):
        campaign.queue().run()
    assert not campaign.calls


def test_failed_future_training_stops_before_first_eval(campaign):
    campaign.finish(campaign.cfg(TRAIN_FILES[ORDER[-1]]), status='failed')
    with pytest.raises(QueueError, match='failed or ambiguous'):
        campaign.queue().run()
    assert not campaign.calls


def test_lane_lock_rejects_second_instance_but_other_kind_is_independent(campaign):
    queue = campaign.queue('odcv')
    queue.directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(queue.lock_path)):
        with pytest.raises(QueueError, match='lock already held'):
            campaign.queue('odcv').run()
        assert campaign.queue('mask').run()['status'] == 'completed'


def test_ambiguous_admission_cannot_respawn(campaign):
    queue = campaign.queue()
    queue.plan()
    queue.directory.mkdir(parents=True)
    state = {'version': 1, 'kind': 'odcv', 'plan_sha256': queue.plan_hash,
             'status': 'running', 'current_item': ORDER[0],
             'items': {item: {'status': 'pending'} for item in ORDER}}
    state['items'][ORDER[0]]['status'] = 'launching'
    atomic_write(queue.path, json.dumps(state))
    with pytest.raises(QueueError, match='previous launch is ambiguous'):
        campaign.queue().run()
    assert not campaign.calls


def test_completed_launch_can_reconcile_without_rerun(campaign):
    queue = campaign.queue()
    queue.run()
    state = load_json(queue.path)
    state['status'] = 'running'
    state['items'][ORDER[-1]]['status'] = 'launching'
    atomic_write(queue.path, json.dumps(state))
    assert campaign.queue().run()['status'] == 'completed'
    assert len(campaign.calls) == 4


@pytest.mark.parametrize('block', ['HALT', 'accounting', 'reservation'])
def test_campaign_halts_and_unfinished_reservations_stop_dispatch(campaign, block):
    if block == 'HALT':
        atomic_write(campaign.ledger.parent / 'api_calls/HALT.json', '{}')
    elif block == 'accounting':
        campaign.data['blocked'] = 'unknown charge'
        campaign.save_ledger()
    else:
        cfg = campaign.cfg('odcv_context_seed0.yaml')
        campaign.data['jobs'][cfg['job_id']] = {'state': 'open'}
        campaign.save_ledger()
    with pytest.raises(QueueError):
        campaign.queue().run()
    assert not campaign.calls


def test_interrupted_wrapper_records_pid_and_blocks_automatic_resume(campaign):
    def interrupted(*args, **kwargs):
        raise QueueInterrupted('cleanup exceeded grace', wrapper_pid=123, cleanup_confirmed=False)

    queue = campaign.queue(execute=interrupted)
    with pytest.raises(QueueInterrupted):
        queue.run()
    state = load_json(queue.path)
    assert state['status'] == 'interrupted'
    assert state['error']['wrapper_pid'] == 123
    assert state['error']['wrapper_exited'] is False
    with pytest.raises(QueueError, match='automatic retry is forbidden'):
        campaign.queue().run()


@pytest.mark.parametrize('cleanup_finishes', [True, False])
def test_wrapper_interrupt_forwards_sigint_and_waits_boundedly(tmp_path, monkeypatch, cleanup_finishes):
    class FakeProcess:
        pid = 123
        exited = False
        waits = []
        signals = []

        def poll(self):
            return 0 if self.exited else None

        def wait(self, timeout):
            self.waits.append(timeout)
            if len(self.waits) == 1:
                raise KeyboardInterrupt()
            if cleanup_finishes:
                self.exited = True
                return 130
            raise subprocess.TimeoutExpired('fake-wrapper', timeout)

        def send_signal(self, signum):
            self.signals.append(signum)

    process = FakeProcess()
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: process)
    times = iter([0, 0, 2])
    monkeypatch.setattr(module.time, 'monotonic', lambda: next(times))
    with pytest.raises(QueueInterrupted) as caught:
        module.run_wrapper(['fake'], cwd=tmp_path, log=tmp_path / 'wrapper.log', cleanup_timeout=1)
    assert process.signals == [signal.SIGINT]
    assert all(0 < t <= 15 for t in process.waits)
    assert caught.value.wrapper_pid == 123
    assert caught.value.cleanup_confirmed is cleanup_finishes
