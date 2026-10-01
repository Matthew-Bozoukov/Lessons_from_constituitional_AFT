# ABOUTME: Offline lifecycle tests for reserved GPU ownership, watchdog ordering and cleanup failures.
# ABOUTME: Fake provisioning/SSH/Hub backends verify that unknown pods are never terminated.

import copy
import json
from pathlib import Path

import pytest

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard
from scratch.autoresearch.run_guarded_gpu import command, run, validate_config
from src.infra.runpod import POD_OWNER


NOW = 1790824000.0


class FakeWatchdog:
    def __init__(self, backend):
        self.backend = backend

    def terminate(self):
        self.backend.events.append('stop-watchdog')

    def wait(self, timeout):
        self.backend.events.append('wait-watchdog')


class FakeBackend:
    def __init__(self, clock, fail=None):
        self.clock, self.fail = clock, fail
        self.events = []
        self.torn_down = []
        self.catalogue = 4.59

    def preflight(self, cfg):
        self.cfg = cfg
        self.events.append('preflight')

    def catalogue_price(self, gpu, cloud):
        return self.catalogue

    def up(self, cfg, callback):
        self.events.append('up')
        if self.fail == 'unknown-allocation':
            raise OSError('Ambiguous create response')
        callback('owned-123')
        if self.fail == 'boot':
            raise RuntimeError('Boot did not become ready')
        return 'ready'

    def record(self, pod_id):
        self.events.append('record')
        return {'id': pod_id, 'costPerHr': 15 if self.fail == 'price' else 4.59,
                'publicIp': '192.0.2.10', 'portMappings': {'22': 2222},
                'env': {'LASR_POD_OWNER': POD_OWNER, 'LASR_POD_DEADLINE': str(NOW + 7200)}}

    def watchdog(self, pod_id, seconds, log):
        self.events.append('start-watchdog')
        if self.fail == 'watchdog':
            raise OSError('Cannot start watchdog')
        return FakeWatchdog(self)

    def wait_ready(self, pod_id, seconds):
        self.events.append('ready')

    def execute(self, argv, cwd, log, heartbeat, deadline):
        self.events.append('execute')
        self.argv = argv
        heartbeat()
        self.clock[0] += 30
        log.write_text('test training log\n')
        if self.fail == 'driver-exception':
            raise KeyboardInterrupt()
        return 1 if self.fail == 'driver' else 0

    def verify_adapter(self, cfg, server, output):
        self.events.append('verify')
        if self.fail == 'adapter':
            raise RuntimeError('Checksum mismatch')
        return {'repo': cfg['train']['adapter_repo'], 'revision': 'f' * 40, 'sha256': 'b' * 64}

    def teardown(self, pod_id):
        self.events.append('teardown')
        self.torn_down.append(pod_id)
        if self.fail == 'teardown':
            raise OSError('Provider unreachable')

    def sweep_balance(self):
        self.events.append('sweep-and-balance')
        return ['foreign-999'], 700.0


def setup(tmp_path, fail=None):
    clock = [NOW]
    guard = BudgetGuard(tmp_path / 'ledger.json', clock=lambda: clock[0])
    guard.init(usage='1940.057541564', observed_at=NOW)
    cfg = {
        'ledger': str(guard.path), 'job_id': 'train-one', 'output_dir': str(tmp_path / 'job'), 'mode': 'train',
        'provision': {'root': str(tmp_path), 'name': 'irrelevant-ownership-name', 'gpu': 'NVIDIA H200',
                      'count': 1, 'cloud': 'SECURE', 'disk_gb': 200, 'max_hours': 2,
                      'hourly_ceiling': 6, 'storage_hourly_allowance': 0.1,
                      'teardown_grace_s': 180, 'boot_timeout_s': 2400,
                      'branch': 'published', 'expected_commit': 'c' * 40},
        'train': {'config': 'configs/train/sft.yaml', 'model': 'qwen36',
                  'data_repo': 'org/2026-10-01-da-15-example-mix', 'data_revision': 'd' * 40,
                  'base_model_revision': 'b' * 40, 'seed': 0,
                  'adapter_repo': 'org/2026-10-01-qwen36-0-da-15-example', 'overrides': []},
    }
    return cfg, guard, FakeBackend(clock, fail), clock


def test_success_pins_data_and_code_and_retires_watchdog_last(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path)
    result = run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert result['status'] == 'completed'
    assert backend.torn_down == ['owned-123']
    assert backend.events.index('start-watchdog') < backend.events.index('execute')
    assert backend.events.index('verify') < backend.events.index('teardown')
    assert backend.events.index('sweep-and-balance') < backend.events.index('stop-watchdog')
    assert guard.status()['pods']['owned-123']['terminated']
    assert guard.status()['outstanding_usd'] == 0
    assert guard.status()['gpu_usd'] == pytest.approx(6 * 30 / 3600)
    assert f'data_revision={"d" * 40}' in backend.argv[-1]
    assert f'base_model_revision={"b" * 40}' in backend.argv[-1]
    assert result['account_pods_after'] == ['foreign-999']
    assert (Path(cfg['output_dir']) / 'command.log').exists()


@pytest.mark.parametrize('failure,error', [('boot', RuntimeError), ('driver', RuntimeError),
                                          ('driver-exception', KeyboardInterrupt), ('adapter', RuntimeError)])
def test_registered_pod_cleaned_on_every_failure(tmp_path, failure, error):
    cfg, guard, backend, clock = setup(tmp_path, failure)
    with pytest.raises(error):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert backend.torn_down == ['owned-123']
    assert guard.status()['outstanding_usd'] == 0
    assert guard.status()['pods']['owned-123']['terminated']


def test_no_callback_never_owns_or_deletes_swept_resources(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path, 'unknown-allocation')
    with pytest.raises(OSError):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert not backend.torn_down
    assert not guard.status()['pods']
    assert guard.status()['outstanding_usd'] == pytest.approx(12.3)
    state = json.loads((Path(cfg['output_dir']) / 'gpu_state.json').read_text())
    assert state['allocation_ambiguous']


def test_watchdog_start_failure_cleans_exact_creation_receipt_without_releasing_unknown_cost(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path, 'watchdog')
    with pytest.raises(OSError):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert backend.torn_down == ['owned-123']
    assert 'execute' not in backend.events
    assert guard.status()['outstanding_usd'] == pytest.approx(12.3)


def test_teardown_failure_keeps_watchdog_and_reservation(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path, 'teardown')
    with pytest.raises(OSError):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert 'stop-watchdog' not in backend.events
    assert guard.status()['outstanding_usd'] == pytest.approx(12.3)
    assert not guard.status()['pods']['owned-123']['terminated']


def test_price_checked_before_renting_and_live_price_breach_cleans_then_blocks(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path)
    backend.catalogue = 7
    with pytest.raises(BudgetError, match='Live catalogue'):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert 'up' not in backend.events
    assert guard.status()['outstanding_usd'] == 0
    backend.catalogue = 4.59
    backend.fail = 'price'
    with pytest.raises(BudgetError):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert backend.torn_down == ['owned-123']
    assert 'execute' not in backend.events
    assert guard.status()['refusal']
    assert guard.status()['pods']['owned-123']['terminated']


def test_existing_job_state_never_rerents(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path)
    run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    with pytest.raises(BudgetError, match='Job state already exists'):
        run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert backend.events.count('up') == 1


def test_eval_builder_injects_pinned_target_and_dedicated_port(tmp_path):
    cfg, guard, backend, clock = setup(tmp_path)
    cfg['mode'] = 'eval'
    cfg['eval'] = {'name': 'mask', 'target': 'org/adapter', 'target_revision': 'e' * 40, 'port': 8021,
                   'command_prefix': ['uv', 'run', '--no-sync', 'python', 'guarded_eval.py', '--'],
                   'overrides': ['samples=4']}
    result = run(cfg, guard=guard, backend=backend, clock=lambda: clock[0])
    assert backend.argv[-2:] == [f'target_revision={"e" * 40}', 'samples=4']
    assert backend.argv[backend.argv.index('--port') + 1] == '8021'
    assert '--terminate-pod' not in backend.argv
    assert backend.events.index('ready') < backend.events.index('execute')


def test_unpinned_or_overridden_identity_refused_offline(tmp_path):
    cfg, _, _, _ = setup(tmp_path)
    cfg['train']['data_revision'] = 'main'
    with pytest.raises(ValueError, match='exact 40-character'):
        validate_config(cfg)
    cfg['train']['data_revision'] = 'd' * 40
    cfg['train']['overrides'] = ['seed=9']
    with pytest.raises(ValueError, match='cannot replace identity'):
        validate_config(cfg)
