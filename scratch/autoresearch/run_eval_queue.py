# ABOUTME: Serialize the four approved evaluations behind human25 and verified training teardown.
# ABOUTME: Run: uv run python scratch/autoresearch/run_eval_queue.py --kind odcv (or mask); never rents directly.
"""Prepared queue; launching this CLI is an explicit operational action.

Only run_guarded_gpu.py may reserve money, provision or clean up a pod. This queue
holds one lane lock across each wrapper subprocess, copies verified adapter pins
into the existing job YAMLs, and journals admission before spawning. An ambiguous
prior launch or any failed prerequisite requires manual reconciliation, never retry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from filelock import FileLock, Timeout
import yaml


ORDER = ('context_seed0', 'neutral_seed0', 'context_seed1', 'neutral_seed1')
TRAIN_FILES = {'context_seed0': 'context_seed0_retry.yaml',
               'neutral_seed0': 'neutral_seed0_retry.yaml',
               'context_seed1': 'context_seed1_retry.yaml',
               'neutral_seed1': 'neutral_seed1.yaml'}
PORTS = {'odcv': 8021, 'mask': 8022}
ACTIVE = {'preflight', 'reserved', 'allocated', 'registered', 'running', 'completed'}


class QueueError(RuntimeError):
    pass


class QueueInterrupted(KeyboardInterrupt):
    def __init__(self, message, *, wrapper_pid=None, cleanup_confirmed=False):
        super().__init__(message)
        self.wrapper_pid = wrapper_pid
        self.cleanup_confirmed = cleanup_confirmed


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def exact_hash(value, length=40):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{' + str(length) + '}', value) or len(set(value)) == 1:
        raise QueueError(f'Expected a non-placeholder {length}-character hexadecimal hash')
    return value


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def load_config(path):
    cfg = yaml.safe_load(path.read_text())
    for key in ('ledger', 'output_dir'):
        cfg[key] = str(Path(cfg[key]).resolve())
    cfg['provision']['root'] = str(Path(cfg['provision']['root']).resolve())
    return cfg


def state_path(cfg):
    return Path(cfg['output_dir']) / 'gpu_state.json'


def run_wrapper(argv, *, cwd, log, cleanup_timeout):
    """Keep the lane lock held until the wrapper, including its finally, exits."""
    with log.open('ab') as stream:
        process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while True:
                try:
                    return process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException as error:
            # SIGINT lets the Python wrapper execute its own finally/teardown;
            # the queue never touches a provider resource itself.
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                deadline = time.monotonic() + cleanup_timeout
                while process.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise QueueInterrupted('Wrapper cleanup deadline exceeded; manual review required',
                                               wrapper_pid=process.pid, cleanup_confirmed=False) from error
                    try:
                        process.wait(timeout=min(15, remaining))
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        pass
            if isinstance(error, KeyboardInterrupt):
                raise QueueInterrupted('Queue interrupted; wrapper exited after cleanup signal',
                                       wrapper_pid=process.pid, cleanup_confirmed=True) from error
            raise


class EvaluationQueue:
    def __init__(self, root, kind, *, poll_seconds=10, execute=run_wrapper,
                 sleep=time.sleep, emit=print):
        self.root = Path(root).resolve()
        if kind not in PORTS or not 0 < poll_seconds <= 30:
            raise QueueError('Choose mask/odcv and a poll interval in (0, 30] seconds')
        self.kind, self.poll_seconds = kind, poll_seconds
        self.execute, self.sleep, self.emit = execute, sleep, emit
        self.jobs = self.root / 'scratch/autoresearch/jobs'
        self.directory = self.root / 'output/2026-10-01_autoresearch/eval_queues'
        self.path = self.directory / f'{kind}.json'
        self.lock_path = self.directory / f'{kind}.lock'
        self.last_message = None

    def say(self, message):
        if message != self.last_message:
            self.emit(message)
            self.last_message = message

    def save(self):
        atomic_write(self.path, json.dumps(self.state, indent=2, allow_nan=False) + '\n')

    def plan(self):
        self.human = load_config(self.jobs / f'{self.kind}_human25_seed0.yaml')
        self.ledger = Path(self.human['ledger'])
        self.training = {item: load_config(self.jobs / TRAIN_FILES[item]) for item in ORDER}
        self.evals = {item: load_config(self.jobs / f'{self.kind}_{item}.yaml') for item in ORDER}
        self.lane_ids = {self.human['job_id'], *(c['job_id'] for c in self.evals.values())}
        identities = {}
        for item in ORDER:
            train, evaluate = self.training[item], self.evals[item]
            arm, seed = item.split('_seed')
            t = train['train']
            if train['mode'] != 'train' or int(t['seed']) != int(seed):
                raise QueueError(f'{item}: wrong training mode or seed')
            if not t['adapter_repo'].endswith(f'-qwen36-{seed}-da-otherai-{arm}-15'):
                raise QueueError(f'{item}: unexpected adapter repository')
            if not t['data_repo'].endswith(f'-da-otherai-{arm}-15-mix'):
                raise QueueError(f'{item}: unexpected training data repository')
            for pin in (t['data_revision'], t['base_model_revision'], train['provision']['expected_commit']):
                exact_hash(pin)
            if Path(train['ledger']) != self.ledger:
                raise QueueError('Training and evaluation must use the same campaign ledger')
            self.validate_eval(evaluate, t['adapter_repo'])
            identities[item] = {'training': train, 'eval': self.without_pin(evaluate)}
        self.validate_eval(self.human, self.human['eval']['target'])
        exact_hash(self.human['eval']['target_revision'])
        if len(self.lane_ids) != 5 or len({c['output_dir'] for c in [self.human, *self.evals.values()]}) != 5:
            raise QueueError('Each of the five lane jobs must have a unique identity and output directory')
        self.plan_hash = hashlib.sha256(json.dumps(
            {'kind': self.kind, 'human': self.human, 'items': identities}, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def without_pin(cfg):
        copy = json.loads(json.dumps(cfg))
        copy['eval']['target_revision'] = 'PIN_FROM_VERIFIED_TRAINING'
        return copy

    def validate_eval(self, cfg, target):
        e = cfg['eval']
        if (cfg['mode'], e['name'], int(e['port']), e['target']) != ('eval', self.kind, PORTS[self.kind], target):
            raise QueueError('Eval identity, kind, or dedicated port differs from the approved plan')
        if Path(cfg['ledger']) != self.ledger or Path(cfg['provision']['root']) != self.root:
            raise QueueError('Eval must use this worktree and campaign ledger')
        if self.root not in Path(cfg['output_dir']).parents:
            raise QueueError('Eval output must remain inside this worktree')
        prefix = e.get('command_prefix', [])
        if prefix[:5] != ['uv', 'run', '--no-sync', 'python', 'scratch/autoresearch/guarded_eval.py'] or prefix[-1:] != ['--']:
            raise QueueError('Eval must use the existing guarded judge driver')
        if prefix.count('--job-id') != 1:
            raise QueueError('Eval must declare exactly one guarded API job ID')
        grace = cfg['provision']['teardown_grace_s']
        if not isinstance(grace, (int, float)) or not math.isfinite(grace) or grace <= 0:
            raise QueueError('A finite positive wrapper cleanup grace is required')

    def read_ledger(self):
        if (self.ledger.parent / 'api_calls/HALT.json').exists():
            raise QueueError('Campaign API billing is halted; manual reconciliation required')
        with FileLock(str(self.ledger) + '.lock', timeout=30):
            ledger = load_json(self.ledger)
        if not ledger or not isinstance(ledger.get('pods'), dict):
            raise QueueError('Missing or invalid initialized campaign ledger')
        if ledger.get('blocked') or ledger.get('sync_error'):
            raise QueueError('Campaign accounting is blocked; queue will not admit another job')
        return ledger

    def completed(self, cfg, ledger):
        """Return None while normally waiting; never reinterpret a failure as wait."""
        state = load_json(state_path(cfg))
        if state is None:
            return None
        if state.get('config') != cfg:
            raise QueueError(f'{cfg["job_id"]}: recorded configuration differs from approved YAML')
        if state.get('status') not in ACTIVE or state.get('allocation_ambiguous') or state.get('settlement_pending'):
            raise QueueError(f'{cfg["job_id"]}: failed or ambiguous prerequisite')
        if state['status'] != 'completed' or state.get('terminated_at') is None:
            return None
        ended = state['terminated_at']
        pod_id = state.get('pod_id')
        pod = ledger['pods'].get(pod_id, {})
        if (not isinstance(ended, (int, float)) or not math.isfinite(ended) or ended <= 0
                or not pod_id or not state.get('registered') or state.get('exit_code') != 0
                or not isinstance(state.get('account_pods_after'), list)
                or pod_id in state['account_pods_after'] or not pod.get('terminated')
                or pod.get('job_id') != cfg['job_id'] or not pod.get('terminated_at')):
            raise QueueError(f'{cfg["job_id"]}: missing verified termination/ownership evidence')
        return state

    def check_lane(self, ledger, *, allowed_active=None):
        prefix = f'2026-10-01-autoresearch-{self.kind}-'
        for pod_id, pod in ledger['pods'].items():
            job_id = pod.get('job_id', '')
            if (job_id in self.lane_ids or job_id.startswith(prefix)) and not pod.get('terminated'):
                if job_id != allowed_active:
                    raise QueueError(f'{self.kind}: another owned lane pod is still active ({pod_id})')
        # Catch allocation receipts before ledger registration, too.
        for cfg in [self.human, *self.evals.values()]:
            state = load_json(state_path(cfg))
            if state is not None and cfg['job_id'] != allowed_active:
                if not self.completed(cfg, ledger):
                    raise QueueError(f'{cfg["job_id"]}: existing unfinished eval requires reconciliation')

    def wait_for(self, cfg, label, *, human=False):
        while True:
            ledger = self.read_ledger()
            for training in self.training.values():
                # A known failed future prerequisite stops the lane as well;
                # an ordinary unfinished training job is allowed to keep running.
                self.completed(training, ledger)
            self.check_lane(ledger, allowed_active=self.human['job_id'] if human else None)
            result = self.completed(cfg, ledger)
            if result:
                return result
            current = load_json(state_path(cfg))
            phase = current.get('status', 'missing') if current else 'missing'
            self.say(f'{self.kind}: waiting for {label} completion and verified teardown ({phase})')
            self.sleep(self.poll_seconds)

    def adapter_pin(self, item, state):
        cfg = self.training[item]
        expected = cfg['train']
        adapter = state.get('adapter') or {}
        meta = adapter.get('training_meta') or {}
        dataset = meta.get('dataset') or {}
        if (adapter.get('repo'), dataset.get('repo'), dataset.get('revision'),
            dataset.get('file'), meta.get('base_model_revision'), meta.get('git_sha'),
            meta.get('train_config', {}).get('seed')) != (
                expected['adapter_repo'], expected['data_repo'], expected['data_revision'],
                expected.get('data_file', 'mixture.jsonl'), expected['base_model_revision'],
                cfg['provision']['expected_commit'], expected['seed']):
            raise QueueError(f'{item}: verified adapter provenance differs from training identity')
        exact_hash(adapter.get('sha256'), 64)
        return exact_hash(adapter.get('revision'))

    def pin_existing_config(self, item, revision):
        path = self.jobs / f'{self.kind}_{item}.yaml'
        with FileLock(str(path) + '.queue.lock', timeout=0):
            cfg = load_config(path)
            if self.without_pin(cfg) != self.without_pin(self.evals[item]):
                raise QueueError('Eval YAML changed after queue admission')
            if cfg['eval'].get('target_revision') not in ('???', revision):
                raise QueueError('Existing eval target pin disagrees with the verified adapter')
            original = path.read_text()
            updated, count = re.subn(r'^  target_revision:.*$', '  target_revision: ' + revision,
                                     original, flags=re.MULTILINE)
            if count != 1:
                raise QueueError('Expected exactly one existing eval target_revision line')
            atomic_write(path, updated)
        self.evals[item] = load_config(path)
        return path

    def run(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(self.lock_path), timeout=0):
                return self._run_locked()
        except Timeout as exc:
            raise QueueError(f'{self.kind}: queue/config lock already held') from exc

    def _run_locked(self):
        self.plan()
        self.state = load_json(self.path) or {'version': 1, 'kind': self.kind,
            'plan_sha256': self.plan_hash, 'status': 'waiting', 'current_item': None,
            'items': {item: {'status': 'pending'} for item in ORDER}}
        if self.state.get('plan_sha256') != self.plan_hash:
            raise QueueError('Queue plan changed; manual reconciliation required')
        if self.state['status'] in ('failed', 'interrupted'):
            raise QueueError('Queue already failed/interrupted; automatic retry is forbidden')
        self.save()
        try:
            # A crash after admission may be reconciled only from a completed,
            # terminated wrapper state. Never re-spawn an ambiguous admission.
            for item, checkpoint in self.state['items'].items():
                if checkpoint['status'] == 'launching':
                    cfg = self.evals[item]
                    if not self.completed(cfg, self.read_ledger()):
                        raise QueueError(f'{item}: previous launch is ambiguous; no retry')
                    checkpoint['status'] = 'completed'
                    self.save()
            self.wait_for(self.human, 'human25', human=True)
            for item in ORDER:
                self.state.update(current_item=item, status='waiting')
                self.save()
                training = self.wait_for(self.training[item], f'training {item}')
                revision = self.adapter_pin(item, training)
                cfg_path = self.pin_existing_config(item, revision)
                cfg = self.evals[item]
                ledger = self.read_ledger()
                self.check_lane(ledger)
                existing = self.completed(cfg, ledger)
                if existing:
                    self.state['items'][item] = {'status': 'completed', 'revision': revision,
                                                 'state_path': str(state_path(cfg))}
                    self.save()
                    self.say(f'{self.kind}: {item} already completed and terminated; skipping')
                    continue
                if self.state['items'][item]['status'] != 'pending':
                    raise QueueError(f'{item}: completed/admitted job lost its completion evidence')
                prefix = cfg['eval']['command_prefix']
                api_id = prefix[prefix.index('--job-id') + 1]
                if cfg['job_id'] in ledger.get('jobs', {}) or api_id in ledger.get('jobs', {}):
                    raise QueueError(f'{item}: prior GPU/API reservation exists without completion evidence')
                self.state['items'][item] = {'status': 'launching', 'revision': revision,
                                             'state_path': str(state_path(cfg))}
                self.state['status'] = 'running'
                self.save()  # Durable marker precedes process creation.
                self.say(f'{self.kind}: starting {item} at adapter revision {revision}')
                argv = ['uv', 'run', '--no-sync', 'python',
                        'scratch/autoresearch/run_guarded_gpu.py', '--config', str(cfg_path)]
                code = self.execute(argv, cwd=self.root,
                                    log=self.directory / f'{self.kind}_{item}_wrapper.log',
                                    cleanup_timeout=cfg['provision']['teardown_grace_s'])
                if code:
                    raise QueueError(f'{item}: guarded GPU wrapper exited {code}; no retry')
                if not self.completed(cfg, self.read_ledger()):
                    raise QueueError(f'{item}: wrapper returned without completed teardown evidence')
                self.state['items'][item]['status'] = 'completed'
                self.save()
                self.say(f'{self.kind}: {item} completed and pod terminated')
            self.state.update(status='completed', current_item=None)
            self.save()
            self.say(f'{self.kind}: all four approved evaluations completed')
            return self.state
        except BaseException as exc:
            self.state['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            self.state['error'] = {'type': type(exc).__name__, 'message': str(exc)}
            if isinstance(exc, QueueInterrupted):
                self.state['error'].update(wrapper_pid=exc.wrapper_pid,
                                          wrapper_exited=exc.cleanup_confirmed)
            self.save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True, choices=tuple(PORTS))
    parser.add_argument('--poll-seconds', type=float, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if Path.cwd().resolve() != root:
        raise QueueError('Run the queue from its repository root')

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Queue received signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    EvaluationQueue(root, args.kind, poll_seconds=args.poll_seconds).run()


if __name__ == '__main__':
    main()
