# ABOUTME: Own one budget-reserved RunPod from provisioning through a pinned training or eval command.
# ABOUTME: Register exact IDs immediately, add a parent watchdog, and verify teardown before settlement.
"""Run from the research worktree:

  uv run python scratch/autoresearch/run_guarded_gpu.py --config JOB.yaml

One OS process per job; provisioning temporarily changes cwd to the clean published
checkout. No provision retries or name-based ownership. An allocation failure before
the callback is ambiguous: its reservation remains and no discovered pod is deleted.
Both up's detached deadline watchdog and our detached parent watchdog protect a known
pod. All ordinary failures terminate OUR exact callback ID in finally. Sleep/network
loss still limit these local watchdogs; this wrapper does not promise provider-side
termination where runpod.up does not implement it.

GPU reservations cover max_hours plus configured teardown grace at a conservative
whole-pod hourly ceiling, including storage. Settlement deliberately books an upper
bound (ceiling x elapsed time until confirmed termination), not a claimed invoice.
The provider account balance is recorded after the final account sweep. Provider
charges beyond that ceiling stop work and keep the full reservation for reconciliation.

This wrapper only bounds GPU costs. Eval command_prefix must invoke the research
driver with guarded/deferred API judging; merely launching stock evals here does not
intercept its judge calls. An eval receives the exact target_revision as an override.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

from filelock import FileLock
from omegaconf import OmegaConf

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard
from scratch.autoresearch.guarded_client import _atomic_json


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{40}', value):
        raise ValueError('An exact 40-character commit revision is required')
    return value


@contextmanager
def _cwd(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def validate_config(cfg):
    for key in ('ledger', 'job_id', 'output_dir', 'provision', 'mode'):
        if key not in cfg:
            raise ValueError(f'Missing {key}')
    p = cfg['provision']
    for key in ('root', 'name', 'gpu', 'count', 'cloud', 'disk_gb', 'max_hours',
                'hourly_ceiling', 'storage_hourly_allowance', 'teardown_grace_s', 'boot_timeout_s'):
        if key not in p:
            raise ValueError(f'Missing provision.{key}')
    for key in ('max_hours', 'hourly_ceiling', 'boot_timeout_s'):
        if not math.isfinite(float(p[key])) or float(p[key]) <= 0:
            raise ValueError(f'provision.{key} must be finite and positive')
    for key in ('storage_hourly_allowance', 'teardown_grace_s'):
        if not math.isfinite(float(p[key])) or float(p[key]) < 0:
            raise ValueError(f'provision.{key} must be finite and nonnegative')
    if not isinstance(p['count'], int) or p['count'] < 1 or p['disk_gb'] < 1:
        raise ValueError('Invalid GPU count or disk size')
    if cfg['mode'] == 'train':
        train = cfg['train']
        for key in ('config', 'model', 'data_repo', 'data_revision', 'base_model_revision', 'seed', 'adapter_repo'):
            if key not in train:
                raise ValueError(f'Missing train.{key}')
        _sha(train['data_revision'])
        _sha(train['base_model_revision'])
        _sha(p['expected_commit'])
        if not p.get('branch'):
            raise ValueError('Training requires the already-published branch to clone')
        protected = {'model', 'data_repo', 'data_revision', 'base_model_revision', 'seed', 'hf_repo', 'push'}
        if any(str(x).split('=', 1)[0] in protected for x in train.get('overrides', [])):
            raise ValueError('Training overrides cannot replace identity or publication fields')
    elif cfg['mode'] == 'eval':
        evaluate = cfg['eval']
        _sha(evaluate['target_revision'])
        if not evaluate.get('command_prefix') or not isinstance(evaluate['command_prefix'], list):
            raise ValueError('eval.command_prefix must explicitly name the guarded/deferred judge driver')
        if not 1024 <= int(evaluate['port']) <= 65535:
            raise ValueError('eval.port must be a dedicated unprivileged local port')
        if any(str(x).startswith('target_revision=') for x in evaluate.get('overrides', [])):
            raise ValueError('Set the target pin once in eval.target_revision')
    else:
        raise ValueError('mode must be train or eval')


def command(cfg, server, remote_log):
    if cfg['mode'] == 'eval':
        e = cfg['eval']
        return [*map(str, e['command_prefix']), '--target', e['target'], '--name', e['name'],
                '--server', server, '--port', str(e['port']),
                *(['--config', e['config']] if e.get('config') else []),
                f'target_revision={e["target_revision"]}', *map(str, e.get('overrides', []))]
    from src.infra.endpoints.vllm import ssh_argv
    t, p = cfg['train'], cfg['provision']
    trainer = (['uv', 'run', '--no-sync', 'train'] if p['count'] == 1 else
               ['uv', 'run', '--no-sync', 'torchrun', f'--nproc_per_node={p["count"]}',
                'scripts/train/train_lora.py'])
    trainer += ['--config', t['config'], f'model={t["model"]}', f'data_repo={t["data_repo"]}',
                f'data_revision={t["data_revision"]}', f'base_model_revision={t["base_model_revision"]}',
                f'seed={t["seed"]}', f'hf_repo={t["adapter_repo"].split("/")[-1]}', 'push=true',
                *map(str, t.get('overrides', []))]
    # A synchronous SSH stream produces a local log. The remote tee survives a transient
    # logging gap; finally still tears the owned pod down when this driver fails.
    script = ('set -o pipefail\ncd /root/work\n'
              + shlex.join(['env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', *trainer])
              + ' 2>&1 | tee ' + shlex.quote(remote_log))
    argv, host = ssh_argv(server)
    return [*argv, '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30',
            '-o', 'ServerAliveCountMax=3', host, 'bash -lc ' + shlex.quote(script)]


class LiveBackend:
    def __init__(self):
        from src.infra import runpod
        self.runpod = runpod

    def preflight(self, cfg):
        root = Path(cfg['provision']['root'])
        if cfg['mode'] == 'train':
            with _cwd(root):
                _, revision = self.runpod._commit_to_run(cfg['provision']['branch'])
                head = self.runpod._git('rev-parse', 'HEAD')
                if revision != cfg['provision']['expected_commit'] or head != revision:
                    raise ValueError('Provision checkout/branch differs from the expected published commit')
            from src.infra.huggingface import hf_api, hf_org
            if cfg['train']['adapter_repo'].split('/')[0] != hf_org():
                raise ValueError('Expected adapter organization differs from this environment HF_ORG')
            if hf_api().repo_exists(cfg['train']['adapter_repo'], repo_type='model'):
                raise ValueError('Expected adapter already exists; inspect/reuse it before renting again')
            from huggingface_hub import hf_hub_download
            from src.infra.huggingface import hf_token
            from src.model_profile import model_profile
            from src.train.launch import check_trace_family
            metadata = hf_hub_download(cfg['train']['data_repo'], 'mixture_stats.json',
                                       repo_type='dataset', revision=cfg['train']['data_revision'],
                                       token=hf_token(), cache_dir=Path(cfg['output_dir']) / 'hf-cache')
            check_trace_family(json.loads(Path(metadata).read_text()), model_profile(cfg['train']['model']))
        else:
            from src.infra.endpoints.vllm import local_port_in_use
            if local_port_in_use('127.0.0.1', int(cfg['eval']['port'])):
                raise ValueError('Eval local port is already occupied')

    def catalogue_price(self, gpu, cloud):
        return self.runpod.gpu_price(gpu, cloud)

    def up(self, cfg, callback):
        p = cfg['provision']
        args = {key: p[key] for key in ('name', 'gpu', 'count', 'cloud', 'disk_gb', 'max_hours', 'boot_timeout_s')}
        if p.get('countries'):
            args['countries'] = p['countries']
        if cfg['mode'] == 'train':
            args.update(train=cfg['train']['config'], model=cfg['train']['model'],
                        branch=p['branch'], push_env=True)
        else:
            args.update(eval=cfg['eval']['name'], target=cfg['eval']['target'])
        with _cwd(p['root']):
            return self.runpod.up(**args, on_provisioned=callback)

    def record(self, pod_id):
        return self.runpod.call('GET', f'/pods/{pod_id}')

    def watchdog(self, pod_id, seconds, log):
        return self.runpod.start_watchdog(pod_id, seconds, log, parent_pid=os.getpid())

    def wait_ready(self, pod_id, seconds):
        if not self.runpod.wait_bootstrapped(pod_id, timeout_s=seconds):
            raise RuntimeError('Eval pod did not reach READY within its boot allowance')

    def teardown(self, pod_id):
        self.runpod.teardown(pod_id)

    def sweep_balance(self):
        pods = self.runpod.active_pods()
        balance = self.runpod.graphql('query { myself { clientBalance currentSpendPerHr } }')['myself']['clientBalance']
        return [str(p['id']) for p in pods], float(balance)

    def execute(self, argv, cwd, log, heartbeat, deadline):
        with log.open('ab') as output:
            process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    if time.time() >= deadline:
                        raise BudgetError('Owned pod lifetime deadline reached')
                    heartbeat()
                    try:
                        return process.wait(timeout=min(15, max(0.1, deadline - time.time())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)

    def verify_adapter(self, cfg, server, output):
        from huggingface_hub import hf_hub_download
        from src.infra.huggingface import hf_api, hf_token
        from src.infra.endpoints.vllm import SshExec
        from src.naming import to_local
        t = cfg['train']
        info = hf_api().model_info(t['adapter_repo'], files_metadata=True)
        revision = info.sha
        path = hf_hub_download(t['adapter_repo'], 'training_meta.json', revision=revision,
                               cache_dir=output / 'hf-cache', token=hf_token())
        meta = json.loads(Path(path).read_text())
        if (meta['dataset']['repo'], meta['dataset']['revision'], meta['base_model_revision'], meta['git_sha']) != (
            t['data_repo'], t['data_revision'], t['base_model_revision'], cfg['provision']['expected_commit']
        ) or int(meta['train_config']['seed']) != int(t['seed']):
            raise RuntimeError('Published adapter provenance does not match the requested training run')
        sibling = next(s for s in info.siblings if s.rfilename == 'adapter_model.safetensors')
        hub_hash = sibling.lfs.sha256
        remote = f'/root/work/output/train/{to_local(t["adapter_repo"])}/adapter/adapter_model.safetensors'
        local_hash = SshExec(server, port=8000)._ssh('sha256sum ' + shlex.quote(remote)).split()[0]
        if local_hash != hub_hash:
            raise RuntimeError('Published adapter checksum does not match the trained file')
        return {'repo': t['adapter_repo'], 'revision': revision, 'sha256': hub_hash, 'training_meta': meta}


def run(cfg, *, guard=None, backend=None, clock=time.time):
    validate_config(cfg)
    cfg = json.loads(json.dumps(cfg))
    for field in ('ledger', 'output_dir'):
        cfg[field] = str(Path(cfg[field]).resolve())
    cfg['provision']['root'] = str(Path(cfg['provision']['root']).resolve())
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'gpu_state.json'
    if state_path.exists():
        raise BudgetError('Job state already exists: inspect/reconcile it; never silently re-rent')
    guard = guard or BudgetGuard(cfg['ledger'])
    backend = backend or LiveBackend()
    p = cfg['provision']
    ceiling = float(p['hourly_ceiling'])
    lifetime = float(p['max_hours']) * 3600
    billing_lifetime = lifetime + float(p['teardown_grace_s'])
    reserved = ceiling * billing_lifetime / 3600
    state = {'config': cfg, 'started_at': clock(), 'reservation_usd': reserved,
             'status': 'preflight', 'pod_id': None, 'registered': False}
    watchdog = None
    allocated_at = None
    billing_start = None
    pod_id = None
    rate_breach = False

    def save():
        _atomic_json(state_path, state)

    def refresh():
        sync_path = Path(str(guard.path) + '.sync.json')
        with FileLock(str(guard.path) + '.sync.lock', timeout=90):
            status = guard.status()
            last = json.loads(sync_path.read_text())['attempted_at'] if sync_path.exists() else float('-inf')
            if clock() - status['observed_at'] >= 45 and clock() - last >= 45:
                _atomic_json(sync_path, {'attempted_at': clock()})
                guard.sync()
                status = guard.status()
            if status['refusal']:
                raise BudgetError(status['refusal'])

    backend.preflight(cfg)
    catalog = backend.catalogue_price(p['gpu'], p['cloud'])
    if catalog is None or not math.isfinite(float(catalog)) or float(catalog) <= 0:
        raise BudgetError('Provider catalogue did not return a usable GPU price')
    upper_rate = float(catalog) * p['count'] + float(p['storage_hourly_allowance'])
    if upper_rate > ceiling:
        raise BudgetError('Live catalogue plus storage allowance exceeds configured hourly ceiling')
    state['catalogue_gpu_hourly_price'] = float(catalog)
    refresh()
    if not guard.reserve(cfg['job_id'], reserved, kind='gpu')['created']:
        raise BudgetError('Reservation already exists; inspect previous allocation before renting')
    state['status'] = 'reserved'
    save()

    def on_provisioned(new_id):
        nonlocal pod_id, watchdog, allocated_at, billing_start, rate_breach
        if pod_id is not None or not new_id:
            raise RuntimeError('Expected exactly one nonempty provisioning receipt')
        # Ownership comes only from up's successful creation callback, never a name sweep.
        pod_id = str(new_id)
        allocated_at = clock()
        state.update(pod_id=pod_id, allocated_at=allocated_at, status='allocated')
        save()
        watchdog = backend.watchdog(pod_id, math.ceil(lifetime), output / 'parent-watchdog.log')
        record = backend.record(pod_id)
        if str(record.get('id')) != pod_id:
            raise RuntimeError('Provider record does not match the exact creation receipt')
        deadline = float((record.get('env') or {}).get('LASR_POD_DEADLINE', 'nan'))
        if not math.isfinite(deadline):
            raise BudgetError('Provisioned pod has no valid deadline')
        billing_start = deadline - lifetime  # up stamps its deadline BEFORE the create request
        actual_rate = float(record.get('costPerHr', 'nan'))
        known_rate = math.isfinite(actual_rate) and actual_rate > 0
        rate_breach = not known_rate or actual_rate + float(p['storage_hourly_allowance']) > ceiling
        registration_rate = max(ceiling, actual_rate + float(p['storage_hourly_allowance'])) if known_rate else ceiling
        try:
            guard.register_pod(cfg['job_id'], record, hourly_rate=registration_rate,
                               max_lifetime_s=billing_lifetime, started_at=billing_start)
        finally:
            state.update(status='registered', registered=pod_id in guard.status()['pods'], deadline=deadline,
                         billing_start=billing_start, provider_hourly_rate=actual_rate if known_rate else None)
            save()
        if not known_rate:
            with guard._transaction() as ledger:
                ledger['blocked'] = 'Provisioned RunPod price is unknown; manual billing reconciliation required'
        if rate_breach:
            raise BudgetError('Provisioned price is unknown or exceeds the reserved hourly ceiling')

    try:
        state['up_result'] = backend.up(cfg, on_provisioned)
        if not pod_id or not state['registered']:
            raise RuntimeError('Provisioning completed without a registered creation receipt')
        if cfg['mode'] == 'eval':
            backend.wait_ready(pod_id, min(float(p['boot_timeout_s']), max(1, state['deadline'] - clock())))
        record = backend.record(pod_id)
        ip, port = record.get('publicIp'), (record.get('portMappings') or {}).get('22')
        if not ip or not port:
            raise RuntimeError('Ready pod does not expose a usable SSH endpoint')
        server = f'root@{ip}:{port}'
        state.update(status='running', server=server)
        argv = command(cfg, server, f'/root/work/{output.name}-train.log')
        state['command_argv'] = argv
        save()
        print('>>> guarded GPU command: ' + shlex.join(argv), flush=True)
        exit_code = backend.execute(argv, str(Path.cwd()), output / 'command.log', refresh, state['deadline'])
        state['exit_code'] = exit_code
        save()
        if exit_code:
            raise RuntimeError(f'GPU driver exited with code {exit_code}; see {output / "command.log"}')
        if cfg['mode'] == 'train':
            state['adapter'] = backend.verify_adapter(cfg, server, output)
        state['status'] = 'completed'
        save()
        return state
    except BaseException as error:
        state.update(status='failed', error_type=type(error).__name__)
        if not pod_id:
            state['allocation_ambiguous'] = True
        save()
        raise
    finally:
        if pod_id:
            try:
                backend.teardown(pod_id)
                active_ids, balance = backend.sweep_balance()
                if pod_id in active_ids:
                    raise BudgetError('Owned pod still appears in the final account sweep')
                state.update(terminated_at=clock(), account_pods_after=active_ids, provider_balance_after=balance)
                if state['registered']:
                    guard.confirm_terminated(pod_id, active_ids=active_ids, provider_balance=balance,
                                             confirmation='repo teardown plus final account sweep and balance')
                # An unobserved start/rate or ceiling breach retains the reservation for
                # manual reconciliation; do not pretend an unknown invoice is bounded.
                if state['registered'] and not rate_breach:
                    charged_upper = ceiling * max(0, clock() - billing_start) / 3600
                    guard.settle(cfg['job_id'], charged_upper,
                                 confirmation=f'verified termination {pod_id}; elapsed lifetime at reserved hourly ceiling')
                    state['settled_upper_usd'] = charged_upper
                else:
                    state['settlement_pending'] = True
                save()
                if watchdog is not None:
                    watchdog.terminate()
                    watchdog.wait(timeout=10)
            except BaseException as cleanup_error:
                state.update(status='cleanup_failed', cleanup_error_type=type(cleanup_error).__name__, settlement_pending=True)
                save()
                # Keep the independent watchdog running when any teardown evidence fails.
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    print(json.dumps(run(cfg), indent=2))


if __name__ == '__main__':
    main()
