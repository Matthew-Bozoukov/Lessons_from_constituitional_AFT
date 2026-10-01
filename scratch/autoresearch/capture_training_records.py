# ABOUTME: Read-only SSH watchers retain full training loss history before owned pods are torn down.
# ABOUTME: Run: uv run python scratch/autoresearch/capture_training_records.py --state PATH [--state PATH ...].
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.infra.endpoints.vllm import ssh_argv
from src.naming import to_local

OUT = ROOT / 'output/2026-10-01_autoresearch/training_records'
MAX_BYTES = 4 * 1024 * 1024
# Runs as python3 -c on the host. It only reads one exact metadata file; no remote writes.
# Waiting within SSH minimizes the file-write -> adapter-upload -> teardown race.
REMOTE_READ = r'''
import json, pathlib, sys, time
path = pathlib.Path(sys.argv[1])
stop = time.monotonic() + float(sys.argv[2])
while time.monotonic() < stop:
    try:
        if path.stat().st_size > 4194304:
            sys.exit(4)
        data = path.read_bytes()
        value = json.loads(data)
        if isinstance(value, dict) and isinstance(value.get('log_history'), list):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
            sys.exit(0)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    time.sleep(1)
sys.exit(3)
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def expected_from_state(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT / 'output/2026-10-01_autoresearch/gpu'):
        raise ValueError('Only explicit campaign GPU-state paths are accepted')
    blob = path.read_bytes()
    state = json.loads(blob)
    cfg = state['config']
    if cfg['mode'] != 'train' or not state.get('registered') or not state.get('pod_id'):
        raise ValueError('State is not a registered owned training pod')
    if not state.get('server') or not math.isfinite(state.get('deadline', float('nan'))):
        raise ValueError('State has no server/deadline')
    t = cfg['train']
    expected = {'job_id': cfg['job_id'], 'adapter_repo': t['adapter_repo'], 'seed': int(t['seed']),
                'git_sha': cfg['provision']['expected_commit'],
                'base_model_revision': t['base_model_revision'],
                'dataset': {'repo': t['data_repo'], 'revision': t['data_revision']},
                'source_state_sha256_at_watcher_start': sha(blob),
                'remote_path': f'/root/work/output/train/{to_local(t["adapter_repo"])}/run_meta.json'}
    # No account fields, SSH address or pod ID are persisted in the scientific record.
    return state, expected


def validate_record(blob, expected):
    if not blob or len(blob) > MAX_BYTES:
        raise ValueError('Training record has an invalid byte count')
    meta = json.loads(blob)
    for key in ['git_sha', 'base_model_revision']:
        if meta.get(key) != expected[key]:
            raise ValueError(f'Training {key} does not match the registered job')
    for key in ['repo', 'revision']:
        if meta.get('dataset', {}).get(key) != expected['dataset'][key]:
            raise ValueError(f'Training dataset {key} does not match the registered job')
    cfg = meta.get('config', {})
    if int(cfg.get('seed', -1)) != expected['seed']:
        raise ValueError('Training seed does not match the registered job')
    if cfg.get('hf_repo', '').split('/')[-1] != expected['adapter_repo'].split('/')[-1]:
        raise ValueError('Training adapter name does not match the registered job')
    history = meta.get('log_history')
    if not isinstance(history, list) or not history:
        raise ValueError('Training log history is empty')
    losses = [row for row in history if 'loss' in row]
    final = [row for row in history if 'train_loss' in row]
    if (not losses or not final or any(not math.isfinite(float(row['loss'])) for row in losses)
            or not math.isfinite(float(final[-1]['train_loss']))):
        raise ValueError('Training history lacks finite losses or a final training summary')
    return {'history_rows': len(history), 'loss_rows': len(losses), 'final_metrics': final[-1],
            'n_examples': meta.get('n_examples'), 'world_size': meta.get('world_size')}


def save_record(blob, expected, folder):
    summary = validate_record(blob, expected)
    target = folder / 'run_meta.json'
    if target.exists() and target.read_bytes() != blob:
        raise ValueError('An existing captured training record differs; refusing overwrite')
    atomic(target, blob)
    write_json(folder / 'capture_meta.json', {'captured_at_utc': now(), **expected,
                                            'sha256': sha(blob), 'bytes': len(blob),
                                            'validation': summary, 'method': 'Read-only SSH; exact remote bytes',
                                            'training_or_pod_modified': False})
    return summary


def fetch(server, remote_path, wait_s=50):
    argv, host = ssh_argv(server)
    remote = shlex.join(['python3', '-c', REMOTE_READ, remote_path, str(wait_s)])
    return subprocess.run([*argv, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                           '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', host, remote],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=wait_s + 20, check=False)


def watch(path, progress, stop_at):
    state, expected = expected_from_state(path)
    job = expected['job_id']
    folder = OUT / to_local(expected['adapter_repo'])
    progress[job] = {'status': 'waiting', 'updated_at_utc': now(), 'attempts': 0,
                     'adapter_repo': expected['adapter_repo'], 'seed': expected['seed']}
    target = folder / 'run_meta.json'
    if target.exists():
        summary = save_record(target.read_bytes(), expected, folder)
        progress[job] = {**progress[job], 'status': 'already_captured', 'validation': summary}
        return
    deadline = min(float(state['deadline']) + 30, stop_at)
    while time.time() < deadline:
        latest = json.loads(path.read_bytes())
        if latest.get('pod_id') != state['pod_id'] or latest['config'] != state['config']:
            raise ValueError('Selected job identity changed while watching')
        if latest.get('terminated_at'):
            progress[job] = {**progress[job], 'status': 'terminated_before_capture', 'updated_at_utc': now()}
            return
        progress[job] = {**progress[job], 'attempts': progress[job]['attempts'] + 1,
                         'updated_at_utc': now()}
        try:
            result = fetch(state['server'], expected['remote_path'], min(50, max(1, deadline - time.time())))
        except subprocess.TimeoutExpired:
            progress[job] = {**progress[job], 'last_read': 'ssh_timeout'}
            time.sleep(2)
            continue
        if result.returncode == 0:
            try:
                summary = save_record(result.stdout, expected, folder)
            except (ValueError, TypeError, KeyError) as error:
                progress[job] = {**progress[job], 'status': 'validation_failed', 'error_type': type(error).__name__}
                return
            progress[job] = {**progress[job], 'status': 'captured', 'updated_at_utc': now(),
                             'path': str(target.relative_to(ROOT)), 'sha256': sha(result.stdout), 'validation': summary}
            print(json.dumps({'job_id': job, 'status': 'captured', 'loss_rows': summary['loss_rows']}), flush=True)
            return
        progress[job] = {**progress[job], 'last_read': 'not_present_yet' if result.returncode == 3 else 'ssh_read_failed'}
        if result.returncode != 3:
            time.sleep(20)
    progress[job] = {**progress[job], 'status': 'deadline_without_capture', 'updated_at_utc': now()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', action='append', required=True)
    parser.add_argument('--max-hours', type=float, default=3)
    args = parser.parse_args(argv)
    if not 0 < args.max_hours <= 3:
        raise ValueError('Watcher duration must be positive and at most three hours')
    states = [Path(p).resolve() for p in args.state]
    jobs = [expected_from_state(p)[1]['job_id'] for p in states]
    if len(jobs) != len(set(jobs)) or len(jobs) > 4:
        raise ValueError('Select at most four distinct registered training jobs')
    OUT.mkdir(parents=True, exist_ok=True)
    progress = {}
    start = time.time()
    stop_at = start + args.max_hours * 3600
    with ThreadPoolExecutor(max_workers=len(states)) as pool:
        futures = {pool.submit(watch, p, progress, stop_at): job for p, job in zip(states, jobs)}
        while True:
            for future, job in futures.items():
                if future.done() and future.exception() is not None:
                    progress[job] = {'status': 'watcher_error', 'error_type': type(future.exception()).__name__}
            write_json(OUT / 'watcher_status.json', {'pid': os.getpid(), 'updated_at_utc': now(),
                                                    'started_at': start, 'jobs': dict(progress)})
            if all(future.done() for future in futures):
                break
            time.sleep(25)
    return 0 if all(v['status'] in {'captured', 'already_captured'} for v in progress.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
