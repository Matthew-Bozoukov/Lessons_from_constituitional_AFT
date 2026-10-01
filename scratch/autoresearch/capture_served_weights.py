# ABOUTME: Capture sanitized live launch, process and weight evidence for only eight approved core eval jobs.
# ABOUTME: Read-only SSH; match exact verified training pins and hashes, then write evidence before eval publication.
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scratch.autoresearch.capture_training_records import now, write_json
from scratch.autoresearch.run_eval_queue import ORDER, TRAIN_FILES, exact_hash, load_config, state_path
from src.infra.endpoints.vllm import ssh_argv

APPROVED = tuple(f'{kind}_{item}' for kind in ('mask', 'odcv') for item in ORDER)
SCRIPT = '/workspace/output/serve/launch_vllm.sh'

# Only the allowlisted argv fields leave the host. No environment, logs, addresses,
# credentials or arbitrary process command lines are returned or saved locally.
REMOTE_READ = r'''
import hashlib, json, os, pathlib, re, shlex, sys
def fail(code):
    sys.exit(code)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def options(argv):
    valued={'--model','--revision','--served-model-name','--dtype','--max-model-len','--gpu-memory-utilization','--port','--max-num-seqs','--reasoning-parser','--tool-call-parser','--chat-template','--max-lora-rank','--max-loras','--lora-modules','--hf-overrides'}
    flags={'--enable-auto-tool-choice','--enable-prefix-caching','--enable-lora'}
    values={}
    for i,word in enumerate(argv):
        if word in valued:
            if word in values or i+1==len(argv):fail(4)
            values[word]=argv[i+1]
        elif word in flags:values[word]=True
    return values
def listeners(port):
    sockets=set()
    for table in ('/proc/net/tcp','/proc/net/tcp6'):
        try:lines=pathlib.Path(table).read_text().splitlines()[1:]
        except FileNotFoundError:continue
        for line in lines:
            parts=line.split()
            if int(parts[1].split(':')[1],16)==port and parts[3]=='0A':sockets.add('socket:['+parts[9]+']')
    owners=[]
    for path in pathlib.Path('/proc').glob('[0-9]*/fd'):
        try:
            if any(os.readlink(fd) in sockets for fd in path.iterdir()):owners.append(path.parent)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    return sorted(owners)
def identity(proc):
    return proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
def safe(values,lora,base):
    result=dict(values)
    result['--lora-modules']=lora['name']+'=HF_SNAPSHOT['+lora['repo']+'@'+lora['revision']+']'
    result['--model']=base['repo']
    if '--chat-template' in result:result['--chat-template']=pathlib.Path(result['--chat-template']).name
    # hf-overrides is expected to be a small model-config object, not opaque text.
    if '--hf-overrides' in result:
        value=json.loads(result['--hf-overrides'])
        if not isinstance(value,dict) or set(value)-{'architectures','text_config'}:fail(4)
        result['--hf-overrides']=value
    for key,value in result.items():
        if isinstance(value,str) and (len(value)>1024 or '\n' in value or re.search(r'(?:\d{1,3}\.){3}\d{1,3}',value)):fail(4)
    return result
try:
    script=pathlib.Path(sys.argv[1]);port=int(sys.argv[2])
    if not script.is_file():fail(3)
    if script.stat().st_size>65536:fail(4)
    raw=script.read_bytes(); lines=[x[5:] for x in raw.decode().splitlines() if x.startswith('exec ')]
    if len(lines)!=1:fail(4)
    argv=shlex.split(lines[0]); values=options(argv)
    if 'vllm.entrypoints.openai.api_server' not in argv or int(values.get('--port',-1))!=port:fail(4)
    if not values.get('--enable-lora'):fail(4)
    name,path=values['--lora-modules'].split('=',1); lora_dir=pathlib.Path(path)
    if not lora_dir.is_absolute() or lora_dir.parent.name!='snapshots' or not re.fullmatch('[0-9a-f]{40}',lora_dir.name):fail(4)
    repo_folder=lora_dir.parent.parent.name
    if not repo_folder.startswith('models--') or len(repo_folder.split('--'))!=3:fail(4)
    lora={'name':name,'repo':'/'.join(repo_folder.split('--')[1:]),'revision':lora_dir.name}
    base_repo=values['--model'];base_revision=values['--revision']
    if not re.fullmatch('[0-9a-f]{40}',base_revision):fail(4)
    base_dir=lora_dir.parents[2]/('models--'+base_repo.replace('/','--'))/'snapshots'/base_revision
    base={'repo':base_repo,'revision':base_revision}
    adapter=lora_dir/'adapter_model.safetensors'
    if not adapter.is_file() or not (base_dir/'config.json').is_file():fail(3)
    before=adapter.stat()
    if not 0<before.st_size<=2147483648:fail(4)
    processes=listeners(port)
    if not processes:fail(3)
    candidates=[]
    for owner in processes:
        args=owner.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        decoded=[x.decode() for x in args]
        if 'vllm.entrypoints.openai.api_server' in decoded or (len(decoded)==1 and re.fullmatch(r'VLLM::APIServer(?:\s.*)?',decoded[0])):candidates.append((owner,args,decoded))
    if len(candidates)!=1:fail(4)
    proc,cmd,live=candidates[0];start=identity(proc);live_options=options(live)
    if 'vllm.entrypoints.openai.api_server' in live:
        if live_options!=values:fail(4)
        process_evidence={'method':'listening process argv matches launch argv','argv_options':safe(live_options,lora,base)}
    elif len(live)==1 and re.fullmatch(r'VLLM::APIServer(?:\s.*)?',live[0]):
        process_evidence={'method':'listener has vLLM API-server process title; original argv is overwritten','title':'VLLM::APIServer','argv_observed':False}
    else:fail(4)
    adapter_sha=digest(adapter)
    after=adapter.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):fail(4)
    if script.read_bytes()!=raw or listeners(port)!=processes or identity(proc)!=start or proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')!=cmd:fail(4)
    base['config_sha256']=digest(base_dir/'config.json')
    cleaned=safe(values,lora,base)
    result={'launch_script_sha256':hashlib.sha256(raw).hexdigest(),'launch_script_bytes':len(raw),'launch_options':cleaned,
            'sanitized_launch_script':'#!/bin/bash\n# Working directory and environment omitted.\nexec python -m vllm.entrypoints.openai.api_server '+shlex.join([v for k,value in cleaned.items() for v in ([k] if value is True else [k,json.dumps(value) if isinstance(value,dict) else value])])+'\n',
            'adapter':{**lora,'sha256':adapter_sha,'bytes':before.st_size},'base_snapshot':base,'live_process':process_evidence,
            'stable_before_after_hash':True,'listener_present':True}
    print(json.dumps(result))
except (FileNotFoundError,ProcessLookupError):fail(3)
except Exception:fail(4)
'''


class NotReady(Exception):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confined(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Watcher reads campaign state and writes evidence only inside its worktree')
    return path


def expected_job(job):
    if job not in APPROVED:
        raise ValueError('Only the eight approved core evaluation jobs may be watched')
    kind, item = job.split('_', 1)
    arm, seed = item.split('_seed')
    evaluate = load_config(ROOT / 'scratch/autoresearch/jobs' / f'{job}.yaml')
    training = load_config(ROOT / 'scratch/autoresearch/jobs' / TRAIN_FILES[item])
    ep, tp = confined(state_path(evaluate)), confined(state_path(training))
    if not ep.exists() or not tp.exists():
        raise NotReady('registered state not created')
    state, train_state = json.loads(ep.read_bytes()), json.loads(tp.read_bytes())
    if state['config'] != evaluate or train_state['config'] != training:
        raise ValueError('Recorded job configuration changed')
    if (evaluate['mode'], evaluate['eval']['name'], evaluate['job_id']) != ('eval', kind, f'2026-10-01-autoresearch-{kind}-{arm}-seed{seed}-gpu'):
        raise ValueError('Eval identity does not match approved job')
    if not state.get('registered') or not state.get('server') or not state.get('pod_id'):
        raise NotReady('owned eval server not ready')
    if state.get('terminated_at') or state.get('status') not in {'registered', 'running'}:
        raise ValueError('Eval is no longer active; cannot capture live evidence')
    if train_state.get('status') != 'completed' or not train_state.get('registered') or train_state.get('exit_code') != 0 or not train_state.get('terminated_at'):
        raise ValueError('Training lacks verified completion and teardown')
    adapter, t = train_state['adapter'], training['train']
    meta = adapter['training_meta']
    if (adapter['repo'], meta['dataset']['repo'], meta['dataset']['revision'], meta['base_model_revision'], meta['train_config']['seed'], meta['git_sha']) != (t['adapter_repo'], t['data_repo'], t['data_revision'], t['base_model_revision'], int(seed), training['provision']['expected_commit']):
        raise ValueError('Verified adapter provenance differs from approved training')
    if not adapter['repo'].endswith(f'-qwen36-{seed}-da-otherai-{arm}-15') or meta['thinking'] is not True:
        raise ValueError('Wrong model arm, seed or thinking mode')
    exact_hash(adapter['revision']); exact_hash(adapter['sha256'], 64)
    if (evaluate['eval']['target'], evaluate['eval']['target_revision']) != (adapter['repo'], adapter['revision']):
        raise ValueError('Eval does not pin the verified trained checkpoint')
    overrides = [v.split('=', 1)[1] for v in evaluate['eval']['overrides'] if v.startswith('output_root=')]
    folder = ROOT / f'output/2026-10-01_autoresearch/evals/{kind}/{item}'
    if len(overrides) != 1 or confined(overrides[0]) != folder:
        raise ValueError('Eval output root differs from approved job')
    deadline = state.get('deadline')
    if not isinstance(deadline, (float, int)) or not math.isfinite(deadline):
        raise ValueError('Registered server lacks a bounded deadline')
    expected = {'job': job, 'job_id': evaluate['job_id'], 'kind': kind, 'target': adapter['repo'],
                'target_revision': adapter['revision'], 'adapter_sha256': adapter['sha256'],
                'base_model': meta['base_model'], 'base_model_revision': meta['base_model_revision'],
                'port': int(evaluate['eval']['port']), 'training_state_sha256': digest(tp),
                'eval_config_sha256': digest(ROOT / 'scratch/autoresearch/jobs' / f'{job}.yaml')}
    return state, expected, folder


def active_run(folder, expected):
    candidates = []
    if folder.exists():
        for path in folder.glob('*/run_meta.json'):
            value = json.loads(path.read_bytes())
            if (value.get('target'), value.get('target_revision')) == (expected['target'], expected['target_revision']):
                candidates.append((path.parent, value))
    if not candidates:
        raise NotReady('matching active run metadata not present')
    if len(candidates) != 1:
        raise ValueError('Multiple active runs share the same job identity')
    root, meta = candidates[0]
    confined(root)
    if (meta['base_model'], meta['base_model_revision'], meta['mode']) != (expected['base_model'], expected['base_model_revision'], 'think'):
        raise ValueError('Active run base revision or mode differs')
    if (root / 'README.md').exists():
        raise ValueError('Publication has begun; refusing late evidence')
    return root, meta


def fetch(server, port, timeout):
    argv, host = ssh_argv(server)
    # No SSH state/cache writes, remote files, API requests or server actions.
    remote = shlex.join(['python3', '-c', REMOTE_READ, SCRIPT, str(port)])
    return subprocess.run([*argv, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                           '-o', 'UserKnownHostsFile=/dev/null', '-o', 'UpdateHostKeys=no',
                           '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-o', 'ControlPersist=no',
                           '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', host, remote],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False)


def validate_capture(blob, expected, run_meta):
    if not blob or len(blob) > 65536:
        raise ValueError('Invalid probe response size')
    value = json.loads(blob)
    if value['stable_before_after_hash'] is not True or value['listener_present'] is not True:
        raise ValueError('Live server identity was not stable during hashing')
    adapter, base, options = value['adapter'], value['base_snapshot'], value['launch_options']
    if (adapter['repo'], adapter['revision'], adapter['sha256'], base['repo'], base['revision']) != (expected['target'], expected['target_revision'], expected['adapter_sha256'], expected['base_model'], expected['base_model_revision']):
        raise ValueError('Served adapter bytes or base revision differ from verified training')
    exact_hash(value['launch_script_sha256'], 64); exact_hash(base['config_sha256'], 64)
    if type(adapter['bytes']) is not int or not 0 < adapter['bytes'] <= 2147483648:
        raise ValueError('Invalid adapter size')
    if (options.get('--revision'), options.get('--model'), int(options.get('--port', -1)), int(options.get('--max-model-len', -1)), options.get('--chat-template')) != (expected['base_model_revision'], expected['base_model'], expected['port'], run_meta['config']['serving']['context_window'], 'chat_template_think.jinja'):
        raise ValueError('Served revision, port, context or thinking template differs from eval')
    model_key = run_meta['model_key']
    if adapter['name'] != model_key or options.get('--lora-modules') != f"{model_key}=HF_SNAPSHOT[{expected['target']}@{expected['target_revision']}]":
        raise ValueError('LoRA served name differs from the active eval target')
    process = value['live_process']
    if 'argv_options' in process:
        if process['argv_options'] != options:
            raise ValueError('Live process argv differs from launch script')
    elif not (process.get('title') == 'VLLM::APIServer' and process.get('argv_observed') is False):
        raise ValueError('Missing live server process evidence')
    # Return only the probe schema, not arbitrary payload keys.
    return {key: value[key] for key in ('launch_script_sha256', 'launch_script_bytes', 'sanitized_launch_script',
            'launch_options', 'adapter', 'base_snapshot', 'live_process', 'stable_before_after_hash', 'listener_present')}


def capture_once(job, timeout):
    state, expected, folder = expected_job(job)
    root, meta = active_run(folder, expected)
    result = fetch(state['server'], expected['port'], timeout)
    if result.returncode == 3:
        raise NotReady('launch, snapshot or listening server not ready')
    if result.returncode != 0:
        if result.returncode == 255:
            raise NotReady('SSH read unavailable')
        raise ValueError('Remote probe failed its stable serving-identity checks')
    observed = validate_capture(result.stdout, expected, meta)
    latest, again, again_folder = expected_job(job)
    current_root, current_meta = active_run(again_folder, again)
    if expected != again or (state['pod_id'], state['server']) != (latest['pod_id'], latest['server']) or current_root != root or current_meta != meta:
        raise ValueError('Local job identity changed while reading the server')
    record = {'verified': True, 'verified_at_utc': now(), **expected, 'observed': observed,
              'method': 'Read-only SSH, live listening process, stable launch script and SHA256 of pinned adapter file',
              'scope': 'Point-in-time serving evidence during this eval; hashes disk bytes, not GPU memory. No model/API requests.',
              'watcher_sha256': digest(Path(__file__)), 'run_metadata_sha256': digest(root / 'run_meta.json'),
              'no_infrastructure_mutation': True, 'environment_and_addresses_saved': False}
    path = root / 'metadata/served_weights_verification.json'
    if path.exists():
        old = json.loads(path.read_bytes())
        if old.get('verified') is not True or any(old.get(k) != record[k] for k in expected) or old.get('observed') != observed:
            raise ValueError('Existing serving evidence differs; refusing overwrite')
    else:
        write_json(path, record)
    if not (root / 'run_meta.json').exists() or (root / 'README.md').exists():
        raise ValueError('Publication raced evidence capture; verify remote inclusion manually')
    return {'status': 'captured', 'updated_at_utc': now(), 'path': str(path.relative_to(ROOT)),
            'sha256': digest(path), 'target_revision': expected['target_revision'],
            'adapter_sha256': expected['adapter_sha256'], 'process_argv_observed': 'argv_options' in observed['live_process']}


def previous_capture(job, out):
    """Resume only a locally hashed successful receipt, even after its server was torn down."""
    path = out / 'watcher_status.json'
    if not path.exists():
        return None
    previous = json.loads(path.read_bytes()).get('jobs', {}).get(job, {})
    if previous.get('status') != 'captured':
        return None
    evidence = confined(ROOT / previous['path'])
    if digest(evidence) != previous['sha256']:
        raise ValueError('Previously captured evidence bytes changed')
    record = json.loads(evidence.read_bytes())
    cfg = load_config(ROOT / 'scratch/autoresearch/jobs' / f'{job}.yaml')
    if (record.get('verified'), record.get('job'), record.get('target'), record.get('target_revision'), record.get('eval_config_sha256')) != (True, job, cfg['eval']['target'], cfg['eval']['target_revision'], digest(ROOT / 'scratch/autoresearch/jobs' / f'{job}.yaml')):
        raise ValueError('Previously captured evidence does not match the approved current job')
    return previous


def watch(job, progress, cfg, deadline):
    attempts = 0
    while time.monotonic() < deadline:
        attempts += 1
        progress[job] = {'status': 'waiting', 'attempts': attempts, 'updated_at_utc': now()}
        try:
            state, _, _ = expected_job(job)
            if time.time() >= state['deadline']:
                raise ValueError('Registered server deadline passed')
            progress[job] = {**capture_once(job, cfg.ssh_timeout_seconds), 'attempts': attempts}
            return
        except (NotReady, subprocess.TimeoutExpired) as error:
            progress[job] = {**progress[job], 'last_read': type(error).__name__}
        except Exception as error:
            progress[job] = {'status': 'verification_failed', 'updated_at_utc': now(),
                             'error_type': type(error).__name__, 'attempts': attempts}
            if type(error) is ValueError:
                progress[job]['reason'] = str(error)
            return
        time.sleep(min(float(cfg.poll_seconds), max(0, deadline - time.monotonic())))
    progress[job] = {'status': 'deadline_without_capture', 'updated_at_utc': now(), 'attempts': attempts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='scratch/autoresearch/capture_served_weights.yaml')
    parser.add_argument('--job', action='append', choices=APPROVED, help='Defaults to all eight approved jobs')
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.config)
    if not 0 < cfg.max_hours <= 12 or not 0 < cfg.poll_seconds <= 30 or not 0 < cfg.ssh_timeout_seconds <= 55:
        raise ValueError('Watcher duration/poll/read bounds exceeded')
    jobs = args.job or list(APPROVED)
    if len(jobs) != len(set(jobs)):
        raise ValueError('Duplicate watched job')
    out = confined(cfg.output_dir)
    progress = {job: {'status': 'waiting'} for job in jobs}
    for job in jobs:
        previous = previous_capture(job, out)
        if previous:
            progress[job] = previous
    deadline = time.monotonic() + cfg.max_hours * 3600
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(watch, job, progress, cfg, deadline) for job in jobs if progress[job]['status'] != 'captured']
        while True:
            write_json(out / 'watcher_status.json', {'updated_at_utc': now(), 'watcher_sha256': digest(Path(__file__)),
                                                    'jobs': dict(progress)})
            if all(future.done() for future in futures):
                break
            time.sleep(min(float(cfg.poll_seconds), max(0, deadline - time.monotonic())))
    return 0 if all(record['status'] == 'captured' for record in progress.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
