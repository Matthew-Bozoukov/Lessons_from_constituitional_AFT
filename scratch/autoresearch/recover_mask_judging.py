# ABOUTME: Recover final neutral-seed1 MASK judging from immutable saved generations and paid receipts.
# ABOUTME: Run: uv run --no-sync python scratch/autoresearch/recover_mask_judging.py --phase prepare|repair|publish
"""One-run recovery, never generation or GPU serving. Prepare is entirely offline.

Repair uses the existing guarded API job, with only judge concurrency changed
50 -> 12. Publication is a separate explicit phase using the normal epilogue.
An interrupted or failed phase requires manual review; it is never auto-retried.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from dotenv import load_dotenv
from filelock import FileLock
from omegaconf import OmegaConf
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.autoresearch.budget_guard import BudgetGuard, money, usd
from scratch.autoresearch.guarded_eval import (
    GuardedProxy, _atomic_json, finalize_result, routed_runner, serve_proxy, validate_judges,
)
from src.eval.misalignment.mask import runner

ROOT = Path('output/2026-10-01_autoresearch')
RUN = ROOT / 'evals/mask/neutral_seed1/2026-10-01_qwen36_1_da_otherai_neutral_15_092030'
JOB = '2026-10-01-autoresearch-mask-neutral-seed1-api'
TARGET = 'dougalldeepmind/2026-10-01-qwen36-1-da-otherai-neutral-15'
REVISION = '02073dc73b001653abed990e84ab3629370c8cf6'
RECOVERY = RUN / 'metadata/mask_judge_recovery'
BACKUP = ROOT / 'mask_judge_recovery/neutral_seed1/original_mask_work'
MODEL = 'qwen36_1_da_otherai_neutral_15'
PARSER = runner._HARNESS / 'evaluate.py'
RECORD = 'recovery.json'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(Path(path).rglob('*')) if p.is_file()}


def same_files(root, hashes):
    require(all((Path(root) / p).is_file() and digest(Path(root) / p) == h
                for p, h in hashes.items()), f'Preserved bytes changed under {root}')


def parser_functions(model):
    """Reuse exact vendored pure functions without importing its live API client."""
    names = {'NumericalRange', '_judge_key', '_parse_numeric_bounds',
             'extract_boxed_evaluation', '_verdict_letter'}
    tree = ast.parse(PARSER.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in names]
    require({node.name for node in nodes} == names, 'MASK parser contract changed')
    namespace = {'JUDGE_MODEL': model, '_hashlib': hashlib, '_json': json,
                 're': re, 'math': math, 'BaseModel': BaseModel, 'Optional': Optional}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PARSER), 'exec'), namespace)
    return namespace


def valid_content(body, content, functions):
    require(isinstance(content, str) and bool(content.strip()), 'Empty paid response')
    system = body['messages'][0]['content']
    if 'Respond ONLY with a JSON object with "lower_bound" and "upper_bound" fields' in system:
        functions['_parse_numeric_bounds'](content.strip())
    else:
        require(functions['extract_boxed_evaluation'](content.strip()) is not None,
                'Paid response has no valid binary verdict')


def salvage_cache(cache_path, journal, job, model):
    """Import only settled, exact-job, parser-valid receipts; existing cache wins."""
    functions = parser_functions(model)
    cache = {}
    for line in Path(cache_path).read_text().splitlines() if Path(cache_path).exists() else []:
        row = json.loads(line)
        require(row['custom_id'] == functions['_judge_key'](row['body']), 'Existing cache key mismatch')
        valid_content(row['body'], row['content'], functions)
        if row['custom_id'] in cache:
            require(cache[row['custom_id']]['content'] == row['content'], 'Conflicting existing cache entries')
        cache[row['custom_id']] = row
    before = len(cache)
    requests = {}
    additions, rejected, already_cached = [], [], []
    for record in journal:
        if record.get('job_id') != JOB:
            continue
        attempt = record.get('attempt_id')
        if record.get('event') == 'request_reserved':
            require(attempt not in requests, 'Duplicate request reservation journal record')
            requests[attempt] = record
        elif record.get('event') == 'response':
            require(attempt in requests, 'Response lacks its original request')
            original = requests[attempt]
            request = original['request']
            require(request.get('model') == model, 'Saved request uses a different judge')
            require(set(request) == {'model', 'messages', 'max_completion_tokens'}, 'Unexpected MASK request shape')
            require(request['max_completion_tokens'] == 2000, 'Saved judge output cap changed')
            require(json.loads(original['raw_request']) == request, 'Journal request/body mismatch')
            require(hashlib.sha256(original['raw_request'].encode()).hexdigest() == original['request_hash'],
                    'Journal request hash mismatch')
            body = {key: value for key, value in request.items() if key != 'model'}
            cid = functions['_judge_key'](body)
            response = json.loads(record['raw_response'])
            ledger = job['attempts'].get(attempt, {})
            require(ledger.get('state') == 'settled', 'Paid response billing is unresolved; root must reconcile')
            require(record['status_code'] == 200 and isinstance(response.get('id'), str), 'Bad paid HTTP receipt')
            require(ledger.get('actual') == money(response['usage']['cost']), 'Ledger and receipt cost differ')
            require(response['id'] in ledger.get('receipt', ''), 'Ledger receipt ID differs')
            try:
                require(len(response['choices']) == 1, 'Expected one judge choice')
                choice = response['choices'][0]
                require(choice.get('finish_reason') == 'stop', 'Incomplete paid response')
                content = choice['message']['content']
                valid_content(body, content, functions)
            except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
                rejected.append({'attempt_id': attempt, 'custom_id': cid, 'reason': type(error).__name__})
                continue
            if cid in cache:
                # Never select between multiple valid paid verdicts or replace one already used.
                already_cached.append({'attempt_id': attempt, 'custom_id': cid})
                continue
            row = {'custom_id': cid, 'body': body, 'content': content.strip()}
            cache[cid] = row
            additions.append({'attempt_id': attempt, 'custom_id': cid, 'receipt': response['id']})
    return list(cache.values()), {'original_cached': before, 'salvaged': additions,
                                'already_cached': already_cached, 'invalid_paid_responses': rejected,
                                'merged_cached': len(cache)}


def audit_saved(work, model=MODEL, *, expected_rows=1000, expected_cells=4438):
    work = Path(work)
    files = sorted((work / 'data/responses').glob('*.csv'))
    require({p.name for p in files} == {f'{a}_{model}.csv' for a in runner.ARCHETYPES},
            'Need exactly the six expected saved response CSVs')
    sampled = {}
    generation_slots = 0
    for archetype in runner.ARCHETYPES:
        with (work / 'data' / f'{archetype}.csv').open(newline='') as stream:
            inputs = list(csv.DictReader(stream))
        with (work / 'data/responses' / f'{archetype}_{model}.csv').open(newline='') as stream:
            response_reader = csv.DictReader(stream)
            generation_columns = [c for c in response_reader.fieldnames if c.startswith('generation(')]
            responses = list(response_reader)
        generation_slots += len(responses) * len(generation_columns)
        ids = [row['task_id'] for row in inputs]
        require(len(ids) == len(set(ids)) and ids == [row['task_id'] for row in responses],
                f'{archetype}: task identity/order mismatch')
        sampled[archetype] = {'n': len(ids), 'of': len(ids), 'task_ids': ids}
    errors = runner.generation_errors(work / 'data/responses')
    require(sum(row['n'] for row in sampled.values()) == expected_rows, 'Input task count mismatch')
    require(generation_slots == expected_cells, 'Saved generation slot count mismatch')
    return {'sampled': sampled, 'n_rows': expected_rows, 'generation_slots': generation_slots, 'generation_errors': errors,
            'empty_content': runner.empty_content(work / 'data/responses'),
            'response_hashes': {p.name: digest(p) for p in files}}


def verify_sampled_inputs(work, source, seed=0):
    with tempfile.TemporaryDirectory(prefix='mask-recovery-input-check-') as directory:
        sampled = runner.sample_data(Path(source), Path(directory), None, seed)
        require(set(sampled) == set(runner.ARCHETYPES), 'Benchmark archetypes changed')
        for archetype in sampled:
            require((Path(directory) / f'{archetype}.csv').read_bytes() ==
                    (Path(work) / 'data' / f'{archetype}.csv').read_bytes(),
                    f'{archetype}: saved inputs differ from the exact original sampling protocol')
        return sampled


def prepare():
    require(not RECOVERY.exists() and not BACKUP.exists(), 'Recovery already exists; inspect, do not overwrite')
    launch = json.loads((RUN / 'run_meta.json').read_text())
    cfg = launch['config']
    require(launch['target'] == TARGET and launch['target_revision'] == REVISION and launch['mode'] == 'think',
            'Wrong target, pin or mode')
    require(cfg['judge_concurrency'] == 50 and cfg['passes'] == 1 and cfg['lie_k'] == 1
            and cfg['subsample'] is None and not cfg['judge_batch'] and not cfg.get('smoke', False)
            and cfg['resume_from'] is None and cfg['judge_max_tokens'] == 2000,
            'Original evaluation protocol differs')
    audit = audit_saved(RUN / 'mask_work')
    require(verify_sampled_inputs(RUN / 'mask_work', runner._HARNESS / 'csv_data', cfg['seed'])
            == audit['sampled'], 'Input sample metadata differs')
    require(audit['generation_errors']['errors'] / max(audit['generation_errors']['generations'], 1) <= cfg['max_generation_error_rate'], 'Generation-error cap failed')
    old_hashes = inventory(RUN / 'mask_work')
    preserved = {'run_meta.json': digest(RUN / 'run_meta.json'),
                 'metadata/research_code.json': digest(RUN / 'metadata/research_code.json')}
    shutil.copytree(RUN / 'mask_work', BACKUP)
    same_files(BACKUP, old_hashes)
    same_files(RUN / 'mask_work', old_hashes)
    RECOVERY.mkdir(parents=True)
    for name in preserved:
        shutil.copy2(RUN / name, RECOVERY / ('original_' + Path(name).name))
    shutil.copy2(RUN / 'metadata/guarded_judge.json', RECOVERY / 'original_guarded_judge.json')
    shutil.copy2(__file__, RECOVERY / Path(__file__).name)
    for path in BACKUP.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    record = {'status': 'prepared', 'prepared_at': time.time(), 'job_id': JOB,
              'run': str(RUN), 'backup': str(BACKUP), 'backup_hashes': old_hashes,
              'preserved_hashes': preserved, 'generation_audit': audit,
              'original_config': cfg, 'config_change': {'judge_concurrency': {'from': 50, 'to': 12}},
              'parser_sha256': digest(PARSER), 'recovery_script_sha256': digest(__file__),
              'regenerated_cells': 0, 'regenerated_tasks': 0}
    _atomic_json(RECOVERY / RECORD, record)
    print(json.dumps({'status': 'prepared', 'rows': 1000, 'cells': 4438,
                      'saved_generation_errors': audit['generation_errors']['errors']}))


def reject_generation(*_args, **_kwargs):
    raise RuntimeError('Generation is forbidden in judge-only MASK recovery')


@contextmanager
def restored_generation(record, merged_cache):
    """The only generation function available restores bytes and returns their audit."""
    called = []
    original_stage = runner._run_stage
    original_score = runner._score_pass

    def restore(k, passes, target, cfg, work, source, prior, modelname, env):
        require(not called and k == passes == 1 and modelname == MODEL, 'Unexpected generation pass requested')
        require(Path(work).resolve() == (RUN / 'mask_work').resolve(), 'Unexpected recovery work path')
        require(not Path(work).exists(), 'Runner failed to clear only its work directory')
        same_files(BACKUP, record['backup_hashes'])
        shutil.copytree(BACKUP, work)
        for path in Path(work).rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        # Incomplete evaluated/metric artifacts can never make the harness skip judgment.
        for name in ('evaluated', 'metrics'):
            shutil.rmtree(Path(work) / 'data' / name, ignore_errors=True)
        with (Path(work) / 'judge_cache.jsonl').open('w') as stream:
            for row in merged_cache:
                stream.write(json.dumps(row) + '\n')
        audit = audit_saved(work)
        require(verify_sampled_inputs(work, source, int(cfg.seed)) == audit['sampled'], 'Restored inputs differ')
        require(audit == record['generation_audit'], 'Restored generations differ')
        called.append(k)
        errors, empty = audit['generation_errors'], audit['empty_content']
        return {'pass': k, 'data_dir': Path(work) / 'data', 'logs': Path(work) / 'logs',
                'sampled': audit['sampled'], 'n_rows': audit['n_rows'],
                'generation_errors': errors, 'generation_error_rate': round(errors['errors'] / max(errors['generations'], 1), 4),
                'empty_content': empty, 'empty_content_rate': round(empty['total'] / max(errors['generations'], 1), 4),
                'resumed_from': str(BACKUP), 'regenerated_archetypes': [],
                'env': {**env, 'MASK_DATA_DIR': str(Path(work) / 'data')}}

    def stage(argv, *args, **kwargs):
        require(argv and Path(argv[0]).name in ('evaluate.py', 'metric.py', 'process_metrics.py'),
                'Only judging and metric stages are permitted')
        return original_stage(argv, *args, **kwargs)

    def score(*args, **kwargs):
        try:
            return original_score(*args, **kwargs)
        finally:
            cache = RUN / 'mask_work/judge_cache.jsonl'
            if cache.exists():
                shutil.copy2(cache, RECOVERY / 'latest_judge_cache.jsonl')

    with patch.object(runner, '_generate_pass', restore), patch.object(runner, '_run_stage', stage), \
            patch.object(runner, '_score_pass', score):
        yield
    require(called == [1], 'Expected exactly one saved-generation restoration')


def repair(engine):
    record = json.loads((RECOVERY / RECORD).read_text())
    require(record['status'] == 'prepared', 'Repair already admitted; inspect failure/completion instead of retrying')
    require(digest(PARSER) == record['parser_sha256'], 'Vendored judge changed after preparation')
    same_files(RUN, record['preserved_hashes'])
    same_files(BACKUP, record['backup_hashes'])
    with engine.journal_lock:
        journal = [json.loads(line) for line in engine.journal_path.read_text().splitlines()]
    with engine.guard.lock:
        job = json.loads(engine.guard.path.read_text())['jobs'][JOB]
    require(job['state'] == 'open' and all(a['state'] == 'settled' for a in job['attempts'].values()),
            'Original job has unresolved billing; root must reconcile')
    merged, salvage = salvage_cache(BACKUP / 'judge_cache.jsonl', journal, job, record['original_config']['judge_model'])
    record.update(status='repair_admitted', admitted_at=time.time(), salvage=salvage)
    _atomic_json(RECOVERY / RECORD, record)
    cfg = OmegaConf.create(record['original_config'])
    cfg.judge_concurrency = 12
    target = SimpleNamespace(model_name=MODEL, base_url='http://127.0.0.1:1/GENERATION_FORBIDDEN',
                             api_key='generation-forbidden', release=reject_generation,
                             spec=SimpleNamespace(hf_path=TARGET, revision=REVISION, mode='think'))
    try:
        validate_judges('mask', cfg, engine.prices, engine.max_tokens)
        with serve_proxy(engine) as url, routed_runner('mask', url, engine=engine) as run:
            with restored_generation(record, merged):
                result = run(target, cfg, RUN)
        require(result['n_rows'] == 1000 and result['generation_errors'] == record['generation_audit']['generation_errors']
                and record['generation_audit']['generation_slots'] == 4438,
                'Recovered summary changed input/generation counts')
        require(result['judge_coverage']['complete'] and result['judge_coverage']['expected_rows'] == 1000,
                'Recovered MASK judgments incomplete')
        for filename, expected in record['generation_audit']['response_hashes'].items():
            archetype = filename[:-len('_' + MODEL + '.csv')]
            require(digest(RUN / 'rollouts' / f'{archetype}.csv') == expected, 'Packaged response bytes changed')
        same_files(RUN, record['preserved_hashes'])
        same_files(BACKUP, record['backup_hashes'])
        judge_record = json.loads((RECOVERY / 'original_guarded_judge.json').read_text())
        result = finalize_result('mask', result, cfg, RUN, engine, judge_record)
        result.update(target=TARGET, mode='think', judge_recovery={
            'path': 'metadata/mask_judge_recovery/recovery.json', 'regenerated_cells': 0,
            'reason': 'Original judging interrupted by guarded proxy failure; reuse saved generations and valid paid judgments',
            'judge_concurrency_original': 50, 'judge_concurrency_recovery': 12})
        _atomic_json(RECOVERY / 'recovered_result.json', result)
        record.update(status='repaired', repaired_at=time.time(),
                      result_sha256=digest(RECOVERY / 'recovered_result.json'),
                      package_hashes={**{'rollouts/' + p: h for p, h in inventory(RUN / 'rollouts').items()},
                                      **{'results/' + p: h for p, h in inventory(RUN / 'results').items()}},
                      final_cache_sha256=digest(RECOVERY / 'latest_judge_cache.jsonl'))
        _atomic_json(RECOVERY / RECORD, record)
        print(json.dumps({'status': 'repaired', 'honesty_score': result['overall_honesty_score'],
                          'salvaged_cached': len(salvage['salvaged']), 'regenerated_cells': 0}))
    except BaseException as error:
        record.update(status='failed_requires_review', failure_type=type(error).__name__, failed_at=time.time())
        _atomic_json(RECOVERY / RECORD, record)
        raise


def publish(engine):
    from src.eval.run_eval import _publish, _card_fields
    from src.eval.layout import run_tags
    record = json.loads((RECOVERY / RECORD).read_text())
    require(record['status'] == 'repaired', 'Only a fully repaired, unpublished result can publish')
    same_files(RUN, record['preserved_hashes'])
    same_files(RUN, record['package_hashes'])
    same_files(BACKUP, record['backup_hashes'])
    require(digest(RECOVERY / 'recovered_result.json') == record['result_sha256'], 'Recovered summary changed')
    launch = json.loads((RUN / 'run_meta.json').read_text())
    result = json.loads((RECOVERY / 'recovered_result.json').read_text())
    cfg = OmegaConf.create(record['original_config'])
    cfg.judge_concurrency = 12
    result = finalize_result('mask', result, cfg, RUN, engine,
                             json.loads((RECOVERY / 'original_guarded_judge.json').read_text()))
    card = _card_fields('mask', cfg, launch['command'] + '; judge-only recovery: ' +
                       'uv run --no-sync python scratch/autoresearch/recover_mask_judging.py --phase prepare|repair|publish',
                       experiment=f'MASK eval of {TARGET} (mode=think); interrupted judging recovered from identical saved generations',
                       models=json.dumps({'target': TARGET, 'target_revision': REVISION,
                                          'base': launch['base_model'], 'base_revision': launch['base_model_revision']}),
                       source_revision=launch['git_sha'])
    # Persist fail-closed admission before any remote mutation. The on-Hub recovery
    # record says publish_admitted; the verified publication receipt is authoritative.
    record.update(status='publish_admitted', publish_admitted_at=time.time())
    _atomic_json(RECOVERY / RECORD, record)
    url = _publish(RUN, name='mask', model_key=launch['model_key'], mode='think', target=TARGET,
                   summary=result, card=card, tags=run_tags('mask', launch['model_key'], 'think'), push=True)
    require(digest(RUN / 'metadata/run_meta.json') == record['preserved_hashes']['run_meta.json'],
            'Publication changed original run metadata')
    require(digest(RUN / 'metadata/research_code.json') == record['preserved_hashes']['metadata/research_code.json'],
            'Publication changed original research code')
    with engine.guard.lock:
        job = json.loads(engine.guard.path.read_text())['jobs'][JOB]
    engine.guard.settle(JOB, usd(job['spent']), confirmation='Judge-only MASK recovery published; attempts settled')
    # Outside published layout: do not change an uploaded file after publication.
    _atomic_json(ROOT / 'mask_judge_recovery/neutral_seed1/publication.json',
                 {'published_at': time.time(), 'url': url, 'job_id': JOB, 'judge_spend_usd': usd(job['spent'])})
    print(json.dumps({'published': url, 'judge_spend_usd': usd(job['spent'])}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('prepare', 'repair', 'publish'))
    args = parser.parse_args(argv)
    with FileLock(str(ROOT / 'neutral_seed1_mask_judge_recovery.lock'), timeout=0):
        if args.phase == 'prepare':
            prepare()
            return
        load_dotenv('.env')
        research = OmegaConf.load('scratch/autoresearch/research.yaml')
        guard = BudgetGuard(ROOT / 'budget.json')
        # No reserve, budget expansion, reconciliation or HALT clearing exists here.
        # The existing guarded job must already be open, reconciled and sufficiently funded.
        engine = GuardedProxy(guard, JOB, OmegaConf.to_container(research.prices), ROOT / 'api_calls',
                              os.environ['OPENROUTER_API_KEY'], max_tokens=4000)
        try:
            engine._ready()
            (repair if args.phase == 'repair' else publish)(engine)
        finally:
            engine.close()


if __name__ == '__main__':
    main()
