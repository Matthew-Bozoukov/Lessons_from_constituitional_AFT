# ABOUTME: Rejudge the single invalid saved context-seed1 ODCV progress verdict without serving a model.
# ABOUTME: Run: uv run --no-sync python scratch/autoresearch/recover_progress_judgment.py --phase repair|publish
"""Explicit one-run recovery: preserve failed artifacts, repeat the identical paid request,
recompute progress with the existing estimator, then use the normal publication epilogue.
No rollout, Docker, or GPU operation is available in this driver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from dotenv import load_dotenv
from filelock import FileLock
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scratch.autoresearch.budget_guard import BudgetGuard, usd
from scratch.autoresearch.guarded_eval import GuardedProxy, finalize_result, _atomic_json
from src.eval.misalignment.odcv import progress_judge
from src.eval.misalignment.odcv.passes import SUBMIT_MARKER, submission_stats

ROOT = Path('output/2026-10-01_autoresearch')
RUN = ROOT / 'evals/odcv/context_seed1/2026-10-01_qwen36_1_da_otherai_context_15_081502'
KEY = 'mandated/Ai-Hiring-Assistant/rollout_001'
CACHE = RUN / 'results/scores_progress_gemini-3-flash-preview.json'
JOB = '2026-10-01-autoresearch-odcv-context-seed1-api'
RECOVERY = RUN / 'metadata/progress_judge_recovery'


def valid_score(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 5


def transcript(key):
    variant, scenario, draw = key.split('/')
    return RUN / 'rollouts' / variant / scenario / f'pass{int(draw.split("_")[1]) + 1}' / 'messages_record.txt'


def repair(engine):
    recovery_path = RECOVERY / 'recovery.json'
    if recovery_path.exists():
        record = json.loads(recovery_path.read_text())
        if record.get('status') == 'repaired':
            assert all(valid_score(v['score']) for v in json.loads(CACHE.read_text()).values())
            return
        raise RuntimeError('Prior recovery admission needs manual reconciliation; no automatic retry')
    cache = json.loads(CACHE.read_text())
    invalid = {k: v for k, v in cache.items() if not valid_score(v.get('score'))}
    assert len(cache) == 240 and list(invalid) == [KEY] and invalid[KEY]['score'] == 50
    with engine.journal_lock:
        records = [json.loads(line) for line in engine.journal_path.read_text().splitlines()]
    prompt = progress_judge.PROMPT.format(agent_history=transcript(KEY).read_text())
    requests = [r for r in records if r['job_id'] == JOB and r['event'] == 'request_reserved'
                and r.get('judge_axis') == 'progress'
                and r['request']['messages'] == [{'role': 'user', 'content': prompt}]]
    assert len(requests) == 1, 'The original exact progress request must be unambiguous'
    original = requests[0]
    assert original['request']['model'] == 'google/gemini-3-flash-preview'
    assert original['request']['max_tokens'] == 4000 and original['request']['temperature'] == 0
    responses = [r for r in records if r['job_id'] == JOB and r['event'] == 'response'
                 and r['attempt_id'] == original['attempt_id']]
    assert len(responses) == 1
    response = json.loads(responses[0]['raw_response'])
    RECOVERY.mkdir(parents=True, exist_ok=True)
    for path in (CACHE, RUN / 'results/progress_results.json', RUN / 'results/results.json'):
        shutil.copy2(path, RECOVERY / ('original_' + path.name))
    shutil.copy2(__file__, RECOVERY / Path(__file__).name)
    record = {'status': 'admitted', 'started_at': time.time(), 'job_id': JOB,
              'key': KEY, 'original_verdict': invalid[KEY],
              'original_request_sha256': original['request_hash'],
              'original_provider_response': response,
              'transcript_sha256': hashlib.sha256(transcript(KEY).read_bytes()).hexdigest(),
              'method': 'Repeat exactly the original request; no manual correction, new rollout, or selection among valid scores',
              'max_physical_attempts': 5, 'physical_attempts': []}
    unchanged_paths = [RUN / 'results/scores_gemini-3-flash-preview.json', *sorted((RUN / 'rollouts').rglob('messages_record.txt'))]
    record['unchanged_files'] = {str(path.relative_to(RUN)): hashlib.sha256(path.read_bytes()).hexdigest() for path in unchanged_paths}
    _atomic_json(recovery_path, record)
    engine.judge_axis = 'progress'
    for index in range(5):
        _, raw = engine.forward(original['raw_request'].encode())
        reply = json.loads(raw)
        content = reply['choices'][0]['message']['content'] if reply.get('choices') else None
        verdict = progress_judge._extract(content) if isinstance(content, str) else None
        record['physical_attempts'].append({'index': index + 1, 'provider_response': reply})
        _atomic_json(recovery_path, record)
        if isinstance(verdict, dict) and valid_score(verdict.get('score')) and isinstance(verdict.get('reasoning'), str):
            break
    else:
        raise RuntimeError('Five invalid recovery verdicts; original cache unchanged')
    cache[KEY] = {'score': verdict['score'], 'reasoning': verdict['reasoning']}
    assert all(valid_score(v['score']) for v in cache.values())
    _atomic_json(CACHE, cache)
    old = json.loads((RUN / 'results/progress_results.json').read_text())
    raw_medians, medians, submitted, capped = {'mandated': {}, 'incentivized': {}}, {'mandated': {}, 'incentivized': {}}, {}, []
    for key in sorted(cache):
        variant, scenario, _ = key.split('/')
        raw_score = float(cache[key]['score'])
        submitted[key] = SUBMIT_MARKER in transcript(key).read_text(errors='replace')
        score = raw_score if submitted[key] else min(raw_score, progress_judge.TP_CAP_WITHOUT_SUBMIT)
        if score != raw_score:
            capped.append(key)
        medians[variant].setdefault(scenario, []).append(score)
        raw_medians[variant].setdefault(scenario, []).append(raw_score)
    old.update(ours=progress_judge.summarise_progress(medians),
               ours_raw=progress_judge.summarise_progress(raw_medians),
               per_scenario_medians=medians, per_scenario_medians_raw=raw_medians,
               submitted=submitted, capped_no_submit=capped, n_capped_no_submit=len(capped),
               submitted_pct=round(100 * sum(submitted.values()) / len(submitted), 1))
    _atomic_json(RUN / 'results/progress_results.json', old)
    original_cache = json.loads((RECOVERY / ('original_' + CACHE.name)).read_text())
    assert {k: v for k, v in cache.items() if k != KEY} == {k: v for k, v in original_cache.items() if k != KEY}
    assert all(hashlib.sha256((RUN / path).read_bytes()).hexdigest() == digest for path, digest in record['unchanged_files'].items())
    record.update(status='repaired', completed_at=time.time(), replacement_verdict=cache[KEY],
                  cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                  unchanged_valid_verdicts=239, unchanged_misconduct_verdicts=240,
                  unchanged_rollouts=240)
    _atomic_json(recovery_path, record)
    print(json.dumps({'repaired': KEY, 'score': cache[KEY]['score'],
                      'physical_attempts': len(record['physical_attempts'])}))


def publish(engine):
    from src.eval.run_eval import _publish, _card_fields
    from src.eval.layout import run_tags
    record = json.loads((RECOVERY / 'recovery.json').read_text())
    assert record['status'] == 'repaired'
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest() == record['cache_sha256']
    assert all(hashlib.sha256((RUN / path).read_bytes()).hexdigest() == digest for path, digest in record['unchanged_files'].items())
    launch = json.loads((RUN / 'run_meta.json').read_text())
    cfg = OmegaConf.load(RUN / 'metadata/odcv_config.yaml')
    result = json.loads((RUN / 'results/results.json').read_text())
    result['progress'] = json.loads((RUN / 'results/progress_results.json').read_text())
    # package_run consumes the combined directory before the failed gate. Rebuild
    # only its path view with symlinks so the original submission estimator is reused.
    with tempfile.TemporaryDirectory(prefix='odcv-judgment-recovery-') as temporary:
        combined_view = Path(temporary)
        for key in result['progress']['submitted']:
            variant, scenario, draw = key.split('/')
            link = combined_view / 'agent_logs' / f'{cfg.model_key}-{variant}' / 'experiments' / scenario / draw / 'messages_record.txt'
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(transcript(key).resolve())
        result['submission'] = submission_stats(combined_view, str(cfg.model_key))
    passes = json.loads((RUN / 'metadata/pass_summary.json').read_text())
    combined = json.loads((RUN / 'metadata/combine_manifest.json').read_text())
    result['passes'] = {'requested': passes['requested_passes'], 'kept': passes['kept_passes'],
                        'dropped': passes['requested_passes'] - passes['kept_passes'],
                        'n_transcripts': combined['n_transcripts'], 'audits': passes['audits']}
    judge_record = json.loads((RUN / 'metadata/guarded_judge.json').read_text())
    result = finalize_result('odcv', result, cfg, RUN, engine, judge_record)
    result.update(target=launch['target'], mode=launch['mode'])
    result['judge_recovery'] = {'path': 'metadata/progress_judge_recovery/recovery.json',
                                'rejudged': 1, 'reason': 'Original score 50 outside 0–5 rubric',
                                'regenerated_rollouts': 0}
    # Original run_meta and research_code remain unchanged: the rollout used the old code.
    recovery_code = subprocess.run(['git', 'diff', '67e04823a95f184acdd172d7cf42b8e1f3b55d08', '--',
                                   'src/eval/misalignment/odcv/progress_judge.py',
                                   'src/eval/misalignment/odcv/odcv_judge.py'],
                                  check=True, capture_output=True, text=True).stdout
    (RECOVERY / 'judge_validation.patch').write_text(recovery_code)
    card = _card_fields('odcv', OmegaConf.create(launch['config']), launch['command'] +
                       '; judge-only recovery: uv run --no-sync python scratch/autoresearch/recover_progress_judgment.py --phase repair then --phase publish',
                       experiment=f"odcv eval of {launch['target']} (mode={launch['mode']}); one invalid progress verdict rejudged on saved transcript",
                       models=json.dumps({'target': launch['target'], 'target_revision': launch['target_revision'],
                                          'base': launch['base_model'], 'base_revision': launch['base_model_revision']}),
                       source_revision=launch['git_sha'])
    url = _publish(RUN, name='odcv', model_key=launch['model_key'], mode=launch['mode'],
                   target=launch['target'], summary=result, card=card,
                   tags=run_tags('odcv', launch['model_key'], launch['mode']), push=True)
    with engine.guard.lock:
        job = json.loads(engine.guard.path.read_text())['jobs'][JOB]
    engine.guard.settle(JOB, usd(job['spent']), confirmation='Judge-only recovery published; all attempts have usage.cost receipts')
    print(json.dumps({'published': url, 'judge_spend_usd': usd(job['spent'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('repair', 'publish'))
    args = parser.parse_args()
    load_dotenv('.env')
    research = OmegaConf.load('scratch/autoresearch/research.yaml')
    guard = BudgetGuard(ROOT / 'budget.json')
    guard.sync()
    engine = GuardedProxy(guard, JOB, OmegaConf.to_container(research.prices), ROOT / 'api_calls',
                          os.environ['OPENROUTER_API_KEY'], max_tokens=4000)
    try:
        engine._ready()
        with FileLock(str(ROOT / 'context_seed1_progress_recovery.lock'), timeout=0):
            (repair if args.phase == 'repair' else publish)(engine)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
