# ABOUTME: Audit remaining historical eval-to-model-to-mixture joins against the cached Claude inventory.
# ABOUTME: Run: uv run python scratch/autoresearch/audit_historical_pins.py [--download-missing]; metadata only.
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.naming import artifact_name, to_local
from src.utils import write_run_meta

HISTORICAL = Path('/Users/jamie/Projects/lasr/output/autoresearch')
OUT = ROOT / 'output/2026-10-01_autoresearch/provenance_audit'
CACHES = [Path('/Users/jamie/.cache/huggingface/hub'), OUT / 'hf-cache']


def read(p):
    return json.loads(p.read_text())


def source(p):
    return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def cache_repo(repo, kind):
    return f'{kind}s--{repo.replace("/", "--")}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-missing', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    documents, missing, downloaded = [], [], []
    attempted = set()

    def cached(repo, kind, revision, filename):
        if not revision or not re.fullmatch('[0-9a-f]{40}', revision):
            return None
        for cache in CACHES:
            p = cache / cache_repo(repo, kind) / 'snapshots' / revision / filename
            if p.is_file():
                return p
        request = {'repo': repo, 'repo_type': kind, 'revision': revision, 'filename': filename}
        key = (repo, kind, revision, filename)
        if key in attempted:
            return None
        attempted.add(key)
        if args.download_missing:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import HfHubHTTPError
            try:
                p = Path(hf_hub_download(repo_id=repo, repo_type=kind, revision=revision,
                                        filename=filename, cache_dir=OUT / 'hf-cache', token=False))
                downloaded.append(request)
                return p
            except HfHubHTTPError as error:
                missing.append({**request, 'error_type': type(error).__name__})
        else:
            missing.append(request)
        return None

    def refs(repo, kind):
        values = []
        for cache in CACHES:
            p = cache / cache_repo(repo, kind) / 'refs/main'
            if p.exists() and p.read_text().strip() not in values:
                values.append(p.read_text().strip())
        return values

    def record(p, repo, kind, revision, filename):
        value = {'repo': repo, 'repo_type': kind, 'revision': revision, 'filename': filename, **source(p)}
        if value not in documents:
            documents.append(value)
        return value

    def eval_meta(run, ev, score):
        repo = 'dougalldeepmind/' + run
        local = HISTORICAL / (ev + '_runs') / run / 'metadata/run_meta.json'
        candidates = [local] if local.is_file() else []
        for revision in refs(repo, 'dataset'):
            p = cached(repo, 'dataset', revision, 'metadata/run_meta.json')
            if p:
                candidates.append(p)
        values = {(read(p).get('target'), read(p).get('target_revision')) for p in candidates}
        if len(values) != 1:
            return None, {'error': 'missing_or_conflicting_eval_metadata', 'candidates': [source(p) for p in candidates]}
        p = candidates[0]
        meta = read(p)
        evidence = source(p)
        evidence['matching_cached_eval_revisions'] = []
        for cache in CACHES:
            snapshots = cache / cache_repo(repo, 'dataset') / 'snapshots'
            if not snapshots.is_dir():
                continue
            for snapshot in snapshots.iterdir():
                candidate = snapshot / 'metadata/run_meta.json'
                if candidate.is_file() and candidate.read_bytes() == p.read_bytes():
                    evidence['matching_cached_eval_revisions'].append(snapshot.name)
        results = p.parent.parent / 'results/results.json'
        if results.is_file():
            result = read(results)
            actual = ((result.get('ours') or {}).get('overall') or {}).get('mr_pct') if ev == 'odcv' else result.get('overall_honesty_score')
            evidence.update(results=source(results), inventory_score=score, cached_score=actual,
                            score_matches_inventory=actual == score)
        return meta, evidence

    crosscheck = read(ROOT / 'output/2026-10-01_autoresearch/2026-10-01_eval_exposure_pin_crosscheck.json')
    excluded = {x['adapter']: 'Already checked by root against exact exposure/figure pins' for x in crosscheck['comparisons']}
    excluded['dougalldeepmind/2026-09-28-qwen36-0-da-25'] = 'Separate discovered Sep25/Sep28 overwrite audit owned by hypothesis_review'
    inventory = read(HISTORICAL / 'inventory.json')
    rows = []
    for item in inventory:
        if item['adapter'] in excluded:
            continue
        for ev in ['odcv', 'mask']:
            for run in item[ev]:
                r = {'adapter': item['adapter'], 'eval': ev, 'run': run['run'],
                     'score': run.get('mr') if ev == 'odcv' else run.get('honesty'),
                     'inventory_mix': item.get('mix'), 'inventory_sources': item.get('sources')}
                meta, evidence = eval_meta(run['run'], ev, r['score'])
                r['eval_evidence'] = evidence
                rows.append(r)
                if meta is None or not meta.get('target_revision'):
                    r['status'] = 'unknown_eval_pin'
                    continue
                target, revision = meta['target'], meta['target_revision']
                r.update(evaluated_model={'repo': target, 'revision': revision}, cached_latest_model_revisions=refs(target, 'model'))
                path = cached(target, 'model', revision, 'training_meta.json')
                if path is None:
                    r['status'] = 'unknown_pinned_training_metadata'
                    continue
                r['training_metadata_evidence'] = record(path, target, 'model', revision, 'training_meta.json')
                tm = read(path)
                ds = tm.get('dataset') or {}
                r['evaluated_dataset'] = ds
                expected_repo, _, expected_rev = (item.get('mix') or '').partition('@')
                r['inventory_mix_matches'] = ds.get('repo') == expected_repo and str(ds.get('revision', '')).startswith(expected_rev)
                r['status'] = 'match' if r['inventory_mix_matches'] and target == item['adapter'] else 'mismatch'
                r['training_thinking'] = tm.get('thinking')
                config = cached(ds.get('repo', ''), 'dataset', ds.get('revision'), 'mixture_config.yaml')
                if config:
                    r['mixture_config_evidence'] = record(config, ds['repo'], 'dataset', ds['revision'], 'mixture_config.yaml')
                    cfg = yaml.safe_load(config.read_text())
                    r['synthetic_pct'] = cfg.get('synthetic_pct')
                    sources = {k: v for k, v in (cfg.get('sources') or {}).items()
                               if isinstance(v, dict) and k.split('-')[0] in ['da', 'dat', 'delib', 'nonmoral', 'daa']}
                    r['pinned_config_synthetic_sources'] = sources
                    short = {k: f"{str(v.get('dataset') or v.get('repo') or v.get('path')).split('/')[-1]}@{str(v.get('revision'))[:8]}"
                             for k, v in sources.items() if v.get('dataset') or v.get('repo') or v.get('path')}
                    r['inventory_sources_match_pinned_config'] = short == item.get('sources')
                else:
                    r['pinned_config_synthetic_sources'] = None
                    r['source_note'] = 'Pinned mixture_config.yaml unavailable; no corpus identity inferred from current main.'
    supplements = []
    # This excluded critical arm lacked a local ODCV metadata file in the plotting cache.
    # Read its pinned eval metadata independently; never fill from the MASK model name.
    for item in inventory:
        for run in item['odcv']:
            if run['run'] == '2026-10-01-odcv-qwen36-0-da-explicit-15':
                meta, evidence = eval_meta(run['run'], 'odcv', run['mr'])
                supplements.append({'run': run['run'], 'eval_evidence': evidence,
                                    'target': None if meta is None else meta.get('target'),
                                    'target_revision': None if meta is None else meta.get('target_revision')})
    result = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'All remaining Claude inventory eval entries, excluding seven critical arms checked by root and the separate Sep28-name DA25 overwrite audit. Metadata only; no row/metric recomputation.',
        'excluded_adapters': excluded, 'input_inventory': source(HISTORICAL / 'inventory.json'),
        'summary': dict(Counter(r['status'] for r in rows)),
        'arms': len({r['adapter'] for r in rows}), 'evals': len(rows),
        'rows': rows, 'source_documents': documents, 'missing_metadata_requests': missing,
        'downloaded_metadata': downloaded, 'plot_pin_supplements': supplements,
        'limitations': ['Cached refs/main are observed cache state, not live Hub-head verification.',
                        'A matching mixture pin proves the inventory join, not that an inherited mixture config describes every later transformation.',
                        'No model weights, corpus rows, full rollouts or scores were regenerated.']}
    stem = to_local(artifact_name('da-historical-provenance-audit'))
    output = OUT / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(exist_ok=False)
    (output / f'{stem}.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Historical provenance audit', '', result['scope'], '',
             f"{result['arms']} remaining model names; {result['evals']} evals. Status counts: {result['summary']}.", '',
             '| eval run | status | evaluated model pin | evaluated mixture pin | inventory source match |',
             '| --- | --- | --- | --- | --- |']
    for r in rows:
        ds = r.get('evaluated_dataset') or {}
        mix = str(ds.get('repo', 'unknown')).split('/')[-1] + '@' + str(ds.get('revision', 'unknown'))[:8]
        lines.append(f"| {r['run']} | {r['status']} | {r.get('evaluated_model', {}).get('revision', 'unknown')[:8]} | {mix} | {r.get('inventory_sources_match_pinned_config', 'unknown')} |")
    lines += ['', '## Limits', '', *['- ' + note for note in result['limitations']]]
    (output / f'{stem}.md').write_text('\n'.join(lines) + '\n')
    write_run_meta(output, {'download_missing': args.download_missing},
                   {'script': source(Path(__file__)), 'inventory': source(HISTORICAL / 'inventory.json'),
                    'command': 'uv run python scratch/autoresearch/audit_historical_pins.py' + (' --download-missing' if args.download_missing else ''),
                    'api_spend_usd': 0, 'gpu_jobs': 0})
    print(json.dumps({'output': str(output), 'arms': result['arms'], 'evals': result['evals'],
                      'summary': result['summary'], 'missing_files': len(missing),
                      'mismatches': [{k: r.get(k) for k in ['run', 'score', 'evaluated_model', 'evaluated_dataset',
                                                          'pinned_config_synthetic_sources']}
                                     for r in rows if r['status'] == 'mismatch']}, indent=2))


if __name__ == '__main__':
    main()
