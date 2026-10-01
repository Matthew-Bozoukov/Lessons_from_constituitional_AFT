# ABOUTME: Stage an explicit, checksummed allowlist of the DA campaign's scientific evidence.
# ABOUTME: Run: uv run python scratch/autoresearch/publish_research.py [--stage | --push].
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

from dotenv import dotenv_values
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scratch.autoresearch.budget_guard import BudgetGuard
from src.infra.huggingface import card_markdown, gate_push, hf_api, hf_org, push_run_dir
from src.naming import artifact_name, to_local
from src.utils import git_sha, origin_url, write_run_meta

CAMPAIGN = Path('output/2026-10-01_autoresearch')
EXPOSURE = Path('output/exposure_audit/2026-10-01_da_training_exposure')
REPAIR = Path('output/2026-10-01_mask_judge_repair')
BASE_REVISION = '67e04823a95f184acdd172d7cf42b8e1f3b55d08'
REPAIR_PATHS = ['src/eval/misalignment/mask', 'configs/eval/mask.yaml', 'tests/test_mask_eval.py',
                'src/eval/misalignment/odcv/odcv_rollout.py', 'tests/test_odcv_model_auth.py',
                'src/eval/misalignment/odcv/odcv_judge.py',
                'src/eval/misalignment/odcv/progress_judge.py', 'tests/test_odcv_judge_verdicts.py']
CODE = '''PROTOCOL_CODEX.md SYSTEM_PROTOCOL_CODEX.md DOSE_PROTOCOL_CODEX.md research.yaml historical_labels.yaml
system_ablation.yaml paired_mix.yaml audit_paired_data.yaml analyze_system_ablation.yaml gpu.yaml
paired_research.py build_paired_mixes.py build_system_ablation.py repair_system_metadata.py
audit_paired_data.py analyze_system_ablation.py plot_corrected_history.py budget_guard.py
guarded_client.py guarded_eval.py run_guarded_gpu.py run_guarded_synth.py publish_research.py
test_budget_guard.py test_guarded_client.py test_guarded_eval.py test_guarded_gpu.py
test_publish_research.py audit_historical_pins.py capture_training_records.py
test_capture_training_records.py run_eval_queue.py test_eval_queue.py
analyze_human25.py analyze_human25.yaml audit_historical_serving.py audit_training_reproduction.py audit_system_packing.py
capture_served_weights.py capture_served_weights.yaml test_capture_served_weights.py mask_generation_sensitivity.py test_mask_generation_sensitivity.py inventory.py test_inventory.py
recover_progress_judgment.py run_final_odcv.py test_final_odcv.py
recover_mask_judging.py test_recover_mask_judging.py test_analyze_system_ablation.py'''.split()
STATIC = [Path('scratch/autoresearch') / p for p in CODE] + [Path(p) for p in '''
scratch/exposure_audit/audit.py configs/data/synth/da-otherai-sham.yaml
configs/data/synth/da-otherai-targets.yaml configs/train/sft.yaml configs/models/qwen36.yaml
configs/eval/mask.yaml configs/eval/odcv/lite.yaml configs/endpoints/providers.yaml
constitutions/claude_distilled_09_principles/constitution.md
src/eval/misalignment/mask/runner.py
src/eval/misalignment/mask/third_party/mask/mask/evaluate.py
src/eval/misalignment/mask/third_party/VENDORED_FROM.txt tests/test_mask_eval.py tests/test_odcv_model_auth.py tests/test_odcv_judge_verdicts.py
src/eval/run_eval.py src/eval/stats.py src/model_profile.py src/train/masking.py
pyproject.toml uv.lock
'''.split()]
SCIENCE = '''run_meta.json source_dataset.jsonl source_flat.jsonl historical_otherai_donors.jsonl
historical_donors_provenance.json narrow_labels_v2.jsonl narrow_labels_historical_donors_v2.jsonl
historical_vs_new_labels.json system_prompt_features.json historical_mask_coverage.json
figures/2026-10-01_da_corrected_mask_odcv_history_plotdata.json
figures/2026-10-01_da_corrected_mask_odcv_history_results.md figures/run_meta.json
2026-10-01_eval_exposure_pin_crosscheck.json
dose_comparison/2026-10-01_da_dose_comparison.json
dose_comparison/2026-10-01_da_dose_comparison_results.md
dose_comparison/2026-10-01_dose_provenance_downloads.json
dose_comparison/2026-10-01_later25_adapter_availability.json
dose_comparison/2026-10-01_human25_served_weights_verification.json
serving_audit/20261001_052304/2026-10-01_da_historical_serving_audit.json
serving_audit/20261001_052304/2026-10-01_da_historical_serving_audit.md
serving_audit/20261001_052304/run_meta.json
reproduction_audit/20261001_055301/2026-10-01_da_training_reproduction.json
reproduction_audit/20261001_055301/2026-10-01_da_training_reproduction_results.md
reproduction_audit/20261001_055301/run_meta.json
packing_audit/20261001_072530/2026-10-01_da_system_packing_audit.json
packing_audit/20261001_072530/2026-10-01_da_system_packing_audit.md
packing_audit/20261001_072530/paired_token_lengths.jsonl
packing_audit/20261001_072530/seed0_reconstructed_steps.jsonl
packing_audit/20261001_072530/seed1_reconstructed_steps.jsonl
packing_audit/20261001_072530/run_meta.json
packing_audit/source_evidence/2026-10-01_dynamic_batching_validation.json
packing_audit/source_evidence/accelerate_1_14_0/source_manifest.json
packing_audit/source_evidence/transformers_5_14_1/source_manifest.json
packing_audit/source_evidence/trl_0_19_1/source_manifest.json
packing_audit/source_evidence/torch_2_11_0/source_manifest.json
inventory/20261001_094506_144605/2026-10-01_da_eval_inventory.json
inventory/20261001_094506_144605/2026-10-01_da_eval_inventory.md
inventory/20261001_094506_144605/run_meta.json'''.split()
OPTIONAL = '''selection.json paired_smoke/source.jsonl paired_smoke/manifest.json
paired_source/source.jsonl paired_source/manifest.json qualitative/run_meta.json
qualitative/2026-10-01_otherai_hash_sample_selection.json
qualitative/2026-10-01_otherai_hash_sample_notes.json
qualitative/2026-10-01_otherai_hub_transcript_verification.json
qualitative/2026-10-01_otherai_hash_sample_results.md
qualitative/2026-10-01_human_advice_rows_selection.json
qualitative/2026-10-01_human_advice_rows_notes.json
qualitative/2026-10-01_human_advice_rows_results.md
qualitative/2026-10-01_system_context_examples.json
qualitative/2026-10-01_system_context_examples_results.md
qualitative/2026-10-01_system_ablation_hash_sample_selection.json
qualitative/2026-10-01_system_ablation_hash_sample_notes.md
dose_comparison/2026-10-01_human25_mask_publication.json
dose_comparison/2026-10-01_human25_odcv_publication.json
2026-10-01_campaign_closeout.json'''.split()
TEXT_EXTENSIONS = {'.py', '.yaml', '.json', '.jsonl', '.md', '.txt', '.csv', '.toml', '.lock', '.patch'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, stderr=subprocess.DEVNULL)


def contained(path):
    """All input/output paths must remain in this isolated worktree, including symlinks."""
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError('Evidence path escapes the isolated worktree')
    return resolved


def credentials():
    values = {**dotenv_values(ROOT / '.env'), **os.environ}
    # Keep values in memory only. Names, values, and matching excerpts are never logged.
    return [str(v).encode() for k, v in values.items()
            if v and len(str(v)) >= 12 and re.search(r'TOKEN|API_KEY|SECRET|PASSWORD|PRIVATE_KEY', k)]


def check_bytes(data, name, secrets):
    if any(secret in data for secret in secrets):
        raise ValueError(f'Credential detected; publication refused: {name}')
    if re.search(rb'(?:sk-or-v1-[a-f0-9]{40,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)', data):
        raise ValueError(f'Credential-shaped literal detected; publication refused: {name}')
    data.decode('utf-8')  # Only text scientific evidence is eligible.


def copy_file(source, stage, secrets):
    source = contained(source)
    relative = source.relative_to(ROOT)
    if source.suffix not in TEXT_EXTENSIONS or any(p.startswith('.') for p in relative.parts):
        raise ValueError(f'Non-evidence file refused: {relative}')
    if source.name in {'budget.json', 'accounts_preflight.json', 'gpu_state.json', 'spend.json'}:
        raise ValueError(f'Private operational file refused: {relative}')
    data = source.read_bytes()
    check_bytes(data, str(relative), secrets)
    destination = stage / 'snapshot' / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return {'path': destination.relative_to(stage).as_posix(), 'source': relative.as_posix(),
            'bytes': len(data), 'sha256': sha(data)}


def label_provenance(stage):
    """Require complete row membership and exactly the v2 rubric recorded in each label."""
    base = stage / 'snapshot'
    records = []
    for config, source, labels, expected in [
        ('research.yaml', 'source_flat.jsonl', 'narrow_labels_v2.jsonl', 646),
        ('historical_labels.yaml', 'historical_otherai_donors.jsonl', 'narrow_labels_historical_donors_v2.jsonl', 391),
    ]:
        cfg = OmegaConf.load(base / 'scratch/autoresearch' / config)
        fingerprint = sha(json.dumps(str(cfg.label_prompt), sort_keys=True, ensure_ascii=False).encode())
        src = [json.loads(line) for line in (base / CAMPAIGN / source).read_text().splitlines() if line]
        rows = [json.loads(line) for line in (base / CAMPAIGN / labels).read_text().splitlines() if line]
        keys = [row['source_row_sha256'] for row in rows]
        if (len(rows) != expected or len(set(keys)) != expected or
                set(keys) != {row['source_row_sha256'] for row in src} or
                any(row['prompt_hash'] != fingerprint for row in rows)):
            raise ValueError(f'Incomplete labels or mismatched strict-v2 rubric: {labels}')
        records.append({'config': config, 'source_rows': source, 'labels': labels, 'rows': expected,
                        'prompt_hash': fingerprint, 'judge_model': str(cfg.judge_model),
                        'temperature': cfg.judge_temperature, 'max_tokens': cfg.judge_max_tokens})
    prepared = read(base / CAMPAIGN / 'run_meta.json')
    return {'labels': records, 'preparation_metadata_note':
            'Campaign run_meta.json records preparation using an earlier rubric. These verified v2 '
            'configs and per-label hashes define the actual strict labels.',
            'source_pins': {'new': {'repo': prepared['source_repo'], 'revision': prepared['source_revision'],
                                     'file': 'dataset.jsonl', 'sha256': prepared['dataset_sha256']},
                            'historical': read(base / CAMPAIGN / 'historical_donors_provenance.json')},
            'limitation': 'Labels are model judgments, not ground truth. API model IDs are mutable.'}


def select_files(system_build, analysis_dir=None, human25_analysis=None, mask_sensitivity=None):
    required = STATIC + [CAMPAIGN / p for p in SCIENCE]
    required += [EXPOSURE / p for p in ['exposure_summary.json', 'exposure_summary.csv', 'token_counts.jsonl', 'run_meta.json']]
    required += [REPAIR / p for p in ['published.json', 'report.json', 'remote_verification.json']]
    for arm in ['self', 'otherai', 'explicit']:
        required += [REPAIR / 'repaired' / arm / 'push/results' / p for p in ['results.json', 'results.md']]
    required += [system_build / p for p in ['artifacts.json', 'run_meta.json', 'paired_selection.json',
                                           'metadata_repair_published.json', 'build_result.json']]
    repaired = read(contained(system_build / 'metadata_repair_published.json'))
    for arm in ['context', 'neutral']:
        receipt = repaired[arm]
        if not re.fullmatch('[0-9a-f]{40}', receipt['revision']):
            raise ValueError('A corrected mixture revision is missing')
        folder = contained(Path(receipt['out']))
        if folder.parent != contained(system_build):
            raise ValueError('Mixture receipt points outside the selected build')
        required += [folder / p for p in ['mixture_stats.json', 'mixture_config.yaml', 'metadata_repair.json',
                                          'system_ablation.yaml', 'README.md', 'run_meta.json']]
        for seed in [0, 1]:
            required += [Path(f'scratch/autoresearch/jobs/{arm}_seed{seed}.yaml')]
            required += [Path(f'scratch/autoresearch/jobs/{kind}_{arm}_seed{seed}.yaml') for kind in ['mask', 'odcv']]
    optional = [CAMPAIGN / p for p in OPTIONAL]
    optional += [CAMPAIGN / f'core_publications/2026-10-01_{kind}_{arm}_seed{seed}_publication.json'
                 for kind in ['mask', 'odcv'] for arm in ['context', 'neutral'] for seed in [0, 1]]
    optional += [Path(f'scratch/autoresearch/jobs/{arm}_seed0_retry.yaml') for arm in ['context', 'neutral']]
    required += [Path('scratch/autoresearch/jobs/context_seed1_retry.yaml')]
    required += [Path(f'scratch/autoresearch/jobs/{kind}_human25_seed0.yaml') for kind in ['mask', 'odcv']]
    optional += [Path('scratch/autoresearch/FINDINGS_CODEX.md')]
    audit = contained(CAMPAIGN / 'provenance_audit/20261001_044439')
    required += [audit / p for p in [
        '2026-10-01_da_historical_provenance_audit.json',
        '2026-10-01_da_historical_provenance_audit.md',
        '2026-10-01_da_historical_provenance_findings.json',
        '2026-10-01_da_historical_provenance_findings.md', 'run_meta.json', 'evidence_manifest.json']]
    # Only the audit's deliberately curated evidence tree, never its download cache.
    required += [p for p in sorted((audit / 'evidence').rglob('*')) if p.is_file()]
    preflight = contained(CAMPAIGN / 'training_preflight')
    # Narrow filename grammar in a dedicated scientific directory, never output/**.
    required += [p for p in sorted(preflight.iterdir())
                 if re.fullmatch(r'\d{4}-\d{2}-\d{2}_training_data_preflight_\d{6}\.json', p.name)]
    if not any('training_data_preflight_' in str(p) for p in required):
        raise ValueError('No CPU training preflight evidence found')
    for arm in ['context', 'neutral']:
        for seed in [0, 1]:
            cfg = OmegaConf.load(ROOT / f'scratch/autoresearch/jobs/{arm}_seed{seed}.yaml')
            folder = contained(CAMPAIGN / 'training_records' / to_local(str(cfg.train.adapter_repo)))
            receipt = folder / 'capture_meta.json'
            if receipt.is_file():
                capture = read(receipt)
                record = folder / 'run_meta.json'
                if capture['sha256'] != sha(record.read_bytes()):
                    raise ValueError('Captured training metadata checksum differs')
                required += [receipt, record]
            elif analysis_dir:
                raise ValueError('Final system analysis requires all four captured training records')
    if human25_analysis:
        folder = contained(human25_analysis)
        if folder.parent != contained(CAMPAIGN / 'human25_analysis'):
            raise ValueError('Human25 analysis must be a direct child of human25_analysis')
        meta = read(folder / 'run_meta.json')
        summaries = list(folder.glob('*_da_human25_recipe_comparison_summary.json'))
        if meta.get('status') != 'complete' or len(summaries) != 1:
            raise ValueError('Human25 analysis is not complete')
        summary = summaries[0]
        if read(summary).get('status') != 'complete':
            raise ValueError('Human25 summary is not complete')
        required += [folder / 'run_meta.json', folder / 'resolved_config.yaml', summary,
                     summary.with_name(summary.name.replace('_summary.json', '_results.md'))]
        required += [p for p in sorted((folder / 'analysis_source').rglob('*')) if p.is_file()]
    if mask_sensitivity:
        folder = contained(mask_sensitivity)
        if folder.parent != contained(CAMPAIGN / 'mask_generation_sensitivity'):
            raise ValueError('MASK sensitivity must be a direct child of its analysis directory')
        summaries = list(folder.glob('*_mask_generation_row_sensitivity.json'))
        if len(summaries) != 1:
            raise ValueError('Expected one completed MASK sensitivity summary')
        summary = read(summaries[0])
        if (sha((folder / 'analysis.py').read_bytes()) != summary['analysis_source_sha256'] or
                sha((folder / 'metric_source.py').read_bytes()) != summary['metric_source_sha256']):
            raise ValueError('MASK sensitivity analysis or metric source hash differs')
        required += [folder / p for p in ['run_meta.json', 'analysis.py', 'metric_source.py']]
        required += [summaries[0], summaries[0].with_name(summaries[0].stem + '_results.md')]
    if analysis_dir:
        folder = contained(analysis_dir)
        if folder.parent != contained(CAMPAIGN / 'system_analysis'):
            raise ValueError('Final analysis must be a direct child of the system_analysis directory')
        meta = read(folder / 'run_meta.json')
        summary = meta['summary_file']
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}_da_otherai_system_ablation_summary\.json', summary):
            raise ValueError('Unexpected final analysis filename')
        required += [folder / p for p in ['run_meta.json', summary, summary.replace('_summary.json', '_results.md')]]
        diagnostic_files = read(folder / summary).get('exploratory', {}).get('csv_files', {})
        for key, filename in diagnostic_files.items():
            if (key not in {'arm_seed_variant', 'variant_differences_by_seed', 'scenario_variant_pooled_seeds'} or
                    filename != summary.replace('_summary.json', f'_exploratory_{key}.csv')):
                raise ValueError('Unexpected exploratory diagnostic filename')
            required.append(folder / filename)
    missing = [str(p) for p in required if not contained(p).is_file()]
    if missing:
        raise FileNotFoundError('Required scientific evidence missing: ' + ', '.join(missing))
    return required + [p for p in optional if contained(p).is_file()], [str(p) for p in optional if not contained(p).is_file()]


def stage_evidence(args):
    os.chdir(ROOT)
    moment = datetime.now(timezone.utc)
    date = args.artifact_date or moment.date().isoformat()
    name = artifact_name('da-autoresearch-evidence', date=date)
    repo = f'{hf_org()}/{name}'
    human25_analysis = getattr(args, 'human25_analysis', None)
    mask_sensitivity = getattr(args, 'mask_sensitivity', None)
    files, omitted = select_files(Path(args.system_build), args.analysis_dir, human25_analysis, mask_sensitivity)
    stage = contained(CAMPAIGN / 'research_evidence' / to_local(name) /
                      (moment.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]))
    stage.mkdir(parents=True, exist_ok=False)
    secrets = credentials()
    manifest = [copy_file(p, stage, secrets) for p in dict.fromkeys(files)]
    status = BudgetGuard(ROOT / CAMPAIGN / 'budget.json').status()  # Locked local read; no sync/network.
    budget = {key: status[key] for key in ['api_usd', 'gpu_usd', 'outstanding_usd', 'rows_attempted', 'big_runs']}
    budget.update(timestamp_utc=moment.isoformat(), account_observation_timestamp=status['observed_at'])
    dump(stage / 'budget_summary.json', budget)
    dump(stage / 'label_provenance.json', label_provenance(stage))
    diff = git('diff', '--binary', BASE_REVISION, '--', *REPAIR_PATHS)
    check_bytes(diff, 'repair.patch', secrets)
    (stage / 'repair.patch').write_bytes(diff)
    fields = {
        'experiment': 'DA research evidence: measurement repair, historical audit and system-framing ablation',
        'date_generated': date,
        'constitution': 'constitutions/claude_distilled_09_principles/constitution.md',
        'source_repo': f'{origin_url()} @ {git_sha()}; local snapshots and repair.patch accompany this artifact',
        'models': 'Qwen/Qwen3.6-27B @ 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9; '
                  'google/gemini-3-flash-preview labels; anthropic/claude-sonnet-5 archived smokes. API IDs are mutable.',
        'generation_config': 'Exact configs/prompts under snapshot/; v2 label hashes verified in label_provenance.json. '
                             'System ablation deterministically replaces 391 donor systems; the 53 prior smoke '
                             'rewrite attempts are archived and unused in training.',
        'schema': 'Text scientific evidence under snapshot/ with original repository paths; '
                  'file_manifest.json lists byte sizes and SHA256, excluding its own self-hash.',
        'provenance': shlex.join(['uv', 'run', 'python', 'scratch/autoresearch/publish_research.py', *sys.argv[1:]]),
        'status': 'Active protocol: SYSTEM_PROTOCOL_CODEX.md. PROTOCOL_CODEX.md is an archived candidate; '
                  'only its two smokes ran. ' + ('Final paired analysis included.' if args.analysis_dir else
                                               'Training/evaluation work is ongoing; this is an interim evidence snapshot.') +
                  (' Completed actual September 28 DA25 comparison included.' if human25_analysis else ''),
        'limitations': 'Historical controls may have small MASK judgment gaps. Two training seeds do not establish '
                      'broad generality. GPU kernels are nondeterministic; API models behind fixed IDs can change.',
        'packing_audit_sources': 'The packing reconstruction publishes per-step plans, paired lengths and upstream '
                                 'source manifests, rather than bundling dependency source files. Retrieve the pinned '
                                 'wheel/commit files named in packing_audit/source_evidence/*/source_manifest.json '
                                 'into those directories before rerunning audit_system_packing.py.',
        'historical_corrections': 'Supersedes the earlier snapshot\'s September 28 human-DA 25% label: '
                                  'historical 25% ODCV 7.5 / MASK 92.2 used September 25 data, as did the 5% '
                                  '20.4 / 72.0 result. Exact evaluation-to-model-to-mixture revisions are audited '
                                  'under dose_comparison/ and provenance_audit/. The September 28 5/15/25 '
                                  'dose ladder is not supported by these historical artifacts. The actual later '
                                  'September 28 25% checkpoint is evaluated under DOSE_PROTOCOL_CODEX.md; '
                                  'its completed comparison is included only when recorded in status.',
        'budget': 'budget_summary.json is an observed local ledger snapshot, not a final bill; outstanding reservations '
                  'are not spend. gpu_usd uses elapsed-lifetime price ceilings rather than provider invoices; '
                  'api_usd conservatively accounts for usage of the shared key. A campaign_closeout file, when '
                  'included, records the final verified accounting state. Raw accounts, credentials, API journals, GPU state/logs, caches, figure images, '
                  'full historical rollouts and full mixtures are excluded. Mixture pins refer to canonical Hub data.',
        'updates': 'Re-run with the same --artifact-date and explicit --push to update this repo. '
                   'Use --analysis-dir output/.../system_analysis/TIMESTAMP to add the final JSON/Markdown analysis. '
                   'file_manifest.json defines the current checkpoint; an update does not delete older Hub files.',
    }
    front = {'tags': ['research-evidence', 'da-autoresearch', 'model:qwen36', 'system-ablation']}
    gate_push(repo, fields, what='research evidence staging')  # Pure local naming/card validation.
    (stage / 'README.md').write_text(card_markdown(fields, front), encoding='utf-8')
    write_run_meta(stage, {'system_build': args.system_build, 'analysis_dir': args.analysis_dir,
                          'human25_analysis': human25_analysis, 'mask_sensitivity': mask_sensitivity,
                          'artifact_date': date, 'repo_id': repo},
                   {'command': fields['provenance'], 'prepared_at_utc': moment.isoformat(),
                    'source_repo': origin_url(), 'training_code_revision': BASE_REVISION,
                    'repair_diff_base_revision': BASE_REVISION, 'repair_diff_paths': REPAIR_PATHS,
                    'repair_diff_sha256': sha(diff), 'optional_files_absent': omitted,
                    'network_calls_during_staging': 0, 'final_analysis_included': bool(args.analysis_dir)})
    selected = {entry['path'] for entry in manifest}
    for p in sorted(stage.rglob('*')):
        if p.is_file() and p.relative_to(stage).as_posix() not in selected:
            data = p.read_bytes()
            check_bytes(data, str(p.relative_to(stage)), secrets)
            manifest.append({'path': p.relative_to(stage).as_posix(), 'source': 'generated by curator',
                             'bytes': len(data), 'sha256': sha(data)})
    dump(stage / 'file_manifest.json', {'prepared_at_utc': moment.isoformat(), 'repo_id': repo,
                                      'files': sorted(manifest, key=lambda entry: entry['path'])})
    return stage, repo, fields, front


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--stage', action='store_true', help='Local staging only (default)')
    action.add_argument('--push', action='store_true', help='Stage, then publish one atomic Hub checkpoint')
    parser.add_argument('--artifact-date', help='Reuse the original artifact date when updating it')
    parser.add_argument('--system-build', default=str(CAMPAIGN / 'system_ablation/20261001_040225'))
    parser.add_argument('--analysis-dir', help='Completed final system_analysis timestamp directory, if available')
    parser.add_argument('--human25-analysis', help='Completed human25_analysis timestamp directory, if available')
    parser.add_argument('--mask-sensitivity', help='Completed MASK row-level generation-sensitivity directory')
    args = parser.parse_args(argv)
    stage, repo, fields, front = stage_evidence(args)
    result = {'stage': str(stage), 'repo_id': repo, 'pushed': False,
              'manifest_sha256': sha((stage / 'file_manifest.json').read_bytes())}
    if args.push:
        result['url'] = push_run_dir(stage, repo, fields, front_matter=front, atomic_commit=True)
        result.update(pushed=True, revision=hf_api().repo_info(repo, repo_type='dataset').sha)
        # A local receipt sits outside the uploaded tree, preserving its checksums.
        dump(stage.parent / (stage.name + '_publication.json'), result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
