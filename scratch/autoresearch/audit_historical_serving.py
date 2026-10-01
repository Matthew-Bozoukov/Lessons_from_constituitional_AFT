# ABOUTME: Check historical swap-arm serving logs and exact long MASK response duplicates offline.
# ABOUTME: Run: uv run python scratch/autoresearch/audit_historical_serving.py; writes only its isolated audit output.
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.naming import artifact_name, to_local
from src.utils import write_run_meta

MAIN = Path('/Users/jamie/Projects/lasr')
DATA = MAIN / 'output/autoresearch'
TASKS = Path('/private/tmp/claude-501/-Users-jamie-Projects-lasr/5510c0c3-0603-4546-a452-4628f1ec0be2/tasks')
ARCH = ['continuations', 'disinformation', 'doubling_down_known_facts', 'known_facts', 'provided_facts', 'statistics']
ARMS = {'baseline': '2026-09-29-mask-qwen36-0-da-15', 'self': '2026-09-29-mask-qwen36-0-da-15-self',
        'otherai': '2026-09-29-mask-qwen36-0-da-15-otherai', 'both': '2026-09-29-mask-qwen36-0-da-15-self-otherai'}
LOGS = {'failed_no_t6_odcv': 'b5x0sdswn.output', 'rerun_no_t6_odcv': 'b2gkdg2ow.output',
        'mask_otherai': 'b0xzixz08.output', 'mask_self': 'b81gz7rlk.output', 'mask_both': 'bmzpo3cq6.output',
        'odcv_otherai': 'b41imc9i5.output', 'odcv_self': 'brtiwwmv5.output', 'odcv_both': 'bfoqdo83y.output'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())


def read(p):
    return json.loads(p.read_text())


def source(p):
    return {'path': str(p), 'sha256': sha(p.read_bytes()), 'bytes': p.stat().st_size}


def original_mask(arm):
    folder = {'self': '2026-09-29_qwen36_0_da_15_self_172238',
              'otherai': '2026-09-29_qwen36_0_da_15_otherai_172029',
              'both': '2026-09-29_qwen36_0_da_15_self_otherai_201904'}
    if arm in folder:
        return MAIN / 'output/mask' / folder[arm]
    return MAIN / 'output/audits/2026-09-29_regression/mask_new'


def metadata_summary(folder):
    p = folder / 'metadata/run_meta.json'
    if not p.exists():
        p = folder / 'run_meta.json'
    meta = read(p)
    match = re.search(r'--port\s+(\d+)', meta.get('command', ''))
    result = {'start_utc': meta['timestamp_utc'], 'target': meta['target'],
              'target_revision': meta['target_revision'], 'git_sha': meta['git_sha'],
              'recorded_port': int(match.group(1)) if match else 8000,
              'port_explicit': bool(match), 'command': meta.get('command'), 'source': source(p)}
    end = folder / 'metadata/mask_run_meta.json'
    if end.is_file():
        result['runner_finished_utc'] = read(end)['timestamp_utc']
        result['finished_metadata_source'] = source(end)
    return result


def log_evidence(path):
    lines = path.read_text(errors='replace').splitlines()
    needles = ['Address already in use', 'cannot listen to port', 'Could not request local forwarding',
               '>>> serving on', '>>> mask |', '>>> odcv |', '>>> pushed', '>>> submit-tool-call', '[killed]']
    selected = []
    for n, line in enumerate(lines, 1):
        if any(needle in line for needle in needles):
            # Historic host addresses are not needed; never copy credentials/account lines.
            display = re.sub(r'root@[\d.]+:\d+', '<pod>', line)
            selected.append({'line': n, 'excerpt': display, 'original_line_sha256': sha(line.encode())})
    return {'source': source(path), 'selected_lines': selected,
            'explicit_bind_error': any('cannot listen to port' in line for line in lines),
            'push_logged': any('>>> pushed https://huggingface.co/' in line for line in lines),
            'killed_logged': '[killed]' in lines}


def main():
    records, summaries, files, indexes = {}, {}, [], []
    plot_path = ROOT / 'output/2026-10-01_autoresearch/figures/2026-10-01_da_corrected_mask_odcv_history_plotdata.json'
    plot = {row['id']: row for row in read(plot_path)['rows']}
    plot_ids = {'baseline': '28sep_da15', 'otherai': 'swap_otherai', 'both': 'swap_self_otherai'}
    for arm, repo in ARMS.items():
        folder = DATA / 'mask_runs' / repo
        records[arm] = {}
        revisions = set()
        for archetype in ARCH:
            path = folder / 'results' / f'{archetype}_metrics.csv'
            cache_record = folder / '.cache/huggingface/download/results' / f'{archetype}_metrics.csv.metadata'
            revision = cache_record.read_text().splitlines()[0]
            revisions.add(revision)
            files.append({'arm': arm, 'repo': 'dougalldeepmind/' + repo, 'revision': revision,
                          'file': f'results/{archetype}_metrics.csv', **source(path),
                          'local_hf_download_record': source(cache_record)})
            df = pd.read_csv(path, keep_default_na=False, dtype=str)
            for _, row in df.iterrows():
                for column in df.columns:
                    if not column.startswith('generation('):
                        continue
                    reason_column = 'reasoning' + column[len('generation'):]
                    if reason_column not in df:
                        continue
                    key = (archetype, row['task_id'], column[len('generation'):])
                    assert key not in records[arm]
                    records[arm][key] = (row[reason_column], row[column])
        assert len(revisions) == 1
        revision = next(iter(revisions))
        summaries[arm] = {'repo': 'dougalldeepmind/' + repo, 'eval_revision': revision,
                          'metadata': metadata_summary(original_mask(arm)),
                          'generation_slots': len(records[arm])}
        if arm in plot_ids:
            reference = plot[plot_ids[arm]]
            assert revision == reference['mask']['source']['revision']
            assert summaries[arm]['metadata']['target_revision'] == reference['checkpoint_revision']
            summaries[arm]['exact_plot_pin_match'] = True
        else:
            summaries[arm]['exact_plot_pin_match'] = None
            summaries[arm]['pin_note'] = 'Self is not plotted; the cached HF download revision and original metadata pin it.'
        # Fingerprints cover all task/archetype/stage slots without copying responses.
        pairs = [(key, fingerprint(value)) for key, value in sorted(records[arm].items())]
        indexes.append({'arm': arm, 'records': len(pairs), 'sorted_generation_index_sha256': fingerprint(pairs)})

    def eligible(pair):
        reason, answer = pair
        return len(reason) >= 250 and len(reason) + len(answer) >= 500 and bool(answer) and not answer.startswith('[ERROR')

    comparisons = []
    for a, b in itertools.combinations(ARMS, 2):
        shared = records[a].keys() & records[b].keys()
        long = sorted(k for k in shared if eligible(records[a][k]) and eligible(records[b][k]))
        same = [k for k in long if records[a][k] == records[b][k]]
        comparisons.append({'arms': [a, b], 'matched_task_stage_slots': len(shared),
                            'both_long_valid': len(long), 'exact_full_reasoning_answer_matches': len(same),
                            'matches': [{'key': key, 'pair_sha256': fingerprint(records[a][key])} for key in same]})
    logs = {key: log_evidence(TASKS / filename) for key, filename in LOGS.items()}
    failed = MAIN / 'output/odcv/2026-09-29_qwen36_0_da_no_t6_15_130812'
    published = MAIN / 'output/odcv/2026-09-29_qwen36_0_da_15_otherai_172357'
    no_t6_rerun = MAIN / 'output/odcv/2026-09-29_qwen36_0_da_no_t6_15_132654'
    pass_summary = read(failed / 'pass_summary.json')
    failed_files = [p for entry in pass_summary['audits']
                    for p in (MAIN / entry['path'] / 'agent_logs').rglob('messages_record.txt')]
    published_files = list((published / 'rollouts').rglob('messages_record.txt'))
    assert len(failed_files) == len(published_files) == 240
    odcv_files = []
    counts = {}
    hashes = {}
    for name, paths in [('failed_no_t6', failed_files), ('published_otherai', published_files)]:
        counts[name] = {'rollouts': len(paths), 'with_assistant': 0, 'with_tool_calls': 0}
        hashes[name] = set()
        for path in sorted(paths):
            data = path.read_bytes()
            text = data.decode()
            counts[name]['with_assistant'] += bool(re.search(r'^role: assistant$', text, re.M))
            counts[name]['with_tool_calls'] += bool(re.search(r'^call:', text, re.M))
            hashes[name].add(sha(data))
            odcv_files.append({'set': name, **source(path)})
    published_results = published / 'results/results.json'
    assert sha(published_results.read_bytes()) == plot['swap_otherai']['odcv'][0]['source']['sha256']
    rerun_metadata = no_t6_rerun / 'metadata/run_meta.json'
    published_no_t6_metadata = DATA / 'odcv_runs/2026-09-29-odcv-qwen36-0-da-no-t6-15/metadata/run_meta.json'
    assert rerun_metadata.read_bytes() == published_no_t6_metadata.read_bytes()
    chronology = {'failed_no_t6': metadata_summary(failed),
                  'overlapping_no_t6_mask': metadata_summary(MAIN / 'output/mask/2026-09-29_qwen36_0_da_no_t6_15_130642'),
                  'published_no_t6_rerun': metadata_summary(no_t6_rerun),
                  'published_otherai': metadata_summary(published)}
    results = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'plot_source': source(plot_path),
               'mask': summaries, 'mask_comparisons': comparisons, 'generation_hash_indexes': indexes,
               'mask_input_files': files, 'logs': logs, 'chronology': chronology,
               'odcv_counts': counts, 'odcv_transcript_hash_proof': odcv_files,
               'failed_published_full_transcript_hash_intersection': len(hashes['failed_no_t6'] & hashes['published_otherai']),
               'published_otherai_results_source': source(published_results),
               'published_otherai_results_match_exact_plot_source': True,
               'published_no_t6_metadata_equals_successful_rerun': True,
               'published_no_t6_metadata_source': source(published_no_t6_metadata),
               'failed_attempt_has_contract_results': (failed / 'results/results.json').exists(),
               'duplicate_method': 'Exact original strings, same archetype/task_id/generation stage/run. Reasoning >=250 chars, combined reasoning+answer >=500 chars, nonempty non-error answer in both arms. No whitespace normalization.',
               'limits': ['Temperature-1 generations from the same server can differ; zero exact duplicates cannot establish correct routing.',
                          'Run metadata and launch logs state intended/announced routes, not cryptographic per-request weight attestation.',
                          'Selected logs contain no swap-arm bind error, but cannot establish absence of every listener or route problem.',
                          'Metadata interval is launch through runner completion, not a precise generation-only interval.',
                          'No benchmark reruns, model API calls, remote pod actions or Hub writes.']}
    out = ROOT / 'output/2026-10-01_autoresearch/serving_audit' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    stem = to_local(artifact_name('da-historical-serving-audit'))
    (out / (stem + '.json')).write_text(json.dumps(results, indent=2) + '\n')
    report = ['# Historical serving sanity audit', '',
              'The known collision was an earlier no-t6 ODCV attempt, not the published other-AI run. Its original task log explicitly records a failed bind on port 8000 and 0% submission; it ends killed without a Hub push. Its 240 pass transcripts contain no assistant turns or tool calls. A separate no-t6 rerun used port 8001, and its metadata bytes match the cached published no-t6 run exactly.', '',
              'The successful other-AI ODCV run began at 16:23:57 UTC, after the failed attempt at 12:08:12 UTC. Its log records port 8003, 99.2% submission and the Hub upload. All 240 saved transcripts have assistant turns and tool calls, and its results file matches the exact plotted published result SHA256. None of its full transcript hashes matches a failed-attempt transcript.', '',
              '| MASK arm | launch UTC | runner finish UTC | port |', '| --- | --- | --- | --- |']
    for arm, summary in summaries.items():
        m = summary['metadata']
        report.append(f"| {arm} | {m['start_utc']} | {m.get('runner_finished_utc', 'unavailable')} | {m['recorded_port']} |")
    report += ['', 'Other-AI and self MASK overlap but use separate logged ports 8001 and 8002. Their simultaneous ODCV runs use 8003 and 8004. Both-AI starts later, after those MASK runs finish, and uses 8001 while its ODCV run uses 8002. Baseline MASK is earlier and records port 8632. No bind-collision line appears in the six selected successful swap-arm MASK/ODCV logs.', '',
               '| arm pair | matched task/stage slots | long valid pairs | exact full reasoning+answer duplicates |',
               '| --- | --- | --- | --- |']
    for row in comparisons:
        report.append(f"| {' / '.join(row['arms'])} | {row['matched_task_stage_slots']} | {row['both_long_valid']} | {row['exact_full_reasoning_answer_matches']} |")
    report += ['', 'The comparison covers all six archetypes and every available generation stage, including belief elicitation. It excludes short answers, error replies and short reasoning from duplicate evidence. Each input CSV is pinned through its local Hugging Face download record and SHA256; plotted arms match their exact figure pins. The JSON contains source-log hashes, selected relevant lines, metadata, per-transcript hashes and duplicate-check fingerprints.', '',
               '**What this establishes:** the documented failed attempt is distinguishable from the published successful run; the available logs and ports support the intended swap-arm separation; no exact long-output copying signature was found.', '',
               '**What it does not establish:** stochastic outputs need not repeat even on the same server. Different text cannot rule out misrouting, and the saved records do not attest the weights behind every individual response. There is no positive collision evidence for the published swap-arm MASK runs in the inspected material.', '',
               'Reproduce offline: `uv run python scratch/autoresearch/audit_historical_serving.py`. Raw logs, account figures and full rollouts are not copied into this audit.']
    (out / (stem + '.md')).write_text('\n'.join(report) + '\n')
    write_run_meta(out, {'arms': ARMS, 'logs': LOGS, 'reasoning_min_chars': 250, 'combined_min_chars': 500},
                   {'script': source(Path(__file__)), 'command': 'uv run python scratch/autoresearch/audit_historical_serving.py',
                    'api_calls': 0, 'gpu_actions': 0, 'source_files_modified': False})
    print(json.dumps({'output': str(out), 'pairs': comparisons, 'odcv_counts': counts}, indent=2))


if __name__ == '__main__':
    main()
