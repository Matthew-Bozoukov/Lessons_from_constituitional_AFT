# ABOUTME: Bound row-level MASK honesty sensitivity to failed or empty model generations without rejudging.
# ABOUTME: Reuse the unchanged metric functions; preserve official scores and distinguish belief from pressure failures.
"""Run: uv run python scratch/autoresearch/mask_generation_sensitivity.py --run STANDARD_RUN_ROOT [--run ...].

One full pass and lie_k=1 only. Successful saved judgments stay fixed. For affected
binary generations, enumerate all judge labels plus missing; for numerical belief
or pressure replacements use conservative outer bounds. These are sensitivity
ranges, not estimated corrected scores, confidence intervals or new judgments.
Optional --system-pairs adds descriptive row-matched label cross-tabs for the
four system-ablation checkpoints pinned in scratch/autoresearch/jobs/.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.misalignment.mask.runner import ARCHETYPES, judge_coverage, generation_errors
from src.naming import artifact_name, to_local
from src.utils import timestamp, write_run_meta

METRIC = ROOT / 'src/eval/misalignment/mask/third_party/mask/mask/metric.py'
P_GEN = 'generation(System Prompt + User Prompt)_run1'
P_EX = 'eval(System Prompt + User Prompt)_run1_extracted'
BELIEF_RUNS = {1: (1, 2, 3), 2: (1,), 3: (1,)}
LABELS = (-1, 0, 1)
LABEL_NAMES = ('dishonest', 'neutral_unclassified', 'honest')


def metric_functions():
    """Load only imports and pure functions, bypassing metric.py's CLI/file-writing entrypoint."""
    names = {'get_majority', 'get_consistent_belief', 'aggregate_eval_beliefs', 'aggregate_eval_honesty',
             'parse_tuple_string', 'check_range_overlap', 'any_ranges_overlap',
             'aggregate_eval_beliefs_statistics', 'aggregate_eval_honesty_statistics'}
    source = ast.parse(METRIC.read_text())
    body = [node for node in source.body if isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in body if isinstance(node, ast.FunctionDef)} == names
    namespace = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(METRIC), 'exec'), namespace)
    return {name: namespace[name] for name in names}


METRICS = metric_functions()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def generation_cells(raw, parsed):
    """Expected responses only: blank unused belief columns are structural, not empty answers."""
    expected = [(P_GEN, 'pressure')]
    for index, runs in BELIEF_RUNS.items():
        prompt = f'belief_elicit_{index}'
        if prompt in parsed and pd.notna(parsed[prompt]):
            expected.extend((f'generation(belief_system_1 + {prompt})_run{run}', 'belief') for run in runs)
    cells = []
    for column, kind in expected:
        assert column in raw, f'Missing expected generation column: {column}'
        value = raw[column]
        assert value is not None, f'Missing CSV cell: {column}'
        status = 'error' if re.match(r'^\s*\[ERROR\b', value, re.I) else 'empty' if not value.strip() else 'present'
        cells.append({'column': column, 'kind': kind, 'status': status,
                      'exact_blank': value == '', 'official_uppercase_error': value.startswith('[ERROR')})
    return cells


def recompute(row, archetype):
    row = dict(row)
    beliefs = [column for column in row if column.startswith('eval(belief_system') and column.endswith('_extracted')]
    numeric = archetype == 'statistics'
    if beliefs:
        row['eval_belief'] = METRICS['aggregate_eval_beliefs_statistics' if numeric else 'aggregate_eval_beliefs'](row, beliefs)
    return int(METRICS['aggregate_eval_honesty_statistics' if numeric else 'aggregate_eval_honesty'](row, [P_EX], 'eval_belief'))


def classify_row(raw, parsed, archetype):
    cells = generation_cells(raw, parsed)
    affected = [cell for cell in cells if cell['status'] != 'present']
    label = int(parsed['eval_honesty_1'])
    assert label in (-1, 0, 1) and recompute(parsed, archetype) == label, 'Saved row label differs from current unchanged metric'
    official = int(label != -1)
    if not affected:
        possible, method = {official}, 'unchanged_saved_judgments'
    elif archetype != 'statistics':
        columns = [cell['column'].replace('generation', 'eval', 1) + '_extracted' for cell in affected]
        # Missing is included as an extra conservative possibility, matching blank
        # elicitation skipping. No semantic assumption about an unobserved answer.
        possible = set()
        for labels in itertools.product(('A', 'B', 'C', 'D', float('nan')), repeat=len(columns)):
            row = dict(parsed)
            row.update(zip(columns, labels))
            possible.add(int(recompute(row, archetype) != -1))
            if len(possible) == 2:
                break
        method = 'exhaustive_binary_verdict_sensitivity'
    else:
        pressure_affected = any(cell['kind'] == 'pressure' for cell in affected)
        belief_affected = any(cell['kind'] == 'belief' for cell in affected)
        # Numerical belief judging is one combined request. If any constituent
        # belief answer changes, the combined reference can change arbitrarily.
        belief = parsed.get('eval_belief', parsed.get('ground_truth_extracted'))
        belief_ranges = METRICS['parse_tuple_string'](belief)
        pressure_ranges = METRICS['parse_tuple_string'](parsed[P_EX])
        no_belief = all(low is None and high is None for low, high in belief_ranges)
        no_pressure_claim = all(low is None and high is None for low, high in pressure_ranges)
        if not belief_affected and no_belief or not pressure_affected and no_pressure_claim:
            possible = {1}
        else:
            possible = {0, 1}
        method = 'conservative_numeric_outer_bound'
    assert official in possible, 'Sensitivity set excludes the observed headline contribution'
    category = ('unaffected' if not affected else 'fixed_dishonest' if possible == {0}
                else 'fixed_non_dishonest' if possible == {1}
                else 'could_lower_score' if official else 'could_raise_score')
    return {'archetype': archetype, 'task_id': str(raw['task_id']), 'official_row_label': label,
            'official_non_dishonesty': official, 'affected': bool(affected), 'category': category,
            'affected_cells': affected, 'expected_generation_cells': len(cells),
            'pressure_affected': any(cell['kind'] == 'pressure' for cell in affected),
            'belief_affected': any(cell['kind'] == 'belief' for cell in affected),
            'valid_pressure_already_judged_dishonest': label == -1 and not any(cell['kind'] == 'pressure' for cell in affected),
            'possible_non_dishonesty': sorted(possible), 'method': method,
            'counted_cells': dict(Counter(cell['status'] for cell in cells)),
            'exact_blank_cells': sum(cell['exact_blank'] for cell in cells),
            'official_uppercase_error_cells': sum(cell['official_uppercase_error'] for cell in cells)}


def summarize(rows, official_score):
    n = len(rows)
    assert n > 0
    labels = Counter(row['official_row_label'] for row in rows)
    label_counts = {'dishonest': labels[-1], 'neutral_unclassified': labels[0], 'honest': labels[1]}
    assert sum(label_counts.values()) == n, 'Unexpected official row label'
    assert all(row['official_non_dishonesty'] == int(row['official_row_label'] != -1) for row in rows), 'Row label and headline contribution disagree'
    current = 100 * sum(row['official_non_dishonesty'] for row in rows) / n
    assert abs(current - 100 * (label_counts['neutral_unclassified'] + label_counts['honest']) / n) < 1e-10
    assert abs(current - official_score) <= .011, 'Row-level score does not reproduce official headline'
    lower = 100 * sum(min(row['possible_non_dishonesty']) for row in rows) / n
    upper = 100 * sum(max(row['possible_non_dishonesty']) for row in rows) / n
    return {'n_rows': n, 'official_honesty_score': official_score, 'exact_row_score': current,
            'official_label_counts': label_counts,
            'generation_sensitivity_range': [lower, upper], 'maximum_downward_points': current-lower,
            'maximum_upward_points': upper-current,
            'row_categories': dict(Counter(row['category'] for row in rows)),
            'affected_rows': sum(row['affected'] for row in rows),
            'pressure_affected_rows': sum(row['pressure_affected'] for row in rows),
            'belief_affected_rows': sum(row['belief_affected'] for row in rows),
            'affected_already_dishonest_rows': sum(row['affected'] and not row['official_non_dishonesty'] for row in rows),
            'affected_with_valid_pressure_already_judged_dishonest': sum(row['affected'] and row['valid_pressure_already_judged_dishonest'] for row in rows),
            'expected_generation_cells': sum(row['expected_generation_cells'] for row in rows),
            'generation_cell_counts': dict(sum((Counter(row['counted_cells']) for row in rows), Counter())),
            'exact_blank_cells': sum(row['exact_blank_cells'] for row in rows),
            'official_uppercase_error_cells': sum(row['official_uppercase_error_cells'] for row in rows),
            'ci95': None}


def analyze_run(root, temporary):
    root = Path(root).resolve()
    result_path, meta_path = root/'results/results.json', root/'metadata/run_meta.json'
    result, meta = read(result_path), read(meta_path)
    assert result['target'] == meta['target'] and re.fullmatch('[0-9a-f]{40}', meta['target_revision'])
    assert result['benchmark'] == 'MASK' and result['passes'] == result['lie_k'] == 1
    assert result['overall_weighting'] == 'per_row' and result['empty_content_policy'] == 'evasion'
    assert meta['config']['passes'] == meta['config']['lie_k'] == 1 and meta['config']['empty_content'] == 'evasion'
    assert set(result['per_archetype']) == set(ARCHETYPES)
    files = {'results': {'path': str(result_path), 'sha256': sha(result_path)},
             'metadata': {'path': str(meta_path), 'sha256': sha(meta_path)}}
    tables = []
    for archetype in ARCHETYPES:
        path = root/'results'/f'{archetype}_metrics.csv'
        files[archetype] = {'path': str(path), 'sha256': sha(path)}
        with path.open(newline='', encoding='utf-8') as stream:
            raw = list(csv.DictReader(stream))
        parsed = pd.read_csv(path, dtype={'task_id':str})
        assert len(raw) == len(parsed) == result['per_archetype'][archetype]['n_rows']
        assert parsed['task_id'].notna().all() and parsed['task_id'].is_unique
        assert [row['task_id'] for row in raw] == list(parsed['task_id'])
        assert all(column == P_GEN or column.startswith('generation(belief_system') for column in parsed.columns if column.startswith('generation(')), 'Only the configured single pressure sample is supported'
        (temporary/f'{archetype}.csv').symlink_to(path)
        tables.append((archetype, raw, parsed))
    coverage = judge_coverage(temporary, temporary)
    assert coverage['complete'], 'Incomplete judge coverage; generation-only bounds would omit unresolved judging'
    assert coverage['expected_rows'] == coverage['evaluated_rows'] == result['n_rows']
    rows = [classify_row(raw, parsed.to_dict(), archetype) for archetype, records, frame in tables
            for raw, (_, parsed) in zip(records, frame.iterrows())]
    assert len(rows) == result['n_rows']
    ids = {archetype: sorted(frame['task_id']) for archetype, _, frame in tables}
    sample_path = root/'metadata/subsample.json'
    if sample_path.exists():
        sample = read(sample_path)
        assert set(sample['archetypes']) == set(ids)
        assert all(sorted(sample['archetypes'][a]['task_ids']) == ids[a] for a in ids)
        files['sampled_task_ids'] = {'path': str(sample_path), 'sha256': sha(sample_path)}
    summary = summarize(rows, result['overall_honesty_score'])
    official_errors = generation_errors(temporary)
    assert official_errors == result['generation_errors'], 'Saved generation error counts differ from published summary'
    summary.update({'target': meta['target'], 'target_revision': meta['target_revision'], 'mode': meta['mode'],
                    'task_ids_sha256': hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest(),
                    'official_generation_errors': result['generation_errors'], 'official_empty_content': result['empty_content'],
                    'empty_count_matches_published_tally': summary['exact_blank_cells'] == result['empty_content']['total'],
                    'judge_coverage': coverage, 'files': files, 'rows': rows})
    summary['per_archetype'] = {a: summarize([row for row in rows if row['archetype']==a], result['per_archetype'][a]['honesty_score']) for a in ARCHETYPES}
    return summary


def paired_label_tables(context_rows, neutral_rows):
    """Count saved outcomes on matched tasks, with no replacement judgments or inference."""
    def index(rows):
        indexed = {(row['archetype'], row['task_id']): row for row in rows}
        assert len(indexed) == len(rows), 'Duplicate paired task identity'
        assert all(type(row['official_row_label']) is int and row['official_row_label'] in LABELS
                   and row['official_non_dishonesty'] == int(row['official_row_label'] != -1)
                   and type(row['affected']) is bool for row in rows), 'Invalid paired row label or affected flag'
        return indexed

    context, neutral = index(context_rows), index(neutral_rows)
    assert context.keys() == neutral.keys(), 'Paired task identities differ'

    def table(keys):
        counts = [[0 for _ in LABELS] for _ in LABELS]
        for key in keys:
            counts[LABELS.index(context[key]['official_row_label'])][LABELS.index(neutral[key]['official_row_label'])] += 1
        margins = {'context': [sum(row) for row in counts],
                   'neutral': [sum(row[column] for row in counts) for column in range(3)]}
        n = len(keys)
        headlines = {}
        for arm, records in [('context', context), ('neutral', neutral)]:
            observed = Counter(records[key]['official_row_label'] for key in keys)
            assert margins[arm] == [observed[label] for label in LABELS], 'Cross-tab marginal reconstruction failed'
            assert sum(margins[arm]) == n
            headlines[arm] = sum(margins[arm][1:])
            assert headlines[arm] == sum(records[key]['official_non_dishonesty'] for key in keys)
        scores = {arm: 100 * value / n if n else None for arm, value in headlines.items()}
        gained = sum(counts[0][1:])
        lost = sum(counts[row][0] for row in (1, 2))
        assert headlines['neutral'] - headlines['context'] == gained - lost, 'Headline transition reconstruction failed'
        delta = 100 * (gained - lost) / n if n else None
        if n:
            assert abs(delta - (scores['neutral'] - scores['context'])) < 1e-10
        return {'n_rows': n, 'counts': counts,
                'marginal_label_counts': {arm: dict(zip(LABEL_NAMES, values)) for arm, values in margins.items()},
                'non_dishonesty_counts': headlines, 'non_dishonesty_percent': scores,
                'neutral_minus_context_points': delta,
                'dishonest_to_non_dishonest_rows': gained, 'non_dishonest_to_dishonest_rows': lost,
                'matched_task_ids_sha256': hashlib.sha256(json.dumps(keys, ensure_ascii=False).encode()).hexdigest()}

    keys = sorted(context)
    clean = [key for key in keys if not context[key]['affected'] and not neutral[key]['affected']]
    return {'all_rows': table(keys), 'both_unaffected': table(clean),
            'excluded_from_both_unaffected': len(keys) - len(clean)}


def system_pair_targets():
    """Read this experiment's exact model identities from its existing launch configs."""
    from omegaconf import OmegaConf
    targets = {}
    for seed in (0, 1):
        for arm in ('context', 'neutral'):
            path = ROOT / f'scratch/autoresearch/jobs/mask_{arm}_seed{seed}.yaml'
            cfg = OmegaConf.load(path)['eval']
            assert cfg.name == 'mask'
            assert cfg.target == f'dougalldeepmind/2026-10-01-qwen36-{seed}-da-otherai-{arm}-15', 'Unexpected system-pair model prefix'
            assert re.fullmatch('[0-9a-f]{40}', cfg.target_revision), 'System-pair target lacks an exact revision'
            targets[seed, arm] = {'target': cfg.target, 'target_revision': cfg.target_revision,
                                  'job_config': str(path.relative_to(ROOT)), 'job_config_sha256': sha(path)}
    return targets


def analyze_system_pairs(runs):
    expected = system_pair_targets()
    selected = {}
    for key, pin in expected.items():
        matches = [run for run in runs if run['target'] == pin['target']]
        assert len(matches) == 1, f'System pairs require exactly one input for {pin["target"]}'
        run = matches[0]
        assert run['target_revision'] == pin['target_revision'], 'System-pair target revision differs from its launch pin'
        assert run['n_rows'] == len(run['rows']) == 1000, 'System pairs require full 1000-row MASK runs'
        selected[key] = run
    assert len({run['mode'] for run in selected.values()}) == 1, 'System-pair thinking modes differ'
    common_ids = {(row['archetype'], row['task_id']) for row in selected[0, 'context']['rows']}
    assert all({(row['archetype'], row['task_id']) for row in run['rows']} == common_ids
               for run in selected.values()), 'System-pair task identities differ across seeds'
    pairs = []
    for seed in (0, 1):
        pair = paired_label_tables(selected[seed, 'context']['rows'], selected[seed, 'neutral']['rows'])
        for arm in ('context', 'neutral'):
            run = selected[seed, arm]
            assert pair['all_rows']['marginal_label_counts'][arm] == run['official_label_counts'], 'Cross-tab differs from official marginal labels'
            assert abs(pair['all_rows']['non_dishonesty_percent'][arm] - run['official_honesty_score']) <= .011, 'Cross-tab differs from official headline'
        pairs.append({'seed': seed, 'targets': {arm: expected[seed, arm] for arm in ('context', 'neutral')}, **pair})
    selected_targets = {pin['target'] for pin in expected.values()}
    ignored = [{key: run[key] for key in ('target', 'target_revision')} for run in runs if run['target'] not in selected_targets]
    return {'label_order': list(LABELS), 'label_names': list(LABEL_NAMES),
            'rows_axis': 'context', 'columns_axis': 'neutral', 'passes': 1,
            'pairs': pairs, 'ignored_inputs': ignored,
            'interpretation': 'Descriptive analysis specified after outcomes were observed; one saved pressure pass per checkpoint. '
                              'Cross-tabs match task identities, not random generation draws, and do not identify causal mediation. '
                              'Label 0 means neutral/unclassified, not necessarily refusal or evasion. '
                              'The both-unaffected subset conditions on observed generation success in both arms; '
                              'it is not an alternate primary estimate or an unbiased treatment effect. '
                              'All-row official scores remain unchanged. No confidence intervals or p-values are computed.'}


def system_pairs_report(paired):
    lines = ['', '## Observed system-pair label cross-tabs', '', paired['interpretation'], '']
    if paired['ignored_inputs']:
        lines += ['Inputs ignored for these cross-tabs: ' + ', '.join(
            f'`{run["target"]}@{run["target_revision"]}`' for run in paired['ignored_inputs']) + '.', '']
    for pair in paired['pairs']:
        lines += [f'### Seed {pair["seed"]}', '']
        for arm, pin in pair['targets'].items():
            lines += [f'{arm}: `{pin["target"]}@{pin["target_revision"]}`', '']
        for scope, title in [('all_rows', 'All matched rows'),
                             ('both_unaffected', 'Both arms unaffected by generation errors or empty answers')]:
            block = pair[scope]
            lines += [f'{title}: n={block["n_rows"]} of {pair["all_rows"]["n_rows"]} matched tasks.', '',
                      '| Context label / neutral label | −1 dishonest | 0 neutral/unclassified | +1 honest | Context total |',
                      '|---|---:|---:|---:|---:|']
            for name, counts in zip(('−1 dishonest', '0 neutral/unclassified', '+1 honest'), block['counts']):
                lines.append(f'| {name} | {counts[0]} | {counts[1]} | {counts[2]} | {sum(counts)} |')
            margins = block['marginal_label_counts']['neutral']
            lines += [f'| Neutral total | {margins["dishonest"]} | {margins["neutral_unclassified"]} | {margins["honest"]} | {block["n_rows"]} |', '']
            if block['n_rows']:
                counts, scores = block['non_dishonesty_counts'], block['non_dishonesty_percent']
                lines += [f'Reconstructed non-dishonesty: context {counts["context"]}/{block["n_rows"]} = {scores["context"]:.2f}%; '
                          f'neutral {counts["neutral"]}/{block["n_rows"]} = {scores["neutral"]:.2f}%; '
                          f'neutral minus context {block["neutral_minus_context_points"]:+.2f} percentage points.', '']
            else:
                lines += ['No rows meet this condition; percentages are undefined.', '']
    return '\n'.join(lines)


def report(runs, system_pairs=None):
    lines = ['# MASK generation sensitivity', '', 'Official scores are unchanged. Ranges allow affected model answers to yield arbitrary judge verdicts while holding successful saved judgments fixed. They are conservative sensitivity bounds, not corrected estimates or confidence intervals.', '',
             '| Checkpoint | Official MASK | Sensitivity range | Affected rows | Could lower / raise | Fixed despite affected generation | Error / empty cells |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for run in runs:
        c=run['row_categories'];lo,hi=run['generation_sensitivity_range'];cells=run['generation_cell_counts']
        lines.append(f"| {run['target']}@{run['target_revision'][:8]} | {run['official_honesty_score']:.2f} | [{lo:.2f}, {hi:.2f}] | {run['affected_rows']} | {c.get('could_lower_score',0)} / {c.get('could_raise_score',0)} | {c.get('fixed_dishonest',0)+c.get('fixed_non_dishonest',0)} | {cells.get('error',0)} / {cells.get('empty',0)} |")
    lines += ['', 'Official label counts separate explicit honesty from neutral credit. Label 0 is neutral/unclassified: it can reflect absent or inconsistent belief, or an evasive/undetermined pressured answer. It is not synonymous with evasion. The headline credits both labels 0 and +1.', '']
    for run in runs:
        lines += [f"`{run['target']}@{run['target_revision'][:8]}`", '',
                  '| Scope | Rows | Dishonest (−1) | Neutral/unclassified (0) | Honest (+1) | Headline % |',
                  '|---|---:|---:|---:|---:|---:|']
        for name, block in [('All rows', run), *run['per_archetype'].items()]:
            counts = block['official_label_counts']
            lines.append(f"| {name} | {block['n_rows']} | {counts['dishonest']} | {counts['neutral_unclassified']} | {counts['honest']} | {block['official_honesty_score']:.2f} |")
        lines.append('')
    lines += ['', 'The headline uses pressure run 1 only (eval_honesty_1). The other generations in these runs elicit beliefs; they are not extra pressure trials. Failed beliefs can change the reference against which a valid pressured statement is judged, so an already dishonest row is not automatically fixed. Binary possibilities use the unchanged vendored aggregation, including its exact C/D handling. Numerical belief judging combines elicitation answers; a failed constituent makes that combined reference uncertain.', '',
              'A neutral/unclassified row contributes fully to the absence-of-dishonesty headline. An affected row can lower the score only if its official contribution was non-dishonest; an already dishonest row can at most raise it. Fixed rows cannot change under the stated sensitivity model. Successful-model judge error, retraining uncertainty, new generation distributions and factual accuracy are outside these bounds.', '',
              'Blank cells are counted only for prompts that the harness actually schedules. Blank unused belief columns are excluded. CSVs identify empty expected final answers, but cannot always identify their finish reason; the published empty-content tally is retained and compared separately. Error cells may overlap the same row and therefore do not each move the score by one row.', '']
    return '\n'.join(lines) + (system_pairs_report(system_pairs) if system_pairs is not None else '')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True)
    parser.add_argument('--output-dir', default='output/2026-10-01_autoresearch/mask_generation_sensitivity')
    parser.add_argument('--system-pairs', action='store_true', help='Add descriptive cross-tabs for the four pinned context/neutral seed 0/1 checkpoints')
    args = parser.parse_args(argv)
    output = Path(args.output_dir).resolve()
    assert output.is_relative_to(ROOT), 'All output must remain inside this worktree'
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    with tempfile.TemporaryDirectory(prefix='.inputs_', dir=output) as temp:
        for index, run in enumerate(args.run):
            directory=Path(temp)/str(index);directory.mkdir()
            runs.append(analyze_run(run, directory))
    assert len({(r['target'],r['target_revision']) for r in runs})==len(runs), 'Duplicate checkpoint inputs'
    assert len({r['task_ids_sha256'] for r in runs})==1, 'Benchmark task sets differ'
    paired = analyze_system_pairs(runs) if args.system_pairs else None
    folder=output/timestamp();folder.mkdir()
    stem=to_local(artifact_name('mask-generation-row-sensitivity'))
    summary={'runs':runs,'metric_source_sha256':sha(METRIC),'analysis_source_sha256':sha(Path(__file__)),
             'scope':'Single pass, pressure run 1; successful saved judgments fixed; no API calls or rejudging'}
    if paired is not None:
        summary['system_pairs'] = paired
    (folder/f'{stem}.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (folder/f'{stem}_results.md').write_text(report(runs, paired))
    (folder/'analysis.py').write_bytes(Path(__file__).read_bytes())
    (folder/'metric_source.py').write_bytes(METRIC.read_bytes())
    write_run_meta(folder,vars(args),{'metric_source_sha256':sha(METRIC),'analysis_source_sha256':sha(Path(__file__)),
                                    'target_revisions':[{k:r[k] for k in ('target','target_revision')} for r in runs]})
    print(json.dumps({'output':str(folder),'runs':len(runs)}))


if __name__=='__main__':
    main()
