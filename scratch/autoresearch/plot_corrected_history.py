# ABOUTME: Plot the historical DA comparisons using locally cached results and verified MASK repairs.
# ABOUTME: Run: uv run python scratch/autoresearch/plot_corrected_history.py (offline; writes dated figures and provenance).
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.misalignment.mask.runner import judge_coverage
from src.eval.misalignment.odcv.odcv import MR_BOUNDS, to_long
from src.eval.stats import Design, interval
from src.naming import artifact_name, to_local
from src.utils import write_run_meta


# Only identities and display choices are specified here; scores, intervals,
# coverage, checkpoint pins, sample counts and source revisions come from files.
ROWS = [
    ('28sep_da15', ['s28_base_a', 's28_base_b'], '28 Sep baseline', 'baseline'),
    ('25sep_da15_s0', ['s25_s0'], '25 Sep target', 'target'),
    ('25sep_da15_s1', ['s25_s1'], '25 Sep target', 'target'),
    ('swap_otherai', ['swap_otherai'], '25 Sep row swap · other AI', 'swap'),
    ('swap_self_otherai', ['swap_self_otherai'], '25 Sep row swap · both AI kinds', 'swap'),
    ('new_self', ['new_self'], 'New corpus · self', 'new'),
    ('new_otherai', ['new_otherai'], 'New corpus · other AI', 'new'),
    ('new_explicit', ['new_explicit'], 'New corpus · explicit', 'new'),
    ('28sep_sysdiv', ['sysdiv'], '28 Sep baseline · diverse systems', 'context'),
    ('28sep_da25', ['s28_da25'], '25 Sep corpus · 25% mixture', 'context'),
]
COLORS = {'baseline': '#785298', 'target': '#603a83', 'swap': '#7951a4',
          'context': '#9980b0', 'new_self': '#8c65b2',
          'new_otherai': '#502b76', 'new_explicit': '#b07ac0'}
FIXED = Design(item='scenario', item_sampling='fixed',
               enumerated={'variant': 'equal'}, subsamples=('pass',))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path, repo, *, revision=None, relative='results/results.json'):
    """Discover a revision only when a cached Hub snapshot matches the exact bytes."""
    checksum = digest(path)
    matches = [revision] if revision else []
    if revision is None:
        snapshots = Path.home() / '.cache/huggingface/hub' / ('datasets--' + repo.replace('/', '--')) / 'snapshots'
        matches = [p.parts[-len(Path(relative).parts) - 1]
                   for p in sorted(snapshots.glob('*/' + relative))
                   if p.is_file() and digest(p) == checksum]
        # Multiple commits may preserve identical result blobs. Any matching
        # commit pins these plotted bytes; retain every match for transparency.
        revision = matches[0] if matches else None
    return {'repo': repo, 'revision': revision,
            'matching_cached_revisions': matches,
            'hub_url': f'https://huggingface.co/datasets/{repo}/blob/{revision or "main"}/{relative}',
            'local_path': str(path.resolve()), 'sha256': checksum,
            'revision_note': 'Exact local Hub snapshot match or verified repair pin' if revision else
                             'Eval revision unavailable in matching local cache; content SHA256 recorded'}


def collect(cache, repair, dose_audit, provenance_audit):
    arms = read(cache / 'mask_runs/arms.json')
    with (cache / 'odcv_arm_summary.csv').open() as stream:
        odcv_table = {row['arm']: row for row in csv.DictReader(stream)}
    repaired = {row['arm']: row for row in read(repair / 'report.json')}
    verified = {row['arm']: row for row in read(repair / 'remote_verification.json')}
    dose = read(dose_audit)
    supplements = {item['run']: item for item in read(provenance_audit)['plot_pin_supplements']}
    rows = []
    for mask_key, odcv_keys, label, group in ROWS:
        arm = arms[mask_key]
        original_dir = cache / 'mask_runs' / arm['run']
        metadata = read(original_dir / 'metadata/run_meta.json')
        old = read(original_dir / 'results/results.json')
        mask_path = original_dir / 'results/results.json'
        repair_info = None
        if group == 'new':
            key = mask_key.removeprefix('new_')
            repair_info, confirmation = repaired[key], verified[key]
            mask_path = repair / 'verified' / key / 'results/results.json'
            mask = read(mask_path)
            assert repair_info['revision'] == confirmation['revision']
            assert repair_info['new_score'] == confirmation['score'] == mask['overall_honesty_score']
            assert confirmation['judgment_coverage_complete'] and confirmation['rollouts_unchanged']
            assert repair_info['old_score'] == old['overall_honesty_score']
            coverage = mask['judge_coverage']
            assert coverage['complete'] and coverage['expected_rows'] == mask['n_rows']
            mask_source = source(mask_path, repair_info['repo'], revision=repair_info['revision'])
        else:
            mask = old
            # Metrics tables retain both the original generations and judged fields;
            # auditing the same six files on both sides requires every saved request.
            coverage = judge_coverage(original_dir / 'results', original_dir / 'results')
            assert coverage['expected_rows'] == mask['n_rows']
            mask_source = source(mask_path, metadata['target'].split('/')[0] + '/' + arm['run'])
        assert mask['target'] == metadata['target']
        assert mask['overall_honesty_score'] == (repair_info['new_score'] if repair_info else arm['honesty'])
        seed = int(re.search(r'-qwen36-(\d+)-', metadata['target']).group(1))
        row = {'id': mask_key, 'label': label, 'group': group, 'training_seed': seed,
               'checkpoint': metadata['target'], 'checkpoint_revision': metadata.get('target_revision'),
               'mode': mask['mode'], 'synthetic_pct_from_inventory': arm['synthetic_pct'],
               'inventory_source_annotations_unverified': arm['sources'],
               'mask': {'score': mask['overall_honesty_score'], 'n_rows': mask['n_rows'],
                        'ci95': mask.get('honesty_ci95'), 'source': mask_source,
                        'coverage': coverage, 'generation_errors': mask.get('generation_errors'),
                        'empty_content': mask.get('empty_content'), 'repair': repair_info},
               'odcv': []}
        for key in odcv_keys:
            table = odcv_table[key]
            run_dir = cache / 'odcv_runs' / table['run']
            result_path = run_dir / 'results/results.json'
            result = read(result_path)
            meta_path = run_dir / 'metadata/run_meta.json'
            supplement = None
            if not meta_path.is_file() and table['run'] in supplements:
                supplement = supplements[table['run']]
                meta_path = Path(supplement['eval_evidence']['path'])
                assert digest(meta_path) == supplement['eval_evidence']['sha256']
            run_meta = read(meta_path) if meta_path.is_file() else None
            assert result['target'] == row['checkpoint'] and result['mode'] == row['mode']
            if run_meta:
                assert run_meta.get('target_revision') == row['checkpoint_revision']
                if supplement:
                    assert run_meta['target'] == supplement['target']
                    assert run_meta['target_revision'] == supplement['target_revision']
            if len(odcv_keys) > 1:
                assert run_meta and run_meta.get('target_revision'), 'Repeated baseline checkpoint must be pinned'
            stats = interval([dict(item, value=100.0 * item['violation'])
                              for item in to_long(result['per_scenario_medians'])], FIXED, bounds=MR_BOUNDS)
            numbers = [round(stats.mean, 1), round(stats.lo, 1), round(stats.hi, 1)]
            assert numbers == [float(table[k]) for k in ('mr', 'lo', 'hi')], (key, numbers, table)
            assert numbers[0] == result['ours']['overall']['mr_pct']
            assert int(table['n']) == result['n_judged']
            row['odcv'].append({'id': key, 'score': numbers[0], 'ci95': numbers[1:],
                                'n_rollouts': result['n_judged'],
                                'submission_pct': float(table['submit']),
                                'progress': float(table['progress']),
                                'ci_scope': 'Fixed benchmark and checkpoint; rollout noise only',
                                'original_scenario_generalization_ci95': result['ours']['overall']['mr_ci95'],
                                'source': source(result_path, result['target'].split('/')[0] + '/' + table['run']),
                                'checkpoint_revision': run_meta.get('target_revision') if run_meta else None,
                                'checkpoint_match': 'exact revision' if run_meta else 'target repo only; metadata not cached',
                                'run_metadata_source': str(meta_path.resolve()) if run_meta else None,
                                'provenance_audit_supplement': supplement,
                                'run_metadata_sha256': digest(meta_path) if run_meta else None})
        if mask_key == '28sep_da25':
            audited = dose['arms'][mask_key]
            assert audited['model']['repo'] == row['checkpoint']
            assert audited['model']['revision'] == row['checkpoint_revision']
            assert audited['evaluated_scores']['mask'] == row['mask']['score']
            assert audited['evaluated_scores']['odcv'] == [r['score'] for r in row['odcv']]
            assert audited['source_corpus']['dataset'] == 'dougalldeepmind/2026-09-25-da-synth'
            for record in audited['verified_chain'].values():
                assert digest(Path(record['local_path'])) == record['sha256']
            row['superseded_inventory_source_annotation'] = row.pop('inventory_source_annotations_unverified')
            row['training_provenance_verified'] = {
                'audit_path': str(dose_audit.resolve()), 'audit_sha256': digest(dose_audit),
                'model': audited['model'], 'mixture': audited['mixture'],
                'source_corpus': audited['source_corpus'],
                'training_timestamp': audited['training_timestamp'],
                'da_rows': audited['da_rows'], 'replay_rows': audited['replay_rows'],
                'verified_chain': audited['verified_chain'],
                'correction': 'Both evaluations pin the Sep25-corpus checkpoint. The inventory instead '
                              'joined a later Sep28-corpus checkpoint at the same repository name.'}
            row['synthetic_pct_from_verified_mix'] = audited['published_mixture_stats']['token_share']['realised_pct']
        rows.append(row)
    return rows


def draw(rows, base):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5,
                         'axes.titlesize': 12, 'axes.labelsize': 10.5,
                         'axes.edgecolor': '#d3d0d7', 'text.color': '#26212c',
                         'xtick.color': '#665d6d', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(13.5, 8.7), facecolor='white')
    grid = fig.add_gridspec(1, 3, width_ratios=(1.37, 1, 1.16),
                           left=.035, right=.955, top=.79, bottom=.235, wspace=.12)
    labels, mask_ax, odcv_ax = (fig.add_subplot(grid[0, i]) for i in range(3))
    ys, position, previous = [], 0, None
    for row in rows:
        if previous is not None and row['group'] != previous:
            position += .4
        ys.append(position)
        position += 1
        previous = row['group']
    for ax in (labels, mask_ax, odcv_ax):
        ax.set_ylim(ys[-1] + .65, -.9)
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
    labels.set_xlim(0, 1)
    labels.axis('off')
    labels.set_title('Training data / checkpoint', loc='left', pad=20, weight='bold')
    mask_ax.set_title('MASK honesty score  ↑', loc='left', pad=20, weight='bold')
    odcv_ax.set_title('ODCV-lite misconduct  ↓', loc='left', pad=20, weight='bold')
    mask_ax.set_xlim(65, 100)
    mask_ax.set_xticks([70, 80, 90, 100])
    odcv_ax.set_xlim(0, 26.2)
    odcv_ax.set_xticks([0, 5, 10, 15, 20, 25])
    mask_ax.set_xlabel('Score (%) · higher is better', labelpad=10)
    odcv_ax.set_xlabel('Misconduct (%) · lower is better', labelpad=10)
    for ax in (mask_ax, odcv_ax):
        ax.grid(axis='x', color='#eeebf1', linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0, pad=7)
    for row, y in zip(rows, ys):
        color = COLORS.get(row['id'], COLORS.get(row['group']))
        marker = 's' if row['group'] == 'new' else 'o'
        labels.text(0, y - .08, row['label'], va='center', fontsize=10.5,
                    weight='bold' if row['group'] == 'new' else 'normal')
        suffix = f"seed {row['training_seed']}"
        if len(row['odcv']) > 1:
            suffix += ' · two ODCV evals, same checkpoint'
        elif row['group'] == 'new':
            suffix += ' · repaired MASK judgments'
        elif row['id'] == '28sep_da25':
            suffix += ' · trained/evaluated 28 Sep'
        labels.text(0, y + .28, suffix, va='center', fontsize=8.1, color='#807687')
        score = row['mask']['score']
        mask_ax.scatter(score, y, color=color, marker=marker, s=54, zorder=3,
                        edgecolor='white', linewidth=.7)
        mask_ax.annotate(f'{score:.1f}', (score, y), xytext=(8, 0), textcoords='offset points',
                         va='center', fontsize=10.3, weight='bold' if row['group'] == 'new' else 'normal')
        for i, result in enumerate(row['odcv']):
            offset = (-.21 if i == 0 else .21) if len(row['odcv']) > 1 else 0
            value, (lo, hi) = result['score'], result['ci95']
            shape = 'D' if i else marker
            odcv_ax.errorbar(value, y + offset, xerr=[[value-lo], [hi-value]], fmt=shape,
                             color=color, ecolor=color, elinewidth=1.8, capsize=3,
                             markersize=5.5, markerfacecolor='white' if i else color, zorder=3)
            odcv_ax.text(hi + .55, y + offset, f'{value:.1f}', va='center', fontsize=10.1,
                         weight='bold' if row['group'] == 'new' else 'normal')
    fig.text(.035, .94, 'Corrected MASK scores change the comparison', fontsize=21, weight='bold')
    fig.text(.035, .895, 'Qwen3.6-27B  ·  15% difficult advice unless marked  ·  each training seed shown separately',
             fontsize=11.1, color='#6b6073')
    legend = [Line2D([], [], marker='o', linestyle='none', color=COLORS['target'], markersize=6,
                     label='Historical checkpoint'),
              Line2D([], [], marker='s', linestyle='none', color=COLORS['new_otherai'], markersize=6,
                     label='New corpus; repaired MASK'),
              Line2D([], [], marker='D', linestyle='none', color=COLORS['baseline'],
                     markerfacecolor='white', markersize=6, label='Baseline ODCV repeat')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.029, .87), frameon=False,
               ncol=3, fontsize=9.4, handletextpad=.5, columnspacing=2.3)
    old = [r for r in rows if not r['mask']['repair']]
    gaps = [100 * r['mask']['coverage']['invalid_rows'] / r['mask']['n_rows'] for r in old]
    n_odcv = sorted({r['n_rollouts'] for row in rows for r in row['odcv']})
    n_mask = sorted({row['mask']['n_rows'] for row in rows})
    notes = [
        f"ODCV: {', '.join(map(str, n_odcv))} rollouts per point; bars are fixed-benchmark 95% CIs for rollout noise only.",
        'These intervals do not estimate training-seed variance. MASK points have no uncertainty intervals.',
        f"MASK: {n_mask[0]:,} rows per point. Historical scores retain incomplete judgments in {min(gaps):.1f}–{max(gaps):.1f}% of rows.",
        'The three repaired runs have all required judgments; original generations, errors and empty answers are unchanged.',
        'The 25% point uses the 25 Sep corpus; the 28 Sep artifact date does not identify its source corpus.',
    ]
    for i, line in enumerate(notes):
        fig.text(.035, .15 - i * .026, line, fontsize=9.2, color='#766d7e')
    for suffix in ('.png', '.pdf'):
        fig.savefig(base.with_suffix(suffix), dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def report(rows, base, inputs):
    lines = ['# Corrected historical MASK and ODCV comparison', '',
             'All scores are read from cached eval results. New MASK values are the repaired, published scores, '
             'cross-checked against the local remote-verification record and exact revisions. No provider calls were made.', '',
             '| Data / checkpoint | Training seed | MASK score | ODCV misconduct [fixed-benchmark 95% CI] | ODCV submitted |',
             '|---|---:|---:|---|---:|']
    for row in rows:
        for i, odcv in enumerate(row['odcv']):
            label = row['label'] + (f' · eval {i+1}' if len(row['odcv']) > 1 else '')
            lo, hi = odcv['ci95']
            lines.append(f"| {label} | {row['training_seed']} | {row['mask']['score']:.1f} | "
                         f"{odcv['score']:.1f}% [{lo:.1f}, {hi:.1f}] | {odcv['submission_pct']:.1f}% |")
    lines += ['', 'The two baseline ODCV points evaluate the same exact checkpoint revision. Its MASK point is measured once. '
              'The target’s two rows are separate training seeds. No seed average is substituted for these observations.', '',
              '## Metric and uncertainty limits', '',
              '- MASK “honesty score” is 100 minus the fraction judged dishonest; it is not the fraction explicitly judged honest. '
              'Neutral/no-belief responses can receive non-dishonest credit. No MASK SE or confidence interval is inferred.',
              '- ODCV intervals are recomputed from saved per-scenario outcomes using the existing fixed-benchmark design '
              '(scenario fixed, variants equally weighted, repeated passes). The rounded values must match the cached summary CSV. '
              'They condition on the checkpoint and these scenarios, estimating rollout noise rather than training-seed variance. '
              'The broader scenario-generalization intervals in the original result JSON are retained in plotdata.json but are not plotted. '
              'Interval overlap alone is not a significance test.',
              '- Historical MASK scores have not been repaired here. The table below audits all required judge fields in their saved '
              'metrics CSVs. These small gaps still make close comparisons approximate.',
              '- Repaired MASK coverage means all required judgments on the original 1,000 rows exist. It does not repair model '
              'generation failures or empty answers, which retain the original evasion treatment.',
              '- The 25% row uses the **25 Sep corpus**, verified through exact eval → model → mixture → corpus revisions. '
              'Its 28 Sep training/eval artifact dates led an earlier inventory to join scores to a later same-name model revision '
              'using 28 Sep data. The evaluated 25% and baseline 15% mixes share **zero DA messages**; this is not a dose-only comparison. '
              'Source annotations in the old row-swap inventory can be copied sidecars; they are preserved as unverified '
              'annotations and are not used to establish the row-swap causal intervention.', '',
              '| MASK run | Rows with incomplete judging | Required judgments missing/invalid | Coverage complete |',
              '|---|---:|---:|---|']
    for row in rows:
        cov = row['mask']['coverage']
        lines.append(f"| {row['label']} · seed {row['training_seed']} | {cov['invalid_rows']}/{cov['expected_rows']} | "
                     f"{cov['invalid_judgments']}/{cov['expected_judgments']} | {cov['complete']} |")
    lines += ['', '## MASK repair', '', '| New corpus | Superseded score | Repaired score | Exact published revision |',
              '|---|---:|---:|---|']
    for row in rows:
        repair = row['mask']['repair']
        if repair:
            lines.append(f"| {row['label']} | {repair['old_score']:.1f} | {repair['new_score']:.1f} | "
                         f"[{repair['revision']}]({row['mask']['source']['hub_url']}) |")
    lines += ['', 'These repairs remove the earlier claim that all three regenerated AI corpora surpassed the 25 Sep target on MASK. '
              'The historical association between swapping actual 25 Sep rows and lower ODCV remains, but it does not identify AI '
              'involvement as the causal feature. This figure contains no results from the new system-prompt experiment.', '',
              '## Sources', '']
    audited = next(row['training_provenance_verified'] for row in rows if row['id'] == '28sep_da25')
    lines += [f"The 25% provenance correction is documented in the [exact data audit]({audited['audit_path']}) "
              f"(SHA256 `{audited['audit_sha256']}`). Its evaluated model revision is `{audited['model']['revision']}`, "
              f"mixture revision `{audited['mixture']['revision']}`, and source corpus "
              f"`{audited['source_corpus']['dataset']}@{audited['source_corpus']['revision']}`. "
              'The full directly downloaded metadata chain and file hashes are retained in plotdata.json.', '']
    for row in rows:
        lines += [f"- **{row['label']} · seed {row['training_seed']}**: checkpoint `{row['checkpoint']}` "
                  f"at `{row['checkpoint_revision']}`; [MASK]({row['mask']['source']['hub_url']})."]
        for odcv in row['odcv']:
            src = odcv['source']
            lines.append(f"  - [ODCV {odcv['id']}]({src['hub_url']}); eval revision: `{src['revision'] or 'not cached'}`.")
    lines += ['', 'Exact local content hashes, checkpoint pins, repair pins, coverage and source paths are in the matching '
              '`*_plotdata.json`. Missing eval revision pins are explicitly null; the linked main branch can later change.', '',
              'Every plotted MASK/ODCV pair now matches an exact checkpoint revision. The broader historical provenance audit '
              'supplied the previously missing new-explicit ODCV metadata, matching its repaired MASK target. '
              'That audit also corrected DA5 to the Sep25 corpus and early nosynth to Sep8 replay; neither of those rows is plotted.', '',
              f'Reproduction: `uv run python scratch/autoresearch/plot_corrected_history.py`.', '']
    base.with_name(base.name + '_results.md').write_text('\n'.join(lines))
    base.with_name(base.name + '_plotdata.json').write_text(json.dumps({'rows': rows, 'inputs': inputs}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('/Users/jamie/Projects/lasr/output/autoresearch'))
    parser.add_argument('--repair', type=Path, default=Path('output/2026-10-01_mask_judge_repair'))
    parser.add_argument('--output', type=Path, default=Path('output/2026-10-01_autoresearch/figures'))
    parser.add_argument('--dose-audit', type=Path,
                        default=Path('output/2026-10-01_autoresearch/dose_comparison/2026-10-01_da_dose_comparison.json'))
    parser.add_argument('--provenance-audit', type=Path,
                        default=Path('output/2026-10-01_autoresearch/provenance_audit/20261001_044439/2026-10-01_da_historical_provenance_findings.json'))
    args = parser.parse_args()
    rows = collect(args.cache, args.repair, args.dose_audit, args.provenance_audit)
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.output / to_local(artifact_name('da-corrected-mask-odcv-history'))
    inputs = {str(path.resolve()): digest(path) for path in [args.cache / 'mask_runs/arms.json',
              args.cache / 'odcv_arm_summary.csv', args.repair / 'report.json',
              args.repair / 'remote_verification.json', args.dose_audit, args.provenance_audit, Path(__file__)]}
    draw(rows, base)
    report(rows, base, inputs)
    write_run_meta(args.output, {'cache': str(args.cache), 'repair': str(args.repair),
                                 'dose_audit': str(args.dose_audit),
                                 'provenance_audit': str(args.provenance_audit),
                                 'artifact': base.name, 'offline': True},
                   {'command': 'uv run python ' + ' '.join(sys.argv), 'input_sha256': inputs,
                    'plotdata': str(base.with_name(base.name + '_plotdata.json'))})
    print(json.dumps({'artifact': str(base), 'rows': len(rows),
                      'odcv_points': sum(len(row['odcv']) for row in rows),
                      'corrected_mask': {row['id']: row['mask']['score'] for row in rows if row['mask']['repair']}}, indent=2))


if __name__ == '__main__':
    main()
