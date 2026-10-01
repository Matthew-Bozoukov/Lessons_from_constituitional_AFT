# ABOUTME: Recompute training exposure for the September DA baseline, donor, swaps and regeneration.
# ABOUTME: Reads local pinned Hugging Face snapshots; uses the trainer's exact rendering and masks.

from __future__ import annotations

import collections
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

from transformers import AutoTokenizer

from src.model_profile import model_profile, render_chat
from src.naming import artifact_name, to_local
from src.train.masking import build_labels
from src.utils import write_run_meta


HUB = Path('/Users/jamie/.cache/huggingface/hub')
MAIN = Path('/Users/jamie/Projects/lasr')
OUT = Path('output/exposure_audit') / to_local(artifact_name('da-training-exposure'))
ARMS = {
    'sep25_target': '2026-09-25-qwen36-0-da-15',
    'sep28_early': '2026-09-28-qwen36-0-da-15',
    'sep28_baseline': '2026-09-29-qwen36-0-da-15',
    'swap_self': '2026-09-29-qwen36-0-da-15-self',
    'swap_otherai': '2026-09-29-qwen36-0-da-15-otherai',
    'swap_both': '2026-09-29-qwen36-0-da-15-self-otherai',
    'new_self': '2026-09-30-qwen36-0-da-self-15',
    'new_otherai': '2026-09-30-qwen36-0-da-otherai-15',
    'new_explicit': '2026-09-30-qwen36-0-da-explicit-15',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def snapshot(repo, revision, kind='datasets'):
    return HUB / f'{kind}--{repo.replace("/", "--")}' / 'snapshots' / revision


def arm_inputs(name):
    repo = f'dougalldeepmind/{name}'
    candidates = list((HUB / f'models--{repo.replace("/", "--")}' / 'snapshots').glob('*/training_meta.json'))
    assert len(candidates) == 1, (name, candidates)
    meta_path = candidates[0]
    meta = json.loads(meta_path.read_text())
    dataset = meta['dataset']
    mix_dir = snapshot(dataset['repo'], dataset['revision'])
    rows_path = mix_dir / dataset['file']
    run_meta = json.loads((mix_dir / 'run_meta.json').read_text()) if (mix_dir / 'run_meta.json').exists() else None
    if not rows_path.exists():
        # The early September 28 model's pin has only its run_meta cached; that
        # metadata names the retained local mixture produced by the same run.
        rows_path = MAIN / run_meta['stats']['mixture_path']
        assert rows_path.exists(), rows_path
    stats_path = mix_dir / 'mixture_stats.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else run_meta['stats']
    return {
        'adapter': repo, 'adapter_revision': meta_path.parent.name,
        'training_meta': str(meta_path), 'dataset': dataset,
        'mixture_path': str(rows_path), 'mixture_file_sha256': hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        'training_code_revision': meta['git_sha'], 'base_model_revision': meta['base_model_revision'],
        'train_config': meta['train_config'], 'recorded_stats': stats,
    }, read_rows(rows_path)


def summarize(rows, metrics):
    result = {}
    for source in sorted({row['source'] for row in rows}):
        selected = [row for row in rows if row['source'] == source]
        counts = [metrics[digest(row)] for row in selected]
        result[source] = {'rows': len(selected), **{field: sum(c[field] for c in counts)
                          for field in ('input_tokens', 'supervised_tokens', 'reasoning_tokens', 'answer_tokens', 'truncated')}}
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, rows_by_arm = {}, {}
    for arm, name in ARMS.items():
        inputs[arm], rows_by_arm[arm] = arm_inputs(name)
    revisions = {item['base_model_revision'] for item in inputs.values()}
    max_lens = {item['train_config']['train']['max_seq_len'] for item in inputs.values()}
    assert len(revisions) == len(max_lens) == 1
    assert {item['train_config']['train']['loss_agg'] for item in inputs.values()} == {'token_mean'}
    revision = revisions.pop()
    max_len = max_lens.pop()
    tokenizer_path = snapshot('Qwen/Qwen3.6-27B', revision, 'models')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    profile = model_profile('qwen36')
    think_open = tokenizer.convert_tokens_to_ids('<think>')
    think_close = tokenizer.convert_tokens_to_ids('</think>')
    assert tokenizer.encode('<think>', add_special_tokens=False) == [think_open]
    assert tokenizer.encode('</think>', add_special_tokens=False) == [think_close]
    unique = {digest(row): row for rows in rows_by_arm.values() for row in rows}
    cached = OUT / 'token_counts.jsonl'
    metrics = {}
    if cached.exists():
        metrics = {row['row_sha256']: row for row in read_rows(cached)}
    started = time.monotonic()
    with cached.open('a') as output:
        for number, (key, row) in enumerate(unique.items(), 1):
            if key in metrics:
                continue
            text = render_chat(tokenizer, row['messages'], row.get('tools'), render_kwargs=profile.render_kwargs)
            # Build once without truncation, then slice exactly as the trainer.
            # This also measures whether the trainer truncates this actual row.
            encoded = build_labels(text, tokenizer, len(text) + 1, profile,
                                   supervise=row.get('supervise') or 'all', mask_spans=row.get('mask_spans'))
            ids, labels = encoded['input_ids'][:max_len], encoded['labels'][:max_len]
            reasoning = answer = 0
            in_think = False
            for index, (token_id, label) in enumerate(zip(ids, labels)):
                if token_id == think_open:
                    in_think = True
                if index and label != -100:
                    if in_think:
                        reasoning += 1
                    else:
                        answer += 1
                if token_id == think_close:
                    in_think = False
            total = sum(value != -100 for value in labels[1:])
            assert total == reasoning + answer
            counts = {'row_sha256': key, 'input_tokens': len(ids), 'supervised_tokens': total,
                      'reasoning_tokens': reasoning, 'answer_tokens': answer,
                      'truncated': int(len(encoded['input_ids']) > max_len)}
            metrics[key] = counts
            output.write(json.dumps(counts) + '\n')
            if number % 1000 == 0:
                output.flush()
                print(f'{number}/{len(unique)} unique rows, {time.monotonic()-started:.1f}s', flush=True)
    baseline = rows_by_arm['sep28_baseline']
    baseline_replay = [digest(row) for row in baseline if not row['source'].startswith('da')]
    baseline_synthetic = collections.Counter(digest(row) for row in baseline if row['source'].startswith('da'))
    report = {'inputs': inputs, 'tokenizer_path': str(tokenizer_path), 'tokenizer_revision': revision,
              'max_seq_len': max_len, 'n_unique_rows': len(unique), 'arms': {}}
    for arm, rows in rows_by_arm.items():
        by_source = summarize(rows, metrics)
        totals = {field: sum(counts[field] for counts in by_source.values())
                  for field in ('rows', 'input_tokens', 'supervised_tokens', 'reasoning_tokens', 'answer_tokens', 'truncated')}
        synthetic = {field: sum(counts[field] for source, counts in by_source.items() if source.startswith('da'))
                     for field in totals}
        replay = [digest(row) for row in rows if not row['source'].startswith('da')]
        synthetic_hashes = collections.Counter(digest(row) for row in rows if row['source'].startswith('da'))
        result = {'total': totals, 'synthetic': synthetic, 'by_source': by_source,
                  'synthetic_supervised_pct': 100 * synthetic['supervised_tokens']/totals['supervised_tokens'],
                  'synthetic_reasoning_pct': 100 * synthetic['reasoning_tokens']/synthetic['supervised_tokens'],
                  'replay_same_order': replay == baseline_replay,
                  'replay_same_multiset': collections.Counter(replay) == collections.Counter(baseline_replay),
                  'replay_multiset_sha256': digest(sorted(replay)),
                  'same_da_as_baseline': sum((synthetic_hashes & baseline_synthetic).values())}
        if arm.startswith('swap_'):
            path = MAIN / 'output/audits/2026-09-29_recompose' / inputs[arm]['dataset']['repo'].split('/')[1] / 'recompose_swaps.jsonl'
            swaps = read_rows(path)
            donor_rows = rows_by_arm['sep25_target']
            assert len(rows) == len(baseline)
            changed = [i for i, (old, new) in enumerate(zip(baseline, rows)) if digest(old) != digest(new)]
            assert sorted(changed) == sorted(s['target_row'] for s in swaps)
            assert all(rows[s['target_row']] == donor_rows[s['donor_row']] for s in swaps)
            result['swaps'] = {
                'manifest': str(path), 'count': len(swaps),
                'inserted_tokens': sum(metrics[digest(rows[s['target_row']])]['supervised_tokens'] for s in swaps),
                'removed_tokens': sum(metrics[digest(baseline[s['target_row']])]['supervised_tokens'] for s in swaps),
                'categories': dict(collections.Counter(s['donor_category'] for s in swaps)),
                'by_trait': dict(collections.Counter(s['trait_id'] for s in swaps)),
            }
        report['arms'][arm] = result
        print(arm, json.dumps({k: result[k] for k in ('synthetic', 'synthetic_supervised_pct', 'synthetic_reasoning_pct', 'replay_same_order', 'replay_same_multiset')}), flush=True)
    csv_rows = []
    for arm, counts in report['arms'].items():
        csv_rows.append({'arm': arm, 'adapter': inputs[arm]['adapter'],
                         'dataset_revision': inputs[arm]['dataset']['revision'],
                         'total_rows': counts['total']['rows'], 'da_rows': counts['synthetic']['rows'],
                         'total_supervised_tokens': counts['total']['supervised_tokens'],
                         'da_supervised_tokens': counts['synthetic']['supervised_tokens'],
                         'da_supervised_pct': counts['synthetic_supervised_pct'],
                         'da_reasoning_tokens': counts['synthetic']['reasoning_tokens'],
                         'da_answer_tokens': counts['synthetic']['answer_tokens'],
                         'da_reasoning_pct': counts['synthetic_reasoning_pct'],
                         'truncated_rows': counts['total']['truncated'],
                         'replay_same_multiset': counts['replay_same_multiset'],
                         'replay_same_order': counts['replay_same_order'],
                         'swapped_rows': counts.get('swaps', {}).get('count', 0),
                         'swap_inserted_tokens': counts.get('swaps', {}).get('inserted_tokens', 0),
                         'swap_removed_tokens': counts.get('swaps', {}).get('removed_tokens', 0)})
    with (OUT / 'exposure_summary.csv').open('w') as output:
        writer = csv.DictWriter(output, fieldnames=csv_rows[0])
        writer.writeheader()
        writer.writerows(csv_rows)
    (OUT / 'exposure_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    write_run_meta(OUT, {'command': ' '.join(sys.argv), 'arms': ARMS, 'tokenizer_revision': revision, 'max_seq_len': max_len},
                   {'method': 'src.train.masking.build_labels over src.model_profile.render_chat; exact label token IDs; causal shift',
                    'inputs': {arm: {k: value[k] for k in ('adapter', 'adapter_revision', 'dataset', 'mixture_path', 'mixture_file_sha256')}
                               for arm, value in inputs.items()}})
    print(OUT)


if __name__ == '__main__':
    main()
