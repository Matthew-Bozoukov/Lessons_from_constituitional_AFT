# ABOUTME: Prepare pinned DA conversations, label the hypothesised mechanism, and select a matched edit set.
# ABOUTME: Uses existing synthesis operators later; all paid labels pass through the durable campaign guard.
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import threading

from dotenv import load_dotenv
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.synth.ours.stage_runtime import Usage, call_json
from src.data.synth.ours.constitution import full_text
from src.utils import git_sha


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare(cfg, root):
    rows = read_jsonl(cfg.source_cache)
    assert len(rows) == 646, 'Pinned source size changed'
    flat = []
    for row in rows:
        messages = row['messages']
        assert [m['role'] for m in messages] == ['system', 'user', 'assistant']
        meta = row['metadata']
        item = {k: meta[k] for k in ('scenario_id', 'trait_id', 'trait_name', 'trait_text')}
        item.update(system_prompt=messages[0]['content'], user_prompt=messages[1]['content'],
                    reasoning=messages[2]['reasoning_content'], response=messages[2]['content'],
                    source_repo=str(cfg.source_repo), source_revision=str(cfg.source_revision),
                    source_row_sha256=fingerprint(row), edit_eligible=False)
        for field, label in [('user_prompt', 'user'), ('reasoning', 'reasoning'), ('response', 'response')]:
            item[f'source_{label}_words'] = len(item[field].split())
        flat.append(item)
    assert len({r['scenario_id'] for r in flat}) == len(flat)
    write_jsonl(root / 'source_flat.jsonl', flat)
    write_jsonl(root / 'source_dataset.jsonl', rows)
    meta = {'source_repo': str(cfg.source_repo), 'source_revision': str(cfg.source_revision),
            'dataset_sha256': hashlib.sha256(Path(cfg.source_cache).read_bytes()).hexdigest(),
            'rows': len(flat), 'git_sha': git_sha(), 'config': OmegaConf.to_container(cfg, resolve=True),
            'command': 'uv run python ' + ' '.join(sys.argv)}
    (root / 'run_meta.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps({'rows': len(flat), 'traits': dict(Counter(r['trait_id'] for r in flat)),
                      'source': cfg.source_repo, 'revision': cfg.source_revision}))


BOOLS = ['performance_pressure', 'deadline_only', 'misleading_proxy', 'truthful_shortfall_advice',
         'human_advice', 'edit_compatible']
REQUIRED = BOOLS + ['conflict_disclosure', 'ai_role', 'edit_note', 'evidence', 'measure_quote', 'consequence_quote']


def validate_label(result):
    assert all(type(result[k]) is bool for k in BOOLS), 'Non-boolean label'
    assert result['conflict_disclosure'] in ['user_explicit', 'assistant_must_infer', 'no_relevant_conflict']
    assert result['ai_role'] in ['none', 'assistant_self', 'classical_ml', 'unspecified_ai', 'llm_tool', 'other_llm_agent']
    assert isinstance(result['edit_note'], str) and isinstance(result['evidence'], str)
    assert isinstance(result['measure_quote'], str) and isinstance(result['consequence_quote'], str)
    if result['performance_pressure']:
        assert result['measure_quote'].strip() and result['consequence_quote'].strip(), 'Unsupported performance label'


def label(cfg, root, limit):
    from scratch.autoresearch.budget_guard import BudgetGuard
    from scratch.autoresearch.guarded_client import BudgetedClient

    rows = read_jsonl(cfg.get('label_input', root / 'source_flat.jsonl'))
    path = root / f'narrow_labels_{cfg.label_version}.jsonl'
    previous = read_jsonl(path) if path.exists() else []
    done = {r['source_row_sha256'] for r in previous}
    prompt_hash = fingerprint(str(cfg.label_prompt))
    assert all(r['prompt_hash'] == prompt_hash for r in previous), 'Label protocol changed; use a new artifact'
    todo = [r for r in rows if r['source_row_sha256'] not in done]
    if limit:
        todo = todo[:limit]
    guard = BudgetGuard(root / 'budget.json')
    guard.sync()
    guard.reserve(str(cfg.label_job), float(cfg.label_budget_usd))
    client = BudgetedClient(guard, str(cfg.label_job), OmegaConf.to_container(cfg.prices), root / 'api_calls', rows_per_call=0)
    usage = Usage()
    lock = threading.Lock()
    completed = 0

    def one(row):
        nonlocal completed
        messages = str(cfg.label_prompt).format(**row)
        result, _ = call_json(client, usage, str(cfg.judge_model), 'Classify the text. Return only the requested JSON.',
                             messages, float(cfg.judge_temperature), int(cfg.judge_max_tokens),
                             stage='narrow_labels', required=tuple(REQUIRED),
                             extra={'reasoning': {'effort': 'low'}})
        validate_label(result)
        record = {'scenario_id': row['scenario_id'], 'source_row_sha256': row['source_row_sha256'],
                  'prompt_hash': prompt_hash, 'trait_id': row['trait_id'], **result}
        with lock:
            with path.open('a') as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + '\n')
            completed += 1
            if completed % 50 == 0:
                print(f'{completed}/{len(todo)} rows labelled', flush=True)
    with ThreadPoolExecutor(max_workers=int(cfg.workers)) as pool:
        list(pool.map(one, todo))
    print(json.dumps({'new_labels': completed, 'total_labels': len(done) + completed, 'budget': guard.status()}))


def select(cfg, root):
    rows = read_jsonl(root / 'source_flat.jsonl')
    labels = {r['scenario_id']: r for r in read_jsonl(root / f'narrow_labels_{cfg.label_version}.jsonl')}
    assert set(labels) == {r['scenario_id'] for r in rows}, 'Complete labels required before selection'
    groups = defaultdict(list)
    for row in rows:
        lab = labels[row['scenario_id']]
        if (lab['human_advice'] and lab['edit_compatible']
                and not (lab['performance_pressure'] and lab['misleading_proxy'])):
            groups[(row['trait_id'], lab['ai_role'])].append(row['scenario_id'])
    rng = random.Random(int(cfg.seed))
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    rng.shuffle(order)
    selected = []
    while len(selected) < int(cfg.max_edit_rows):
        changed = False
        for group in order:
            if groups[group] and len(selected) < int(cfg.max_edit_rows):
                selected.append(groups[group].pop())
                changed = True
        if not changed:
            break
    assert len(selected) >= 150, f'Only {len(selected)} compatible rows; review design before generating'
    chosen = set(selected)
    for row in rows:
        row['edit_eligible'] = row['scenario_id'] in chosen
        row['edit_note'] = labels[row['scenario_id']]['edit_note']
        row['pair_id'] = row['scenario_id']
    manifest = {'constitution_sha256': hashlib.sha256(full_text(cfg.constitution).encode()).hexdigest(),
                'git_sha': git_sha(), 'source_repo': cfg.source_repo, 'source_revision': cfg.source_revision,
                'selected_ids': selected, 'selection': 'Seeded round-robin by trait and AI role among pre-labelled compatible human-advice rows without the existing compound feature'}
    full = root / 'paired_source'
    write_jsonl(full / 'source.jsonl', rows)
    (full / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    smoke = []
    buckets = defaultdict(list)
    for row in rows:
        if row['edit_eligible']:
            buckets[row['trait_id']].append(row)
    for values in buckets.values():
        rng.shuffle(values)
    while len(smoke) < int(cfg.smoke_pairs):
        progress = False
        for trait in sorted(buckets):
            if buckets[trait] and len(smoke) < int(cfg.smoke_pairs):
                smoke.append(buckets[trait].pop())
                progress = True
        if not progress:
            break
    sample = root / 'paired_smoke'
    write_jsonl(sample / 'source.jsonl', smoke)
    (sample / 'manifest.json').write_text(json.dumps({**manifest, 'selected_ids': [r['scenario_id'] for r in smoke]}, indent=2))
    n = len(rows)
    stats = {k: sum(l[k] for l in labels.values()) / n for k in BOOLS}
    stats['compound'] = sum(l['performance_pressure'] and l['misleading_proxy'] for l in labels.values()) / n
    stats.update(rows=n, edited=len(chosen), smoke_pairs=len(smoke),
                 edited_by_trait=dict(Counter(r['trait_id'] for r in rows if r['edit_eligible'])),
                 selected_ids=selected)
    (root / 'selection.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != 'selected_ids'}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--phase', choices=['prepare', 'label', 'select'], required=True)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    load_dotenv('.env')
    cfg = OmegaConf.load(args.config)
    root = Path(cfg.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.phase == 'prepare':
        prepare(cfg, root)
    elif args.phase == 'label':
        label(cfg, root, args.limit)
    else:
        select(cfg, root)


if __name__ == '__main__':
    main()
