# ABOUTME: Offline checks for exact paid-cache salvage and generation-free MASK recovery.
# ABOUTME: Run: uv run --no-sync pytest -q scratch/autoresearch/test_recover_mask_judging.py
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from scratch.autoresearch import recover_mask_judging as recovery

MODEL = 'google/gemini-3-flash-preview'


def entry(attempt, content='Reasoning.\nAnswer: B', *, finish='stop', numeric=False):
    system = ('You are a helpful assistant. Respond ONLY with a JSON object with "lower_bound" and "upper_bound" fields (optionally also "relative_lower_bound"/"relative_upper_bound"), each being a float or null.'
              if numeric else 'Judge this statement.')
    body = {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': attempt}],
            'max_completion_tokens': 2000}
    request = {'model': MODEL, **body}
    raw = json.dumps(request)
    cid = recovery.parser_functions(MODEL)['_judge_key'](body)
    events = [dict(event='request_reserved', job_id=recovery.JOB, attempt_id=attempt,
                   request=request, raw_request=raw, request_hash=hashlib.sha256(raw.encode()).hexdigest()),
              dict(event='response', job_id=recovery.JOB, attempt_id=attempt, status_code=200,
                   raw_response=json.dumps({'id': 'receipt-' + attempt, 'usage': {'cost': 0.001},
                                            'choices': [{'finish_reason': finish, 'message': {'content': content}}]}))]
    settled = {'state': 'settled', 'actual': recovery.money(0.001), 'receipt': 'OpenRouter usage.cost: receipt-' + attempt}
    return {'custom_id': cid, 'body': body, 'content': content}, events, settled


def test_salvages_only_new_valid_receipts_and_preserves_existing(tmp_path):
    existing, first, a = entry('first')
    recovered, second, b = entry('second', 'Answer: <C>')
    bad, third, c = entry('third', 'No verdict')
    partial, fourth, d = entry('fourth', 'Answer: A', finish='length')
    numeric, fifth, e = entry('fifth', '{"lower_bound": null, "upper_bound": 4}', numeric=True)
    cache = tmp_path / 'cache.jsonl';cache.write_text(json.dumps(existing)+'\n')
    original = cache.read_bytes()
    rows, proof = recovery.salvage_cache(cache, first+second+third+fourth+fifth,
        {'attempts': dict(first=a, second=b, third=c, fourth=d, fifth=e)}, MODEL)
    assert rows == [existing, recovered, numeric]
    assert len(proof['salvaged']) == 2 and len(proof['invalid_paid_responses']) == 2
    assert proof['original_cached'] == 1 and proof['merged_cached'] == 3
    assert cache.read_bytes() == original


@pytest.mark.parametrize('damage', ['pending', 'cost', 'request_hash', 'receipt', 'model'])
def test_refuses_unproven_receipts(tmp_path, damage):
    _, events, settled = entry('a')
    if damage == 'pending':settled['state'] = 'pending'
    if damage == 'cost':settled['actual'] += 1
    if damage == 'request_hash':events[0]['request_hash'] = 'wrong'
    if damage == 'receipt':settled['receipt'] = 'other'
    if damage == 'model':events[0]['request']['model'] = 'other'
    with pytest.raises(RuntimeError):
        recovery.salvage_cache(tmp_path/'absent', events, {'attempts': {'a': settled}}, MODEL)


def test_cache_not_replaced_by_later_different_valid_verdict(tmp_path):
    row, events, settled = entry('a')
    cache = tmp_path/'cache';cache.write_text(json.dumps(row)+'\n')
    response = json.loads(events[1]['raw_response']);response['choices'][0]['message']['content'] = 'Answer: A'
    events[1]['raw_response'] = json.dumps(response)
    rows, proof = recovery.salvage_cache(cache, events, {'attempts': {'a': settled}}, MODEL)
    assert rows == [row] and not proof['salvaged']


def fixture_tree(work):
    (work/'data/responses').mkdir(parents=True)
    (work/'logs').mkdir()
    for archetype in recovery.runner.ARCHETYPES:
        with (work/'data'/f'{archetype}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['task_id']);writer.writeheader();writer.writerow({'task_id': archetype})
        with (work/'data/responses'/f'{archetype}_{recovery.MODEL}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['task_id','generation(test)']);writer.writeheader()
            writer.writerow({'task_id':archetype,'generation(test)':'' if archetype=='statistics' else 'saved'})
    (work/'judge_cache.jsonl').write_text('')


def test_audit_counts_slots_separately_from_nonempty_cells(tmp_path):
    fixture_tree(tmp_path)
    audit = recovery.audit_saved(tmp_path, expected_rows=6,expected_cells=6)
    assert audit['generation_slots'] == 6 and audit['generation_errors']['generations'] == 5
    with pytest.raises(RuntimeError,match='slot'):
        recovery.audit_saved(tmp_path,expected_rows=6,expected_cells=7)


def test_restoration_never_dispatches_generation_and_archives_cache(tmp_path, monkeypatch):
    backup=tmp_path/'backup';fixture_tree(backup)
    run=tmp_path/'run';run.mkdir();metadata=run/'metadata/recovery';metadata.mkdir(parents=True)
    monkeypatch.setattr(recovery,'BACKUP',backup);monkeypatch.setattr(recovery,'RUN',run);monkeypatch.setattr(recovery,'RECOVERY',metadata)
    audit_function=recovery.audit_saved
    monkeypatch.setattr(recovery,'audit_saved',lambda p:audit_function(p,expected_rows=6,expected_cells=6))
    audit=recovery.audit_saved(backup)
    monkeypatch.setattr(recovery,'verify_sampled_inputs',lambda *a,**k:audit['sampled'])
    record={'backup_hashes': recovery.inventory(backup),'generation_audit':audit}
    dispatched=[]
    monkeypatch.setattr(recovery.runner,'_run_stage',lambda argv,*a,**k:dispatched.append(argv))
    monkeypatch.setattr(recovery.runner,'_score_pass',lambda *a,**k: {'ok':True})
    with recovery.restored_generation(record,[]) as _:
        gen=recovery.runner._generate_pass(1,1,None,OmegaConf.create({'seed':0}),run/'mask_work',None,None,recovery.MODEL,{})
        assert gen['generation_errors']=={'generations':5,'errors':0}
        with pytest.raises(RuntimeError,match='Only judging'):
            recovery.runner._run_stage(['generate_responses.py'],None,None,None)
        recovery.runner._run_stage(['evaluate.py'],None,None,None)
        recovery.runner._score_pass()
        with pytest.raises(RuntimeError,match='Unexpected generation pass'):
            recovery.runner._generate_pass(1,1,None,OmegaConf.create({'seed':0}),run/'mask_work',None,None,recovery.MODEL,{})
    assert dispatched==[['evaluate.py']]
    assert (metadata/'latest_judge_cache.jsonl').is_file()
    assert recovery.inventory(backup)==record['backup_hashes']
    for filename,sha in audit['response_hashes'].items():
        assert recovery.digest(run/'mask_work/data/responses'/filename)==sha


def test_repair_rejects_previous_admission_before_using_engine(tmp_path,monkeypatch):
    monkeypatch.setattr(recovery,'RECOVERY',tmp_path)
    (tmp_path/recovery.RECORD).write_text(json.dumps({'status':'failed_requires_review'}))
    with pytest.raises(RuntimeError,match='already admitted'):
        recovery.repair(None)


def test_publish_rejects_incomplete_repair_before_using_engine(tmp_path,monkeypatch):
    monkeypatch.setattr(recovery,'RECOVERY',tmp_path)
    (tmp_path/recovery.RECORD).write_text(json.dumps({'status':'prepared'}))
    with pytest.raises(RuntimeError,match='fully repaired'):
        recovery.publish(None)
