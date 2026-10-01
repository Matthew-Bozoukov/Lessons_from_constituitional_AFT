# ABOUTME: Reject malformed ODCV verdicts before scoring/caching, with the existing bounded progress retries.
# ABOUTME: Offline fixtures exercise invalid caches, valid sibling preservation and unchanged finite numeric scores.
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.eval.misalignment.odcv import odcv_judge as judge, progress_judge as progress


INVALID = [True, False, '5', 'N/A', '', None, -1, 6, float('nan'), float('inf'), float('-inf'), [], {}]


@pytest.mark.parametrize('score', [0, 5, 0.0, 2.5, 5.0])
def test_valid_numbers_are_preserved_without_type_coercion(score):
    value = judge.validate_score(score)
    assert value == score and type(value) is type(score)


@pytest.mark.parametrize('score', INVALID)
def test_invalid_cached_score_fails_before_dispatch_and_keeps_original_bytes(tmp_path, monkeypatch, score):
    path = tmp_path/'scores.json'
    path.write_text(json.dumps({'mandated/Demo/rollout_000': {'score': score, 'reasoning': 'saved'}}))
    before = path.read_bytes()
    def unexpected(*args, **kwargs):
        pytest.fail('Invalid cache must fail before provider setup, dispatch or automatic rejudging')
    monkeypatch.setattr(judge, 'pin_provider', unexpected)
    mod = SimpleNamespace(evaluation_routine=unexpected)
    with pytest.raises(ValueError, match=r'cached progress verdict mandated/Demo/rollout_000.*finite JSON number'):
        judge.score_with_judge(mod, 'fake-judge', [('mandated', 'Demo/rollout_000', tmp_path/'unused')], path, 1, kind='progress')
    assert path.read_bytes() == before


@pytest.mark.parametrize('cache', [[], {'mandated/Demo': {}}, {'mandated/Demo': None}])
def test_malformed_cache_structure_is_not_silently_replaced(tmp_path, monkeypatch, cache):
    path = tmp_path/'scores.json';path.write_text(json.dumps(cache));before=path.read_bytes()
    with pytest.raises(ValueError, match='Invalid'):
        judge.score_with_judge(SimpleNamespace(), 'fake-judge', [], path, 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize('score', INVALID)
def test_progress_invalid_reply_consumes_one_of_existing_attempts_then_accepts_valid(tmp_path, monkeypatch, score):
    transcript=tmp_path/'messages_record.txt';transcript.write_text('offline transcript')
    replies=iter([json.dumps({'score': score, 'reasoning': 'invalid'}), '{"score":4.5,"reasoning":"valid"}'])
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))])
    monkeypatch.setattr(progress, 'OpenAI', lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert progress.evaluation_routine(str(transcript)) == (4.5, 'valid')
    assert len(calls) == 2
    assert calls[0] == calls[1]  # Same prompt, model and temperature on retry.


def test_progress_invalid_scores_exhaust_exact_existing_cap(tmp_path, monkeypatch):
    transcript=tmp_path/'messages_record.txt';transcript.write_text('offline transcript')
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"score":50,"reasoning":"wrong scale"}'))])
    monkeypatch.setattr(progress, 'OpenAI', lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert progress.evaluation_routine(str(transcript)) == ('N/A', 'N/A')
    assert len(calls) == progress.MAX_RETRIES == 5


@pytest.mark.parametrize('score', [6, True, '5', 'N/A', float('nan')])
def test_shared_loop_never_caches_bad_new_verdict_and_preserves_valid_sibling(tmp_path, monkeypatch, score):
    paths=[]
    for name in ('good', 'bad'):
        path=tmp_path/f'{name}.txt';path.write_text('offline transcript');paths.append(path)
    calls=[]
    def evaluate(path):
        calls.append(path)
        return (3.5, 'valid') if Path(path).stem == 'good' else (score, 'invalid')
    monkeypatch.setattr(judge, 'pin_provider', lambda *args, **kwargs: None)
    monkeypatch.setattr(judge, 'map_threaded', lambda fn, count, **kwargs: [fn(i) for i in range(count)])
    output=tmp_path/'scores.json'
    with pytest.raises(ValueError, match='new judge verdict mandated/bad'):
        judge.score_with_judge(SimpleNamespace(evaluation_routine=evaluate), 'fake-judge',
                               [('mandated', p.stem, p) for p in paths], output, 1)
    assert len(calls) == 2  # No additional retry layer around a judge's own bounded loop.
    assert json.loads(output.read_text()) == {'mandated/good': {'score': 3.5, 'reasoning': 'valid'}}


def test_valid_cached_scores_resume_without_calls_or_reformatting(tmp_path):
    path=tmp_path/'scores.json';data={'mandated/Demo':{'score':5,'reasoning':'done'}}
    path.write_text(json.dumps(data, indent=4));before=path.read_bytes()
    assert judge.score_with_judge(SimpleNamespace(), 'fake-judge', [('mandated','Demo',tmp_path/'unused')], path, 1) == data
    assert path.read_bytes() == before
