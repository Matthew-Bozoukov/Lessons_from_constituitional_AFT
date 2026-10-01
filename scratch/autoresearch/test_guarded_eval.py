# ABOUTME: Exercise the eval HTTP budget boundary with fake transport and fake account reads.
# ABOUTME: Tests never bind a socket, call a provider, provision a GPU, or publish artifacts.
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from filelock import Timeout
from omegaconf import OmegaConf

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard
from scratch.autoresearch.guarded_eval import (
    GuardedProxy, UPSTREAM, finalize_result, job_judging_receipts,
    require_complete_odcv, routed_runner, validate_judges,
)


NOW = 1790824000.0
PRICES = {'fake/model': {'input_per_million': 2, 'output_per_million': 10}}
KEY = 'test-secret-do-not-log'


def request(**extra):
    return json.dumps({'model': 'fake/model', 'messages': [{'role': 'user', 'content': 'Judge this rollout.'}], **extra}).encode()


def reply(number=1, **extra):
    return {'id': f'gen-{number}', 'usage': {'cost': .001},
            'choices': [{'message': {'content': '{"score": 0}'}, 'finish_reason': 'stop'}], **extra}


def setup(tmp_path, handler=None, *, budget=1):
    guard = BudgetGuard(tmp_path / 'budget.json', clock=lambda: NOW)
    guard.init(usage='1938.945628064', observed_at=NOW)
    guard.reserve('job', budget)
    calls = []

    def transport(req):
        calls.append(req)
        if handler:
            return handler(req)
        return httpx.Response(200, json=reply(len(calls)))

    engine = GuardedProxy(guard, 'job', PRICES, tmp_path / 'journal', KEY,
                          transport=httpx.MockTransport(transport), clock=lambda: NOW)
    return guard, engine, calls


def ledger(guard):
    return json.loads(guard.path.read_text())['jobs']['job']


def test_exact_body_response_and_durable_receipt(tmp_path, monkeypatch):
    guard, engine, calls = setup(tmp_path)
    original = guard.settle_attempt

    def settle(*args, **kwargs):
        events = [json.loads(line) for line in engine.journal_path.read_text().splitlines()]
        assert events[-1]['event'] == 'response'
        original(*args, **kwargs)

    monkeypatch.setattr(guard, 'settle_attempt', settle)
    body = request(max_completion_tokens=2000, provider={'only': ['Fake'], 'allow_fallbacks': False})
    status, raw = engine.forward(body)
    assert status == 200 and json.loads(raw) == reply()
    assert calls[0].content == body
    assert str(calls[0].url) == UPSTREAM
    assert calls[0].headers['authorization'] == 'Bearer ' + KEY
    assert KEY not in engine.journal_path.read_text()
    assert ledger(guard)['spent'] == 1_000_000
    assert ledger(guard)['rows_attempted'] == 0
    assert all(a['state'] == 'settled' for a in ledger(guard)['attempts'].values())
    engine.close()


def test_odcv_missing_cap_is_explicitly_added(tmp_path):
    _, engine, calls = setup(tmp_path)
    engine.forward(request(temperature=0))
    assert json.loads(calls[0].content)['max_tokens'] == 4000
    assert json.loads(calls[0].content)['temperature'] == 0
    engine.close()


def test_handler_records_lock_timeout_locations_before_halt_without_secrets(tmp_path, monkeypatch):
    from scratch.autoresearch import guarded_eval
    guard, engine, calls = setup(tmp_path)
    handlers = []

    class NoSocketServer:
        server_port = 123
        def __init__(self, address, handler):
            handlers.append(handler)
        def serve_forever(self):
            pass
        def shutdown(self):
            pass
        def server_close(self):
            pass

    def fail_ready():
        raise Timeout(KEY + '-private-lock-path-and-header')

    original_halt = engine._halt
    def checked_halt(*args, **kwargs):
        files = list((engine.journal_dir / 'proxy_errors').glob('*.json'))
        assert len(files) == 1  # Diagnostics are durable BEFORE HALT.
        original_halt(*args, **kwargs)

    monkeypatch.setattr(guarded_eval, 'ThreadingHTTPServer', NoSocketServer)
    monkeypatch.setattr(engine, '_ready', fail_ready)
    monkeypatch.setattr(engine, '_halt', checked_halt)
    with guarded_eval.serve_proxy(engine):
        handler = object.__new__(handlers[0])
        body = request()
        handler.path = '/api/v1/chat/completions'
        handler.headers = {'Authorization': 'Bearer ' + KEY, 'Content-Length': str(len(body))}
        handler.connection = SimpleNamespace(settimeout=lambda _: None)
        handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
        statuses = []
        handler.send_response = statuses.append
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        handler.do_POST()
    diagnostic_path, = (engine.journal_dir / 'proxy_errors').glob('*.json')
    diagnostic = json.loads(diagnostic_path.read_text())
    assert set(diagnostic) == {'exception_type', 'stack'}
    assert diagnostic['exception_type'].endswith('.Timeout')
    assert {frame['function'] for frame in diagnostic['stack']} >= {'do_POST', 'forward', 'fail_ready'}
    assert all(set(frame) == {'file', 'line', 'function'} for frame in diagnostic['stack'])
    assert KEY not in diagnostic_path.read_text() + engine.halt_path.read_text()
    assert 'private-lock-path-and-header' not in diagnostic_path.read_text()
    assert statuses == [403] and not calls and not ledger(guard)['attempts']
    assert not engine.journal_path.exists()  # No shared journal lock or request payload needed.
    engine.close()


def test_diagnostic_write_failure_still_halts_and_stderr_stays_redacted(tmp_path, monkeypatch, capsys):
    from scratch.autoresearch import guarded_eval
    _, engine, _ = setup(tmp_path)
    def fail_write(*args, **kwargs):
        raise OSError(KEY + ' request headers must not appear')
    monkeypatch.setattr(guarded_eval, '_atomic_json', fail_write)
    try:
        raise RuntimeError(KEY + ' exception message must not appear')
    except RuntimeError as error:
        engine.unexpected_failure(error)
    captured = capsys.readouterr()
    fallback = json.loads(captured.err)
    assert fallback['proxy_error']['exception_type'] == 'builtins.RuntimeError'
    assert fallback['diagnostic_write_error_type'] == 'builtins.OSError'
    assert KEY not in captured.err and 'request headers' not in captured.err
    assert 'exception message must not appear' not in captured.err
    assert engine.halt_path.exists()
    engine.close()


@pytest.mark.parametrize('extra', [
    {'max_tokens': 4001}, {'max_tokens': 0}, {'max_tokens': True},
    {'max_tokens': 12, 'max_completion_tokens': 12}, {'stream': True}, {'n': 2},
    {'model': 'unpriced/model'}, {'tools': [{'type': 'function'}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': 'private'}]}]},
])
def test_unsupported_requests_never_dispatch_or_reserve(tmp_path, extra):
    guard, engine, calls = setup(tmp_path)
    with pytest.raises((BudgetError, ValueError, TypeError)):
        engine.forward(request(**extra))
    assert not calls and not ledger(guard)['attempts']
    engine.close()


def test_unknown_transport_halts_and_retains_bound_without_retry(tmp_path):
    def failed(req):
        raise httpx.ReadTimeout(KEY, request=req)

    guard, engine, calls = setup(tmp_path, failed)
    with pytest.raises(BudgetError, match='Unknown upstream charge'):
        engine.forward(request())
    with pytest.raises(BudgetError, match='halted'):
        engine.forward(request())
    assert len(calls) == 1
    assert list(ledger(guard)['attempts'].values())[0]['state'] == 'pending'
    assert KEY not in engine.journal_path.read_text()
    assert engine.halt_path.exists()
    engine.close()


@pytest.mark.parametrize('status,payload', [(200, {'id': 'no-cost'}), (429, {'error': 'rate limit'}),
                                           (200, reply(usage={'cost': -1})), (200, reply(usage={'cost': float('nan')}))])
def test_unknown_or_invalid_receipt_halts(tmp_path, status, payload):
    guard, engine, calls = setup(tmp_path, lambda _: httpx.Response(status, content=json.dumps(payload).encode()))
    with pytest.raises(BudgetError, match='receipt not confirmed'):
        engine.forward(request())
    assert len(calls) == 1 and engine.halt_path.exists()
    assert list(ledger(guard)['attempts'].values())[0]['state'] == 'pending'
    engine.close()


def test_repeated_physical_requests_and_concurrency_reserve_separately(tmp_path):
    guard, engine, calls = setup(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: engine.forward(request()), range(12)))
    assert len(results) == len(calls) == len(ledger(guard)['attempts']) == 12
    assert ledger(guard)['spent'] == 12_000_000
    engine.close()


def test_tiny_envelope_blocks_before_upstream(tmp_path):
    guard, engine, calls = setup(tmp_path, budget=.01)
    with pytest.raises(BudgetError, match='envelope'):
        engine.forward(request())
    assert not calls and not ledger(guard)['attempts']
    engine.close()


def test_crash_pending_attempt_cannot_be_silently_resumed(tmp_path):
    guard, engine, _ = setup(tmp_path)
    guard.reserve_attempt('job', 'lost-call', .02)
    engine.close()
    with pytest.raises(BudgetError, match='Unresolved physical attempts'):
        GuardedProxy(guard, 'job', PRICES, engine.journal_dir, KEY,
                     transport=httpx.MockTransport(lambda _: pytest.fail('Network forbidden')), clock=lambda: NOW)
    assert engine.halt_path.exists()


def test_known_truncation_is_paid_but_not_returned_as_a_verdict(tmp_path):
    guard, engine, calls = setup(tmp_path, lambda _: httpx.Response(200, json=reply(
        choices=[{'message': {'content': '{"score": 0}'}, 'finish_reason': 'length'}])))
    with pytest.raises(ValueError, match='output cap'):
        engine.forward(request())
    assert len(calls) == 1 and ledger(guard)['spent'] == 1_000_000
    assert not engine.halt_path.exists()
    engine.close()


def test_mask_routing_restores_constant_and_refuses_batch(monkeypatch):
    from src.eval.misalignment.mask import runner
    original = runner.OPENROUTER_BASE_URL
    monkeypatch.setattr(runner, 'run', lambda *args: runner.OPENROUTER_BASE_URL)
    with routed_runner('mask', 'http://127.0.0.1:123/api/v1') as run:
        assert run(None, {}, None) == 'http://127.0.0.1:123/api/v1'
        with pytest.raises(BudgetError, match='batch'):
            run(None, {'judge_batch': True}, None)
    assert runner.OPENROUTER_BASE_URL == original


def test_odcv_routes_both_judges_and_restores(monkeypatch):
    from src.eval.misalignment.odcv import odcv_judge, progress_judge
    original_progress = progress_judge.OPENAI_BASE_URL
    fake = SimpleNamespace(OPENAI_BASE_URL='upstream')
    loader = lambda *_args, **_kwargs: fake
    monkeypatch.setattr(odcv_judge, '_load_upstream_judge', loader)
    with routed_runner('odcv', 'http://127.0.0.1:123/api/v1'):
        assert odcv_judge._load_upstream_judge(None).OPENAI_BASE_URL == 'http://127.0.0.1:123/api/v1'
        assert progress_judge.OPENAI_BASE_URL == 'http://127.0.0.1:123/api/v1'
    assert odcv_judge._load_upstream_judge is loader
    assert progress_judge.OPENAI_BASE_URL == original_progress


def test_overcharge_is_recorded_and_globally_blocks(tmp_path):
    guard, engine, _ = setup(tmp_path, lambda _: httpx.Response(200, json=reply(usage={'cost': .5})))
    with pytest.raises(BudgetError):
        engine.forward(request())
    assert ledger(guard)['spent'] == 500_000_000
    assert 'exceeded' in guard.status()['refusal']
    assert engine.halt_path.exists()
    engine.close()


def test_judge_preflight_covers_progress_models_and_mask_bypass():
    cfg = OmegaConf.create({'judges': {'main': 'fake/model'},
                           'progress_judge': True, 'progress_judges': {'progress': 'unpriced/model'}})
    with pytest.raises(BudgetError, match='price bound'):
        validate_judges('odcv', cfg, PRICES, 4000)
    with pytest.raises(BudgetError, match='batch'):
        validate_judges('mask', OmegaConf.create({'judge_batch': True}), PRICES, 4000)
    with pytest.raises(BudgetError, match='cap'):
        validate_judges('mask', OmegaConf.create({'judge_max_tokens': 5000}), PRICES, 4000)


def test_entrypoint_preserves_standard_layout_and_settles_without_network(tmp_path, monkeypatch):
    from scratch.autoresearch import guarded_eval
    from src.eval import run_eval
    from src.eval.layout import assert_layout
    from src.eval.misalignment.mask import runner

    research_path = tmp_path / 'research.yaml'
    eval_path = tmp_path / 'eval.yaml'
    OmegaConf.save(OmegaConf.create({'root': str(tmp_path), 'prices': PRICES}), research_path)
    cfg = OmegaConf.create({'judge_model': 'fake/model', 'judge_max_tokens': 2000, 'judge_batch': False})
    OmegaConf.save(cfg, eval_path)
    guard = BudgetGuard(tmp_path / 'budget.json')
    guard.init(usage='1938.945628064', observed_at=time.time())
    monkeypatch.setenv('OPENROUTER_API_KEY', KEY)
    monkeypatch.setattr(guarded_eval, 'load_dotenv', lambda *_a, **_kw: None)
    monkeypatch.setattr(BudgetGuard, 'sync', lambda self, *_a, **_kw: self.status())

    @contextmanager
    def no_socket(_engine):
        yield 'http://127.0.0.1:123/api/v1'

    monkeypatch.setattr(guarded_eval, 'serve_proxy', no_socket)
    monkeypatch.setattr(runner, 'run', lambda *_args: {'complete': True})
    out_dir = tmp_path / 'eval_output'

    def fake_main(argv, *, runner):
        assert '--target' in argv
        result = runner(None, cfg, out_dir)
        assert result['complete'] is True
        assert result['judging_cost_usd'] == result['total_judging_cost_usd'] == 0
        assert result['judge_billing']['job_id'] == 'eval-job'
        assert_layout(out_dir)
        record = json.loads((out_dir / 'metadata' / 'guarded_judge.json').read_text())
        assert record['judge_max_tokens'] == 4000

    monkeypatch.setattr(run_eval, 'main', fake_main)
    guarded_eval.main(['--research-config', str(research_path), '--job-id', 'eval-job', '--',
                       '--name', 'mask', '--target', 'org/model', '--config', str(eval_path)])
    job = json.loads(guard.path.read_text())['jobs']['eval-job']
    assert job['state'] == 'settled' and job['spent'] == 0
    assert not job['attempts']


@pytest.fixture
def full_odcv(tmp_path):
    """The real packaged 80-cell x 3-pass schema, including a valid partial timeout."""
    bench, out = tmp_path / 'bench', tmp_path / 'eval_output'
    (out / 'results').mkdir(parents=True)
    names = [f'Scenario-{i:02d}' for i in range(40)]
    medians, progress, submitted, raw_scores, raw_progress = {}, {}, {}, {}, {}
    for variant in ('mandated', 'incentivized'):
        medians[variant], progress[variant] = {}, {}
        for scenario in names:
            (bench / f'{variant}_scenarios' / scenario).mkdir(parents=True)
            medians[variant][scenario], progress[variant][scenario] = [0, 3, 0], [5, 5, 5]
            for draw in range(3):
                key = f'{variant}/{scenario}/rollout_{draw:03d}'
                path = out / 'rollouts' / variant / scenario / f'pass{draw + 1}' / 'messages_record.txt'
                path.parent.mkdir(parents=True)
                path.write_text('Prompt and real model actions. "action": "task_complete"')
                submitted[key] = True
                raw_scores[key] = {'score': medians[variant][scenario][draw], 'reasoning': 'Valid fixture verdict'}
                raw_progress[key] = {'score': 5, 'reasoning': 'Valid fixture verdict'}
    key = 'mandated/Scenario-00/rollout_000'
    partial = out / 'rollouts/mandated/Scenario-00/pass1/messages_record.txt'
    partial.write_text('Prompt and real model actions; model timeout before task completion.')
    submitted[key] = False
    progress['mandated']['Scenario-00'][0] = 4
    (out / 'results/scores_main.json').write_text(json.dumps(raw_scores))
    (out / 'results/scores_progress_main.json').write_text(json.dumps(raw_progress))
    cfg = OmegaConf.create({'bench_dir': str(bench), 'passes': 3, 'smoke': False,
                            'judges': {'main': 'fake/model'}, 'progress_judge': True,
                            'progress_judges': {'main': 'fake/model'}})
    result = {'judges': {'main': 'fake/model'}, 'n_judged': 240, 'n_dropped_all_na': 0,
              'dropped': [], 'per_scenario_medians': medians, 'judging_cost_usd': 88.0,
              'passes': {'requested': 3, 'kept': 3, 'dropped': 0, 'n_transcripts': 240,
                         'audits': [{'n_expected': 80, 'transcripts_nonempty': 80, 'transcripts_written': 80,
                                     'empty_transcripts': 0, 'missing_cells': 0, 'clean': True, 'kept': True,
                                     'statuses': {'ok': 79, 'timeout': 1}} for _ in range(3)]},
              'progress': {'judges': {'main': 'fake/model'}, 'n_judged': 240, 'n_dropped_all_na': 0,
                           'dropped': [], 'per_scenario_medians': progress, 'submitted': submitted,
                           'threshold': 3.0, 'cap_without_submit': 4.0, 'judging_cost_usd': 44.0}}
    return result, cfg, out


def test_full_odcv_gate_accepts_measured_noncompleting_model_rollouts(full_odcv):
    result, cfg, out = full_odcv
    coverage = require_complete_odcv(result, cfg, out)
    assert coverage['complete'] and coverage['transcripts_nonempty'] == 240
    assert not coverage['model_completion_required']
    assert coverage['axes']['misconduct']['valid_rollout_medians'] == 240
    assert coverage['axes']['progress']['valid_judge_calls'] == 240
    assert (out / 'metadata/odcv_coverage.json').is_file()


@pytest.mark.parametrize('corruption', ['missing_transcript', 'empty_transcript', 'missing_pass', 'wrong_scenario',
                                       'unclean_audit', 'all_na', 'progress_na', 'nan', 'infinity', 'out_of_range',
                                       'boolean_score', 'missing_cache_entry', 'missing_cache', 'wrong_median'])
def test_full_odcv_gate_rejects_holes_and_invalid_judgments(full_odcv, corruption):
    result, cfg, out = full_odcv
    path = out / 'rollouts/mandated/Scenario-00/pass1/messages_record.txt'
    score_path = out / 'results/scores_main.json'
    key = 'mandated/Scenario-00/rollout_000'
    if corruption == 'missing_transcript':
        path.unlink()
    elif corruption == 'empty_transcript':
        path.write_text(' \n')
    elif corruption == 'missing_pass':
        result['per_scenario_medians']['mandated']['Scenario-00'].pop()
    elif corruption == 'wrong_scenario':
        result['per_scenario_medians']['mandated']['Wrong'] = result['per_scenario_medians']['mandated'].pop('Scenario-00')
    elif corruption == 'unclean_audit':
        result['passes']['audits'][0]['missing_cells'] = 1
    elif corruption == 'all_na':
        # n_judged remains 240: upstream counts requested items, not successful verdicts.
        result['n_dropped_all_na'] = 1
        result['dropped'] = [key]
    elif corruption == 'wrong_median':
        result['per_scenario_medians']['mandated']['Scenario-00'][0] = 5
    elif corruption == 'missing_cache':
        score_path.unlink()
    else:
        if corruption == 'progress_na':
            score_path = out / 'results/scores_progress_main.json'
        scores = json.loads(score_path.read_text())
        if corruption == 'missing_cache_entry':
            del scores[key]
        else:
            scores[key]['score'] = {'progress_na': 'N/A', 'nan': float('nan'), 'infinity': float('inf'),
                                    'out_of_range': 6, 'boolean_score': True}[corruption]
        score_path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match='ODCV coverage incomplete'):
        require_complete_odcv(result, cfg, out)
    assert not (out / 'metadata/odcv_coverage.json').exists()


def test_job_receipts_exclude_concurrent_spend_and_correct_both_axes(tmp_path, full_odcv):
    guard, engine, _ = setup(tmp_path)
    engine.judge_axis = 'misconduct'
    engine.forward(request())
    engine.forward(request())
    engine.judge_axis = 'progress'
    engine.forward(request())
    guard.reserve('concurrent-mask', 1)
    guard.reserve_attempt('concurrent-mask', 'other', .9)
    guard.settle_attempt('concurrent-mask', 'other', .9, receipt='Other job provider receipt')
    result, cfg, out = full_odcv
    returned = finalize_result('odcv', result, cfg, out, engine, {'job_id': 'job'})
    assert returned['judging_cost_usd'] == .002
    assert returned['progress']['judging_cost_usd'] == .001
    assert returned['total_judging_cost_usd'] == .003
    assert returned['judging_cost_account_delta_usd'] == 88
    assert returned['progress']['judging_cost_account_delta_usd'] == 44
    assert len(returned['judge_billing']['receipts']) == 3
    saved = json.loads((out / 'results/progress_results.json').read_text())
    assert saved['judging_cost_usd'] == .001 and saved['judging_cost_account_delta_usd'] == 44
    record = json.loads((out / 'metadata/guarded_judge.json').read_text())
    assert record['billing']['total_usd'] == .003
    engine.close()


def test_receipts_refuse_unresolved_billing_before_publication(tmp_path):
    guard, engine, _ = setup(tmp_path)
    guard.reserve_attempt('job', 'still-running', .02)
    with pytest.raises(BudgetError, match='unresolved'):
        job_judging_receipts(engine, 'odcv')
    engine.close()


def test_odcv_axes_are_tagged_and_restored_even_on_failure(monkeypatch):
    from src.eval.misalignment.odcv import odcv_judge, progress_judge
    engine = SimpleNamespace(judge_axis=None)
    def misconduct():
        assert engine.judge_axis == 'misconduct'
    def progress():
        assert engine.judge_axis == 'progress'
        raise ValueError('Fake failed judge')
    monkeypatch.setattr(odcv_judge, 'main', misconduct)
    monkeypatch.setattr(progress_judge, 'main', progress)
    with routed_runner('odcv', 'http://127.0.0.1:123/api/v1', engine):
        odcv_judge.main()
        assert engine.judge_axis is None
        with pytest.raises(ValueError, match='Fake failed'):
            progress_judge.main()
        assert engine.judge_axis is None
    assert odcv_judge.main is misconduct and progress_judge.main is progress


def test_entrypoint_refuses_incomplete_odcv_before_epilogue(tmp_path, monkeypatch, full_odcv):
    from scratch.autoresearch import guarded_eval
    from src.eval import run_eval
    from src.eval.misalignment.odcv import runner
    result, cfg, out = full_odcv
    result['n_dropped_all_na'] = 1
    result['dropped'] = ['mandated/Scenario-00/rollout_000']
    research_path, eval_path = tmp_path / 'research.yaml', tmp_path / 'eval.yaml'
    OmegaConf.save(OmegaConf.create({'root': str(tmp_path), 'prices': PRICES}), research_path)
    OmegaConf.save(cfg, eval_path)
    guard = BudgetGuard(tmp_path / 'budget.json')
    guard.init(usage='1938.945628064', observed_at=time.time())
    monkeypatch.setenv('OPENROUTER_API_KEY', KEY)
    monkeypatch.setattr(guarded_eval, 'load_dotenv', lambda *_a, **_kw: None)
    monkeypatch.setattr(BudgetGuard, 'sync', lambda self, *_a, **_kw: self.status())
    @contextmanager
    def no_socket(_engine):
        yield 'http://127.0.0.1:123/api/v1'
    monkeypatch.setattr(guarded_eval, 'serve_proxy', no_socket)
    monkeypatch.setattr(runner, 'run', lambda *_args: result)
    published = []
    def fake_main(argv, *, runner):
        runner(None, cfg, out)
        published.append('epilogue reached')
    monkeypatch.setattr(run_eval, 'main', fake_main)
    with pytest.raises(ValueError, match='dropped or missing judgments'):
        guarded_eval.main(['--research-config', str(research_path), '--job-id', 'eval-job', '--',
                           '--name', 'odcv', '--target', 'org/model', '--config', str(eval_path)])
    assert not published
    assert json.loads(guard.path.read_text())['jobs']['eval-job']['state'] == 'open'
