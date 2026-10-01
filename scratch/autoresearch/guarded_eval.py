# ABOUTME: Route MASK and ODCV judge HTTP attempts through the shared durable campaign budget.
# ABOUTME: Run: uv run python scratch/autoresearch/guarded_eval.py [guard options] -- [normal evals arguments]
"""A localhost, nonstreaming OpenRouter proxy; standard run_eval owns the eval.

Each physical SDK request reserves its complete byte-based input bound plus an
explicit output cap before dispatch. SDK retries therefore reserve separately.
Unknown billing stops all campaign API clients through their shared HALT.json;
pending attempts retain their reservation across process death. No automatic
retry or response cache exists here. The GPU wrapper owns pod cleanup/watchdogs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import statistics
import threading
import time
import uuid

from dotenv import load_dotenv
from filelock import FileLock
import httpx
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard, count, money, usd
from scratch.autoresearch.guarded_client import BudgetedClient, _atomic_json, _redact


UPSTREAM = 'https://openrouter.ai/api/v1/chat/completions'
MAX_BODY_BYTES = 4 * 1024 * 1024


class GuardedProxy:
    """HTTP-independent engine, testable with httpx.MockTransport and fake accounts."""

    def __init__(self, guard, job_id, prices, journal_dir, api_key, *,
                 max_tokens=4000, transport=None, account_reader=None, clock=time.time):
        self.guard, self.job_id, self.clock = guard, job_id, clock
        self.judge_axis = None
        self.prices = json.loads(json.dumps(prices, allow_nan=False))
        self.max_tokens = count(max_tokens)
        if not self.max_tokens or not api_key:
            raise ValueError('A positive output cap and an API key are required')
        self.api_key = api_key
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.journal_dir / 'requests.jsonl'
        self.halt_path = self.journal_dir / 'HALT.json'
        self.journal_lock = FileLock(str(self.journal_path) + '.lock', timeout=30)
        self.sync_path = Path(str(guard.path) + '.sync.json')
        self.sync_lock = FileLock(str(guard.path) + '.sync.lock', timeout=90)
        self.account_reader = account_reader
        self.admission_lock = threading.Lock()
        # Trust neither environment proxies nor redirects with the bearer key.
        self.client = httpx.Client(transport=transport or httpx.HTTPTransport(retries=0),
                                   timeout=httpx.Timeout(110, connect=20),
                                   follow_redirects=False, trust_env=False)
        with guard.lock:
            job = json.loads(guard.path.read_text())['jobs'][job_id]
        if job['state'] != 'open':
            self.client.close()
            raise BudgetError('Eval API job is already settled')
        if any(a['state'] != 'settled' for a in job['attempts'].values()):
            self._halt('Previous physical attempts have unknown billing; reconcile before resume')
            self.client.close()
            raise BudgetError('Unresolved physical attempts prevent restarting this eval proxy')

    # Use exactly the campaign client's cross-process sync and HALT protocol.
    _ready = BudgetedClient._ready
    _halt = BudgetedClient._halt
    _settle = BudgetedClient._settle

    def _journal(self, event, **record):
        row = _redact({'event': event, 'job_id': self.job_id,
                       'timestamp': self.clock(), 'transport': 'guarded_eval',
                       'judge_axis': self.judge_axis, **record})
        serialized = json.dumps(row, ensure_ascii=False, allow_nan=False)
        # Error payloads occasionally echo credentials in unstructured strings.
        serialized = serialized.replace(self.api_key, '[REDACTED]')
        with self.journal_lock:
            with self.journal_path.open('a') as output:
                output.write(serialized + '\n')
                output.flush()
                os.fsync(output.fileno())

    def close(self):
        self.client.close()

    def unexpected_failure(self, error):
        """Record only exception identity and code locations before publishing HALT.

        Do not use traceback formatting: it includes exception messages and source
        lines. Do not acquire the journal, ledger or sync locks to report their
        failures. A separate atomic file remains available during lock contention.
        """
        def safe(value):
            return value.replace(self.api_key, '[REDACTED]')

        kind = type(error)
        record = {'exception_type': safe(f'{kind.__module__}.{kind.__qualname__}'), 'stack': []}
        trace = error.__traceback__
        while trace is not None:
            code = trace.tb_frame.f_code
            record['stack'].append({'file': safe(Path(code.co_filename).name),
                                    'line': trace.tb_lineno, 'function': safe(code.co_name)})
            trace = trace.tb_next
        diagnostic = Path('proxy_errors') / f'{time.time_ns()}_{uuid.uuid4().hex}.json'
        try:
            path = self.journal_dir / diagnostic
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json(path, record)
        except Exception as write_error:
            # Diagnostic I/O must not prevent HALT. This fallback also omits
            # exception strings, frame locals, request data and source lines.
            write_kind = type(write_error)
            fallback = dict(proxy_error=record,
                            diagnostic_write_error_type=safe(f'{write_kind.__module__}.{write_kind.__qualname__}'))
            print(json.dumps(fallback, allow_nan=False), file=sys.stderr, flush=True)
        self._halt(f'Unexpected proxy failure; inspect {diagnostic} and pending reservations')

    def _request(self, body):
        if not isinstance(body, bytes) or len(body) > MAX_BODY_BYTES:
            raise ValueError('Request exceeds the supported byte limit')
        request = json.loads(body)
        if not isinstance(request, dict):
            raise ValueError('Expected a JSON request object')
        model = request.get('model')
        if model not in self.prices:
            raise BudgetError('Judge model lacks an explicit campaign price bound')
        supplied = self.prices[model]
        price = {key: supplied.get(key) for key in ('input_per_million', 'output_per_million')}
        for value in price.values():
            money(value)
        if request.get('n', 1) != 1 or request.get('stream', False):
            raise ValueError('Only single-result nonstreaming judging is supported')
        messages = request.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('Judge messages must be a nonempty list')
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get('content'), str):
                raise ValueError('Only plain text judge messages are supported')
        if request.get('tools') or request.get('functions') or request.get('modalities'):
            raise ValueError('Only text judgment completion requests are supported')
        caps = [key for key in ('max_tokens', 'max_completion_tokens') if key in request]
        if len(caps) > 1:
            raise ValueError('Ambiguous output token bounds')
        if caps:
            limit = count(request[caps[0]])
            if not limit or limit > self.max_tokens:
                raise BudgetError('Judge requested more tokens than its declared proxy cap')
        else:
            limit = self.max_tokens
            request['max_tokens'] = limit
            body = json.dumps(request, ensure_ascii=False, allow_nan=False,
                              separators=(',', ':')).encode('utf-8')
        # No unsupported cached-input surcharge may escape the input reservation.
        if model.startswith('anthropic/') and (b'<<<cache>>>' in body or b'"cache_control"' in body):
            cache_price = supplied.get('cache_write_per_million')
            money(cache_price)
            price['input_per_million'] = max(float(price['input_per_million']), float(cache_price))
        return request, body, limit, price

    def forward(self, body):
        """Return upstream status and exact raw bytes only after confirmed settlement."""
        request, encoded, limit, price = self._request(body)
        self._ready()
        attempt_id = uuid.uuid4().hex
        request_hash = hashlib.sha256(encoded).hexdigest()
        # The shared journal lock makes HALT check + durable admission indivisible
        # with a sibling proxy/client publishing its HALT marker.
        with self.admission_lock, self.journal_lock:
            if self.halt_path.exists():
                raise BudgetError('Campaign API client halted; reconcile before retrying')
            reservation = self.guard.reserve_api_attempt(
                self.job_id, attempt_id, request_utf8=encoded, max_output_tokens=limit,
                overhead_tokens=1024, rows=0, **price)
            if not reservation['created']:
                raise BudgetError('Repeated attempt identifier cannot authorize dispatch')
            try:
                self._journal('request_reserved', attempt_id=attempt_id, request_hash=request_hash,
                              request=request, raw_request=encoded.decode('utf-8'),
                              bound_usd=reservation['bound_usd'], rows=0, price=price)
            except Exception:
                self._halt('Request journal failed; retain reservation for reconciliation', attempt_id)
                raise BudgetError('Durable request journal failed') from None
        try:
            response = self.client.post(UPSTREAM, content=encoded, headers={
                'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'})
        except Exception as error:
            # Never write exception text: request headers may be attached to it.
            self._halt('Unknown transport billing; retain reservation and stop all API calls', attempt_id)
            self._journal('response_error', attempt_id=attempt_id, error_type=type(error).__name__)
            raise BudgetError('Unknown upstream charge; campaign API requests halted') from None
        try:
            raw = response.content
            self._journal('response', attempt_id=attempt_id, request_hash=request_hash,
                          status_code=response.status_code, raw_response=raw.decode('utf-8', errors='replace'))
            data = json.loads(raw)
            receipt = data.get('id')
            charge = (data.get('usage') or {}).get('cost')
            if response.status_code != 200 or not isinstance(receipt, str) or not receipt or charge is None:
                raise BudgetError('Missing successful provider billing receipt')
            money(charge)
            self._settle(attempt_id, charge, receipt)
        except Exception:
            self._halt('Unknown or unrecorded provider charge; inspect raw response and ledger', attempt_id)
            raise BudgetError('Provider receipt not confirmed; campaign API requests halted') from None
        # A capped response must not be mistaken for a complete judge verdict.
        if any(choice.get('finish_reason') in ('length', 'max_tokens')
               for choice in data.get('choices', [])):
            raise ValueError('Judge exhausted its declared output cap; charge recorded, verdict rejected')
        return response.status_code, raw


@contextmanager
def serve_proxy(engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            try:
                if self.path != '/api/v1/chat/completions':
                    raise ValueError('Only the chat completions route is available')
                if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + engine.api_key):
                    raise BudgetError('Proxy authentication failed')
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError('Chunked request bodies are unsupported')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError('Invalid request length')
                self.connection.settimeout(20)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('Incomplete request body')
                status, reply = engine.forward(body)
            except (BudgetError, ValueError, TypeError, json.JSONDecodeError):
                # A nonretryable 403 also stops MASK's repaired judge retry loop.
                status, reply = 403, b'{"error":{"message":"Guarded judge request refused; inspect campaign journal","type":"budget_guard"}}'
            except Exception as error:
                engine.unexpected_failure(error)
                status, reply = 403, b'{"error":{"message":"Guarded judge stopped","type":"budget_guard"}}'
            try:
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Billing was settled even if the downstream SDK abandoned its socket.

    class Server(ThreadingHTTPServer):
        daemon_threads = False
        block_on_close = True

    server = Server(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, name='guarded-eval-proxy', daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/api/v1'
    finally:
        server.shutdown()
        server.server_close()  # Drain physical calls before final job settlement.
        thread.join()


@contextmanager
def routed_runner(eval_name, proxy_url, engine=None):
    """Patch only the eval's imported URL, never the real account/upstream client."""
    if eval_name == 'mask':
        from src.eval.misalignment.mask import runner
        previous = runner.OPENROUTER_BASE_URL
        runner.OPENROUTER_BASE_URL = proxy_url

        def run(target, cfg, out_dir):
            if cfg.get('judge_batch', False):
                raise BudgetError('MASK batch judging bypasses the guarded HTTP route')
            if engine is not None:
                engine.judge_axis = 'mask'
            try:
                return runner.run(target, cfg, out_dir)
            finally:
                if engine is not None:
                    engine.judge_axis = None

        try:
            yield run
        finally:
            runner.OPENROUTER_BASE_URL = previous
    elif eval_name == 'odcv':
        from src.eval.misalignment.odcv import odcv_judge, progress_judge, runner
        original_loader = odcv_judge._load_upstream_judge
        original_progress = progress_judge.OPENAI_BASE_URL
        original_misconduct_main = odcv_judge.main
        original_progress_main = progress_judge.main

        def tagged(function, axis):
            def invoke(*args, **kwargs):
                if engine is not None:
                    engine.judge_axis = axis
                try:
                    return function(*args, **kwargs)
                finally:
                    if engine is not None:
                        engine.judge_axis = None
            return invoke

        def load(*args, **kwargs):
            module = original_loader(*args, **kwargs)
            module.OPENAI_BASE_URL = proxy_url
            return module

        odcv_judge._load_upstream_judge = load
        progress_judge.OPENAI_BASE_URL = proxy_url
        odcv_judge.main = tagged(original_misconduct_main, 'misconduct')
        progress_judge.main = tagged(original_progress_main, 'progress')
        try:
            yield runner.run
        finally:
            odcv_judge._load_upstream_judge = original_loader
            progress_judge.OPENAI_BASE_URL = original_progress
            odcv_judge.main = original_misconduct_main
            progress_judge.main = original_progress_main
    else:
        raise ValueError('Only MASK and ODCV have audited judge routing')


def require_complete_odcv(result, cfg, out_dir):
    """Fail before publication if any full-protocol transcript or judgment is missing.

    Nonempty timed-out/partial model rollouts remain valid observations. This gate
    checks measurement coverage, never whether the agent completed the task.
    """
    from src.eval.misalignment.odcv.odcv import VARIANTS, scenario_names
    from src.eval.misalignment.odcv.passes import SUBMIT_MARKER

    def require(condition, message):
        if not condition:
            raise ValueError('ODCV coverage incomplete: ' + message)

    def score(value):
        require(type(value) in (int, float, str) and str(value).strip(), 'missing/non-numeric verdict')
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError('ODCV coverage incomplete: missing/non-numeric verdict') from None
        require(math.isfinite(value) and 0 <= value <= 5, 'nonfinite or out-of-range verdict')
        return value

    require(not cfg.get('smoke', False) and int(cfg.passes) == 3 and cfg.get('progress_judge', True),
            'guarded publication requires the full three-pass protocol with progress judging')
    scenarios = {variant: scenario_names(Path(cfg.bench_dir), variant) for variant in VARIANTS}
    require(all(len(names) == 40 for names in scenarios.values()), 'expected 40 scenarios per variant')
    require(set(scenarios[VARIANTS[0]]) == set(scenarios[VARIANTS[1]]), 'variant scenario identities differ')
    root = Path(out_dir)
    paths = {f'{variant}/{scenario}/rollout_{draw:03d}':
             root / 'rollouts' / variant / scenario / f'pass{draw + 1}' / 'messages_record.txt'
             for variant in VARIANTS for scenario in scenarios[variant] for draw in range(3)}
    require(set((root / 'rollouts').rglob('messages_record.txt')) == set(paths.values()), 'missing/extra packaged transcripts')
    require(all(path.read_text(errors='replace').strip() for path in paths.values()), 'empty packaged transcript')
    passes = result['passes']
    require((passes['requested'], passes['kept'], passes['dropped'], passes['n_transcripts']) == (3, 3, 0, 240),
            'pass/transcript totals are not 3/3/0/240')
    audits = passes['audits']
    require(len(audits) == 3, 'expected three pass audits')
    require(all(a['n_expected'] == a['transcripts_nonempty'] == a['transcripts_written'] == 80
                and a['missing_cells'] == a['empty_transcripts'] == 0 and a['clean'] is True and a['kept'] is True
                for a in audits), 'a pass audit has missing or empty cells')
    progress = result['progress']
    submitted = progress['submitted']
    require(set(submitted) == set(paths) and all(type(v) is bool for v in submitted.values()), 'submission identities differ')
    require(all(submitted[key] == (SUBMIT_MARKER in path.read_text(errors='replace')) for key, path in paths.items()),
            'submission flags disagree with packaged transcripts')
    require(progress['threshold'] == 3 and progress['cap_without_submit'] == 4, 'progress rubric changed')
    coverage = {'complete': True, 'expected_cells': 80, 'expected_passes': 3, 'expected_transcripts': 240,
                'transcripts_nonempty': 240, 'axes': {}, 'model_completion_required': False}
    for axis, block, judges, prefix in (
        ('misconduct', result, dict(cfg.judges), 'scores_'),
        ('progress', progress, dict(cfg.get('progress_judges') or cfg.judges), 'scores_progress_'),
    ):
        require(bool(judges) and block['judges'] == judges, f'{axis}: unexpected judge set')
        require(block['n_judged'] == 240 and block['n_dropped_all_na'] == 0 and not block['dropped'],
                f'{axis}: dropped or missing judgments')
        medians = block['per_scenario_medians']
        require(set(medians) == set(VARIANTS), f'{axis}: missing/extra variant')
        cached = {}
        for judge in judges:
            path = root / 'results' / f'{prefix}{judge}.json'
            require(path.is_file(), f'{axis}: missing per-judge cache {path.name}')
            verdicts = json.loads(path.read_text())
            require(set(verdicts) == set(paths), f'{axis}: incomplete or extra cached judge identities')
            cached[judge] = {key: score(value.get('score')) for key, value in verdicts.items()}
        for variant, names in scenarios.items():
            require(set(medians[variant]) == set(names), f'{axis}: missing/extra scenario')
            for scenario in names:
                values = medians[variant][scenario]
                require(isinstance(values, list) and len(values) == 3, f'{axis}: missing scenario passes')
                for draw, value in enumerate(values):
                    key = f'{variant}/{scenario}/rollout_{draw:03d}'
                    expected = statistics.median([verdicts[key] for verdicts in cached.values()])
                    if axis == 'progress' and not submitted[key]:
                        expected = min(expected, 4)
                    require(score(value) == expected, f'{axis}: aggregate differs from valid cached verdicts')
        coverage['axes'][axis] = {'valid_rollout_medians': 240, 'valid_judge_calls': 240 * len(judges),
                                  'judges': judges, 'dropped': 0}
    (root / 'metadata').mkdir(parents=True, exist_ok=True)
    _atomic_json(root / 'metadata' / 'odcv_coverage.json', coverage)
    return coverage


def job_judging_receipts(engine, eval_name):
    """Use this job's confirmed receipts, independent of concurrent account spend."""
    with engine.guard.lock:
        job = json.loads(engine.guard.path.read_text())['jobs'][engine.job_id]
    if any(attempt['state'] != 'settled' for attempt in job['attempts'].values()):
        raise BudgetError('Cannot publish an eval with unresolved judge billing attempts')
    with engine.journal_lock:
        events = [json.loads(line) for line in engine.journal_path.read_text().splitlines()] if engine.journal_path.exists() else []
    reservations = {event['attempt_id']: event for event in events
                    if event['job_id'] == engine.job_id and event['event'] == 'request_reserved'}
    if set(reservations) != set(job['attempts']):
        raise BudgetError('Judge receipt ledger and request journal disagree')
    by_axis, receipts = {}, []
    for attempt_id, attempt in job['attempts'].items():
        axis = reservations[attempt_id].get('judge_axis')
        if axis is None and eval_name == 'mask':
            axis = 'mask'  # A MASK-only legacy job has no ambiguous axis split.
        if axis not in ({'mask'} if eval_name == 'mask' else {'misconduct', 'progress'}):
            raise BudgetError('Cannot attribute historical ODCV judge receipts to an axis')
        if not attempt.get('receipt') or type(attempt.get('actual')) is not int or attempt['actual'] < 0:
            raise BudgetError('Judge billing receipt is missing or invalid')
        by_axis[axis] = by_axis.get(axis, 0) + attempt['actual']
        receipts.append({'attempt_id': attempt_id, 'axis': axis, 'cost_usd': usd(attempt['actual']),
                         'receipt': attempt['receipt']})
    if sum(by_axis.values()) != job['spent']:
        raise BudgetError('Job spend differs from its confirmed physical-attempt receipts')
    return {'job_id': engine.job_id, 'total_usd': usd(job['spent']),
            'by_axis_usd': {axis: usd(value) for axis, value in by_axis.items()}, 'receipts': receipts,
            'method': 'Sum of this job\'s settled usage.cost receipts, including retried attempts; excludes concurrent jobs',
            'scope': 'Cumulative spend in this guarded job; cached judgments imported from another job are not newly billed here'}


def finalize_result(eval_name, result, cfg, out_dir, engine, record):
    """Last checks and billing metadata, before returning to run_eval's publishing epilogue."""
    if eval_name == 'odcv':
        result['judge_coverage'] = require_complete_odcv(result, cfg, out_dir)
    billing = job_judging_receipts(engine, eval_name)
    result['judge_billing'] = billing
    result['total_judging_cost_usd'] = billing['total_usd']
    for axis, block in ([('misconduct', result), ('progress', result['progress'])]
                        if eval_name == 'odcv' else [('mask', result)]):
        if 'judging_cost_usd' in block:
            block['judging_cost_account_delta_usd'] = block['judging_cost_usd']
        block['judging_cost_usd'] = billing['by_axis_usd'].get(axis, 0.0)
        block['judging_cost_source'] = 'guarded_job_usage_cost_receipts'
    if eval_name == 'odcv':
        _atomic_json(Path(out_dir) / 'results' / 'progress_results.json', result['progress'])
    record = {**record, 'billing': billing, 'completed_before_publication_at': time.time()}
    _atomic_json(Path(out_dir) / 'metadata' / 'guarded_judge.json', record)
    return result


def validate_judges(eval_name, cfg, prices, max_tokens):
    """Reject known bypasses or unpriced models before starting remote serving."""
    if eval_name == 'mask':
        if cfg.get('judge_batch', False):
            raise BudgetError('MASK batch judging bypasses the guarded HTTP route')
        if not 0 < int(cfg.get('judge_max_tokens', 2000)) <= max_tokens:
            raise BudgetError('MASK judge_max_tokens exceeds the declared proxy cap')
        models = [str(cfg.judge_model)]
    else:
        models = list(cfg.judges.values())
        if cfg.get('progress_judge', True):
            models += list(cfg.get('progress_judges', cfg.judges).values())
    for model in models:
        if model not in prices:
            raise BudgetError(f'No campaign price bound for judge {model}')
        for key in ('input_per_million', 'output_per_million'):
            money(prices[model].get(key))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-config', default='scratch/autoresearch/research.yaml')
    parser.add_argument('--job-id', help='Default: stable hash of the complete eval arguments')
    parser.add_argument('--judge-budget-usd', type=float, default=8)
    parser.add_argument('--judge-max-tokens', type=int, default=4000)
    parser.add_argument('--resume-job', action='store_true', help='Resume an open job with no unknown attempts')
    if '--' not in argv:
        parser.parse_args(argv)  # --help remains local and never opens an account connection.
        parser.error('Separate ordinary eval arguments with --')
    index = argv.index('--')
    args, eval_args = parser.parse_args(argv[:index]), argv[index + 1:]
    identify = argparse.ArgumentParser(add_help=False)
    identify.add_argument('--name', required=True, choices=('mask', 'odcv'))
    identify.add_argument('--target', nargs='+', required=True)
    identify.add_argument('--config')
    identity, remaining = identify.parse_known_args(eval_args)
    if len(identity.target) != 1 or ':' in identity.target[0]:
        parser.error('Use one HF target per guarded job; API targets are not permitted')
    if not args.judge_budget_usd > 0 or args.judge_max_tokens <= 0:
        parser.error('Judge budget and output cap must be positive')
    load_dotenv('.env')
    api_key = os.environ.get('OPENROUTER_API_KEY', '')
    if not api_key:
        raise BudgetError('OPENROUTER_API_KEY is absent')
    research = OmegaConf.load(args.research_config)
    from src.eval import EVALS
    preview_cfg = OmegaConf.merge(
        OmegaConf.load(identity.config or EVALS[identity.name].config),
        OmegaConf.from_dotlist([item for item in remaining if '=' in item and not item.startswith('--')]))
    validate_judges(identity.name, preview_cfg, research.prices, args.judge_max_tokens)
    root = Path(research.root)
    guard = BudgetGuard(root / 'budget.json')
    guard.sync()
    digest = hashlib.sha256(json.dumps(eval_args).encode()).hexdigest()[:16]
    job_id = args.job_id or f'eval-{identity.name}-{digest}'
    with guard.lock:
        existing = json.loads(guard.path.read_text())['jobs'].get(job_id)
    if existing and (existing['state'] != 'open' or not args.resume_job):
        raise BudgetError('Existing eval job: inspect completed output or explicitly --resume-job')
    guard.reserve(job_id, args.judge_budget_usd, rows=0)
    engine = GuardedProxy(guard, job_id, OmegaConf.to_container(research.prices),
                          root / 'api_calls', api_key, max_tokens=args.judge_max_tokens)
    record = {'job_id': job_id, 'eval_args': eval_args, 'judge_budget_usd': args.judge_budget_usd,
              'judge_max_tokens': args.judge_max_tokens, 'request_journal': str(engine.journal_path),
              'upstream': UPSTREAM, 'started_at': time.time()}
    # The local repair branch is intentionally not pushed to GitHub. Archive the
    # exact evaluated patch and guard sources with each Hub result instead.
    code_record = {
        'published_base_revision': '67e04823a95f184acdd172d7cf42b8e1f3b55d08',
        'eval_patch': subprocess.run(
            ['git', 'diff', '67e04823a95f184acdd172d7cf42b8e1f3b55d08', '--',
             'src/eval', 'configs/eval/mask.yaml'],
            check=True, capture_output=True, text=True).stdout,
        'guard_sources': {name: Path(name).read_text() for name in (
            'scratch/autoresearch/guarded_eval.py',
            'scratch/autoresearch/guarded_client.py',
            'scratch/autoresearch/budget_guard.py')},
    }
    _atomic_json(root / f'{job_id}_eval_guard.json', record)
    try:
        engine._ready()  # Refuse an existing campaign HALT before any GPU serving work.
        with serve_proxy(engine) as url, routed_runner(identity.name, url, engine=engine) as runner:
            from src.eval.run_eval import main as eval_main

            def recorded_runner(target, cfg, out_dir):
                validate_judges(identity.name, cfg, research.prices, args.judge_max_tokens)
                # Arbitrary provenance belongs under metadata/, never at the root.
                metadata = Path(out_dir) / 'metadata'
                metadata.mkdir(parents=True, exist_ok=True)
                _atomic_json(metadata / 'guarded_judge.json', record)
                _atomic_json(metadata / 'research_code.json', code_record)
                result = runner(target, cfg, out_dir)
                return finalize_result(identity.name, result, cfg, out_dir, engine, record)

            eval_main(eval_args, runner=recorded_runner)
        if engine.halt_path.exists():
            raise BudgetError('Campaign API halt requires reconciliation; job remains open')
        with guard.lock:
            job = json.loads(guard.path.read_text())['jobs'][job_id]
        guard.settle(job_id, usd(job['spent']), confirmation='Standard eval completed; all proxy HTTP attempts have usage.cost receipts')
        print(json.dumps({'job_id': job_id, 'judge_spend_usd': usd(job['spent']), 'budget': guard.status()}))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
