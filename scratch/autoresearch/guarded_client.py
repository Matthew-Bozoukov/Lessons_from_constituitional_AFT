# ABOUTME: Wrap the existing OpenRouter transport with durable per-physical-attempt reservations.
# ABOUTME: Journal prompts, replies and charges; stop on unknown billing and avoid hidden retries.
"""Inject BudgetedClient into pipeline.run(client=...) or any chat-based labeler.

No automatic response cache: syntactically malformed or truncated output must not
be replayed into a parser's retries. Pipeline checkpoints own successful item reuse.
The exact request hash and full request/reply journal permit manual reconciliation
after a crash. Every repeated physical call, including parser retries, gets a fresh
UUID and row charge. max_attempts applies only to an EmptyCompletionError whose
reported cost and response ID establish its charge; unknown billing always halts.

Client and SDK retry layers are bypassed/disabled. Existing provider pinning and
ChatResult conversion remain in OpenRouterClient.chat.__wrapped__. Prices are
supplied by the caller, keyed by exact model ID with input_per_million and
output_per_million USD rates (in/out aliases are also accepted).
They must cover the pinned provider, including applicable long-context tiers.
The bound is complete serialized request bytes + 1024 template-overhead tokens,
plus max_tokens output tokens (reasoning included). Only textual, single-result,
nonstreaming requests are supported. Journal files never contain API credentials.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from filelock import FileLock

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard, count, money
from src.infra.endpoints.openrouter import ChatResult, EmptyCompletionError, OpenRouterClient


def _atomic_json(path, record):
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as output:
            json.dump(record, output, ensure_ascii=False, allow_nan=False)
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _redact(record):
    """Only credential-bearing transport metadata; keep research prompts intact."""
    secret_fields = {'authorization', 'api_key', 'access_token', 'x-api-key', 'cookie', 'set-cookie'}
    if isinstance(record, dict):
        return {key: '[REDACTED]' if key.lower() in secret_fields else _redact(value)
                for key, value in record.items()}
    if isinstance(record, list):
        return [_redact(value) for value in record]
    return record


class BudgetedClient:
    def __init__(self, guard: BudgetGuard, job_id: str, prices: dict, journal_dir,
                 rows_per_call=0, max_attempts=2, *, client=None, account_reader=None,
                 clock=time.time):
        self.guard = guard
        self.job_id = job_id
        self.prices = json.loads(json.dumps(prices, allow_nan=False))
        self.rows_per_call = count(rows_per_call)
        self.max_attempts = count(max_attempts)
        if not self.max_attempts:
            raise ValueError('max_attempts must be positive')
        self.base_client = client if client is not None else OpenRouterClient()
        if self.base_client.client.max_retries != 0:
            raise BudgetError('SDK max_retries must be zero: each physical request needs its own reservation')
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.journal_dir / 'requests.jsonl'
        self.halt_path = self.journal_dir / 'HALT.json'
        self.journal_lock = FileLock(str(self.journal_path) + '.lock', timeout=30)
        self.sync_path = Path(str(guard.path) + '.sync.json')
        self.sync_lock = FileLock(str(guard.path) + '.sync.lock', timeout=90)
        self.account_reader = account_reader
        self.clock = clock

    def _journal(self, event, **record):
        row = _redact({'event': event, 'job_id': self.job_id, 'timestamp': self.clock(), **record})
        serialized = json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
        with self.journal_lock:
            with self.journal_path.open('a') as output:
                output.write(serialized)
                output.flush()
                os.fsync(output.fileno())

    def _halt(self, reason, attempt_id=None):
        with self.journal_lock:
            _atomic_json(self.halt_path, {'reason': reason, 'attempt_id': attempt_id,
                                         'job_id': self.job_id, 'timestamp': self.clock()})

    def _ready(self):
        if self.halt_path.exists():
            raise BudgetError(f'Client halted; reconcile its journal and pending reservations: {self.halt_path}')
        # Cross-thread/process coordination is shared by every client using this ledger.
        # A timestamp is persisted BEFORE sync, so even a failed or crashed sync cannot
        # make queued workers flood account APIs. A failed sync still blocks spending.
        with self.sync_lock:
            status = self.guard.status()
            now = self.clock()
            last_attempt = (json.loads(self.sync_path.read_text())['attempted_at']
                            if self.sync_path.exists() else float('-inf'))
            if now - status['observed_at'] >= 45 and now - last_attempt >= 45:
                _atomic_json(self.sync_path, {'attempted_at': now})
                self.guard.sync(self.account_reader)
                status = self.guard.status()
            if status['refusal']:
                raise BudgetError(status['refusal'])
        if self.halt_path.exists():
            raise BudgetError('Another worker halted this client; reconcile before continuing')

    def _request(self, model, messages, temperature, max_tokens, kwargs):
        if model not in self.prices:
            raise BudgetError(f'No explicit price bound for model {model!r}')
        supplied = self.prices[model]
        price = {'input_per_million': supplied.get('input_per_million', supplied.get('in')),
                 'output_per_million': supplied.get('output_per_million', supplied.get('out'))}
        if any(value is None for value in price.values()):
            raise BudgetError(f'Incomplete input/output price bound for model {model!r}')
        for value in price.values():
            money(value)
        if not count(max_tokens):
            raise ValueError('A positive explicit max_tokens is required')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a nonempty list')
        for message in messages:
            content = message.get('content')
            if content is not None and not isinstance(content, str):
                if not isinstance(content, list) or not all(
                    isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)
                    for part in content
                ):
                    raise ValueError('Only text inputs have a supported byte-based price bound')
        if kwargs.get('n', 1) != 1 or kwargs.get('stream', False):
            raise ValueError('Only one nonstreaming completion is supported')
        extra = kwargs.get('extra_body') or {}
        overridden = {'model', 'messages', 'max_tokens', 'max_completion_tokens', 'n', 'stream'} & extra.keys()
        if overridden or 'max_completion_tokens' in kwargs:
            raise ValueError('Output bounds and billing parameters cannot be overridden through extra fields')
        request = {'model': model, 'messages': messages, 'temperature': temperature,
                   'max_tokens': max_tokens, **kwargs}
        # Round-trip freezes mutable caller dictionaries before concurrency or logging.
        frozen = json.loads(json.dumps(request, ensure_ascii=False, allow_nan=False))
        encoded = json.dumps(frozen, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        if model.startswith('anthropic/') and (b'<<<cache>>>' in encoded or b'"cache_control"' in encoded):
            cache_price = supplied.get('cache_write_per_million')
            if cache_price is None:
                raise BudgetError('Cached Anthropic requests require explicit cache_write_per_million upper price')
            money(cache_price)
            price['input_per_million'] = max(float(price['input_per_million']), float(cache_price))
        return frozen, encoded, hashlib.sha256(encoded).hexdigest(), price

    def chat(self, model: str, messages: list[dict], temperature: float = 1.0,
             max_tokens: int = 4096, **kwargs) -> ChatResult:
        request, encoded, request_hash, price = self._request(model, messages, temperature, max_tokens, kwargs)
        for physical_number in range(1, self.max_attempts + 1):
            self._ready()
            attempt_id = uuid.uuid4().hex
            reservation = self.guard.reserve_api_attempt(
                self.job_id, attempt_id, request_utf8=encoded, max_output_tokens=max_tokens,
                input_per_million=price['input_per_million'], output_per_million=price['output_per_million'],
                overhead_tokens=1024, rows=self.rows_per_call)
            if not reservation['created']:
                raise BudgetError('Unexpected repeated UUID; do not send another physical request')
            self._journal('request_reserved', attempt_id=attempt_id, request_hash=request_hash,
                          physical_number=physical_number, request=request,
                          bound_usd=reservation['bound_usd'], rows=self.rows_per_call, price=price)
            try:
                # Avoid tenacity entirely; the underlying OpenAI SDK also has retries=0.
                result = OpenRouterClient.chat.__wrapped__(self.base_client, **request)
            except Exception as error:
                diagnostics = getattr(error, 'diagnostics', None) or {}
                self._journal('response_error', attempt_id=attempt_id, request_hash=request_hash,
                              error_type=type(error).__name__, diagnostics=diagnostics)
                usage = diagnostics.get('usage') or {}
                charge = usage.get('cost')
                response_id = diagnostics.get('generation_id')
                if charge is None or not response_id:
                    self._halt('Unknown provider charge; pending attempt retained, no automatic retry', attempt_id)
                    raise BudgetError(f'Unknown provider charge for {attempt_id}; reconcile before retrying') from None
                self._settle(attempt_id, charge, response_id)
                if isinstance(error, EmptyCompletionError) and physical_number < self.max_attempts:
                    continue
                raise
            self._journal('response', attempt_id=attempt_id, request_hash=request_hash,
                          response=asdict(result))
            if result.cost is None or not result.response_id:
                self._halt('Completion has no confirmed cost or response ID; reconcile saved response', attempt_id)
                raise BudgetError(f'Missing billing receipt for {attempt_id}; response saved, reservation retained')
            self._settle(attempt_id, result.cost, result.response_id)
            # Length and malformed responses deliberately reach the outer parser.
            return result
        raise AssertionError('Physical attempt loop returned no result')

    def _settle(self, attempt_id, charge, response_id):
        try:
            self.guard.settle_attempt(self.job_id, attempt_id, charge,
                                      receipt=f'OpenRouter usage.cost: {response_id}')
        except Exception:
            self._halt('Billing settlement failed; inspect journal and ledger before resuming', attempt_id)
            raise
        self._journal('settled', attempt_id=attempt_id, cost=charge, response_id=response_id)
