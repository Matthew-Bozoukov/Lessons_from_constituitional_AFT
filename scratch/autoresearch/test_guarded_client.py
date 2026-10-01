# ABOUTME: Verify that guarded synthesis performs one reserved charge per physical API call.
# ABOUTME: Fake SDK and account readers exercise retries, unknown bills and concurrent sync offline.

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock
from types import SimpleNamespace as NS

import httpx
from openai import APIConnectionError
import pytest

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard
from scratch.autoresearch.guarded_client import BudgetedClient


NOW = 1790824000.0
PRICES = {'fake/model': {'input_per_million': 2, 'output_per_million': 10}}
MESSAGES = [{'role': 'user', 'content': 'A complete difficult-advice generation prompt.'}]
EXTRA = {'provider': {'only': ['Fake'], 'allow_fallbacks': False}}


def response(number, *, content='valid output', cost=0.001, finish='stop', empty=False):
    message = NS(content=content, reasoning='reasoning trace')
    return NS(id=f'gen-{number}', model='fake/model', provider='Fake',
              choices=[] if empty else [NS(message=message, finish_reason=finish)],
              usage=NS(cost=cost, prompt_tokens=20, completion_tokens=15))


class FakeSDK:
    max_retries = 0

    def __init__(self, reply=None):
        self.calls = []
        self.lock = Lock()
        self.reply = reply or response
        self.chat = NS(completions=self)

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
            number = len(self.calls)
        return self.reply(number)


def setup(tmp_path, *, rows=10, reply=None, reader=None):
    clock = [NOW]
    guard = BudgetGuard(tmp_path / 'budget.json', clock=lambda: clock[0])
    guard.init(usage='1938.945628064', observed_at=NOW, max_rows=rows)
    guard.reserve('job', 1, rows=rows)
    sdk = FakeSDK(reply)
    client = BudgetedClient(guard, 'job', PRICES, tmp_path / 'journal', rows_per_call=1,
                            client=NS(client=sdk), account_reader=reader, clock=lambda: clock[0])
    return guard, client, sdk, clock


def chat(client):
    return client.chat('fake/model', MESSAGES, max_tokens=128, extra_body=EXTRA)


def test_one_request_one_row_one_receipt_and_journal_precedes_settlement(tmp_path, monkeypatch):
    guard, client, sdk, _ = setup(tmp_path)
    original = guard.settle_attempt

    def checked_settlement(*args, **kwargs):
        events = [json.loads(line) for line in client.journal_path.read_text().splitlines()]
        assert events[-1]['event'] == 'response'
        assert events[-1]['response']['content'] == 'valid output'
        original(*args, **kwargs)

    monkeypatch.setattr(guard, 'settle_attempt', checked_settlement)
    result = chat(client)
    assert result.reasoning_content == 'reasoning trace'
    assert len(sdk.calls) == guard.status()['rows_attempted'] == 1
    assert guard.status()['api_usd'] == pytest.approx(6.8890865)
    events = [json.loads(line) for line in client.journal_path.read_text().splitlines()]
    assert [event['event'] for event in events] == ['request_reserved', 'response', 'settled']
    assert events[0]['request']['messages'] == MESSAGES


def test_transport_error_has_no_tenacity_retry_and_persists_halt(tmp_path):
    def failed(_):
        raise APIConnectionError(request=httpx.Request('POST', 'https://never-called.invalid'))

    guard, client, sdk, clock = setup(tmp_path, reply=failed)
    with pytest.raises(BudgetError, match='Unknown provider charge'):
        chat(client)
    assert len(sdk.calls) == guard.status()['rows_attempted'] == 1
    assert guard.status()['api_usd'] == pytest.approx(6.8880865)
    ledger = json.loads(guard.path.read_text())
    assert [a['state'] for a in ledger['jobs']['job']['attempts'].values()] == ['pending']
    resumed = BudgetedClient(guard, 'job', PRICES, client.journal_dir, rows_per_call=1,
                             client=NS(client=sdk), clock=lambda: clock[0])
    with pytest.raises(BudgetError, match='halted'):
        chat(resumed)
    assert len(sdk.calls) == 1


def test_known_empty_completion_retries_with_new_uuid_and_row(tmp_path):
    guard, client, sdk, _ = setup(tmp_path, reply=lambda n: response(n, empty=n == 1))
    assert chat(client).content == 'valid output'
    assert len(sdk.calls) == guard.status()['rows_attempted'] == 2
    assert guard.status()['api_usd'] == pytest.approx(6.8900865)
    attempts = json.loads(guard.path.read_text())['jobs']['job']['attempts']
    assert len(attempts) == 2 and all(a['state'] == 'settled' for a in attempts.values())


def test_missing_cost_retains_reply_and_reservation(tmp_path):
    guard, client, sdk, _ = setup(tmp_path, reply=lambda n: response(n, cost=None))
    with pytest.raises(BudgetError, match='Missing billing receipt'):
        chat(client)
    assert 'valid output' in client.journal_path.read_text()
    assert len(sdk.calls) == 1
    with pytest.raises(BudgetError, match='Unresolved'):
        guard.settle('job', 0, confirmation='unknown is not a refund')


def test_no_response_cache_for_malformed_or_length_reply(tmp_path):
    guard, client, sdk, _ = setup(tmp_path, reply=lambda n: response(n, content='{bad', finish='length'))
    assert chat(client).finish_reason == 'length'
    assert chat(client).content == '{bad'
    assert len(sdk.calls) == guard.status()['rows_attempted'] == 2


def test_row_cap_refuses_before_second_api_call(tmp_path):
    guard, client, sdk, _ = setup(tmp_path, rows=1)
    chat(client)
    with pytest.raises(BudgetError, match='reserved DA rows'):
        chat(client)
    assert len(sdk.calls) == guard.status()['rows_attempted'] == 1


def test_concurrent_clients_share_one_account_sync_per_45_seconds(tmp_path):
    reads = []

    def reader():
        reads.append(1)
        return {'openrouter_usage': '1938.945628064', 'runpod_balance': 700, 'pods': []}

    guard, client, sdk, clock = setup(tmp_path, rows=20, reader=reader)
    clock[0] += 60
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: chat(client), range(12)))
    assert len(results) == len(sdk.calls) == 12
    assert len(reads) == 1
    clock[0] += 44
    chat(client)
    assert len(reads) == 1
    clock[0] += 1
    chat(client)
    assert len(reads) == 2


def test_failed_sync_halts_without_spending_or_repeated_sync(tmp_path):
    reads = []

    def reader():
        reads.append(1)
        raise OSError('provider unavailable')

    guard, client, sdk, clock = setup(tmp_path, reader=reader)
    clock[0] += 60
    for _ in range(3):
        with pytest.raises(BudgetError):
            chat(client)
    assert len(reads) == 1
    assert not sdk.calls
    assert guard.status()['rows_attempted'] == 0


def test_explicit_prices_output_bounds_and_sdk_retries_are_required(tmp_path):
    guard, client, sdk, clock = setup(tmp_path)
    with pytest.raises(BudgetError, match='price bound'):
        client.chat('unpriced', MESSAGES)
    with pytest.raises(ValueError, match='cannot be overridden'):
        client.chat('fake/model', MESSAGES, extra_body={'max_tokens': 1000000})
    with pytest.raises(ValueError, match='Only text'):
        client.chat('fake/model', [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': 'example'}]}])
    sdk.max_retries = 2
    with pytest.raises(BudgetError, match='max_retries must be zero'):
        BudgetedClient(guard, 'job', PRICES, client.journal_dir, client=NS(client=sdk))
    assert not sdk.calls


def test_cached_anthropic_prompt_requires_cache_write_price(tmp_path):
    guard, _, sdk, _ = setup(tmp_path)
    prices = {'anthropic/fake': {'input_per_million': 2, 'output_per_million': 10}}
    client = BudgetedClient(guard, 'job', prices, tmp_path / 'cache-journal',
                            client=NS(client=sdk), clock=lambda: NOW)
    messages = [{'role': 'user', 'content': 'An invariant prefix<<<cache>>>a variable suffix'}]
    with pytest.raises(BudgetError, match='cache_write_per_million'):
        client.chat('anthropic/fake', messages, max_tokens=128, extra_body=EXTRA)
    assert not sdk.calls
