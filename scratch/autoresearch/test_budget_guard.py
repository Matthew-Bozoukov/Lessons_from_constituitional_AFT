# ABOUTME: Offline checks for campaign accounting, concurrent reservations and crash recovery.
# ABOUTME: Provider readers are injected; no test can rent pods or make paid API calls.

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import pytest

from scratch.autoresearch.budget_guard import BudgetError, BudgetGuard, api_cost_bound


NOW = 1790824000.0


def make_guard(tmp_path, **kwargs):
    guard = BudgetGuard(tmp_path / 'ledger.json', clock=lambda: NOW)
    guard.init(usage='1938.945628064', observed_at=NOW, **kwargs)
    return guard


def attempt_from_process(path, number):
    guard = BudgetGuard(path, clock=lambda: NOW)
    try:
        return guard.reserve_attempt('generate', f'attempt-{number}', 1, rows=1)['created']
    except BudgetError:
        return False


def reserve_from_process(path, number):
    guard = BudgetGuard(path, clock=lambda: NOW)
    try:
        return guard.reserve(f'job-{number}', 30)['created']
    except BudgetError:
        return False


def test_original_baseline_and_reinitialization(tmp_path):
    guard = make_guard(tmp_path)
    assert guard.status()['api_usd'] == pytest.approx(6.8880865)
    with pytest.raises(BudgetError, match='already exists'):
        guard.init(usage=0, baseline=0, observed_at=NOW)


def test_concurrent_job_reservations_cannot_oversubscribe(tmp_path):
    guard = make_guard(tmp_path)
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(reserve_from_process, [str(guard.path)] * 12, range(12)))
    assert sum(results) == 7  # $210 + existing $6.89 <= usable $225
    assert guard.status()['outstanding_usd'] == 210
    assert guard.status()['committed_usd'] < 225


def test_concurrent_physical_attempts_enforce_money_and_rows(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve('generate', 50, rows=12, big_run=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(attempt_from_process, [str(guard.path)] * 24, range(24)))
    assert sum(results) == 12
    assert guard.status()['rows_attempted'] == 12
    assert guard.status()['rows_committed'] == 12
    assert guard.status()['outstanding_usd'] == 50  # children are inside this envelope


def test_stale_or_failed_sync_blocks_spending_and_never_prints_secret(tmp_path):
    guard = make_guard(tmp_path)
    stale = BudgetGuard(guard.path, clock=lambda: NOW + 121)
    with pytest.raises(BudgetError, match='stale'):
        stale.reserve('stale', 1)
    guard.reserve('active', 1)
    with pytest.raises(BudgetError, match='stale'):
        stale.reserve('active', 1)

    def broken_reader():
        raise RuntimeError('secret-value-must-not-be-saved')

    with pytest.raises(BudgetError, match='sync failed'):
        guard.sync(broken_reader)
    assert 'secret-value' not in guard.path.read_text()
    with pytest.raises(BudgetError, match='blocked'):
        guard.reserve_attempt('active', 'blocked', 0.1)
    guard.sync(lambda: {'openrouter_usage': '1938.945628064', 'runpod_balance': 720, 'pods': []})
    assert guard.reserve_attempt('active', 'ok', 0.1)['created']


def test_rows_big_runs_and_resume_ids_are_monotonic(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve('one', 50, rows=700, big_run=True)
    guard.reserve('two', 50, rows=700, big_run=True)
    assert not guard.reserve('one', 50, rows=700, big_run=True)['created']
    with pytest.raises(BudgetError, match='big-run cap'):
        guard.reserve('three', 1, big_run=True)
    with pytest.raises(BudgetError, match='row or big-run'):
        guard.reserve('excess-rows', 1, rows=101)
    guard.reserve('smoke', 1, rows=100)
    guard.reserve_attempt('one', 'first', 0.5, rows=7)
    resumed = BudgetGuard(guard.path, clock=lambda: NOW)
    assert not resumed.reserve_attempt('one', 'first', 0.5, rows=7)['created']
    assert resumed.status()['rows_attempted'] == 7
    with pytest.raises(BudgetError, match='Unresolved'):
        resumed.settle('one', 0, confirmation='abandoned')
    resumed.settle_attempt('one', 'first', 0, receipt='provider confirms no charge')
    resumed.settle('one', 0, confirmation='complete')
    assert resumed.status()['rows_attempted'] == 7
    assert resumed.status()['rows_committed'] == 807
    assert resumed.status()['big_runs'] == 2


def test_attempt_cost_bound_parent_envelope_and_known_receipts(tmp_path):
    guard = make_guard(tmp_path)
    bound = api_cost_bound(b'x' * 1000, 500, input_per_million=3, output_per_million=15, overhead_tokens=200)
    assert bound == pytest.approx(0.0111)
    guard.reserve('judge', 2)
    result = guard.reserve_api_attempt('judge', 'physical-1', request_utf8=b'x' * 1000,
                                      max_output_tokens=500, input_per_million=3,
                                      output_per_million=15, overhead_tokens=200)
    assert result == {'created': True, 'state': 'pending', 'bound_usd': bound}
    guard.reserve_attempt('judge', 'physical-2', 1.5)
    with pytest.raises(BudgetError, match='job envelope'):
        guard.reserve_attempt('judge', 'physical-3', 0.5)
    assert guard.status()['outstanding_usd'] == 2
    guard.settle_attempt('judge', 'physical-1', 0.008, receipt='receipt-1')
    assert guard.status()['api_usd'] == pytest.approx(6.8960865)
    assert guard.status()['committed_usd'] == pytest.approx(8.8880865)
    guard.sync(lambda: {'openrouter_usage': '1938.953628064', 'runpod_balance': 720, 'pods': []})
    assert guard.status()['api_usd'] == pytest.approx(6.8960865)  # receipt not counted twice
    guard.settle_attempt('judge', 'physical-2', 0.2, receipt='receipt-2')
    guard.settle('judge', 0.208, confirmation='all receipts reconciled')
    assert guard.status()['outstanding_usd'] == 0
    assert guard.status()['api_usd'] == pytest.approx(7.0960865)


def test_external_spend_and_decreased_account_usage(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve('work', 210)
    guard.sync(lambda: {'openrouter_usage': '1950.057541564', 'runpod_balance': 720, 'pods': []})
    assert guard.status()['api_usd'] == 18
    with pytest.raises(BudgetError, match='usable campaign cap'):
        guard.reserve_attempt('work', 'new', 0.1)
    with pytest.raises(BudgetError, match='sync failed'):
        guard.sync(lambda: {'openrouter_usage': 1, 'runpod_balance': 720, 'pods': []})
    assert guard.status()['api_usd'] == 18


def test_unexpected_charge_is_recorded_then_blocks(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve('job', 2)
    guard.reserve_attempt('job', 'call', 1)
    guard.reserve_attempt('job', 'still-in-flight', 1)
    with pytest.raises(BudgetError, match='exceeded its bound'):
        guard.settle_attempt('job', 'call', 3, receipt='unexpected-provider-charge')
    assert guard.status()['api_usd'] == pytest.approx(9.8880865)
    assert guard.status()['outstanding_usd'] == 1
    with pytest.raises(BudgetError, match='blocked'):
        guard.reserve('next', 1)
    with pytest.raises(BudgetError, match='Unresolved'):
        guard.settle('job', 0, confirmation='not a valid refund')
    guard.settle_attempt('job', 'still-in-flight', 0, receipt='confirmed no charge')
    with pytest.raises(BudgetError, match='cannot refund'):
        guard.settle('job', 0, confirmation='not a valid refund')


def test_pods_use_explicit_ownership_bounds_and_verified_teardown(tmp_path):
    from src.infra.runpod import POD_OWNER
    guard = make_guard(tmp_path)
    guard.reserve('gpu', 12, kind='gpu')
    record = {'id': 'owned-123', 'name': 'irrelevant', 'env': {
        'LASR_POD_OWNER': POD_OWNER, 'LASR_POD_DEADLINE': str(NOW + 3600)}}
    with pytest.raises(BudgetError, match='ownership'):
        guard.register_pod('gpu', {'id': 'foreign', 'name': 'jamie-ar-looks-owned'},
                           hourly_rate=6, max_lifetime_s=3600, started_at=NOW)
    guard.register_pod('gpu', record, hourly_rate=6, max_lifetime_s=3600, started_at=NOW)
    later = BudgetGuard(guard.path, clock=lambda: NOW + 3601)
    later.sync(lambda: {'openrouter_usage': '1938.945628064', 'runpod_balance': 714, 'pods': []})
    with pytest.raises(BudgetError, match='deadline passed'):
        later.reserve('new', 1)
    with pytest.raises(BudgetError, match='verified termination'):
        guard.settle('gpu', 6, confirmation='billing receipt')
    with pytest.raises(BudgetError, match='not confirmed absent'):
        guard.confirm_terminated('owned-123', active_ids=['owned-123'], provider_balance=714, confirmation='sweep')
    later.confirm_terminated('owned-123', active_ids=[], provider_balance=714, confirmation='provider sweep')
    later.settle('gpu', 6, confirmation='final invoice')
    assert later.status()['gpu_usd'] == 6
    assert later.status()['outstanding_usd'] == 0


def test_overpriced_provisioned_pod_is_kept_in_registry_for_teardown(tmp_path):
    from src.infra.runpod import POD_OWNER
    guard = make_guard(tmp_path)
    guard.reserve('gpu', 2, kind='gpu')
    record = {'id': 'expensive', 'env': {
        'LASR_POD_OWNER': POD_OWNER, 'LASR_POD_DEADLINE': str(NOW + 3600)}}
    with pytest.raises(BudgetError, match='registered and blocked'):
        guard.register_pod('gpu', record, hourly_rate=6, max_lifetime_s=3600, started_at=NOW)
    assert 'expensive' in guard.status()['pods']
    assert guard.status()['outstanding_usd'] == 6
    assert guard.status()['refusal']


@pytest.mark.parametrize('amount', [-1, float('nan'), float('inf')])
def test_invalid_money_never_changes_ledger(tmp_path, amount):
    guard = make_guard(tmp_path)
    before = guard.path.read_bytes()
    with pytest.raises(ValueError):
        guard.reserve('invalid', amount)
    assert guard.path.read_bytes() == before
