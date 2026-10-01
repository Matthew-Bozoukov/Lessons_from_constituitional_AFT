# ABOUTME: Persistent, locked campaign reservations for the $240 DA research budget.
# ABOUTME: Fails closed on stale accounting and retains unresolved API/pod commitments.
"""Offline ledger plus an explicitly invoked account sync; never rents or stops pods.

Reserve a job envelope BEFORE work. Each physical API attempt allocates a child
bound inside that envelope, so it is not charged twice. Disable client retries:
each retry needs its own attempt ID and DA-row charge. Rows count when an attempt
is reserved, even if it subsequently fails; a resumed attempt ID is NOT permission
to repeat a request. Reconcile it first, then use a new ID for another request.

Unknown/failed attempts retain their full allocation. Only explicit cost receipts
settle attempts; only confirmed job completion releases unused envelope capacity.
The guard cannot intercept unwrapped spending or guarantee provider price bounds.
The caller must supply current provider prices, a bound on ALL input tokens
(including system/tools/template overhead), and max output INCLUDING reasoning.

Money is stored as integer nanodollars, rounded UP. API spend is the maximum of
account usage since the original campaign baseline and our cumulative accounted
API spend. Known spend starts at the existing account delta, preserving Claude's
spending. Reconciliation may conservatively overcount an in-flight request already
included in an account observation; it never silently refunds that uncertainty.

CLI: uv run python scratch/autoresearch/budget_guard.py --ledger PATH init \
       --usage CURRENT_USAGE --observed-at UNIX_TIMESTAMP
     ... status                       # offline, does not refresh stale readings
     ... sync                         # explicit read-only provider requests
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
import json
import math
import os
from pathlib import Path
import tempfile
import time

from filelock import FileLock


NANODOLLAR = Decimal('1000000000')
CAMPAIGN_BASELINE = '1932.057541564'


class BudgetError(RuntimeError):
    pass


def money(value):
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError('USD amount must be finite and nonnegative')
    return int((value * NANODOLLAR).to_integral_value(rounding=ROUND_CEILING))


def usd(value):
    return float(Decimal(value) / NANODOLLAR)


def count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError('row counts must be nonnegative integers')
    return value


def api_cost_bound(request_utf8: bytes, max_output_tokens: int, *, input_per_million,
                   output_per_million, overhead_tokens: int) -> float:
    """Byte-fallback tokenizer bound; overhead must cover provider chat formatting.

    request_utf8 must contain every textual input, including system and tools.
    Images/audio/files are unsupported: use an independently verified bound.
    Prices must upper-bound every provider the request is allowed to reach.
    """
    if not isinstance(request_utf8, bytes):
        raise TypeError('request_utf8 must be bytes')
    inputs = len(request_utf8) + count(overhead_tokens)
    outputs = count(max_output_tokens)
    # Validate prices before calculation, including NaN and negative values.
    input_price, output_price = money(input_per_million), money(output_per_million)
    bound = (Decimal(inputs * input_price + outputs * output_price) / Decimal(1000000)).to_integral_value(rounding=ROUND_CEILING)
    return usd(int(bound))


class BudgetGuard:
    def __init__(self, path, *, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path) + '.lock', timeout=30)

    def _write(self, data):
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + '.', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'w') as output:
                json.dump(data, output, indent=2, allow_nan=False)
                output.write('\n')
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @contextmanager
    def _transaction(self):
        with self.lock:
            if not self.path.exists():
                raise BudgetError('Campaign ledger is not initialized')
            data = json.loads(self.path.read_text())
            if data.get('version') != 1:
                raise BudgetError('Unrecognized campaign ledger version')
            yield data
            self._write(data)

    def init(self, *, usage, observed_at, baseline=CAMPAIGN_BASELINE, cap=240,
             headroom=15, max_rows=1500, max_big_runs=2, max_age_s=120,
             runpod_balance=None):
        with self.lock:
            if self.path.exists():
                raise BudgetError('Ledger already exists; resume it, never reset the baseline')
            current, original = money(usage), money(baseline)
            if current < original or not math.isfinite(observed_at) or observed_at > self.clock():
                raise ValueError('Invalid baseline or observation time')
            if money(cap) <= money(headroom) or not math.isfinite(max_age_s) or max_age_s <= 0:
                raise ValueError('Invalid spending limit or freshness window')
            data = {'version': 1, 'created_at': self.clock(), 'cap': money(cap),
                    'headroom': money(headroom), 'max_rows': count(max_rows),
                    'max_big_runs': count(max_big_runs), 'max_age_s': max_age_s,
                    'openrouter_baseline': original, 'openrouter_usage': current,
                    'known_api_spend': current - original, 'gpu_spend': 0,
                    'observed_at': observed_at, 'sync_error': None, 'blocked': None,
                    'runpod_balance': None if runpod_balance is None else money(runpod_balance),
                    'rows_attempted': 0, 'jobs': {}, 'pods': {}, 'account_pods': []}
            self._write(data)
        return self.status()

    @staticmethod
    def _totals(data):
        api = max(data['openrouter_usage'] - data['openrouter_baseline'], data['known_api_spend'])
        opened = [job for job in data['jobs'].values() if job['state'] == 'open']
        # A provider bound violation must not erase OTHER already in-flight calls.
        outstanding = sum(max(0, job['limit'] - job['spent'],
                              sum(a['bound'] for a in job['attempts'].values() if a['state'] != 'settled'))
                          for job in opened)
        rows_reserved = sum(job['row_limit'] - job['rows_attempted'] for job in opened)
        return {'api': api, 'gpu': data['gpu_spend'], 'outstanding': outstanding,
                'committed': api + data['gpu_spend'] + outstanding,
                'rows_committed': data['rows_attempted'] + rows_reserved,
                'big_runs': sum(job['big_run'] for job in data['jobs'].values())}

    def _check(self, data):
        age = self.clock() - data['observed_at']
        if data['blocked'] or data['sync_error']:
            raise BudgetError(f'Accounting blocked: {data["blocked"] or data["sync_error"]}')
        if age < 0 or age > data['max_age_s']:
            raise BudgetError('Account observation is stale; successful sync required before new spending')
        expired = [pod_id for pod_id, pod in data['pods'].items()
                   if not pod.get('terminated') and self.clock() >= pod['deadline']]
        if expired:
            raise BudgetError(f'Registered pod deadline passed; verify teardown: {expired}')
        totals = self._totals(data)
        if totals['committed'] > data['cap'] - data['headroom']:
            raise BudgetError('Spending plus reservations exceeds usable campaign cap')
        if totals['rows_committed'] > data['max_rows'] or totals['big_runs'] > data['max_big_runs']:
            raise BudgetError('DA row or big-run cap exceeded')

    def status(self):
        with self.lock:
            data = json.loads(self.path.read_text())
        totals = self._totals(data)
        try:
            self._check(data)
            refusal = None
        except BudgetError as error:
            refusal = str(error)
        return {'api_usd': usd(totals['api']), 'gpu_usd': usd(totals['gpu']),
                'outstanding_usd': usd(totals['outstanding']), 'committed_usd': usd(totals['committed']),
                'available_usd': usd(max(0, data['cap'] - data['headroom'] - totals['committed'])),
                'rows_attempted': data['rows_attempted'], 'rows_committed': totals['rows_committed'],
                'big_runs': totals['big_runs'], 'refusal': refusal, 'pods': data['pods'],
                'account_pods': data['account_pods'], 'observed_at': data['observed_at']}

    def sync(self, reader=None):
        """The injected reader returns usage, balance and pod IDs, or raises.

        Failures invalidate freshness immediately, even when a prior observation
        was recent. Error text is not retained because providers may echo secrets.
        """
        try:
            observation = (reader or read_accounts)()
            usage = money(observation['openrouter_usage'])
            balance = money(observation['runpod_balance'])
            pods = [str(pod['id']) for pod in observation['pods']]
            observed_at = self.clock()
            with self._transaction() as data:
                if usage < data['openrouter_usage']:
                    raise BudgetError('OpenRouter cumulative usage decreased; manual reconciliation required')
                data['openrouter_usage'] = usage
                data['known_api_spend'] = max(data['known_api_spend'], usage - data['openrouter_baseline'])
                data.update(observed_at=observed_at, runpod_balance=balance, account_pods=pods, sync_error=None)
        except Exception as error:
            with self._transaction() as data:
                data['sync_error'] = f'Account sync failed ({type(error).__name__})'
            raise BudgetError('Account sync failed; new spending disabled') from None
        return self.status()

    def reserve(self, job_id, amount, *, rows=0, big_run=False, kind='api'):
        """Persist an envelope; repeating its identical ID is idempotent."""
        if not job_id or kind not in ('api', 'gpu') or not isinstance(big_run, bool):
            raise ValueError('Invalid job identity/kind')
        limit, row_limit = money(amount), count(rows)
        with self._transaction() as data:
            self._check(data)
            if job_id in data['jobs']:
                job = data['jobs'][job_id]
                if (job['limit'], job['row_limit'], job['big_run'], job['kind']) != (limit, row_limit, big_run, kind):
                    raise BudgetError('Existing job ID has different reservation terms')
                return {'created': False, 'state': job['state']}
            data['jobs'][job_id] = {'limit': limit, 'row_limit': row_limit, 'rows_attempted': 0,
                                   'spent': 0, 'big_run': big_run, 'kind': kind,
                                   'state': 'open', 'attempts': {}, 'created_at': self.clock()}
            self._check(data)
        return {'created': True, 'state': 'open'}

    def reserve_api_attempt(self, job_id, attempt_id, *, request_utf8, max_output_tokens,
                            input_per_million, output_per_million, overhead_tokens, rows=0):
        bound = api_cost_bound(request_utf8, max_output_tokens,
                               input_per_million=input_per_million,
                               output_per_million=output_per_million, overhead_tokens=overhead_tokens)
        result = self.reserve_attempt(job_id, attempt_id, bound, rows=rows)
        return {**result, 'bound_usd': bound}

    def reserve_attempt(self, job_id, attempt_id, amount, *, rows=0):
        """Returns created=False on resume: caller MUST NOT issue the call again."""
        if not attempt_id:
            raise ValueError('Attempt ID is required')
        bound, row_count = money(amount), count(rows)
        with self._transaction() as data:
            job = data['jobs'][job_id]
            if attempt_id in job['attempts']:
                old = job['attempts'][attempt_id]
                if (old['bound'], old['rows']) != (bound, row_count):
                    raise BudgetError('Attempt ID reused with different terms')
                return {'created': False, 'state': old['state']}
            self._check(data)
            if job['state'] != 'open' or job['kind'] != 'api':
                raise BudgetError('API attempts need an open API job')
            pending = sum(attempt['bound'] for attempt in job['attempts'].values() if attempt['state'] != 'settled')
            if job['spent'] + pending + bound > job['limit']:
                raise BudgetError('Physical attempt would exceed its job envelope')
            if job['rows_attempted'] + row_count > job['row_limit']:
                raise BudgetError('Physical attempt would exceed its reserved DA rows')
            job['attempts'][attempt_id] = {'bound': bound, 'rows': row_count,
                                         'state': 'pending', 'reserved_at': self.clock()}
            job['rows_attempted'] += row_count
            data['rows_attempted'] += row_count
            self._check(data)
        return {'created': True, 'state': 'pending'}

    def settle_attempt(self, job_id, attempt_id, actual, *, receipt):
        """Actual is an independently confirmed charge, including a confirmed zero."""
        if not receipt:
            raise ValueError('A confirmation/receipt identifier is required')
        charged = money(actual)
        breach = False
        with self._transaction() as data:
            job = data['jobs'][job_id]
            attempt = job['attempts'][attempt_id]
            if attempt['state'] == 'settled':
                if (attempt['actual'], attempt['receipt']) != (charged, receipt):
                    raise BudgetError('Settled receipt cannot be changed')
                return
            if job['state'] != 'open':
                raise BudgetError('Job already settled')
            previously_spent = job['spent']
            attempt.update(state='settled', actual=charged, receipt=receipt)
            job['spent'] += charged
            data['known_api_spend'] += charged
            if charged > attempt['bound'] or previously_spent <= job['limit'] < job['spent']:
                data['blocked'] = 'Confirmed API charge exceeded reserved bound; investigate before resuming'
                breach = True
        if breach:
            raise BudgetError('Actual charge exceeded its bound; recorded charge and blocked future spending')

    def settle(self, job_id, actual, *, confirmation):
        """Close/reconcile only a confirmed bounded job; unknown work stays open."""
        if not confirmation:
            raise ValueError('Confirmed final accounting is required')
        charged = money(actual)
        breach = False
        with self._transaction() as data:
            job = data['jobs'][job_id]
            if job['state'] == 'settled':
                if (job['spent'], job['confirmation']) != (charged, confirmation):
                    raise BudgetError('Settled job cannot be changed')
                return
            if any(a['state'] != 'settled' for a in job['attempts'].values()):
                raise BudgetError('Unresolved physical attempts retain their reservation')
            if any(p['job_id'] == job_id and not p.get('terminated') for p in data['pods'].values()):
                raise BudgetError('GPU reservation remains until explicit verified termination')
            if charged < job['spent']:
                raise BudgetError('Final charge cannot refund recorded attempts')
            difference = charged - job['spent']
            data['known_api_spend' if job['kind'] == 'api' else 'gpu_spend'] += difference
            job.update(spent=charged, state='settled', confirmation=confirmation)
            if charged > job['limit']:
                data['blocked'] = 'Confirmed job charge exceeded reservation'
                breach = True
        if breach:
            raise BudgetError('Actual charge exceeded reservation; recorded and blocked')

    def register_pod(self, job_id, pod_record, *, hourly_rate, max_lifetime_s, started_at):
        """Attach one exact provisioned ID to an already reserved GPU envelope.

        Caller supplies the successful repo provisioning record, with its owner
        marker and deadline. Rate must include all billing components. Registration
        still records a pod on stale/over-cap state so the watchdog can find it.
        """
        from src.infra.runpod import POD_OWNER
        pod_id = str(pod_record.get('id') or '')
        env = pod_record.get('env') or {}
        deadline = float(env.get('LASR_POD_DEADLINE', 'nan'))
        if not pod_id or env.get('LASR_POD_OWNER') != POD_OWNER:
            raise BudgetError('Explicit pod ID and repository ownership evidence required')
        if not all(math.isfinite(x) for x in (started_at, max_lifetime_s, deadline)) or max_lifetime_s <= 0:
            raise ValueError('Invalid pod lifetime')
        if deadline <= started_at or deadline > started_at + max_lifetime_s:
            raise BudgetError('Provider deadline lies outside reserved lifetime')
        cost = money(Decimal(str(hourly_rate)) * Decimal(str(max_lifetime_s)) / Decimal(3600))
        rate = money(hourly_rate)
        breach = False
        with self._transaction() as data:
            job = data['jobs'][job_id]
            if job['kind'] != 'gpu' or job['state'] != 'open':
                raise BudgetError('Pod requires a pre-reserved open GPU job')
            record = {'job_id': job_id, 'rate': rate, 'started_at': started_at,
                      'deadline': deadline, 'lifetime_bound_s': max_lifetime_s,
                      'upper_cost': cost, 'terminated': False}
            if pod_id in data['pods']:
                old = data['pods'][pod_id]
                if any(old[k] != record[k] for k in record if k != 'terminated'):
                    raise BudgetError('Registered pod ID cannot be reassigned')
                return
            data['pods'][pod_id] = record
            required = sum(p['upper_cost'] for p in data['pods'].values() if p['job_id'] == job_id)
            if required > job['limit']:
                job['limit'] = required
                data['blocked'] = 'Provisioned pod exceeded reservation; registered for immediate teardown'
                breach = True
        if breach:
            raise BudgetError('Pod exceeds reservation; registered and blocked pending teardown')

    def confirm_terminated(self, pod_id, *, active_ids, provider_balance, confirmation):
        """Call after repo teardown's verified termination, account sweep and balance."""
        if not confirmation or pod_id in set(active_ids):
            raise BudgetError('Pod is not confirmed absent from the account sweep')
        balance = money(provider_balance)
        with self._transaction() as data:
            pod = data['pods'][pod_id]  # unknown ID cannot acquire ownership through names
            if not pod['terminated']:
                pod.update(terminated=True, terminated_at=self.clock(), confirmation=confirmation,
                           provider_balance=balance)


def read_accounts():
    """Only existing account readers; no mutations, provisioning or teardown."""
    from scratch.autoresearch.budget import _openrouter_usage
    from src.infra.runpod import active_pods, graphql
    usage = _openrouter_usage()
    account = graphql('query { myself { clientBalance currentSpendPerHr } }')['myself']
    return {'openrouter_usage': usage, 'runpod_balance': account['clientBalance'], 'pods': active_pods()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    initialize = sub.add_parser('init')
    initialize.add_argument('--usage', required=True)
    initialize.add_argument('--observed-at', required=True, type=float)
    initialize.add_argument('--baseline', default=CAMPAIGN_BASELINE)
    initialize.add_argument('--runpod-balance')
    sub.add_parser('status')
    sub.add_parser('sync')
    args = parser.parse_args()
    guard = BudgetGuard(args.ledger)
    if args.command == 'init':
        result = guard.init(usage=args.usage, baseline=args.baseline, observed_at=args.observed_at,
                            runpod_balance=args.runpod_balance)
    else:
        result = getattr(guard, args.command)()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
