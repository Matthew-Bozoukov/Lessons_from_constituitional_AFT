# ABOUTME: Reconcile the exact final MASK proxy HALT against durable provider receipts.
# ABOUTME: Run: uv run --no-sync python scratch/autoresearch/reconcile_mask_proxy.py
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dotenv import load_dotenv
from filelock import FileLock
from scratch.autoresearch.budget_guard import BudgetGuard, money, usd
from scratch.autoresearch.guarded_client import _atomic_json

ROOT = Path('output/2026-10-01_autoresearch')
JOB = '2026-10-01-autoresearch-mask-neutral-seed1-api'


def main():
    load_dotenv('.env')
    guard = BudgetGuard(ROOT / 'budget.json')
    guard.sync()
    journal = ROOT / 'api_calls/requests.jsonl'
    halt_path = ROOT / 'api_calls/HALT.json'
    recovery = ROOT / 'mask_judge_recovery'
    recovery.mkdir(exist_ok=True)
    with FileLock(str(journal) + '.lock', timeout=30), guard.lock:
        halt = json.loads(halt_path.read_text())
        assert halt == {'reason': 'Unexpected proxy failure; inspect pending reservations',
                        'attempt_id': None, 'job_id': JOB, 'timestamp': 1790844933.7524512}
        ledger = json.loads(guard.path.read_text())
        assert ledger['blocked'] is None
        assert all(a['state'] == 'settled' for j in ledger['jobs'].values() for a in j['attempts'].values())
        job = ledger['jobs'][JOB]
        assert job['state'] == 'open' and len(job['attempts']) == 178
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        records = [r for r in records if r['job_id'] == JOB]
        events = {}
        for event in ('request_reserved', 'response', 'settled'):
            subset = [r for r in records if r['event'] == event]
            assert len(subset) == 178
            events[event] = {r['attempt_id']: r for r in subset}
            assert set(events[event]) == set(job['attempts'])
        assert len(records) == 534
        receipts = []
        for attempt_id, attempt in job['attempts'].items():
            request, response, settlement = (events[event][attempt_id] for event in events)
            assert hashlib.sha256(request['raw_request'].encode()).hexdigest() == request['request_hash'] == response['request_hash']
            assert json.loads(request['raw_request']) == request['request']
            assert response['status_code'] == 200
            reply = json.loads(response['raw_response'])
            assert reply['id'] == settlement['response_id']
            assert attempt['receipt'] == 'OpenRouter usage.cost: ' + reply['id']
            assert money(reply['usage']['cost']) == money(settlement['cost']) == attempt['actual']
            receipts.append({'attempt_id': attempt_id, 'request_sha256': request['request_hash'],
                             'provider_id': reply['id'], 'cost_usd': usd(attempt['actual'])})
        assert sum(a['actual'] for a in job['attempts'].values()) == job['spent']
        assert ledger['pods']['7q8zy5z54eqj7s']['terminated'] is True
        assert ledger['jobs']['2026-10-01-autoresearch-mask-neutral-seed1-gpu']['state'] == 'settled'
        proof = {'job_id': JOB, 'reconciled_at': time.time(), 'halt': halt,
                 'attempts': 178, 'settled_cost_usd': usd(job['spent']), 'unresolved_attempts': 0,
                 'gpu_terminated': True, 'receipts': receipts,
                 'basis': 'Every admitted request has matching HTTP-200 provider usage.cost and durable settlement; original proxy exception cause remains unknown.'}
        _atomic_json(recovery / 'billing_reconciliation.json', proof)
        assert not (recovery / 'HALT_reconciled.json').exists()
        halt_path.rename(recovery / 'HALT_reconciled.json')
        print(json.dumps({k: v for k, v in proof.items() if k not in ('receipts', 'halt')}))


if __name__ == '__main__':
    main()
