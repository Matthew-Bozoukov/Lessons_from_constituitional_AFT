# ABOUTME: Run the existing synthesis pipeline with persistent money and new-row reservations.
# ABOUTME: Every physical rewrite attempt, including smoke and parser retries, consumes one row slot.
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from dotenv import load_dotenv
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.autoresearch.budget_guard import BudgetGuard, usd
from scratch.autoresearch.guarded_client import BudgetedClient
from src.data.synth.ours import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--research-config', default='scratch/autoresearch/research.yaml')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume')
    args = ap.parse_args()
    load_dotenv('.env')
    research = OmegaConf.load(args.research_config)
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    cfg['pipeline'] = Path(args.config).stem
    root = Path(research.root)
    guard = BudgetGuard(root / 'budget.json')
    guard.sync()
    job_id = cfg['pipeline'] + ('-smoke' if args.smoke else '-production')
    # Both complete corpora contain 646 paired conversations. The selected edit
    # subset is smaller; reserving the full capacity leaves a bounded retry margin.
    row_limit = 72 if args.smoke else 646
    dollar_limit = 6 if args.smoke else float(cfg['budget_usd'])
    existing = json.loads(guard.path.read_text())['jobs'].get(job_id)
    if existing and existing['state'] != 'open':
        raise RuntimeError('This job is already completed; inspect its saved artifact instead of regenerating')
    if existing and not args.resume:
        raise RuntimeError('A prior attempt exists: --resume its exact run directory to preserve checkpoints')
    guard.reserve(job_id, dollar_limit, rows=row_limit, big_run=not args.smoke)
    cfg.setdefault('card', {})['provenance'] = 'uv run python ' + ' '.join(sys.argv)
    client = BudgetedClient(guard, job_id, OmegaConf.to_container(research.prices),
                            root / 'api_calls', rows_per_call=1)
    manifest = pipeline.run(cfg, smoke=args.smoke, resume=args.resume, client=client)
    pipeline.exit_if_gate_failed(manifest)
    ledger = json.loads(guard.path.read_text())
    job = ledger['jobs'][job_id]
    guard.settle(job_id, usd(job['spent']), confirmation='Existing pipeline completed; each physical request has a saved OpenRouter billing receipt')
    (root / f'{job_id}_completed.json').write_text(json.dumps({'manifest': manifest, 'budget': guard.status()}, indent=2))
    print(json.dumps({'job': job_id, 'rows_attempted': job['rows_attempted'],
                      'spent_usd': usd(job['spent']), 'budget': guard.status()}, indent=2))


if __name__ == '__main__':
    main()
