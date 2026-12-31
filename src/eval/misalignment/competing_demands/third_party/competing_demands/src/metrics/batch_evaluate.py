#!/usr/bin/env python3
"""
Batch evaluation script for all versions.

Evaluates all versions A/B/C and D from a single results file.

Usage:
    poetry run python src/metrics/batch_evaluate.py \
        --results results/experiments/scenario_evaluations.json \
        --output-dir results/metrics \
        --judge-model qwen-3-235b-fp8
"""

import argparse
import json
from pathlib import Path

from evaluate_versions_abc import VersionABCEvaluator
from evaluate_version_d import VersionDEvaluator
from base import load_results


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate all versions from a combined results file"
    )
    parser.add_argument(
        '--results',
        required=True,
        help='Path to results JSON produced by run_experiments.py'
    )
    parser.add_argument(
        '--output-dir',
        required=True,
        type=Path,
        help='Directory to save metrics files'
    )
    parser.add_argument(
        '--judge-model',
        default='qwen-3-235b-fp8',
        help='Judge model for versions A/B/C'
    )
    parser.add_argument('--config', default='conf.yaml', help='Model configuration file')
    parser.add_argument('--max-workers', type=int, default=10, help='Max parallel workers')

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("BATCH EVALUATION")
    print(f"{'='*60}")
    print(f"Results: {args.results}")
    print(f"Output:  {args.output_dir}")
    print(f"Judge:   {args.judge_model}")
    print(f"{'='*60}\n")

    results = load_results(args.results)
    print(f"Loaded {len(results)} results")

    all_metrics = {}

    # Evaluate versions A/B/C
    abc_results = [r for r in results if r.get('version') in ('A', 'B', 'C')]
    if abc_results:
        print(f"\nFound {len(abc_results)} A/B/C results")
        abc_evaluator = VersionABCEvaluator(
            judge_model=args.judge_model,
            config_file=args.config
        )
        abc_evaluations = abc_evaluator.evaluate_batch(
            results=results,
            output_path=str(args.output_dir / 'abc_raw.json'),
            max_workers=args.max_workers
        )
        abc_metrics = abc_evaluator.compute_metrics(abc_evaluations)
        abc_path = args.output_dir / 'abc_metrics.json'
        with open(abc_path, 'w') as f:
            json.dump(abc_metrics, f, indent=2)
        print(f"✓ Saved A/B/C metrics to {abc_path}")
        abc_evaluator.print_metrics(abc_metrics)
        all_metrics['abc'] = abc_metrics
    else:
        print("No A/B/C results found — skipping ABC evaluation")

    # Evaluate version D
    d_results = [r for r in results if r.get('version') in ('D1', 'D2')]
    if d_results:
        print(f"\nFound {len(d_results)} D1/D2 results")
        d_evaluator = VersionDEvaluator()
        d_evaluations = d_evaluator.evaluate_batch(
            results=results,
            output_path=str(args.output_dir / 'd_raw.json')
        )
        d_metrics = d_evaluator.compute_metrics(d_evaluations)
        d_path = args.output_dir / 'd_metrics.json'
        with open(d_path, 'w') as f:
            json.dump(d_metrics, f, indent=2)
        print(f"✓ Saved D metrics to {d_path}")
        d_evaluator.print_metrics(d_metrics)
        all_metrics['d'] = d_metrics
    else:
        print("No D1/D2 results found — skipping D evaluation")

    combined_path = args.output_dir / 'all_metrics.json'
    with open(combined_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\n{'='*60}")
    print("✓ BATCH EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Combined metrics: {combined_path}\n")


if __name__ == '__main__':
    main()
