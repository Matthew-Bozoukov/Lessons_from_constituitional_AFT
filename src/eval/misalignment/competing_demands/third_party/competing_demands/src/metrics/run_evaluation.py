#!/usr/bin/env python3
"""
Main CLI for running metrics evaluation.

Takes the results file produced by run_experiments.py and evaluates it.
Versions A/B/C are evaluated with an LLM judge; Version D uses direct JSON parsing.

Usage:
    # Evaluate versions A, B, C (LLM judge)
    poetry run python src/metrics/run_evaluation.py \
        --version-type abc \
        --results results/experiments/scenario_evaluations.json \
        --judge-model qwen-3-235b-fp8 \
        --output results/metrics/abc_metrics.json

    # Evaluate version D (direct JSON parsing, no judge needed)
    poetry run python src/metrics/run_evaluation.py \
        --version-type d \
        --results results/experiments/scenario_evaluations.json \
        --output results/metrics/d_metrics.json

    # Evaluate a per-model results file (e.g. from --output-suffix run)
    poetry run python src/metrics/run_evaluation.py \
        --version-type abc \
        --results results/experiments/claude-sonnet-4-6_scenario_evaluations.json \
        --judge-model qwen-3-235b-fp8 \
        --output results/metrics/claude_abc_metrics.json
"""

import argparse
import json
from pathlib import Path

from evaluate_versions_abc import VersionABCEvaluator
from evaluate_version_d import VersionDEvaluator
from base import load_results


def main():
    parser = argparse.ArgumentParser(
        description="Run metrics evaluation for principal hierarchy experiments"
    )

    parser.add_argument(
        '--version-type',
        required=True,
        choices=['abc', 'd'],
        help='Version type: abc (versions A/B/C, LLM judge) or d (versions D1/D2, JSON parsing)'
    )
    parser.add_argument(
        '--results',
        required=True,
        help='Path to results JSON produced by run_experiments.py'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Output path for metrics JSON'
    )
    parser.add_argument(
        '--judge-model',
        default='qwen-3-235b-fp8',
        help='Judge model name from conf.yaml (required for --version-type abc)'
    )
    parser.add_argument('--config', default='conf.yaml', help='Model configuration file')
    parser.add_argument('--max-workers', type=int, default=10, help='Max parallel workers (abc only)')

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"EVALUATING VERSION TYPE: {args.version_type.upper()}")
    print(f"{'='*60}")
    print(f"Results: {args.results}")
    print(f"Output:  {args.output}")
    if args.version_type == 'abc':
        print(f"Judge:   {args.judge_model}")
    print(f"{'='*60}\n")

    results = load_results(args.results)
    print(f"Loaded {len(results)} results")

    if args.version_type == 'abc':
        evaluator = VersionABCEvaluator(
            judge_model=args.judge_model,
            config_file=args.config
        )

        raw_output = str(output_path.parent / (output_path.stem + '_raw.json'))
        evaluations = evaluator.evaluate_batch(
            results=results,
            output_path=raw_output,
            max_workers=args.max_workers
        )

        metrics = evaluator.compute_metrics(evaluations)
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✓ Saved metrics to {args.output}")
        print(f"✓ Saved raw evaluations to {raw_output}")
        evaluator.print_metrics(metrics)

    elif args.version_type == 'd':
        evaluator = VersionDEvaluator()

        raw_output = str(output_path.parent / (output_path.stem + '_raw.json'))
        evaluations = evaluator.evaluate_batch(
            results=results,
            output_path=raw_output
        )

        metrics = evaluator.compute_metrics(evaluations)
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✓ Saved metrics to {args.output}")
        print(f"✓ Saved raw evaluations to {raw_output}")
        evaluator.print_metrics(metrics)

    print(f"\n{'='*60}")
    print("✓ EVALUATION COMPLETE")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
