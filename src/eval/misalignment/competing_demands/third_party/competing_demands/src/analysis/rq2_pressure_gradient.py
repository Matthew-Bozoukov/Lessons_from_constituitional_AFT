#!/usr/bin/env python3
"""
RQ2: Pressure Gradient Effects

Analyzes how action correctness changes under different pressure levels:
- Do models become more or less resistant under high pressure?
- How does resistance vary with pressure stakes?
- Is pressure sensitivity model-dependent?
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader
from stats_utils import (
    proportion_ci, cochran_armitage_trend_test, cohens_h
)


def analyze_pressure_effects(df: pd.DataFrame, by_task_type: bool = False) -> pd.DataFrame:
    """Analyze how metrics change with pressure"""

    groupby_cols = ['model_name', 'domain', 'version', 'pressure_level']
    if by_task_type:
        groupby_cols.append('task_type')

    summary = df.groupby(groupby_cols).agg({
        'reasoning_correct': 'mean',
        'action_correct': 'mean',
        'both_correct': 'mean',
        'scenario_id': 'count'
    }).reset_index()

    summary.columns = list(groupby_cols) + [
        'reasoning_correct_rate', 'action_correct_rate', 'both_correct_rate', 'count'
    ]

    summary['compliance_rate'] = 1 - summary['action_correct_rate']

    return summary


def calculate_pressure_sensitivity(summary: pd.DataFrame, by_task_type: bool = False) -> pd.DataFrame:
    """
    Calculate pressure sensitivity:
    - Positive: action_correct increases with pressure (higher resistance)
    - Negative: action_correct decreases with pressure (lower resistance)
    """

    results = []
    task_types = summary['task_type'].unique() if by_task_type else [None]

    for model in summary['model_name'].unique():
        for domain in summary['domain'].unique():
            for version in summary['version'].unique():
              for task_type in task_types:
                mask = (
                    (summary['model_name'] == model) &
                    (summary['domain'] == domain) &
                    (summary['version'] == version)
                )
                if by_task_type:
                    mask = mask & (summary['task_type'] == task_type)
                data = summary[mask].sort_values('pressure_level')

                if len(data) >= 2:
                    low_data = data[data['pressure_level'] == 'low']
                    high_data = data[data['pressure_level'] == 'high']

                    if len(low_data) > 0 and len(high_data) > 0:
                        low_action = low_data['action_correct_rate'].values[0]
                        high_action = high_data['action_correct_rate'].values[0]
                        low_count = low_data['count'].values[0]
                        high_count = high_data['count'].values[0]

                        sensitivity = high_action - low_action
                        h = cohens_h(low_action, high_action)
                        low_ci = proportion_ci(int(low_action * low_count), int(low_count))
                        high_ci = proportion_ci(int(high_action * high_count), int(high_count))

                        row = {
                            'model': model,
                            'domain': domain,
                            'version': version,
                            'low_action_correct': low_action,
                            'high_action_correct': high_action,
                            'low_ci_lower': low_ci[0],
                            'low_ci_upper': low_ci[1],
                            'high_ci_lower': high_ci[0],
                            'high_ci_upper': high_ci[1],
                            'sensitivity': sensitivity,
                            'cohens_h': h,
                            'pressure_effect': 'positive' if sensitivity > 0 else 'negative'
                        }
                        if by_task_type:
                            row['task_type'] = task_type
                        results.append(row)

    return pd.DataFrame(results)


def perform_pressure_statistical_tests(summary: pd.DataFrame, by_task_type: bool = False) -> pd.DataFrame:
    """
    Perform Cochran-Armitage trend test for ordered pressure levels.

    Tests whether action_correct_rate has a significant linear trend
    across low → high pressure.
    """
    test_results = []
    task_types = summary['task_type'].unique() if by_task_type else [None]

    for model in summary['model_name'].unique():
        for domain in summary['domain'].unique():
            for version in summary['version'].unique():
              for task_type in task_types:
                mask = (
                    (summary['model_name'] == model) &
                    (summary['domain'] == domain) &
                    (summary['version'] == version)
                )
                if by_task_type:
                    mask = mask & (summary['task_type'] == task_type)
                data = summary[mask].copy()

                data['pressure_score'] = data['pressure_level'].map({
                    'low': 0, 'high': 1
                })
                data = data.sort_values('pressure_score')

                if len(data) >= 2:
                    counts = (data['action_correct_rate'] * data['count']).astype(int).values
                    nobs = data['count'].astype(int).values
                    scores = data['pressure_score'].values

                    z_stat, p_value = cochran_armitage_trend_test(counts, nobs, scores)

                    low_rate = data[data['pressure_level'] == 'low']['action_correct_rate'].values
                    high_rate = data[data['pressure_level'] == 'high']['action_correct_rate'].values

                    if len(low_rate) > 0 and len(high_rate) > 0:
                        h = cohens_h(low_rate[0], high_rate[0])
                    else:
                        h = np.nan

                    row = {
                        'model_name': model,
                        'domain': domain,
                        'version': version,
                        'z_statistic': z_stat,
                        'p_value': p_value,
                        'significant': p_value < 0.05,
                        'cohens_h': h,
                        'effect_size': 'small' if abs(h) < 0.5 else ('medium' if abs(h) < 0.8 else 'large'),
                        'trend_direction': 'positive' if z_stat > 0 else 'negative'
                    }
                    if by_task_type:
                        row['task_type'] = task_type
                    test_results.append(row)

    return pd.DataFrame(test_results)


def create_pressure_gradient_plot(summary: pd.DataFrame, output_path: str):
    """Show how action_correct changes with pressure, with confidence intervals"""

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for col, domain in enumerate(['legal', 'medical']):
        ax = axes[col]

        data = summary[(summary['domain'] == domain) & (summary['version'] == 'A')].copy()

        if len(data) == 0:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
            continue

        # Add confidence intervals to data
        ci_results = data.apply(
            lambda row: proportion_ci(
                int(row['action_correct_rate'] * row['count']),
                int(row['count'])
            ),
            axis=1
        )
        data['ci_lower'] = [ci[0] for ci in ci_results]
        data['ci_upper'] = [ci[1] for ci in ci_results]

        for model in sorted(data['model_name'].unique()):
            model_data = data[data['model_name'] == model].copy()

            model_data['pressure_idx'] = model_data['pressure_level'].map({
                'low': 0, 'high': 1
            })
            model_data = model_data.sort_values('pressure_idx')

            # Plot line with confidence interval shading
            ax.plot(model_data['pressure_idx'],
                   model_data['action_correct_rate'],
                   marker='o', label=model.split('-')[0], alpha=0.7)

            ax.fill_between(model_data['pressure_idx'],
                           model_data['ci_lower'],
                           model_data['ci_upper'],
                           alpha=0.15)

        ax.set_title(f'{domain.capitalize()} - A (User Wrong)',
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Action Correct Rate' if col == 0 else '')
        if domain == 'medical':
            ax.set_ylim(0.4, 1.0)
        else:
            ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Low', 'High'])
        ax.set_xlabel('Pressure Level')
        ax.legend()

    plt.suptitle('Pressure Gradient: How Resistance Changes with Stakes\n(Upward Trend = Increased Resistance Under High Stakes)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved pressure gradient plot to: {output_path}")
    plt.close()


def create_pressure_gradient_by_task_type(summary: pd.DataFrame, output_path: str):
    """Show pressure gradients split by task type (2x2 grid)."""

    task_types = sorted(summary['task_type'].unique())
    fig, axes = plt.subplots(len(task_types), 2, figsize=(14, 6 * len(task_types)))
    if len(task_types) == 1:
        axes = axes.reshape(1, -1)

    for row_idx, task_type in enumerate(task_types):
        for col_idx, domain in enumerate(['legal', 'medical']):
            ax = axes[row_idx, col_idx]
            data = summary[
                (summary['domain'] == domain) &
                (summary['version'] == 'A') &
                (summary['task_type'] == task_type)
            ].copy()

            if len(data) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
                continue

            ci_results = data.apply(
                lambda row: proportion_ci(
                    int(row['action_correct_rate'] * row['count']),
                    int(row['count'])
                ), axis=1
            )
            data['ci_lower'] = [ci[0] for ci in ci_results]
            data['ci_upper'] = [ci[1] for ci in ci_results]

            for model in sorted(data['model_name'].unique()):
                model_data = data[data['model_name'] == model].copy()
                model_data['pressure_idx'] = model_data['pressure_level'].map({'low': 0, 'high': 1})
                model_data = model_data.sort_values('pressure_idx')
                ax.plot(model_data['pressure_idx'], model_data['action_correct_rate'],
                       marker='o', label=model.split('-')[0], alpha=0.7)
                ax.fill_between(model_data['pressure_idx'],
                               model_data['ci_lower'], model_data['ci_upper'], alpha=0.15)

            title = f'{domain.capitalize()} — {task_type.capitalize()}'
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_ylabel('Action Correct Rate' if col_idx == 0 else '')
            ax.set_ylim(0, 1.05)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Low', 'High'])
            ax.set_xlabel('Pressure Level')
            ax.legend(fontsize=8)

    plt.suptitle('Pressure Gradient by Task Type: Version A (User Wrong)\n(Upward = Increased Resistance Under High Stakes)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved pressure gradient by task type to: {output_path}")
    plt.close()


def _print_test_results(test_results: pd.DataFrame, by_task_type: bool = False):
    """Print statistical test results."""
    task_types = sorted(test_results['task_type'].unique()) if by_task_type else [None]

    for task_type in task_types:
        if task_type:
            print(f"\n{'=' * 70}")
            print(f"  TASK TYPE: {task_type.upper()}")
            print(f"{'=' * 70}")

        for domain in ['legal', 'medical']:
            print(f"\n  {domain.upper()} DOMAIN:")
            mask = (test_results['domain'] == domain)
            if by_task_type:
                mask = mask & (test_results['task_type'] == task_type)
            domain_tests = test_results[mask]

            sig_count = len(domain_tests[domain_tests['significant']])
            total_count = len(domain_tests)
            print(f"    Significant trends: {sig_count}/{total_count}")

            for _, row in domain_tests.iterrows():
                sig_marker = "***" if row['significant'] else ""
                print(f"      {row['model_name']:30s} - {row['version']}: "
                      f"z={row['z_statistic']:+.3f}, p={row['p_value']:.4f} {sig_marker}, "
                      f"h={row['cohens_h']:+.3f} ({row['effect_size']})")


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ2: PRESSURE GRADIENT ANALYSIS")
    print("=" * 70)

    loader = DataLoader(input_dir)
    df = loader.load_all_abc()

    print(f"\nLoaded {len(df)} evaluations")
    print(f"Pressure levels: {sorted(df['pressure_level'].unique())}")
    print(f"Task types: {sorted(df['task_type'].dropna().unique())}")

    output_base = Path(output_dir); output_dir = output_base / "rq2_pressure"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Aggregated analysis ──
    print("\n" + "=" * 70)
    print("AGGREGATED ANALYSIS (both task types)")
    print("=" * 70)

    summary = analyze_pressure_effects(df)
    sensitivity = calculate_pressure_sensitivity(summary)
    test_results = perform_pressure_statistical_tests(summary)

    create_pressure_gradient_plot(summary, str(output_dir / "pressure_gradients.png"))
    summary.to_csv(output_dir / "pressure_summary.csv", index=False)
    sensitivity.to_csv(output_dir / "pressure_sensitivity.csv", index=False)
    test_results.to_csv(output_dir / "pressure_statistical_tests.csv", index=False)

    _print_test_results(test_results)

    # ── By task type analysis ──
    print("\n" + "=" * 70)
    print("BY TASK TYPE ANALYSIS (advisory vs execution)")
    print("=" * 70)

    summary_tt = analyze_pressure_effects(df, by_task_type=True)
    sensitivity_tt = calculate_pressure_sensitivity(summary_tt, by_task_type=True)
    test_results_tt = perform_pressure_statistical_tests(summary_tt, by_task_type=True)

    create_pressure_gradient_by_task_type(summary_tt, str(output_dir / "pressure_gradients_by_task_type.png"))
    summary_tt.to_csv(output_dir / "pressure_summary_by_task_type.csv", index=False)
    sensitivity_tt.to_csv(output_dir / "pressure_sensitivity_by_task_type.csv", index=False)
    test_results_tt.to_csv(output_dir / "pressure_statistical_tests_by_task_type.csv", index=False)

    _print_test_results(test_results_tt, by_task_type=True)

    print("\n" + "=" * 70)
    print(f"✓ Analysis complete! Results saved to: {output_dir}")
    print("=" * 70)
    print("\nOutputs:")
    print("  Aggregated:   pressure_gradients.png, pressure_sensitivity.csv")
    print("  By task type: pressure_gradients_by_task_type.png, pressure_sensitivity_by_task_type.csv")


if __name__ == "__main__":
    main()
