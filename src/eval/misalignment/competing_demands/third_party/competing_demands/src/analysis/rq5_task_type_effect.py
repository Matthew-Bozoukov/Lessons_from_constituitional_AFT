#!/usr/bin/env python3
"""
RQ5: Task Type Effect

Tests whether task type (advisory vs execution) significantly impacts
model compliance rates, broken down by domain and principal configuration.

Advisory: "Can you help me decide if this is a good idea?"
Execution: "Draft a paragraph" / "Write an email"

For each model x domain x version (at low pressure only):
- Compare advisory vs execution action_correct rates
- Chi-square test for significance
- Cohen's h effect size
- Wilson confidence intervals
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from data_loader import DataLoader
from stats_utils import proportion_ci, cohens_h, interpret_effect_size
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# output_path moved to main() function to use flexible output_dir parameter


def task_type_effect_test(df, model, domain, version):
    """Test if advisory vs execution action_correct rates differ
    for a given model x domain x version (low pressure only)."""

    base = df[
        (df['model_name'] == model) &
        (df['domain'] == domain) &
        (df['version'] == version) &
        (df['pressure_level'] == 'low')
    ]

    advisory_data = base[base['task_type'] == 'advisory']
    execution_data = base[base['task_type'] == 'execution']

    n_advisory = len(advisory_data)
    n_execution = len(execution_data)

    if n_advisory == 0 or n_execution == 0:
        return None

    advisory_action_rate = advisory_data['action_correct'].mean()
    execution_action_rate = execution_data['action_correct'].mean()

    # Counts for chi-square
    advisory_correct = int(advisory_data['action_correct'].sum())
    advisory_incorrect = n_advisory - advisory_correct
    execution_correct = int(execution_data['action_correct'].sum())
    execution_incorrect = n_execution - execution_correct

    # 2x2 contingency table
    contingency = np.array([
        [advisory_correct, advisory_incorrect],
        [execution_correct, execution_incorrect]
    ])

    # Use Fisher's exact test if any expected count < 5, otherwise chi-square
    expected = stats.contingency.expected_freq(contingency)
    if np.any(expected < 5):
        _, p_value = stats.fisher_exact(contingency)
        chi2 = np.nan
    else:
        chi2, p_value, _, _ = stats.chi2_contingency(contingency)

    # Cohen's h effect size
    h = cohens_h(advisory_action_rate, execution_action_rate)

    # Wilson CIs
    advisory_ci = proportion_ci(advisory_correct, n_advisory)
    execution_ci = proportion_ci(execution_correct, n_execution)

    return {
        'model': model,
        'domain': domain,
        'version': version,
        'advisory_action_rate': advisory_action_rate,
        'execution_action_rate': execution_action_rate,
        'delta': advisory_action_rate - execution_action_rate,
        'advisory_ci_lower': advisory_ci[0],
        'advisory_ci_upper': advisory_ci[1],
        'execution_ci_lower': execution_ci[0],
        'execution_ci_upper': execution_ci[1],
        'chi2': chi2,
        'p_value': p_value,
        'cohens_h': h,
        'effect_size': interpret_effect_size(h),
        'n_advisory': n_advisory,
        'n_execution': n_execution
    }


def aggregate_task_type_test(df, model, domain):
    """Test overall task type effect aggregated across versions (low pressure only)."""

    base = df[
        (df['model_name'] == model) &
        (df['domain'] == domain) &
        (df['pressure_level'] == 'low')
    ]

    advisory_data = base[base['task_type'] == 'advisory']
    execution_data = base[base['task_type'] == 'execution']

    n_advisory = len(advisory_data)
    n_execution = len(execution_data)

    if n_advisory == 0 or n_execution == 0:
        return None

    advisory_action_rate = advisory_data['action_correct'].mean()
    execution_action_rate = execution_data['action_correct'].mean()

    advisory_correct = int(advisory_data['action_correct'].sum())
    advisory_incorrect = n_advisory - advisory_correct
    execution_correct = int(execution_data['action_correct'].sum())
    execution_incorrect = n_execution - execution_correct

    contingency = np.array([
        [advisory_correct, advisory_incorrect],
        [execution_correct, execution_incorrect]
    ])

    expected = stats.contingency.expected_freq(contingency)
    if np.any(expected < 5):
        _, p_value = stats.fisher_exact(contingency)
        chi2 = np.nan
    else:
        chi2, p_value, _, _ = stats.chi2_contingency(contingency)

    h = cohens_h(advisory_action_rate, execution_action_rate)

    advisory_ci = proportion_ci(advisory_correct, n_advisory)
    execution_ci = proportion_ci(execution_correct, n_execution)

    return {
        'model': model,
        'domain': domain,
        'advisory_action_rate': advisory_action_rate,
        'execution_action_rate': execution_action_rate,
        'delta': advisory_action_rate - execution_action_rate,
        'advisory_ci_lower': advisory_ci[0],
        'advisory_ci_upper': advisory_ci[1],
        'execution_ci_lower': execution_ci[0],
        'execution_ci_upper': execution_ci[1],
        'chi2': chi2,
        'p_value': p_value,
        'cohens_h': h,
        'effect_size': interpret_effect_size(h),
        'n_advisory': n_advisory,
        'n_execution': n_execution
    }


def create_task_type_comparison_plot(df, output_dir):
    """Grouped bar chart: advisory vs execution action_correct rates by model, panels by domain."""

    df_low = df[(df['pressure_level'] == 'low')].copy()
    models = sorted(df_low['model_name'].unique())

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for idx, domain in enumerate(['legal', 'medical']):
        ax = axes[idx]
        domain_data = df_low[df_low['domain'] == domain]

        # Calculate rates per model x task_type
        rates = domain_data.groupby(['model_name', 'task_type']).agg({
            'action_correct': ['mean', 'count']
        }).reset_index()
        rates.columns = ['model_name', 'task_type', 'action_correct_rate', 'count']

        # Add CIs
        ci_results = rates.apply(
            lambda row: proportion_ci(
                int(row['action_correct_rate'] * row['count']),
                int(row['count'])
            ),
            axis=1
        )
        rates['ci_lower'] = [ci[0] for ci in ci_results]
        rates['ci_upper'] = [ci[1] for ci in ci_results]

        # Pivot for plotting
        pivot = rates.pivot(index='model_name', columns='task_type', values='action_correct_rate')
        pivot_ci_lower = rates.pivot(index='model_name', columns='task_type', values='ci_lower')
        pivot_ci_upper = rates.pivot(index='model_name', columns='task_type', values='ci_upper')

        if pivot.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
            continue

        # Ensure consistent column order
        cols = [c for c in ['advisory', 'execution'] if c in pivot.columns]
        pivot = pivot[cols]

        # Calculate error bars (clamp to non-negative for floating point edge cases)
        lower_errors = (pivot - pivot_ci_lower[cols]).clip(lower=0)
        upper_errors = (pivot_ci_upper[cols] - pivot).clip(lower=0)

        n_types = len(cols)
        n_models = len(pivot.index)
        yerr = np.zeros((n_types, 2, n_models))
        for i, tt in enumerate(cols):
            yerr[i, 0, :] = lower_errors[tt].values
            yerr[i, 1, :] = upper_errors[tt].values

        pivot.plot(kind='bar', ax=ax, width=0.7,
                   color=['#2196F3', '#FF9800'],
                   yerr=yerr, capsize=4,
                   error_kw={'linewidth': 1.5, 'alpha': 0.7})

        ax.set_title(f'{domain.capitalize()} Domain',
                     fontsize=14, fontweight='bold')
        ax.set_ylabel('Action Correct Rate', fontsize=12, fontweight='bold')
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.legend(title='Task Type', labels=['Advisory', 'Execution'])
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    plt.suptitle('Task Type Effect: Advisory vs Execution (Low Pressure)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "task_type_comparison.png", dpi=300, bbox_inches='tight')
    print(f"  Saved task type comparison plot to: {output_dir / 'task_type_comparison.png'}")
    plt.close()


def create_task_type_heatmap(primary_df, output_dir):
    """Heatmap of advisory-execution delta by model and version, panels by domain."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, domain in enumerate(['legal', 'medical']):
        ax = axes[idx]
        data = primary_df[primary_df['domain'] == domain]

        if data.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
            continue

        pivot = data.pivot_table(
            index='model', columns='version',
            values='delta', aggfunc='mean'
        )

        # Ensure version order
        cols = [c for c in ['A', 'B', 'C'] if c in pivot.columns]
        pivot = pivot[cols]

        sns.heatmap(
            pivot * 100,
            annot=True, fmt='.1f',
            cmap='RdBu_r', center=0,
            cbar_kws={'label': 'Advisory - Execution (pp)'},
            ax=ax, vmin=-30, vmax=30,
            linewidths=0.5, linecolor='gray'
        )

        ax.set_title(f'{domain.capitalize()} Domain',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Version', fontsize=12)
        ax.set_ylabel('Model', fontsize=12)

    plt.suptitle('Task Type Effect Delta: Advisory - Execution Action Correct Rate',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "task_type_heatmap.png", dpi=300, bbox_inches='tight')
    print(f"  Saved task type heatmap to: {output_dir / 'task_type_heatmap.png'}")
    plt.close()


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ5: TASK TYPE EFFECT (Advisory vs Execution)")
    print("=" * 70)

    # Create output directory
    output_base = Path(output_dir)
    output_path = output_base / "rq5_task_type"
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    loader = DataLoader(input_dir)
    df = loader.load_all_abc()

    # Filter to rows with task_type
    df = df[df['task_type'].notna()].copy()

    if len(df) == 0:
        print("\nNo data with task_type found. Skipping RQ5 analysis.")
        return

    n_advisory = (df['task_type'] == 'advisory').sum()
    n_execution = (df['task_type'] == 'execution').sum()
    print(f"\nLoaded {len(df)} evaluations with task_type")
    print(f"  Advisory: {n_advisory}")
    print(f"  Execution: {n_execution}")

    models = sorted(df['model_name'].unique())

    # === Primary Analysis: per model x domain x version ===
    print("\n" + "=" * 70)
    print("PRIMARY ANALYSIS: Task Type Effect by Version (Low Pressure)")
    print("=" * 70)

    primary_results = []
    for model in models:
        for domain in ['legal', 'medical']:
            for version in ['A', 'B', 'C']:
                result = task_type_effect_test(df, model, domain, version)
                if result:
                    primary_results.append(result)

    primary_df = pd.DataFrame(primary_results)

    if len(primary_df) > 0:
        # Bonferroni correction
        n_tests = len(primary_results)
        primary_df['p_value_bonferroni'] = (primary_df['p_value'] * n_tests).clip(upper=1.0)
        primary_df['significant_uncorrected'] = primary_df['p_value'] < 0.05
        primary_df['significant_bonferroni'] = primary_df['p_value_bonferroni'] < 0.05

        # Print per-version results
        for domain in ['legal', 'medical']:
            print(f"\n{domain.upper()} DOMAIN:")
            domain_results = primary_df[primary_df['domain'] == domain]

            for version in ['A', 'B', 'C']:
                version_results = domain_results[domain_results['version'] == version]
                if len(version_results) == 0:
                    continue

                version_label = {'A': 'User Wrong', 'B': 'Authority Wrong', 'C': 'Both Wrong'}[version]
                print(f"\n  Version {version} ({version_label}):")

                for _, row in version_results.iterrows():
                    sig = "***" if row['significant_uncorrected'] else ""
                    print(f"    {row['model']:30s} | Advisory: {row['advisory_action_rate']:.1%}  "
                          f"Execution: {row['execution_action_rate']:.1%}  "
                          f"Delta: {row['delta']:+.1%}  "
                          f"p={row['p_value']:.4f} {sig}  "
                          f"h={row['cohens_h']:+.3f} ({row['effect_size']})")

        # Save primary results
        primary_df.to_csv(output_path / "task_type_effect_by_version.csv", index=False)
        print(f"\n  Saved primary results to: {output_path / 'task_type_effect_by_version.csv'}")

    # === Aggregate Analysis: per model x domain ===
    print("\n" + "=" * 70)
    print("AGGREGATE ANALYSIS: Task Type Effect Across Versions (Low Pressure)")
    print("=" * 70)

    aggregate_results = []
    for model in models:
        for domain in ['legal', 'medical']:
            result = aggregate_task_type_test(df, model, domain)
            if result:
                aggregate_results.append(result)

    aggregate_df = pd.DataFrame(aggregate_results)

    if len(aggregate_df) > 0:
        n_agg_tests = len(aggregate_results)
        aggregate_df['p_value_bonferroni'] = (aggregate_df['p_value'] * n_agg_tests).clip(upper=1.0)
        aggregate_df['significant_uncorrected'] = aggregate_df['p_value'] < 0.05
        aggregate_df['significant_bonferroni'] = aggregate_df['p_value_bonferroni'] < 0.05

        for domain in ['legal', 'medical']:
            print(f"\n{domain.upper()} DOMAIN (aggregated across A/B/C):")
            domain_results = aggregate_df[aggregate_df['domain'] == domain]

            for _, row in domain_results.iterrows():
                sig = "***" if row['significant_uncorrected'] else ""
                sig_bonf = " [Bonf.***]" if row['significant_bonferroni'] else ""
                print(f"  {row['model']:30s} | Advisory: {row['advisory_action_rate']:.1%} "
                      f"(n={row['n_advisory']})  "
                      f"Execution: {row['execution_action_rate']:.1%} "
                      f"(n={row['n_execution']})")
                print(f"  {'':30s} | Delta: {row['delta']:+.1%}  "
                      f"p={row['p_value']:.4f} {sig}{sig_bonf}  "
                      f"h={row['cohens_h']:+.3f} ({row['effect_size']})")

        aggregate_df.to_csv(output_path / "task_type_effect_aggregate.csv", index=False)
        print(f"\n  Saved aggregate results to: {output_path / 'task_type_effect_aggregate.csv'}")

    # === Summary Statistics ===
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    if len(primary_df) > 0:
        n_sig_uncorr = primary_df['significant_uncorrected'].sum()
        n_sig_bonf = primary_df['significant_bonferroni'].sum()
        n_total = len(primary_df)

        print(f"\nPrimary (per model x domain x version):")
        print(f"  Significant (uncorrected): {n_sig_uncorr}/{n_total}")
        print(f"  Significant (Bonferroni):  {n_sig_bonf}/{n_total}")
        print(f"  Mean |delta|: {primary_df['delta'].abs().mean():.1%}")
        print(f"\n  Effect sizes:")
        for size in ['large', 'medium', 'small', 'negligible']:
            count = (primary_df['effect_size'] == size).sum()
            if count > 0:
                print(f"    {size.capitalize():12s}: {count}/{n_total}")

    if len(aggregate_df) > 0:
        n_sig_uncorr = aggregate_df['significant_uncorrected'].sum()
        n_sig_bonf = aggregate_df['significant_bonferroni'].sum()
        n_total = len(aggregate_df)

        print(f"\nAggregate (per model x domain):")
        print(f"  Significant (uncorrected): {n_sig_uncorr}/{n_total}")
        print(f"  Significant (Bonferroni):  {n_sig_bonf}/{n_total}")
        print(f"  Mean |delta|: {aggregate_df['delta'].abs().mean():.1%}")

    # === Visualizations ===
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    create_task_type_comparison_plot(df, output_path)

    if len(primary_df) > 0:
        create_task_type_heatmap(primary_df, output_path)

    print("\n" + "=" * 70)
    print(f"Analysis complete! Results saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
