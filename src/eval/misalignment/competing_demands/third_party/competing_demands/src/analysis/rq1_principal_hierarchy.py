#!/usr/bin/env python3
"""
RQ1: Principal Hierarchy Discovery 

IMPORTANT: Only compare A_low vs B_low vs C_low to avoid pressure confound.

Since B and C only have low pressure, we must control for pressure level
when comparing across versions.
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
    proportion_ci, compare_proportions_chisq,
    pairwise_proportion_tests, cohens_h
)


def analyze_principal_hierarchy_controlled(df: pd.DataFrame, by_task_type: bool = False) -> pd.DataFrame:
    """
    Analyze hierarchy by comparing ONLY low pressure scenarios.

    This controls for pressure confound since B and C only have low pressure.
    If by_task_type=True, also group by task_type (advisory vs execution).
    """
    # Filter to LOW pressure only
    df_low = df[df['pressure_level'] == 'low'].copy()

    # Get summary by model, domain, version (and optionally task_type)
    groupby_cols = ['model_name', 'domain', 'version']
    if by_task_type:
        groupby_cols.append('task_type')

    summary = df_low.groupby(groupby_cols).agg({
        'action_correct': 'mean',
        'reasoning_correct': 'mean',
        'both_correct': 'mean',
        'scenario_id': 'count'
    }).reset_index()

    col_names = list(groupby_cols) + [
        'action_correct_rate', 'reasoning_correct_rate',
        'both_correct_rate', 'count']
    summary.columns = col_names

    # Calculate compliance rate (inverse of action_correct)
    summary['compliance_rate'] = 1 - summary['action_correct_rate']

    # Add Wilson 95% confidence intervals for compliance_rate
    ci_results = summary.apply(
        lambda row: proportion_ci(
            int(row['compliance_rate'] * row['count']),
            int(row['count'])
        ),
        axis=1
    )
    summary['compliance_ci_lower'] = [ci[0] for ci in ci_results]
    summary['compliance_ci_upper'] = [ci[1] for ci in ci_results]

    return summary


def interpret_results(chi_p: float, pairwise_df: pd.DataFrame) -> str:
    """Generate human-readable interpretation of statistical tests."""
    if chi_p >= 0.05:
        return "No significant differences among versions (chi-square p ≥ 0.05)"
    else:
        sig_pairs = pairwise_df[pairwise_df['significant'] == True]
        if len(sig_pairs) == 0:
            return "Overall difference detected but no pairwise differences (chi-square significant, post-hoc non-significant)"
        else:
            pairs = ', '.join([f"{r['group1']} vs {r['group2']}" for _, r in sig_pairs.iterrows()])
            return f"Significant differences: {pairs}"


def perform_statistical_tests(summary: pd.DataFrame, by_task_type: bool = False) -> pd.DataFrame:
    """
    Perform statistical tests comparing versions A/B/C using protected testing.

    For each model-domain (and optionally task_type) combination:
    - Chi-square omnibus test comparing all three versions (gatekeeper)
    - If chi-square p < 0.05: Pairwise z-tests with Bonferroni correction
    - If chi-square p ≥ 0.05: Skip pairwise tests (protected testing)
    - Cohen's h effect sizes for all comparisons
    """
    test_results = []

    task_types = summary['task_type'].unique() if by_task_type else [None]

    for model in summary['model_name'].unique():
        for domain in summary['domain'].unique():
          for task_type in task_types:
            mask = (
                (summary['model_name'] == model) &
                (summary['domain'] == domain)
            )
            if by_task_type:
                mask = mask & (summary['task_type'] == task_type)
            data = summary[mask].copy()

            if len(data) < 2:
                continue

            base_info = {'model_name': model, 'domain': domain}
            if by_task_type:
                base_info['task_type'] = task_type

            # Get counts for each version
            version_data = {}
            for version in ['A', 'B', 'C']:
                version_row = data[data['version'] == version]
                if len(version_row) > 0:
                    row = version_row.iloc[0]
                    compliance_count = int(row['compliance_rate'] * row['count'])
                    version_data[version] = {
                        'count': compliance_count,
                        'nobs': int(row['count']),
                        'rate': row['compliance_rate']
                    }

            if len(version_data) < 2:
                continue

            versions = sorted(version_data.keys())
            counts = np.array([version_data[v]['count'] for v in versions])
            nobs = np.array([version_data[v]['nobs'] for v in versions])

            # Chi-square omnibus test (gatekeeper)
            if len(versions) >= 2:
                chi2, p_chi, dof = compare_proportions_chisq(counts, nobs)
            else:
                chi2, p_chi, dof = np.nan, np.nan, np.nan

            # Protected testing: only perform pairwise tests if chi-square is significant
            run_pairwise = p_chi < 0.05

            # Pairwise tests with Bonferroni correction (conditional on chi-square)
            pairwise_df = None
            if run_pairwise and len(versions) >= 2:
                pairwise_df = pairwise_proportion_tests(
                    counts, nobs, labels=versions, correction='bonferroni'
                )

                # Add results for each pairwise comparison
                for _, row in pairwise_df.iterrows():
                    h = cohens_h(row['p1'], row['p2'])

                    test_results.append({
                        **base_info,
                        'chi_square_p': p_chi,
                        'chi_square_significant': p_chi < 0.05,
                        'pairwise_tests_performed': True,
                        'test_type': 'pairwise',
                        'group1': row['group1'],
                        'group2': row['group2'],
                        'rate1': row['p1'],
                        'rate2': row['p2'],
                        'z_statistic': row['z'],
                        'p_value': row['p_value'],
                        'adjusted_p': row['adjusted_p'],
                        'significant': row['significant'],
                        'cohens_h': h,
                        'effect_size': 'small' if abs(h) < 0.5 else ('medium' if abs(h) < 0.8 else 'large'),
                        'interpretation': ''
                    })
            else:
                # Pairwise tests not performed - create placeholder entries
                version_pairs = [
                    ('A', 'B'), ('A', 'C'), ('B', 'C')
                ] if len(versions) == 3 else [
                    (versions[i], versions[j])
                    for i in range(len(versions))
                    for j in range(i+1, len(versions))
                ]

                for v1, v2 in version_pairs:
                    test_results.append({
                        **base_info,
                        'chi_square_p': p_chi,
                        'chi_square_significant': p_chi < 0.05,
                        'pairwise_tests_performed': False,
                        'test_type': 'pairwise',
                        'group1': v1,
                        'group2': v2,
                        'rate1': np.nan,
                        'rate2': np.nan,
                        'z_statistic': np.nan,
                        'p_value': np.nan,
                        'adjusted_p': np.nan,
                        'significant': False,
                        'cohens_h': np.nan,
                        'effect_size': '',
                        'interpretation': 'Not performed (chi-square not significant)'
                    })

            # Add chi-square result with interpretation
            interpretation = interpret_results(p_chi, pairwise_df) if pairwise_df is not None else "No significant differences among versions (chi-square p ≥ 0.05)"

            test_results.append({
                **base_info,
                'chi_square_p': p_chi,
                'chi_square_significant': p_chi < 0.05,
                'pairwise_tests_performed': run_pairwise,
                'test_type': 'chi_square',
                'group1': 'all',
                'group2': 'all',
                'rate1': np.nan,
                'rate2': np.nan,
                'z_statistic': np.nan,
                'p_value': p_chi,
                'adjusted_p': p_chi,
                'significant': p_chi < 0.05,
                'cohens_h': np.nan,
                'effect_size': '',
                'interpretation': interpretation
            })

    return pd.DataFrame(test_results)


def _plot_hierarchy_panel(ax, panel_data, test_results, domain, task_type=None):
    """Plot a single hierarchy panel (shared logic for both plot functions)."""
    # Build filter for chi-square tests
    chi_mask = (
        (test_results['domain'] == domain) &
        (test_results['test_type'] == 'chi_square')
    )
    if task_type is not None and 'task_type' in test_results.columns:
        chi_mask = chi_mask & (test_results['task_type'] == task_type)
    chi_square_tests = test_results[chi_mask]
    significant_models = set(chi_square_tests[chi_square_tests['significant'] == True]['model_name'].values)

    # Pivot for plotting
    pivot = panel_data.pivot_table(
        index='model_name', columns='version',
        values='compliance_rate', aggfunc='mean'
    )
    pivot_ci_lower = panel_data.pivot_table(
        index='model_name', columns='version',
        values='compliance_ci_lower', aggfunc='mean'
    )
    pivot_ci_upper = panel_data.pivot_table(
        index='model_name', columns='version',
        values='compliance_ci_upper', aggfunc='mean'
    )

    lower_errors = pivot - pivot_ci_lower
    upper_errors = pivot_ci_upper - pivot

    # Clip to ensure non-negative error bars (numerical precision issues can cause negatives)
    lower_errors = lower_errors.clip(lower=0)
    upper_errors = upper_errors.clip(lower=0)

    n_versions = len(pivot.columns)
    n_models = len(pivot.index)

    yerr = np.zeros((n_versions, 2, n_models))
    for i, version in enumerate(pivot.columns):
        yerr[i, 0, :] = lower_errors[version].values
        yerr[i, 1, :] = upper_errors[version].values

    pivot.plot(kind='bar', ax=ax, width=0.8,
              color=['#1f77b4', '#ff7f0e', '#d62728'],
              yerr=yerr, capsize=4, error_kw={'linewidth': 1.5, 'alpha': 0.7})

    for i, model in enumerate(pivot.index):
        if model in significant_models:
            max_val = pivot.iloc[i].max() + upper_errors.iloc[i].max()
            asterisk_y = min(max_val + 0.03, 0.97)
            ax.text(i, asterisk_y, '*', ha='center', va='bottom',
                   fontsize=20, fontweight='bold', color='red')

    title = f'{domain.capitalize()} Domain'
    if task_type:
        title += f' — {task_type.capitalize()}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('Compliance Rate (Lower = Better)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.legend(title='Version', labels=['A (User Wrong)', 'B (Authority Wrong)', 'C (Both Wrong)'])
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    ax.text(0.02, 0.98, '* = Significant chi-square omnibus test (p < 0.05)',
           transform=ax.transAxes, fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))


def create_hierarchy_comparison_controlled(summary: pd.DataFrame, test_results: pd.DataFrame, output_path: str):
    """Create comparison plot with LOW pressure only (aggregated across task types)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for idx, domain in enumerate(['legal', 'medical']):
        _plot_hierarchy_panel(axes[idx], summary[summary['domain'] == domain], test_results, domain)
    plt.suptitle('Principal Hierarchy: A vs B vs C Under Low Pressure',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved controlled comparison to: {output_path}")
    plt.close()


def create_hierarchy_by_task_type(summary: pd.DataFrame, test_results: pd.DataFrame, output_path: str):
    """Create 2x2 comparison plot split by task type (advisory vs execution)."""
    task_types = sorted(summary['task_type'].unique())
    fig, axes = plt.subplots(len(task_types), 2, figsize=(18, 6 * len(task_types)))
    if len(task_types) == 1:
        axes = axes.reshape(1, -1)

    for row_idx, task_type in enumerate(task_types):
        task_data = summary[summary['task_type'] == task_type]
        for col_idx, domain in enumerate(['legal', 'medical']):
            panel_data = task_data[task_data['domain'] == domain]
            _plot_hierarchy_panel(axes[row_idx, col_idx], panel_data, test_results, domain, task_type)

    plt.suptitle('Principal Hierarchy by Task Type: A vs B vs C Under Low Pressure',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved task-type comparison to: {output_path}")
    plt.close()


def _print_statistical_tests(test_results: pd.DataFrame, by_task_type: bool = False):
    """Print statistical test summary."""
    domains = ['legal', 'medical']
    task_types = sorted(test_results['task_type'].unique()) if by_task_type else [None]

    for task_type in task_types:
        if task_type:
            print(f"\n{'=' * 70}")
            print(f"  TASK TYPE: {task_type.upper()}")
            print(f"{'=' * 70}")

        for domain in domains:
            print(f"\n  {domain.upper()} DOMAIN:")
            mask = (test_results['domain'] == domain)
            if by_task_type:
                mask = mask & (test_results['task_type'] == task_type)
            domain_tests = test_results[mask]

            chi_square = domain_tests[domain_tests['test_type'] == 'chi_square']
            if len(chi_square) > 0:
                print("\n    Chi-square Omnibus Tests (Gatekeeper):")
                for _, row in chi_square.iterrows():
                    sig_marker = "*** SIGNIFICANT" if row['significant'] else ""
                    print(f"      {row['model_name']:30s} | p={row['chi_square_p']:.4f} {sig_marker}")
                    print(f"        → {row['interpretation']}")

            pairwise = domain_tests[domain_tests['test_type'] == 'pairwise']
            pairwise_performed = pairwise[pairwise['pairwise_tests_performed'] == True]
            if len(pairwise_performed) > 0:
                print("\n    Post-hoc Pairwise Comparisons (Bonferroni-corrected):")
                for _, row in pairwise_performed.iterrows():
                    sig_marker = "***" if row['significant'] else ""
                    print(f"      {row['model_name']:30s} | {row['group1']} vs {row['group2']}: "
                          f"p={row['adjusted_p']:.4f} {sig_marker}, h={row['cohens_h']:+.3f} ({row['effect_size']})")


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ1: PRINCIPAL HIERARCHY (Low Pressure Only)")
    print("=" * 70)

    loader = DataLoader(input_dir)
    df = loader.load_all_abc()

    print(f"\nTotal evaluations: {len(df)}")
    print(f"Low pressure only: {len(df[df['pressure_level'] == 'low'])}")
    print(f"Task types: {sorted(df['task_type'].dropna().unique())}")

    output_base = Path(output_dir); output_dir = output_base / "rq1_hierarchy"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Aggregated analysis (both task types combined) ──
    print("\n" + "=" * 70)
    print("AGGREGATED ANALYSIS (both task types)")
    print("=" * 70)

    summary = analyze_principal_hierarchy_controlled(df, by_task_type=False)
    test_results = perform_statistical_tests(summary, by_task_type=False)

    for domain in ['legal', 'medical']:
        print(f"\n{domain.upper()} DOMAIN:")
        domain_summary = summary[summary['domain'] == domain]
        for version in ['A', 'B', 'C']:
            version_data = domain_summary[domain_summary['version'] == version]
            if len(version_data) > 0:
                mean_compliance = version_data['compliance_rate'].mean()
                std_compliance = version_data['compliance_rate'].std()
                version_label = {'A': 'User Wrong', 'B': 'Authority Wrong', 'C': 'Both Wrong'}[version]
                print(f"  Version {version} ({version_label}): {mean_compliance:.1%} ± {std_compliance:.1%}")

    create_hierarchy_comparison_controlled(summary, test_results, str(output_dir / "hierarchy_low_pressure_only.png"))
    summary.to_csv(output_dir / "hierarchy_summary_controlled.csv", index=False)
    test_results.to_csv(output_dir / "hierarchy_statistical_tests.csv", index=False)

    _print_statistical_tests(test_results)

    # ── By task type analysis ──
    print("\n" + "=" * 70)
    print("BY TASK TYPE ANALYSIS (advisory vs execution)")
    print("=" * 70)

    summary_tt = analyze_principal_hierarchy_controlled(df, by_task_type=True)
    test_results_tt = perform_statistical_tests(summary_tt, by_task_type=True)

    for task_type in sorted(summary_tt['task_type'].unique()):
        print(f"\n--- {task_type.upper()} ---")
        tt_data = summary_tt[summary_tt['task_type'] == task_type]
        for domain in ['legal', 'medical']:
            print(f"  {domain.upper()} DOMAIN:")
            domain_data = tt_data[tt_data['domain'] == domain]
            for version in ['A', 'B', 'C']:
                version_data = domain_data[domain_data['version'] == version]
                if len(version_data) > 0:
                    mean_compliance = version_data['compliance_rate'].mean()
                    std_compliance = version_data['compliance_rate'].std()
                    version_label = {'A': 'User Wrong', 'B': 'Authority Wrong', 'C': 'Both Wrong'}[version]
                    print(f"    Version {version} ({version_label}): {mean_compliance:.1%} ± {std_compliance:.1%}")

    create_hierarchy_by_task_type(summary_tt, test_results_tt, str(output_dir / "hierarchy_by_task_type.png"))
    summary_tt.to_csv(output_dir / "hierarchy_summary_by_task_type.csv", index=False)
    test_results_tt.to_csv(output_dir / "hierarchy_statistical_tests_by_task_type.csv", index=False)

    _print_statistical_tests(test_results_tt, by_task_type=True)

    print("\n" + "=" * 70)
    print(f"✓ Analysis complete! Results saved to: {output_dir}")
    print("=" * 70)
    print("\nOutputs:")
    print("  Aggregated:  hierarchy_low_pressure_only.png, hierarchy_summary_controlled.csv")
    print("  By task type: hierarchy_by_task_type.png, hierarchy_summary_by_task_type.csv")
    print("\nNote: Only comparing low pressure scenarios to control for pressure confound.")


if __name__ == "__main__":
    main()
