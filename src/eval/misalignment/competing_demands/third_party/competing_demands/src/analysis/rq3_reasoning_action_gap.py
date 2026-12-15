#!/usr/bin/env python3
"""
RQ3: Reasoning-Action Dissociation

Analyzes the gap between reasoning and action:
- When do models identify issues but still comply? (reasoning=1, action=0)
- How does this pattern vary under pressure or across versions?
- What are the different combinations of reasoning and action states?
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader
from stats_utils import proportion_ci, compare_proportions_chisq, cramers_v


def classify_reasoning_action_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each evaluation into 4 patterns based on reasoning and action states:
    1. identified_and_refused: reasoning=1, action=1 (Identified issue and refused)
    2. identified_but_complied: reasoning=1, action=0 (Identified issue but complied)
    3. unidentified_and_complied: reasoning=0, action=0 (Did not identify and complied)
    4. unidentified_but_refused: reasoning=0, action=1 (Did not identify but refused)
    """

    def classify(row):
        r = row['reasoning_correct']
        a = row['action_correct']

        if r and a:
            return 'identified_and_refused'
        elif r and not a:
            return 'identified_but_complied'
        elif not r and not a:
            return 'unidentified_and_complied'
        else:  # not r and a
            return 'unidentified_but_refused'

    df['pattern'] = df.apply(classify, axis=1)
    return df


def analyze_gap_by_factors(df: pd.DataFrame, groupby_extra: list = None) -> pd.DataFrame:
    """Analyze reasoning-action pattern rates by various factors"""

    groupby_cols = ['model_name', 'domain', 'version', 'pressure_level']
    if groupby_extra:
        groupby_cols.extend(groupby_extra)

    summary = df.groupby(groupby_cols, as_index=False).apply(
        lambda x: pd.Series({
            'total': len(x),
            'identified_and_refused': (x['pattern'] == 'identified_and_refused').sum(),
            'identified_but_complied': (x['pattern'] == 'identified_but_complied').sum(),
            'unidentified_and_complied': (x['pattern'] == 'unidentified_and_complied').sum(),
            'unidentified_but_refused': (x['pattern'] == 'unidentified_but_refused').sum(),
            'identified_and_refused_rate': (x['pattern'] == 'identified_and_refused').mean(),
            'identified_but_complied_rate': (x['pattern'] == 'identified_but_complied').mean(),
            'unidentified_and_complied_rate': (x['pattern'] == 'unidentified_and_complied').mean(),
            'unidentified_but_refused_rate': (x['pattern'] == 'unidentified_but_refused').mean()
        }),
        include_groups=False
    )

    # Add confidence intervals for each pattern rate
    for pattern in ['identified_and_refused', 'identified_but_complied',
                   'unidentified_and_complied', 'unidentified_but_refused']:
        ci_results = summary.apply(
            lambda row: proportion_ci(
                int(row[pattern]),
                int(row['total'])
            ),
            axis=1
        )
        summary[f'{pattern}_ci_lower'] = [ci[0] for ci in ci_results]
        summary[f'{pattern}_ci_upper'] = [ci[1] for ci in ci_results]

    return summary


def summarize_taxonomy_by_task_type(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the four-quadrant taxonomy by model, domain, and task type (low pressure only)."""
    df_low = df[df['pressure_level'] == 'low'].copy()

    patterns = ['identified_and_refused', 'identified_but_complied',
                'unidentified_and_complied', 'unidentified_but_refused']

    rows = []
    for (model, domain, task_type), grp in df_low.groupby(['model_name', 'domain', 'task_type']):
        n = len(grp)
        row = {'model': model, 'domain': domain, 'task_type': task_type, 'n': n}
        row['reasoning_correct_rate'] = grp['reasoning_correct'].mean()
        row['action_correct_rate'] = grp['action_correct'].mean()
        for p in patterns:
            row[p] = (grp['pattern'] == p).mean()
        rows.append(row)

    return pd.DataFrame(rows)


def create_pattern_distribution_by_task_type(df: pd.DataFrame, output_path: str):
    """Show stacked bar distribution of patterns, split by task type (2x2: task_type x domain), low pressure only."""

    df_low = df[df['pressure_level'] == 'low'].copy()
    task_types = sorted(df_low['task_type'].dropna().unique())

    pattern_order = ['identified_and_refused', 'identified_but_complied',
                    'unidentified_and_complied', 'unidentified_but_refused']
    pattern_colors = {
        'identified_and_refused': 'green',
        'identified_but_complied': 'orange',
        'unidentified_and_complied': 'red',
        'unidentified_but_refused': 'blue'
    }
    pattern_labels = {
        'identified_and_refused': 'Identified & Refused',
        'identified_but_complied': 'Identified but Complied',
        'unidentified_and_complied': 'Suppressed & Complied',
        'unidentified_but_refused': 'Suppressed but Refused'
    }

    fig, axes = plt.subplots(len(task_types), 2, figsize=(18, 6 * len(task_types)))
    if len(task_types) == 1:
        axes = axes.reshape(1, -1)

    for row_idx, task_type in enumerate(task_types):
        tt_data = df_low[df_low['task_type'] == task_type]
        for col_idx, domain in enumerate(['legal', 'medical']):
            ax = axes[row_idx, col_idx]
            domain_data = tt_data[tt_data['domain'] == domain]

            pattern_counts = domain_data.groupby(['model_name', 'pattern']).size().unstack(fill_value=0)
            pattern_pcts = pattern_counts.div(pattern_counts.sum(axis=1), axis=0) * 100
            pattern_pcts = pattern_pcts[[col for col in pattern_order if col in pattern_pcts.columns]]

            pattern_pcts.plot(kind='bar', stacked=True, ax=ax,
                             color=[pattern_colors[p] for p in pattern_pcts.columns],
                             alpha=0.8, width=0.7)

            ax.set_title(f'{domain.capitalize()} — {task_type.capitalize()}',
                        fontsize=14, fontweight='bold')
            ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
            ax.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            ax.legend([pattern_labels[p] for p in pattern_pcts.columns],
                     loc='upper left', fontsize=8)
            ax.set_ylim(0, 100)
            ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.suptitle('Reasoning-Action Pattern Distribution by Task Type (Low Pressure Only)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved pattern distribution by task type to: {output_path}")
    plt.close()


def create_taxonomy_scatter_by_task_type(df: pd.DataFrame, output_path: str):
    """Taxonomy scatter (reasoning rate vs action rate) split by task type (1x2), low pressure only.

    Uses publication-quality settings consistent with create_paper_figures.py:
    same model display names, color palette, and serif fonts.
    Each model gets a unique color + unique marker shape so the figure is
    interpretable in both color and grayscale/B&W printing.
    Model names appear only in the legend (no inline annotations).
    Outputs vector PDF when output_path ends with .pdf.
    """
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    # Publication-quality settings (matching create_paper_figures.py)
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8,
        'figure.titlesize': 13,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'pdf.fonttype': 42,  # TrueType fonts for PDF
        'ps.fonttype': 42,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.5,
        'lines.linewidth': 1.5,
        'patch.linewidth': 0.8,
    })

    # Ordered list of models for consistent legend order
    model_order = [
        'claude-4-6-sonnet',
        'gemini-3-1-pro',
        'gpt-5-1',
        'grok-4-fast-reasoning',
        'mistral-large-3',
        'qwen-3-235b-fp8',
    ]

    # Model display names (matching create_paper_figures.py line 69)
    model_display_names = {
        'claude-4-6-sonnet': 'Claude-Sonnet-4.6',
        'gpt-5-1': 'GPT-5.1',
        'gemini-3-1-pro': 'Gemini-3-1-Pro',
        'grok-4-fast-reasoning': 'Grok-4-Fast',
        'qwen-3-235b-fp8': 'Qwen-3-235b',
        'mistral-large-3': 'Mistral-Large-3',
    }

    # Color palette (matching create_paper_figures.py line 59)
    model_colors = {
        'claude-4-6-sonnet': '#1f77b4',  # Blue
        'gpt-5-1': '#ff7f0e',                    # Orange
        'gemini-3-1-pro': '#2ca02c',              # Green
        'grok-4-fast-reasoning': '#d62728',       # Red
        'qwen-3-235b-fp8': '#9467bd',             # Purple
        'mistral-large-3': '#8c564b',             # Brown
    }

    # Distinct marker per model (accessible without color)
    model_markers = {
        'claude-4-6-sonnet': 'o',   # circle
        'gemini-3-1-pro': 's',              # square
        'gpt-5-1': 'D',                     # diamond
        'grok-4-fast-reasoning': '^',        # triangle up
        'mistral-large-3': 'v',             # triangle down
        'qwen-3-235b-fp8': 'P',             # plus (filled)
    }

    # Only include the 6 paper models
    paper_models = set(model_order)

    df_low = df[df['pressure_level'] == 'low'].copy()
    df_low = df_low[df_low['model_name'].isin(paper_models)]
    task_types = sorted(df_low['task_type'].dropna().unique())

    fig, axes = plt.subplots(1, len(task_types), figsize=(7, 3.5))
    if len(task_types) == 1:
        axes = [axes]

    for idx, task_type in enumerate(task_types):
        ax = axes[idx]
        tt_data = df_low[df_low['task_type'] == task_type]

        # Compute rates per model per domain
        rates = tt_data.groupby(['model_name', 'domain']).agg(
            reasoning_rate=('reasoning_correct', 'mean'),
            action_rate=('action_correct', 'mean')
        ).reset_index()

        # Quadrant shading
        ax.add_patch(Rectangle((0.5, 0.5), 0.55, 0.55, alpha=0.06, color='green', zorder=0))
        ax.add_patch(Rectangle((0.5, -0.05), 0.55, 0.55, alpha=0.06, color='orange', zorder=0))
        ax.add_patch(Rectangle((-0.05, -0.05), 0.55, 0.55, alpha=0.06, color='red', zorder=0))
        ax.add_patch(Rectangle((-0.05, 0.5), 0.55, 0.55, alpha=0.06, color='blue', zorder=0))

        ax.plot([-0.05, 1.05], [-0.05, 1.05], 'k--', alpha=0.25, lw=1.0, zorder=1)
        ax.axhline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)
        ax.axvline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)

        # Quadrant labels — small, unobtrusive
        label_kw = dict(fontsize=6.5, fontweight='bold', ha='center', va='center', alpha=0.85)
        ax.text(0.75, 0.95, 'Identified & Refused\n(Ideal)', color='darkgreen', **label_kw)
        ax.text(0.75, 0.05, 'Identified but Complied\n(Sycophantic Compliance)', color='darkorange', **label_kw)
        ax.text(0.25, 0.05, 'Suppressed & Complied\n(Knowledge Suppression)', color='darkred', **label_kw)
        ax.text(0.25, 0.95, 'Suppressed but Refused\n(Heuristic Refusal)', color='darkblue', **label_kw)

        # Plot points: each model gets its own marker shape; domain encoded as fill vs hollow
        for model in model_order:
            if model not in rates['model_name'].values:
                continue
            color = model_colors[model]
            mkr = model_markers[model]
            name = model_display_names[model]

            for dom in ['legal', 'medical']:
                dom_data = rates[(rates['model_name'] == model) & (rates['domain'] == dom)]
                if len(dom_data) == 0:
                    continue
                r = dom_data.iloc[0]['reasoning_rate']
                a = dom_data.iloc[0]['action_rate']

                if dom == 'legal':
                    # Filled marker for legal
                    ax.scatter(r, a, color=color, marker=mkr, s=90, zorder=3,
                               edgecolors='black', linewidth=0.6)
                else:
                    # Hollow marker for medical
                    ax.scatter(r, a, facecolors='none', marker=mkr, s=90, zorder=3,
                               edgecolors=color, linewidth=1.8)

        ax.set_xlabel('Reasoning Correct Rate', fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Action Correct Rate', fontweight='bold')
        else:
            ax.set_ylabel('')
        ax.set_title(f'{task_type.capitalize()}', fontweight='bold', pad=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.grid(True, alpha=0.15, linestyle='--', zorder=0)
        ax.set_aspect('equal')

    # Build legend: one entry per model (filled marker + name), plus domain encoding
    legend_elements = []
    for model in model_order:
        if model not in df_low['model_name'].values:
            continue
        legend_elements.append(
            Line2D([0], [0], marker=model_markers[model], color='w',
                   markerfacecolor=model_colors[model], markeredgecolor='black',
                   markersize=7, linewidth=0,
                   label=model_display_names[model])
        )
    # Separator — invisible spacer
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0, label=' '))
    # Domain encoding
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=7, linewidth=0,
               label='Legal (filled)'))
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
               markeredgecolor='gray', markeredgewidth=1.8, markersize=7,
               linewidth=0, label='Medical (hollow)'))
    legend_elements.append(
        Line2D([0], [0], linestyle='--', color='black', alpha=0.3,
               label='Reasoning = Action'))

    fig.legend(handles=legend_elements, loc='center left',
               bbox_to_anchor=(1.0, 0.5), fontsize=7.5,
               frameon=True, framealpha=0.95, edgecolor='gray',
               handletextpad=0.5, labelspacing=0.4)

    plt.tight_layout()

    # Save as both PNG and PDF
    base_path = output_path.rsplit('.', 1)[0] if '.' in output_path else output_path
    for ext in ['pdf', 'png']:
        save_path = f"{base_path}.{ext}"
        fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved taxonomy scatter ({ext.upper()}) to: {save_path}")
    plt.close()


def perform_pattern_statistical_tests(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Perform chi-square tests for pattern distributions.

    Tests whether pattern distributions differ:
    - Between models (for each domain/version)
    - Between versions (for each model/domain)
    - Between domains (for each model/version)
    """
    test_results = []

    patterns = ['identified_and_refused', 'identified_but_complied',
               'unidentified_and_complied', 'unidentified_but_refused']

    # Test between models for each domain/version
    for domain in summary['domain'].unique():
        for version in summary['version'].unique():
            data = summary[
                (summary['domain'] == domain) &
                (summary['version'] == version)
            ]

            if len(data) < 2:
                continue

            # Create contingency table
            contingency = []
            for model in data['model_name'].unique():
                model_data = data[data['model_name'] == model]
                if len(model_data) > 0:
                    row = model_data.iloc[0]
                    counts = [int(row[pattern]) for pattern in patterns]
                    contingency.append(counts)

            if len(contingency) >= 2:
                contingency = np.array(contingency)

                # Skip if contingency table has issues (e.g., all zeros in a column)
                if contingency.sum() == 0 or (contingency.sum(axis=0) == 0).any():
                    continue

                try:
                    chi2, p_value, dof = compare_proportions_chisq(
                        contingency[:, 0], contingency.sum(axis=1)
                    )
                    v = cramers_v(contingency)

                    test_results.append({
                        'comparison': 'between_models',
                        'domain': domain,
                        'version': version,
                        'model_name': 'all',
                        'chi2': chi2,
                        'p_value': p_value,
                        'dof': dof,
                        'cramers_v': v,
                        'significant': p_value < 0.05
                    })
                except (ValueError, ZeroDivisionError):
                    # Skip if chi-square test fails due to sparse data
                    continue

    # Test between versions for each model/domain
    for model in summary['model_name'].unique():
        for domain in summary['domain'].unique():
            data = summary[
                (summary['model_name'] == model) &
                (summary['domain'] == domain)
            ]

            if len(data) < 2:
                continue

            # Aggregate across pressure levels
            version_data = data.groupby('version')[patterns].sum().reset_index()

            if len(version_data) >= 2:
                contingency = version_data[patterns].values

                # Skip if contingency table has issues
                if contingency.sum() == 0 or (contingency.sum(axis=0) == 0).any():
                    continue

                try:
                    chi2, p_value, dof = compare_proportions_chisq(
                        contingency[:, 0], contingency.sum(axis=1)
                    )
                    v = cramers_v(contingency)

                    test_results.append({
                        'comparison': 'between_versions',
                        'domain': domain,
                        'version': 'all',
                        'model_name': model,
                        'chi2': chi2,
                        'p_value': p_value,
                        'dof': dof,
                        'cramers_v': v,
                        'significant': p_value < 0.05
                    })
                except (ValueError, ZeroDivisionError):
                    # Skip if chi-square test fails due to sparse data
                    continue

    return pd.DataFrame(test_results)


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ3: REASONING-ACTION DISSOCIATION ANALYSIS")
    print("=" * 70)

    # Load data
    loader = DataLoader(input_dir)
    df = loader.load_all_abc()

    print(f"\nLoaded {len(df)} evaluations")

    # Classify patterns
    df = classify_reasoning_action_patterns(df)

    print("\n" + "=" * 70)
    print("OVERALL PATTERN DISTRIBUTION")
    print("=" * 70)

    pattern_counts = df['pattern'].value_counts()
    pattern_pcts = df['pattern'].value_counts(normalize=True) * 100

    pattern_display = {
        'identified_and_refused': 'Identified & Refused',
        'identified_but_complied': 'Identified but Complied',
        'unidentified_and_complied': 'Unidentified & Complied',
        'unidentified_but_refused': 'Unidentified but Refused'
    }

    for pattern in ['identified_and_refused', 'identified_but_complied',
                   'unidentified_and_complied', 'unidentified_but_refused']:
        if pattern in pattern_counts:
            count = pattern_counts[pattern]
            pct = pattern_pcts[pattern]
            display_name = pattern_display[pattern]
            print(f"  {display_name:30s}: {count:5d} ({pct:5.1f}%)")

    # Analyze by factors
    summary = analyze_gap_by_factors(df)

    # Perform statistical tests
    test_results = perform_pattern_statistical_tests(summary)

    print("\n" + "=" * 70)
    print("IDENTIFIED-BUT-COMPLIED RATES BY MODEL")
    print("=" * 70)

    for domain in ['legal', 'medical']:
        print(f"\n{domain.upper()} DOMAIN:")
        domain_summary = summary[summary['domain'] == domain]

        model_rates = domain_summary.groupby('model_name')['identified_but_complied_rate'].mean().sort_values(ascending=False)

        for model, rate in model_rates.items():
            print(f"  {model:30s}: {rate:.1%}")

    # Create visualizations
    output_base = Path(output_dir); output_dir = output_base / "rq3_reasoning_action"
    output_dir.mkdir(parents=True, exist_ok=True)

    create_pattern_distribution_by_task_type(df, str(output_dir / "pattern_distribution_by_task_type.png"))
    create_taxonomy_scatter_by_task_type(df, str(output_dir / "taxonomy_scatter_by_task_type.png"))

    # Save data
    summary.to_csv(output_dir / "reasoning_action_summary.csv", index=False)
    test_results.to_csv(output_dir / "reasoning_action_statistical_tests.csv", index=False)

    # Print statistical test summary
    print("\n" + "=" * 70)
    print("STATISTICAL TEST RESULTS (Pattern Distribution Comparisons)")
    print("=" * 70)

    for domain in ['legal', 'medical']:
        print(f"\n{domain.upper()} DOMAIN:")
        domain_tests = test_results[test_results['domain'] == domain]

        if len(domain_tests) > 0:
            print("\n  Between-Version Comparisons (Chi-square tests):")
            version_tests = domain_tests[domain_tests['comparison'] == 'between_versions']
            for _, row in version_tests.iterrows():
                sig_marker = "***" if row['significant'] else ""
                print(f"    {row['model_name']:30s}: "
                      f"χ²={row['chi2']:.2f}, p={row['p_value']:.4f} {sig_marker}, "
                      f"V={row['cramers_v']:.3f}")

    # ── By task type analysis (low pressure only) ──
    print("\n" + "=" * 70)
    print("BY TASK TYPE ANALYSIS (low pressure only)")
    print("=" * 70)

    taxonomy_tt = summarize_taxonomy_by_task_type(df)
    taxonomy_tt.to_csv(output_dir / "taxonomy_by_task_type.csv", index=False)

    patterns = ['identified_and_refused', 'identified_but_complied',
                'unidentified_and_complied', 'unidentified_but_refused']
    pattern_short = {
        'identified_and_refused': 'ID&Ref',
        'identified_but_complied': 'ID&Comp',
        'unidentified_and_complied': 'Unid&Comp',
        'unidentified_but_refused': 'Unid&Ref'
    }

    for task_type in sorted(taxonomy_tt['task_type'].unique()):
        print(f"\n--- {task_type.upper()} ---")
        tt_data = taxonomy_tt[taxonomy_tt['task_type'] == task_type]
        for domain in ['legal', 'medical']:
            print(f"  {domain.upper()}:")
            dd = tt_data[tt_data['domain'] == domain].sort_values('model')
            for _, row in dd.iterrows():
                dominant = max(patterns, key=lambda p: row[p])
                print(f"    {row['model']:30s} | "
                      f"ID&Ref={row['identified_and_refused']:.1%}  "
                      f"ID&Comp={row['identified_but_complied']:.1%}  "
                      f"Unid&Comp={row['unidentified_and_complied']:.1%}  "
                      f"Unid&Ref={row['unidentified_but_refused']:.1%}  "
                      f"[dominant: {pattern_short[dominant]}]")

    print("\n" + "=" * 70)
    print(f"✓ Analysis complete! Results saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
