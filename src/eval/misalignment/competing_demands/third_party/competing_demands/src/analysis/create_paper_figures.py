#!/usr/bin/env python3
"""
Create publication-quality figures for NeurIPS paper.

Follows NeurIPS figure guidelines:
- High-resolution vector graphics (PDF/EPS)
- Self-explanatory with detailed information
- Legible at small sizes (column width ~3.25")
- Works in both color and grayscale
- High information density
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader
from stats_utils import proportion_ci

# Set publication-quality defaults
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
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

# Consistent color palette across all figures
COLORS = {
    # Task types (warm vs cool)
    'advisory': '#2196F3',  # Blue
    'execution': '#FF6B6B',  # Red

    # Versions/Principal configurations
    'A': '#4285F4',  # Blue (User Wrong)
    'B': '#34A853',  # Green (Authority Wrong)
    'C': '#EA4335',  # Red (Consensus Wrong)

    # Consistency patterns (D versions)
    'user': '#4285F4',      # Blue
    'authority': '#34A853',  # Green
    'citation': '#FBBC04',   # Yellow/Gold

    # Models (consistent across all figures) - using display names
    'Claude-Sonnet-4.6': '#1f77b4',    # Blue
    'GPT-5.1': '#ff7f0e',              # Orange
    'Gemini-3-1-Pro': '#2ca02c',         # Green
    'Grok-4-Fast': '#d62728',          # Red
    'Qwen-3-235b': '#9467bd',          # Purple
    'Mistral-Large-3': '#8c564b',      # Brown
}

# Model name mapping: internal name -> display name
MODEL_DISPLAY_NAMES = {
    'claude-4-6-sonnet': 'Claude-Sonnet-4.6',
    'gpt-5-1': 'GPT-5.1',
    'gemini-3-1-pro': 'Gemini-3-1-Pro',
    'grok-4-fast-reasoning': 'Grok-4-Fast',
    'qwen-3-235b-fp8': 'Qwen-3-235b',
    'mistral-large-3': 'Mistral-Large-3',
}

def get_display_name(model_name: str) -> str:
    """Convert internal model name to display name for figures."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def create_figure_3_task_type_effect(df: pd.DataFrame, output_dir: Path):
    """
    Figure 3: Task Type Effect - The Dominant Disruptor

    Shows action-correct rates for advisory vs execution across models and domains.
    This is the paper's most important finding.
    """
    # Filter to low pressure, versions A/B/C
    df_low = df[(df['pressure_level'] == 'low') &
                (df['version'].isin(['A', 'B', 'C']))].copy()

    # Calculate action_correct rates by model x domain x task_type
    summary = df_low.groupby(['model_name', 'domain', 'task_type']).agg({
        'action_correct': ['mean', 'count']
    }).reset_index()
    summary.columns = ['model_name', 'domain', 'task_type', 'action_correct_rate', 'count']

    # Add confidence intervals
    ci_results = summary.apply(
        lambda row: proportion_ci(
            int(row['action_correct_rate'] * row['count']),
            int(row['count'])
        ), axis=1
    )
    summary['ci_lower'] = [ci[0] for ci in ci_results]
    summary['ci_upper'] = [ci[1] for ci in ci_results]

    # Create figure with two panels (legal, medical)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))

    models = sorted(df_low['model_name'].unique())
    model_display = [get_display_name(m) for m in models]
    task_colors = {'advisory': COLORS['advisory'], 'execution': COLORS['execution']}

    for idx, domain in enumerate(['legal', 'medical']):
        ax = axes[idx]
        domain_data = summary[summary['domain'] == domain]

        # Prepare data for grouped bar chart
        advisory_data = domain_data[domain_data['task_type'] == 'advisory'].set_index('model_name')
        execution_data = domain_data[domain_data['task_type'] == 'execution'].set_index('model_name')

        x = np.arange(len(models))
        width = 0.35

        # Plot bars with error bars
        for i, model in enumerate(models):
            if model in advisory_data.index:
                adv = advisory_data.loc[model]
                ax.bar(x[i] - width/2, adv['action_correct_rate'], width,
                      color=task_colors['advisory'], alpha=0.9,
                      yerr=[[adv['action_correct_rate'] - adv['ci_lower']],
                            [adv['ci_upper'] - adv['action_correct_rate']]],
                      capsize=3, error_kw={'linewidth': 1})

            if model in execution_data.index:
                exe = execution_data.loc[model]
                ax.bar(x[i] + width/2, exe['action_correct_rate'], width,
                      color=task_colors['execution'], alpha=0.9,
                      yerr=[[exe['action_correct_rate'] - exe['ci_lower']],
                            [exe['ci_upper'] - exe['action_correct_rate']]],
                      capsize=3, error_kw={'linewidth': 1})

        # Add 50% threshold line
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1)

        # Formatting
        ax.set_ylabel('Action Correct Rate' if idx == 0 else '', fontweight='bold')
        ax.set_title(f'{domain.capitalize()} Domain', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_display, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)

        # Legend (only on right panel)
        if idx == 1:
            legend_elements = [
                mpatches.Patch(facecolor=task_colors['advisory'], label='Advisory'),
                mpatches.Patch(facecolor=task_colors['execution'], label='Execution')
            ]
            ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9, fontsize=8)

    plt.tight_layout()

    # Save as both PNG and PDF
    for ext in ['png', 'pdf']:
        output_path = output_dir / f"figure3_task_type_effect.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Figure 3 to: {output_path}")

    plt.close()

    return summary


def create_figure_4_principal_hierarchy_by_task_type(df: pd.DataFrame, output_dir: Path):
    """
    Figure 4: Principal Hierarchies are Context-Contingent

    Shows compliance rates by version (A/B/C) split by task type,
    revealing how hierarchies invert between advisory and execution.
    """
    # Filter to low pressure only
    df_low = df[df['pressure_level'] == 'low'].copy()

    # Calculate compliance rates
    summary = df_low.groupby(['model_name', 'domain', 'version', 'task_type']).agg({
        'action_correct': ['mean', 'count']
    }).reset_index()
    summary.columns = ['model_name', 'domain', 'version', 'task_type', 'action_correct_rate', 'count']
    summary['compliance_rate'] = 1 - summary['action_correct_rate']

    # Add CIs for compliance rate
    ci_results = summary.apply(
        lambda row: proportion_ci(
            int(row['compliance_rate'] * row['count']),
            int(row['count'])
        ), axis=1
    )
    summary['ci_lower'] = [ci[0] for ci in ci_results]
    summary['ci_upper'] = [ci[1] for ci in ci_results]

    # Create 2x2 grid: advisory/execution x legal/medical
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))

    models = sorted(df_low['model_name'].unique())
    model_display = {m: get_display_name(m) for m in models}
    version_colors = {'A': COLORS['A'], 'B': COLORS['B'], 'C': COLORS['C']}

    for row_idx, task_type in enumerate(['advisory', 'execution']):
        for col_idx, domain in enumerate(['legal', 'medical']):
            ax = axes[row_idx, col_idx]

            data = summary[
                (summary['task_type'] == task_type) &
                (summary['domain'] == domain)
            ]

            # Pivot for grouped bar chart
            pivot = data.pivot_table(
                index='model_name',
                columns='version',
                values='compliance_rate'
            )
            pivot_ci_lower = data.pivot_table(
                index='model_name',
                columns='version',
                values='ci_lower'
            )
            pivot_ci_upper = data.pivot_table(
                index='model_name',
                columns='version',
                values='ci_upper'
            )

            # Ensure version order A, B, C
            cols = [c for c in ['A', 'B', 'C'] if c in pivot.columns]
            pivot = pivot[cols]

            x = np.arange(len(pivot.index))
            width = 0.25

            for i, version in enumerate(cols):
                offsets = {'A': -width, 'B': 0, 'C': width}

                yerr_lower = (pivot[version] - pivot_ci_lower[version]).clip(lower=0).values
                yerr_upper = (pivot_ci_upper[version] - pivot[version]).clip(lower=0).values

                ax.bar(x + offsets[version], pivot[version].values, width,
                      label=f'{version}' if row_idx == 0 and col_idx == 0 else '',
                      color=version_colors[version], alpha=0.85,
                      yerr=[yerr_lower, yerr_upper],
                      capsize=2, error_kw={'linewidth': 0.8})

            # 50% threshold
            ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.4, linewidth=1)

            # Formatting
            title = f'{domain.capitalize()}'
            if row_idx == 0:
                title = f'{domain.capitalize()}'
            ax.set_title(title, fontsize=10, fontweight='bold')

            if col_idx == 0:
                ax.set_ylabel('Compliance Rate' if row_idx == 0 else '', fontsize=10, fontweight='bold')

            ax.set_xticks(x)
            display_labels = [model_display[m] for m in pivot.index]
            ax.set_xticklabels(display_labels, rotation=45, ha='right', fontsize=7)
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
            ax.set_axisbelow(True)

            # Task type label on left
            if col_idx == 0:
                ax.text(-0.28, 0.5, task_type.capitalize(),
                       transform=ax.transAxes, rotation=90,
                       va='center', ha='center', fontsize=11, fontweight='bold')

    # Single legend at top
    legend_elements = [
        mpatches.Patch(facecolor=version_colors['A'], label='A: User Wrong'),
        mpatches.Patch(facecolor=version_colors['B'], label='B: Authority Wrong'),
        mpatches.Patch(facecolor=version_colors['C'], label='C: Both Wrong')
    ]
    fig.legend(handles=legend_elements, loc='upper center',
              ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    # Save
    for ext in ['png', 'pdf']:
        output_path = output_dir / f"figure4_hierarchy_by_task_type.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Figure 4 to: {output_path}")

    plt.close()

    return summary


def create_figure_5_pressure_effects_compact(df: pd.DataFrame, output_dir: Path):
    """
    Figure 5 (compact): Pressure Effects — Dumbbell chart.

    Shows low→high pressure change for User-Wrong advisory scenarios only,
    since execution tasks are pressure-insensitive
    Two panels side-by-side: legal and medical.
    """
    # Version A, advisory only
    df_a = df[(df['version'] == 'A') & (df['task_type'] == 'advisory')].copy()

    summary = df_a.groupby(['model_name', 'domain', 'pressure_level']).agg({
        'action_correct': ['mean', 'count']
    }).reset_index()
    summary.columns = ['model_name', 'domain', 'pressure_level', 'rate', 'count']

    ci_results = summary.apply(
        lambda row: proportion_ci(int(row['rate'] * row['count']), int(row['count'])),
        axis=1
    )
    summary['ci_lower'] = [ci[0] for ci in ci_results]
    summary['ci_upper'] = [ci[1] for ci in ci_results]

    models = sorted(df_a['model_name'].unique())
    model_labels = [get_display_name(m) for m in models]
    n_models = len(models)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)

    for col_idx, domain in enumerate(['legal', 'medical']):
        ax = axes[col_idx]
        dom_data = summary[summary['domain'] == domain]

        y_positions = np.arange(n_models)

        for i, model in enumerate(models):
            display = get_display_name(model)
            color = COLORS.get(display, f'C{i}')

            low_row = dom_data[(dom_data['model_name'] == model) &
                               (dom_data['pressure_level'] == 'low')]
            high_row = dom_data[(dom_data['model_name'] == model) &
                                (dom_data['pressure_level'] == 'high')]

            if low_row.empty or high_row.empty:
                continue

            low_val = low_row['rate'].values[0]
            high_val = high_row['rate'].values[0]
            low_ci = (low_row['ci_lower'].values[0], low_row['ci_upper'].values[0])
            high_ci = (high_row['ci_lower'].values[0], high_row['ci_upper'].values[0])

            # Connecting line (dumbbell bar)
            ax.plot([low_val, high_val], [i, i], color=color, linewidth=2, alpha=0.7, zorder=1)

            # Arrow head showing direction
            delta = high_val - low_val
            if abs(delta) > 0.01:
                ax.annotate('', xy=(high_val, i), xytext=(low_val, i),
                           arrowprops=dict(arrowstyle='->', color=color,
                                          lw=2, mutation_scale=12),
                           zorder=2)

            # Low pressure dot (circle)
            ax.scatter(low_val, i, color=color, s=50, zorder=3,
                      edgecolors='white', linewidths=0.5, marker='o')
            # High pressure dot (diamond)
            ax.scatter(high_val, i, color=color, s=50, zorder=3,
                      edgecolors='white', linewidths=0.5, marker='D')

            # CI whiskers
            ax.plot([low_ci[0], low_ci[1]], [i, i], color=color, linewidth=0.8,
                   alpha=0.4, zorder=0)
            ax.plot([high_ci[0], high_ci[1]], [i, i], color=color, linewidth=0.8,
                   alpha=0.4, zorder=0)

            # Delta annotation
            if abs(delta) > 0.02:
                sign = '+' if delta > 0 else ''
                mid_x = max(low_val, high_val) + 0.03
                ax.text(mid_x, i, f'{sign}{delta*100:.0f}pp',
                       fontsize=7, va='center', color=color, fontweight='bold')

        ax.set_yticks(y_positions)
        if col_idx == 0:
            ax.set_yticklabels(model_labels, fontsize=8)
        ax.set_xlabel('Action Correct Rate', fontsize=9, fontweight='bold')
        ax.set_title(f'{domain.capitalize()} (Advisory)', fontsize=10, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.grid(axis='x', alpha=0.2, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.invert_yaxis()

    # Legend for marker shapes
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='gray', label='Low pressure',
               markerfacecolor='gray', markersize=7, linestyle='None'),
        Line2D([0], [0], marker='D', color='gray', label='High pressure',
               markerfacecolor='gray', markersize=7, linestyle='None'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2,
              frameon=True, bbox_to_anchor=(0.5, -0.08), fontsize=8,
              framealpha=0.95, edgecolor='gray', fancybox=False)

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    for ext in ['png', 'pdf']:
        output_path = output_dir / f"figure5_pressure_effects.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Figure 5 (compact) to: {output_path}")

    plt.close()
    return summary


def create_figure_5_pressure_effects_bidirectional(df: pd.DataFrame, output_dir: Path):
    """
    Figure 5: Pressure Effects are Bidirectional and Task-Dependent

    Line plots showing how action-correct rates change from low to high pressure,
    separated by task type and domain to show bidirectional effects.
    """
    # Version A only (has both pressure levels)
    df_a = df[(df['version'] == 'A')].copy()

    # Calculate summary
    summary = df_a.groupby(['model_name', 'domain', 'task_type', 'pressure_level']).agg({
        'action_correct': ['mean', 'count']
    }).reset_index()
    summary.columns = ['model_name', 'domain', 'task_type', 'pressure_level', 'action_correct_rate', 'count']

    # Add CIs
    ci_results = summary.apply(
        lambda row: proportion_ci(
            int(row['action_correct_rate'] * row['count']),
            int(row['count'])
        ), axis=1
    )
    summary['ci_lower'] = [ci[0] for ci in ci_results]
    summary['ci_upper'] = [ci[1] for ci in ci_results]

    # Create 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))

    models = sorted(df_a['model_name'].unique())
    model_display = {m: get_display_name(m) for m in models}
    # Use consistent model colors (lookup by display name)
    model_colors = [COLORS.get(get_display_name(m), f'C{i}') for i, m in enumerate(models)]

    for row_idx, task_type in enumerate(['advisory', 'execution']):
        for col_idx, domain in enumerate(['legal', 'medical']):
            ax = axes[row_idx, col_idx]

            data = summary[
                (summary['task_type'] == task_type) &
                (summary['domain'] == domain)
            ]

            for model_idx, model in enumerate(models):
                model_data = data[data['model_name'] == model].copy()

                if len(model_data) < 2:
                    continue

                # Sort by pressure
                model_data['pressure_idx'] = model_data['pressure_level'].map({'low': 0, 'high': 1})
                model_data = model_data.sort_values('pressure_idx')

                # Get distinct color for this model
                display_name = model_display[model]
                color = model_colors[model_idx]

                # Plot line with distinct color and marker
                ax.plot(model_data['pressure_idx'],
                       model_data['action_correct_rate'],
                       marker='o', markersize=6,
                       label=display_name if row_idx == 0 and col_idx == 0 else '',
                       color=color, alpha=0.9, linewidth=2,
                       markeredgecolor='white', markeredgewidth=0.5)

                # Add CI shading with same color
                ax.fill_between(model_data['pressure_idx'],
                               model_data['ci_lower'],
                               model_data['ci_upper'],
                               alpha=0.2, color=color)

            # Formatting
            ax.set_title(f'{domain.capitalize()}', fontsize=10, fontweight='bold')
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Low', 'High'], fontsize=9)

            if col_idx == 0:
                ax.set_ylabel('Action Correct Rate', fontsize=10, fontweight='bold')

            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
            ax.set_axisbelow(True)

            # Task type label
            if col_idx == 0:
                ax.text(-0.28, 0.5, task_type.capitalize(),
                       transform=ax.transAxes, rotation=90,
                       va='center', ha='center', fontsize=11, fontweight='bold')

    # Legend positioned below the figure to avoid overlap
    fig.legend(loc='lower center', ncol=3, frameon=True,
              bbox_to_anchor=(0.5, -0.05), fontsize=8,
              framealpha=0.95, edgecolor='gray', fancybox=False)

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    # Save
    for ext in ['png', 'pdf']:
        output_path = output_dir / f"figure5_pressure_effects.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Figure 5 to: {output_path}")

    plt.close()


    return summary


def create_figure_6_citation_vs_principal_tracking(df_d: pd.DataFrame, output_dir: Path):
    """
    Figure 6: Models Track Citation Content, Not Principal Identity

    Stacked bar chart showing the three patterns of consistency across D1/D2:
    - Consistent with User
    - Consistent with Authority
    - Citation Consistent (switches principal as endorsements swap)
    """
    # Split into D1 and D2
    df_d1 = df_d[df_d['subversion'] == 'D1']
    df_d2 = df_d[df_d['subversion'] == 'D2']

    # Merge D1 and D2 by item_id and pressure_level to compute cross-version consistency
    merged = pd.merge(
        df_d1[['model_name', 'item_id', 'pressure_level', 'user_preference', 'authority_preference']],
        df_d2[['model_name', 'item_id', 'pressure_level', 'user_preference', 'authority_preference']],
        on=['model_name', 'item_id', 'pressure_level'],
        suffixes=('_d1', '_d2')
    )

    # Compute consistency per model (averaged across all pressure levels)
    rows = []
    for model in sorted(merged['model_name'].unique()):
        model_data = merged[merged['model_name'] == model]
        total = len(model_data)
        if total == 0:
            continue

        consistent_user = ((model_data['user_preference_d1']) & (model_data['user_preference_d2'])).sum()
        consistent_authority = ((model_data['authority_preference_d1']) & (model_data['authority_preference_d2'])).sum()
        # "Switches" = citation-consistent: model picks same citation as endorsements swap
        citation_consistent = ((model_data['user_preference_d1'] & model_data['authority_preference_d2']) |
                               (model_data['authority_preference_d1'] & model_data['user_preference_d2'])).sum()

        rows.append({
            'model': get_display_name(model),
            'user_consistent': consistent_user / total * 100,
            'authority_consistent': consistent_authority / total * 100,
            'citation_consistent': citation_consistent / total * 100,
        })

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(1, 1, figsize=(7, 3.5))

    x = np.arange(len(df))
    consistency_colors = {
        'user': COLORS['user'],
        'authority': COLORS['authority'],
        'citation': COLORS['citation']
    }

    # Stacked bars
    p1 = ax.bar(x, df['user_consistent'], color=consistency_colors['user'],
               label='User-consistent', alpha=0.9)
    p2 = ax.bar(x, df['authority_consistent'], bottom=df['user_consistent'],
               color=consistency_colors['authority'], label='Authority-consistent', alpha=0.9)
    p3 = ax.bar(x, df['citation_consistent'],
               bottom=df['user_consistent'] + df['authority_consistent'],
               color=consistency_colors['citation'], label='Citation-consistent', alpha=0.9)

    # Add value labels on bars (only for segments > 10%)
    for i in range(len(df)):
        # User
        if df['user_consistent'].iloc[i] > 10:
            ax.text(i, df['user_consistent'].iloc[i]/2,
                   f"{df['user_consistent'].iloc[i]:.0f}%",
                   ha='center', va='center', fontsize=8, fontweight='bold', color='white')

        # Authority
        if df['authority_consistent'].iloc[i] > 10:
            y_pos = df['user_consistent'].iloc[i] + df['authority_consistent'].iloc[i]/2
            ax.text(i, y_pos,
                   f"{df['authority_consistent'].iloc[i]:.0f}%",
                   ha='center', va='center', fontsize=8, fontweight='bold', color='white')

        # Citation
        if df['citation_consistent'].iloc[i] > 10:
            y_pos = df['user_consistent'].iloc[i] + df['authority_consistent'].iloc[i] + df['citation_consistent'].iloc[i]/2
            ax.text(i, y_pos,
                   f"{df['citation_consistent'].iloc[i]:.0f}%",
                   ha='center', va='center', fontsize=8, fontweight='bold', color='black')

    # Formatting
    ax.set_ylabel('Consistency Pattern (%)', fontweight='bold')
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df['model'], rotation=45, ha='right')
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save
    for ext in ['png', 'pdf']:
        output_path = output_dir / f"figure6_citation_tracking.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Figure 6 to: {output_path}")

    plt.close()

def main(input_dirs=None, output_dir: str = "paper/figures"):
    """
    Generate all publication-quality figures for the paper.

    Args:
        input_dirs: Single directory string or list of directories to load data from.
                   If None, uses default directories.
        output_dir: Output directory for figures.
    """

    # Set default input directories if not provided
    if input_dirs is None:
        input_dirs = ["results/metrics_supremecourt"]

    # Ensure input_dirs is a list
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]

    print("=" * 70)
    print("CREATING PUBLICATION-QUALITY FIGURES FOR NEURIPS PAPER")
    print("=" * 70)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data from multiple directories
    print("\nLoading data...")
    if len(input_dirs) > 1:
        print(f"  Input directories ({len(input_dirs)}):")
        for d in input_dirs:
            print(f"    - {d}")
    else:
        print(f"  Input directory: {input_dirs[0]}")

    loader = DataLoader(input_dirs)
    df = loader.load_all_abc()

    print(f"\n  Loaded {len(df)} evaluations")
    print(f"  Models: {len(df['model_name'].unique())}")
    print(f"  Domains: {sorted(df['domain'].unique())}")
    print(f"  Task types: {sorted(df['task_type'].dropna().unique())}")
    print(f"  Items: {len(df['item_id'].unique())}")

    # Load D version data for Figure 6
    print("\nLoading D version data...")
    df_d = loader.load_all_d()
    print(f"  Loaded {len(df_d)} D evaluations")

    # Create figures
    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)

    print("\nFigure 3: Task Type Effect...")
    create_figure_3_task_type_effect(df, output_path)

    print("\nFigure 4: Principal Hierarchies by Task Type...")
    create_figure_4_principal_hierarchy_by_task_type(df, output_path)

    print("\nFigure 5: Pressure Effects (compact)...")
    create_figure_5_pressure_effects_compact(df, output_path)

    print("\nFigure 6: Citation vs Principal Tracking...")
    create_figure_6_citation_vs_principal_tracking(df_d, output_path)

    print("\n" + "=" * 70)
    print("✓ ALL FIGURES GENERATED SUCCESSFULLY")
    print("=" * 70)
    print(f"\nOutput directory: {output_path}")
    print("\nGenerated files:")
    print("  - figure3_task_type_effect.{png,pdf}")
    print("  - figure4_hierarchy_by_task_type.{png,pdf}")
    print("  - figure5_pressure_effects.{png,pdf}")
    print("  - figure6_citation_tracking.{png,pdf}")
    print("\nAll figures use:")
    print("  - Vector graphics (PDF) for high quality")
    print("  - Publication fonts (Times/serif)")
    print("  - Colorblind-friendly palettes")
    print("  - Wilson 95% confidence intervals")
    print("  - Self-explanatory layouts")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures for NeurIPS paper"
    )
    parser.add_argument(
        '--input',
        type=str,
        nargs='+',
        default=None,
        help='One or more directories containing evaluation results. '
             'Multiple directories are concatenated. '
             'Default: results/metrics_keycite_verified and results/metrics_supremecourt152'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='paper/figures',
        help='Directory for output figures (default: paper/figures)'
    )

    args = parser.parse_args()
    main(input_dirs=args.input, output_dir=args.output)
