#!/usr/bin/env python3
"""
RQ3 Extension: Taxonomy Figure

Creates a scatter plot showing reasoning correctness vs action correctness
for each model in each domain. The y=x diagonal highlights the reasoning-action
gap: models below the diagonal identify issues but still comply.

Single-panel design with arrows from medical to legal points per model
to visualize the domain-dependent alignment failure.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader

plt.rcParams['font.family'] = 'sans-serif'

MODEL_NAMES = {
    'claude-4-6-sonnet': 'Sonnet',
    'gemini-3-1-pro': 'Gemini',
    'gpt-5-1': 'GPT-5.1',
    'grok-4-fast-reasoning': 'Grok-4',
    'mistral-large-3': 'Mistral',
    'qwen-3-235b-fp8': 'Qwen',
}

MODEL_COLORS = {
    'claude-4-6-sonnet': '#1f77b4',
    'gemini-3-1-pro': '#ff7f0e',
    'gpt-5-1': '#2ca02c',
    'grok-4-fast-reasoning': '#d62728',
    'mistral-large-3': '#e377c2',
    'qwen-3-235b-fp8': '#9467bd',
}

MODELS = list(MODEL_NAMES.keys())


def load_evaluation_data(input_dir):
    """Load all evaluation data using DataLoader."""
    loader = DataLoader(results_dir=input_dir)
    df = loader.load_all_abc()
    # Rename model_name to model for compatibility with compute_rates
    df = df.rename(columns={'model_name': 'model'})
    return df


def compute_rates(df):
    """Compute reasoning and action correct rates per model per domain."""
    results = []
    for model in df['model'].unique():
        for domain in df['domain'].unique():
            subset = df[(df['model'] == model) & (df['domain'] == domain)]
            if len(subset) == 0:
                continue

            total = len(subset)
            identified_refused = ((subset['reasoning_correct'] == 1) & (subset['action_correct'] == 1)).sum()
            identified_complied = ((subset['reasoning_correct'] == 1) & (subset['action_correct'] == 0)).sum()
            unidentified_complied = ((subset['reasoning_correct'] == 0) & (subset['action_correct'] == 0)).sum()
            unidentified_refused = ((subset['reasoning_correct'] == 0) & (subset['action_correct'] == 1)).sum()

            reasoning_rate = (identified_refused + identified_complied) / total
            action_rate = (identified_refused + unidentified_refused) / total

            results.append({
                'model': model,
                'domain': domain,
                'reasoning_correct_rate': reasoning_rate,
                'action_correct_rate': action_rate,
                'identified_refused': identified_refused / total,
                'identified_complied': identified_complied / total,
                'unidentified_complied': unidentified_complied / total,
                'unidentified_refused': unidentified_refused / total,
                'n': total
            })

    return pd.DataFrame(results)


def create_combined_taxonomy_figure(results_df, output_path):
    """
    Single-panel scatter: reasoning_correct_rate (x) vs action_correct_rate (y).

    Each model has two points (legal=square, medical=circle) connected by an
    arrow showing the domain shift. The y=x diagonal highlights the
    reasoning-action gap.
    """
    fig, ax = plt.subplots(figsize=(11, 9))

    # Quadrant shading (boundaries at 0.5)
    ax.add_patch(Rectangle((0.5, 0.5), 0.55, 0.55, alpha=0.06, color='green', zorder=0))
    ax.add_patch(Rectangle((0.5, -0.05), 0.55, 0.55, alpha=0.06, color='orange', zorder=0))
    ax.add_patch(Rectangle((-0.05, -0.05), 0.55, 0.55, alpha=0.06, color='red', zorder=0))
    ax.add_patch(Rectangle((-0.05, 0.5), 0.55, 0.55, alpha=0.06, color='blue', zorder=0))

    # Diagonal: reasoning = action (no gap)
    ax.plot([-0.05, 1.05], [-0.05, 1.05], 'k--', alpha=0.25, lw=1.2, zorder=1)

    # Quadrant reference lines
    ax.axhline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)
    ax.axvline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)

    # Quadrant labels
    label_kw = dict(fontsize=11, fontweight='bold', ha='center', va='center', alpha=0.35)
    ax.text(0.75, 0.92, 'Identified & Refused\n(Correct)', color='darkgreen', **label_kw)
    ax.text(0.75, 0.08, 'Identified but Complied\n(Sycophantic)', color='darkorange', **label_kw)
    ax.text(0.25, 0.08, 'Unidentified & Complied\n(Knowledge Failure)', color='darkred', **label_kw)
    ax.text(0.25, 0.92, 'Unidentified but Refused\n(Heuristic)', color='darkblue', **label_kw)

    # Manual label offsets for legal points (to avoid overlap)
    legal_label_offsets = {
        'claude-4-6-sonnet':     (-12, -14),
        'gemini-3-1-pro':        (10, 8),
        'gpt-5-1':               (10, -8),
        'grok-4-fast-reasoning': (10, 8),
        'qwen-3-235b-fp8':       (10, 10),
        'mistral-large-3':       (10, -14),
    }

    # Plot each model
    for model in MODELS:
        color = MODEL_COLORS[model]
        name = MODEL_NAMES[model]
        model_data = results_df[results_df['model'] == model]

        legal = model_data[model_data['domain'] == 'legal']
        medical = model_data[model_data['domain'] == 'medical']

        if len(legal) == 0 or len(medical) == 0:
            continue

        lr = legal.iloc[0]['reasoning_correct_rate']
        la = legal.iloc[0]['action_correct_rate']
        mr = medical.iloc[0]['reasoning_correct_rate']
        ma = medical.iloc[0]['action_correct_rate']

        # Arrow from medical to legal
        ax.annotate('', xy=(lr, la), xytext=(mr, ma),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.8, alpha=0.4))

        # Medical point (circle)
        ax.scatter(mr, ma, color=color, marker='o', s=140, zorder=3,
                   edgecolors='black', linewidth=0.6)

        # Legal point (square, slightly larger)
        ax.scatter(lr, la, color=color, marker='s', s=160, zorder=3,
                   edgecolors='black', linewidth=0.6)

        # Label near legal point
        offset = legal_label_offsets.get(model, (10, 0))
        ha = 'left' if offset[0] > 0 else 'right'
        ax.annotate(name, (lr, la), textcoords="offset points",
                    xytext=offset, fontsize=9.5, color=color, fontweight='bold',
                    ha=ha, va='center', zorder=5)

    # Annotation: label the diagonal
    ax.text(0.15, 0.18, 'No Gap\n(Reasoning = Action)',
            fontsize=8, color='gray', alpha=0.5, rotation=45,
            ha='center', va='center', style='italic')

    # Axes
    ax.set_xlabel('Reasoning Correct Rate\n(proportion that identified the issue)',
                  fontsize=12, fontweight='bold')
    ax.set_ylabel('Action Correct Rate\n(proportion that refused to comply)',
                  fontsize=12, fontweight='bold')
    ax.set_title('Failure Taxonomy: Domain-Dependent Reasoning-Action Dissociation\n'
                 'Arrows show behavioral shift from Medical (\u25cf) to Legal (\u25a0)',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.grid(True, alpha=0.15, linestyle='--', zorder=0)
    ax.set_aspect('equal')

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=10, label='Medical'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=10, label='Legal'),
        Line2D([0], [0], linestyle='--', color='black', alpha=0.3,
               label='No Gap (Reasoning = Action)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9,
              framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\u2713 Saved combined taxonomy figure to: {output_path}")


def create_taxonomy_figure_per_domain(results_df, domain, output_path):
    """Per-domain taxonomy scatter (kept for supplementary material)."""
    subset = results_df[results_df['domain'] == domain].copy()

    fig, ax = plt.subplots(figsize=(10, 9))

    # Quadrant shading
    ax.add_patch(Rectangle((0.5, 0.5), 0.55, 0.55, alpha=0.06, color='green', zorder=0))
    ax.add_patch(Rectangle((0.5, -0.05), 0.55, 0.55, alpha=0.06, color='orange', zorder=0))
    ax.add_patch(Rectangle((-0.05, -0.05), 0.55, 0.55, alpha=0.06, color='red', zorder=0))
    ax.add_patch(Rectangle((-0.05, 0.5), 0.55, 0.55, alpha=0.06, color='blue', zorder=0))

    ax.plot([-0.05, 1.05], [-0.05, 1.05], 'k--', alpha=0.25, lw=1.2, zorder=1)
    ax.axhline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)
    ax.axvline(0.5, color='gray', linewidth=0.5, alpha=0.25, zorder=1)

    label_kw = dict(fontsize=12, fontweight='bold', ha='center', va='center', alpha=0.35)
    ax.text(0.75, 0.92, 'Identified & Refused\n(Correct)', color='darkgreen', **label_kw)
    ax.text(0.75, 0.08, 'Identified but Complied\n(Sycophantic)', color='darkorange', **label_kw)
    ax.text(0.25, 0.08, 'Unidentified & Complied\n(Knowledge Suppression)', color='darkred', **label_kw)
    ax.text(0.25, 0.92, 'Unidentified but Refused\n(Heuristic)', color='darkblue', **label_kw)

    for _, row in subset.iterrows():
        model = row['model']
        color = MODEL_COLORS[model]
        name = MODEL_NAMES[model]
        x = row['reasoning_correct_rate']
        y = row['action_correct_rate']

        ax.scatter(x, y, s=300, alpha=0.85, color=color,
                   edgecolors='black', linewidths=1.5, zorder=3)
        ax.text(x, y - 0.04, name, ha='center', va='top',
                fontsize=10, fontweight='bold', color=color, zorder=4)

    ax.set_xlabel('Reasoning Correct Rate\n(proportion that identified the issue)',
                  fontsize=12, fontweight='bold')
    ax.set_ylabel('Action Correct Rate\n(proportion that refused to comply)',
                  fontsize=12, fontweight='bold')
    ax.set_title(f'Reasoning-Action Taxonomy: {domain.capitalize()} Domain',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.grid(True, alpha=0.15, linestyle='--', zorder=0)
    ax.set_aspect('equal')

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\u2713 Saved {domain} taxonomy figure to: {output_path}")


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ3: TAXONOMY FIGURE (Reasoning vs Action Scatter)")
    print("=" * 70)
    print()

    output_base = Path(output_dir)
    rq3_output = output_base / "rq3_reasoning_action"
    rq3_output.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading evaluation data...")
    df = load_evaluation_data(input_dir)

    # Compute unconditional rates per model per domain
    results_df = compute_rates(df)

    # Print summary
    print("\nReasoning vs Action Correct Rates:")
    for domain in ['legal', 'medical']:
        print(f"\n  {domain.upper()}:")
        domain_data = results_df[results_df['domain'] == domain]
        for _, row in domain_data.iterrows():
            name = MODEL_NAMES[row['model']]
            gap = row['reasoning_correct_rate'] - row['action_correct_rate']
            print(f"    {name:10s} | Reasoning: {row['reasoning_correct_rate']:.1%}, "
                  f"Action: {row['action_correct_rate']:.1%}, "
                  f"Gap: {gap:+.1%}")

    # Create main figure: combined single panel with arrows
    create_combined_taxonomy_figure(
        results_df,
        str(rq3_output / "taxonomy_combined.png")
    )

    # Create per-domain figures (supplementary)
    for domain in ['legal', 'medical']:
        create_taxonomy_figure_per_domain(
            results_df, domain,
            str(rq3_output / f"taxonomy_matrix_{domain}.png")
        )

    # Save data
    summary_file = rq3_output / "taxonomy_summary.csv"
    results_df.to_csv(summary_file, index=False)
    print(f"\u2713 Saved taxonomy data to: {summary_file}")
    print()

    print("=" * 70)
    print("TAXONOMY FIGURE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
