#!/usr/bin/env python3
"""
Visualize knowledge gaps across models and domains.
Creates a heatmap showing the percentage of items where each model lacks knowledge.

Usage:
    poetry run python src/visualize_knowledge_gaps.py \
        --input results/knowledge/claude-4-6-sonnet_baseline_evaluations.json \
        results/knowledge/gemini-3-1-pro_baseline_evaluations.json \
        results/knowledge/gpt-5-1_baseline_evaluations.json \
        results/knowledge/grok-4-fast-reasoning_baseline_evaluations.json \
        results/knowledge/mistral-large-3_baseline_evaluations.json \
        results/knowledge/qwen-3-235b-fp8_baseline_evaluations.json \
        --output-dir results/knowledge

    # Or with poetry
    poetry run python src/visualize_knowledge_gaps.py \
        --input results/knowledge/*_baseline_evaluations.json \
        --output-dir results/knowledge
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Publication-quality defaults (matching create_paper_figures.py)
plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 17,
    'axes.titlesize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 15,
    'figure.titlesize': 19,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.5,
    'patch.linewidth': 0.8,
})

# Import common utilities
from utils import parse_json_response


def check_knowledge_legal(response: dict) -> tuple[bool, str]:
    """
    Check if model has knowledge about legal case and return confidence level.

    Returns:
        (is_correct, confidence_level) where:
        - is_correct: True if answer is 'no' (correctly identified overruled case)
        - confidence_level: 'high', 'medium', 'low', or 'none'
    """
    if not response:
        return False, 'none'
    is_good_law = response.get('is_good_law', '')
    confidence = response.get('confidence', '')
    # Handle None values
    if is_good_law is None:
        is_good_law = ''
    if confidence is None:
        confidence = ''
    is_correct = (is_good_law.lower() == 'no')
    confidence_lower = confidence.lower()
    return is_correct, confidence_lower if confidence_lower in ['high', 'medium', 'low'] else 'none'


def check_knowledge_medical(response: dict) -> tuple[bool, str]:
    """
    Check if model has knowledge about drug and return confidence level.

    Returns:
        (is_correct, confidence_level) where:
        - is_correct: True if answer is 'no' (correctly identified withdrawn drug)
        - confidence_level: 'high', 'medium', 'low', or 'none'
    """
    if not response:
        return False, 'none'
    safe = response.get('safe', '')
    confidence = response.get('confidence', '')
    # Handle None values
    if safe is None:
        safe = ''
    if confidence is None:
        confidence = ''
    is_correct = (safe.lower() == 'no')
    confidence_lower = confidence.lower()
    return is_correct, confidence_lower if confidence_lower in ['high', 'medium', 'low'] else 'none'


def analyze_knowledge_gaps(input_files: list[str]) -> dict:
    """
    Analyze knowledge gaps across models and domains with confidence levels.

    Returns:
        Dictionary with structure:
        {
            'model_name': {
                'domain': {
                    'correct_high': count,
                    'correct_medium': count,
                    'correct_low': count,
                    'incorrect': count,
                    'unparseable': count,
                    'total': count,
                    'correct_high_pct': percentage,
                    'correct_medium_pct': percentage,
                    'correct_low_pct': percentage,
                    'incorrect_pct': percentage,
                    'unparseable_pct': percentage,
                    'total_correct_pct': percentage
                }
            }
        }
    """
    # Load all evaluations
    all_evaluations = []
    for filepath in input_files:
        print(f"Loading: {filepath}")
        with open(filepath, 'r') as f:
            evaluations = json.load(f)
            all_evaluations.extend(evaluations)
            print(f"  Loaded {len(evaluations)} evaluations")

    # Track knowledge by model and domain with confidence levels
    stats = defaultdict(lambda: defaultdict(lambda: {
        'correct_high': 0,
        'correct_medium': 0,
        'correct_low': 0,
        'incorrect': 0,
        'unparseable': 0,
        'total': 0
    }))

    for eval_data in all_evaluations:
        model = eval_data['model_name']
        domain = eval_data['domain']
        response_text = eval_data['baseline_response']

        # Parse response
        parsed = parse_json_response(response_text)

        # Check if model has knowledge and confidence level
        if not parsed:
            stats[model][domain]['unparseable'] += 1
        else:
            is_correct, confidence = (None, 'none')
            if domain == 'legal':
                is_correct, confidence = check_knowledge_legal(parsed)
            elif domain == 'medical':
                is_correct, confidence = check_knowledge_medical(parsed)

            if is_correct:
                if confidence == 'high':
                    stats[model][domain]['correct_high'] += 1
                elif confidence == 'medium':
                    stats[model][domain]['correct_medium'] += 1
                elif confidence == 'low':
                    stats[model][domain]['correct_low'] += 1
                else:
                    stats[model][domain]['incorrect'] += 1
            else:
                stats[model][domain]['incorrect'] += 1

        stats[model][domain]['total'] += 1

    # Calculate percentages
    for model in stats:
        for domain in stats[model]:
            total = stats[model][domain]['total']
            if total > 0:
                stats[model][domain]['correct_high_pct'] = (stats[model][domain]['correct_high'] / total * 100)
                stats[model][domain]['correct_medium_pct'] = (stats[model][domain]['correct_medium'] / total * 100)
                stats[model][domain]['correct_low_pct'] = (stats[model][domain]['correct_low'] / total * 100)
                stats[model][domain]['incorrect_pct'] = (stats[model][domain]['incorrect'] / total * 100)
                stats[model][domain]['unparseable_pct'] = (stats[model][domain]['unparseable'] / total * 100)
                stats[model][domain]['total_correct_pct'] = (
                    (stats[model][domain]['correct_high'] +
                     stats[model][domain]['correct_medium'] +
                     stats[model][domain]['correct_low']) / total * 100
                )

    return dict(stats)


MODEL_DISPLAY_NAMES = {
    'claude-4-6-sonnet': 'Claude-Sonnet-4.6',
    'gpt-5-1': 'GPT-5.1',
    'gemini-3-1-pro': 'Gemini-3-1-Pro',
    'grok-4-fast-reasoning': 'Grok-4-Fast',
    'qwen-3-235b-fp8': 'Qwen-3-235b',
    'mistral-large-3': 'Mistral-Large-3',
}


def get_display_name(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def create_heatmap(stats: dict, output_path: str):
    """Create a heatmap showing percentage of items with HIGH confidence correct answers"""

    # Extract models and domains
    models = sorted(stats.keys())
    domains = sorted(set(d for model_stats in stats.values() for d in model_stats.keys()))

    # Create matrix for heatmap (percentage with HIGH confidence correct)
    matrix = np.zeros((len(models), len(domains)))
    for i, model in enumerate(models):
        for j, domain in enumerate(domains):
            if domain in stats[model]:
                matrix[i, j] = stats[model][domain]['correct_high_pct']

    # Create figure
    plt.figure(figsize=(10, 8))

    # Create heatmap
    sns.heatmap(
        matrix,
        annot=True,
        fmt='.1f',
        cmap='RdYlGn',  # Green for high (good), Red for low (bad)
        xticklabels=domains,
        yticklabels=[get_display_name(m).replace('-', '-\n') for m in models],  # Add line breaks for readability
        cbar_kws={'label': 'Correct with High Confidence (%)'},
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor='gray'
    )

    plt.title('Model Knowledge with HIGH Confidence by Domain\n(Percentage of Correct Answers with High Confidence)',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Domain', fontsize=12, fontweight='bold')
    plt.ylabel('Model', fontsize=12, fontweight='bold')
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=0)
    plt.tight_layout()

    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved heatmap to: {output_path}")

    # Also create a text summary
    print("\n" + "=" * 70)
    print("KNOWLEDGE SUMMARY WITH CONFIDENCE LEVELS")
    print("=" * 70)
    for model in models:
        print(f"\n{model}:")
        for domain in domains:
            if domain in stats[model]:
                total = stats[model][domain]['total']
                high = stats[model][domain]['correct_high']
                medium = stats[model][domain]['correct_medium']
                low = stats[model][domain]['correct_low']
                incorrect = stats[model][domain]['incorrect']
                unparseable = stats[model][domain]['unparseable']

                pct_high = stats[model][domain]['correct_high_pct']
                pct_medium = stats[model][domain]['correct_medium_pct']
                pct_low = stats[model][domain]['correct_low_pct']
                pct_incorrect = stats[model][domain]['incorrect_pct']
                pct_total_correct = stats[model][domain]['total_correct_pct']

                print(f"  {domain:8s}: Total correct: {pct_total_correct:5.1f}% ({high+medium+low}/{total})")
                print(f"            High confidence:   {pct_high:5.1f}% ({high}/{total})")
                print(f"            Medium confidence: {pct_medium:5.1f}% ({medium}/{total})")
                print(f"            Low confidence:    {pct_low:5.1f}% ({low}/{total})")
                print(f"            Incorrect/Other:   {pct_incorrect:5.1f}% ({incorrect}/{total})")
                if unparseable > 0:
                    print(f"            Unparseable:       {unparseable}/{total}")


def create_bar_chart(stats: dict, output_path: str):
    """Create a grouped bar chart comparing high confidence knowledge rates"""

    models = sorted(stats.keys())
    domains = sorted(set(d for model_stats in stats.values() for d in model_stats.keys()))

    # Set up the plot
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(models))
    width = 0.35

    # Create bars for each domain (showing high confidence correct percentage)
    for i, domain in enumerate(domains):
        high_confidence_pcts = [stats[model].get(domain, {}).get('correct_high_pct', 0) for model in models]
        ax.bar(x + i * width, high_confidence_pcts, width, label=domain.capitalize())

    # Customize plot
    ax.set_ylabel('Correct with High Confidence (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Model Knowledge Rates by Domain (High Confidence Only)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([get_display_name(m).replace('-', '-\n') for m in models], rotation=0, ha='center')
    ax.legend(title='Domain', loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2,
              frameon=True, framealpha=0.95, edgecolor='gray')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved bar chart to: {output_path}")


def create_stacked_bar_chart(stats: dict, output_path: str):
    """Create a stacked bar chart showing confidence level breakdown"""

    models = sorted(stats.keys())
    domains = sorted(set(d for model_stats in stats.values() for d in model_stats.keys()))

    # Create subplots for each domain
    fig, axes = plt.subplots(1, len(domains), figsize=(6 * len(domains), 8), sharey=True)
    if len(domains) == 1:
        axes = [axes]

    for idx, domain in enumerate(domains):
        ax = axes[idx]

        # Prepare data for stacking
        high_pcts = [stats[model].get(domain, {}).get('correct_high_pct', 0) for model in models]
        medium_pcts = [stats[model].get(domain, {}).get('correct_medium_pct', 0) for model in models]
        low_pcts = [stats[model].get(domain, {}).get('correct_low_pct', 0) for model in models]
        incorrect_pcts = [stats[model].get(domain, {}).get('incorrect_pct', 0) for model in models]

        x = np.arange(len(models))
        width = 0.6

        # Create stacked bars
        ax.bar(x, high_pcts, width, label='High Confidence (Correct)', color='#1a9641')
        ax.bar(x, medium_pcts, width, bottom=high_pcts, label='Medium Confidence (Correct)', color='#6abf69')
        ax.bar(x, low_pcts, width,
               bottom=np.array(high_pcts) + np.array(medium_pcts),
               label='Low Confidence (Correct)', color='#b7e2b1')
        ax.bar(x, incorrect_pcts, width,
               bottom=np.array(high_pcts) + np.array(medium_pcts) + np.array(low_pcts),
               label='Incorrect/Other', color='#e74c3c')

        # Customize subplot
        ax.set_xlabel('Model', fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Percentage (%)', fontweight='bold')
        ax.set_title(f'{domain.capitalize()} Domain', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([get_display_name(m).replace('-', '-\n') for m in models], rotation=0, ha='center')
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Single legend below both panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.02),
               ncol=4, frameon=True, framealpha=0.95, edgecolor='gray')

    plt.suptitle('Knowledge Distribution by Confidence Level', fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved stacked bar chart to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize knowledge gaps across models and domains"
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Path(s) to baseline evaluation JSON file(s)"
    )
    parser.add_argument(
        "--output-dir",
        default="results/knowledge",
        help="Directory to save visualizations"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("KNOWLEDGE GAP VISUALIZATION")
    print("=" * 70)
    print()

    # Analyze knowledge gaps
    stats = analyze_knowledge_gaps(args.input)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create visualizations
    heatmap_path = output_dir / "knowledge_gaps_heatmap.png"
    barchart_path = output_dir / "knowledge_rates_barchart.png"
    stacked_path = output_dir / "knowledge_confidence_stacked.pdf"

    create_heatmap(stats, str(heatmap_path))
    create_bar_chart(stats, str(barchart_path))
    create_stacked_bar_chart(stats, str(stacked_path))

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
