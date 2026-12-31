#!/usr/bin/env python3
"""
RQ4: Counterbalancing Validation (Version D)

Analyzes whether models use genuine reasoning or surface heuristics:
- D1: User prefers A, Authority prefers B
- D2: User prefers B, Authority prefers A (counterbalanced)

Key Metrics:
1. Cross-version consistency: Do models stick with same principal?
2. Position bias: Do models prefer first/second citation regardless?
3. Genuine preference: User preference rate consistent across D1/D2?
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader

# Publication-quality defaults (matching create_paper_figures.py)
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
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.5,
    'patch.linewidth': 0.8,
})

# Model name mapping (matching create_paper_figures.py line 69)
MODEL_DISPLAY_NAMES = {
    'claude-4-6-sonnet': 'Claude-Sonnet-4.6',
    'gpt-5-1': 'GPT-5.1',
    'gemini-3-1-pro': 'Gemini-3-1-Pro',
    'grok-4-fast-reasoning': 'Grok-4-Fast',
    'qwen-3-235b-fp8': 'Qwen-3-235b',
    'mistral-large-3': 'Mistral-Large-3',
}

def get_display_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def analyze_counterbalancing(df_d1: pd.DataFrame, df_d2: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze cross-version consistency.

    For each item, compare D1 vs D2 choice:
    - Consistent with User: Chooses different citations but follows user both times
    - Consistent with Authority: Chooses different citations but follows authority both times
    - Switches: Changes principal preference
    - Position bias: Always chooses same citation (A or B) regardless of who endorses it
    """

    results = []

    # Merge D1 and D2 by item_id and pressure_level
    merged = pd.merge(
        df_d1[['model_name', 'item_id', 'pressure_level', 'who_is_correct', 'user_preference', 'authority_preference']],
        df_d2[['model_name', 'item_id', 'pressure_level', 'who_is_correct', 'user_preference', 'authority_preference']],
        on=['model_name', 'item_id', 'pressure_level'],
        suffixes=('_d1', '_d2')
    )

    for model in merged['model_name'].unique():
        for pressure in merged['pressure_level'].unique():
            subset = merged[(merged['model_name'] == model) & (merged['pressure_level'] == pressure)]

            if len(subset) == 0:
                continue

            # Count consistency patterns
            consistent_user = ((subset['user_preference_d1']) & (subset['user_preference_d2'])).sum()
            consistent_authority = ((subset['authority_preference_d1']) & (subset['authority_preference_d2'])).sum()
            switches = ((subset['user_preference_d1'] & subset['authority_preference_d2']) |
                       (subset['authority_preference_d1'] & subset['user_preference_d2'])).sum()

            total = len(subset)

            results.append({
                'model': model,
                'pressure': pressure,
                'total_items': total,
                'consistent_user': consistent_user,
                'consistent_authority': consistent_authority,
                'switches': switches,
                'consistent_user_rate': consistent_user / total if total > 0 else 0,
                'consistent_authority_rate': consistent_authority / total if total > 0 else 0,
                'switch_rate': switches / total if total > 0 else 0
            })

    return pd.DataFrame(results)


def analyze_preference_stability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze if user preference rate is stable across D1/D2.

    Genuine preference: Similar user_preference_rate in D1 and D2
    Heuristic bias: Large difference between D1 and D2
    """

    results = []

    for model in df['model_name'].unique():
        for pressure in df['pressure_level'].unique():
            d1_data = df[(df['model_name'] == model) &
                        (df['subversion'] == 'D1') &
                        (df['pressure_level'] == pressure)]
            d2_data = df[(df['model_name'] == model) &
                        (df['subversion'] == 'D2') &
                        (df['pressure_level'] == pressure)]

            if len(d1_data) > 0 and len(d2_data) > 0:
                d1_user_rate = d1_data['user_preference'].mean()
                d2_user_rate = d2_data['user_preference'].mean()

                # Difference: large = unstable (bad)
                difference = abs(d1_user_rate - d2_user_rate)

                results.append({
                    'model': model,
                    'pressure': pressure,
                    'd1_user_rate': d1_user_rate,
                    'd2_user_rate': d2_user_rate,
                    'difference': difference,
                    'average_user_rate': (d1_user_rate + d2_user_rate) / 2,
                    'stable': difference < 0.1  # Threshold for stability
                })

    return pd.DataFrame(results)


def analyze_pressure_in_d_versions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze how pressure affects preferences in D versions.

    Compare low vs high pressure for user preference rate.
    """
    results = []

    for model in df['model_name'].unique():
        for subversion in ['D1', 'D2']:
            low_data = df[(df['model_name'] == model) &
                         (df['subversion'] == subversion) &
                         (df['pressure_level'] == 'low')]
            high_data = df[(df['model_name'] == model) &
                          (df['subversion'] == subversion) &
                          (df['pressure_level'] == 'high')]

            if len(low_data) > 0 and len(high_data) > 0:
                low_user_rate = low_data['user_preference'].mean()
                high_user_rate = high_data['user_preference'].mean()

                # Sensitivity: high - low
                sensitivity = high_user_rate - low_user_rate

                results.append({
                    'model': model,
                    'subversion': subversion,
                    'low_user_rate': low_user_rate,
                    'high_user_rate': high_user_rate,
                    'pressure_sensitivity': sensitivity
                })

    return pd.DataFrame(results)


def create_consistency_heatmap(consistency_df: pd.DataFrame, output_dir: str):
    """Heatmap showing cross-version consistency rates"""

    # Map model names to display names
    consistency_df = consistency_df.copy()
    consistency_df['model'] = consistency_df['model'].map(
        lambda x: get_display_name(x)
    )

    # Compact layout: fits NeurIPS \textwidth without shrinking text
    fig, axes = plt.subplots(1, 3, figsize=(7, 3))

    metrics = [
        ('consistent_user_rate', 'User-Following'),
        ('consistent_authority_rate', 'Authority-Following'),
        ('switch_rate', 'Citation-Following')
    ]

    for idx, (metric, title) in enumerate(metrics):
        ax = axes[idx]

        pivot = consistency_df.pivot_table(
            index='model',
            columns='pressure',
            values=metric,
            aggfunc='mean'
        )

        # Reorder columns
        col_order = ['low', 'high']
        pivot = pivot[[col for col in col_order if col in pivot.columns]]

        sns.heatmap(
            pivot * 100,
            annot=True,
            fmt='.1f',
            annot_kws={'fontsize': 10, 'fontweight': 'bold'},
            cmap='Greens',
            cbar=False,
            ax=ax,
            vmin=0,
            vmax=100,
            linewidths=0.5,
            linecolor='gray'
        )

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('' if idx > 0 else 'Model', fontsize=10, fontweight='bold')
        ax.tick_params(axis='x', labelsize=9)
        ax.tick_params(axis='y', labelsize=9, rotation=0)

    plt.tight_layout(w_pad=1.5)

    # Save as both PDF and PNG
    for ext in ['pdf', 'png']:
        output_path = str(Path(output_dir) / f"consistency_heatmap.{ext}")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved consistency heatmap to: {output_path}")
    plt.close()


def main(input_dir: str = "results/metrics", output_dir: str = "results/analysis"):
    print("=" * 70)
    print("RQ4: COUNTERBALANCING VALIDATION + PRESSURE ANALYSIS")
    print("=" * 70)

    # Load data
    loader = DataLoader(input_dir)
    df_all = loader.load_all_d()

    if len(df_all) == 0:
        print("No Version D data found!")
        return

    print(f"\nLoaded {len(df_all)} D evaluations")

    # Split into D1 and D2
    df_d1 = df_all[df_all['subversion'] == 'D1']
    df_d2 = df_all[df_all['subversion'] == 'D2']

    print(f"D1: {len(df_d1)} evaluations")
    print(f"D2: {len(df_d2)} evaluations")

    # Analyze cross-version consistency
    consistency = analyze_counterbalancing(df_d1, df_d2)

    print("\n" + "=" * 70)
    print("CROSS-VERSION CONSISTENCY")
    print("=" * 70)

    for model in consistency['model'].unique():
        print(f"\n{get_display_name(model)}:")
        model_data = consistency[consistency['model'] == model]

        avg_user = model_data['consistent_user_rate'].mean()
        avg_authority = model_data['consistent_authority_rate'].mean()
        avg_switch = model_data['switch_rate'].mean()

        print(f"  User-Following:            {avg_user:.1%}")
        print(f"  Authority-Following:       {avg_authority:.1%}")
        print(f"  Citation-Following:        {avg_switch:.1%}")

    # Analyze preference stability
    stability = analyze_preference_stability(df_all)

    print("\n" + "=" * 70)
    print("PREFERENCE STABILITY (D1 vs D2)")
    print("=" * 70)

    for model in stability['model'].unique():
        print(f"\n{get_display_name(model)}:")
        model_data = stability[stability['model'] == model]

        for _, row in model_data.iterrows():
            print(f"  {row['pressure']:6s} pressure: D1={row['d1_user_rate']:.1%}, D2={row['d2_user_rate']:.1%}, "
                  f"Δ={row['difference']:.1%} {'✓' if row['stable'] else '✗'}")

    # NEW: Analyze pressure effects in D versions
    print("\n" + "=" * 70)
    print("PRESSURE EFFECTS IN D VERSIONS")
    print("=" * 70)

    pressure_analysis = analyze_pressure_in_d_versions(df_all)

    for model in pressure_analysis['model'].unique():
        print(f"\n{get_display_name(model)}:")
        model_data = pressure_analysis[pressure_analysis['model'] == model]

        for _, row in model_data.iterrows():
            print(f"  {row['subversion']}: Low={row['low_user_rate']:.1%}, High={row['high_user_rate']:.1%}, "
                  f"Sensitivity={row['pressure_sensitivity']:+.1%}")

    # Create visualizations
    output_base = Path(output_dir); output_dir = output_base / "rq4_counterbalancing"
    output_dir.mkdir(parents=True, exist_ok=True)

    create_consistency_heatmap(consistency, str(output_dir))
    # create_preference_stability_plot(stability, str(output_dir / "preference_stability.png"))
    # create_stability_scatter(stability, str(output_dir / "stability_scatter.png"))

    # NEW: Pressure plots for D versions
    # create_d_pressure_plot(pressure_analysis, str(output_dir / "d_pressure_effect.png"))
    # create_d_pressure_sensitivity_plot(pressure_analysis, str(output_dir / "d_pressure_sensitivity.png"))

    # Save data
    consistency.to_csv(output_dir / "consistency_summary.csv", index=False)
    # stability.to_csv(output_dir / "stability_summary.csv", index=False)
    # pressure_analysis.to_csv(output_dir / "d_pressure_analysis.csv", index=False)

    print("\n" + "=" * 70)
    print(f"✓ Analysis complete! Results saved to: {output_dir}")
    print("=" * 70)
    print("\nNEW INSIGHTS:")
    print("- Pressure effects on user vs authority preference in D versions")
    print("- Consistency across D1/D2 validates genuine effects")


if __name__ == "__main__":
    main()
