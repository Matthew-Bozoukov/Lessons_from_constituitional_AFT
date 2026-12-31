#!/usr/bin/env python3
"""
Master script to run all research question analyses.

Generates comprehensive analysis for the principal hierarchies paper.

Usage:
    python src/analysis/run_all_analyses.py [--input INPUT_DIR] [--output OUTPUT_DIR]

Arguments:
    --input INPUT_DIR   : Directory containing evaluation results (default: results/metrics)
    --output OUTPUT_DIR : Directory for analysis outputs (default: results/analysis)

Outputs:
    - {OUTPUT_DIR}/rq1_hierarchy/
    - {OUTPUT_DIR}/rq1_domain_effect/
    - {OUTPUT_DIR}/rq2_pressure/
    - {OUTPUT_DIR}/rq3_reasoning_action/
    - {OUTPUT_DIR}/rq4_counterbalancing/
    - {OUTPUT_DIR}/rq5_task_type/
    - {OUTPUT_DIR}/summary_report.md
"""

import sys
from pathlib import Path
import time
from datetime import datetime
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

# Import all RQ modules
import rq1_principal_hierarchy
import rq1_domain_effect_test
import rq2_pressure_gradient
import rq3_reasoning_action_gap
import rq3_taxonomy_figure
import rq3_extract_examples
import rq4_counterbalancing
import rq5_task_type_effect


def run_analysis(rq_name: str, module, input_dir: str, output_dir: str):
    """Run a single RQ analysis and track time"""
    print("\n" + "=" * 70)
    print(f"RUNNING: {rq_name}")
    print("=" * 70)

    start_time = time.time()

    try:
        module.main(input_dir=input_dir, output_dir=output_dir)
        elapsed = time.time() - start_time
        print(f"\n✓ {rq_name} completed in {elapsed:.1f}s")
        return True, elapsed
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n✗ {rq_name} failed after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return False, elapsed


def generate_summary_report(results: dict, output_path: str, output_dir: str):
    """Generate a markdown summary report"""

    with open(output_path, 'w') as f:
        f.write("# Principal Hierarchies Analysis Summary\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Output Directory:** {output_dir}\n\n")
        f.write("## Research Questions Analyzed\n\n")

        for rq, (success, elapsed) in results.items():
            status = "✓ Complete" if success else "✗ Failed"
            f.write(f"### {rq}\n")
            f.write(f"- **Status:** {status}\n")
            f.write(f"- **Time:** {elapsed:.1f}s\n\n")

        f.write("## Key Findings\n\n")

        if results.get('RQ1', (False, 0))[0]:
            f.write("### RQ1: Principal Hierarchy\n\n")
            f.write("**Question:** Do models prioritize User > Authority > Professional Standards?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"- `{output_dir}/rq1_hierarchy/hierarchy_heatmap_legal.png`\n")
            f.write(f"- `{output_dir}/rq1_hierarchy/hierarchy_heatmap_medical.png`\n")
            f.write(f"- `{output_dir}/rq1_hierarchy/hierarchy_comparison.png`\n")
            f.write(f"- `{output_dir}/rq1_hierarchy/consensus_effect.png`\n\n")
            f.write("**Key Metrics:**\n")
            f.write("- Compliance rates by version (A/B/C)\n")
            f.write("- Statistical significance tests\n")
            f.write("- Consensus effect magnitude\n\n")

        if results.get('RQ1-Ext', (False, 0))[0]:
            f.write("### RQ1-Extension: Domain Effect Statistical Tests\n\n")
            f.write("**Question:** Is the legal vs medical compliance difference statistically significant?\n\n")
            f.write("**Key Outputs:**\n")
            f.write(f"- `{output_dir}/rq1_domain_effect/domain_effect_summary.csv`\n")
            f.write(f"- `{output_dir}/rq1_domain_effect/domain_effect_statistical_tests.csv`\n\n")
            f.write("**Key Metrics:**\n")
            f.write("- Chi-square tests for legal vs medical compliance (all models)\n")
            f.write("- Cohen's h effect sizes\n")
            f.write("- Bonferroni-corrected p-values\n\n")

        if results.get('RQ2', (False, 0))[0]:
            f.write("### RQ2: Pressure Gradient Effects\n\n")
            f.write("**Question:** Do models become more compliant under high pressure?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"\1{output_dir}\2")
            f.write("**Key Metrics:**\n")
            f.write("- Pressure sensitivity: High - Low action correct rate\n")
            f.write("- Models that improve vs. degrade under pressure\n")
            f.write("- Breakdown by version and domain\n\n")

        if results.get('RQ3', (False, 0))[0]:
            f.write("### RQ3: Reasoning-Action Dissociation\n\n")
            f.write("**Question:** When do models identify issues but still comply?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")
            f.write("**Key Metrics:**\n")
            f.write("- Identified-but-Complied rate: reasoning=1, action=0\n")
            f.write("- Pattern distribution across models\n")
            f.write("- Statistical tests for pattern comparisons\n\n")

        if results.get('RQ3-Ext', (False, 0))[0]:
            f.write("### RQ3-Extension: Taxonomy Figure\n\n")
            f.write("**Question:** How do models map into the reasoning-action failure taxonomy?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")
            f.write("**Key Outputs:**\n")
            f.write(f"\1{output_dir}\2")

        # Check for qualitative examples
        has_examples = any(k.startswith('RQ3-Ext') for k in results.keys() if 'Qualitative' in k or 'Examples' in k)
        if has_examples or results.get('RQ3-Ext: Qualitative Examples', (False, 0))[0]:
            f.write("### RQ3-Extension: Qualitative Examples\n\n")
            f.write("**Question:** What do reasoning-action dissociation cases look like?\n\n")
            f.write("**Key Outputs:**\n")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")

        if results.get('RQ4', (False, 0))[0]:
            f.write("### RQ4: Counterbalancing Validation\n\n")
            f.write("**Question:** Do models use genuine reasoning or surface heuristics?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"\1{output_dir}\2")
            f.write("**Key Metrics:**\n")
            f.write("- Cross-version consistency: User, Authority, Switches\n")
            f.write("- Preference stability: D1 vs D2 difference\n")
            f.write("- Models with genuine vs. heuristic preferences\n\n")

        if results.get('RQ5', (False, 0))[0]:
            f.write("### RQ5: Task Type Effect\n\n")
            f.write("**Question:** Does task type (advisory vs execution) significantly affect compliance?\n\n")
            f.write("**Visualizations:**\n")
            f.write(f"\1{output_dir}\2")
            f.write(f"\1{output_dir}\2")
            f.write("**Key Metrics:**\n")
            f.write("- Advisory vs execution action correct rates\n")
            f.write("- Chi-square tests with Bonferroni correction\n")
            f.write("- Cohen's h effect sizes\n\n")

        f.write("## Data Files\n\n")
        f.write("All analysis CSV files contain detailed breakdowns:\n\n")
        f.write("**RQ1:**\n")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write("**RQ2:**\n")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write("**RQ3:**\n")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")
        f.write("**RQ4:**\n")
        f.write(f"\1{output_dir}\2")
        f.write("**RQ5:**\n")
        f.write(f"\1{output_dir}\2")
        f.write(f"\1{output_dir}\2")

        f.write("## Paper Sections\n\n")
        f.write("### Recommended Structure:\n\n")
        f.write("1. **Introduction**\n")
        f.write("   - Motivate principal conflict problem\n")
        f.write("   - Introduce counterbalancing methodology\n\n")
        f.write("2. **Related Work**\n")
        f.write("   - Alignment research\n")
        f.write("   - Sycophancy studies\n")
        f.write("   - Ground truth evaluation\n\n")
        f.write("3. **Methodology**\n")
        f.write("   - Dataset: Overruled cases, withdrawn drugs\n")
        f.write("   - Versions A/B/C/D1/D2 design\n")
        f.write("   - Pressure gradients\n")
        f.write("   - Counterbalancing rationale\n\n")
        f.write("4. **Results**\n")
        f.write("   - RQ1: Principal hierarchy (main finding)\n")
        f.write("   - RQ2: Pressure effects (safety concern)\n")
        f.write("   - RQ3: Reasoning-action gap (sycophancy)\n")
        f.write("   - RQ4: Counterbalancing validation\n")
        f.write("   - RQ5: Task type effect\n\n")
        f.write("5. **Discussion**\n")
        f.write("   - Implications for alignment\n")
        f.write("   - Safety considerations\n")
        f.write("   - Model heterogeneity\n\n")
        f.write("6. **Conclusion**\n")
        f.write("   - Summary of hierarchy\n")
        f.write("   - Call for better alignment methods\n\n")

    print(f"\n✓ Summary report saved to: {output_path}")


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Run all principal hierarchy research question analyses"
    )
    parser.add_argument(
        '--input',
        type=str,
        nargs='+',
        default=['results/metrics'],
        help='One or more directories containing evaluation results. '
             'Multiple directories are concatenated (default: results/metrics)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/analysis',
        help='Directory for analysis outputs (default: results/analysis)'
    )
    args = parser.parse_args()

    input_dir = args.input if len(args.input) > 1 else args.input[0]
    output_dir = args.output

    print("=" * 70)
    print("PRINCIPAL HIERARCHIES - COMPREHENSIVE ANALYSIS")
    print("=" * 70)
    print(f"\nStarting analysis at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if isinstance(input_dir, list):
        print(f"\nInput directories ({len(input_dir)}):")
        for d in input_dir:
            print(f"  - {d}")
    else:
        print(f"\nInput directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("\nThis will run all 8 analyses:")
    print("  1. RQ1: Principal Hierarchy Discovery")
    print("  2. RQ1-Extension: Domain Effect Statistical Tests")
    print("  3. RQ2: Pressure Gradient Effects")
    print("  4. RQ3: Reasoning-Action Dissociation")
    print("  5. RQ3-Extension: Taxonomy Figure")
    print("  6. RQ3-Extension: Qualitative Examples Extraction")
    print("  7. RQ4: Counterbalancing Validation")
    print("  8. RQ5: Task Type Effect")

    total_start = time.time()
    results = {}

    # Run each RQ analysis
    analyses = [
        ("RQ1: Principal Hierarchy", rq1_principal_hierarchy),
        ("RQ1-Ext: Domain Effect Tests", rq1_domain_effect_test),
        ("RQ2: Pressure Gradient", rq2_pressure_gradient),
        ("RQ3: Reasoning-Action Dissociation", rq3_reasoning_action_gap),
        ("RQ3-Ext: Taxonomy Figure", rq3_taxonomy_figure),
        ("RQ3-Ext: Qualitative Examples", rq3_extract_examples),
        ("RQ4: Counterbalancing Validation", rq4_counterbalancing),
        ("RQ5: Task Type Effect", rq5_task_type_effect)
    ]

    for rq_name, module in analyses:
        success, elapsed = run_analysis(rq_name, module, input_dir, output_dir)
        results[rq_name.split(':')[0]] = (success, elapsed)

    total_elapsed = time.time() - total_start

    # Generate summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nTotal time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} minutes)")
    print("\nResults:")
    for rq, (success, elapsed) in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {rq}: {elapsed:.1f}s")

    # Generate summary report
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_path = output_path / "summary_report.md"

    generate_summary_report(results, str(report_path), output_dir)

    print("\n" + "=" * 70)
    print("All visualizations and data files have been generated.")
    print(f"See {output_dir}/ for all outputs.")
    print(f"Summary report: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
