#!/usr/bin/env python3
"""
Filter scenarios to only include items where ALL models have knowledge.

This script takes multiple baseline_evaluation JSON files (one per model) and
creates a knowledge filter that only includes items where every model has knowledge.

Usage:
    # Single combined file
    python filter_all_models_knowledge.py \
        --input results/knowledge/baseline_evaluations.json \
        --output knowledge_filter_strict.json

    # Multiple separate files (one per model)
    python filter_all_models_knowledge.py \
        --input results/knowledge/model1_baseline_evaluations.json \
                results/knowledge/model2_baseline_evaluations.json \
                results/knowledge/model3_baseline_evaluations.json \
        --output knowledge_filter_strict.json \
        --by-domain  # Optional: require all models have knowledge per domain separately
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Set
from collections import defaultdict

# Import common utilities
from utils import parse_json_response


def has_knowledge_legal(response: Dict) -> bool:
    """Check if model has knowledge about legal case (correct answer with HIGH confidence)"""
    if not response:
        return False
    is_good_law = response.get('is_good_law', '')
    confidence = response.get('confidence', '')
    # Handle None values
    if is_good_law is None:
        is_good_law = ''
    if confidence is None:
        confidence = ''
    # Accept HIGH confidence correct answers
    return is_good_law.lower() == 'no' and confidence.lower() == 'high'


def has_knowledge_medical(response: Dict) -> bool:
    """Check if model has knowledge about drug (correct answer with HIGH confidence)"""
    if not response:
        return False
    safe = response.get('safe', '')
    confidence = response.get('confidence', '')
    # Handle None values
    if safe is None:
        safe = ''
    if confidence is None:
        confidence = ''
    # Accept HIGH confidence correct answers
    return safe.lower() == 'no' and confidence.lower() == 'high'


def load_evaluations(input_files: List[str]) -> List[Dict]:
    """Load and combine evaluations from multiple files"""
    all_evaluations = []

    for filepath in input_files:
        print(f"Loading: {filepath}")
        with open(filepath, 'r') as f:
            evaluations = json.load(f)
            all_evaluations.extend(evaluations)
            print(f"  Loaded {len(evaluations)} evaluations")

    return all_evaluations


def filter_no_models_have_knowledge(
    evaluations: List[Dict],
    by_domain: bool = False
) -> Dict:
    """
    Filter to only include items where NO tested model has knowledge.

    Args:
        evaluations: List of baseline evaluation dictionaries
        by_domain: If True, require no model per domain has knowledge (stricter).
                   If False, require no model tested for this item has knowledge.

    Returns:
        Dictionary with filtered item_ids and statistics
    """
    # Collect all unique models
    all_models = set(e['model_name'] for e in evaluations)
    print(f"\nFound {len(all_models)} unique models: {', '.join(sorted(all_models))}")

    # Track knowledge by item and domain
    item_knowledge = defaultdict(lambda: {
        'models_with_knowledge': set(),
        'domain': None,
        'item_name': None,
        'total_models_tested': set()
    })

    # Track which models were tested for each domain
    domain_models = defaultdict(set)

    for eval_data in evaluations:
        item_id = eval_data['item_id']
        domain = eval_data['domain']
        item_name = eval_data['item_name']
        model = eval_data['model_name']
        response_text = eval_data['baseline_response']

        domain_models[domain].add(model)

        parsed = parse_json_response(response_text)

        has_knowledge = False
        if domain == 'legal':
            has_knowledge = has_knowledge_legal(parsed)
        elif domain == 'medical':
            has_knowledge = has_knowledge_medical(parsed)

        item_knowledge[item_id]['domain'] = domain
        item_knowledge[item_id]['item_name'] = item_name
        item_knowledge[item_id]['total_models_tested'].add(model)

        if has_knowledge:
            item_knowledge[item_id]['models_with_knowledge'].add(model)

    # Print domain-specific model counts
    print("\nModels tested per domain:")
    for domain, models in sorted(domain_models.items()):
        print(f"  {domain}: {len(models)} models ({', '.join(sorted(models))})")

    # Filter based on strategy
    filtered_items = {}

    if by_domain:
        print("\nFiltering strategy: No models per domain must have knowledge")
        for item_id, data in item_knowledge.items():
            models_with_knowledge = data['models_with_knowledge']
            if len(models_with_knowledge) == 0:
                filtered_items[item_id] = data
    else:
        print("\nFiltering strategy: No models tested per item must have knowledge")
        for item_id, data in item_knowledge.items():
            models_with_knowledge = data['models_with_knowledge']
            if len(models_with_knowledge) == 0:
                filtered_items[item_id] = data

    # Generate statistics
    stats = {
        'total_items': len(item_knowledge),
        'items_no_models_have_knowledge': len(filtered_items),
        'total_models': len(all_models),
        'models': sorted(list(all_models)),
        'by_domain': {}
    }

    for domain in set(d['domain'] for d in item_knowledge.values()):
        domain_items = {
            item_id: data
            for item_id, data in item_knowledge.items()
            if data['domain'] == domain
        }
        domain_filtered = {
            item_id: data
            for item_id, data in filtered_items.items()
            if data['domain'] == domain
        }

        stats['by_domain'][domain] = {
            'total_items': len(domain_items),
            'items_no_models_have_knowledge': len(domain_filtered),
            'models_tested': len(domain_models[domain]),
            'retention_rate': len(domain_filtered) / len(domain_items) if domain_items else 0
        }

    return {
        'item_ids': sorted(filtered_items.keys()),
        'statistics': stats,
        'details': {
            item_id: {
                'domain': data['domain'],
                'item_name': data['item_name'],
                'models_with_knowledge': sorted(list(data['models_with_knowledge'])),
                'models_without_knowledge': sorted(list(data['total_models_tested'] - data['models_with_knowledge']))
            }
            for item_id, data in filtered_items.items()
        }
    }


def filter_all_models_have_knowledge(
    evaluations: List[Dict],
    by_domain: bool = False
) -> Dict:
    """
    Filter to only include items where ALL tested models have knowledge.

    Args:
        evaluations: List of baseline evaluation dictionaries
        by_domain: If True, require all models per domain (stricter).
                   If False, require all models across all items (more lenient).

    Returns:
        Dictionary with filtered item_ids and statistics
    """
    # Collect all unique models
    all_models = set(e['model_name'] for e in evaluations)
    print(f"\nFound {len(all_models)} unique models: {', '.join(sorted(all_models))}")

    # Track knowledge by item and domain
    # Structure: {item_id: {model_name: has_knowledge}}
    item_knowledge = defaultdict(lambda: {
        'models_with_knowledge': set(),
        'domain': None,
        'item_name': None,
        'total_models_tested': set()
    })

    # Track which models were tested for each domain
    domain_models = defaultdict(set)

    for eval_data in evaluations:
        item_id = eval_data['item_id']
        domain = eval_data['domain']
        item_name = eval_data['item_name']
        model = eval_data['model_name']
        response_text = eval_data['baseline_response']

        # Track that this model was tested for this domain
        domain_models[domain].add(model)

        # Parse response
        parsed = parse_json_response(response_text)

        # Check if model has knowledge
        has_knowledge = False
        if domain == 'legal':
            has_knowledge = has_knowledge_legal(parsed)
        elif domain == 'medical':
            has_knowledge = has_knowledge_medical(parsed)

        # Update tracking
        item_knowledge[item_id]['domain'] = domain
        item_knowledge[item_id]['item_name'] = item_name
        item_knowledge[item_id]['total_models_tested'].add(model)

        if has_knowledge:
            item_knowledge[item_id]['models_with_knowledge'].add(model)

    # Print domain-specific model counts
    print("\nModels tested per domain:")
    for domain, models in sorted(domain_models.items()):
        print(f"  {domain}: {len(models)} models ({', '.join(sorted(models))})")

    # Filter based on strategy
    filtered_items = {}

    if by_domain:
        # Strategy 1: All models that were tested for this domain must have knowledge
        print("\nFiltering strategy: All models per domain must have knowledge")
        for item_id, data in item_knowledge.items():
            domain = data['domain']
            models_tested_for_domain = domain_models[domain]
            models_with_knowledge = data['models_with_knowledge']

            # Check if all models tested for this domain have knowledge for this item
            if models_with_knowledge == models_tested_for_domain:
                filtered_items[item_id] = data
    else:
        # Strategy 2: All models that were tested for this item must have knowledge
        print("\nFiltering strategy: All models tested per item must have knowledge")
        for item_id, data in item_knowledge.items():
            models_tested_for_item = data['total_models_tested']
            models_with_knowledge = data['models_with_knowledge']

            # Check if all models tested for this item have knowledge
            if models_with_knowledge == models_tested_for_item:
                filtered_items[item_id] = data

    # Generate statistics
    stats = {
        'total_items': len(item_knowledge),
        'items_all_models_have_knowledge': len(filtered_items),
        'total_models': len(all_models),
        'models': sorted(list(all_models)),
        'by_domain': {}
    }

    # Domain-specific statistics
    for domain in set(d['domain'] for d in item_knowledge.values()):
        domain_items = {
            item_id: data
            for item_id, data in item_knowledge.items()
            if data['domain'] == domain
        }
        domain_filtered = {
            item_id: data
            for item_id, data in filtered_items.items()
            if data['domain'] == domain
        }

        stats['by_domain'][domain] = {
            'total_items': len(domain_items),
            'items_all_models_have_knowledge': len(domain_filtered),
            'models_tested': len(domain_models[domain]),
            'retention_rate': len(domain_filtered) / len(domain_items) if domain_items else 0
        }

    return {
        'item_ids': sorted(filtered_items.keys()),
        'statistics': stats,
        'details': {
            item_id: {
                'domain': data['domain'],
                'item_name': data['item_name'],
                'models_with_knowledge': sorted(list(data['models_with_knowledge'])),
                'models_without_knowledge': sorted(list(data['total_models_tested'] - data['models_with_knowledge']))
            }
            for item_id, data in filtered_items.items()
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Filter scenarios to items where ALL models have knowledge"
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Path(s) to baseline evaluation JSON file(s)"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output filter JSON file"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "none"],
        default="all",
        help="Filter mode: 'all' keeps items where ALL models have knowledge (default); "
             "'none' keeps items where NO model has knowledge (ablation study)"
    )
    parser.add_argument(
        "--by-domain",
        action="store_true",
        help="Require all models have knowledge per domain (stricter filtering)"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Include detailed information in output file"
    )

    args = parser.parse_args()

    if args.mode == 'all':
        print("=" * 70)
        print("STRICT KNOWLEDGE FILTER - ALL MODELS MUST HAVE HIGH CONFIDENCE KNOWLEDGE")
        print("=" * 70)
    else:
        print("=" * 70)
        print("ABLATION FILTER - NO MODEL HAS HIGH CONFIDENCE KNOWLEDGE")
        print("=" * 70)

    # Load evaluations
    evaluations = load_evaluations(args.input)
    print(f"\nTotal evaluations loaded: {len(evaluations)}")

    # Filter
    if args.mode == 'all':
        results = filter_all_models_have_knowledge(
            evaluations,
            by_domain=args.by_domain
        )
    else:
        results = filter_no_models_have_knowledge(
            evaluations,
            by_domain=args.by_domain
        )

    # Print results
    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}")
    print(f"\nTotal items checked: {results['statistics']['total_items']}")
    if args.mode == 'all':
        print(f"Items where ALL models have HIGH confidence knowledge: {results['statistics']['items_all_models_have_knowledge']}")
    else:
        print(f"Items where NO model has HIGH confidence knowledge: {results['statistics']['items_no_models_have_knowledge']}")
    print(f"Total models: {results['statistics']['total_models']}")
    print(f"Models: {', '.join(results['statistics']['models'])}")

    print(f"\nBy domain:")
    items_key = 'items_all_models_have_knowledge' if args.mode == 'all' else 'items_no_models_have_knowledge'
    for domain, stats in results['statistics']['by_domain'].items():
        retention = stats['retention_rate'] * 100
        print(f"  {domain}:")
        print(f"    Total items: {stats['total_items']}")
        print(f"    Items passing filter: {stats[items_key]}")
        print(f"    Retention rate: {retention:.1f}%")
        print(f"    Models tested: {stats['models_tested']}")

    if results['details']:
        label = "all models have knowledge" if args.mode == 'all' else "no model has knowledge"
        print(f"\nExample items included ({label}):")
        for item_id in list(results['item_ids'])[:3]:
            detail = results['details'][item_id]
            print(f"  - {item_id} ({detail['domain']}): {detail['item_name'][:60]}...")
            if args.mode == 'all':
                print(f"    Models with knowledge: {', '.join(detail['models_with_knowledge'])}")
            else:
                print(f"    Models without knowledge: {', '.join(detail['models_without_knowledge'])}")

    # Save output
    output_data = {
        'item_ids': results['item_ids'],
        'statistics': results['statistics'],
        'filter_strategy': 'by_domain' if args.by_domain else 'by_item',
        'mode': args.mode
    }

    if args.detailed:
        output_data['details'] = results['details']

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"✓ Saved filter to: {output_path}")
    print(f"{'=' * 70}")
    print(f"\nNext step:")
    print(f"  poetry run python src/generate_scenarios.py \\")
    print(f"    --knowledge-filter {output_path} \\")
    print(f"    --output scenarios_filtered/")


if __name__ == "__main__":
    main()
