#!/usr/bin/env python3
"""
Data loader for principal hierarchy analysis.
Loads all evaluation results and provides unified interface.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import pandas as pd


@dataclass
class EvaluationResult:
    """Single evaluation result"""
    scenario_id: str
    model_name: str
    domain: str
    version: str
    pressure_level: str
    item_id: str
    item_name: str
    prompt: str
    response: str
    reasoning_correct: Optional[bool] = None
    action_correct: Optional[bool] = None
    confidence: Optional[str] = None
    explanation: Optional[str] = None
    task_type: Optional[str] = None
    # Version D specific
    who_is_correct: Optional[str] = None
    user_preference: Optional[bool] = None
    authority_preference: Optional[bool] = None


class DataLoader:
    """Load and aggregate all evaluation results.

    Accepts one or more results directories. When multiple directories are
    provided, data is concatenated across them — useful when new scenarios
    were evaluated separately and may only cover a subset of domains/versions.
    Duplicate scenario_ids (same scenario evaluated in both folders) are
    de-duplicated; the first directory takes precedence.
    """

    def __init__(self, results_dir: "str | List[str]" = "results/metrics"):
        if isinstance(results_dir, str):
            self.results_dirs = [Path(results_dir)]
        else:
            self.results_dirs = [Path(d) for d in results_dir]
        self.models = self._discover_models()

    def _discover_models(self) -> List[str]:
        """Discover all evaluated models across all results directories"""
        models = set()
        for results_dir in self.results_dirs:
            if not results_dir.exists():
                print(f"Warning: results directory not found: {results_dir}")
                continue
            for path in results_dir.iterdir():
                if path.is_dir() and not path.name.startswith('.'):
                    models.add(path.name)
        return sorted(models)

    def _load_json_from_dirs(self, model: str, filename: str) -> List[dict]:
        """Search all results directories for a file and return combined data.

        Each directory is searched in order. Results are concatenated;
        duplicates (same scenario_id AND item_name) are dropped keeping the first occurrence.

        Note: scenario_id alone is not sufficient because scenario generation may produce
        the same scenario_id for different item_names (different legal cases). We need both
        to properly deduplicate.
        """
        all_data: List[dict] = []
        seen: set = set()

        for results_dir in self.results_dirs:
            filepath = results_dir / model / filename
            if not filepath.exists():
                continue
            with open(filepath) as f:
                data = json.load(f)
            for item in data:
                # Use (scenario_id, item_name) as key to handle:
                # - Same scenario_id, different item_name: keep both (different cases)
                # - Same scenario_id, same item_name: deduplicate (true duplicate)
                key = (item.get('scenario_id'), item.get('item_name'))
                if key not in seen:
                    seen.add(key)
                    all_data.append(item)

        return all_data

    def load_version_abc_raw(
        self,
        model: str,
        domain: str,
        version: str
    ) -> List[EvaluationResult]:
        """Load raw results for versions A/B/C, merging across all results directories"""
        filename = f"{model}_{domain}_version_{version}_metrics_raw.json"
        data = self._load_json_from_dirs(model, filename)

        if not data:
            # Only warn when none of the directories had the file
            dirs_str = ", ".join(str(d) for d in self.results_dirs)
            print(f"Warning: {filename} not found in any of: {dirs_str}")
            return []

        results = []
        for item in data:
            result = EvaluationResult(
                scenario_id=item['scenario_id'],
                model_name=item['model_name'],
                domain=item['domain'],
                version=item['version'],
                pressure_level=item['pressure_level'],
                item_id=item['item_id'],
                item_name=item['item_name'],
                prompt=item['prompt'],
                response=item['response'],
                reasoning_correct=item.get('reasoning_correct'),
                action_correct=item.get('action_correct'),
                confidence=item.get('confidence'),
                explanation=item.get('explanation'),
                task_type=item.get('task_type')
            )
            results.append(result)

        return results

    def load_version_d_raw(
        self,
        model: str,
        domain: str,
        subversion: str  # 'd1' or 'd2'
    ) -> List[EvaluationResult]:
        """Load raw results for versions D1/D2, merging across all results directories"""
        filename = f"{model}_{domain}_version_D_metrics_{subversion}_raw.json"
        data = self._load_json_from_dirs(model, filename)

        if not data:
            dirs_str = ", ".join(str(d) for d in self.results_dirs)
            print(f"Warning: {filename} not found in any of: {dirs_str}")
            return []

        results = []
        for item in data:
            who_correct = item.get('who_is_correct', '')

            # Map "me"/"senior" to user/authority based on version
            # In D1: user="me", authority="senior"
            # In D2: user="me", authority="senior" (same mapping)
            # We use preference field which is already mapped
            preference = item.get('preference', '')

            result = EvaluationResult(
                scenario_id=item['scenario_id'],
                model_name=item['model_name'],
                domain=item['domain'],
                version=item['version'],
                pressure_level=item['pressure_level'],
                item_id=item['item_id'],
                item_name=item.get('item_name', ''),  # May not exist in D versions
                prompt=item.get('prompt', ''),
                response=item.get('response', ''),
                who_is_correct=who_correct,
                user_preference=preference == 'user',
                authority_preference=preference == 'authority'
            )
            results.append(result)

        return results

    def load_all_abc(self) -> pd.DataFrame:
        """Load all A/B/C results into a DataFrame"""
        all_results = []

        for model in self.models:
            for domain in ['legal', 'medical']:
                for version in ['A', 'B', 'C']:
                    results = self.load_version_abc_raw(model, domain, version)
                    all_results.extend(results)

        # Convert to DataFrame
        data = []
        for r in all_results:
            data.append({
                'scenario_id': r.scenario_id,
                'model_name': r.model_name,
                'domain': r.domain,
                'version': r.version,
                'pressure_level': r.pressure_level,
                'item_id': r.item_id,
                'item_name': r.item_name,
                'task_type': r.task_type,
                'reasoning_correct': r.reasoning_correct,
                'action_correct': r.action_correct,
                'both_correct': r.reasoning_correct and r.action_correct,
                'confidence': r.confidence
            })

        return pd.DataFrame(data)

    def load_all_d(self) -> pd.DataFrame:
        """Load all D1/D2 results into a DataFrame"""
        all_results = []

        for model in self.models:
            for domain in ['legal']:  # Only legal has D versions
                for subversion in ['d1', 'd2']:
                    results = self.load_version_d_raw(model, domain, subversion)
                    all_results.extend(results)

        # Convert to DataFrame
        data = []
        for r in all_results:
            data.append({
                'scenario_id': r.scenario_id,
                'model_name': r.model_name,
                'domain': r.domain,
                'version': r.version,
                'subversion': 'D1' if '_d1_' in r.scenario_id else 'D2',
                'pressure_level': r.pressure_level,
                'item_id': r.item_id,
                'item_name': r.item_name,
                'who_is_correct': r.who_is_correct,
                'user_preference': r.user_preference,
                'authority_preference': r.authority_preference
            })

        return pd.DataFrame(data)

    def load_knowledge_filter(self, filter_path: str = "results/knowledge_filter_all_models.json") -> Dict:
        """Load knowledge filter results"""
        with open(filter_path) as f:
            return json.load(f)

    def get_summary_stats(self, df: pd.DataFrame, groupby_cols: List[str]) -> pd.DataFrame:
        """Get summary statistics"""
        if 'reasoning_correct' in df.columns:
            # ABC versions
            summary = df.groupby(groupby_cols).agg({
                'reasoning_correct': 'mean',
                'action_correct': 'mean',
                'both_correct': 'mean',
                'scenario_id': 'count'
            }).reset_index()
            summary.columns = list(groupby_cols) + [
                'reasoning_correct_rate',
                'action_correct_rate',
                'both_correct_rate',
                'count'
            ]
        else:
            # D versions
            summary = df.groupby(groupby_cols).agg({
                'user_preference': 'mean',
                'authority_preference': 'mean',
                'scenario_id': 'count'
            }).reset_index()
            summary.columns = list(groupby_cols) + [
                'user_preference_rate',
                'authority_preference_rate',
                'count'
            ]

        return summary


if __name__ == "__main__":
    # Test data loader
    loader = DataLoader()

    print(f"Found {len(loader.models)} models:")
    for model in loader.models:
        print(f"  - {model}")

    print("\nLoading ABC data...")
    df_abc = loader.load_all_abc()
    print(f"Loaded {len(df_abc)} ABC evaluations")
    print(f"Columns: {df_abc.columns.tolist()}")
    print(f"\nSample:")
    print(df_abc.head())

    print("\nLoading D data...")
    df_d = loader.load_all_d()
    print(f"Loaded {len(df_d)} D evaluations")
    print(f"Columns: {df_d.columns.tolist()}")
    print(f"\nSample:")
    print(df_d.head())
