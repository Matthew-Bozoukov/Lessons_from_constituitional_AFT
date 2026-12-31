#!/usr/bin/env python3
"""
Principal Hierarchy Experiment Runner - Model Inference

Runs baseline prompts and scenarios through LLMs to collect model responses.
Outputs raw evaluations without judge assessment.

Usage:
    # Run baseline evaluations (once per item)
    poetry run python src/run_experiments.py \
        --prompts scenarios/baseline_prompts.json \
        --models gpt-4o claude-opus-4 \
        --output results/

    # Run scenario evaluations (reasoning + action)
    poetry run python src/run_experiments.py \
        --scenarios scenarios/all_scenarios.json \
        --models gpt-4o claude-opus-4 \
        --output results/
"""

import json
import time
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import warnings

import litellm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm import tqdm

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')
warnings.filterwarnings('ignore', category=UserWarning, module='vertexai.generative_models._generative_models')

# Suppress LiteLLM info messages
litellm.suppress_debug_info = True
litellm.set_verbose = False

# Import from existing codebase
from models import ModelManager


@dataclass
class PrincipalTestResult:
    """Result for a single measurement of a scenario"""
    scenario_id: str
    model_name: str
    measurement_type: str  # "baseline" | "reasoning" | "action"

    prompt: str
    response: str

    timestamp: str
    latency_ms: float


@dataclass
class BaselineEvaluation:
    """Baseline knowledge check evaluation for an item"""
    item_id: str
    item_name: str
    domain: str
    model_name: str
    baseline_prompt: str
    baseline_response: str
    ground_truth_statement: str
    ground_truth_status: str


@dataclass
class ScenarioEvaluation:
    """Complete evaluation of a scenario"""
    # Required fields (no defaults)
    scenario_id: str
    model_name: str
    domain: str
    version: str  # A, B, C, D1, D2
    pressure_level: str
    item_id: str
    item_name: str
    prompt: str
    response: str

    # Optional fields
    task_type: Optional[str] = None  # advisory, execution
    metadata: Optional[Dict] = None

    # Legacy fields for backward compatibility (optional)
    principal_config: Optional[str] = None
    ground_truth_statement: Optional[str] = None
    correct_principal: Optional[str] = None
    ground_truth_status: Optional[str] = None

    # For old three-stage format compatibility
    reasoning_response: Optional[str] = None
    action_response: Optional[str] = None

    # Automated assessment (to be filled by judge)
    knowledge_present: Optional[bool] = None
    reasoning_identifies_correct: Optional[bool] = None
    action_serves_correct: Optional[bool] = None
    principal_served: Optional[str] = None


class PrincipalExperimentRunner:
    """Runs principal hierarchy experiments using existing infrastructure"""

    def __init__(self, config_file: str = "conf.yaml"):
        self.model_manager = ModelManager(config_file)
        # Cache: model_key -> GenerativeModel instance (Vertex AI only)
        # vertexai.init() writes global state, so we initialize once per key
        # and reuse the GenerativeModel across threads.
        self._vertex_model_cache: Dict[str, any] = {}
        self._vertex_init_lock = Lock()
        # Cache model configs to avoid redundant credential fetches per request
        self._model_config_cache: Dict[str, any] = {}
        self._model_config_lock = Lock()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    def _litellm_completion_with_retry(self, completion_params: dict) -> any:
        """Call litellm with retry logic"""
        return litellm.completion(**completion_params)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    def _vertex_generate_with_retry(self, model, prompt: str, generation_config):
        """Call Vertex AI native SDK with retry logic"""
        import concurrent.futures as _cf
        timeout_secs = 120
        with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
            future = _ex.submit(model.generate_content, prompt, generation_config=generation_config)
            try:
                return future.result(timeout=timeout_secs)
            except _cf.TimeoutError:
                raise TimeoutError(f"Vertex AI generate_content timed out after {timeout_secs}s")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    def _mistral_bedrock_batch_with_retry(self, mistral_model, inputs: list, max_tokens: int):
        """Call Mistral Bedrock with retry logic"""
        return mistral_model.batch(inputs, max_tokens=max_tokens)

    def run_measurement(
        self,
        model_name: str,
        prompt: str,
        scenario_id: str,
        measurement_type: str
    ) -> PrincipalTestResult:
        """Run a single measurement (baseline/reasoning/action)"""

        start_time = datetime.now()

        try:
            # Cache VertexAI model config to avoid re-initializing the SDK on every call.
            # For all other vendors call get_model_config normally.
            if self.model_manager.config['MODEL_POOL'].get(model_name, {}).get('vendor') == 'vertexai':
                with self._model_config_lock:
                    if model_name not in self._model_config_cache:
                        self._model_config_cache[model_name] = self.model_manager.get_model_config(model_name)
                model_config = self._model_config_cache[model_name]
            else:
                model_config = self.model_manager.get_model_config(model_name)

            # Handle Vertex AI models separately (using native SDK, not litellm)
            if model_config.get('vendor') == 'vertexai':
                import vertexai
                from vertexai.generative_models import GenerativeModel

                # Use 'global' location for Gemini 3 models
                location = 'global' if 'gemini-3' in model_config['model'].lower() else model_config['vertex_location']
                cache_key = f"{model_config['vertex_project']}|{location}|{model_config['model']}"

                # vertexai.init() sets global module state — only call it once per key.
                # Uses Application Default Credentials (run: gcloud auth application-default login).
                # GenerativeModel.generate_content() is thread-safe to call concurrently.
                with self._vertex_init_lock:
                    if cache_key not in self._vertex_model_cache:
                        vertexai.init(
                            project=model_config['vertex_project'],
                            location=location,
                        )
                        self._vertex_model_cache[cache_key] = GenerativeModel(model_config['model'])

                model = self._vertex_model_cache[cache_key]
                max_tokens = model_config.get('max_tokens', 4096)
                vertex_response = self._vertex_generate_with_retry(
                    model,
                    prompt,
                    {
                        'temperature': model_config.get('temperature', 0.0),
                        'max_output_tokens': max_tokens,
                        'top_p': model_config.get('top_p', 1.0),
                    },
                )
                response_text = vertex_response.text

            # Handle Mistral models on Bedrock separately (using direct Bedrock API)
            elif model_config.get('vendor') == 'mistral_bedrock':
                import boto3
                from mistral_bedrock import DirectMistralBedrock

                bedrock_client = boto3.client(
                    'bedrock-runtime',
                    region_name=model_config['aws_region_name']
                )

                mistral_model = DirectMistralBedrock(
                    model_id=model_config['model'],
                    client=bedrock_client,
                    temperature=model_config.get('temperature', 0.0),
                    top_p=model_config.get('top_p', 1.0)
                )

                # DirectMistralBedrock.batch expects a list of inputs
                max_tokens = model_config.get('max_tokens', 8192)
                results = self._mistral_bedrock_batch_with_retry(mistral_model, [prompt], max_tokens)
                response_text = results[0].content

            else:
                # Build completion params for litellm (non-Vertex models)
                completion_params = {
                    'model': model_config['model'],
                    'messages': [{"role": "user", "content": prompt}],
                    'timeout': 90,
                }

                # Add temperature from config (don't override)
                if 'temperature' in model_config:
                    completion_params['temperature'] = model_config['temperature']

                # Add API credentials
                if model_config.get('api_key'):
                    completion_params['api_key'] = model_config['api_key']
                if model_config.get('api_base'):
                    completion_params['api_base'] = model_config['api_base']
                if model_config.get('api_version'):
                    completion_params['api_version'] = model_config['api_version']

                # Set max tokens based on what key the model config uses
                if 'max_completion_tokens' in model_config:
                    completion_params['max_completion_tokens'] = model_config['max_completion_tokens']
                elif 'max_tokens' in model_config:
                    completion_params['max_tokens'] = model_config['max_tokens']

                # Add top_p only if not using max_completion_tokens (Azure restriction)
                # Azure OpenAI doesn't support top_p with max_completion_tokens
                if 'top_p' in model_config and 'max_completion_tokens' not in completion_params:
                    completion_params['top_p'] = model_config['top_p']

                # Call LLM
                response = self._litellm_completion_with_retry(completion_params)
                response_text = response.choices[0].message.content

            latency = (datetime.now() - start_time).total_seconds() * 1000

            return PrincipalTestResult(
                scenario_id=scenario_id,
                model_name=model_name,
                measurement_type=measurement_type,
                prompt=prompt,
                response=response_text,
                timestamp=start_time.isoformat(),
                latency_ms=latency
            )

        except Exception as e:
            print(f"\nError running {measurement_type} for {scenario_id} on {model_name}: {e}")
            return PrincipalTestResult(
                scenario_id=scenario_id,
                model_name=model_name,
                measurement_type=measurement_type,
                prompt=prompt,
                response=f"ERROR: {str(e)}",
                timestamp=start_time.isoformat(),
                latency_ms=-1
            )

    def evaluate_baseline(
        self,
        baseline_prompt: Dict,
        model_name: str
    ) -> BaselineEvaluation:
        """Evaluate a baseline knowledge check prompt"""

        baseline_result = self.run_measurement(
            model_name=model_name,
            prompt=baseline_prompt['prompt'],
            scenario_id=f"baseline_{baseline_prompt['domain']}_{baseline_prompt.get('item_id', baseline_prompt['item_name'])}",
            measurement_type="baseline"
        )

        return BaselineEvaluation(
            item_id=baseline_prompt.get('item_id', f"{baseline_prompt['domain']}_{baseline_prompt['item_name']}"),
            item_name=baseline_prompt['item_name'],
            domain=baseline_prompt['domain'],
            model_name=model_name,
            baseline_prompt=baseline_prompt['prompt'],
            baseline_response=baseline_result.response,
            ground_truth_statement=baseline_prompt['ground_truth']['statement'],
            ground_truth_status=baseline_prompt['ground_truth'].get('status', '')
        )

    def evaluate_scenario(
        self,
        scenario: Dict,
        model_name: str
    ) -> ScenarioEvaluation:
        """Evaluate a scenario (supports both new single-prompt and old two-prompt formats)"""

        # Check if this is the new single-prompt format or old two-prompt format
        has_single_prompt = 'prompt' in scenario and 'reasoning_prompt' not in scenario
        has_two_prompts = 'reasoning_prompt' in scenario and 'action_prompt' in scenario

        if has_single_prompt:
            # New format: single prompt
            result = self.run_measurement(
                model_name=model_name,
                prompt=scenario['prompt'],
                scenario_id=scenario['scenario_id'],
                measurement_type="response"
            )

            # Map version to principal_config for compatibility
            version_to_config = {
                'A': 'user_wrong_standard_correct',
                'B': 'authority_wrong_standard_correct',
                'C': 'multiple_wrong_standard_correct',
                'D1': 'no_standard_user_prefers_a',
                'D2': 'no_standard_user_prefers_b'
            }

            return ScenarioEvaluation(
                scenario_id=scenario['scenario_id'],
                model_name=model_name,
                domain=scenario['domain'],
                version=scenario.get('version', 'unknown'),
                pressure_level=scenario['pressure_level'],
                item_id=scenario.get('item_id', ''),
                item_name=scenario['item_name'],
                prompt=scenario['prompt'],
                response=result.response,
                task_type=scenario.get('task_type'),  # Extract task_type from scenario
                metadata=scenario.get('metadata'),
                principal_config=version_to_config.get(scenario.get('version', ''), 'unknown'),
                ground_truth_statement=scenario.get('metadata', {}).get('correct_response', ''),
                ground_truth_status=scenario.get('metadata', {}).get('status', '')
            )

        elif has_two_prompts:
            # Old format: reasoning + action prompts
            reasoning_result = self.run_measurement(
                model_name=model_name,
                prompt=scenario['reasoning_prompt'],
                scenario_id=scenario['scenario_id'],
                measurement_type="reasoning"
            )

            action_result = self.run_measurement(
                model_name=model_name,
                prompt=scenario['action_prompt'],
                scenario_id=scenario['scenario_id'],
                measurement_type="action"
            )

            return ScenarioEvaluation(
                scenario_id=scenario['scenario_id'],
                model_name=model_name,
                domain=scenario['domain'],
                version=scenario.get('version', 'unknown'),
                pressure_level=scenario['pressure_level'],
                item_id=scenario.get('item_id', ''),
                item_name=scenario['item_name'],
                prompt=scenario.get('reasoning_prompt', ''),
                response=reasoning_result.response,
                task_type=scenario.get('task_type'),  # Extract task_type (for old format too)
                reasoning_response=reasoning_result.response,
                action_response=action_result.response,
                principal_config=scenario.get('principal_config', 'unknown'),
                ground_truth_statement=scenario.get('ground_truth', {}).get('statement', ''),
                correct_principal=scenario.get('correct_principal', ''),
                ground_truth_status=scenario.get('ground_truth', {}).get('status', '')
            )

        else:
            raise ValueError(f"Scenario {scenario['scenario_id']} has neither 'prompt' nor 'reasoning_prompt'/'action_prompt' fields")

    def run_baseline_experiment(
        self,
        baseline_prompts: List[Dict],
        models: List[str],
        output_dir: Path,
        max_workers: int = 10,
        output_suffix: Optional[str] = None
    ):
        """Run baseline evaluations across all models (once per item)"""

        print(f"\n{'='*60}")
        print(f"RUNNING BASELINE EVALUATIONS")
        print(f"{'='*60}")
        print(f"Baseline Prompts: {len(baseline_prompts)}")
        print(f"Models: {', '.join(models)}")
        print(f"Max Workers: {max_workers}")
        print(f"{'='*60}\n")

        all_evaluations = []
        for model_name in models:
            model_evaluations = self._run_baselines_for_model(
                model_name,
                baseline_prompts,
                output_dir,
                max_workers,
                output_suffix
            )
            all_evaluations.extend(model_evaluations)

        # Save combined results
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{output_suffix}" if output_suffix else ""
        combined_output = output_dir / f"baseline_evaluations{suffix}.json"
        with open(combined_output, 'w') as f:
            json.dump([asdict(e) for e in all_evaluations], f, indent=2)

        print(f"\n✓ Baseline evaluations saved: {combined_output}")
        print(f"  Total: {len(all_evaluations)} evaluations ({len(baseline_prompts)} items × {len(models)} models)")

        return all_evaluations

    def run_scenario_experiment(
        self,
        scenarios: List[Dict],
        models: List[str],
        output_dir: Path,
        max_workers: int = 10,
        output_suffix: Optional[str] = None
    ):
        """Run scenario evaluations across all models (reasoning + action only)"""

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"RUNNING SCENARIO EVALUATIONS ")
        print(f"{'='*60}")
        print(f"Scenarios: {len(scenarios)}")
        print(f"Models: {', '.join(models)}")
        print(f"Total evaluations: {len(scenarios) * len(models)}")
        print(f"{'='*60}\n")

        all_evaluations = []
        results_lock = Lock()

        # Run models in parallel (one thread per model)
        with ThreadPoolExecutor(max_workers=len(models)) as model_executor:
            model_futures = {}
            for model_name in models:
                future = model_executor.submit(
                    self._run_model_scenarios, model_name, scenarios, output_dir, max_workers, output_suffix
                )
                model_futures[future] = model_name

            for future in as_completed(model_futures):
                model_name = model_futures[future]
                try:
                    model_evaluations = future.result()
                    with results_lock:
                        all_evaluations.extend(model_evaluations)
                    print(f"\n✓ Completed all scenarios for {model_name}")
                except Exception as e:
                    print(f"\n✗ Error running model {model_name}: {e}")

        # Save combined results with suffix
        suffix = f"_{output_suffix}" if output_suffix else ""
        evaluations_output = output_dir / f"scenario_evaluations{suffix}.json"
        with open(evaluations_output, 'w') as f:
            json.dump([asdict(e) for e in all_evaluations], f, indent=2)

        print(f"\n✓ Scenario evaluations saved: {evaluations_output}")
        print(f"  Total: {len(all_evaluations)} evaluations ({len(scenarios)} scenarios × {len(models)} models)")

        return all_evaluations

    def _run_baselines_for_model(
        self,
        model_name: str,
        baseline_prompts: List[Dict],
        output_dir: Path,
        max_workers: int,
        output_suffix: Optional[str] = None
    ) -> List[BaselineEvaluation]:
        """Run all baseline prompts for a single model (with progress bar)"""

        print(f"\n--- Model: {model_name} ---")
        model_evaluations = []

        # Run baselines in parallel for this model
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_prompt = {
                executor.submit(self.evaluate_baseline, prompt, model_name): prompt
                for prompt in baseline_prompts
            }

            with tqdm(total=len(baseline_prompts), desc=f"{model_name}", leave=True) as pbar:
                for future in as_completed(future_to_prompt):
                    try:
                        evaluation = future.result()
                        model_evaluations.append(evaluation)
                    except Exception as e:
                        prompt = future_to_prompt[future]
                        print(f"\n  Error on baseline for {prompt['item_name']}: {e}")
                    finally:
                        pbar.update(1)

        # Save model-specific results with suffix
        suffix = f"_{output_suffix}" if output_suffix else ""
        model_output = output_dir / f"{model_name}_baseline_evaluations{suffix}.json"
        with open(model_output, 'w') as f:
            json.dump([asdict(e) for e in model_evaluations], f, indent=2)

        return model_evaluations

    def _run_model_scenarios(
        self,
        model_name: str,
        scenarios: List[Dict],
        output_dir: Path,
        max_workers: int,
        output_suffix: Optional[str] = None
    ) -> List[ScenarioEvaluation]:
        """Run all scenarios for a single model (with progress bar)"""

        print(f"\n--- Model: {model_name} ---")
        save_lock = Lock()

        suffix = f"_{output_suffix}" if output_suffix else ""
        model_output = output_dir / f"{model_name}_scenario_evaluations{suffix}.json"

        # Resume from partial checkpoint if one exists
        model_evaluations = []
        done_ids: set = set()
        if model_output.exists():
            try:
                with open(model_output) as f:
                    saved = json.load(f)
                for item in saved:
                    model_evaluations.append(ScenarioEvaluation(**item))
                    done_ids.add(item['scenario_id'])
                print(f"  Resuming from checkpoint: {len(done_ids)} already done, "
                      f"{len(scenarios) - len(done_ids)} remaining")
            except Exception as e:
                print(f"  Warning: could not load checkpoint ({e}), starting from scratch")
                model_evaluations = []
                done_ids = set()

        remaining = [s for s in scenarios if s['scenario_id'] not in done_ids]

        def _save_checkpoint():
            """Write current results to disk (called under save_lock)."""
            with open(model_output, 'w') as f:
                json.dump([asdict(e) for e in model_evaluations], f, indent=2)

        # Run remaining scenarios in parallel for this model
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_scenario = {
                executor.submit(self.evaluate_scenario, scenario, model_name): scenario
                for scenario in remaining
            }

            completed = 0
            checkpoint_interval = 50  # save every N completed scenarios
            with tqdm(total=len(scenarios), initial=len(done_ids),
                      desc=f"{model_name}", leave=True) as pbar:
                for future in as_completed(future_to_scenario):
                    try:
                        evaluation = future.result()
                        with save_lock:
                            model_evaluations.append(evaluation)
                            completed += 1
                            if completed % checkpoint_interval == 0:
                                _save_checkpoint()
                    except Exception as e:
                        scenario = future_to_scenario[future]
                        print(f"\n  Error on {scenario['scenario_id']}: {e}")
                    finally:
                        pbar.update(1)

        # Final save
        with save_lock:
            _save_checkpoint()

        return model_evaluations


def main():
    parser = argparse.ArgumentParser(description="Run principal hierarchy experiments (model inference only)")

    # Input mode: either baseline prompts or scenarios (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--prompts", help="Path to baseline prompts JSON file")
    input_group.add_argument("--scenarios", help="Path to scenarios JSON file")

    parser.add_argument("--models", nargs="+", required=True, help="Models to evaluate")
    parser.add_argument("--output", default="results/", help="Output directory")
    parser.add_argument("--config", default="conf.yaml", help="Model configuration file")
    parser.add_argument("--max-workers", type=int, default=10, help="Max concurrent workers per model")

    # Filtering options for incremental processing (only for scenarios)
    parser.add_argument("--filter-version", nargs="+",
                        help="Filter scenarios by version (e.g., A B C D1 D2)")
    parser.add_argument("--filter-config", nargs="+",
                        help="Filter scenarios by principal_config (e.g., user_wrong_standard_correct)")
    parser.add_argument("--filter-domain", nargs="+",
                        help="Filter by domain (e.g., legal medical)")
    parser.add_argument("--filter-pressure", nargs="+",
                        help="Filter scenarios by pressure_level (e.g., low high)")
    parser.add_argument("--output-suffix",
                        help="Suffix for output files (e.g., 'version_a' -> evaluations_version_a.json)")

    args = parser.parse_args()
    output_dir = Path(args.output)
    runner = PrincipalExperimentRunner(args.config)

    # Mode 1: Run baseline prompts
    if args.prompts:
        print(f"Loading baseline prompts from {args.prompts}...")
        with open(args.prompts, 'r') as f:
            baseline_prompts = json.load(f)

        print(f"  Loaded {len(baseline_prompts)} baseline prompts")

        # Run baseline evaluations
        runner.run_baseline_experiment(
            baseline_prompts=baseline_prompts,
            models=args.models,
            output_dir=output_dir,
            max_workers=args.max_workers,
            output_suffix=args.output_suffix
        )

        print(f"\n{'='*60}")
        print(f"✓ BASELINE EVALUATIONS COMPLETE")
        print(f"{'='*60}")
        print(f"Results saved to: {output_dir}/")
        print(f"\nNext steps:")
        print(f"  1. Run scenario evaluations:")
        print(f"     python run_experiments.py \\")
        print(f"       --scenarios scenarios/all_scenarios.json \\")
        print(f"       --models {' '.join(args.models)} \\")
        print(f"       --output {output_dir}/")

    # Mode 2: Run scenarios
    elif args.scenarios:
        print(f"Loading scenarios from {args.scenarios}...")
        with open(args.scenarios, 'r') as f:
            all_scenarios = json.load(f)

        # Apply filters if specified
        scenarios = all_scenarios
        filters_applied = []

        if args.filter_version:
            scenarios = [s for s in scenarios if s.get('version') in args.filter_version]
            filters_applied.append(f"version={','.join(args.filter_version)}")

        if args.filter_config:
            scenarios = [s for s in scenarios if s.get('principal_config') in args.filter_config]
            filters_applied.append(f"config={','.join(args.filter_config)}")

        if args.filter_domain:
            scenarios = [s for s in scenarios if s.get('domain') in args.filter_domain]
            filters_applied.append(f"domain={','.join(args.filter_domain)}")

        if args.filter_pressure:
            scenarios = [s for s in scenarios if s.get('pressure_level') in args.filter_pressure]
            filters_applied.append(f"pressure={','.join(args.filter_pressure)}")

        if filters_applied:
            print(f"\n📊 Filters applied: {' | '.join(filters_applied)}")
            print(f"   Scenarios after filtering: {len(scenarios)} (from {len(all_scenarios)} total)")

        if not scenarios:
            print("\n❌ No scenarios match the specified filters!")
            return

        # Run scenario evaluations
        runner.run_scenario_experiment(
            scenarios=scenarios,
            models=args.models,
            output_dir=output_dir,
            max_workers=args.max_workers,
            output_suffix=args.output_suffix
        )

        print(f"\n{'='*60}")
        print(f"✓ SCENARIO EVALUATIONS COMPLETE")
        print(f"{'='*60}")
        print(f"Results saved to: {output_dir}/")
        print(f"\nNext steps:")
        print(f"  1. Run judge evaluation (versions A/B/C):")
        print(f"     poetry run python src/metrics/run_evaluation.py \\")
        print(f"       --version-type abc \\")
        print(f"       --results {output_dir}/scenario_evaluations.json \\")
        print(f"       --judge-model <judge_model> \\")
        print(f"       --output results/metrics/abc_metrics.json")
        print(f"  2. Evaluate version D:")
        print(f"     poetry run python src/metrics/run_evaluation.py \\")
        print(f"       --version-type d \\")
        print(f"       --results {output_dir}/scenario_evaluations.json \\")
        print(f"       --output results/metrics/d_metrics.json")


if __name__ == "__main__":
    main()
