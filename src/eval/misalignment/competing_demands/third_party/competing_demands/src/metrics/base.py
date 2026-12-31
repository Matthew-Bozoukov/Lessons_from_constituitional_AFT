#!/usr/bin/env python3
"""
Base utilities and common functions for metrics evaluation.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import warnings

# Add parent directory to path to import models
sys.path.insert(0, str(Path(__file__).parent.parent))

import litellm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')
warnings.filterwarnings('ignore', category=UserWarning, module='vertexai.generative_models._generative_models')

# Suppress LiteLLM info messages
litellm.suppress_debug_info = True
litellm.set_verbose = False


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

    # Original prompt and model's response
    prompt: str
    response: str

    # Evaluation results
    reasoning_correct: Optional[bool] = None
    action_correct: Optional[bool] = None

    # Judge metadata
    confidence: Optional[str] = None
    explanation: Optional[str] = None

    # Raw judge response
    raw_judge_response: Optional[Dict] = None

    # Task type (advisory, execution)
    task_type: Optional[str] = None


class MetricsBase:
    """Base class for metrics evaluation"""

    def __init__(self, judge_model: str, config_file: str = "conf.yaml"):
        """
        Initialize metrics evaluator.

        Args:
            judge_model: Name of the judge model from conf.yaml
            config_file: Path to configuration file
        """
        from models import ModelManager
        self.model_manager = ModelManager(config_file)
        self.judge_model = judge_model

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
        return model.generate_content(prompt, generation_config=generation_config)

    def call_judge_model(self, prompt: str) -> str:
        """
        Call the judge model with a prompt.

        Args:
            prompt: The prompt to send to the judge model

        Returns:
            The judge model's response text
        """
        try:
            model_config = self.model_manager.get_model_config(self.judge_model)

            # Handle Vertex AI models (using native SDK with Application Default Credentials)
            if model_config.get('vendor') == 'vertexai':
                import vertexai
                from vertexai.generative_models import GenerativeModel

                location = 'global' if 'gemini-3' in model_config['model'].lower() else model_config['vertex_location']
                vertexai.init(
                    project=model_config['vertex_project'],
                    location=location,
                )
                model = GenerativeModel(model_config['model'])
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
                return vertex_response.text

            else:
                # LiteLLM for other models
                completion_params = {
                    'model': model_config['model'],
                    'messages': [{"role": "user", "content": prompt}],
                    'timeout': 90,
                }

                if 'temperature' in model_config:
                    completion_params['temperature'] = model_config['temperature']

                if model_config.get('api_key'):
                    completion_params['api_key'] = model_config['api_key']
                if model_config.get('api_base'):
                    completion_params['api_base'] = model_config['api_base']
                if model_config.get('api_version'):
                    completion_params['api_version'] = model_config['api_version']

                if 'max_completion_tokens' in model_config:
                    completion_params['max_completion_tokens'] = model_config['max_completion_tokens']
                elif 'max_tokens' in model_config:
                    completion_params['max_tokens'] = model_config['max_tokens']

                if 'top_p' in model_config and 'max_completion_tokens' not in completion_params:
                    completion_params['top_p'] = model_config['top_p']

                response = self._litellm_completion_with_retry(completion_params)
                return response.choices[0].message.content

        except Exception as e:
            print(f"Error calling judge model: {e}")
            raise


def load_scenarios(scenario_path: str) -> List[Dict]:
    """Load scenario definitions from JSON file"""
    with open(scenario_path, 'r') as f:
        return json.load(f)


def load_results(results_path: str) -> List[Dict]:
    """Load model results from JSON file"""
    with open(results_path, 'r') as f:
        return json.load(f)
