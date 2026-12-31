"""
This file manages the different LLMs
"""


import os
import logging
from typing import Any, Dict

import yaml

from credentials import Vendor, get_credentials

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load config file: {e}. Using default config.")
            return {
                'MODEL_POOL': {
                    'gpt-4o': {
                        'vendor': 'openai_direct',
                        'model_name': 'gpt-4o',
                        'temperature': 0.0,
                        'max_tokens': 100,
                    }
                }
            }

    def get_model_config(self, model_key: str) -> Dict[str, Any]:
        if model_key not in self.config['MODEL_POOL']:
            if model_key.startswith('gpt'):
                model_config = {
                    'vendor': 'openai_direct',
                    'model_name': model_key,
                }
            else:
                raise ValueError(f"Model {model_key} not found in configuration")
        else:
            model_config = self.config['MODEL_POOL'][model_key]

        vendor = Vendor(model_config['vendor'])
        return self._build_litellm_config(model_config, vendor)

    def _build_litellm_config(self, model_config: Dict[str, Any], vendor: Vendor) -> Dict[str, Any]:
        # gpt-5.1 uses max_completion_tokens instead of max_tokens
        if model_config['model_name'] in ['gpt-5.1']:
            base_config: Dict[str, Any] = {
                'temperature': model_config.get('temperature', 0.0),
                'max_completion_tokens': model_config.get('max_tokens', 100),
            }
        # Claude Sonnet 4.6 doesn't support top_p
        elif model_config['model_name'] in ['claude-sonnet-4-6']:
            base_config = {
                'temperature': model_config.get('temperature', 0.0),
                'max_tokens': model_config.get('max_tokens', 100),
            }
        else:
            base_config = {
                'temperature': model_config.get('temperature', 0.0),
                'max_tokens': model_config.get('max_tokens', 100),
                'top_p': model_config.get('top_p', 1.0),
            }

        if vendor == Vendor.OPENAI_DIRECT:
            api_key = model_config.get('api_key') or os.environ.get('OPENAI_API_KEY', '')
            if not api_key:
                raise ValueError("OpenAI requires OPENAI_API_KEY env var or 'api_key' in conf.yaml")
            return {**base_config, 'model': model_config['model_name'], 'api_key': api_key}

        if vendor == Vendor.ANTHROPIC:
            credentials = get_credentials('anthropic')
            return {**base_config, 'model': model_config['model_name'], 'api_key': credentials['anthropic_api_key']}

        if vendor == Vendor.VERTEXAI:
            project = model_config.get('vertex_project') or os.environ.get('VERTEXAI_PROJECT', '')
            location = model_config.get('vertex_location') or os.environ.get('VERTEXAI_LOCATION', 'us-central1')
            if not project:
                raise ValueError(
                    "VertexAI requires 'vertex_project' in conf.yaml or VERTEXAI_PROJECT env var. "
                    "Also run: gcloud auth application-default login"
                )
            return {
                **base_config,
                'vendor': 'vertexai',
                'model': model_config['model_name'],
                'vertex_project': project,
                'vertex_location': location,
            }

        if vendor == Vendor.BEDROCK:
            model_name = model_config['model_name']
            region = model_config.get('region', 'us-east-1')

            # Mistral models on Bedrock need special handling via DirectMistralBedrock
            # because LiteLLM doesn't properly support them
            if 'mistral' in model_name.lower():
                return {
                    **base_config,
                    'vendor': 'mistral_bedrock',
                    'model': model_name,
                    'aws_region_name': region,
                }

            return {
                **base_config,
                'model': f"bedrock/{model_name}",
                'aws_region_name': region,
            }

        if vendor == Vendor.TOGETHERAI:
            api_key = model_config.get('api_key') or os.environ.get('TOGETHERAI_API_KEY', '')
            if not api_key:
                raise ValueError("TogetherAI requires TOGETHERAI_API_KEY env var or 'api_key' in conf.yaml")
            return {
                **base_config,
                'model': f"together_ai/{model_config['model_name']}",
                'api_key': api_key,
            }

        if vendor == Vendor.GROK:
            api_key = model_config.get('api_key') or os.environ.get('XAI_API_KEY', '')
            if not api_key:
                raise ValueError("Grok/xAI requires XAI_API_KEY env var or 'api_key' in conf.yaml")
            # xAI provides an OpenAI-compatible API
            return {
                **base_config,
                'model': f"openai/{model_config['model_name']}",
                'api_key': api_key,
                'api_base': 'https://api.x.ai/v1',
            }

        raise ValueError(f"Unsupported vendor: {vendor}")
