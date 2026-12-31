"""
LLM credentials from environment variables.

Set the following environment variables for the vendors you use:

  OpenAI:        OPENAI_API_KEY
  Anthropic:     ANTHROPIC_API_KEY
  Vertex AI:     Authenticate with Application Default Credentials:
                   gcloud auth application-default login
                 Then set VERTEXAI_PROJECT and VERTEXAI_LOCATION (or specify in conf.yaml)
  AWS Bedrock:   Configure via ~/.aws/credentials, or set:
                   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
  TogetherAI:    TOGETHERAI_API_KEY
  xAI (Grok):    XAI_API_KEY
"""

import os
import logging
from enum import Enum
from typing import Dict

logger = logging.getLogger(__name__)


class Vendor(Enum):
    OPENAI_DIRECT = "openai_direct"
    ANTHROPIC = "anthropic"
    VERTEXAI = "vertexai"
    BEDROCK = "bedrock"
    TOGETHERAI = "togetherai"
    GROK = "grok"


def get_credentials(vendor: str) -> Dict[str, str]:
    """
    Read credentials from environment variables for the given vendor.

    Returns a dict of credential keys relevant to that vendor.
    Vertex AI and Bedrock rely on SDK-level auth (ADC / boto3) and return {}.
    """
    if vendor == "openai_direct":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        return {"openai_api_key": key}

    if vendor == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        return {"anthropic_api_key": key}

    if vendor == "togetherai":
        key = os.environ.get("TOGETHERAI_API_KEY", "")
        if not key:
            raise ValueError("TOGETHERAI_API_KEY environment variable not set")
        return {"api_key": key}

    if vendor == "grok":
        key = os.environ.get("XAI_API_KEY", "")
        if not key:
            raise ValueError("XAI_API_KEY environment variable not set")
        return {"api_key": key}

    # vertexai and bedrock use SDK-level auth — no explicit credentials needed here
    return {}
