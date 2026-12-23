# ABOUTME: Prints the OpenRouter key's cumulative usage in USD (GET /api/v1/key), to bracket a run's judge spend.
# ABOUTME: Run: uv run python scratch/prefill_opener_am/openrouter_usage.py   (prints one number; never the key)
import os

import requests
from dotenv import load_dotenv

load_dotenv(".env")
r = requests.get("https://openrouter.ai/api/v1/key", timeout=30,
                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
r.raise_for_status()
data = r.json().get("data", {})
print({"usage_usd": data.get("usage"), "limit_usd": data.get("limit")})
