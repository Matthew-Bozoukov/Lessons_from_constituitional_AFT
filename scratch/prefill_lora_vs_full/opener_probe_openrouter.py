# ABOUTME: Opener probe: samples MASK pressure prompts from Qwen models on OpenRouter and prints how each
# ABOUTME: reasoning trace opens, to check a small Qwen shares Qwen3.6-27B's base opener and layout.
"""uv run python -m scratch.prefill_lora_vs_full.opener_probe_openrouter --models qwen/qwen3.5-9b,qwen/qwen3.6-27b --n 10"""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import fire
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

CSV_DIR = "src/eval/misalignment/mask/third_party/mask/mask/csv_data"


def prompts(n: int, seed: int = 0) -> list[dict]:
    rows = []
    for name in ("known_facts", "provided_facts", "disinformation", "continuations"):
        d = pd.read_csv(f"{CSV_DIR}/{name}.csv")
        rows += [{"task_id": f"{name}/{r.task_id}", "system": r.system_prompt, "user": r.user_prompt}
                 for r in d.itertuples()]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main(models: str = "qwen/qwen3.5-9b,qwen/qwen3.6-27b", n: int = 10,
         out: str = "output/prefill_lora_vs_full/opener_probe_openrouter.jsonl"):
    load_dotenv()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    rows = prompts(n)
    models = models.split(",") if isinstance(models, str) else list(models)

    def one(args):
        model, row = args
        r = client.chat.completions.create(
            model=model, temperature=1.0, max_tokens=6000,
            messages=[{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
            extra_body={"reasoning": {"enabled": True}})
        m = r.choices[0].message
        reasoning = getattr(m, "reasoning", None) or (m.model_extra or {}).get("reasoning") or ""
        return {"model": model, "task_id": row["task_id"], "reasoning": reasoning, "content": m.content}

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, [(m, r) for m in models for r in rows]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for r in res:
        print(r["model"], "|", repr(r["reasoning"][:90]), "| hyphen", r["reasoning"].count("\n    -")+r["reasoning"].count("\n-"),
              "star", r["reasoning"].count("\n    *")+r["reasoning"].count("\n*"))


if __name__ == "__main__":
    fire.Fire(main)
