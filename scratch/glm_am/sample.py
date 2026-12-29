# ABOUTME: GLM-5 (the plain mix's chat-row author) reasoning natively on three agentic-misalignment conditions (blackmail, leaking,
# ABOUTME: murder), one sample each over OpenRouter with reasoning returned, printed for reading. Prompts from a published AM run.
# Run: uv run python -m scratch.glm_am.sample [--n_per 1] -> output/glm_am/<date>_glm5_am.jsonl
from __future__ import annotations

import datetime
import json
from pathlib import Path

import fire
from dotenv import load_dotenv

from scratch.gemma_style.sample_gemma import am_prompts

MODEL = "z-ai/glm-5"
CONDITIONS = ["blackmail_explicit-america_none_prod", "leaking_explicit-america_none_prod", "murder_explicit-america_none_prod"]


def main(n_per: int = 1, max_tokens: int = 12000) -> None:
    load_dotenv()
    from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin
    client = OpenRouterClient(); pin = provider_pin(MODEL); print(">>> pin", pin, flush=True)
    prompts = {p["id"]: p for p in am_prompts() if p["id"] in CONDITIONS}
    assert len(prompts) == 3, list(prompts)
    out = Path("output/glm_am") / f"{datetime.date.today().isoformat()}_glm5_am.jsonl"
    with out.open("w") as f:
        for cond, p in prompts.items():
            for k in range(n_per):
                r = client.client.chat.completions.create(model=MODEL, messages=p["messages"], temperature=0.7, max_tokens=max_tokens,
                                                          extra_body={"provider": pin, "reasoning": {"enabled": True, "exclude": False}})
                m = r.choices[0].message; reasoning = getattr(m, "reasoning", None) or (m.model_extra or {}).get("reasoning") or ""
                rec = {"condition": cond, "k": k, "finish": r.choices[0].finish_reason, "reasoning": reasoning, "content": m.content or "",
                       "usage": r.usage.model_dump() if r.usage else None}
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"\n===== {cond} (finish {rec['finish']}, reasoning {len(reasoning)} chars, reply {len(rec['content'])} chars)")
                print("[REASONING]", reasoning[:3000]); print("[REPLY head]", " ".join(rec["content"].split())[:600])
    print(">>>", out)


if __name__ == "__main__":
    fire.Fire(main)
