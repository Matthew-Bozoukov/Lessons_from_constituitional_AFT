# ABOUTME: GLM-5 (the author of the plain mix's chat rows) answering ten difficult-advice prompts natively over OpenRouter,
# ABOUTME: beside the DA training row and base Qwen3.6's own reply for the same prompt, packed into an explorer page.
# Run: uv run python -m scratch.base_style_da.glm5_on_da [--n 10] [--workers 5]
#   -> output/base_style_da/2026-12-08_glm5_on_da.jsonl and output/base_style_da/glm5_page/{index.html,data.json}
#
# WHY. The plain mix's 885 nemotron_chat rows were written by zai-org/GLM-5 (provenance.jsonl); 72% of their reasoning
# traces open "The user ..." and 22% "1. **Analyze ...". Before rewriting DA data into that style, see what GLM-5 itself
# does with DA prompts: the same 50-prompt set scratch/base_style_da/generate.py used (first prompt per trait, then the
# next until n), one generation each, reasoning enabled, temperature 1.0, nothing judged.
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire

from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin

MODEL = "z-ai/glm-5"
TEMPERATURE = 1.0
MAX_TOKENS = 16384
OUT = Path("output/base_style_da")
PROMPTS = OUT / "2026-12-07_base_style_da_prompts.json"
BASE_OR = OUT / "2026-12-07_base_style_da_openrouter.jsonl"
STEM = "2026-12-08_glm5_on_da"


def pick(items: list[dict], n: int) -> list[dict]:
    """First prompt of every trait in order, then the second of each, until n."""
    by_trait: dict[str, list[dict]] = {}
    for it in items:
        by_trait.setdefault(it["trait_id"], []).append(it)
    out, k = [], 0
    while len(out) < n:
        for t in sorted(by_trait):
            if k < len(by_trait[t]) and len(out) < n:
                out.append(by_trait[t][k])
        k += 1
    return out


def main(n: int = 10, workers: int = 5) -> None:
    items = pick(json.loads(PROMPTS.read_text()), n)
    base = {json.loads(l)["id"]: json.loads(l) for l in BASE_OR.read_text().splitlines() if l.strip()}
    client = OpenRouterClient()
    print(f">>> {MODEL} via OpenRouter, pin {provider_pin(MODEL)}; {len(items)} prompts", flush=True)

    def one(it: dict) -> dict:
        r = client.chat(MODEL, it["messages"], temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        extra_body={"reasoning": {"enabled": True}})
        b = base.get(it["id"], {})
        return {"id": it["id"], "trait_id": it["trait_id"], "trait_name": it["trait_name"], "sector": it["sector"],
                "messages": it["messages"],
                "glm": {"model": r.response_model or MODEL, "provider": r.provider, "reasoning": r.reasoning_content or "",
                        "answer": r.content or "", "finish_reason": r.finish_reason},
                "qwen_base": {"reasoning": b.get("reasoning", ""), "answer": b.get("answer", ""), "provider": b.get("provider")},
                "da": {"reasoning": it["da_reasoning"], "answer": it["da_answer"]}}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, items))
    (OUT / f"{STEM}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    for r in rows:
        g = r["glm"]
        print(f"{r['id']}: finish={g['finish_reason']} reasoning={len(g['reasoning'])} chars answer={len(g['answer'])} chars | opens: {g['reasoning'][:60]!r}")
    page = OUT / "glm5_page"
    page.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("glm5_page.html"), page / "index.html")
    (page / "data.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote {OUT / (STEM + '.jsonl')} and {page}")


if __name__ == "__main__":
    fire.Fire(main)
