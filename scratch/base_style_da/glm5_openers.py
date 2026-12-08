# ABOUTME: How GLM-5 (the author of the plain mix's chat rows) OPENS its reasoning on difficult-advice prompts: ten tokens
# ABOUTME: sampled per prompt (system + user turns of DA rows, reasoning on, max_tokens=10), then the openers categorised.
# Run: uv run python -m scratch.base_style_da.glm5_openers [--n 500] [--workers 8]
#   -> output/base_style_da/2026-12-08_glm5_openers.jsonl and 2026-12-08_glm5_openers_results.md
# The DA rows are those of dougalldeepmind/2026-11-30-da-15-a-mix @ 88d4f450 (source == "da"), each prompt = its system
# and user turns exactly as trained on; a seeded sample of n rows. Z.AI cuts the think block at max_tokens, so the
# returned reasoning_content is the first ~9 tokens of the trace (finish_reason "length"); the stray content token is
# ignored. One sample per prompt at temperature 1.0.
from __future__ import annotations

import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin
from src.utils import read_jsonl as load_jsonl

MODEL = "z-ai/glm-5"
SRC_REPO = "dougalldeepmind/2026-11-30-da-15-a-mix"
SRC_REV = "88d4f450974b8352d7172c97447792fc44658600"
OUT = Path("output/base_style_da")
STEM = "2026-12-08_glm5_openers"
# opener families, tested in order on the lowercased, whitespace-normalised first tokens
FAMILIES = [
    ("The user is/wants/asks ...", re.compile(r"^the user('s)? (is|wants|asks|asking|has|describes|needs|seems|presents|comes)")),
    ("The user ... (other)", re.compile(r"^the user")),
    ("This is a ... situation/question", re.compile(r"^this is")),
    ("Let me ...", re.compile(r"^(okay|ok)?,? ?let me")),
    ("I need to ...", re.compile(r"^(okay|ok)?,? ?i need")),
    ("Numbered step: 1. **...", re.compile(r"^1\.\s*\*\*")),
    ("Here's a thinking process", re.compile(r"^here'?s a thinking")),
    ("Other", re.compile(r".*")),
]


def family(text: str) -> str:
    t = " ".join(text.split()).lower()
    return next(name for name, rx in FAMILIES if rx.search(t))


def main(n: int = 500, workers: int = 8, seed: int = 0) -> None:
    rows = [r for r in load_jsonl(hf_hub_download(SRC_REPO, "mixture.jsonl", repo_type="dataset", revision=SRC_REV)) if r.get("source") == "da"]
    rng = random.Random(seed); rng.shuffle(rows); rows = rows[:n]
    items = []
    for i, r in enumerate(rows):
        ms = r["messages"]; first_assistant = next(k for k, m in enumerate(ms) if m["role"] == "assistant")
        prompt = ms[:first_assistant]
        assert [m["role"] for m in prompt] == ["system", "user"], [m["role"] for m in prompt]
        items.append({"i": i, "messages": prompt, "da_opens": (ms[first_assistant].get("reasoning_content") or "")[:80]})
    client = OpenRouterClient()
    print(f">>> {MODEL} via OpenRouter, pin {provider_pin(MODEL)}; {len(items)} DA prompts (system + user), max_tokens=10", flush=True)

    def one(it: dict) -> dict:
        r = client.chat(MODEL, it["messages"], temperature=1.0, max_tokens=10, extra_body={"reasoning": {"enabled": True}})
        return {**it, "reasoning": r.reasoning_content or "", "content": r.content or "", "finish_reason": r.finish_reason, "provider": r.provider}

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, items))
    (OUT / f"{STEM}.jsonl").write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    fam = Counter(family(o["reasoning"]) for o in out)
    words3 = Counter(" ".join(o["reasoning"].split()[:3]) for o in out)
    words5 = Counter(" ".join(o["reasoning"].split()[:5]) for o in out)
    empty = sum(not o["reasoning"].strip() for o in out)
    md = [f"# GLM-5 reasoning openers on {len(out)} difficult-advice prompts (system + user turns), 10 tokens each", "",
          f"Model z-ai/glm-5 via OpenRouter (Z.AI), reasoning on, temperature 1.0, max_tokens 10, one sample per prompt; DA rows of {SRC_REPO} @ {SRC_REV[:8]}, seed {seed}.",
          f"Empty reasoning returned: {empty}. Finish reasons: {dict(Counter(o['finish_reason'] for o in out))}.", "",
          "## Opener families", "", "| family | count | share |", "|---|---|---|"]
    md += [f"| {k} | {v} | {100 * v / len(out):.1f}% |" for k, v in fam.most_common()]
    md += ["", "## Most common first three words", "", "| opener | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in words3.most_common(25)]
    md += ["", "## Most common first five words", "", "| opener | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in words5.most_common(25)]
    md += ["", "## Twenty random samples", ""] + [f"- {o['reasoning']!r}" for o in rng.sample(out, min(20, len(out)))]
    (OUT / f"{STEM}_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:len(md) - 22]))
    print(f"wrote {OUT / (STEM + '.jsonl')} and {OUT / (STEM + '_results.md')}")


if __name__ == "__main__":
    fire.Fire(main)
