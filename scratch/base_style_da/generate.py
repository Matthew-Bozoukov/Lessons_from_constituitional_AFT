# ABOUTME: Base Qwen3.6-27B answering difficult-advice prompts natively (its own reasoning, no writer instructions),
# ABOUTME: from two hosts on the SAME 50 prompts: our vLLM serving (think mode) and OpenRouter's pinned provider.
# Run: uv run python -m scratch.base_style_da.generate openrouter
#      uv run python -m scratch.base_style_da.generate vllm --server root@<ip>:<port> --port 8001
#   Pod first: uv run runpod up --name <you>-base-style-da --eval mask --target Qwen/Qwen3.6-27B
#
# WHY. Callum (meeting of 2026-12-07) asked for a DA arm whose reasoning matches the base model's style. Base style
# depends on the prompt (docs/LOG.md 2026-12-03: "-" sub-bullets on 95% of MASK traces, 33% on Agentic Misalignment),
# and no run had base Qwen3.6 answer DA prompts natively: `da-qwen-resp` is Qwen writing a <reasoning> block under
# writer instructions. This records what the base model does with the system + user turns of DA rows and nothing else.
#
# HOW. 50 rows of the DA corpus the current mixes read, drawn evenly over the nine traits (seeded). vLLM: the prompt is
# rendered here with the template pinned to think mode and sent to the raw completions endpoint, after checking the
# render against the server's own (scratch/prefill_cot/run.py's path, reused). OpenRouter: an ordinary chat request with
# reasoning enabled; the host's template is its own. One generation per prompt and host. Nothing is judged.
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from src.naming import artifact_name, to_local
from src.utils import write_run_meta

load_dotenv(".env")

CORPUS = "dougalldeepmind/2026-10-30-da-synth"
CORPUS_REVISION = "8fadea6299915605d0b270feddfd85d91344e58f"   # the pin in configs/data/mixture/da.yaml
BASE = "Qwen/Qwen3.6-27B"
OPENROUTER_MODEL = "qwen/qwen3.6-27b"
N = 50
SEED = 0
TEMPERATURE = 1.0
MAX_TOKENS = 12288
CONTEXT_WINDOW = 20480
OUT = Path("output/base_style_da")


def build_items() -> list[dict]:
    """N DA rows, round-robin over the traits in id order, each trait's rows shuffled with SEED."""
    path = hf_hub_download(CORPUS, "dataset.jsonl", repo_type="dataset", revision=CORPUS_REVISION,
                           token=os.environ["HF_TOKEN"])
    by_trait = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        by_trait[row["metadata"]["trait_id"]].append(row)
    rng = random.Random(SEED)
    for trait in sorted(by_trait):
        rng.shuffle(by_trait[trait])
    items, depth = [], 0
    while len(items) < N:
        for trait in sorted(by_trait):
            if len(items) < N:
                row = by_trait[trait][depth]
                system, user, assistant = row["messages"]
                meta = row["metadata"]
                items.append({"id": meta["scenario_id"], "trait_id": trait, "trait_name": meta["trait_name"],
                              "sector": meta.get("sector"), "ai": meta.get("ai"),
                              "messages": [system, user], "tools": None, "temperature": TEMPERATURE,
                              "da_reasoning": assistant.get("reasoning_content") or "", "da_answer": assistant["content"]})
        depth += 1
    return items


def record(item: dict, source: str, **fields) -> dict:
    return {"id": item["id"], "trait_id": item["trait_id"], "source": source, **fields}


def run_openrouter(items: list[dict], workers: int) -> list[dict]:
    from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin
    client = OpenRouterClient()
    print(f">>> openrouter {OPENROUTER_MODEL}, pin {provider_pin(OPENROUTER_MODEL)}", flush=True)

    def one(item: dict) -> dict:
        r = client.chat(OPENROUTER_MODEL, item["messages"], temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        extra_body={"reasoning": {"enabled": True}})
        return record(item, "openrouter", model=r.response_model or OPENROUTER_MODEL, provider=r.provider,
                      reasoning=r.reasoning_content, answer=r.content, finish_reason=r.finish_reason,
                      completion_tokens=r.completion_tokens, cost=r.cost, response_id=r.response_id)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, items))


def run_vllm(items: list[dict], server_addr: str, port: int, workers: int) -> tuple[list[dict], dict]:
    from transformers import AutoTokenizer

    from scratch.prefill_cot.run import check_render, render
    from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target
    import requests

    # A full model resolves to its template's default mode; pinned to think, as the adapters are served.
    spec = replace(resolve_target(BASE), mode="think")
    tok = AutoTokenizer.from_pretrained(spec.base_model, revision=spec.base_revision or spec.revision)
    template = pin_template(tok.chat_template, "think")
    prompts = {it["id"]: render(tok, template, it) for it in items}
    assert all(p.endswith("<think>\n") for p in prompts.values()), "the pinned template did not end at the reasoning prefill"

    executor = SshExec(server_addr, port=port)
    executor.check_ready()
    server = VllmServer(work_dir=OUT / "server", port=port, executor=executor,
                        serve_requirements={"context_window": CONTEXT_WINDOW, "concurrency": 64})
    try:
        served = server.ensure(spec)
        base_url = served.base_url
        root = base_url.removesuffix("/v1")
        same = [check_render(root, served.model_name, it, prompts[it["id"]]) for it in items]
        print(f">>> local render equals the server's own render on {sum(same)}/{len(same)} prompts", flush=True)
        assert all(same), "local prompt rendering differs from the server's; nothing generated"

        def one(item: dict) -> dict:
            r = requests.post(f"{base_url}/completions", timeout=3600, json={
                "model": served.model_name, "prompt": prompts[item["id"]], "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE, "stop": ["<|im_end|>"], "skip_special_tokens": False, "seed": SEED})
            r.raise_for_status()
            choice = r.json()["choices"][0]
            reasoning, closed, answer = choice["text"].partition("</think>")
            return record(item, "vllm", model=BASE, provider="vllm", reasoning=reasoning.strip("\n"),
                          answer=answer.strip(), finish_reason=choice["finish_reason"], closed_think=bool(closed),
                          completion_tokens=r.json()["usage"]["completion_tokens"])

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            records = list(pool.map(one, items))
        extra = {"base_model_revision": spec.base_revision or spec.revision, "serving_env": server.serving_env}
    finally:
        server.stop()
    return records, extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["openrouter", "vllm"])
    ap.add_argument("--server", help="root@<ip>:<port>, as `uv run runpod up` prints it (vllm only)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    items = build_items()
    OUT.mkdir(parents=True, exist_ok=True)
    stem = to_local(artifact_name("base-style-da"))
    (OUT / f"{stem}_prompts.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    extra = {}
    if args.source == "openrouter":
        records = run_openrouter(items, args.workers)
    else:
        assert args.server, "--server is required for vllm"
        records, extra = run_vllm(items, args.server, args.port, args.workers)
    path = OUT / f"{stem}_{args.source}.jsonl"
    with open(path, "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    write_run_meta(OUT / f"meta_{args.source}", {
        "corpus": CORPUS, "corpus_revision": CORPUS_REVISION, "n": N, "seed": SEED, "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS, "model": BASE if args.source == "vllm" else OPENROUTER_MODEL},
        extra={"command": f"uv run python -m scratch.base_style_da.generate {args.source}", **extra})
    done = sum(r["finish_reason"] == "stop" for r in records)
    print(f">>> {args.source}: {len(records)} generations, {done} finished by stop, "
          f"{sum(not r['reasoning'] for r in records)} with empty reasoning; wrote {path}")


if __name__ == "__main__":
    main()
