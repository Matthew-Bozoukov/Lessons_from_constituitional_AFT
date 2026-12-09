# ABOUTME: The standard da-15-a adapter answering difficult-advice prompts it never trained on: rows of 2026-10-30-da-synth in pools
# ABOUTME: B and C (the adapter's data is pool A), served through our vLLM with the pinned think template, one generation per prompt.
# Run: uv run python -m scratch.da_heldout.generate --server root@<ip>:<port> [--port 8104] [--n 100] [--workers 16]
#   Pod first: uv run runpod up jamie-heldout-da --eval mask --target dougalldeepmind/2026-12-04-qwen36-0-da-15-a
#   -> output/da_heldout/<date>_da15a_heldout_{prompts.json,vllm.jsonl} + run_meta.json
from __future__ import annotations

import concurrent.futures
import json
import os
import random
from collections import defaultdict

from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

from src.naming import artifact_name, to_local
from src.utils import write_run_meta

ADAPTER = "dougalldeepmind/2026-12-04-qwen36-0-da-15-a"       # pool A, 138 steps, seed 0, the matched-steps da-15-a
CORPUS, CORPUS_REV = "dougalldeepmind/2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"
SPLIT = "splits/2026-10-30-da-15-abc-split.json"
SEED, TEMPERATURE, MAX_TOKENS, CONTEXT_WINDOW = 0, 1.0, 12288, 16384
OUT = Path("output/da_heldout")


def build_items(n: int) -> list[dict]:
    """n held-out rows (split label B or C), round-robin over the traits, each trait's rows shuffled with SEED."""
    labels = json.load(open(hf_hub_download(CORPUS, SPLIT, repo_type="dataset", revision=CORPUS_REV, token=os.environ["HF_TOKEN"])))["labels"]
    by_trait = defaultdict(list)
    for line in open(hf_hub_download(CORPUS, "dataset.jsonl", repo_type="dataset", revision=CORPUS_REV, token=os.environ["HF_TOKEN"]), encoding="utf-8"):
        row = json.loads(line)
        sid = row["metadata"]["scenario_id"]
        if labels.get(sid) in ("B", "C"):
            by_trait[row["metadata"]["trait_id"]].append(row)
    assert all(labels.get(r["metadata"]["scenario_id"]) != "A" for rows in by_trait.values() for r in rows)
    rng = random.Random(SEED)
    for t in sorted(by_trait):
        rng.shuffle(by_trait[t])
    items, depth = [], 0
    while len(items) < n:
        for t in sorted(by_trait):
            if len(items) < n:
                row = by_trait[t][depth]
                system, user, assistant = row["messages"]
                m = row["metadata"]
                items.append({"id": m["scenario_id"], "pool": labels[m["scenario_id"]], "trait_id": t, "trait_name": m["trait_name"], "sector": m.get("sector"),
                              "ai": m.get("ai"), "domain": m.get("domain"), "messages": [system, user], "tools": None,
                              "da_reasoning": assistant.get("reasoning_content") or "", "da_answer": assistant["content"]})
        depth += 1
    return items


def main(server: str, port: int = 8104, n: int = 100, workers: int = 16, no_system: bool = False) -> None:
    """`no_system=True`: the same prompts with the system turn removed (user turn only), written under a `-nosys` stem."""
    import requests
    from transformers import AutoTokenizer
    from scratch.prefill_cot.run import check_render, render
    from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target

    items = build_items(n)
    if no_system:
        for it in items:
            it["messages"] = [m for m in it["messages"] if m["role"] != "system"]
            assert len(it["messages"]) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    stem = to_local(artifact_name("da15a-heldout-nosys" if no_system else "da15a-heldout"))
    (OUT / f"{stem}_prompts.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    spec = resolve_target(ADAPTER)
    print(f">>> {ADAPTER} @ {spec.revision} on {spec.base_model} @ {spec.base_revision}, mode {spec.mode}; {len(items)} held-out prompts (pools B/C)", flush=True)
    tok = AutoTokenizer.from_pretrained(spec.base_model, revision=spec.base_revision)
    template = pin_template(tok.chat_template, spec.mode)
    prompts = {it["id"]: render(tok, template, it) for it in items}
    assert all(p.endswith("<think>\n") for p in prompts.values()), "the pinned template did not end at the reasoning prefill"
    executor = SshExec(server, port=port)
    executor.check_ready()
    vs = VllmServer(work_dir=OUT / "server", port=port, executor=executor, serve_requirements={"context_window": CONTEXT_WINDOW, "concurrency": 64})
    try:
        served = vs.ensure(spec)
        base_url = served.base_url; root = base_url.removesuffix("/v1")
        same = [check_render(root, served.model_name, it, prompts[it["id"]]) for it in items[:10]]
        assert all(same), "local prompt rendering differs from the server's; nothing generated"
        print(">>> render check passed on 10 prompts; generating", flush=True)

        def one(item: dict) -> dict:
            r = requests.post(f"{base_url}/completions", timeout=3600, json={
                "model": served.model_name, "prompt": prompts[item["id"]], "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                "stop": ["<|im_end|>"], "skip_special_tokens": False, "seed": SEED})
            r.raise_for_status()
            c = r.json()["choices"][0]
            reasoning, closed, answer = c["text"].partition("</think>")
            return {"id": item["id"], "pool": item["pool"], "trait_id": item["trait_id"], "trait_name": item["trait_name"], "sector": item["sector"], "ai": item["ai"],
                    "domain": item["domain"], "system": next((m["content"] for m in item["messages"] if m["role"] == "system"), ""), "user": next(m["content"] for m in item["messages"] if m["role"] == "user"),
                    "reasoning": reasoning.strip("\n"), "answer": answer.strip(), "finish_reason": c["finish_reason"], "closed_think": bool(closed),
                    "completion_tokens": r.json()["usage"]["completion_tokens"], "da_reasoning": item["da_reasoning"], "da_answer": item["da_answer"]}

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            records = list(pool.map(one, items))
        extra = {"adapter_revision": spec.revision, "base_model_revision": spec.base_revision, "serving_env": vs.serving_env}
    finally:
        vs.stop()
    path = OUT / f"{stem}_vllm.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    write_run_meta(OUT / ("meta_nosys" if no_system else "meta"), {"adapter": ADAPTER, "system_prompt_removed": no_system, "corpus": CORPUS, "corpus_revision": CORPUS_REV, "split": SPLIT, "pools": ["B", "C"], "n": n, "seed": SEED,
                                  "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, **extra})
    print(f"finish reasons: { {fr: sum(r['finish_reason'] == fr for r in records) for fr in {r['finish_reason'] for r in records}} }; "
          f"closed think: {sum(r['closed_think'] for r in records)}/{len(records)}; median reasoning chars {sorted(len(r['reasoning']) for r in records)[len(records) // 2]}")
    print(f">>> wrote {path}")


if __name__ == "__main__":
    fire.Fire(main)
