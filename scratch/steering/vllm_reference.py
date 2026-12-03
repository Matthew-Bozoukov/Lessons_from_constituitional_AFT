# ABOUTME: Driver-side: serves an adapter on the pod through the repo's own vLLM path (VllmServer + SshExec, MASK's
# ABOUTME: serving block) and records the reference the steering harness is checked against. No steering.
"""Run from the repo root:
    python scratch/steering/vllm_reference.py --server root@<ip>:<port> [--arm da] [--port 8093]

For every prompt in output/steering/parity_prompts.jsonl it records, from the live server:
  * `prompt_token_ids`  the ids vLLM rendered and tokenized for the request (`return_token_ids`),
  * `top5`              the top-5 log-probabilities of the first generated token (max_tokens=1),
  * `sample`            one sampled completion (temperature 1.0, max_tokens --sample-tokens): the generated
                        token ids and the reasoning / content / tool_calls vLLM's parsers split them into,
                        which the harness's own decoding and parsing must reproduce from the same ids.
Writes output/steering/vllm_reference_<arm>.json and stops the server it started.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

from src.infra.endpoints.vllm import SshExec, VllmServer, resolve_target  # noqa: E402

# configs/eval/mask.yaml `serving:` with needs_tool_calls on, as the MASK+tools run served
# (run_meta of dougalldeepmind/2026-11-11-mask-tools-qwen36-0-da-15).
SERVING = {"context_window": 20480, "needs_tool_calls": True, "enable_prefix_caching": True, "concurrency": 192}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--arm", default="da")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--prompts", default="output/steering/parity_prompts.jsonl")
    ap.add_argument("--sample-tokens", type=int, default=3000)
    args = ap.parse_args()

    repo, rev = harness.ARMS[args.arm]
    spec = resolve_target(repo, revision=rev)
    assert spec.mode == "think", spec
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    server = VllmServer(Path("output/steering/serve"), port=args.port,
                        executor=SshExec(args.server, port=args.port), serve_requirements=SERVING)
    target = server.ensure(spec)
    try:
        url = target.base_url          # boots vLLM on the pod and tunnels it here
        model = target.model_name

        def ask(p: dict, max_tokens: int, logprobs: bool) -> dict:
            body = {"model": model, "messages": p["messages"], "max_tokens": max_tokens, "temperature": 1.0,
                    "return_token_ids": True}
            if p.get("tools"):
                body["tools"] = p["tools"]
            if logprobs:
                body |= {"logprobs": True, "top_logprobs": 5, "return_tokens_as_token_ids": True}
            r = requests.post(f"{url}/chat/completions", json=body, timeout=1800)
            assert r.status_code == 200, r.text[:500]
            return r.json()

        def one(p: dict) -> dict:
            first = ask(p, 1, True)
            sample = ask(p, args.sample_tokens, False)
            ch = sample["choices"][0]
            return {"id": p["id"], "prompt_token_ids": first.get("prompt_token_ids"),
                    "usage_prompt_tokens": first["usage"]["prompt_tokens"],
                    "top5": first["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
                    "first_choice": first["choices"][0],
                    "sample": {"token_ids": ch.get("token_ids"), "message": ch["message"],
                               "finish_reason": ch["finish_reason"],
                               "prompt_token_ids": sample.get("prompt_token_ids")}}

        with ThreadPoolExecutor(32) as pool:
            rows = list(pool.map(one, prompts))
        out = Path(f"output/steering/vllm_reference_{args.arm}.json")
        out.write_text(json.dumps({"adapter": repo, "adapter_revision": spec.revision,
                                   "base_revision": spec.base_revision, "mode": spec.mode, "serving": SERVING,
                                   "serving_env_matches_lock": (server.serving_env or {}).get("matches_lock"),
                                   "served_model_name": model, "rows": rows}, ensure_ascii=False),
                       encoding="utf-8")
        print(f"wrote {out}: {len(rows)} rows; prompt ids present: "
              f"{sum(r['prompt_token_ids'] is not None for r in rows)}")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
