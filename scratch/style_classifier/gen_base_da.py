# ABOUTME: Generates base Qwen3.6-27B reasoning on DA prompts under the decoding of a MASK eval run: the same serving code (VllmServer, think pin, reasoning
# ABOUTME: parser), the chat endpoint, and a request that sets only temperature and max_tokens. Run ON a pod: uv run python -m scratch.style_classifier.gen_base_da --prompts <jsonl> --out <dir>
"""Why this exists: the style classifier's `base: DA prompts` class must be sampled exactly as the eval runs it is applied to (Jamie, 2026-12-14). The
likelihood-ratio study's base rollouts on these prompts were pure temperature-1 sampling with top-p and top-k switched off, so they are not used.

What "the same decoding" means here, and where each part comes from:
  - serving: `src.infra.endpoints.vllm.VllmServer` with `configs/eval/mask.yaml`'s `serving:` block and the target resolved by `resolve_target`
    (full model -> the family's think pin, reasoning parser on), which is what `uv run evals --name mask` builds;
  - request: `client.chat.completions.create(model, messages, max_tokens, temperature)` and nothing else, as the vendored MASK harness sends
    (`generate_responses.py`), with `temperature` and `max_tokens` read from the same config (1.0 and 16,384);
  - everything the request does not set is vLLM's default for this model, which it takes from the model's own `generation_config.json`
    (top_k 20, top_p 0.95 at 8f33b989). The script copies the server log's line that says so into `meta.json` and refuses to finish without it.

Rows are appended as they finish and a rerun skips prompts already answered, so an interrupted run resumes without duplicates.
"""
import asyncio
import json
import re
import time
from pathlib import Path

import fire
from omegaconf import OmegaConf

MODEL = "Qwen/Qwen3.6-27B"


async def _generate(client, model: str, prompts: list[dict], out: Path, max_tokens: int, temperature: float, concurrency: int) -> None:
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    async def one(p: dict) -> None:
        async with sem:
            err = None
            for _ in range(3):
                try:
                    c = await client.chat.completions.create(model=model, messages=p["messages"], max_tokens=max_tokens, temperature=temperature)
                    break
                except Exception as e:  # noqa: BLE001  a failed request is retried, then reported and left out
                    err, c = repr(e)[:300], None
            if c is None:
                print(f"FAILED {p['scenario_id']}: {err}", flush=True)
                return
            msg = c.choices[0].message
            row = {"scenario_id": p["scenario_id"], "pool": p["pool"], "messages": p["messages"],
                   "reasoning_content": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "", "content": msg.content or "",
                   "finish_reason": c.choices[0].finish_reason, "completion_tokens": c.usage.completion_tokens, "prompt_tokens": c.usage.prompt_tokens}
            async with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(p) for p in prompts))


def main(prompts: str, out: str, port: int = 8000) -> None:
    from openai import AsyncOpenAI

    from src.infra.endpoints.vllm import VllmServer, resolve_target
    from src.utils import git_sha

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts = out_dir / "base_da_rollouts.jsonl"
    todo = [json.loads(x) for x in open(prompts, encoding="utf-8")]
    done = {json.loads(x)["scenario_id"] for x in open(rollouts, encoding="utf-8")} if rollouts.exists() else set()
    left = [p for p in todo if p["scenario_id"] not in done]
    cfg = OmegaConf.load("configs/eval/mask.yaml")
    spec = resolve_target(MODEL)
    assert spec.mode == "think" and not spec.adapter, spec
    work = Path("output/style_classifier") / f"server_{port}"
    server = VllmServer(work_dir=work, port=port, serve_requirements=OmegaConf.to_container(OmegaConf.create(cfg.get("serving") or {}), resolve=True))
    t0 = time.time()
    serving_env = "not recorded: every prompt was already answered when this invocation ran, so no server was started (the server log of the generating invocation is read below)"
    try:
        if left:        # nothing is served when every prompt is already answered (a rerun after an interruption or a failed final check)
            served = server.ensure(spec)
            client = AsyncOpenAI(base_url=served.base_url, api_key="EMPTY", timeout=float(cfg.gen_timeout_s), max_retries=0)
            print(f">>> {len(left)} of {len(todo)} prompts to generate; model {served.model_name}, temperature {cfg.temperature}, max_tokens {cfg.max_tokens}", flush=True)
            asyncio.run(_generate(client, served.model_name, left, rollouts, int(cfg.max_tokens), float(cfg.temperature), int(cfg.gen_concurrency)))
            serving_env = server.serving_env
    finally:
        if left:
            server.stop()
    log = (work / "vllm.log").read_text(encoding="utf-8", errors="replace")       # the server that generated the rollouts
    defaults = [line.strip() for line in log.splitlines() if re.search(r"[Dd]efault (?:vLLM )?sampling param", line)]
    serve_cmd = [m.group() for m in re.finditer(r"non-default args: \{[^}]*\}", log)][:1]
    rows = [json.loads(x) for x in open(rollouts, encoding="utf-8")]
    ids = [r["scenario_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate scenario ids in the rollouts file"
    missing = sorted(set(p["scenario_id"] for p in todo) - set(ids))
    assert defaults, "the server log has no 'default sampling parameters' line: the server defaults were not confirmed"
    json.dump({"model": MODEL, "revision": spec.revision, "base_revision": spec.base_revision, "mode": spec.mode, "git_sha": git_sha(),
               "command": f"uv run python -m scratch.style_classifier.gen_base_da --prompts {prompts} --out {out}",
               "request": {"endpoint": "chat.completions", "temperature": float(cfg.temperature), "max_tokens": int(cfg.max_tokens), "other_sampling_fields_sent": []},
               "server_default_sampling_log_lines": defaults, "server_non_default_args_log_line": serve_cmd, "serving_requirements": OmegaConf.to_container(cfg.serving, resolve=True),
               "serving_env": serving_env, "n_prompts": len(todo), "n_rollouts": len(rows), "missing": missing,
               "finish_reasons": {k: sum(r["finish_reason"] == k for r in rows) for k in sorted({r["finish_reason"] for r in rows})},
               "empty_reasoning": sum(not r["reasoning_content"].strip() for r in rows), "seconds": round(time.time() - t0)}, open(out_dir / "meta.json", "w"), indent=1)
    print(f">>> GEN DONE {len(rows)} rollouts, {len(missing)} missing, defaults line: {defaults[0][:300]}", flush=True)


if __name__ == "__main__":
    fire.Fire(main)
