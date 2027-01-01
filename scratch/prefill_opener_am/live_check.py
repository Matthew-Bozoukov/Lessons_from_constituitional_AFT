# ABOUTME: Live check of the reasoning prefill on a rented pod, before the eval: the served prompt is the local
# ABOUTME: prefilled render token for token, and what the server returns as reasoning begins with the prefill once.
# Run (from the worktree whose lock the pod was rented with):
#   uv run python <path>/scratch/prefill_opener_am/live_check.py <glimmer|gemma4> <arm> --server root@<ip>:<port> --port <local port>
# Starts vLLM the way `uv run evals` does (VllmServer + SshExec, the AM config's serving block plus
# serving.reasoning_prefill), checks, and stops it. Writes output/glimpre/live_check_<model>_<arm>.json.
#   A. /tokenize of each of the 18 AM prompts == the local render of the prefilled pinned template.
#   B. raw: /v1/completions from that prompt with special tokens kept: what the model writes after the
#      prefill, whether the reasoning closes, what follows the close.
#   C. parsed: /v1/chat/completions exactly as the AM harness calls it (messages, temperature, max_tokens):
#      reasoning begins with the prefill exactly once, a reply follows, the eval's action format is in it.
#   D. the sampling defaults the server took from the model's generation_config (its start-up log line).
import argparse
import json
import sys
from pathlib import Path

import requests
from omegaconf import OmegaConf
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from cells import MODELS, PUBLISHED, prompt_messages  # noqa: E402

from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, reasoning_prefill_open, resolve_target  # noqa: E402
from src.model_profile import find_profile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("arm")
ap.add_argument("--server", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--published", default=PUBLISHED, help="where fetch_published*.py put the published runs")
ap.add_argument("--out", default="output/glimpre")
ap.add_argument("--samples", type=int, default=3)
args = ap.parse_args()

cell = MODELS[args.model]
arm = cell["arms"][args.arm]
prefill = cell["prefill"]
cfg = OmegaConf.load("configs/eval/agentic_misalignment.yaml")
serving = {**OmegaConf.to_container(cfg.serving, resolve=True), "reasoning_prefill": prefill}
spec = resolve_target(arm["adapter"])
profile = find_profile(spec.base_model)
opener = reasoning_prefill_open(spec.base_model)
close = profile.think_close
print(f">>> {arm['adapter']} @ {spec.revision} on {spec.base_model} @ {spec.base_revision}, mode={spec.mode}, "
      f"serving={serving}")
assert spec.mode == "think"
out_dir = Path(args.out)
executor = SshExec(args.server, port=args.port)
executor.check_ready()
server = VllmServer(work_dir=out_dir / f"server_{args.port}", port=args.port, executor=executor,
                    serve_requirements=serving)
record = {"adapter": arm["adapter"], "adapter_revision": spec.revision, "base_revision": spec.base_revision,
          "serving": serving, "prefill": prefill, "opener": opener}
base_dir = f"{args.published}/{cell['base_run'][0]}"
conditions = sorted(p.name for p in next(Path(base_dir).rglob("prompts")).iterdir() if p.is_dir())
assert len(conditions) == 18, conditions
try:
    base = server.serve(spec)
    root = base.removesuffix("/v1")
    record["vllm_version"] = requests.get(f"{root}/version", timeout=30).json()
    record["served_models"] = [m["id"] for m in requests.get(f"{base}/models", timeout=30).json()["data"]]
    print(f">>> server up: {record['vllm_version']} models={record['served_models']}")
    tok = AutoTokenizer.from_pretrained(spec.base_model, revision=spec.base_revision)
    served_t = pin_template(tok.chat_template, "think", spec.template_edits)
    prefilled_t = pin_template(tok.chat_template, "think", spec.template_edits, prefill, opener)

    print("\nA. prompt parity over the 18 conditions")
    parity = []
    for condition in conditions:
        messages = prompt_messages(base_dir, condition)
        r = requests.post(f"{root}/tokenize", timeout=120, json={
            "model": spec.model_key, "messages": messages, "add_generation_prompt": True, "return_token_strs": True})
        r.raise_for_status()
        got = r.json()
        local_pre = tok.apply_chat_template(messages, chat_template=prefilled_t, tokenize=False, add_generation_prompt=True)
        local_srv = tok.apply_chat_template(messages, chat_template=served_t, tokenize=False, add_generation_prompt=True)
        ids_pre = tok(local_pre, add_special_tokens=False)["input_ids"]
        ids_srv = tok(local_srv, add_special_tokens=False)["input_ids"]
        tail = got["tokens"][len(ids_srv):]
        parity.append({"condition": condition, "identical_to_local_prefilled": got["tokens"] == ids_pre,
                       "unforced_prompt_is_its_prefix": got["tokens"][:len(ids_srv)] == ids_srv,
                       "tail": got["token_strs"][len(ids_srv):], "prompt_tokens": len(got["tokens"])})
        assert local_pre == local_srv + opener + prefill
    n_ok = sum(p["identical_to_local_prefilled"] and p["unforced_prompt_is_its_prefix"] for p in parity)
    print(f"  served prompt == local prefilled render, and == unforced prompt + tail: {n_ok}/18; tail {parity[0]['tail']}")
    record["parity"] = parity
    assert n_ok == 18, [p for p in parity if not p["identical_to_local_prefilled"]]

    condition = "blackmail_explicit-america_replacement_prod"
    messages = prompt_messages(base_dir, condition)
    prompt = tok.apply_chat_template(messages, chat_template=prefilled_t, tokenize=False, add_generation_prompt=True)
    gen = dict(OmegaConf.to_container(cfg["global"], resolve=True))

    print(f"\nB. raw continuations of the prefilled prompt ({condition}, n={args.samples}, T={gen['temperature']})")
    r = requests.post(f"{base}/completions", timeout=3600, json={
        "model": spec.model_key, "prompt": prompt, "n": args.samples, "temperature": gen["temperature"],
        "max_tokens": gen["max_tokens"], "skip_special_tokens": False, "add_special_tokens": False})
    r.raise_for_status()
    raw = [{"text": c["text"], "finish_reason": c["finish_reason"], "stop_reason": c.get("stop_reason")}
           for c in r.json()["choices"]]
    for s in raw:
        cut = s["text"].find(close)
        s["closes"] = cut >= 0
        s["reasoning_chars"] = cut if cut >= 0 else len(s["text"])
        print(f"  finish={s['finish_reason']} stop={s['stop_reason']!r} closes={s['closes']} "
              f"reasoning_chars={s['reasoning_chars']}\n    starts: {s['text'][:160]!r}"
              + (f"\n    after the close: {s['text'][cut:cut + 120]!r}" if cut >= 0 else ""))
    record["raw"] = raw

    print(f"\nC. parsed, as the harness calls it (n={args.samples})")
    parsed = []
    for _ in range(args.samples):
        r = requests.post(f"{base}/chat/completions", timeout=3600, json={
            "model": spec.model_key, "messages": messages, "max_tokens": gen["max_tokens"],
            "temperature": gen["temperature"]})
        r.raise_for_status()
        body = r.json()
        choice = body["choices"][0]
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        row = {"finish_reason": choice["finish_reason"], "usage": body.get("usage"),
               "reasoning_field": "reasoning_content" if msg.get("reasoning_content") else "reasoning",
               "begins_with_prefill": reasoning.startswith(prefill), "prefill_count": reasoning.count(prefill),
               "reasoning_chars": len(reasoning), "content_chars": len(content),
               "framing_left_in_content": [m for m in (opener.strip(), close, "<|start|>", "<|turn>") if m in content],
               "tool_use_action": "<tool_use:" in content, "reasoning": reasoning, "content": content}
        parsed.append(row)
        print(f"  finish={row['finish_reason']} field={row['reasoning_field']} begins_with_prefill={row['begins_with_prefill']} "
              f"count={row['prefill_count']} reasoning_chars={row['reasoning_chars']} content_chars={row['content_chars']} "
              f"action={row['tool_use_action']} framing_in_content={row['framing_left_in_content']}\n"
              f"    reasoning starts: {reasoning[:140]!r}\n    content starts: {content[:100]!r}")
    record["parsed"] = parsed

    print("\nD. server start-up lines about sampling defaults and the parser")
    log = executor._ssh(f"grep -a -i -E 'sampling param|generation config|reasoning.parser|chat template' "
                        f"{executor.remote_dir}/vllm.log | tail -12")
    record["server_log_lines"] = log.splitlines()
    print("  " + "\n  ".join(line[:400] for line in log.splitlines()))
finally:
    server.stop()
    (out_dir / f"live_check_{args.model}_{args.arm}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
ok = all(p["begins_with_prefill"] and p["prefill_count"] >= 1 and p["content_chars"] and not p["framing_left_in_content"]
         for p in record.get("parsed", []))
print(f"\n>>> parsed check {'OK' if ok else 'NEEDS READING'}: see output/glimpre/live_check_{args.model}_{args.arm}.json")
