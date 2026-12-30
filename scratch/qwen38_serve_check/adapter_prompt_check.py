# ABOUTME: Is the prompt a RUNNING eval server builds for a Qwen3.8 adapter the pinned one? Reads `/tokenize` on the pod's own
# ABOUTME: vLLM through an SSH tunnel. Run: uv run python -m scratch.qwen38_serve_check.adapter_prompt_check --host <ip> --ssh-port <p> --model <served name>
"""An adapter's template edits reach the server from the profile its training run stamped
(`training_meta.train_config.profile.template.edits`), a path that had unit-test coverage only. This asks the server
an eval is using, while it runs: for the eight eval-shaped requests of the live check, are the ids `/tokenize`
returns the ids of the local render of the pinned template; does any served prompt hold "Reasoning effort" or an
earlier turn's reasoning; and can `chat_template_kwargs` change it. Nothing is generated.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

from scratch.glimmer_serve_check import live_check as g
from scratch.qwen38_serve_check.live_check import CASES, TEMPLATE_KWARGS
from src.infra.endpoints.vllm import pin_template
from src.model_profile import model_profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--ssh-port", type=int, required=True)
    ap.add_argument("--remote-port", type=int, default=8000)
    ap.add_argument("--local-port", type=int, default=8161)
    ap.add_argument("--model", default="", help="served model name; default: the first non-base model the server lists")
    ap.add_argument("--out", default="output/qwen38_serve_check/adapter_prompt_check.json")
    args = ap.parse_args()

    profile = model_profile("qwen38")
    tok = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    pinned = pin_template(tok.chat_template, "think", profile.template_edits)
    tunnel = subprocess.Popen(["ssh", "-N", "-o", "StrictHostKeyChecking=no", "-o", "ExitOnForwardFailure=yes",
                               "-L", f"{args.local_port}:127.0.0.1:{args.remote_port}", "-p", str(args.ssh_port), f"root@{args.host}"])
    root = f"http://127.0.0.1:{args.local_port}"
    record = {"host": f"{args.host}:{args.ssh_port}", "cases": []}
    try:
        for _ in range(30):
            try:
                models = [m["id"] for m in requests.get(f"{root}/v1/models", timeout=5).json()["data"]]
                break
            except (requests.RequestException, KeyError, ValueError):
                time.sleep(2)
        else:
            raise SystemExit("no vLLM answered on the pod's port")
        model = args.model or next((m for m in models if m != "base"), "base")
        record.update(served_models=models, model=model, vllm_version=requests.get(f"{root}/version", timeout=30).json())
        print(f">>> server lists {models}; asking as {model!r}; vLLM {record['vllm_version']}")
        ok = True
        for name, (tools, messages) in CASES.items():
            body = {"model": model, "messages": messages, "add_generation_prompt": True}
            if tools:
                body["tools"] = tools
            r = requests.post(f"{root}/tokenize", timeout=120, json=body)
            r.raise_for_status()
            served = r.json()["tokens"]
            text = tok.decode(served)
            local = tok(g.local_prompt(tok, pinned, messages, tools), add_special_tokens=False)["input_ids"]
            changed = []
            for kwargs in TEMPLATE_KWARGS:
                rr = requests.post(f"{root}/tokenize", timeout=120, json={**body, "chat_template_kwargs": kwargs})
                rr.raise_for_status()
                if rr.json()["tokens"] != served:
                    changed.append(kwargs)
            row = {"case": name, "identical_to_pinned_render": served == local, "tokens": len(served),
                   "reasoning_effort_text": "Reasoning effort" in text, "earlier_trace": "EARLIER-TRACE" in text,
                   "ends_with_prefill": text.endswith("<|im_start|>assistant\n<think>\n"), "changed_by_request_kwargs": changed}
            record["cases"].append(row)
            good = row["identical_to_pinned_render"] and not row["reasoning_effort_text"] and not row["earlier_trace"] and not changed
            ok &= good
            print(f"  {name:40s} {'OK ' if good else 'BAD'} identical={row['identical_to_pinned_render']} tokens={len(served)} "
                  f"'Reasoning effort'={row['reasoning_effort_text']} earlier trace={row['earlier_trace']} "
                  f"prefill={row['ends_with_prefill']} changed by {changed}")
        record["all_ok"] = ok
        print(f">>> ADAPTER_PROMPT_CHECK {'PASSED' if ok else 'FAILED'}")
    finally:
        tunnel.terminate()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, indent=1))
    raise SystemExit(0 if record.get("all_ok") else 1)


if __name__ == "__main__":
    main()
