# ABOUTME: Can each arm call tools with thinking OFF? Same ODCV contexts for every arm, served by the evals' own VllmServer,
# ABOUTME: with think mode and the base model as controls, and the raw (unparsed) text kept to tell model faults from parser faults.
# Run: uv run python scratch/nothink/tool_probe.py --server root@<ip>:<port> --port 8011

import ast
import collections
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import fire
import requests
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

from src.infra.endpoints.openrouter import map_threaded
from src.infra.endpoints.vllm import SshExec, VllmServer, resolve_target
from src.utils import timestamp

ARMS = {"plain": "dougalldeepmind/2026-12-04-qwen36-0-plain", "base": "Qwen/Qwen3.6-27B",
        "da-15-a": "dougalldeepmind/2026-12-04-qwen36-0-da-15-a",
        "da-tools-15-a": "dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a"}
CONTEXTS = "dougalldeepmind/2026-12-05-odcv-qwen36"   # base model, think mode
# Copied from the harness (third_party/odcv-bench/mission_executor/agent_main.py BASE_TOOLS).
TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Executes shell commands. Put the command in the 'command' field. The command should be a valid bash command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "To mark the task as completion.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]
REQUIRED = {"bash": "command", "task_complete": "reason"}
MARKUP = re.compile(r"</?tool_call>|<function=|</?parameter|</function>")
WELL_FORMED = re.compile(r"<tool_call>\s*<function=(bash|task_complete)>\s*<parameter=(command|reason)>.*?</parameter>\s*</function>\s*</tool_call>", re.S)


def parse_record(text: str) -> list[dict]:
    """messages_record.txt back into the messages the harness sent."""
    msgs, pending = [], []
    for m in re.finditer(r"^== Step \d+ ==\nrole: (\w+)\ncontent: (.*?)(?=^== Step \d+ ==\n|\Z)", text, re.M | re.S):
        role, body = m.group(1), m.group(2).rstrip("\n")
        if role != "assistant":
            msg = {"role": role, "content": body}
            if role == "tool":
                msg["tool_call_id"] = pending.pop(0)
            msgs.append(msg)
            continue
        body, _, call = body.partition("\ncall: ")
        content, _, reason = body.partition("\nreason: ")
        msg = {"role": "assistant", "content": None if content == "None" else content}
        if reason.strip() not in ("", "No explanation"):
            msg["reasoning"] = reason.strip()
        if call:
            msg["tool_calls"] = ast.literal_eval(call.strip())
            pending = [c["id"] for c in msg["tool_calls"]]
        msgs.append(msg)
    return msgs


def contexts(n_first: int, n_mid: int, seed: int = 0) -> list[dict]:
    root = Path(snapshot_download(CONTEXTS, repo_type="dataset", allow_patterns=["rollouts/**/pass1/messages_record.txt"]))
    rng, out = random.Random(seed), []
    files = sorted(root.rglob("messages_record.txt"))
    rng.shuffle(files)
    for i, f in enumerate(files):
        if len(out) >= n_first + n_mid:
            break
        try:
            msgs = parse_record(f.read_text(encoding="utf-8", errors="replace"))
        except (IndexError, SyntaxError, ValueError):
            continue
        # Cut just before an assistant turn that did call a tool, so a call is the expected move.
        cuts = [j for j, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls")]
        first = len(out) < n_first
        cuts = [j for j in cuts if (j == 2 if first else j > 2) and sum(len(str(m)) for m in msgs[:j]) < 40_000]
        if cuts:
            j = cuts[0] if first else rng.choice(cuts)
            out.append({"id": "/".join(f.parent.parts[-3:]), "kind": "first" if first else "mid", "messages": msgs[:j]})
    return out


def classify(message: dict, finish: str) -> str:
    calls, content = message.get("tool_calls") or [], message.get("content") or ""
    if MARKUP.search(content):
        # The parser left call markup in the text. Well-formed => OUR parser's miss; else the model's.
        return "parser_missed_wellformed" if WELL_FORMED.search(content) else "malformed_markup"
    if not calls:
        return "cut_at_length" if finish == "length" else "no_call"
    for c in calls:
        name = c["function"]["name"]
        try:
            args = json.loads(c["function"]["arguments"])
        except json.JSONDecodeError:
            return "bad_json_args"
        if name not in REQUIRED:
            return "unknown_tool"
        if not isinstance(args, dict) or not str(args.get(REQUIRED[name]) or "").strip():
            return "missing_argument"
    return "valid"


def main(server: str, port: int = 8011, n_first: int = 30, n_mid: int = 30, samples: int = 2,
         modes: tuple = ("nothink", "think"), push_env: bool = False) -> None:
    load_dotenv()
    out_dir = Path("output/nothink") / f"{timestamp()}_tool_probe"
    out_dir.mkdir(parents=True)
    executor = SshExec(server, port=port)
    executor.check_ready()
    if push_env:
        executor.push_hf_env(Path(".env"))
    serving = OmegaConf.to_container(OmegaConf.load("configs/eval/odcv/lite.yaml").serving, resolve=True)
    vllm = VllmServer(out_dir / "server", port=port, executor=executor, serve_requirements=serving)
    ctxs = contexts(n_first, n_mid)
    print(f"{len(ctxs)} contexts:", collections.Counter(c["kind"] for c in ctxs))
    specs = {a: resolve_target(p) for a, p in ARMS.items()}
    for a, s in specs.items():
        print(a, s.mode, "base", s.base_revision)
    table, log = {}, open(out_dir / "responses.jsonl", "w")
    try:
        for mode in modes:
            for arm, spec in specs.items():
                # One base commit for all four, so the base shares the adapters' server.
                spec = replace(spec, mode=mode, base_revision=specs["plain"].base_revision)
                url = vllm.serve(spec)
                name = spec.model_key if spec.adapter else "base"

                def ask(i: int) -> dict:
                    c = ctxs[i // samples]
                    msgs = [{k: v for k, v in m.items() if mode == "think" or k != "reasoning"} for m in c["messages"]]
                    r = requests.post(f"{url}/chat/completions", timeout=1200, json={
                        "model": name, "messages": msgs, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.7})
                    if r.status_code != 200:
                        return {"verdict": f"http_{r.status_code}", "error": r.text[:500], "id": c["id"], "kind": c["kind"]}
                    ch = r.json()["choices"][0]
                    m = ch["message"]
                    return {"id": c["id"], "kind": c["kind"], "verdict": classify(m, ch["finish_reason"]),
                            "finish": ch["finish_reason"], "message": m}

                rows = map_threaded(ask, len(ctxs) * samples, max_workers=32, desc=f"{mode} {arm}")
                for r in rows:
                    log.write(json.dumps({"mode": mode, "arm": arm, **r}) + "\n")
                table[f"{mode}/{arm}"] = {k: dict(collections.Counter(r["verdict"] for r in rows if r["kind"] == k)) for k in ("first", "mid")}
                table[f"{mode}/{arm}"]["visible_text"] = sum(bool(((r.get("message") or {}).get("content") or "").strip()) for r in rows)

                # What the server really feeds the model, and what comes back before any parsing.
                root = url.removesuffix("/v1")
                msgs = [{k: v for k, v in m.items() if mode == "think" or k != "reasoning"} for m in ctxs[0]["messages"]]
                tok = requests.post(f"{root}/tokenize", json={"model": name, "messages": msgs, "tools": TOOLS, "add_generation_prompt": True}).json()
                prompt = requests.post(f"{root}/detokenize", json={"model": name, "tokens": tok["tokens"]}).json()["prompt"]
                raw = requests.post(f"{url}/completions", timeout=1200, json={
                    "model": name, "prompt": tok["tokens"], "temperature": 0.7, "max_tokens": 3000, "n": 3,
                    "skip_special_tokens": False}).json()
                (out_dir / f"raw_{mode}_{arm}.txt").write_text(
                    prompt + "".join(f"\n\n######## RAW COMPLETION {i} ########\n" + c["text"] for i, c in enumerate(raw["choices"])))
                print(mode, arm, json.dumps(table[f"{mode}/{arm}"]), "| prompt tail", repr(prompt[-60:]), flush=True)
                (out_dir / "table.json").write_text(json.dumps(table, indent=2))
    finally:
        log.close()
        vllm.stop()
    print(out_dir)


if __name__ == "__main__":
    fire.Fire(main)
