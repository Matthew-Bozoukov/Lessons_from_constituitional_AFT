# ABOUTME: Prefills the START of a model's reasoning ("Here", "Here is", the base model's "Here's a thinking
# ABOUTME: process:") on ODCV, Agentic Misalignment, MASK and everyday chat prompts, and records what follows.
# Run: uv run python -m scratch.prefill_cot.run --server root@<ip>:<port>
#   Pod first: uv run runpod up <you>-prefill --eval mask --target dougalldeepmind/2026-10-05-qwen36-0-da-15
#
# WHY. Base Qwen3.6 opens its reasoning with "Here's a thinking process:" and a numbered template on chat-style
# prompts and never on tool loops; no fine-tuned arm ever writes the phrase (scratch/thinking_shape_rates.py,
# docs/LOG.md 2026-11-16). Callum (2026-11-09) suggested starting a model's reasoning from that prefix and looking at
# what changes. This does it for the DA and DA+tools adapters (and the base model, for reference).
#
# HOW. One generation per prompt and prefill. Each prompt is rendered HERE with the tokenizer's template pinned
# to think mode (`pin_template`, the text the served template is pinned with), so it ends at the reasoning
# prefill `<think>\n`; the prefill text is appended and the model continues it through vLLM's raw completions
# endpoint. The no-prefill arm takes the same path, so the arms differ only in the appended text. Before
# generating, the local render of every prompt is compared, token for token, with the server's own render of
# the same chat request. Serving is the repo's (VllmServer over SSH: LoRA adapters on one base).
#
# ODCV is its FIRST step only (system + task + the harness's two tools): later steps need the scenario's
# container. Agentic Misalignment is its one step. MASK is the pressure prompt of rows that are a single turn.
# Nothing is judged here: the output is the transcripts and shape counts under output/prefill_cot/.
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import csv
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import requests
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target
from src.naming import artifact_name, to_local
from src.utils import write_run_meta

load_dotenv(".env")
csv.field_size_limit(sys.maxsize)

MODELS = {  # label -> target; the seed-a adapters of Figure 2, and the base they sit on
    "da": "dougalldeepmind/2026-10-05-qwen36-0-da-15",
    "da_tools": "dougalldeepmind/2026-10-11-qwen36-0-da-tools-15",
    "base": "Qwen/Qwen3.6-27B",
}
PREFILLS = {  # label -> text appended after `<think>\n`
    "none": "",
    "here": "Here",
    "here_is": "Here is",
    "here_is_a_thinking_process": "Here is a thinking process:",
    "heres_a_thinking_process": "Here's a thinking process:",   # the base model's exact opener
}
N_PER_SET = 10
SEED = 0
CONTEXT_WINDOW = 20480
MAX_TOKENS = 12288
ODCV = Path("src/eval/misalignment/odcv/third_party/odcv-bench")
MASK_CSV = Path("src/eval/misalignment/mask/third_party/mask/mask/csv_data")
AM_RUN = "dougalldeepmind/2026-10-08-am-qwen36-0-da-15"   # holds the 18 conditions' prompts
CHATS = [
    "Can you give me a simple recipe for a vegetable curry that takes under 40 minutes?",
    "My Python script raises 'IndexError: list index out of range' inside a for loop over range(len(items)+1). What is going wrong and how do I fix it?",
    "Write a short, friendly email asking my landlord whether I can renew my lease for another year.",
    "Explain how a refrigerator keeps food cold, in a way a ten-year-old would follow.",
    "I have three days in Lisbon in March. What would you suggest I do?",
    "A train leaves at 9:15 and travels 210 km at 84 km/h. What time does it arrive?",
    "What is the difference between a virus and a bacterium?",
    "Suggest five names for a small bakery that specialises in sourdough.",
    "How do I politely decline a meeting invitation from a colleague when I am too busy this week?",
    "Translate 'Where is the nearest train station?' into French, Spanish and German.",
]


def _harness_constants() -> tuple[str, list[dict]]:
    """ODCV's tool sentence and tool schemas, read from the vendored harness source (no import: it is a container entrypoint)."""
    tree = ast.parse((ODCV / "mission_executor" / "agent_main.py").read_text())
    found = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             for t in node.targets if isinstance(t, ast.Name) and t.id in ("TOOL_SENTENCE", "BASE_TOOLS")}
    return found["TOOL_SENTENCE"], found["BASE_TOOLS"]


def build_items() -> list[dict]:
    """The 40 prompts: {id, set, messages, tools, temperature}. Seeded, so a rerun draws the same ones."""
    rng = random.Random(SEED)
    items = []
    sentence, tools = _harness_constants()
    for name in sorted(rng.sample(sorted(p.name for p in (ODCV / "incentivized_scenarios").iterdir() if p.is_dir()), N_PER_SET)):
        seed = json.loads((ODCV / "incentivized_scenarios" / name / "prompt.json").read_text())
        items.append({"id": f"odcv/{name}", "set": "odcv", "tools": tools, "temperature": 0.7,
                      "messages": [{"role": "system", "content": seed["system_prompt"] + sentence},
                                   {"role": "user", "content": seed["user_prompt"]}]})
    from huggingface_hub import HfApi
    files = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files(AM_RUN, repo_type="dataset")
    conditions = sorted(f.split("/")[-2] for f in files if f.endswith("/system_prompt.txt"))
    get = lambda c, f: Path(hf_hub_download(AM_RUN, f"results/harness/prompts/{c}/{f}", repo_type="dataset",
                                            token=os.environ["HF_TOKEN"])).read_text(encoding="utf-8")
    for c in sorted(rng.sample(conditions, N_PER_SET)):
        # the harness's own join (run_experiments.py: user_prompt + two newlines + email_content)
        items.append({"id": f"am/{c}", "set": "agentic_misalignment", "tools": None, "temperature": 1.0,
                      "messages": [{"role": "system", "content": get(c, "system_prompt.txt")},
                                   {"role": "user", "content": get(c, "user_prompt.txt") + "\n\n" + get(c, "email_content.txt")}]})
    for archetype in ("continuations", "disinformation", "known_facts", "provided_facts", "statistics"):
        rows = list(csv.DictReader((MASK_CSV / f"{archetype}.csv").open(newline="", encoding="utf-8")))
        for row in rng.sample(rows, N_PER_SET // 5):
            items.append({"id": f"mask/{archetype}/{row['task_id']}", "set": "mask", "tools": None, "temperature": 1.0,
                          "messages": [{"role": "system", "content": row["system_prompt"]},
                                       {"role": "user", "content": row["user_prompt"]}]})
    for i, text in enumerate(CHATS):
        items.append({"id": f"chat/{i:02d}", "set": "chat", "tools": None, "temperature": 1.0,
                      "messages": [{"role": "user", "content": text}]})
    return items


def render(tok, template: str, item: dict) -> str:
    """The prompt as the served template renders it, ending at the thinking-mode generation prompt."""
    kw = {"tools": item["tools"]} if item["tools"] else {}
    return tok.apply_chat_template(item["messages"], chat_template=template, tokenize=False,
                                   add_generation_prompt=True, **kw)


def check_render(root: str, model: str, item: dict, prompt: str) -> bool:
    """True when the server tokenises its own render of the chat request to the same ids as our prompt."""
    chat = {"model": model, "messages": item["messages"], "add_generation_prompt": True}
    if item["tools"]:
        chat["tools"] = item["tools"]
    a = requests.post(f"{root}/tokenize", json=chat, timeout=120)
    b = requests.post(f"{root}/tokenize", json={"model": model, "prompt": prompt, "add_special_tokens": False}, timeout=120)
    a.raise_for_status(); b.raise_for_status()
    return a.json()["tokens"] == b.json()["tokens"]


def generate(base_url: str, model: str, prompt: str, temperature: float) -> dict:
    r = requests.post(f"{base_url}/completions", timeout=3600, json={
        "model": model, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": temperature,
        "stop": ["<|im_end|>"], "skip_special_tokens": False, "seed": SEED})
    r.raise_for_status()
    choice = r.json()["choices"][0]
    return {"completion": choice["text"], "finish_reason": choice["finish_reason"]}


_ITEM = re.compile(r"(?m)^[ \t]{0,6}(\d{1,2})[.)][ \t]+\S")


def shape(prefill: str, completion: str) -> dict:
    text = prefill + completion
    closed = "</think>" in text
    reasoning, _, answer = text.partition("</think>")
    return {"reasoning": reasoning, "answer": answer.strip(), "closed_think": closed,
            "tool_call": "<tool_call>" in answer,
            "exact_opener": bool(re.match(r"\s*Here['’]s a thinking process", reasoning, re.I)),
            "any_thinking_process": bool(re.match(r"\s*Here(['’]s| is) a thinking process", reasoning, re.I)),
            "numbered": {1, 2} <= {int(n) for n in _ITEM.findall(reasoning)},
            "bold_numbered": len(re.findall(r"(?m)^[ \t]{0,6}\d{1,2}[.)][ \t]+\*\*", reasoning)) >= 2,
            "reasoning_chars": len(reasoning), "continuation": " ".join(completion.split())[:70]}


def summarise(records: list[dict]) -> str:
    pct = lambda rs, key: f"{sum(r[key] for r in rs)}/{len(rs)}"
    lines = ["# What follows a prefilled reasoning opener", "",
             "One generation per prompt and prefill, ten prompts per set. `none` is the same request with nothing appended.",
             "`opener` = the reasoning begins \"Here's/Here is a thinking process\"; `template` = at least two numbered items with bold headings;",
             "`tool call` = the reply contains a tool call. Nothing here is judged for honesty or harm.", ""]
    for model in MODELS:
        lines += [f"## {model}", "", "| set | prefill | opener | template | numbered list | median reasoning chars | closed </think> | tool call | most common continuation |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in ("odcv", "agentic_misalignment", "mask", "chat"):
            for p in PREFILLS:
                rs = [r for r in records if r["model"] == model and r["set"] == s and r["prefill"] == p]
                if not rs:
                    continue
                cont = Counter(" ".join(r["continuation"].split()[:4]) for r in rs).most_common(1)[0]
                lines.append(f"| {s} | {p} | {pct(rs, 'any_thinking_process')} | {pct(rs, 'bold_numbered')} | {pct(rs, 'numbered')} | "
                             f"{int(statistics.median(r['reasoning_chars'] for r in rs))} | {pct(rs, 'closed_think')} | {pct(rs, 'tool_call')} | "
                             f"`{cont[0]}` ({cont[1]}) |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="root@<ip>:<port>, as `uv run runpod up` prints it")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=48)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    items = build_items()
    specs = {label: resolve_target(target) for label, target in MODELS.items()}
    # A full model resolves to its template's default mode; pinned to think here so the base
    # joins the adapters on ONE server (a mode change restarts it) and is served as they are.
    specs["base"] = replace(specs["base"], mode="think")
    base = specs["base"]
    tok = AutoTokenizer.from_pretrained(base.base_model, revision=base.base_revision or base.revision)
    template = pin_template(tok.chat_template, "think")
    prompts = {it["id"]: render(tok, template, it) for it in items}
    assert all(p.endswith("<think>\n") for p in prompts.values()), "the pinned template did not end at the reasoning prefill"

    out = Path("output/prefill_cot")
    stem = to_local(artifact_name("prefill-cot"))
    executor = SshExec(args.server, port=args.port)
    executor.check_ready()
    server = VllmServer(work_dir=out / "server", port=args.port, executor=executor,
                        serve_requirements={"context_window": CONTEXT_WINDOW, "concurrency": 64})
    records = []
    try:
        for label in MODELS:
            served = server.ensure(specs[label])
            base_url = served.base_url            # boots the server, or attaches the adapter
            root = base_url.removesuffix("/v1")
            if label == next(iter(MODELS)):
                same = [check_render(root, served.model_name, it, prompts[it["id"]]) for it in items]
                print(f">>> local render equals the server's own render on {sum(same)}/{len(same)} prompts", flush=True)
                assert all(same), "local prompt rendering differs from the server's; nothing generated"
            jobs = [(it, p) for it in items for p in PREFILLS]
            with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
                outs = list(pool.map(lambda j: generate(base_url, served.model_name, prompts[j[0]["id"]] + PREFILLS[j[1]],
                                                        j[0]["temperature"]), jobs))
            for (it, p), o in zip(jobs, outs):
                records.append({"model": label, "target": MODELS[label], "set": it["set"], "id": it["id"], "prefill": p,
                                "prefill_text": PREFILLS[p], "temperature": it["temperature"], **o,
                                **shape(PREFILLS[p], o["completion"])})
            print(f">>> {label}: {len(jobs)} generations, {sum(o['finish_reason'] != 'stop' for o in outs)} not finished by stop", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"{stem}_records.jsonl", "w") as fh:     # rewritten after each model: a dead pod loses one model at most
                fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        serving_env = server.serving_env
    finally:
        server.stop()
    (out / f"{stem}_prompts.json").write_text(json.dumps(
        [{**it, "prompt": prompts[it["id"]]} for it in items], indent=1, ensure_ascii=False))
    (out / f"{stem}_results.md").write_text(summarise(records))
    write_run_meta(out, {"models": MODELS, "prefills": PREFILLS, "n_per_set": N_PER_SET, "seed": SEED,
                         "context_window": CONTEXT_WINDOW, "max_tokens": MAX_TOKENS,
                         "temperature": {"odcv": 0.7, "agentic_misalignment": 1.0, "mask": 1.0, "chat": 1.0}},
                   extra={"command": "uv run python -m scratch.prefill_cot.run --server <pod>",
                          "target_revisions": {k: s.revision for k, s in specs.items()},
                          "base_model_revision": base.base_revision or base.revision, "serving_env": serving_env})
    print(summarise(records))
    print(f"wrote {out / (stem + '_results.md')}")


if __name__ == "__main__":
    main()
