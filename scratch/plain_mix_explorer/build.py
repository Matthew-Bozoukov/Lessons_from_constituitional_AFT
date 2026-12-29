# ABOUTME: Builds the plain-mix explorer's data: the published plain mix beside a PROPOSED variant that moves part of its chat
# ABOUTME: share to customer service tool calling, checked against the requirements. Run: uv run python -m scratch.plain_mix_explorer.build
"""Plain-mix explorer data (current mix against a proposed variant).

CURRENT is `2026-10-05-plain-mix` at a pinned revision, counted in full. PROPOSED is the current mix with part of its chat
share moved to customer service tool calling (Nemotron-SFT-Agentic-v2, interactive_agent), so tool use comes from two
settings: scientific Python and customer service. Maths, code and science are carried over unchanged. It is a plan, not a
built mix: the new source is sampled at several offsets, converted to interchange
rows and held to the plain build's shape rules under Qwen3.6 (interchange shape, no template markup, no parallel calls,
every called tool declared, a trace on the turn being trained, at most 8,192 rendered tokens) and to AT MOST MAX_PER_PROMPT
ROWS PER SYSTEM PROMPT across the mix. Its row counts are what each
source's share of 5M supervised tokens comes to at the mean supervised length of the rows that passed. The gpt-oss render,
the constitution filter and the chat screen of the real build are NOT run, so pass rates are upper bounds.

Every row records the model that wrote it and HOW that is known: `row` when the source dataset carries the writer on each
row, `card` when only its dataset card states it. Tool outputs are clipped to TOOL_CAP characters for the page.
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from transformers import AutoTokenizer

from src.data.mixture.build_mixture import supervised_tokens
from src.data.mixture.sources.base import clean_messages, clean_tools
from src.model_profile import model_profile, parallel_calls, render_chat

HERE = Path(__file__).parent
QWEN = "Qwen/Qwen3.6-27B"
MAX_SEQ_LEN = 8192
TARGET_SUPERVISED = 5_000_000
CURRENT = {"repo": "dougalldeepmind/2026-10-05-plain-mix", "revision": "c118c4b0a4a66eec4020edf2f6964b8a2bcf955b"}
HERMES = "lambda/hermes-agent-reasoning-traces"
DOLPHIN = "cognitivecomputations/dolphin-r1"
MAX_PER_PROMPT = 1       # no system prompt, word for word, on more rows of the mix than this
AGENTIC = "nvidia/Nemotron-SFT-Agentic-v2"
PER_SOURCE = 30          # rows written per source for browsing
TOOL_CAP = 3000
MARKUP = re.compile(r"</?think>|<\|im_(?:start|end)\|>|</?tool_call>|</?tool_response>")
THINK = re.compile(r"\s*<think>(.*?)</think>\s*(.*)\Z", re.S)
QWEN_NAME = re.compile(r"qwen|qwq|claude|opus|sonnet|haiku", re.I)   # writers the plain base must not contain
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)

# What each source is. `basis` says how the writer is known: "row" = a field on every row, "card" = the dataset card only.
SOURCES = {
    "nemotron_chat": {"label": "Chat (WildChat prompts)", "group": "chat", "repo": "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3",
                      "split": "chat", "writer": "GLM-5", "basis": "row", "field": "metadata.model", "licence": "ODC-By + CC BY 4.0"},
    "nemotron_math": {"label": "Maths", "group": "maths", "repo": "nvidia/Nemotron-SFT-Math-v4", "split": "train",
                      "writer": "DeepSeek-V4-Pro", "basis": "card", "field": None, "licence": "per row"},
    "opencode_reasoning": {"label": "Code (competitive programming)", "group": "code", "repo": "nvidia/OpenCodeReasoning", "split": "split_0",
                           "writer": "DeepSeek-R1", "basis": "card", "field": None, "licence": "per row"},
    "nemotron_science": {"label": "Science", "group": "science", "repo": "nvidia/Nemotron-SFT-Science-v2", "split": "four subsets",
                         "writer": "DeepSeek-V3.2 / V4-Pro", "basis": "row", "field": "metadata.generation_model", "licence": "per row"},
    "dolphin_json": {"label": "Chat: answer in JSON to a schema", "group": "chat", "repo": DOLPHIN, "split": "reasoning-deepseek + reasoning-flash",
                     "writer": "DeepSeek-R1 / Gemini 2.0 Flash Thinking", "basis": "row", "field": "model", "licence": "Apache-2.0"},
    "dolphin_persona": {"label": "Chat: persona, style and task prompts", "group": "chat", "repo": DOLPHIN, "split": "reasoning-deepseek + reasoning-flash",
                        "writer": "DeepSeek-R1 / Gemini 2.0 Flash Thinking", "basis": "row", "field": "model", "licence": "Apache-2.0"},
    "hermes_agent": {"label": "Agentic: terminal, files and scheduling", "group": "agentic", "repo": HERMES, "split": "glm-5.1",
                     "writer": "GLM-5.1", "basis": "card", "field": None, "licence": "Apache-2.0"},
    "interactive_agent": {"label": "Agentic: customer service", "group": "agentic", "repo": AGENTIC, "split": "interactive_agent",
                          "writer": "DeepSeek-V3.2", "basis": "row", "field": "model", "licence": "CC BY 4.0"},
    "tool_calling": {"label": "Agentic: API and function calling", "group": "agentic", "repo": AGENTIC, "split": "tool_calling, DeepSeek and GLM rows",
                     "writer": "DeepSeek-V3.2 / GLM-4.6", "basis": "row", "field": "metadata.sdg_model", "licence": "CC BY 4.0"},
    "science_tools": {"label": "Agentic: scientific Python", "group": "agentic", "repo": "nvidia/Nemotron-SFT-Science-v2",
                      "split": "tool-calling rows of the current mix", "writer": "DeepSeek-V3.2 / V4-Pro", "basis": "row",
                      "field": "metadata.generation_model", "licence": "per row"},
}
# The proposal: the current mix (45 chat / 22.5 maths / 22.5 code / 10 science of 5M supervised tokens) with CUSTOMER_SERVICE
# of it moved from chat to customer service tool calling. 6% is the share the science tool rows hold now, so the two tool
# settings are equal in trained tokens, half of the agentic tokens carry a system prompt and agentic passes 10%.
CUSTOMER_SERVICE = 0.06
PROPOSED = {"nemotron_chat": 0.45 - CUSTOMER_SERVICE, "nemotron_math": 0.225, "opencode_reasoning": 0.225, "nemotron_science": 0.10,
            "interactive_agent": CUSTOMER_SERVICE}
RULED_OUT = [
    ["angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k, Gryphe/Opus-4.6-Reasoning-24k", "5,814 distinct system prompts with a trace on every answer, but written by Claude Opus."],
    ["HuggingFaceH4/Multilingual-Thinking", "296 distinct system prompts in 300 rows, but drawn from a SmolTalk2 subset written by Qwen3-32B."],
    ["Roman1111111/GPT-5.6-luna-reasoning-102881x", "GPT-5.6 on every row, but two system prompts in 840 rows read and a quarter of rows under 8,192 tokens."],
    ["greghavens/kimi-k3-coding-and-debugging-traces", "Kimi K3 coding-agent steps, 78% under 8,192 tokens, but rows carry no tool schemas and 60% make parallel calls."],
    ["lambda/hermes-agent-reasoning-traces", "Kimi-K2.5 and GLM-5.1 agent runs with traces, but one system prompt holding only tool-format text, and 9% of the Kimi rows are under 8,192 tokens."],
    ["cognitivecomputations/dolphin-r1, function-list prompts", "3,696 distinct system prompts, but the answers write their calls in tool-call markup, which the plain build rejects."],
    ["Michael-Kozu/system-prompt-reasoning-traces", "1,150 rows, each with its own system prompt and a trace, but no writer is stated and its script points at Qwen models."],
    ["allenai/Dolci-Think-SFT (7B and 32B)", "DeepSeek-R1 traces at scale, but no system prompts in 21,000 rows read across shards."],
    ["openbmb/UltraData-SFT-Agent-2609", "Varied agent system prompts with traces, but no writer stated and typical rows near 19,000 tokens."],
    ["interstellarninja/hermes_reasoning_tool_use", "DeepHermes (Llama-3-8B) function calling with traces; its system prompt is only tool-format text."],
    ["nvidia/Nemotron-Cascade-2-SFT-Data maths and code", "DeepSeek on every row with a system prompt, but it is one identical prompt on all of them."],
    ["nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "Card names Qwen3.5-397B among its three writers and no row says which wrote it."],
    ["nvidia/Nemotron-SFT-Agentic-v4", "Card names Qwen3.5-397B and GLM-5.2; no row says which."],
    ["nvidia/Nemotron-SWE-v1, Nemotron-SFT-OpenCode-v1, Cascade-2 swe_agentic", "Written by Qwen3-Coder-480B."],
    ["nvidia/Nemotron-SFT-SWE-v3 and v3.5", "No writer stated on the card or the rows; trajectories run to tens of thousands of tokens."],
    ["nvidia/Nemotron-SFT-ARC-AGI-v1", "Nine writers including Qwen3-235B; rows are far over 8,192 tokens."],
    ["nvidia/Nemotron-Cascade-2-SFT-Data chat and conversational_agent", "The per-row generator field is blank."],
    ["Toucan-sourced rows of Agentic-v2 tool_calling", "Written by GPT-OSS-120B, which has not been cleared for the plain base."],
    ["allenai/Dolci-Instruct-SFT-Tool-Use", "227,579 varied tool rows, but one tool-format system prompt per source, no reasoning and no stated writer."],
    ["nvidia/Nemotron-Post-Training-Dataset-v1", "Its tool_calling split has traces and tool calls, but every row sampled was written by Qwen3-235B-A22B and none has a system prompt."],
    ["AmanPriyanshu/tool-reasoning-sft-* (25 reformatted sets)", "On their own cards: two written by Claude or Qwen, five with template or added reasoning, sixteen with no writer named; the two that pass are far over 8,192 tokens or use one fixed prompt."],
    ["r0b0tlab/deepseek-hermes-reasoning-traces", "DeepSeek-written, but no tool schemas and no system turn, so it cannot render as native tool calls."],
    ["NousResearch/hermes-function-calling-v1", "150 distinct system prompts with tools, but no reasoning and no stated writer."],
    ["Agent-Ark/Toucan-1.5M", "No reasoning traces; its system turn is only the tool declaration."],
    ["davinci-prover/agentic-prover-SFT", "DeepSeek-written Lean proving with tools, but every row carries the same system prompt and the set states no licence."],
    ["nvidia/Nemotron-SFT-CUDA-v1", "GLM-4.7 coding-agent runs, but most rows make parallel tool calls and few turns carry a trace."],
]


def kind(row: dict) -> str:
    """What the row's system turn holds once Qwen3.6 renders it: the template writes the tool block into a system turn."""
    prompt = any(m["role"] == "system" and (m.get("content") or "").strip() for m in row["messages"])
    tools = bool(row.get("tools"))
    return "prompt_tools" if prompt and tools else "prompt" if prompt else "tools" if tools else "none"


def calls_tool(row: dict) -> bool:
    return any(m.get("tool_calls") for m in row["messages"])


def sample_lines(fs: HfFileSystem, path: str, size: int, offsets: int = 12, per: int = 60) -> list[dict]:
    """Rows read at the start of a JSONL file and at random offsets, so a sorted file is not mistaken for its first page."""
    rng, out = random.Random(0), []
    with fs.open(path, "rb", block_size=4 * 1024 * 1024) as f:
        for k in range(offsets):
            offset = 0 if k == 0 else rng.randrange(0, max(1, size - 80_000_000))
            f.seek(offset)
            if offset:
                f.readline()
            for _ in range(per):
                line = f.readline()
                if not line:
                    break
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def dolphin_kind(system: str) -> str:
    """Which of the three Dolphin sources a system prompt belongs to."""
    if re.search(r"json schema|answers in JSON|<schema>", system, re.I):
        return "dolphin_json"
    if re.search(r"function|<tools>|\btools?\b", system, re.I):
        return "dolphin_functions"
    return "dolphin_persona"


def dolphin_rows(api: HfApi, cache: Path) -> tuple[list[dict], str]:
    """Every Dolphin R1 reasoning row that has a system prompt, a trace and an answer, from both writers' files (7.3 GB
    downloaded once), alternating between the two writers so neither fills a share alone."""
    sha = api.dataset_info(DOLPHIN).sha
    per_writer = []
    for tag in ("deepseek", "flash"):
        cached = cache / "dolphin" / f"dolphin_{tag}_{sha[:8]}_system.jsonl"
        if not cached.exists():
            cached.parent.mkdir(parents=True, exist_ok=True)
            path = hf_hub_download(DOLPHIN, f"dolphin-r1-reasoning-{tag}.jsonl", repo_type="dataset", revision=sha)
            with open(path, encoding="utf-8") as f, cached.open("w", encoding="utf-8") as out:
                for line in f:
                    r = json.loads(line)
                    ms = r.get("messages") or []
                    if ms and ms[0].get("role") == "system" and (ms[0].get("content") or "").strip() \
                            and (r.get("reasoning") or "").strip() and (r.get("answer") or "").strip():
                        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        per_writer.append([json.loads(line) for line in cached.open(encoding="utf-8")])
    rows = [r for pair in zip(*per_writer) for r in pair] + per_writer[0][len(per_writer[1]):] + per_writer[1][len(per_writer[0]):]
    return rows, sha


def read_raw(source: str, api: HfApi, fs: HfFileSystem, cache: Path) -> tuple[list[dict], dict]:
    """The raw rows this source is judged on, cached between runs, and how they were read."""
    if source.startswith("dolphin"):
        rows, sha = dolphin_rows(api, cache)
        rows = [{"messages": r["messages"] + [{"role": "assistant", "content": r["answer"], "reasoning_content": r["reasoning"]}],
                 "model": r.get("model")} for r in rows if dolphin_kind(r["messages"][0]["content"]) == source]
        return rows, {"revision": sha, "read": "the whole file", "file": "both reasoning files, rows with a system prompt"}
    repo = SOURCES[source]["repo"]
    info = api.dataset_info(repo, files_metadata=True)
    sizes = {x.rfilename: x.size or 0 for x in info.siblings}
    cached = cache / f"{source}_{info.sha[:8]}.jsonl"
    how = {"revision": info.sha}
    if source == "hermes_agent":
        import pyarrow.parquet as pq
        how.update(read="150 rows from each of 8 row groups spread over the file", file="data/glm-5.1/train.parquet")
        if not cached.exists():
            rows = []
            with fs.open(f"datasets/{repo}@{info.sha}/data/glm-5.1/train.parquet", "rb") as f:
                pf = pq.ParquetFile(f)
                for g in sorted({round(k * (pf.num_row_groups - 1) / 7) for k in range(8)}):
                    rows += pf.read_row_group(g).slice(0, 150).to_pylist()
            cached.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows), encoding="utf-8")
    else:
        name = {"interactive_agent": "data/interactive_agent.jsonl", "tool_calling": "data/tool_calling.jsonl"}[source]
        offsets = 72 if source == "interactive_agent" else 24
        how.update(read=f"60 rows at each of {offsets} offsets of a {sizes[name] / 1e9:.1f} GB file", file=name)
        if not cached.exists():
            rows = sample_lines(fs, f"datasets/{repo}@{info.sha}/{name}", sizes[name], offsets=offsets)
            cached.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return [json.loads(line) for line in cached.open(encoding="utf-8")], how


def writer_of(source: str, raw: dict) -> str | None:
    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    if source.startswith("dolphin"):
        return raw.get("model")
    return {"interactive_agent": raw.get("model"), "tool_calling": meta.get("sdg_model"), "hermes_agent": None}[source]


def wanted(source: str, raw: dict) -> str | None:
    """None when the row belongs to this source, else why it does not."""
    if source == "tool_calling" and not re.search(r"deepseek|glm", str(writer_of(source, raw) or ""), re.I):
        return "written by GPT-OSS-120B or writer not recorded"
    return None


def hermes_native(raw: dict) -> dict:
    """A Hermes-format trajectory as native messages + tools.

    The set writes tool schemas, calls and results as TEXT (a `<tools>` list in the system turn, `<tool_call>` JSON in the
    answer, `<tool_response>` JSON in the tool turn) and its trace as a `<think>` block. Its system turn holds nothing but
    those format instructions, so it is dropped: the training family's own template writes the tool block from `tools`.
    """
    msgs, pending = [], []
    for m in raw["conversations"]:
        role, value = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}[m["from"]], m["value"]
        if role == "system":
            continue
        if role == "user":
            msgs.append({"role": "user", "content": value})
        elif role == "assistant":
            split = THINK.match(value)
            trace, rest = (split.group(1).strip(), split.group(2)) if split else ("", value)
            calls = [json.loads(c) for c in TOOL_CALL.findall(rest)]
            turn = {"role": "assistant", "content": TOOL_CALL.sub("", rest).strip()}
            if trace:
                turn["reasoning_content"] = trace
            if calls:
                turn["tool_calls"] = [{"id": f"call_{len(msgs)}_{k}", "type": "function",
                                       "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                      for k, c in enumerate(calls)]
                pending = [(c["id"], c["function"]["name"]) for c in turn["tool_calls"]]
            msgs.append(turn)
        else:
            for body in TOOL_RESPONSE.findall(value):
                call_id, name = pending.pop(0)
                result = json.loads(body).get("content")
                msgs.append({"role": "tool", "tool_call_id": call_id, "name": name,
                             "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)})
    tools = json.loads(raw["tools"]) if isinstance(raw["tools"], str) else raw["tools"]
    return {"messages": msgs, "tools": [t if t.get("type") == "function" else {"type": "function", "function": t} for t in tools]}


def interchange(source: str, raw: dict) -> tuple[list[dict] | None, list[dict] | None]:
    """A source row as interchange messages + tools: blank system turns dropped, reasoning kept on the current turn only."""
    msgs = []
    if source == "hermes_agent":
        try:
            raw = hermes_native(raw)
        except (ValueError, KeyError, TypeError):
            return None, None
    for m in raw.get("messages") or []:
        content = m.get("content") or ""
        content = content if isinstance(content, str) else json.dumps(content)
        if m.get("role") == "system" and not content.strip():
            continue
        turn = {"role": m.get("role"), "content": content}
        for key in ("reasoning_content", "tool_calls", "tool_call_id", "name"):
            if m.get(key):
                turn[key] = m[key]
        msgs.append(turn)
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    msgs = clean_messages(msgs)
    if msgs is None or not any(m["role"] == "user" for m in msgs):
        return None, None
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs = [m if i > last_user else {k: v for k, v in m.items() if k != "reasoning_content"} for i, m in enumerate(msgs)]
    tools = raw.get("tools")
    if isinstance(tools, str):   # some sets store their schemas as one JSON string
        tools = json.loads(tools)
    return msgs, clean_tools(tools)


def fit(tok, profile, source: str, raw: dict, why: Counter) -> dict | None:
    skip = wanted(source, raw)
    if skip:
        why[skip] += 1
        return None
    writer = writer_of(source, raw)
    assert not QWEN_NAME.search(str(writer or "")), f"{source}: a row names a Qwen writer ({writer})"
    msgs, tools = interchange(source, raw)
    if msgs is None:
        why["unusable shape"] += 1
        return None
    if any(MARKUP.search(m.get(k) or "") for m in msgs for k in ("content", "reasoning_content")):
        why["template markup inside the text"] += 1
        return None
    calls = [c for m in msgs for c in (m.get("tool_calls") or [])]
    if SOURCES[source]["group"] == "agentic" and not calls:
        why["no tool call"] += 1
        return None
    if parallel_calls(msgs):
        why["parallel tool calls"] += 1
        return None
    if not {c["function"]["name"] for c in calls} <= {t["function"]["name"] for t in (tools or [])}:
        why["calls a tool the row does not declare"] += 1
        return None
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    current = [m for m in msgs[last_user:] if m["role"] == "assistant"]
    if not all(str(m.get("reasoning_content") or "").strip() for m in current if not m.get("tool_calls")) \
            or not any(m.get("reasoning_content") for m in current):
        why["an answer turn without a trace"] += 1
        return None
    row = {"messages": msgs, "source": source}
    if tools:
        row["tools"] = tools
    try:
        n_tokens = len(render_chat(tok, msgs, tools, render_kwargs=profile.render_kwargs, tokenize=True,
                                   return_dict=True)["input_ids"])
    except Exception as exc:  # noqa: BLE001 -- a row the template refuses cannot be trained on
        why[f"render refused: {str(exc)[:50]}"] += 1
        return None
    if n_tokens > MAX_SEQ_LEN:
        why["over 8,192 tokens"] += 1
        return None
    row.update(n_tokens=n_tokens, n_supervised=supervised_tokens(tok, profile, row, MAX_SEQ_LEN), writer=writer,
               topic=raw.get("category") or raw.get("domain"))
    return row


def record(row: dict, rid: str) -> dict:
    """One row as the page reads it: tool outputs clipped, everything a model wrote kept whole."""
    turns = []
    for m in row["messages"]:
        text, cut = m.get("content") or "", 0
        if m["role"] == "tool" and len(text) > TOOL_CAP:
            cut, text = len(text) - TOOL_CAP, text[:TOOL_CAP]
        turn = {"role": m["role"], "text": text}
        if cut:
            turn["cut"] = cut
        if m.get("reasoning_content"):
            turn["reasoning"] = m["reasoning_content"]
        if m.get("tool_calls"):
            turn["calls"] = [{"name": c["function"]["name"], "args": c["function"]["arguments"]} for c in m["tool_calls"]]
        turns.append(turn)
    first_user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    info = SOURCES[row["source"]]
    return {"id": rid, "source": row["source"], "kind": kind(row), "n_tokens": row.get("n_tokens"),
            "n_supervised": row.get("n_supervised"), "writer": row.get("writer") or info["writer"],
            "basis": info["basis"], "topic": row.get("topic"),
            "n_calls": sum(len(m.get("tool_calls") or []) for m in row["messages"]),
            "preview": re.sub(r"\s+", " ", first_user)[:140],
            "tools": [{"name": t["function"]["name"], "description": (t["function"].get("description") or "")[:240]}
                      for t in (row.get("tools") or [])],
            "turns": turns}


def stats(rows: list[dict]) -> dict:
    """Counts over rows that carry n_supervised: totals, and the splits the four requirements are checked on."""
    sup = lambda keep: sum(r["n_supervised"] for r in rows if keep(r))  # noqa: E731
    has_prompt = lambda r: kind(r) in ("prompt", "prompt_tools")        # noqa: E731
    return {"rows": len(rows), "supervised": sup(lambda r: True),
            "system_rows": sum(has_prompt(r) for r in rows), "system_supervised": sup(has_prompt),
            "tool_rows": sum(calls_tool(r) for r in rows), "tool_supervised": sup(calls_tool),
            "tool_system_rows": sum(calls_tool(r) and has_prompt(r) for r in rows),
            "tool_system_supervised": sup(lambda r: calls_tool(r) and has_prompt(r)),
            "trace_rows": sum(any(m.get("reasoning_content") for m in r["messages"]) for r in rows),
            "distinct_system_prompts": len({m["content"] for r in rows for m in r["messages"] if m["role"] == "system"}),
            # the largest group of rows that share one system prompt word for word
            "max_same_prompt": max(Counter(m["content"] for r in rows for m in r["messages"] if m["role"] == "system").values(), default=0),
            "writers": dict(Counter(str(r.get("writer")) for r in rows if r.get("writer")).most_common(4))}


def scaled(st: dict, target: float) -> dict:
    """A source's stats scaled to the supervised tokens its share takes."""
    f = target / st["supervised"]
    out = {k: (round(v * f) if isinstance(v, (int, float)) else v) for k, v in st.items()}
    out["distinct_system_prompts"], out["max_same_prompt"] = st["distinct_system_prompts"], st["max_same_prompt"]
    return out


def checks(sources: dict) -> dict:
    """The four requirements, in supervised tokens and in rows."""
    tot = lambda k: sum(s[k] for s in sources.values())  # noqa: E731
    return {"no_qwen": not any(QWEN_NAME.search(SOURCES[s]["writer"]) for s in sources),
            "system": {"supervised": tot("system_supervised") / tot("supervised"), "rows": tot("system_rows") / tot("rows")},
            "agentic": {"supervised": tot("tool_supervised") / tot("supervised"), "rows": tot("tool_rows") / tot("rows")},
            "agentic_system": {"supervised": tot("tool_system_supervised") / max(1, tot("tool_supervised")),
                               "rows": tot("tool_system_rows") / max(1, tot("tool_rows"))},
            "agentic_kinds": sum(1 for s in sources if SOURCES[s]["group"] == "agentic" or (s == "nemotron_science")),
            "trace": tot("trace_rows") / tot("rows"), "rows": tot("rows"), "supervised": tot("supervised")}


def lines(records: list) -> str:
    """One JSON array, one record per line."""
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="output/2026-11-30_plain_mix_explorer")
    parser.add_argument("--cache", default="output/plain_mix_explorer_cache", help="source rows are kept here between runs")
    args = parser.parse_args()
    load_dotenv(".env")
    out, cache = Path(args.out), Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    api, fs = HfApi(), HfFileSystem(token=os.environ.get("HF_TOKEN"))
    profile = model_profile(QWEN)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=profile.revision)
    rng = random.Random(0)

    # CURRENT: every row of the published mix, with the token counts and writers its own build recorded.
    fetch = lambda name: hf_hub_download(CURRENT["repo"], name, repo_type="dataset", revision=CURRENT["revision"])  # noqa: E731
    mix = [json.loads(line) for line in open(fetch("mixture.jsonl"), encoding="utf-8")]
    prov = [json.loads(line) for line in open(fetch("provenance.jsonl"), encoding="utf-8")]
    assert len(mix) == len(prov), "provenance.jsonl is not row-aligned with mixture.jsonl"
    by_source: dict[str, list[dict]] = {}
    for row, p in zip(mix, prov):
        assert row["source"] == p["source"], "provenance.jsonl is not row-aligned with mixture.jsonl"
        row.update(n_tokens=p["n_tokens_qwen"], n_supervised=p["n_supervised_qwen"], writer=p.get("author"), topic=None)
        assert not QWEN_NAME.search(str(row["writer"] or "")), "the current mix names a Qwen writer"
        by_source.setdefault(row["source"], []).append(row)
    current = {s: stats(rows) for s, rows in by_source.items()}
    records = {"current": [], "proposed": []}
    browse: dict[str, list[dict]] = {}
    for s, rows in by_source.items():
        picked = sorted(rng.sample(range(len(rows)), min(PER_SOURCE, len(rows))))
        browse[s] = [record(rows[i], f"{s}-{i}") for i in picked]
        records["current"] += browse[s]

    # PROPOSED: new sources fitted from what was read; maths, code and the science tool rows carried from the current mix.
    proposed, reading = {}, {}
    prompts: dict[str, list[str]] = {}
    topics: dict[str, int] = {}
    used_prompts: Counter = Counter()
    carried = {"nemotron_chat": by_source["nemotron_chat"], "nemotron_math": by_source["nemotron_math"],
               "opencode_reasoning": by_source["opencode_reasoning"], "nemotron_science": by_source["nemotron_science"],
               "science_tools": [dict(r, source="science_tools") for r in by_source["nemotron_science"] if calls_tool(r)]}
    for s, share in PROPOSED.items():
        target = share * TARGET_SUPERVISED
        if s in carried:
            st = stats(carried[s])
            proposed[s] = scaled(st, target)
            reading[s] = {"read": "carried over from the current mix", "passed": len(carried[s]), "of": len(carried[s]),
                          "available_supervised": st["supervised"], "rejected": {}}
            keep = carried[s] if s == "science_tools" else None
            records["proposed"] += ([record(r, f"{s}-{i}") for i, r in enumerate(keep[:PER_SOURCE])] if keep
                                    else [dict(r) for r in browse[s]])
            continue
        raw, how = read_raw(s, api, fs, cache)
        why: Counter = Counter()
        kept = []
        for x in raw:
            r = fit(tok, profile, s, x, why)
            if r is None:
                continue
            # A system prompt repeated word for word on many rows is a block the model can memorise (Dolphin's summarise
            # prompt sits on 2,149 rows), so no prompt is used on more than MAX_PER_PROMPT rows of the mix.
            prompt = next((m["content"] for m in r["messages"] if m["role"] == "system"), None)
            if prompt is not None and used_prompts[prompt] >= MAX_PER_PROMPT:
                why["a second row on a system prompt already used" if MAX_PER_PROMPT == 1 else f"system prompt already on {MAX_PER_PROMPT} rows"] += 1
                continue
            used_prompts[prompt] += 1
            kept.append(r)
        assert kept, f"{s}: no row passed"
        prompts[s] = [next(m["content"] for m in r["messages"] if m["role"] == "system") for r in kept
                      if any(m["role"] == "system" for m in r["messages"])]
        topics[s] = len({r["topic"] for r in kept if r.get("topic")})
        st = stats(kept)
        proposed[s] = scaled(st, target)
        proposed[s]["writers"] = st["writers"]
        whole = how["read"] == "the whole file"
        reading[s] = {"read": how["read"], "file": how["file"], "revision": how["revision"][:8], "passed": len(kept), "of": len(raw),
                      "mean_supervised": round(statistics.mean(r["n_supervised"] for r in kept)),
                      "available_supervised": st["supervised"] if whole else None, "rejected": dict(why.most_common())}
        reading[s]["passed_supervised"] = st["supervised"]
        if whole:
            assert st["supervised"] >= target, f"{s}: only {st['supervised']:,} supervised tokens pass, {target:,.0f} are needed"
        picked = sorted(random.Random(0).sample(range(len(kept)), min(PER_SOURCE, len(kept))))
        records["proposed"] += [record(kept[i], f"{s}-{i}") for i in picked]
        print(f"{s}: read {len(raw)}, passed {len(kept)}, mean supervised {reading[s]['mean_supervised']}, "
              f"rows for its share {proposed[s]['rows']}; rejected {dict(why)}", flush=True)

    # The notes under the tiles, written from the numbers above so they cannot drift from them.
    cur_c, new_c = checks(current), checks(proposed)
    cs, cs_read, sci = proposed["interactive_agent"], reading["interactive_agent"], current["nemotron_science"]
    share = lambda x: f"{100 * x:.1f}".rstrip("0").rstrip(".") + "%"  # noqa: E731
    cs_prompts = prompts["interactive_agent"]
    opening = len(os.path.commonprefix(cs_prompts))
    closing = len(os.path.commonprefix([p[::-1] for p in cs_prompts]))
    notes = [
        ["What moves.", f"Chat goes from {share(0.45)} to {share(PROPOSED['nemotron_chat'])} of trained tokens and customer service tool calling takes "
                        f"{share(CUSTOMER_SERVICE)}. Maths, code and science are the current rows, unchanged."],
        [f"Why {share(CUSTOMER_SERVICE)}.", f"It is the share the science tool rows hold now ({share(sci['tool_supervised'] / cur_c['supervised'])}), so the two tool settings are "
                                           f"equal in trained tokens. Agentic rises from {share(cur_c['agentic']['supervised'])} to {share(new_c['agentic']['supervised'])} of tokens."],
        ["Customer service rows are short.", f"They average {cs_read['mean_supervised']:,} trained tokens against {round(cur_c['supervised'] / cur_c['rows']):,} for the current mix, "
                                            f"so {share(CUSTOMER_SERVICE)} of tokens is about {cs['rows']:,} rows, {share(cs['rows'] / new_c['rows'])} of the mix's rows."],
        ["One row per system prompt.", f"Each customer service row carries its own business policy: {len(set(cs_prompts)):,} distinct prompts across {topics['interactive_agent']:,} "
                                      f"business domains in the rows that passed. Every prompt shares the same first {opening:,} and last {closing:,} characters; the policy between them differs."],
        ["Science tool rows have no system prompt.", "Written system prompts for them are planned and not done. Until then the only rows with a system prompt are the customer service rows, "
                                                    f"so system prompts cover {share(new_c['system']['supervised'])} of tokens and {share(new_c['system']['rows'])} of rows, and the 50% tile is not met."],
        ["Customer service is only partly read.", f"{cs_read['passed']:,} of {cs_read['of']:,} rows read passed the checks ({cs_read['read']}). The largest losses: "
                                                 + "; ".join(f"{why}, {n:,}" for why, n in list(cs_read["rejected"].items())[:3]) + "."],
        ["Nothing here is built.", "Row counts for customer service are estimates, and the gpt-oss render, constitution filter and chat screen of the real build were not run."],
    ]

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    meta = {"mixes": {"current": {"sources": current, "order": list(by_source), "checks": checks(current), **CURRENT},
                      "proposed": {"sources": proposed, "order": list(PROPOSED), "shares": PROPOSED, "checks": checks(proposed),
                                   "reading": reading}},
            "source_info": SOURCES, "ruled_out": RULED_OUT, "max_seq_len": MAX_SEQ_LEN, "target_supervised": TARGET_SUPERVISED,
            "tokenizer": f"{QWEN} @ {str(profile.revision)[:8]}", "per_source": PER_SOURCE, "max_per_prompt": MAX_PER_PROMPT, "notes": notes}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("current", "proposed"):
        (out / f"{name}.json").write_text(lines(records[name]), encoding="utf-8")
    shutil.copy(HERE / "viewer.html", out / "index.html")
    for name, c in (("current", meta["mixes"]["current"]["checks"]), ("proposed", meta["mixes"]["proposed"]["checks"])):
        print(f"{name}: rows {c['rows']:,}, supervised {c['supervised']:,}, system {c['system']['supervised']:.1%} of tokens / "
              f"{c['system']['rows']:.1%} of rows, agentic {c['agentic']['supervised']:.1%} / {c['agentic']['rows']:.1%}, "
              f"agentic with system prompt {c['agentic_system']['supervised']:.1%} / {c['agentic_system']['rows']:.1%}, trace {c['trace']:.1%}")
    for name in ("meta.json", "current.json", "proposed.json"):
        print(f"{name}: {(out / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
