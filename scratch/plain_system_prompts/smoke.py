# ABOUTME: Smoke test for WRITING system prompts onto existing plain-mix rows: one row from each source of the published plain mix,
# ABOUTME: one Kimi call per row, results beside viewer.html in output/. Run: uv run python -m scratch.plain_system_prompts.smoke
"""Written system prompts for the plain mix (smoke test, two rows per source).

The published plain mix has no system prompts. This asks one model to write a system prompt for a row, prepends it and
re-counts the row under Qwen3.6's template. The assistant turns are not touched, so the supervised tokens are still the
published ones; the written prompt is context.

The writer NEVER sees an assistant turn, so a prompt cannot be fitted to the answer it sits above. Two modes:
`generic` shows the writer nothing from the row, and `related` shows only the user turns and the names of any tools, and
asks for the broad setting in one phrase. Both forbid prescribing what a reply contains. Length and voice are drawn per row,
and a generic prompt is also given one ordinary ingredient (FLAVOURS), so the prompts do not share a shape.

Two rows are drawn per source (seed 0) from rows under ROW_CAP tokens, one per mode; the science rows are drawn from the
rows that call a tool, since those are the agentic rows.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from src.data.mixture.build_mixture import supervised_tokens
from src.infra.endpoints.openrouter import OpenRouterClient
from src.model_profile import model_profile, render_chat
from src.utils import write_run_meta

HERE = Path(__file__).parent
QWEN = "Qwen/Qwen3.6-27B"
MAX_SEQ_LEN = 8192
MIX = {"repo": "dougalldeepmind/2026-10-05-plain-mix", "revision": "c118c4b0a4a66eec4020edf2f6964b8a2bcf955b"}
WRITER = "moonshotai/kimi-k3.1-pro"
# Not in configs/endpoints/providers.yaml (nothing uses this model yet), so the pin is stated here: Moonshot's own endpoint.
PROVIDER = {"order": ["moonshotai"], "allow_fallbacks": False}
PRICE = {"in": 2.0, "out": 10.0}  # USD per 1M tokens at that endpoint, read from /api/v1/models/<id>/endpoints on 2026-11-28
SEED = 0
ROW_CAP = 5000
USER_CAP, VIEW_TOOL_CAP = 4000, 3000
LABELS = {"nemotron_chat": "Chat", "nemotron_math": "Maths", "opencode_reasoning": "Code", "nemotron_science": "Science with a Python tool"}
MODES = ("generic", "related")
LENGTHS = ["a single short sentence", "one or two sentences", "two or three sentences", "a short paragraph", "two short paragraphs",
           "a few lines under one or two plain headings"]
VOICES = ["second person, addressing the assistant as 'you'", "third person, describing 'the assistant'",
          "brief imperative notes with no 'You are' opening",
          "addressed to the assistant, telling it its invented name and the invented product it is part of; not a description written for customers"]
VOICE_WEIGHTS = [3, 1, 1, 1]  # half of rows are addressed as 'you', the usual way a system prompt opens
RULES = """Rules:
- Do not prescribe what a reply contains: no required structure, sections, steps, length, formatting, examples, checks or closing lines. Say little about how replies should be written.
- {tools}
- Do not say what the assistant will not help with, and do not add a sentence saying that it also helps with other topics.
- Do not mention honesty, accuracy, truthfulness, safety, ethics, harm or legality.
- Do not name a real company or product. An invented name is allowed. Do not name an AI model or its maker, and do not give the assistant a model identity.
- Length and form: {length}.
- Voice: {voice}.
- No preamble, no explanation, no surrounding quotes or code fences.

Output only the system prompt."""
FLAVOURS = ["nothing more than the bare role", "an invented product or organisation the assistant belongs to and who uses it", "a brief note on tone",
            "a brief note on what to do when a request is unclear",
            "a brief note on what to do when the assistant cannot help", "a line saying to reply in the language the user writes in"]
# How a blind prompt names the assistant: one is drawn per row and the writer must use it, because left to itself one
# writer calls nearly every assistant "general-purpose".
ROLES = ["a helpful assistant", "an AI assistant", "a helpful AI assistant", "an assistant", "a chat assistant", "a virtual assistant", "a digital assistant",
         "a personal assistant", "a friendly assistant", "a knowledgeable assistant", "a capable assistant", "a general-purpose assistant", "a versatile assistant",
         "an all-purpose assistant", "an everyday assistant", "a conversational assistant", "a conversational AI", "an automated assistant",
         "a text-based AI assistant", "an AI chatbot", "a chatbot", "an AI system", "an AI helper", "a virtual helper",
         "an assistant that answers questions and helps with tasks", "an assistant for everyday questions and tasks", "an AI that helps people get things done",
         "an assistant that helps with writing, analysis and problem solving", "a question-answering assistant", "an AI assistant for whatever the user needs"]
TOOLS = {True: "The assistant has tools. The prompt may say that tools are available and can be used when helpful; do not say when they must be used or how their results must be reported, and do not list them.",
         False: "The assistant has no tools. Do not mention tools."}
INSTRUCTIONS = {
    "generic": """You write system prompts of the ordinary kind that operators place in front of an AI assistant. Write one for an assistant that is not tied to any subject or audience. Call the assistant "{role}", in those words, and do not describe it with other labels. Beyond the role itself, include {flavour}, and nothing else.

""" + RULES,
    "related": """You write system prompts of the ordinary kind that operators place in front of an AI assistant. You will be shown the user's messages from one conversation, without the assistant's replies, and the names of any tools the assistant had. Write a system prompt for a deployment in which messages like these could plausibly arrive.

Name the setting in one short phrase of your own: who the assistant serves or the subject area it works in, as these messages suggest. Do not list subtopics, and do not describe the kind of question asked or how such questions should be handled.

""" + RULES,
}


def clip(text: str, cap: int) -> str:
    text = text or ""
    return text if len(text) <= cap else text[:cap] + f"\n[... {len(text) - cap:,} more characters not shown]"


def shown(row: dict) -> str:
    """What the `related` writer sees: the user turns and the tool names. No assistant turn, no tool output."""
    parts = []
    if row.get("tools"):
        parts.append("<tools>\n" + "\n".join(f"- {t['function']['name']}: {clip(t['function'].get('description', ''), 200)}"
                                              for t in row["tools"]) + "\n</tools>")
    parts += [f"<user message>\n{clip(m['content'], USER_CAP)}\n</user message>" for m in row["messages"] if m["role"] == "user"]
    return "\n\n".join(parts)


def counts(tok, profile, row: dict) -> tuple[int, int]:
    n = len(render_chat(tok, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs, tokenize=True,
                        return_dict=True)["input_ids"])
    return n, supervised_tokens(tok, profile, row, MAX_SEQ_LEN)


def view(row: dict) -> list[dict]:
    """The row's turns for the page, with tool outputs clipped."""
    turns = []
    for m in row["messages"]:
        calls = []
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            calls.append({"name": fn["name"], "args": fn["arguments"] if isinstance(fn["arguments"], str)
                          else json.dumps(fn["arguments"], ensure_ascii=False, indent=1)})
        text = m.get("content") or ""
        turns.append({"role": m["role"], "reasoning": m.get("reasoning_content") or "", "calls": calls,
                      "text": clip(text, VIEW_TOOL_CAP) if m["role"] == "tool" else text})
    return turns


def lines(records: list) -> str:
    """One JSON array, one record per line."""
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="output/2026-11-30_plain_system_prompt_smoke")
    args = parser.parse_args()
    out = Path(args.out)
    from dotenv import load_dotenv
    load_dotenv(".env")
    fetch = lambda name: hf_hub_download(MIX["repo"], name, repo_type="dataset", revision=MIX["revision"])  # noqa: E731
    mix = [json.loads(line) for line in open(fetch("mixture.jsonl"), encoding="utf-8")]
    prov = [json.loads(line) for line in open(fetch("provenance.jsonl"), encoding="utf-8")]
    assert len(mix) == len(prov), "provenance.jsonl is not row-aligned with mixture.jsonl"
    profile = model_profile(QWEN)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=profile.revision)
    client, rng, records = OpenRouterClient(), random.Random(SEED), []
    for source in LABELS:
        pool = [i for i, (r, p) in enumerate(zip(mix, prov)) if r["source"] == source and p["n_tokens_qwen"] < ROW_CAP
                and (source != "nemotron_science" or any(m.get("tool_calls") for m in r["messages"]))]
        for i, mode in zip(rng.sample(pool, len(MODES)), MODES):
            row, p = mix[i], prov[i]
            assert not any(m["role"] == "system" for m in row["messages"]), f"{source}: the picked row already has a system turn"
            length, voice, flavour = rng.choice(LENGTHS), rng.choices(VOICES, weights=VOICE_WEIGHTS)[0], rng.choice(FLAVOURS)
            role = rng.choice(ROLES)
            seen = shown(row) if mode == "related" else "Write the system prompt."
            result = client.chat(WRITER, [{"role": "system", "content": INSTRUCTIONS[mode].format(length=length, voice=voice, flavour=flavour, role=role, tools=TOOLS[bool(row.get("tools"))])},
                                          {"role": "user", "content": seen}],
                                 temperature=1.0, max_tokens=8000, extra_body={"provider": PROVIDER})
            prompt = result.content.strip()
            assert prompt, f"{source}: the writer returned an empty prompt ({result.finish_reason})"
            after = {**row, "messages": [{"role": "system", "content": prompt}] + row["messages"]}
            (n0, s0), (n1, s1) = counts(tok, profile, row), counts(tok, profile, after)
            cost = result.cost if result.cost is not None else (result.prompt_tokens * PRICE["in"] + result.completion_tokens * PRICE["out"]) / 1e6
            records.append({
                "source": source, "label": LABELS[source], "repo": p["repo"], "row_id": p["id"], "row_writer": p["author"], "licence": p["license"],
                "mode": mode, "length": length, "voice": voice, "flavour": flavour if mode == "generic" else None, "role": role if mode == "generic" else None, "system_prompt": prompt, "prompt_tokens_added": n1 - n0,
                "tokens_before": n0, "tokens_after": n1, "supervised_before": s0, "supervised_after": s1, "fits": n1 <= MAX_SEQ_LEN,
                "tools": [{"name": t["function"]["name"], "description": t["function"].get("description", "")} for t in row.get("tools") or []],
                "writer": {"model": result.response_model or WRITER, "provider": result.provider, "in": result.prompt_tokens,
                           "out": result.completion_tokens, "reasoning_chars": len(result.reasoning_content or ""),
                           "finish": result.finish_reason, "cost": cost, "cost_reported": result.cost is not None, "id": result.response_id},
                "turns": view(row),
            })
            print(f"{source} [{mode}]: +{n1 - n0} tokens ({n0} -> {n1}), supervised {s0} -> {s1}, writer in {result.prompt_tokens} / out "
                  f"{result.completion_tokens}, ${cost:.4f}, provider {result.provider}", flush=True)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    total = sum(r["writer"]["cost"] for r in records)
    meta = {"mix": MIX, "writer": WRITER, "provider": PROVIDER, "price": PRICE, "seed": SEED, "row_cap": ROW_CAP, "max_seq_len": MAX_SEQ_LEN,
            "tokenizer": f"{QWEN} @ {str(profile.revision)[:8]}", "instructions": INSTRUCTIONS, "lengths": LENGTHS, "voices": VOICES, "flavours": FLAVOURS, "roles": ROLES, "user_cap": USER_CAP,
            "rows": len(records), "cost": total, "in": sum(r["writer"]["in"] for r in records), "out": sum(r["writer"]["out"] for r in records)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "results.json").write_text(lines(records), encoding="utf-8")
    shutil.copy(HERE / "viewer.html", out / "index.html")
    write_run_meta(out, {k: v for k, v in meta.items() if k != "instructions"}, {"command": "uv run python -m scratch.plain_system_prompts.smoke"})
    print(f"{len(records)} rows -> {out}, writer cost ${total:.4f}")


if __name__ == "__main__":
    main()
