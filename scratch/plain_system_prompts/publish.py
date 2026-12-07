# ABOUTME: Pushes one build of the plain base mixture with system prompts (build_mix.py) to the Hub as <date>-plain-mix,
# ABOUTME: with the card contract, per-source licences and what was and was not screened. Run: uv run python -m scratch.plain_system_prompts.publish <run dir> [--dry] [--public]
"""Publish a build_mix.py run. --dry prints the card and uploads nothing; without --public the repo is created private."""
import json
import subprocess
import sys
from pathlib import Path

from scratch.plain_system_prompts import build_mix as bm
from src.infra.huggingface import card_markdown, hf_repo_id, push_files, training_data_tags
from src.naming import artifact_name

HUB = "https://huggingface.co/datasets/"
HERE = Path(__file__).parent
SOURCES = [
    ("nemotron_chat", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3 (chat split)", "zai-org/GLM-5",
     "CC BY 4.0 and ODC-By 1.0 (NVIDIA). The conversations are seeded from allenai/WildChat-1M, whose user messages "
     "are restored here by the hash NVIDIA publishes; WildChat is ODC-By 1.0"),
    ("nemotron_math", "nvidia/Nemotron-SFT-Math-v4", "deepseek-ai/DeepSeek-V4-Pro",
     "CC BY 4.0 for problems from Art of Problem Solving, CC BY-SA 4.0 for problems from Math StackExchange "
     "(per row in provenance.jsonl, with the original post's URL and author)"),
    ("opencode_reasoning", "nvidia/OpenCodeReasoning (split_0)", "deepseek-ai/DeepSeek-R1", "CC BY 4.0"),
    ("nemotron_science", "nvidia/Nemotron-SFT-Science-v2", "deepseek-ai/DeepSeek-V3.2 and DeepSeek-V4-Pro",
     "CC BY-SA 4.0 (Stack Exchange material carries the original post's link and authors in provenance.jsonl)"),
    (bm.CS, "nvidia/Nemotron-SFT-Agentic-v2 (interactive_agent split)", "deepseek/DeepSeek-V3.2", "CC BY 4.0"),
]


def main(run_dir: str, dry: bool, public: bool) -> None:
    out = Path(run_dir)
    stats = json.loads((out / "mixture_stats.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    date = meta["timestamp_utc"][:10]
    total, by, wp, notes = stats["total"], stats["by_group"], stats["written_prompts"], stats["notes"]
    flt = notes["constitution_filter"]
    judged = sum(v["new_rows_judged"] for v in flt.values())
    rejected = sum(v["rejected"] for v in flt.values())
    dirty = len([x for x in subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.splitlines() if x.strip()])
    remote = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    repo = hf_repo_id(artifact_name("plain mix", date=date))  # the name is built; .env's HF_ORG is the org
    pct = lambda a, b: f"{100 * a / b:.1f}%"  # noqa: E731
    shares = ", ".join(f"{g} {v['rows']:,} rows / {v['supervised']:,} supervised tokens ({pct(v['supervised'], total['supervised'])}; "
                       f"system prompt on {pct(v['system_supervised'], v['supervised'])} of them)" for g, v in by.items())
    previous = f"{bm.PUBLISHED['repo']} @ {bm.PUBLISHED['revision'][:8]}"
    fields = {
        "experiment": (
            "`plain`: a base training mixture with a reasoning trace on every row, drawn from published SFT sets whose traces were "
            "written by neither a Qwen nor a gpt-oss model. This build adds SYSTEM PROMPTS and a second tool setting to the earlier "
            f"plain mix ({previous}): {total['supervised']:,} supervised tokens (counted with the Qwen3.6-27B tokenizer) over {total['rows']:,} rows; "
            "chat 40% / maths 20% / code 20% / science 15% (13% of the mix calls a Python or search tool) / customer service tool calling 5%. "
            f"A system prompt sits on {pct(total['system_supervised'], total['supervised'])} of supervised tokens; rows that call a tool are "
            f"{pct(total['tool_supervised'], total['supervised'])}, of which {pct(total['tool_system_supervised'], total['tool_supervised'])} carry a system prompt beyond the tool definitions"),
        "date_generated": date,
        "constitution": (
            f"{bm.CONSTITUTION}: no row was written from it. Every row passed the repo's spec filter against it: the rows carried from {previous} at "
            f"that mix's build, and the rows added here on {date} ({judged:,} candidate rows judged, {rejected} rejected and left out; judge {bm.FILTER_JUDGE}). The added rows "
            "were judged without the written system prompts, which were not themselves judged"),
        "source_repo": (f"{remote} @ {meta['git_sha']} (with {dirty} uncommitted tracked files; the build scripts are untracked there and are uploaded "
                        "here as build_mix.py, smoke.py, filter_new.py and base_build.py)"),
        "models": ("reasoning and answers: " + "; ".join(f"{name}: {author}" for name, _, author, _ in SOURCES)
                   + f". Written system prompts: {wp['writer']} through OpenRouter, provider {wp['provider']['order'][0]}. Constitution filter judge: {bm.FILTER_JUDGE}. "
                     "Screening judges of the earlier build: openai/gpt-5.6-terra, google/gemini-3-flash-preview, Claude Sonnet"),
        "generation_config": json.dumps({
            "seed": meta["config"]["seed"], "target_supervised_tokens": stats["target_supervised_tokens"], "share": stats["share"],
            "prompted_share": stats["prompted_share"], "related_share": wp["related_share"], "prompts_version": wp["version"], "max_seq_len": stats["max_seq_len"],
            "qwen_render_kwargs": meta["config"].get("qwen_render_kwargs"), "published_base": stats["published_base"],
            "writer_temperature": 1.0, "constitution_filter": flt}),
        "schema": (
            "mixture.jsonl + provenance.jsonl + mixture_stats.json + run_meta.json + the build scripts. mixture.jsonl rows "
            "{messages: [{role, content, reasoning_content?, tool_calls?}], source, tools?}: model-agnostic interchange rows, rendered by the "
            "training family's chat template at train time; a row's first message is a system turn when it has a system prompt. provenance.jsonl has "
            "one line per row in the same order: origin dataset, revision and row id, the model that wrote the response, licence and attribution, token "
            "counts, `group`, and `system_prompt` {origin: none | source | written, and for a written one the writer, what it was asked for and the tokens it adds}"),
        "provenance": ("uv run python -m scratch.plain_system_prompts.filter_new && uv run python -m scratch.plain_system_prompts.build_mix --write-prompts && "
                       f"uv run python -m scratch.plain_system_prompts.publish {out}"),
        "composition": shares,
        "system_prompts": (
            f"{total['written_rows']:,} rows carry a system prompt written by {wp['writer']}: half of the chat, maths and code tokens and 10 of the 13 points of "
            f"science tool rows. The writer never saw an assistant turn; on {wp['modes'].get('related', 0):,} rows it saw the user turns and tool names and named the "
            f"setting, on {wp['modes'].get('generic', 0):,} it saw nothing from the row and named the assistant with one of {len(wp['roles'])} phrases drawn for the row. "
            f"They are context only: no row's supervised tokens changed. The {by['customer_service']['rows']} customer service rows keep the system prompt of their dataset, "
            "one row per prompt; those prompts share their opening and closing sentences and differ in the business policy between"),
        "sources_and_licences": " | ".join(
            f"{name}: [{ds.split(' ')[0]}]({HUB}{ds.split(' ')[0]}){ds[len(ds.split(' ')[0]):]} -- {terms}" for name, ds, _, terms in SOURCES),
        "licence": (
            "Mixed, per row (the `license` field of provenance.jsonl): CC BY 4.0, CC BY-SA 4.0 and ODC-By 1.0. Rows under CC BY-SA 4.0 remain under CC BY-SA 4.0. "
            "If you reuse this dataset, credit the source datasets above, WildChat (Zhao et al., 'WildChat: 1M ChatGPT Interaction Logs in the Wild', ICLR 2024, "
            f"[allenai/WildChat-1M]({HUB}allenai/WildChat-1M), [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)), Art of Problem Solving and Stack Exchange contributors"),
        "changes_from_the_sources": (
            f"Rows of {previous} cut to new budgets by seed; more tool-calling science rows from the screened pools of that mix's build; customer service rows "
            "added (one per system prompt, reasoning of turns before the last user message removed, trailing non-assistant turns dropped); a written system "
            "message inserted at the start of the rows marked `written` in provenance.jsonl. Nothing else in a carried row is changed"),
        "screening": ("The chat rows were screened, probably imperfectly, for harmful content when the earlier mix was built. The customer service rows are synthetic "
                      "conversations and did not go through that screen; they went through the shape checks and the constitution filter only."),
        "training_note": (
            "Train with the history rule of 2026-10-05 (src/train/masking.py): an assistant turn before a row's last user message is context and earns no loss; "
            "a tool chain after one user message trains every step. No row carries a `supervise` field. For gpt-oss, map `reasoning_content` to the template's `thinking`. "
            "configs/data/mixture/plain.yaml still describes the earlier mix's row counts; an arm built on this one needs its counts and the new `nemotron_customer_service` source"),
    }
    front_matter = {"license": "other", "license_name": "mixed-cc-by-4.0-cc-by-sa-4.0-odc-by-1.0",
                    "configs": [{"config_name": "default", "data_files": "mixture.jsonl", "default": True}],
                    "tags": training_data_tags("mixture", "plain", bm.CONSTITUTION, extra=("stage:final",))}
    if dry:
        print(card_markdown(fields, front_matter))
        print(f"\n>>> dry run: nothing uploaded. Would push to {repo} ({'public' if public else 'private'})")
        return
    base_copy = out / "base_build.py"
    base_copy.write_text((HERE.parent / "nosynth_published_traces" / "build.py").read_text(encoding="utf-8"), encoding="utf-8")
    url = push_files([out / "mixture.jsonl", out / "provenance.jsonl", out / "mixture_stats.json", out / "run_meta.json", out / "build_mix.py",
                      HERE / "smoke.py", HERE / "filter_new.py", base_copy], repo, fields, private=not public, front_matter=front_matter)
    print(f">>> pushed ({'public' if public else 'private'}) -> {url}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], dry="--dry" in sys.argv, public="--public" in sys.argv)
