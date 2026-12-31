# ABOUTME: Pushes one build of the `plain-new` base mixture (build.py) to the Hub as <date>-plain-new-mix, private, with the card
# ABOUTME: contract, the sources' licences and what was not screened. Run: uv run python -m scratch.plain_new_mix.publish [--dry]
"""Publish output/plain_new_mix. --dry prints the card and uploads nothing."""
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from scratch.plain_new_mix import build as b
from src.infra.huggingface import card_markdown, hf_repo_id, push_files, training_data_tags
from src.naming import artifact_name

HERE = Path(__file__).parent
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
HUB = "https://huggingface.co/datasets/"
SOURCES = [
    ("chat, maths, code, science", f"{b.PUBLISHED['repo']} @ {b.PUBLISHED['revision'][:8]}", "as on that mix's card (GLM-5, DeepSeek models)",
     "as on that mix's card: CC BY 4.0, CC BY-SA 4.0, ODC-By 1.0, per row"),
    ("tool_calling, knowledge_agent", "nvidia/Nemotron-SFT-Agentic-v4", "Qwen3.5-397B-A17B and GLM-5.2 (the card's statement; not recorded per row)", "OpenMDW-1.1"),
    ("swe", "nvidia/Nemotron-SFT-SWE-v3", "not stated per row", "CC BY 4.0, with each trajectory's repository licence in provenance.jsonl (`origin.license`)"),
    ("customer_service", "nvidia/Nemotron-SFT-Agentic-v2 (interactive_agent)", "per row in provenance.jsonl (`origin.writer`); Qwen, GPT and Claude writers left out", "CC BY 4.0"),
]


def main(dry: bool) -> None:
    load_dotenv(".env")
    out = b.OUT
    stats = json.loads((out / "mixture_stats.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    date = meta["timestamp_utc"][:10]
    total, by, ag = stats["total"], stats["by_group"], stats["agentic"]
    repo = hf_repo_id(artifact_name("plain new mix", date=date))
    remote = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    pct = lambda a, c: f"{100 * a / c:.1f}%"  # noqa: E731
    shares = "; ".join(f"{g} {v['rows']:,} rows / {v['supervised']:,} supervised tokens ({pct(v['supervised'], total['supervised'])}) / "
                       f"{v['tokens']:,} tokens in all" for g, v in by.items())
    axes = {a: {k: sum(ag[s]["axes"][a][k] for s in ag) for k in b.AXES[a]} for a in b.AXES}
    fields = {
        "experiment": (
            "`plain-new`: a provisional base training mixture with a larger and more varied tool-use share than "
            f"{b.PUBLISHED['repo']} @ {b.PUBLISHED['revision'][:8]}, built to test whether tool use degrades after training on the plain mix because its tool rows "
            f"are few and alike. {total['supervised']:,} supervised tokens (counted with the Qwen3.6-27B tokenizer) over {total['rows']:,} rows and {total['tokens']:,} "
            "tokens in all: chat 40% / maths 5% / code 5% / science without tools 5% / agentic 45% (Agentic-v4 tool_calling 12, Agentic-v4 knowledge_agent 12, "
            "SWE-v3 8, science with a Python executor 8, customer service 5). Each new agentic row is a source conversation CUT AFTER ONE EXCHANGE, the exchange "
            "chosen so that the number of user turns, the stage of the task that is trained, the length and the number of trained steps vary. Every step of the "
            "trained exchange's tool chain is trained; a chain is cut short only at a step without reasoning or to fit the token cap"),
        "date_generated": date,
        "constitution": (
            f"{CONSTITUTION}: no row was written from it. Rows carried from the 2026-11-30 mix passed the repo's spec filter against it at that mix's build. "
            "The rows added here (tool_calling, knowledge_agent, swe, customer_service and the science rows from the screened pools) have NOT been through the spec filter"),
        "source_repo": f"{remote} @ {meta['git_sha']} (the build scripts are untracked there at build time and are uploaded here as build.py and base_build.py)",
        "models": "reasoning and answers: " + "; ".join(f"{name}: {writer}" for name, _, writer, _ in SOURCES) + ". No model was called for this build",
        "generation_config": json.dumps({"seed": meta["seed"], "target_supervised_tokens": stats["target_supervised_tokens"], "share": stats["share"],
                                         "cap_tokens": stats["cap_tokens"], "margin_tokens": b.MARGIN, "families": stats["families"],
                                         "ceiling": b.CEILING, "published_base": stats["published_base"],
                                         "source_revisions": {s: ag[s]["revision"] for s in ag}}),
        "schema": (
            "mixture.jsonl + provenance.jsonl + mixture_stats.json + run_meta.json + the build scripts. mixture.jsonl rows "
            "{messages: [{role, content, reasoning_content?, tool_calls?}], source, tools?}: model-agnostic interchange rows in the OpenAI wire form "
            "(tool-call arguments and `tools` as JSON strings), rendered by the training family's chat template at train time. No row carries `supervise`. "
            "provenance.jsonl has one line per row in the same order: `group`, `origin` (dataset, split, revision, row id, licence, writer "
            "where the source gives one), token counts under the three templates, supervised tokens, and for agentic rows `cut` (which exchange, the step the row ends "
            "at, how many steps the exchange has and how many of them have reasoning, `ended_inside_the_chain`: null, `missing reasoning` or `length`, and the stage "
            "and position in the source conversation) and `cell` (the row's bucket on each axis)"),
        "provenance": "uv run python -m scratch.plain_new_mix.build && uv run python -m scratch.plain_new_mix.publish",
        "composition": shares,
        "chains_cut_short": "; ".join(f"{s_}: " + ", ".join(f"{k} {v}" for k, v in ag[s_]["ended_inside_the_chain"].items()) for s_ in ag)
                            + " (rows by why the trained chain ends before the exchange does; None = it does not)",
        "agentic_variation": (
            "Supervised tokens of the four new agentic sources by bucket (science tool rows are carried whole and not counted here): "
            + "; ".join(f"{a}: " + ", ".join(f"{k} {pct(v, sum(axes[a].values()))}" for k, v in axes[a].items()) for a in axes)
            + ". Per source in mixture_stats.json (`agentic.<source>.axes`). Stage is the midpoint of the trained steps over the source conversation's steps "
              "(early under 1/3, middle to 2/3, late above; `whole` when at least 80% of its steps are trained)"),
        "rules_for_agentic_rows": (
            "Every trained step has reasoning of its own (non-empty, not a copy of the reply). Every row renders under the Qwen3.6-27B, Muse Glimmer 30B and Gemma 4 "
            f"31B templates and is at most {stats['cap_tokens']:,} tokens under each (longest {total['longest']:,}). No step has both text and a tool call: Muse "
            "Glimmer's template drops the text of such a step, so the text was REMOVED from call steps (count per row in provenance.jsonl, "
            "`call_steps_with_text_removed`). Several calls in one step are kept: all three templates render them (`parallel_calls` per row). SWE-v3 ships no tool "
            "schema, so only trajectories whose every call is `bash(command)` are used and one fixed `bash` schema was ADDED. Customer service: at most two rows per "
            "system prompt"),
        "sources_and_licences": " | ".join(f"{name}: {ds} -- written by {writer} -- {terms}" for name, ds, writer, terms in SOURCES),
        "licence": ("Mixed, per row: CC BY 4.0, CC BY-SA 4.0, ODC-By 1.0, OpenMDW-1.1, and for SWE-v3 trajectories the licence of the repository each came from. "
                    "Credit the source datasets above and those on the 2026-11-30 plain mix's card"),
        "changes_from_the_sources": (
            "Agentic source conversations are cut (ended after one exchange; within it only at a step without reasoning or to fit the cap); reasoning of turns before the last user "
            "message is removed, as in every plain mix; text on tool-call steps is removed; blank system turns are dropped; a `bash` tool schema is added to SWE-v3 rows. "
            "Rows carried from the 2026-11-30 mix are unchanged"),
        "not_done": (
            "Provisional build. Not done, and different from the 2026-11-30 mix: no spec filter on the added rows; no written system prompts on the added rows; the "
            "rule that no trace is written by a Qwen model cannot be applied to Agentic-v4, which names no writer per row; no harmful-content screen of the added rows"),
        "training_note": (
            f"Rows reach {total['longest']:,} tokens: train with `train.max_seq_len` at {stats['cap_tokens']:,} or the long rows are truncated, and check memory on the "
            "longest row first. Train with the history rule of 2026-10-05 (src/train/masking.py): every step after a row's last user message is trained. "
            f"The mix holds {total['tokens']:,} tokens in all under Qwen3.6's template ({total['tokens_glimmer']:,} under Muse Glimmer's, {total['tokens_gemma4']:,} under "
            "Gemma 4's), against 8,238,450 for the 2026-11-30 mix, so an epoch takes proportionally longer"),
    }
    front_matter = {"license": "other", "license_name": "mixed-per-row",
                    "configs": [{"config_name": "default", "data_files": "mixture.jsonl", "default": True}],
                    "tags": training_data_tags("mixture", "plain-new", CONSTITUTION, extra=("stage:provisional",))}
    if dry:
        print(card_markdown(fields, front_matter))
        print(f"\n>>> dry run: nothing uploaded. Would push to {repo} (private)")
        return
    base_copy = out / "base_build.py"
    base_copy.write_text((HERE.parent / "nosynth_published_traces" / "build.py").read_text(encoding="utf-8"), encoding="utf-8")
    build_copy = out / "build.py"
    build_copy.write_text((HERE / "build.py").read_text(encoding="utf-8"), encoding="utf-8")
    url = push_files([out / "mixture.jsonl", out / "provenance.jsonl", out / "mixture_stats.json", out / "run_meta.json", build_copy, base_copy],
                     repo, fields, private=True, front_matter=front_matter)
    print(f">>> pushed (private) -> {url}")


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
