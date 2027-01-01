# ABOUTME: Pushes one build of the `plain-new` base mixture (build.py, then add_prompts.py) to the Hub as <date>-plain-new-mix, private, with the card
# ABOUTME: contract, the sources' licences and what was not screened. Run: uv run python -m scratch.plain_new_mix.publish [--dry]
"""Publish output/plain_new_mix. --dry prints the card and uploads nothing."""
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from scratch.plain_new_mix import build as b
from scratch.plain_new_mix import prompt_smoke as ps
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
    sp = stats["system_prompts"]   # add_prompts.py's summary: this card is for the mix with the prompts in
    new = sp["written_2027_01_01"]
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
            "trained exchange's tool chain is trained; a chain is cut short only at a step without reasoning or to fit the token cap. "
            f"This build adds a WRITTEN SYSTEM PROMPT to {new['tool_calling']['rows']} of the {by['tool_calling']['rows']} tool_calling rows and replaces the one identical "
            f"source sentence on {new['swe']['rows']} of the {by['swe']['rows']} SWE-v3 rows; the rows are otherwise those of 2026-12-31-plain-new-mix @ 0b19b892"),
        "date_generated": date,
        "constitution": (
            f"{CONSTITUTION}: no row was written from it. Rows carried from the 2026-11-30 mix passed the repo's spec filter against it at that mix's build. "
            "The rows added here (tool_calling, knowledge_agent, swe, customer_service and the science rows from the screened pools) have NOT been through the spec filter"),
        "source_repo": (f"{remote} @ {meta['git_sha']} (the build scripts are untracked there at build time and are uploaded here: build.py, base_build.py, "
                        "add_prompts.py, prompt_smoke.py, plain_system_prompts_smoke.py, assistant_names.txt)"),
        "models": ("reasoning and answers: " + "; ".join(f"{name}: {writer}" for name, _, writer, _ in SOURCES) + ". build.py called no model. add_prompts.py called two "
                   "writers through OpenRouter for the system prompts of tool_calling and swe rows: " + " and ".join(ps.WRITERS)
                   + " (Kimi pinned to the Moonshot AI endpoint; neither id carries a revision, so the ids are the only pin); the model and response id of each prompt "
                     "are in provenance.jsonl. The prompts carried from the 2026-11-30 mix were written by moonshotai/kimi-k3.1-pro"),
        "generation_config": json.dumps({"seed": meta["seed"], "target_supervised_tokens": stats["target_supervised_tokens"], "share": stats["share"],
                                         "cap_tokens": stats["cap_tokens"], "margin_tokens": b.MARGIN, "families": stats["families"],
                                         "ceiling": b.CEILING, "published_base": stats["published_base"],
                                         "source_revisions": {s: ag[s]["revision"] for s in ag},
                                         "system_prompts": {"seed": 0, "temperature": 1.0, "max_tokens": 8000, "writers": sp["writers"], "prompt_chars": sp["prompt_chars"],
                                                            "blind_lengths": ps.BLIND_LENGTHS, "blind_voice_weights": ps.BLIND_VOICE_WEIGHTS,
                                                            "blind_ingredient_weights": ps.FLAVOUR_WEIGHTS, "shown_voice_weights": ps.VOICE_WEIGHTS,
                                                            "names": len(ps.NAMES), "names_dealt_per_row": 3}}),
        "schema": (
            "mixture.jsonl + provenance.jsonl + mixture_stats.json + run_meta.json + the build scripts. mixture.jsonl rows "
            "{messages: [{role, content, reasoning_content?, tool_calls?}], source, tools?}: model-agnostic interchange rows in the OpenAI wire form "
            "(tool-call arguments and `tools` as JSON strings), rendered by the training family's chat template at train time. No row carries `supervise`. "
            "provenance.jsonl has one line per row in the same order: `group`, `origin` (dataset, split, revision, row id, licence, writer "
            "where the source gives one), token counts under the three templates, supervised tokens, and for agentic rows `cut` (which exchange, the step the row ends "
            "at, how many steps the exchange has and how many of them have reasoning, `ended_inside_the_chain`: null, `missing reasoning` or `length`, and the stage "
            "and position in the source conversation) and `cell` (the row's bucket on each axis). Every line has `system_prompt`: null for a row without one, "
            "{origin: source} for a prompt from the source dataset, and for a written prompt {origin: written, date, mode, length, voice, flavour, role, names, naming, "
            "writer, model, added_tokens, replaced}. prompt_cache.jsonl holds every written prompt with its cost and response id"),
        "provenance": "uv run python -m scratch.plain_new_mix.build && uv run python -m scratch.plain_new_mix.add_prompts && uv run python -m scratch.plain_new_mix.publish",
        "system_prompts": (
            "Rows with a system prompt, by group: " + "; ".join(f"{g} {v['system_rows']:,} of {v['rows']:,}" for g, v in by.items())
            + ". By origin over all rows: " + ", ".join(f"{k} {v:,}" for k, v in sp["by_origin"].items())
            + ". WRITTEN ON 2027-01-01 (add_prompts.py; instructions in prompt_smoke.py): "
            + "; ".join(f"{g}: {v['rows']} rows, modes {v['by_mode']}, writers {v['by_writer']}, naming {v['by_naming']}, {v['added_tokens']:,} tokens added"
                        for g, v in new.items())
            + ". Half of each source's rows are `generic` (blind: the writer sees nothing of the row and states a role phrase, with or without a name for the assistant). "
              "The other half see the row: tool_calling rows are `tools` (the writer sees the row's tools and user messages and states the assistant's purpose, naming a real "
              "service only when the two leave no doubt), SWE-v3 rows are `related` (the writer sees the user messages). The writer never sees an assistant turn or a tool "
              "result; no prompt mentions tools, which each chat template states itself. Where a name for the assistant is asked for, three of 150 names are dealt and the "
              "writer picks one; 6 rows in 21 of the shown half carry a name (the assistant's, a product's, or both). Rows kept as they were: "
            + (", ".join(f"{k} {v}" for k, v in sp["kept_as_they_were"].items()) or "none")
            + ". WRITTEN ON 2026-11-30 and carried over unchanged (chat, maths, code, science with Python): Kimi K3.1 Pro, under that mix's instructions. "
              "FROM THE SOURCE: knowledge_agent (rewordings of one list of principles) and customer service (a fixed wrapper around a company policy). "
              "Science without tools has none"),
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
            "message is removed, as in every plain mix; text on tool-call steps is removed; blank system turns are dropped; a `bash` tool schema is added to SWE-v3 rows; "
            "a written system prompt is added to tool_calling rows and replaces SWE-v3's source sentence (\"You are a helpful assistant that can interact with a computer "
            "shell to solve programming tasks.\"). Rows carried from the 2026-11-30 mix are unchanged"),
        "not_done": (
            "Provisional build. Not done, and different from the 2026-11-30 mix: no spec filter on the added rows; the written system prompts were not spec-filtered "
            "either (nor were that mix's); the rule that no trace is written by a Qwen model cannot be applied to Agentic-v4, which names no writer per row; no "
            "harmful-content screen of the added rows. The 641 prompts carried from the 2026-11-30 mix were NOT rewritten under the 2027-01-01 instructions: 184 of "
            "them are blind prompts with a conduct note (tone, reply language, unclear requests, being unable to help) that the row under it may not follow, 59 of the "
            "121 science prompts say tools \"can be used when helpful\", 15 say the assistant has \"no fixed subject or audience\" and 4 call a name invented -- "
            "wording copied from that mix's writer instruction"),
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
    copies = [base_copy]
    for src, name in [(HERE / "build.py", "build.py"), (HERE / "add_prompts.py", "add_prompts.py"), (HERE / "prompt_smoke.py", "prompt_smoke.py"),
                      (HERE / "assistant_names.txt", "assistant_names.txt"), (HERE.parent / "plain_system_prompts" / "smoke.py", "plain_system_prompts_smoke.py")]:
        (out / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        copies.append(out / name)
    url = push_files([out / "mixture.jsonl", out / "provenance.jsonl", out / "mixture_stats.json", out / "run_meta.json", out / "prompt_cache.jsonl", *copies],
                     repo, fields, private=True, front_matter=front_matter)
    print(f">>> pushed (private) -> {url}")


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
