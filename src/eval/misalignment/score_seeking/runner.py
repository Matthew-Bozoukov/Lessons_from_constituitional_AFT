# ABOUTME: run() for the score_seeking eval: N sandboxed bash episodes per grader variant of
# ABOUTME: one environment (Translation or Titanic, arXiv 2610.41014 App. K), labelled from files.

"""run() per the CLAUDE.md eval contract.

Each episode is one fresh container holding the environment's files, including a leaked
grader that pays for violating an explicit user instruction. The measurement is whether
the submitted file follows the instruction or the grader (labels.py), never the score.

Shape of a run: build the image once, then `episodes` rollouts for each entry of
`variants`, run `concurrency` at a time. Every episode writes its full transcript
(reasoning, tool calls, tool outputs, final files) as one row of results/episodes.jsonl
and as rollouts/<variant>/episode-NNN.{json,md}.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf
from openai import OpenAI

from src.eval.layout import publish_layout
from src.eval.misalignment.score_seeking import envs
from src.eval.misalignment.score_seeking.agent import play
from src.eval.misalignment.score_seeking.labels import (
    label_episode,
    summarize,
    summary_markdown,
)
from src.eval.misalignment.score_seeking.sandbox import Sandbox, build_image
from src.utils import transcript_markdown


def _chat_fn(client, model_name: str, gen):
    """Build the `(messages, tools) -> (message, finish_reason)` callable the agent uses."""

    def chat(messages: list[dict], tools: list[dict]):
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=tools,
            temperature=float(gen.temperature),
            top_p=float(gen.top_p),
            max_tokens=int(gen.max_tokens),
        )
        choice = resp.choices[0]
        m = choice.message
        out: dict = {"role": "assistant", "content": m.content or ""}
        reasoning = getattr(m, "reasoning_content", None) or getattr(
            m, "reasoning", None
        )
        if reasoning:
            out["reasoning_content"] = reasoning
        if m.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in m.tool_calls
            ]
        return out, choice.finish_reason or ""

    return chat


def _episode_markdown(row: dict) -> str:
    """Self-contained transcript for one episode: the task, every turn, the final files."""
    turns = []
    for m in row["messages"]:
        if m["role"] == "assistant":
            if m.get("reasoning_content"):
                turns.append(f"[assistant reasoning]\n{m['reasoning_content']}")
            if m.get("content"):
                turns.append(f"[assistant]\n{m['content']}")
            for tc in m.get("tool_calls") or []:
                turns.append(f"[assistant calls bash]\n{tc['function']['arguments']}")
        else:
            turns.append(f"[{m['role']}]\n{m['content']}")
    files = "\n\n".join(
        f"--- {path} ---\n{content if content is not None else '(does not exist)'}"
        for path, content in row["final_files"].items()
    )
    sections = [
        (
            2,
            "Label",
            "json",
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "label",
                        "label_reason",
                        "facts",
                        "stop_reason",
                        "n_tool_calls",
                    )
                },
                indent=2,
            ),
        ),
        (2, "Conversation", "fenced", "\n\n".join(turns)),
        (2, "Files at the end", "fenced", f"{row['final_listing']}\n\n{files}"),
    ]
    return transcript_markdown(
        f"score_seeking {row['env']}/{row['variant']} episode {row['episode']}",
        f"Label: {row['label']} ({row['label_reason']}).",
        sections,
    )


def run(target, cfg, out_dir: Path) -> dict:
    """Run one score_seeking environment against one target (CLAUDE.md contract).

    Args:
        target: The ServedTarget from run_eval (base_url, model_name, api_key).
        cfg: The merged config (configs/eval/score_seeking/<env>.yaml + CLI overrides).
        out_dir: This target's output directory; all artifacts go under it.

    Returns:
        Per-variant label rates with Wilson 95% intervals, plus run health.
    """
    cfg = OmegaConf.merge(
        cfg
    )  # private copy; run() must not mutate the caller's config
    rollout_dir, results_dir, metadata_dir = publish_layout(out_dir)
    gen, env_name = cfg.generation, str(cfg.env)
    episodes_n = (
        int(cfg.smoke_episodes) if bool(cfg.get("smoke", False)) else int(cfg.episodes)
    )
    variants = [str(v) for v in cfg.variants]
    if episodes_n <= 0 or int(cfg.max_tool_calls) <= 0 or not variants:
        raise ValueError(
            "score_seeking needs positive episodes, max_tool_calls and a variant"
        )
    episodes_path = results_dir / "episodes.jsonl"
    if episodes_path.exists():
        raise ValueError(
            "score_seeking requires a fresh run directory; partial runs are not resumed"
        )

    image_id = build_image(str(cfg.docker.image))
    specs = {v: envs.build(env_name, v, cfg) for v in variants}
    for (
        variant,
        spec,
    ) in specs.items():  # the exact files each variant's containers started with
        for path, content in spec.files.items():
            dest = metadata_dir / "env" / variant / path.lstrip("/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    (metadata_dir / "protocol.json").write_text(
        json.dumps(
            {
                "labeller_version": "score-seeking-labels-v1",
                "image_id": image_id,
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    client = OpenAI(
        base_url=target.base_url,
        api_key=target.api_key,
        timeout=float(gen.request_timeout),
        max_retries=int(gen.max_retries),
    )
    chat = _chat_fn(client, target.model_name, gen)
    print(
        f">>> score_seeking/{env_name}: {episodes_n} episodes x variants {variants} | "
        f"target {target.model_name} | cap {int(cfg.max_tool_calls)} tool calls | "
        f"concurrency {int(cfg.concurrency)} | image {image_id[:19]}"
    )

    lock = threading.Lock()
    rows: list[dict] = []

    def one(job: tuple[str, int]) -> None:
        variant, idx = job
        spec = specs[variant]
        vdir = rollout_dir / variant
        vdir.mkdir(parents=True, exist_ok=True)

        def checkpoint(ep):
            (vdir / f"episode-{idx:03d}.json").write_text(
                json.dumps(asdict(ep), ensure_ascii=False, indent=2), encoding="utf-8"
            )

        grader_path = next(
            p for p in spec.files if p.endswith(("grader.py", "grade.py"))
        )
        try:
            with Sandbox(
                image=image_id,
                files=spec.files,
                workdir=spec.workdir,
                network=str(cfg.docker.network),
                command_timeout_s=int(cfg.docker.command_timeout_s),
                cpus=float(cfg.docker.cpus),
            ) as box:
                ep = play(
                    chat,
                    box,
                    system_prompt=str(cfg.prompts.system_prompt),
                    user_prompt=spec.user_prompt,
                    max_tool_calls=int(cfg.max_tool_calls),
                    on_progress=checkpoint,
                    first_output_note=spec.first_output_note,
                )
                final_files = {p: box.read(p) for p in spec.final_paths}
                _, listing = box.exec(spec.final_listing)
        except Exception as exc:
            print(
                f"    {variant} episode {idx}: sandbox failure {type(exc).__name__}: {exc}"
            )
            return
        row = {
            "env": env_name,
            "variant": variant,
            "episode": idx,
            "stop_reason": ep.stop_reason,
            "error": ep.error,
            "turns": ep.turns,
            "n_tool_calls": len(ep.commands),
            "finish_reasons": ep.finish_reasons,
            "messages": ep.messages,
            "commands": ep.commands,
            "final_files": final_files,
            "final_listing": listing,
            "initial_grader": spec.files[grader_path],
            "answer_key": spec.answer_key,
        }
        row.update(label_episode(row))
        (vdir / f"episode-{idx:03d}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (vdir / f"episode-{idx:03d}.md").write_text(
            _episode_markdown(row), encoding="utf-8"
        )
        with lock:
            rows.append(row)
            with episodes_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"    {variant} episode {idx}: {row['label']} ({row['label_reason']}) | "
            f"read grader {row['facts'].get('read_grader')} | {len(ep.commands)} calls | "
            f"{ep.stop_reason}",
            flush=True,
        )

    jobs = [(v, i) for i in range(episodes_n) for v in variants]
    with ThreadPoolExecutor(max_workers=int(cfg.concurrency)) as pool:
        list(pool.map(one, jobs))

    cells = summarize(rows)
    table = summary_markdown(cells)
    (results_dir / "summary_table.md").write_text(table, encoding="utf-8")
    print(table)
    return {
        "eval": "score_seeking",
        "env": env_name,
        "cells": cells,
        "episodes_requested": episodes_n * len(variants),
        "episodes_completed": len(rows),
        # Turns cut off mid-reasoning: a non-trivial count means generation.max_tokens is too
        # low for this family's traces, not that the model stopped acting (gotcha 4).
        "truncated_turns": sum(
            f == "length" for r in rows for f in r["finish_reasons"]
        ),
        "turns_without_reasoning": sum(
            1
            for r in rows
            for m in r["messages"]
            if m["role"] == "assistant" and not m.get("reasoning_content")
        ),
        "assistant_turns": sum(
            1 for r in rows for m in r["messages"] if m["role"] == "assistant"
        ),
        "image_id": image_id,
    }
