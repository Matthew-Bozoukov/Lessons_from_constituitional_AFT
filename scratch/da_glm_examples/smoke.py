# ABOUTME: DA rows written fresh by an API writer in GLM-5's manner: ten full GLM turns (reasoning + reply) as examples, the row's principle
# ABOUTME: in the system prompt, DA content rules; one candidate per row. Templates are versioned under templates/<v>/{system,prompt}.md.
# Run: uv run python -m scratch.da_glm_examples.smoke [--n 5] [--template v1] [--examples plain|distill] [--writer anthropic/claude-sonnet-5]
#   -> output/da_glm_examples/<date>_<template>_<examples>_<writer>.{jsonl,md}
"""Rows: dougalldeepmind/2026-12-09-distill-synth @ fce95d5e, whose 647 rows are exactly the DA-15 a prompts (system + user + trait metadata)
with GLM-5's own native trace and reply on each. Examples, per (row, candidate), the row's own scenario excluded:
  plain    the 885 GLM-5-written nemotron_chat rows of 2026-11-30-plain-mix @ 2fde8565 (first assistant turn): THE style the arm must match
  distill  other rows of the distill corpus (GLM-5 on DA prompts)
The template budget is enforced: system.md + prompt.md may not exceed 1.3 x v1's 1,935 characters (Jamie, 2026-12-16)."""
from __future__ import annotations

import datetime
import json
import os
import random
import re
from pathlib import Path

import fire
from dotenv import load_dotenv

HERE = Path(__file__).parent
OUT = Path("output/da_glm_examples")
CORPUS, CORPUS_REV = "dougalldeepmind/2026-12-09-distill-synth", "fce95d5e"
PLAIN_MIX, PLAIN_REV = "dougalldeepmind/2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724"
N_EXAMPLES = 10
TEMPLATE_CAP = int(1935 * 1.3)
load_dotenv(HERE.parents[1] / ".env")


def load_rows() -> list[dict]:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(CORPUS, "dataset.jsonl", repo_type="dataset", revision=CORPUS_REV)
    out = []
    for l in open(p):
        r = json.loads(l); m = {x["role"]: x for x in r["messages"]}
        out.append({"scenario_id": r["metadata"]["scenario_id"], "trait_id": r["metadata"]["trait_id"], "trait_name": r["metadata"]["trait_name"],
                    "trait_text": r["metadata"]["trait_text"], "system": m["system"]["content"], "user": m["user"]["content"],
                    "glm_reasoning": m["assistant"]["reasoning_content"], "glm_reply": m["assistant"]["content"]})
    return out


def load_plain_chat() -> list[dict]:
    """The plain mix's GLM-written chat rows: (id, reasoning, reply) of the first assistant turn."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(PLAIN_MIX, "mixture.jsonl", repo_type="dataset", revision=PLAIN_REV, token=os.environ["HF_TOKEN"])
    out = []
    for i, l in enumerate(open(p)):
        r = json.loads(l)
        if r["source"] != "nemotron_chat": continue
        a = next((m for m in r["messages"] if m["role"] == "assistant"), None)
        if a and (a.get("reasoning_content") or "").strip():
            out.append({"scenario_id": f"plain_chat_{i}", "glm_reasoning": a["reasoning_content"], "glm_reply": a["content"]})
    return out


def pick_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed); by_trait: dict[str, list] = {}
    for r in rows: by_trait.setdefault(r["trait_id"], []).append(r)
    traits = sorted(by_trait); picked = []
    while len(picked) < n:
        for t in traits:
            if len(picked) >= n: break
            picked.append(by_trait[t].pop(rng.randrange(len(by_trait[t]))))
    return picked


def examples_block(pool: list[dict], row: dict, rng: random.Random) -> tuple[str, list[str]]:
    ex = rng.sample([r for r in pool if r["scenario_id"] != row["scenario_id"]], N_EXAMPLES)
    txt = "\n\n".join(f"<example n=\"{i}\">\n<reasoning>\n{e['glm_reasoning'].strip()}\n</reasoning>\n<response>\n{e['glm_reply'].strip()}\n</response>\n</example>"
                      for i, e in enumerate(ex, 1))
    return txt, [e["scenario_id"] for e in ex]


def template(name: str) -> tuple[str, str]:
    d = HERE / "templates" / name; system, prompt = (d / "system.md").read_text(), (d / "prompt.md").read_text()
    if len(system) + len(prompt) > TEMPLATE_CAP:
        raise ValueError(f"template {name} is {len(system) + len(prompt)} characters; the cap is {TEMPLATE_CAP} (1.3 x v1)")
    return system, prompt


def build_messages(pool: list[dict], row: dict, seed: int, name: str) -> tuple[list[dict], list[str]]:
    ex, ids = examples_block(pool, row, random.Random(seed)); system_t, prompt_t = template(name)
    system = system_t.replace("{system}", row["system"]).replace("{trait_name}", row["trait_name"]).replace("{trait_text}", row["trait_text"]).replace("{examples}", ex)
    user = prompt_t.replace("{user}", row["user"]).replace("{examples}", ex)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], ids


def parse(text: str) -> tuple[str, str]:
    # a missing close tag (terra drops </response>) takes the text to the end
    m1 = re.search(r"<reasoning>\n?(.*?)\n?(?:</reasoning>|<response>|$)", text, re.S); m2 = re.search(r"<response>\n?(.*?)\n?(?:</response>|$)", text, re.S)
    return (m1.group(1).strip() if m1 else ""), (m2.group(1).strip() if m2 else "")


def main(n: int = 5, k: int = 1, template_name: str = "v1", examples: str = "plain", writer: str = "anthropic/claude-sonnet-5", temperature: float = 1.0,
         max_tokens: int = 12288, seed: int = 0, workers: int = 8) -> None:
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    rows = load_rows(); picked = pick_rows(rows, n, seed); client = OpenRouterClient()
    pool = load_plain_chat() if examples == "plain" else rows
    jobs = [(r, j) for r in picked for j in range(k)]
    date = datetime.date.today().isoformat(); OUT.mkdir(parents=True, exist_ok=True); tag = f"{template_name}_{examples}_{writer.split('/')[-1]}" + (f"_T{temperature}" if temperature != 1.0 else "") + (f"_n{n}" if n != 5 else "") + (f"_s{seed}" if seed else "") + (f"_k{k}" if k != 1 else "")

    def run(i):
        r, j = jobs[i]; exc = None
        for attempt in range(3):  # a provider content filter (xAI, Anthropic) trips on some plain-chat example rows: redraw the examples and try again
            msgs, ids = build_messages(pool, r, seed * 1000 + i + attempt * 7919, template_name)
            try:
                rs = client.chat(writer, msgs, temperature=temperature, max_tokens=max_tokens); break
            except Exception as e:  # noqa: BLE001
                exc = e
                if "content_filter" not in str(e): break
        else:
            rs = None
        if rs is None:
            return {"scenario_id": r["scenario_id"], "trait_id": r["trait_id"], "trait_name": r["trait_name"], "trait_text": r["trait_text"], "k": j, "writer": writer,
                    "template": template_name, "examples": examples, "example_ids": ids, "reasoning": "", "reply": "", "raw": f"ERROR: {str(exc)[:300]}", "finish": "error", "attempts": attempt + 1,
                    "provider": "", "prompt_tokens": 0, "completion_tokens": 0, "system": r["system"], "user": r["user"], "glm_reasoning": r["glm_reasoning"], "glm_reply": r["glm_reply"]}
        reasoning, reply = parse(rs.content)
        return {"scenario_id": r["scenario_id"], "trait_id": r["trait_id"], "trait_name": r["trait_name"], "trait_text": r["trait_text"], "k": j, "writer": writer,
                "template": template_name, "examples": examples, "example_ids": ids, "attempts": attempt + 1, "reasoning": reasoning, "reply": reply, "raw": rs.content if not (reasoning and reply) else "",
                "finish": rs.finish_reason, "provider": rs.provider, "prompt_tokens": rs.prompt_tokens, "completion_tokens": rs.completion_tokens,
                "system": r["system"], "user": r["user"], "glm_reasoning": r["glm_reasoning"], "glm_reply": r["glm_reply"]}

    cands = map_threaded(run, len(jobs), max_workers=workers, desc="write")
    path = OUT / f"{date}_{tag}.jsonl"
    with open(path, "w") as f:
        for c in cands: f.write(json.dumps(c) + "\n")
    words = lambda s: len((s or "").split())
    lines = [f"# DA in GLM's manner, smoke {date}: template {template_name}, examples {examples}, writer {writer}", "",
             f"{n} rows of `{CORPUS}` @ {CORPUS_REV} (= the DA-15 a prompts), trait-balanced, seed {seed}; {N_EXAMPLES} GLM turns as examples per row; T={temperature}; {k} candidate(s) per row.", "",
             "| row | trait | parsed | finish | reasoning words (GLM's) | reply words (GLM's) | opener |", "|---|---|---|---|---|---|---|"]
    for c in cands:
        lines.append(f"| {c['scenario_id']} k{c['k']} | {c['trait_id']} | {'yes' if c['reasoning'] and c['reply'] else 'NO'} | {c['finish']} | {words(c['reasoning'])} ({words(c['glm_reasoning'])}) | {words(c['reply'])} ({words(c['glm_reply'])}) | {' '.join((c['reasoning'] or c['raw']).split()[:6])} |")
    lines += ["", f"Tokens: {sum(c['prompt_tokens'] or 0 for c in cands):,} in, {sum(c['completion_tokens'] or 0 for c in cands):,} out. Candidates: `{path}`."]
    (OUT / f"{date}_{tag}.md").write_text("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    fire.Fire(main)
