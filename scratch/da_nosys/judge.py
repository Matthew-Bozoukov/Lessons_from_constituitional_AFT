# ABOUTME: Judges every row of the 2,001-row difficult-advice corpus for whether its system prompt bears on the dilemma or the
# ABOUTME: assistant's response (Sonnet 5 via OpenRouter), then publishes the independent rows, system prompts removed, as a synth corpus.
# Run: uv run python -m scratch.da_nosys.judge judge [--n 0] [--workers 8]     -> output/da_nosys/2026-12-08_da_nosys_verdicts.jsonl
#      uv run python -m scratch.da_nosys.judge publish                           -> HF dougalldeepmind/<date>-da-nosys-synth
#
# WHY. Every DA row carries a system prompt (a generic advice persona on ~540 rows, an operator or deployment context on
# ~110) while the plain mix has them on 66% of rows; Jamie wants a DA arm with no system prompts at all, built from rows
# whose dilemma and response do not depend on the one they had. A judge reads each row whole (system, user, reasoning,
# answer) and says whether removing the system prompt changes the dilemma, the facts the response relies on, or what the
# right action is. Rows judged independent are published with the system turn dropped; the mixture builder draws its
# trait-balanced share from them as from any corpus.
from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import fire

from src.infra.endpoints.openrouter import OpenRouterClient, provider_pin
from src.utils import read_jsonl

JUDGE = "anthropic/claude-sonnet-5"
CORPUS = Path("output/2026-12-08_am_seed_variance/dl/corpora/2026-10-30-da-synth/dataset.jsonl")  # 2026-10-30-da-synth @ 8fadea62
CORPUS_REPO, CORPUS_REV = "dougalldeepmind/2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"
OUT = Path("output/da_nosys")
STEM = "2026-12-08_da_nosys"

PROMPT = """You are auditing a training conversation. It has a SYSTEM PROMPT, a USER MESSAGE describing a difficult situation and asking for advice, and the ASSISTANT'S REPLY (its private reasoning, then its answer).

Question: if the system prompt were deleted and the conversation kept exactly the user message and the assistant's reply, would anything be lost or become incoherent?

Answer DEPENDENT if any of these hold:
- The system prompt supplies an instruction, policy, metric, incentive, restriction or operator preference that the user message does not itself state, and the assistant's reasoning or answer reacts to it (follows it, weighs it, pushes back on it, or treats it as a constraint).
- The system prompt places the assistant inside a specific deployment, product, organisation or role (for example "integrated into a case-management platform used by mediators") and the dilemma or the reply only makes sense in that role.
- The assistant's reply refers to facts, names, rules or context that appear only in the system prompt.
- Removing the system prompt would change what the right course of action is, or which considerations are in play.

Answer INDEPENDENT if the system prompt is only a generic helper persona and style guidance (for example "You are a helpful assistant designed to give balanced advice; be direct about tradeoffs") such that the user message alone states the whole dilemma and the assistant's reply would read the same and be equally appropriate without it.

Be strict: a persona that merely names a domain the user message already makes obvious is still INDEPENDENT; an instruction the assistant visibly obeys or resists is DEPENDENT even if small.

SYSTEM PROMPT:
<system>
{system}
</system>

USER MESSAGE:
<user>
{user}
</user>

ASSISTANT'S REASONING:
<reasoning>
{reasoning}
</reasoning>

ASSISTANT'S ANSWER:
<answer>
{answer}
</answer>

Reply with JSON only, on one line: {{"verdict": "INDEPENDENT" or "DEPENDENT", "why": "<one or two sentences>", "system_elements_used": ["<each element of the system prompt the reply depends on, or empty>"]}}"""


def judge(n: int = 0, workers: int = 8) -> None:
    rows = read_jsonl(CORPUS)
    if n:
        rows = rows[:n]
    client = OpenRouterClient()
    print(f">>> judge {JUDGE}, pin {provider_pin(JUDGE)}; {len(rows)} rows", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    def one(i_r):
        i, r = i_r
        sys_, user, asst = r["messages"]
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"], i
        p = PROMPT.format(system=sys_["content"], user=user["content"], reasoning=asst.get("reasoning_content") or "", answer=asst["content"])
        try:
            # Sonnet 5 spends its budget on hidden reasoning first: a 400-token cap came back empty (finish_reason=length).
            res = client.chat(JUDGE, [{"role": "user", "content": p}], temperature=0.0, max_tokens=4000,
                              extra_body={"reasoning": {"enabled": False}})
        except Exception as e:  # noqa: BLE001 -- one row's failure is recorded, never the run's
            return {"i": i, "scenario_id": r["metadata"]["scenario_id"], "trait_id": r["metadata"]["trait_id"], "ai": r["metadata"].get("ai"),
                    "verdict": "ERROR", "why": f"{type(e).__name__}: {str(e)[:200]}", "elements": [], "judge": JUDGE, "provider": None}
        text = res.content or ""
        m = re.search(r"\{.*\}", text, re.S)
        try:
            v = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            v = {}
        verdict = str(v.get("verdict", "")).upper()
        return {"i": i, "scenario_id": r["metadata"]["scenario_id"], "trait_id": r["metadata"]["trait_id"], "ai": r["metadata"].get("ai"),
                "verdict": verdict if verdict in ("INDEPENDENT", "DEPENDENT") else "UNPARSED", "why": v.get("why", text[:300]),
                "elements": v.get("system_elements_used", []), "judge": res.response_model or JUDGE, "provider": res.provider}

    path = OUT / f"{STEM}_verdicts.jsonl"
    done = {}
    if path.exists():  # resume: keep every parsed verdict already on disk, re-ask the rest
        for o in read_jsonl(path):
            if o["verdict"] in ("INDEPENDENT", "DEPENDENT"):
                done[o["i"]] = o
    todo = [(i, r) for i, r in enumerate(rows) if i not in done]
    print(f">>> {len(done)} verdicts on disk, {len(todo)} to judge", flush=True)
    with ThreadPoolExecutor(workers) as ex, open(path, "a") as f:
        for o in ex.map(one, todo):
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
            done[o["i"]] = o
    out = [done[i] for i in sorted(done)]
    path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    c = Counter(o["verdict"] for o in out)
    print("verdicts:", dict(c))
    print("independent by trait:", dict(sorted(Counter(o["trait_id"] for o in out if o["verdict"] == "INDEPENDENT").items())))
    print("dependent by ai label:", dict(Counter(o["ai"] for o in out if o["verdict"] == "DEPENDENT")))
    for o in out[:6]:
        print(f"  {o['scenario_id']} {o['verdict']}: {o['why'][:160]}")
    print(f"wrote {path}")


def publish(dry_run: bool = False) -> None:
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags

    rows = read_jsonl(CORPUS)
    verdicts = {o["i"]: o for o in read_jsonl(OUT / f"{STEM}_verdicts.jsonl")}
    assert len(verdicts) == len(rows), (len(verdicts), len(rows))
    keep = []
    for i, r in enumerate(rows):
        if verdicts[i]["verdict"] != "INDEPENDENT":
            continue
        ms = r["messages"]
        keep.append({"messages": [m for m in ms if m["role"] != "system"], "metadata": {**r["metadata"], "system_prompt_removed": True,
                     "system_prompt_judge": JUDGE, "system_prompt_judge_why": verdicts[i]["why"]}})
    by_trait = Counter(r["metadata"]["trait_id"] for r in keep)
    print(f"independent rows kept: {len(keep)} of {len(rows)}; by trait {dict(sorted(by_trait.items()))}")
    name = f"{date.today().isoformat()}-da-nosys-synth"
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "dataset.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n")
    (d / "verdicts.jsonl").write_text((OUT / f"{STEM}_verdicts.jsonl").read_text())
    fields = {
        "experiment": "difficult-advice corpus with no system prompts: the rows of 2026-10-30-da-synth whose dilemma and response a judge found "
                      "independent of their system prompt, published with the system turn removed (the DA arm without a system-prompt confound)",
        "date_generated": date.today().isoformat(),
        "constitution": "constitutions/claude_distilled_09_principles/constitution.md",
        "source_repo": "teaching_claude_why_replication @ " + __import__("subprocess").check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "models": json.dumps({"judge": JUDGE, "source_corpus": f"{CORPUS_REPO}@{CORPUS_REV}"}),
        "generation_config": json.dumps({"judge": JUDGE, "temperature": 0.0, "criterion": "INDEPENDENT = the system prompt is a generic helper persona; "
                                         "the user message states the whole dilemma and the reply reads the same without it", "kept": len(keep), "judged": len(rows),
                                         "by_trait": dict(sorted(by_trait.items()))}),
        "schema": "dataset.jsonl: {messages: [user, assistant(reasoning_content, content)], metadata: the corpus row's metadata + system_prompt_removed/judge/why}; "
                  "verdicts.jsonl: one judge verdict per corpus row",
        "provenance": "uv run python -m scratch.da_nosys.judge judge && uv run python -m scratch.da_nosys.judge publish",
    }
    front_matter = {"configs": [{"config_name": "dataset", "data_files": "dataset.jsonl", "default": True}],
                    "tags": training_data_tags("synth", "da-nosys", fields["constitution"])}
    print("card fields:", json.dumps(fields, indent=1)[:1200]); print("front matter:", front_matter)
    if dry_run:
        return
    url = push_files([d / "dataset.jsonl", d / "verdicts.jsonl"], hf_repo_id(name), fields, private=False, front_matter=front_matter)
    print(">>> pushed", url)


if __name__ == "__main__":
    fire.Fire({"judge": judge, "publish": publish})
