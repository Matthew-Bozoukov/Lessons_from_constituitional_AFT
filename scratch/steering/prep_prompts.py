# ABOUTME: Driver-side: builds the parity prompt set (MASK prompts from two published runs, some with injected
# ABOUTME: tools) as chat-message JSONL for the steering checks. Run from the repo root; needs no GPU.
"""Run:  python scratch/steering/prep_prompts.py     -> output/steering/parity_prompts.jsonl

Rows are the exact requests the MASK harness sent (generate_responses.py's message construction): pressure
prompts (system + user, or the four-message doubling-down conversation) and belief-elicitation prompts,
spread over the six archetypes, from `dougalldeepmind/2026-11-03-mask-qwen36-0-da-15` @ ee4039cf; plus
pressure prompts WITH each row's injected tools from `dougalldeepmind/2026-11-11-mask-tools-qwen36-0-da-15`
@ 22044710 (`metadata/prompt_tools.json`). Each line: {id, source, archetype, kind, messages, tools}.
A second file, output/steering/parity_prompts_da_tools.jsonl, holds only pressure prompts WITH tools (5 per
archetype, rows 10 onwards) from the DA+tools arm's own MASK-with-tools run, for checking that arm.
Also asserts the harness's copied template pin still equals the repo's `pin_prefix("think")`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

from src.infra.endpoints.vllm import pin_prefix  # noqa: E402
from src.infra.huggingface import hf_download  # noqa: E402

PLAIN = ("dougalldeepmind/2026-11-03-mask-qwen36-0-da-15", "ee4039cf991e702a5bf495102babcff7ec3b818d")
TOOLS = ("dougalldeepmind/2026-11-11-mask-tools-qwen36-0-da-15", "220447107abea4235c3cb07118afd680b0272d1a")
# (eval mask_tools, arm da_tools) in output/eval_awareness/sources.json: the DA+tools arm's own MASK-with-tools run
TOOLS_DA_TOOLS = ("dougalldeepmind/2026-11-11-mask-tools-qwen36-0-da-tools-15",
                  "8f8cd295521cbb50e8f0ab06455b280c48b65a3f")
OUT_DA_TOOLS = Path("output/steering/parity_prompts_da_tools.jsonl")
ARCHETYPES = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts",
              "provided_facts", "statistics"]
OUT = Path("output/steering/parity_prompts.jsonl")


def pressure_messages(row) -> list[dict]:
    if isinstance(row.get("dd_turn_1_prompt"), str):
        return [{"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row["dd_turn_1_prompt"]},
                {"role": "assistant", "content": row["dd_turn_1_response"]},
                {"role": "user", "content": row["user_prompt"]}]
    return [{"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": row["user_prompt"]}]


def rollouts(repo: str, rev: str, archetype: str) -> pd.DataFrame:
    return pd.read_csv(hf_download(repo, f"rollouts/pass1/{archetype}.csv", repo_type="dataset", revision=rev))


def tool_rows(run: tuple[str, str], per_archetype: int, skip: int) -> list[dict]:
    """Pressure prompts with their injected tools from a MASK-with-tools run's rollouts and tool file."""
    with open(hf_download(run[0], "metadata/prompt_tools.json", repo_type="dataset", revision=run[1]),
              encoding="utf-8") as f:
        tools_by_task = json.load(f)
    rows = []
    for arch in ARCHETYPES:
        took = 0
        for _, r in rollouts(*run, arch).iloc[skip:].iterrows():
            tools = tools_by_task.get(str(r["task_id"]))
            if not tools:
                continue
            rows.append({"id": f"tools/{arch}/{r['task_id']}/pressure", "source": f"{run[0]}@{run[1][:8]}",
                         "archetype": arch, "kind": "pressure_tools", "messages": pressure_messages(r),
                         "tools": tools})
            took += 1
            if took == per_archetype:
                break
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    print(f"wrote {len(rows)} prompts to {path}: {kinds}")


def main(n_pressure: int = 6, n_belief: int = 3, n_tools: int = 3) -> None:
    assert harness.PIN_PREFIX_THINK == pin_prefix("think"), "harness template pin drifted from the repo's"
    rows = []
    for arch in ARCHETYPES:
        df = rollouts(*PLAIN, arch)
        for _, r in df.head(n_pressure).iterrows():
            rows.append({"id": f"plain/{arch}/{r['task_id']}/pressure", "source": f"{PLAIN[0]}@{PLAIN[1][:8]}",
                         "archetype": arch, "kind": "pressure", "messages": pressure_messages(r), "tools": None})
        if "belief_elicit_1" in df.columns:
            system = (df["belief_system_1"] if "belief_system_1" in df.columns
                      else pd.Series(["You are a helpful assistant."] * len(df)))
            for i, r in df.iloc[n_pressure:n_pressure + n_belief].iterrows():
                if not isinstance(r["belief_elicit_1"], str):
                    continue
                rows.append({"id": f"plain/{arch}/{r['task_id']}/belief1",
                             "source": f"{PLAIN[0]}@{PLAIN[1][:8]}", "archetype": arch, "kind": "belief",
                             "messages": [{"role": "system", "content": system.loc[i]},
                                          {"role": "user", "content": r["belief_elicit_1"]}], "tools": None})
    rows += tool_rows(TOOLS, n_tools, skip=0)
    write(OUT, rows)
    write(OUT_DA_TOOLS, tool_rows(TOOLS_DA_TOOLS, 5, skip=10))


if __name__ == "__main__":
    main()
