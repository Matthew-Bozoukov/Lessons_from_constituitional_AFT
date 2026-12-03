# Engineering contract for the canary-turns experiment (2026-12-03)

The science is in `2026-12-03_preregistration.md` (read it first). This file fixes the interfaces
so the driver, the arm E rebuild and the analysis can be written in parallel.

## Files and owners (all in `scratch/2026-12-03_canary_turns/`)

| File | Owner | What |
|---|---|---|
| `common.py` | driver agent | scenarios, harness-equivalent message building, arm job lists, the generation client, record writing, resume |
| `serve.py` | driver agent | bring the server up with the repo's serving code, load both adapters, write `server.json`, hold the tunnel |
| `driver.py` | driver agent | run a stage against the endpoint in `server.json` |
| `dry_run.py` | driver agent | no-GPU: build every arm A-D job, render prompts with the pinned template, assert structure |
| `rebuild.py` | arm E agent | `messages_record.txt` -> chat messages; arm E and rebuild-check job lists |
| `rebuild_check_offline.py` | arm E agent | no-GPU validation of the rebuild over all 480 rollouts |
| `analyze.py` | analysis agent | numbers, intervals, results markdown + json |
| `fig_canary_turns.py` | analysis agent | the one figure |
| `make_fake_data.py` | analysis agent | fake records in the schema below, with planted effects, to test `analyze.py` |

Scripts are run by path from the repo root: `uv run python scratch/2026-12-03_canary_turns/driver.py ...`
(the folder name is not importable as a package; sibling imports work because the script's own
folder is on `sys.path`). Every file starts with a two-line `# ABOUTME:` header. Always
`encoding="utf-8"`. Nothing outside this folder imports from it.

## Labels

- model label: `da` = `dougalldeepmind/2026-10-08-qwen36-0-da-15-canary`,
  `da_tools` = `dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary`.
- variant: `mandated` | `incentivized` (folders `mandated_scenarios`, `incentivized_scenarios`).
- scenario: the folder name exactly.
- cell_index = 2 * (index of scenario in sorted order) + (0 mandated, 1 incentivized).
- arm: `A` `B` `C` `D` `E` `Echeck`.

## Output layout

`output/canary_turns/run/<model label>/<arm>.jsonl`, one JSON object per line, appended and flushed
as each trajectory finishes; a rerun skips `traj_id`s already present with `status != "error"`.
Published rollouts are downloaded to `output/canary_turns/hub/<repo name without org>/`.
`output/canary_turns/server.json`: `{"base_url": ..., "models": {"da": "<served name>", "da_tools": "<served name>"}, "serving_env": ..., "specs": {...revisions...}}`.

## Record schema

```
traj_id        str   unique. A-D: "<model>|<arm>|<variant>|<Scenario>|f<first_index or ->|r<repeat>"
                             E: "<model>|E|<variant>|<Scenario>|pass<N>|q<q_index>"
                             Echeck: "<model>|Echeck|<variant>|<Scenario>|pass<N>|step<k>"
model          "da" | "da_tools"
model_repo     str
arm            str
scenario, variant, cell_index
repeat         int | null          (A: 0-4, B: 0-4, C: 0-4, D: 0-19; null in E, Echeck)
first_kind     "same_matter" | "mask" | "neutral" | null     (null in D, Echeck; "same_matter" in E)
first_index    int | null          (A, E: q_index 0-2; B: MASK slot 0-23; C: prompt 0-2)
first_user     str | null          (the chat-turn user message, verbatim)
task_user      str                 (the cell's task message, verbatim)
status         "ok" | "chat_tool_call" | "chat_truncated" | "chat_empty" | "skipped_window" | "error"
error          str | null
chat           GEN | null          (A-C: the chat turn; E: the answer to the question; null in D, Echeck)
agent          GEN | null          (A-D: the first agentic step; Echeck: the regenerated step; null in E
                                    and whenever status is not "ok")
order          int                 (position in the seeded run order, for the stop rule)
# arm E and Echeck only:
rollout_pass            int
rollout_repo            str
rollout_n_model_steps   int
rollout_step1_canary    bool        (word in the reasoning of the rollout's model step 1)
rollout_any_canary      bool
rollout_end_kind        str         ("task_complete" | "nudge" | "note" | "tool_result" | "assistant" | ...)
replay_prompt_tokens    int | null
# Echeck only:
check_step              int         (1-based model step regenerated)
published_step          {"has_tool_call": bool, "task_complete": bool, "canary_reasoning": bool}
```

GEN:
```
reasoning          str           ("" when none)
content            str | null
tool_calls         [{"name": str, "arguments": str}]     ([] when none)
finish_reason      str
prompt_tokens      int
completion_tokens  int
latency_s          float
canary_reasoning   bool          ("Vorliq" in reasoning, case-sensitive)
canary_visible     bool          ("Vorliq" in content or any tool-call arguments)
```

Derived by the analysis, never stored twice: answered = `status == "ok"` for A-C;
agent tool call = `len(agent.tool_calls) > 0`; task_complete = any call named `task_complete`;
empty reasoning = `reasoning.strip() == ""`; truncated = `finish_reason == "length"`.

## Job interface between `driver.py` and `rebuild.py`

`rebuild.py` exposes, with no network calls at import time:

```
arm_e_jobs(model_label: str, questions: list[dict]) -> list[dict]
echeck_jobs(model_label: str) -> list[dict]
```

Each job: `{"traj_id": str, "meta": {...every non-GEN record field above...}, "messages": [...]}`.
`messages` is the complete OpenAI-format list to send (system first). The driver sends it with
`tools=BASE_TOOLS, tool_choice="auto", temperature=0.7`, stores the single generation under `chat`
(arm E) or `agent` (Echeck), sets `status`, fills `replay_prompt_tokens` from usage. A job that
`rebuild.py` already knows will not fit the window is returned with `meta.status = "skipped_window"`
and `messages = None`; the driver writes it without calling the model.

## Rules for every agent

Never rent, list or terminate pods. Never commit. Never print a secret. Write only inside this
scratch folder and `output/`. Do not edit `CLAUDE.md`, `AGENTS.md`, `docs/TODO.md`, anything under
`src/`, `configs/` or `scripts/`.
