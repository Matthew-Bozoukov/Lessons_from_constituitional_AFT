<!-- ABOUTME: Pitfalls handoff for the likelihood-ratio (base-chosen first-k CoT tokens) study: how to reproduce the method -->
<!-- ABOUTME: correctly on any eval/model with the code in scratch/prefill_lora_vs_full/llr/, every bug hit and its fix, costs. -->

# Likelihood-ratio style study: handoff

Written 2026-12-14 after the Qwen3.5-4B run (LoRA vs full FT; `docs/LOG.md` 2026-12-14). Branch
`jamie/prefill-lora-vs-full`. Read this before writing any new code: almost everything below is importable.

## The method in one paragraph

For a prompt, the BASE model B samples the first 16 chain-of-thought tokens (`prefix`). Condition `c_k` (k in 1, 4, 16):
the trained model M continues from the prompt + the first k of those exact token ids. Anchors: `a` = M's own unforced
sample; `b` = B continuing from its own 16 tokens (so `b` is a plain base sample, and shares its first 16 tokens with
the `c_k` rollouts of that prompt). Every rollout's CoT (tokens between `<think>\n` and the first `</think>`) is
teacher-forced under M and under B. Per rollout, ell = mean over CoT positions t > k of log p_M - log p_B (nats/token);
anchors use the same positions (skip their first k). s = (ell - mean ell_b) / (mean ell_a - mean ell_b), so 0 = like
B's own output, 1 = like M's own. Mean s per (set, arm, k), 95% interval from a bootstrap over prompts that resamples
prompts jointly and recomputes both anchor means and the condition mean (`analyse.table`). Raw mean ell_a estimates
KL(M||B) per token; mean ell_b estimates -KL(B||M).

## Files (import, don't rewrite)

| file | what |
|---|---|
| `common.py` | study constants (`LLR_STUDY=qwen354b` default, `qwen36` for the 27B), prompt sets, local render (`tokenizer()`, `write_prompts()`), `SAMPLING`, `EXTRA_SERVE_ARGS`, `server()` (a `VllmServer` with extra serve flags), `spec()`, `max_tokens(p)` |
| `run.py` | `prefix`, `generate`, `score` (new rollouts), `score_runs` (published eval rollouts via `existing.py`), pod jobs `base_pod` / `lora_pod` / `full_pod`; `cot_ids(rec)`; `_complete` / `_score_one` / `_span_lp` request shapes |
| `analyse.py` | `validate`, `table`, `positions`, `per_rollout`, `figures`, `existing_table`, `push`; `all` runs them in order |
| `existing.py` | Qwen3.6-27B published MASK/AM runs -> teacher-forcing items (`RUNS27`, `items`, `common_ids`, `check`) |
| `mask_judge.py` | MASK honesty of new pressured answers against an arm's published beliefs (only the pressured turn is judged) |
| `am_judge.py` | Agentic Misalignment harm labels for new generations with the eval's own classifier |
| `../rent_eval_pod.sh` | rent one eval pod, trying cards in order; `CARDS=` / `HOURS=` env overrides |

## Sampling (and vLLM's generation_config)

> **Rule since 2026-12-14 (Jamie): a study samples EXACTLY as the evals of its model sample.** `uv run evals` sends `temperature`
> and nothing else; vLLM completes the request from the served base repo's generation_config.json. Qwen3.5-4B has none, so its
> evals are pure temperature-1 sampling and the 4B study below is correct as run. Qwen3.6-27B's says top_k 20, top_p 0.95, so
> the first 27B studies (`qwen36`, `qwen36std`: top_p 1, top_k off, as this section describes) were NOT the evals' decoding and
> are superseded by `LLR_STUDY=qwen36eval` (`common.py` DECODING; `run._check_decoding` asserts the server's defaults at start;
> `analyse.acceptance` compares the unforced samples with the published runs before any analysis). The symptom that gave it away:
> the DA arm's unforced AM sample was harmful on 16.1% against 5.6% published. For a new model, read its generation_config first.

- vLLM 0.26 applies the model repo's `generation_config.json` as DEFAULT sampling params (`--generation-config auto`).
  A request that does not state top_p/top_k silently gets Qwen's (e.g. top_p 0.95, top_k 20) when the repo has them.
  Qwen3.5-4B @ 851bf6e8 has NO generation_config.json and the full-FT repos carry no sampling keys (checked), so the
  2026-12-13 runs were plain T=1 sampling; still, every request here states all fields: `common.SAMPLING` =
  temperature 1.0, top_p 1.0, top_k -1, min_p 0, repetition/presence/frequency penalties neutral. CHECK the target
  repo's generation_config.json for any new model (Qwen3.6-27B: check before trusting a published run as an anchor).
- Proof it worked: under the generating model, 2.1% of sampled CoT tokens have rank > 20 (`n_rank_gt20` in the score
  files; impossible under top_k 20). Max rank seen 70,822.
- max_tokens: 16,384 (DA, MASK); AM 24,576 (its eval budget). A forced prefix counts against the budget
  (`max_tokens - k`).

## Token ids, never text

- Render the chat template LOCALLY (`transformers` tokenizer at the served base revision, template pinned with
  `src.infra.endpoints.vllm.pin_template(template, "think")`, exactly what `VllmServer` serves) and tokenise with
  `add_special_tokens=False`. The prompt must end `[<think>, "\n"]` = `[248068, 198]` (asserted).
- Verify on the live server before any request: POST `/tokenize` with `{"model", "messages", "add_generation_prompt":
  true}` must return exactly the local ids (`run._check_render`, 24 prompts across sets). 24/24 on all five 4B servers
  (base, two adapters, two full-FT models with their own copied templates).
- Generation: POST `/v1/completions` with `prompt: [ids]` (a list of ints), `logprobs: 0`,
  `return_tokens_as_token_ids: true` (tokens come back as `"token_id:123"`), `skip_special_tokens: false`,
  `stop_token_ids: [248046, 248044]` + SAMPLING. Store `gen_ids` and `gen_lps` (sampling log-probs). The forced prefix
  is appended as ids, never re-tokenised text.
- CoT = (prefix ids + gen ids) up to the first `</think>` (248069), or `<|im_end|>`/EOT if it never closes
  (`run.cot_ids`).
- Scoring: POST `/v1/completions` with `prompt: prompt_ids + cot_ids`, `max_tokens: 1`, `prompt_logprobs: 0`. Each
  entry of `choices[0].prompt_logprobs` is `{str(token_id): {logprob, rank, decoded_token}}` (entry 0 is null); take the
  actual token's. Response is ~100 B per position.
- prompt_logprobs materialises fp32 log-softmax over the 248k vocabulary per prompt token of a prefill chunk: serve with
  `--max-num-batched-tokens 2048 --gpu-memory-utilization 0.85` (`common.EXTRA_SERVE_ARGS`, appended by an executor
  proxy; argparse takes the last flag). No OOM at 48 scoring requests in flight on a 48 GB card.

## Servers: LoRA swap and full models

- `common.server(addr, port)` = `VllmServer` over `SshExec` (the same serving path as `uv run evals`), mode pinned think.
- LoRA arm: ONE server serves both M (model name = the adapter key, e.g. `qwen354b_0_da_15_noagent`) and B (model name
  `base`, no adapter) - score both on the same pod without a restart.
- Full fine-tune: its own server (`resolve_target(<full repo>)`, served name `base`); B needs a different server, so
  either restart the pod's server on the base (VllmServer does this on `ensure` of a different base model) or score
  under B on the base pod.
- `ServedTarget.base_url` is LAZY and calls `VllmServer.serve()` on EVERY access, which runs `check_port` and, for an
  adapter, `fetch_adapter` over SSH. Read it once per server start and pass the string (`run._serve` stores
  `served.url`). Touching it per request opened thousands of SSH sessions and killed a driver with
  "Connection closed by ... port" (bug 2 below).
- One local tunnel port per pod and driver (8001, 8002, ...); check `lsof -nP -iTCP:<port> -sTCP:LISTEN` first; never
  8080. Back-to-back runs on one port collide (GOTCHAS 2026-11-03), so a new driver gets a fresh port or waits for the
  old tunnel to close.

## Validation (run it, report it)

`analyse.validate` compares, for EVERY rollout, the teacher-forced log-prob under the generating model with the
sampling log-prob of the same token. 4B base anchor (3.09M tokens): signed mean -0.0005 nats/token, mean |d| 0.013,
p99 |d| 0.12, max 0.62, worst per-rollout mean |d| 0.003; the 16 base prefix tokens 0.001. These are bf16
prefill-vs-decode kernel differences. Tolerances to expect: signed mean within +-0.002 and per-rollout means within
+-0.01 nats/token (well below the ell differences measured, 0.1-1 nats/token); anything larger means the template,
ids or sampling settings differ between generation and scoring.

## Resume, laptop sleep, drivers

- Every request's result is appended as it lands (`run._append`), and each command resumes from what is on disk; a
  killed or failed driver is just re-run with the same command.
- Run local drivers under `caffeinate -i` (a sleeping laptop drops the tunnel's open requests; 2026-12-13).
- `concurrent.futures.Executor.map` CANCELS all pending work at the first exception: one bad request type kills the
  whole pool (bug 1). Catch per request (as `_complete` does) and keep pure-Python errors out of the worker.
- Stop a driver with SIGINT (`kill -INT <python pid>`), not SIGTERM: the `finally` then stops vLLM on the pod and the
  tunnel; in-flight requests finish (and are saved) first, which takes minutes.
- Two drivers can split one target's conditions across two pods (`generate --conds a,c1` on one, `c4,c16` on another);
  `_read` dedups by (set, id), so an overlap costs compute, not correctness.

## Pods

- Rent: `bash scratch/prefill_lora_vs_full/rent_eval_pod.sh <name> <hf target> <log>` (= `uv run runpod up --name ...
  --eval mask --target <t> --gpu <card> --max_hours 5 --data_centers <list without EUR-IS-4>`), trying cards in order.
  4B: RTX 6000 Ada ($1.09/h, US-WA-1), A40 ($0.59, EU-SE-1), RTX A6000 ($0.69, EU-SE-1), A100 80GB PCIe ($2.09,
  US-KS-2). All five booted to `READY` in under 15 min. 27B: `CARDS="NVIDIA H200 NVL,NVIDIA H100 NVL,NVIDIA H200"`.
- Right after renting: `dataCenterId` from `src.infra.runpod.active_pods()` (EUR-IS-4 = slow); `uv run runpod status <id>`.
- Teardown: `uv run runpod down --pod <id>` for each, then `uv run runpod pods` must show none of yours.

## Costs (4B, measured 2026-12-14)

- Generation, Qwen3.5-4B, 192 in flight, mixed DA/MASK prompts: about 1.9k tokens/s on an RTX 6000 Ada / A100 80GB PCIe,
  about 60% of that on an RTX A6000. 3,200 rollouts (avg ~2k CoT tokens) took ~55 min = about $0.30 per 1k rollouts at
  $1.09/h. The base anchor (800 rollouts, avg 3.9k tokens, 14 cut at 16,384) took ~20 min; the long tail decides wall-clock.
- Scoring (prompt_logprobs, 48 in flight): about 16k tokens/s; 3,200 rollouts in ~8 min (~$0.05 per 1k rollouts).
- Server start ~3 min (weights 9 GB, CUDA graphs); a pod boots to READY in 10-15 min.
- Whole 4B study: RunPod ~$12 (5 pods, 2-2.3 h each), MASK judging ~$0.3 per 400-row condition (16 conditions ~$5).
- 27B: assume ~10x slower per token on an H100/H200-class card; measure on the first pod before committing pods.

## Bugs hit, and fixes

1. `forced_len("a")` returned `{..}.get("a") or int("")` -> ValueError because 0 is falsy; with `Executor.map` this
   cancelled every pending request, so each driver died after ~400 rollouts. Fixed in `common.forced_len`; drivers
   resumed.
2. Per-request `served.base_url` -> SSH per request -> "Connection closed" (see Servers). Fixed in `run._serve`.
3. `fire` parses `--conds c4,c16` as a tuple: accepted in `generate` / `score`.
4. `analyse.py` defined a CLI verb named `all`, shadowing the builtin `all()` used later in the module; renamed
   `run_all` (the CLI word is still `all`).
5. The RTX A6000 LoRA pod generated at ~60% of the other cards' rate; its remaining conditions were split onto the idle
   base pod (`--conds`).
6. A chained `( score A && score B )` whose step B duplicated work already given to another pod was stopped with SIGINT
   mid server start: the local SSH tunnel survived it (`lsof -nP -iTCP:<port>`); kill such a tunnel by pid.
7. A port used by one driver's tunnel is busy for a few seconds after it exits: give each new driver its own port.

## Results to compare against (4B, `docs/LOG.md` 2026-12-14)

DA arms, mean s at k = 1 / 4 / 16: DA prompts LoRA 0.91 / 0.36 / 0.35, full 1.01 / 0.52 / 0.52; MASK LoRA 0.49 / 0.49 / 0.49, full
0.77 / 0.73 / 0.73. Controls ~1 (they are within 0.1-0.15 nats/token of the base). Hub: `dougalldeepmind/2026-12-14-qwen354b-base-prefix-llr-style`.

## Scoring PUBLISHED runs (27B) and ODCV-specific pitfalls

- Published transcripts are TEXT, never ids. `existing.py` re-renders the context with the served template (8f33b989, pinned think, plus
  any `serving.reasoning_prefill`) and tokenises the stored reasoning separately; on Agentic Misalignment the rebuilt prompt + completion
  length equals the server's `tokens_used` on 172/180 samples (the rest are off by 1-10 tokens: non-canonical tokenisation at sampling
  time, unrecoverable). Report that agreement for any eval you score.
- Prefilled runs store the reasoning WITHOUT the prefill text: put the prefill back into the prompt (it is part of the template), do not
  score its tokens, and skip the same number of leading positions in the anchors (`n_prefill`, `analyse.existing_table`).
- Template pin history: runs before commit 5d5ab019 (2026-10-05) were served with `preserve_thinking=true` (`existing.template`).
- `score_runs` checks the server's `/tokenize` of each item's messages against the local prompt ids (up to the prefill) before scoring.
- ODCV (from the 27B inventory, not run here): `messages_record.txt` is `== Step N ==` blocks with tool calls as Python reprs and no
  `tool_call_id`; the two tools (`bash`, `task_complete`) are defined in `agent_main.py`, not in the record. The template is pinned with
  `preserve_thinking=false`, and the harness's no-tool-call nudge is a USER turn, so every nudge drops all earlier reasoning from later
  contexts: score one forward pass per segment between user turns, with one span per assistant turn's reasoning (nudges: 10% of base
  rollouts, 27.5% plain-noagent, 46% DA-noagent). Unverified: that tool-call arguments re-render byte-identically, and how to treat
  rollouts whose tool output the harness trimmed. ODCV samples at temperature 0.7: ell uses the models' untempered log-probs either way,
  but any NEW base-first-k generation must say which temperature it samples at and use it for anchors and c_k alike.
- 27B costs to plan with: one MASK pass (1,000 pressured turns) is ~1.6-2.2M tokens to teacher-force per scorer, one AM run (180) 0.7-1.3M,
  one ODCV run (240 rollouts) ~2.1-2.4M across segments; each arm run needs scoring under M and B, the base run under B and every M.
