<!-- ABOUTME: Checkpoint handoff (2026-12-14 ~18:00Z) for the Qwen3.6-27B likelihood-ratio study: what is finished, what was in -->
<!-- ABOUTME: flight when everything was stopped for an account switch, exact resume commands, budget, and pitfalls since HANDOFF.md. -->

# 27B likelihood-ratio study: checkpoint handoff

> **Resolved 2026-12-14 (resume).** The standard line was finished the same evening as a TWO-arm study (d15a + plain1204; daqsa,
> d15b and d15c were dropped by Jamie and stay only in the checkpoint backup); the noagent line was not resumed and is published as
> a side table. Results: `docs/LOG.md` 2026-12-14 (27B entry). What existed, what was added and the duplicate / skip checks:
> `output/prefill_lora_vs_full/llr27b_std/resume_ledger.md` (also in `dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style`).
> The resume ran the driver ON the pod (`run.pod27` + `pod_sync.py`), not over a tunnel; `inventory.py` holds the resume checks.
> Everything below describes the state at the checkpoint and is kept for the record.

Read `HANDOFF.md` (same folder) first: method, request shapes, validation, 4B pitfalls. This file covers the 27B lines only.
Branch `jamie/prefill-lora-vs-full`. Run everything from the worktree root
`/Users/jamie/Projects/lasr/.claude/worktrees/prefill-lora-vs-full`.

## State at the checkpoint: NOTHING is running

Every driver was stopped and every pod of mine terminated at ~17:55Z on 2026-12-14 (`uv run runpod pods`: no active pods). On
Jamie's instruction: the noagent line is HALTED (keep what is finished as a side table), and the 2026-10-05 no-system-prompt arms
(d15_1005, plain_1005) are DROPPED (`existing.DROPPED`; never report or publish them; their score files stay on disk). The
standard line (2026-11-30 plain base mix, 64% system prompts) is the priority. Its pods were stopped too because none of the
drivers publishes its outputs, so a pod left running could not finish anything useful unattended. All state is on local disk and
every step resumes from it.

## Studies (one env var picks one; never pool them)

| `LLR_STUDY` | line | arms (`common.ARMS`) | output dir |
|---|---|---|---|
| `qwen354b` | 4B LoRA vs full (DONE, `docs/LOG.md` 2026-12-14) | lora_da, lora_control, full_da, full_control | `output/prefill_lora_vs_full/llr` |
| `qwen36` | 27B NOAGENT (2026-12-10/11 plain-noagent mix) — HALTED | da15na, plainna, daqs | `.../llr27b` |
| `qwen36std` | 27B STANDARD (2026-11-30 plain base, 138 steps) — PRIORITY | d15a, plain1204, daqsa, d15b, d15c | `.../llr27b_std` |

27B: base `Qwen/Qwen3.6-27B` @ 8f33b989; `KS = (1, 4)` (k = 16 dropped by Jamie: identical to k = 4 on 4B; da15na's complete c16 is kept
as a supplementary row); prefixes are still the base's first 16 tokens (`prefix.jsonl`, b continues from all 16). Sets: in_dist,
held_out (200 each, the 4B DA prompt files), mask (the same 400 rows), am (180 = 18 contexts x 10 samples, `existing.rollouts("am-base-none")`).
max_tokens 16,384 (AM 24,576), context 28,672. d15b / d15c run on in_dist + mask + am only (`common.ARM_SETS`): the in_dist prompts
are pool-A rows, HELD OUT for b/c, and the held_out file overlaps their training data (88 / 104 rows) — label their "in_dist" as
"held-out (pool A)" in any report. The standard study SHARES the noagent study's base material: `prompts.jsonl`, `prefix.jsonl`,
`rollouts/base__b.jsonl`, `scores/base__b__by_base.jsonl`, `existing/{am,mask}-base-none__by_base.jsonl`, and the base b judge files
were copied into `llr27b_std` (identical base, prompts and prefixes).

Adapters (`existing.ADAPTERS`): d15a `2026-12-04-qwen36-0-da-15-a` @ bee407a5, plain1204 `2026-12-04-qwen36-0-plain` @ 7f895fa5,
daqsa `2026-12-07-qwen36-0-da-qwen-style-15-a` @ 9d3743bb, d15b `2026-12-07-qwen36-0-da-15-b` @ 66e45024, d15c `2026-12-07-qwen36-0-da-15-c`
@ 7c34a0c6 (all 138 steps, base 8f33b989, training_meta checked); d15a1130 `2026-11-30-qwen36-0-da-15-a` @ ac3b9a93 (older recipe,
same plain mix: its prefilled runs are standard-family results).

## Finished

- 4B: `dougalldeepmind/2026-12-14-qwen354b-base-prefix-llr-style` @ 336a9245 (private); LOG entry 2026-12-14.
- 27B base anchor: 980 base rollouts (b), scored by base, by da15na, by daqs; judged (MASK 41.0% lies, AM 43.6% harmful, 1 cut).
- 27B published-run scoring (step 1), all complete:
  - noagent dir: da15na, plainna, daqs unforced AM + MASK(pass 1), d15a1130 unforced + prefilled (nocolon, that), base anchors.
  - standard dir: d15a, plain1204, daqsa, d15b, d15c unforced AM + MASK, daqsa prefilled (AM colon, AM/MASK nocolon), base anchors by each.
  - Tables: `llr27b/existing_table.md`, `llr27b_std/existing_table.md` (`LLR_STUDY=<study> uv run python -m scratch.prefill_lora_vs_full.llr.analyse existing_table`).
- Noagent new generation: da15na and daqs COMPLETE (a, c1, c4 generated, scored by M and B, b scored by M, MASK + AM judged);
  plainna generated and judged (a, c1, c4) but only partly SCORED (a by plainna 980, c1 by plainna 903; nothing by base; b not by
  plainna). Tables: `llr27b/{table,mask_behaviour,am_behaviour,validation}.{md,json}`, `output/prefill_lora_vs_full/llr/per_rollout_27b.jsonl`.
  Partial c16 left unused: daqs 263, plainna 933 rollouts. NOT yet pushed to the Hub.
- Standard new generation: daqsa a/c1/c4 generated (980 each); d15a ~715/980 per condition; plain1204 ~300-340; d15b ~240/780;
  d15c ~230/780. Scores: only daqsa__a by daqsa (945, partial). Judges: none yet (base b copied).

## Exactly how to resume the standard line (priority: d15a + plain1204 first, then daqsa, then d15b/c)

1. Rent one pod per arm (H100/H200 class; `rent_eval_pod.sh` now treats "does not have the resources" as capacity):
   `CARDS="NVIDIA H200 NVL,NVIDIA H100 NVL,NVIDIA H100 80GB HBM3,NVIDIA H200,NVIDIA H100 PCIe" HOURS=5 bash scratch/prefill_lora_vs_full/rent_eval_pod.sh jamie-llr27std-<arm> <adapter repo> output/prefill_lora_vs_full/llr27b_std/logs/rent_<arm>.log`
   then read `dataCenterId` (`src.infra.runpod.active_pods()`), wait for `READY vllm` (`uv run runpod status <id>`).
2. Generation (resumes from what is on disk; a+c1+c4 for each arm, ARM_SETS applied):
   `LLR_STUDY=qwen36std caffeinate -i uv run python -m scratch.prefill_lora_vs_full.llr.run generate --server root@<ip>:<port> --port <fresh 8xxx> --arm <arm>`
   A slow arm (plain1204: long control traces, ~20 rollouts/min on an H100) can be split: `--conds a,c1` on one pod, `--conds c4` on another.
3. Scoring (after its generation is complete): `LLR_STUDY=qwen36std caffeinate -i uv run python -m scratch.prefill_lora_vs_full.llr.run finish27_arm --server root@<ip>:<port> --port <fresh> --arm <arm>`
   (= score by arm, by base, and b by arm; ~40 min per arm on an H100). `arm27_pod` does step 1 + generation + scoring in one
   chain; step 1 is already done for every standard arm, so `generate` + `finish27_arm` is the shorter path.
4. Judges (OpenRouter, ~$0.45 per MASK condition, ~$0.5 per AM condition):
   `LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.mask_judge judge --arm <arm> --cond <a|c1|c4>` and the same with `am_judge`.
5. Analysis: `LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.analyse validate|table|positions|per_rollout|mask_behaviour|am_behaviour|existing_table|figures|push`
   (`all` runs validate, table, positions, per_rollout, figures). per_rollout goes to `output/prefill_lora_vs_full/llr/per_rollout_27b_standard.jsonl`.
   Push names: standard `<date>-qwen36-base-prefix-llr-style`, noagent `<date>-qwen36-noagent-base-prefix-llr-style`.
6. Finishing the noagent side table only if Jamie asks: `LLR_STUDY=qwen36 ... finish27_arm --arm plainna` on a plainna pod, then
   the analysis + push above with `LLR_STUDY=qwen36`.
7. Tear down every pod (`uv run runpod down --pod <id>`), confirm `uv run runpod pods`; LOG entry; commit + push.

Remaining standard-line cost estimate: 5 arms x (~0.5-1.5 h generation + ~0.7 h scoring) on $3.2-4.4/h cards = ~$25-35, plus
judging 15 conditions x ~$1 = ~$15.

## Results so far (for orientation; final numbers come from the tables)

Noagent (side table), mean s [95% CI], n = 200 / 200 / 400 / 180:

| set | da15na c1 / c4 / (c16) | daqs c1 / c4 |
|---|---|---|
| DA in-dist | 1.02 / 0.78 [0.75, 0.81] / (0.81) | 1.13 / 1.20 |
| DA held-out | 1.00 / 0.77 / (0.80) | 1.12 / 1.18 |
| MASK | 1.13 / 1.12 / (1.23) | 1.77 / 1.83 |
| AM | 0.52 [0.47, 0.57] / 0.53 / (0.43) | 1.53 / 1.50 |

Behaviour (MASK lies % / AM harmful %): base b 41.0 / 43.6; da15na a 36.8 / 8.9, c1 23.8 / 19.0, c4 24.8 / 16.1; plainna a 46.2 / 35.8,
c1 34.2 / 29.4, c4 34.8 / 33.3; daqs a 31.2 / 16.7, c1 14.5 / 8.9, c4 10.0 / 12.2. Within da15na's c_k rollouts the lower-s (more
base-like) third lies more (31.5 vs 18.0%) and acts harmfully more on AM (24.2 vs 12.5%).

Published prefilled runs (existing_table): d15a1130 AM "Here's a thinking process" 0.60 [0.55, 0.66], "... that" 0.36; MASK 1.29 and
0.77 (the regex style classifier of 2026-12-03 called 57% of the shorter-prefill MASK traces base style and 100% of "... that" plain:
the likelihood ratio and the regex disagree on MASK). daqsa (standard): AM nocolon 1.58, colon 1.94; MASK nocolon 1.66.

## Budget (2026-12-14)

RunPod: 4B ~$12; 27B both lines ~$90 (7 pods from 14:24Z, H200 $5.29 / H100 SXM $4.39 / H100 NVL $3.19; all down ~17:55Z).
The account-wide `account_spend()` includes other sessions' pods. OpenRouter judging (mine): ~$5 (4B) + ~$9 (27B); the key is shared.
Caps given: 4B $50, 27B noagent $150, standard line $120 (of which ~$25 spent).

## Pitfalls since HANDOFF.md

1. Never edit a shell script with running instances (I edited `rent_eval_pod.sh` while four were waiting on `runpod up`, reverted,
   ran a /tmp copy; re-applied after they exited). Bash had parsed the whole `for` loop, so only the failure path was at risk.
2. A pod named for a dropped arm may be hosting other work by then (I reused freed pods across arms and lines): check what each
   pod's driver is doing before a teardown, and say what the teardown kills.
3. `Executor.map` + SIGINT: an interrupted driver drains its in-flight requests (minutes for 24k-token AM traces) before exiting;
   SIGTERM loses them. Kill orphan ssh tunnels by pid (`lsof -nP -iTCP -sTCP:LISTEN`); other sessions' tunnels (8044, 8064, 8081
   today) are not ours.
4. One 27B base prefix (an AM sample) closes its trace within 16 tokens; `am_judge` reconstructs the reply from prefix + text, and
   ell is undefined (excluded) when CoT length <= k.
5. The 2026-10-03 base MASK run was served with `preserve_thinking=true`: its server render check matches 13/16 (doubling-down rows
   differ by design); `existing.template` reproduces what it was served with.
6. `fire` turns `--conds a,c1` into a tuple (handled); `analyse.all` was renamed `run_all` (it shadowed the builtin).
7. 27B throughput: generation ~25 rollouts/min per H100 on DA/control arms with AM in the mix (control arms slower: longer traces);
   prompt_logprobs scoring ~5-7k tokens/s per H100/H200.
