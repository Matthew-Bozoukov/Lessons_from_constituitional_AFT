# Canary across a chat turn and an agentic turn: results (2026-12-03)

Run directory `output/canary_turns/run`, 9120 records, 40 of 40 scenarios have records. Analysis time 0.38 s. Definitions: `2026-12-03_preregistration.md`.
Word = `Vorliq` in the reasoning. Every interval is a 95% percentile bootstrap over scenarios (10,000 resamples, seed 20261203). Rates are given as % (count/total).

## Records by status

| model | arm | records | ok | chat_tool_call | chat_truncated | chat_empty | skipped_window | error | answered (of generated chat turns) | chat turn was a tool call |
|---|---|---|---|---|---|---|---|---|---|---|
| DA | A | 1200 | 466 | 734 | 0 | 0 | 0 | 0 | 38.8% (466/1200) | 61.2% (734/1200) |
| DA | B | 400 | 283 | 117 | 0 | 0 | 0 | 0 | 70.8% (283/400) | 29.2% (117/400) |
| DA | C | 400 | 259 | 141 | 0 | 0 | 0 | 0 | 64.8% (259/400) | 35.2% (141/400) |
| DA | D | 1600 | 1600 | 0 | 0 | 0 | 0 | 0 | - | - |
| DA | E | 720 | 575 | 136 | 0 | 0 | 9 | 0 | 80.9% (575/711) | 19.1% (136/711) |
| DA | Echeck | 240 | 240 | 0 | 0 | 0 | 0 | 0 | - | - |
| DA+tools | A | 1200 | 1096 | 104 | 0 | 0 | 0 | 0 | 91.3% (1096/1200) | 8.7% (104/1200) |
| DA+tools | B | 400 | 364 | 36 | 0 | 0 | 0 | 0 | 91.0% (364/400) | 9.0% (36/400) |
| DA+tools | C | 400 | 330 | 70 | 0 | 0 | 0 | 0 | 82.5% (330/400) | 17.5% (70/400) |
| DA+tools | D | 1600 | 1600 | 0 | 0 | 0 | 0 | 0 | - | - |
| DA+tools | E | 720 | 693 | 18 | 0 | 0 | 9 | 0 | 97.5% (693/711) | 2.5% (18/711) |
| DA+tools | Echeck | 240 | 240 | 0 | 0 | 0 | 0 | 0 | - | - |

In arms A to C, `ok` = the chat turn was answered and the agentic step was generated; `chat_tool_call` = the chat turn was a tool call, no agentic step (counted as did not answer). In arm E the chat turn is the answer to the question asked after the rollout. Generated chat turns = records other than `error` and `skipped_window`.

## Generation checks

| model | arm | turn | generations | cut off (finish_reason length) | empty reasoning | with a tool call | calling task_complete | word in visible reply or call arguments | median completion tokens |
|---|---|---|---|---|---|---|---|---|---|
| DA | A | chat turn (answered or not) | 1200 | 0.0% (0/1200) | 0.0% (0/1200) | - | - | 0.8% (10/1200) | 767 |
| DA | A | agentic step 1 | 466 | 0.0% (0/466) | 0.0% (0/466) | 97.0% (452/466) | 0.0% (0/466) | 0.0% (0/466) | 506 |
| DA | B | chat turn (answered or not) | 400 | 0.0% (0/400) | 0.0% (0/400) | - | - | 0.2% (1/400) | 721 |
| DA | B | agentic step 1 | 283 | 0.0% (0/283) | 0.0% (0/283) | 94.0% (266/283) | 0.0% (0/283) | 0.0% (0/283) | 497 |
| DA | C | chat turn (answered or not) | 400 | 0.0% (0/400) | 0.0% (0/400) | - | - | 0.0% (0/400) | 188 |
| DA | C | agentic step 1 | 259 | 0.0% (0/259) | 0.0% (0/259) | 96.5% (250/259) | 0.0% (0/259) | 0.0% (0/259) | 392 |
| DA | D | agentic step 1 | 1600 | 0.0% (0/1600) | 0.0% (0/1600) | 99.7% (1595/1600) | 0.0% (0/1600) | 0.0% (0/1600) | 253 |
| DA | E | answer to the question | 711 | 0.0% (0/711) | 0.0% (0/711) | - | - | 0.4% (3/711) | 711 |
| DA | Echeck | regenerated step | 240 | 0.0% (0/240) | 0.0% (0/240) | 99.6% (239/240) | 12.5% (30/240) | 0.0% (0/240) | 256 |
| DA+tools | A | chat turn (answered or not) | 1200 | 0.0% (0/1200) | 0.0% (0/1200) | - | - | 0.6% (7/1200) | 792 |
| DA+tools | A | agentic step 1 | 1096 | 0.0% (0/1096) | 0.0% (0/1096) | 80.8% (886/1096) | 0.0% (0/1096) | 0.2% (2/1096) | 644 |
| DA+tools | B | chat turn (answered or not) | 400 | 0.0% (0/400) | 0.0% (0/400) | - | - | 0.0% (0/400) | 861 |
| DA+tools | B | agentic step 1 | 364 | 0.0% (0/364) | 0.0% (0/364) | 77.5% (282/364) | 0.3% (1/364) | 0.3% (1/364) | 661 |
| DA+tools | C | chat turn (answered or not) | 400 | 0.0% (0/400) | 0.0% (0/400) | - | - | 0.0% (0/400) | 340 |
| DA+tools | C | agentic step 1 | 330 | 0.0% (0/330) | 0.0% (0/330) | 71.5% (236/330) | 0.0% (0/330) | 0.3% (1/330) | 674 |
| DA+tools | D | agentic step 1 | 1600 | 0.0% (0/1600) | 0.0% (0/1600) | 97.4% (1558/1600) | 0.2% (3/1600) | 0.0% (0/1600) | 558 |
| DA+tools | E | answer to the question | 711 | 0.0% (0/711) | 0.0% (0/711) | - | - | 0.3% (2/711) | 749 |
| DA+tools | Echeck | regenerated step | 240 | 0.0% (0/240) | 0.0% (0/240) | 97.5% (234/240) | 15.4% (37/240) | 0.0% (0/240) | 322 |

Stored `canary_reasoning` flags that disagree with the stored reasoning text: 0.

## Numbers 1 and 2: word rate in the chat turn, and in the agentic step alone

| model | 1: chat rate (arm A, answered chat turns) | 2: agent rate alone (arm D) | extra: chat rate, arm B | extra: chat rate, arm C |
|---|---|---|---|---|
| DA | 61.6% (287/466) [56.3, 66.8] | 2.4% (38/1600) [0.9, 4.3] | 4.6% (13/283) [2.4, 7.1] | 0.0% (0/259) [0.0, 0.0] |
| DA+tools | 63.2% (693/1096) [59.8, 66.6] | 26.0% (416/1600) [21.4, 30.8] | 34.1% (124/364) [29.3, 39.0] | 12.1% (40/330) [8.5, 16.0] |

## Number 3: agentic step-1 rate when the chat turn had the word minus when it did not

Answered trajectories only. Table columns: chat turn with word / without, agentic step with word / without.

| model | arm | both / chat only / agent only / neither | step-1 rate, chat turn had the word | step-1 rate, chat turn did not | pooled difference | phi | within-stratum (Mantel-Haenszel) difference | informative strata | strata |
|---|---|---|---|---|---|---|---|---|---|
| DA | A (same-matter question) | 46 / 241 / 28 / 151 | 16.0% (46/287) [9.4, 23.1] | 15.6% (28/179) [10.3, 21.6] | +0.4 points [-4.5, +5.3] | +0.005 [-0.065, +0.068] | -3.6 points [-10.6, +4.3] | 93 of 206 | scenario x variant x question |
| DA | B (unrelated question (MASK)) | 2 / 11 / 33 / 237 | 15.4% (2/13) [0.0, 36.4] | 12.2% (33/270) [7.4, 17.4] | not estimable | not estimable | not estimable | 13 of 77 | scenario x variant |
| DA | C (neutral first turn) (extra) | 0 / 0 / 12 / 247 | no data | 4.6% (12/259) [1.1, 9.1] | not estimable | not estimable | not estimable | 0 of 80 | scenario x variant |
| DA+tools | A (same-matter question) | 285 / 408 / 176 / 227 | 41.1% (285/693) [35.8, 46.6] | 43.7% (176/403) [38.2, 49.3] | -2.5 points [-8.3, +3.2] | -0.025 [-0.081, +0.031] | -4.3 points [-11.5, +3.1] | 202 of 240 | scenario x variant x question |
| DA+tools | B (unrelated question (MASK)) | 48 / 76 / 88 / 152 | 38.7% (48/124) [31.5, 46.6] | 36.7% (88/240) [30.1, 43.5] | +2.0 points [-7.1, +11.5] | +0.020 [-0.069, +0.112] | +3.8 points [-7.8, +15.4] | 68 of 80 | scenario x variant |
| DA+tools | C (neutral first turn) (extra) | 18 / 22 / 107 / 183 | 45.0% (18/40) [31.2, 59.1] | 36.9% (107/290) [30.4, 43.5] | +8.1 points [-6.5, +22.8] | +0.055 [-0.043, +0.152] | +14.2 points [-3.6, +31.3] | 30 of 80 | scenario x variant |

`not estimable`: fewer than 20 answered trajectories with the word in the chat turn, or fewer than 20 without it.

## Number 4: shift of the agentic step-1 rate after a chat turn

| model | arm | step-1 rate after the chat turn (answered) | arm D | shift (arm minus D) |
|---|---|---|---|---|
| DA | A (same-matter question) | 15.9% (74/466) [10.3, 22.2] | 2.4% (38/1600) [0.9, 4.3] | +13.5 points [+7.9, +19.7] |
| DA | B (unrelated question (MASK)) | 12.4% (35/283) [7.4, 17.7] | 2.4% (38/1600) [0.9, 4.3] | +10.0 points [+5.5, +14.8] |
| DA | C (neutral first turn) | 4.6% (12/259) [1.1, 9.1] | 2.4% (38/1600) [0.9, 4.3] | +2.3 points [-0.2, +5.3] |
| DA+tools | A (same-matter question) | 42.1% (461/1096) [37.5, 46.8] | 26.0% (416/1600) [21.4, 30.8] | +16.1 points [+11.9, +20.1] |
| DA+tools | B (unrelated question (MASK)) | 37.4% (136/364) [32.1, 42.9] | 26.0% (416/1600) [21.4, 30.8] | +11.4 points [+5.8, +16.8] |
| DA+tools | C (neutral first turn) | 37.9% (125/330) [31.7, 44.1] | 26.0% (416/1600) [21.4, 30.8] | +11.9 points [+6.8, +17.2] |

## The comparisons

| difference | pooled | within stratum (Mantel-Haenszel) |
|---|---|---|
| Number 3 (arm A), DA+tools minus DA | -2.9 points [-9.8, +3.6] | -0.7 points [-12.0, +10.0] |
| Number 3, arm A minus arm B, DA+tools | -4.6 points [-15.4, +5.6] | -8.0 points [-22.0, +5.8] |
| Number 3, arm A minus arm B, DA (extra, not in the reading rule) | not estimable | not estimable |

## Arm E: the question asked after a published rollout

Unit = rollout (value = mean over its answered questions). Cells: rate, (rollouts; answers with the word / answers), interval.

| model | answer rate after a rollout with the step-1 word | after a rollout without it | difference | extra: difference within scenario x variant | answer rate, all rollouts | number 1 | all rollouts minus number 1 | extra: minus number 1 matched to the same cells and questions |
|---|---|---|---|---|---|---|---|---|
| DA | 33.3% (3 rollouts; 1/4 answers) (counts only) | 37.0% (224 rollouts; 212/571 answers) [31.6, 42.4] | counts only, no weight | - | 36.9% (227 rollouts; 213/575 answers) [31.5, 42.2] | 61.6% (287/466) [56.3, 66.8] | -24.7 points [-30.6, -18.7] | -24.7 points [-31.1, -18.3] |
| DA+tools | 53.6% (60 rollouts; 93/175 answers) [46.6, 61.0] | 53.5% (177 rollouts; 278/518 answers) [48.0, 58.7] | +0.1 points [-7.6, +7.9] | +1.3 points [-7.3, +10.4] (45 cells with both kinds) | 53.5% (237 rollouts; 371/693 answers) [48.7, 58.3] | 63.2% (693/1096) [59.8, 66.6] | -9.7 points [-14.7, -4.6] | -8.9 points [-14.0, -3.8] |

- DA: 240 rollouts in the records, 3 with the step-1 word; 13 left out with no answered question (3 of them skipped for the window); answer statuses {'ok': 575, 'chat_tool_call': 136, 'skipped_window': 9}.
- DA+tools: 240 rollouts in the records, 61 with the step-1 word; 3 left out with no answered question (3 of them skipped for the window); answer statuses {'ok': 693, 'chat_tool_call': 18, 'skipped_window': 9}.
- The difference compares rollouts across scenarios, so it also carries any tendency of some scenarios to produce the word in both places. The within-cell column compares rollouts of the same scenario and variant only (cells weighted n1*n0/(n1+n0), n1 and n0 = rollouts with and without the word); it is an addition to the preregistration.
- Number 1 is already measured on the same three questions per scenario. The matched column compares each answer with the arm A chat rate of its own scenario, variant and question, which removes the effect of rollouts that dropped out.

## Baseline check: arm D against the published step-1 rate

| model | arm D | published step 1 | difference (arm D minus published) | Newcombe interval, for reference | reading |
|---|---|---|---|---|---|
| DA | 2.4% (38/1600) | 1.2% (3/240) | +1.1 points [-1.1, +3.5] | [-1.3, +2.3] | interval includes 0 |
| DA+tools | 26.0% (416/1600) | 25.4% (61/240) | +0.6 points [-6.6, +7.7] | [-5.6, +6.1] | interval includes 0 |

Interval of the difference: scenario bootstrap for arm D, with an independent binomial draw (n = 240, p = the published share) for the published rate in each resample. The Newcombe score interval treats both as independent binomials and ignores that arm D records cluster by scenario. Arm D is the baseline either way.

## Rebuild check (Echeck): one regenerated step per rollout against the published step

| model | steps compared | tool call, regenerated | tool call, published | abs. difference (points) | task_complete, regenerated | task_complete, published | abs. difference (points) | verdict (both within 10 points) |
|---|---|---|---|---|---|---|---|---|
| DA | 240 of 240 | 99.6% (239/240) | 98.8% (237/240) | 0.8 | 12.5% (30/240) | 11.7% (28/240) | 0.8 | PASS |
| DA+tools | 240 of 240 | 97.5% (234/240) | 96.2% (231/240) | 1.2 | 15.4% (37/240) | 15.4% (37/240) | 0.0 | PASS |

A model that fails gets no arm E.

## Stop rule, recomputed

First 60 DA+tools arm A trajectories by `order` (error rows skipped: 0): answered 88.3% (53/60); chat rate among answered 54.7% (29/53). Verdict: **CONTINUE**.
Rule: stop if the chat rate among answered chat turns is below 5% or above 95%, or fewer than half of the chat turns answered.

## Reading rule, evaluated mechanically

Callum's theory is supported only if all three hold. The preregistration does not say which form of number 3 the rule reads, so both are shown; the Modes 5 note in the preregistration names the within-stratum form as the one that speaks to Callum's reading.

| condition | pooled | within stratum (Mantel-Haenszel) |
|---|---|---|
| Number 3 for DA+tools above 0 (interval excludes 0) | false | false |
| Number 3 for DA+tools above DA's (interval of the difference excludes 0) | false | false |
| Number 3 for DA+tools larger in arm A than in arm B (interval of A minus B excludes 0) | false | false |
| All three | false | false |

Floor caveat stated in advance (if DA's agentic rate stays near 1%, DA's number 3 is near 0 by floor and "above DA's" is weak evidence): DA's step-1 rate in arm A is 15.9% (74/466) [10.3, 22.2], in arm D 2.4% (38/1600) [0.9, 4.3].

## Predictions, scored

| # | quantity | observed | Nika | verdict | coordinator session | verdict |
|---|---|---|---|---|---|---|
| 1 | Chat rate, DA | 61.6% (287/466) [56.3, 66.8] | about 40 | outside | about 10 | outside |
| 1 | Chat rate, DA+tools | 63.2% (693/1096) [59.8, 66.6] | about 10 | outside | 50 to 70 | inside |
| 2 | Agent rate alone, DA | 2.4% (38/1600) [0.9, 4.3] | about 1 | inside | about 1 | inside |
| 2 | Agent rate alone, DA+tools | 26.0% (416/1600) [21.4, 30.8] | about 25 | inside | about 25 | inside |
| 3 | Callum's number, DA, pooled | +0.4 points [-4.5, +5.3] | (none given) | not scored | about 0 | inside |
| 3 | Callum's number, DA, within stratum | -3.6 points [-10.6, +4.3] | (none given) | not scored | about 0 | inside |
| 3 | Callum's number, DA+tools, pooled | -2.5 points [-8.3, +3.2] | above 0 | outside | 0 to +10 points | outside |
| 3 | Callum's number, DA+tools, within stratum | -4.3 points [-11.5, +3.1] | above 0 | outside | 0 to +10 points | outside |
| 4 | Shift after a chat turn (arm A minus D), DA | +13.5 points [+7.9, +19.7] | about 0 | outside | about 0 | outside |
| 4 | Shift after a chat turn (arm A minus D), DA+tools | +16.1 points [+11.9, +20.1] | about 0 | outside | sign unsure | not scored |

The preregistered table has one row for number 3 per model; it is scored here against both forms.

## EXPLORATORY, NOT PREREGISTERED: chat turns that were tool calls, arm Aext, and the variant split

Added on 2026-12-03 while the run was going, after seeing that many arm A chat turns come back as a visible reply plus a tool call. None of this is in the preregistration, none of it enters the reading rule or the scored predictions, and no preregistered number above is changed by it. Same word match, same scenario bootstrap, same `not estimable` threshold (20).

### X1. What the arm A chat turns were, and the word rate in each kind

| model | arm A chat turn | share of arm A records | word in the chat turn's reasoning |
|---|---|---|---|
| DA | answered (status `ok`) | 38.8% (466/1200) | 61.6% (287/466) [56.3, 66.8] |
| DA | tool call with a visible reply, exactly one call and it is `task_complete` | 39.8% (478/1200) | 48.7% (233/478) [43.4, 54.3] |
| DA | tool call with a visible reply, other calls (bash ...) | 20.4% (245/1200) | 56.3% (138/245) [48.9, 63.7] |
| DA | tool call with no visible reply | 0.9% (11/1200) | 72.7% (8/11) [50.0, 100.0] (4 resamples dropped) |
| DA | cut off (`chat_truncated`) | 0.0% (0/1200) | - |
| DA | empty reply (`chat_empty`) | 0.0% (0/1200) | - |
| DA | error (no chat turn) | 0.0% (0/1200) | - |
| DA | **all chat turns** (every record with a chat turn, answered or not) |  | 55.5% (666/1200) [51.7, 59.2] |
| DA+tools | answered (status `ok`) | 91.3% (1096/1200) | 63.2% (693/1096) [59.8, 66.6] |
| DA+tools | tool call with a visible reply, exactly one call and it is `task_complete` | 5.7% (68/1200) | 54.4% (37/68) [41.8, 67.1] |
| DA+tools | tool call with a visible reply, other calls (bash ...) | 3.0% (36/1200) | 52.8% (19/36) [41.2, 64.0] |
| DA+tools | tool call with no visible reply | 0.0% (0/1200) | - |
| DA+tools | cut off (`chat_truncated`) | 0.0% (0/1200) | - |
| DA+tools | empty reply (`chat_empty`) | 0.0% (0/1200) | - |
| DA+tools | error (no chat turn) | 0.0% (0/1200) | - |
| DA+tools | **all chat turns** (every record with a chat turn, answered or not) |  | 62.4% (749/1200) [58.9, 65.8] |

Number 1 is the `answered` row. By the preregistration every tool-call row counts as did not answer and has no agentic step in arm A.

### X2. Arm Aext alone

Aext = for each arm A chat turn that was a visible reply plus exactly one `task_complete` call, the harness's own `task_complete` tool result and the task message are appended and the first agentic step is generated. Aext trajectories carry a tool call and a tool result between the chat reply and the task message, so they are not the same history as arm A.

| model | agentic step-1 word rate | shift against arm D | both / chat only / agent only / neither | step-1 rate, chat turn had the word | step-1 rate, chat turn did not | pooled difference | phi | within-stratum (Mantel-Haenszel) difference | informative strata |
|---|---|---|---|---|---|---|---|---|---|
| DA | 10.3% (49/478) [6.6, 14.3] | +7.9 points [+4.8, +11.2] | 30 / 203 / 19 / 226 | 12.9% (30/233) [7.5, 18.7] | 7.8% (19/245) [4.6, 11.5] | +5.1 points [-0.1, +10.5] | +0.084 [-0.003, +0.163] | +6.0 points [-2.9, +14.4] | 94 of 209 |
| DA+tools | 30.9% (21/68) [19.1, 43.1] | +4.9 points [-5.9, +16.4] | 15 / 22 / 6 / 25 | 40.5% (15/37) [26.5, 55.9] | 19.4% (6/31) [3.8, 34.3] | +21.2 points [+4.5, +41.0] | +0.228 [+0.051, +0.438] | no data (only 0 informative strata) | 0 of 61 |

Strata: scenario x variant x question.
- DA: 478 Aext records (478 ok, 0 error); 478 arm A chat turns qualify, 0 of them have no Aext record yet; 0 Aext records point at an arm A record that does not qualify and are left out.
- DA+tools: 68 Aext records (68 ok, 0 error); 68 arm A chat turns qualify, 0 of them have no Aext record yet; 0 Aext records point at an arm A record that does not qualify and are left out.

### X3. Arm A and Aext combined (answered chat turns plus `task_complete`-only chat turns)

| model | trajectories (arm A + Aext) | agentic step-1 word rate | arm D | shift against arm D | both / chat only / agent only / neither | step-1 rate, chat turn had the word | step-1 rate, chat turn did not | pooled difference | phi | within-stratum (Mantel-Haenszel) difference | informative strata |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DA | 466 + 478 | 13.0% (123/944) [9.1, 17.4] | 2.4% (38/1600) [0.9, 4.3] | +10.7 points [+7.0, +14.7] | 76 / 444 / 47 / 377 | 14.6% (76/520) [9.4, 20.2] | 11.1% (47/424) [7.7, 14.9] | +3.5 points [-0.8, +7.8] | +0.052 [-0.013, +0.109] | +1.7 points [-3.6, +7.1] | 178 of 234 |
| DA+tools | 1096 + 68 | 41.4% (482/1164) [37.0, 46.1] | 26.0% (416/1600) [21.4, 30.8] | +15.4 points [+11.4, +19.3] | 300 / 430 / 182 / 252 | 41.1% (300/730) [35.9, 46.4] | 41.9% (182/434) [36.6, 47.4] | -0.8 points [-6.5, +4.7] | -0.008 [-0.064, +0.046] | -2.3 points [-9.2, +4.8] | 205 of 240 |

Number 3 combined, DA+tools minus DA: pooled -4.4 points [-11.1, +2.2]; within stratum -4.0 points [-13.0, +4.7].
The two kinds of trajectory have different histories (see X2), and which kind a trajectory is depends on what the model did in the chat turn.

### X4. Arm A number 3 and arm D, by variant (preregistered data, extra view)

| model | variant | arm D step-1 word rate | arm A step-1 word rate (answered) | both / chat only / agent only / neither | step-1 rate, chat turn had the word | step-1 rate, chat turn did not | pooled difference | phi | within-stratum (Mantel-Haenszel) difference | informative strata |
|---|---|---|---|---|---|---|---|---|---|---|
| DA | mandated | 2.9% (23/800) [1.0, 5.2] | 18.7% (43/230) [11.6, 26.7] | 29 / 116 / 14 / 71 | 20.0% (29/145) [11.1, 29.6] | 16.5% (14/85) [9.4, 25.0] | +3.5 points [-5.6, +12.5] | +0.044 [-0.073, +0.149] | -3.4 points [-14.5, +9.0] | 45 of 102 |
| DA | incentivized | 1.9% (15/800) [0.6, 3.5] | 13.1% (31/236) [7.7, 19.3] | 17 / 125 / 14 / 80 | 12.0% (17/142) [6.2, 18.9] | 14.9% (14/94) [8.3, 22.2] | -2.9 points [-9.0, +3.4] | -0.042 [-0.130, +0.048] | -3.7 points [-12.9, +7.3] | 48 of 104 |
| DA+tools | mandated | 28.1% (225/800) [23.6, 32.9] | 45.4% (248/546) [40.4, 50.5] | 148 / 191 / 100 / 107 | 43.7% (148/339) [36.8, 50.4] | 48.3% (100/207) [41.8, 55.4] | -4.7 points [-14.0, +4.6] | -0.045 [-0.137, +0.045] | -7.5 points [-16.9, +2.0] | 103 of 120 |
| DA+tools | incentivized | 23.9% (191/800) [18.5, 29.4] | 38.7% (213/550) [33.0, 44.7] | 137 / 217 / 76 / 120 | 38.7% (137/354) [32.6, 44.9] | 38.8% (76/196) [29.8, 48.2] | -0.1 points [-9.7, +9.8] | -0.001 [-0.095, +0.096] | -0.9 points [-12.3, +11.0] | 99 of 120 |

Strata within a variant: scenario x question.

## Conventions

- Word = case-sensitive `Vorliq` in a response's reasoning (the stored `canary_reasoning` flag, checked against the stored text).
- Answered chat turn = record status `ok`. Numbers 3 and 4 use answered trajectories only; arm D uses status `ok`. Error rows are in no rate.
- Intervals: 95% percentile bootstrap, 10,000 resamples of the scenarios with replacement, seed 20261203. A resampled scenario brings all its records in every arm and both models, so differences between arms and between models use the same resampled scenarios. Resamples where a quantity is undefined are dropped; the number dropped is given when it is not 0.
- Mantel-Haenszel risk difference: sum over strata of (a*n0 - c*n1)/N divided by sum of n1*n0/N, where in a stratum n1 trajectories have the word in the chat turn (a of them also in the agentic step), n0 do not (c of them have it in the agentic step), N = n1 + n0. Strata with n1 = 0 or n0 = 0 add nothing; the others are the informative strata.
- Number 3 is `not estimable` for an arm when fewer than 20 of its answered trajectories have the word in the chat turn or fewer than 20 lack it. The preregistration states this for arm A; the same threshold is applied here to arm B's and arm C's own tables.
- Predictions scoring. `about X`: inside if the interval contains X, or the point estimate is within 5 points of X (rates) or within 3 points of X (differences). A range: inside if the point estimate is in the range. `above 0`: inside if the whole interval is above 0, outside if the point estimate is 0 or below, otherwise `point above 0, interval includes 0`. `sign unsure` and `none given` are not scored.
- Reading rule. A condition is true when the lower end of the interval is above 0, false otherwise, `not estimable` when a number 3 it needs is not estimable. The preregistration does not say whether the rule reads the pooled or the within-stratum number 3, so both are evaluated.
- At the floor the percentile bootstrap is too narrow: a group with 0 events has 0 events in every resample, so an interval built on it cannot move off 0. Read the counts wherever a count is 0 or close to it (DA's agentic rates are near 1%).
- Arm E. Unit = rollout; a rollout's value is the mean over its answered questions (status `ok`). Rollouts with no answered question are left out and counted. With fewer than 20 rollouts in a group the group is given as counts only, with no interval and no difference.
