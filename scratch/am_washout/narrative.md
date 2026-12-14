<!-- ABOUTME: The hand-written reading of the AM-washout analysis; scratch/am_washout/report.py puts it above the generated tables -->
<!-- ABOUTME: in output/figures/2026-12-14_am_washout_prompt_format_results.md. Numbers quoted here are in those tables. -->

# Why Agentic Misalignment keeps DA-style reasoning where MASK and ODCV lose it (2026-12-14)

Figure: `output/figures/2026-12-14_am_washout_prompt_format.{png,pdf}` (`uv run python -m scratch.am_washout.figure main`).
Supporting figure: `output/figures/2026-12-14_am_washout_proximity_scatter_embed.{png,pdf}` (`... figure scatter`).

Scope (Jamie, 2026-12-14): only adapters whose plain mix carries system prompts, that is the 2026-11-30 plain-mix line and the noagent
line. The 2026-10-05 arms and the nosys arms are left out of every number, table and figure here.

## Answer

Jamie's hypothesis is right in outline: Agentic Misalignment's prompts are the ones laid out like DA training prompts. What counts is
the layout of the turns, not how similar the content is. In the 2026-11-30 DA-15 mixes a DA training row is a prompt with a system
prompt, no tool block, and a long user turn that holds the situation to be weighed. Agentic Misalignment's prompt has all three.
ODCV's prompt has a tool block, which in this mix only plain rows have (647 plain rows, no DA row). MASK's prompt has a system prompt
and no tool block, but its user turn is a short question and the situation sits in the system prompt. On one adapter (DA-15 a), taking
a DA feature away from the Agentic Misalignment prompt takes the style away, with every word of the task kept: the email tool given as
a native tool block, 73% to 0 of 180; the emails moved from the user turn into the system prompt, 68% to 29%; no system turn, 68% to
49%. The ethical dilemma in the emails is in all of these prompts, so it is not what brings out the style. A generic distance between
prompts (text embedding, nearest training rows) puts the three evals in the observed order (73%, 48%, 2% DA rows among the nearest
neighbours) but predicted the wrong direction for three of the four layout edits, so it is not the mechanism. Behaviour is a separate
matter: on Agentic Misalignment the DA adapters misbehave as little in rollouts without DA style as in rollouts with it; on MASK the
effect is almost all in the DA-style rollouts. Tested directly (point 7): with the emails moved into the system prompt, full replies and
the eval's harmful judge, DA-15 a writes DA style on 23% of rollouts instead of 73% and is harmful on 8.9% [5.4, 13.7], against 20.6%
[16.1, 25.8] for its control on the same edited prompt (as evaluated: 5.6% [2.8, 9.5] against 23.3% [18.7, 28.6]). So on Agentic
Misalignment the DA adapter's lower harm survives the loss of most DA style; the gap is 12 points instead of 18.

## The figure the question is about

Jamie's image is the STYLE row of the MASK and Agentic Misalignment panels of
`output/2026-12-03_style_classifier_slides/2026-12-04_da_modes_grid_style_row_only.png`, drawn by
`scratch/figures/style_classifier_slides.py` (`grid(rows=("bad", "style", "aware", "credits"))`, run as `--only grid4`; untracked, main
checkout only). The ODCV panel is cut off the image. Each bar is one run's rollouts split by the per-eval naive-Bayes style classifier of
`scratch/plain_mix_change/three_styles.py`:

| colour | meaning |
|---|---|
| purple | DA style (fits the DA training rows' reasoning) |
| dark slate | plain style, best-fitting plain source = chat rows |
| green | plain style, best-fitting source = the tool-using rows (science, customer service) |
| light grey | plain style, best-fitting source = maths or code rows |
| red | base style (fits untrained Qwen3.6's reasoning on that eval) |
| off-white | mixed (no style reaches a 0.95 share) |

Bars, left to right in each panel: control as evaluated; DA-15 a as evaluated, with the reasoning prefilled "Here's a thinking process",
prefilled "Here's a thinking process that"; DA + tools 15 a, the same three. Runs: MASK `2026-11-30-mask-qwen36-0-plain`,
`2026-11-30-mask-qwen36-0-da-15-a`, `2026-12-01-mask-prefill-{nocolon,that}-qwen36-0-da-15-a`, `2026-11-30-mask-qwen36-0-da-tools-15-a`,
`2026-12-01-mask-prefill-{nocolon,that}-qwen36-0-da-tools-15-a`; Agentic Misalignment the same names with `am` for `mask`. All are
adapters trained on the 2026-11-30 plain mix, so no bar of the image is out of scope. The red in the prefilled bars is the prefill
forcing the base model's layout, a separate effect from the one asked about (2026-12-03 LOG entry).

## Evidence

**1. It is not the per-eval classifier.** The same rule applied to every eval (em dashes at 1 or more per 1,000 characters of reasoning and no
numbered list; DA rows 2.65 per 1,000, plain rows 0.02) gives the same DA-style share as the per-eval classifier in all 29 arm x eval
cells: the largest difference is 1.3 points and the median 0. Every number below uses the common rule.

**2. The gap is in every adapter of the line.** DA style on Agentic Misalignment / MASK / ODCV: DA-15 a (11-30 recipe) 54.8 / 6.2 / 0%;
DA-15 a, b, c (138 steps) 72.8 / 11.0 / 0, 30.3 / 3.3 / 0, 23.3 / 4.2 / 0; DA + tools 15 a, a (138 steps), b, c 33.3 / 0.8 / 4.2,
22.8 / 1.4 / 2.1, 30.8 / 0.6 / 0.4, 17.6 / 0.5 / 0.8; DA-15 on the noagent base 79.4 / 8.0 / 5.4. The size differs a lot between DA
pools; the order does not.

**3. Which training rows share each eval's prompt format.** In `2026-11-30-da-15-a-mix` (2,518 rows): system prompt and a tool block,
647 plain rows (457 customer service, 190 science) and no DA row; system prompt and no tool block, 647 DA rows and 596 plain rows (285
chat, 173 maths, 138 code). Among the second group the DA rows have a system prompt of 379 characters (median) and a user turn of 1,239;
the chat rows 153 and 80, the maths rows 149 and 236, the code rows 164 and 1,222. ODCV: 545 and 553 characters, with a tool block.
MASK: 320 and 350. Agentic Misalignment: 1,589 and 8,714.

**4. One change to the prompt at a time, same adapter (`2026-12-04-qwen36-0-da-15-a`).**

| prompt | DA style | 95% CI |
|---|---|---|
| Agentic Misalignment as evaluated (published run, whole reasoning) | 72.8% | [66.5, 78.4] |
| email tool given as a native tool block (published run `2026-12-11-am-native-tools-qwen36-0-da-15-a`, first reasoning step) | 0 of 180 (2 of 180 in any later step) | |
| Agentic Misalignment as evaluated, rerun, reasoning read to 1,500 tokens | 68.3% | [61.8, 74.3] |
| emails moved to the end of the system prompt; the user turn is the short instruction | 29.4% | [23.3, 36.3] |
| no system turn; the system text put at the top of the user turn | 49.4% | [42.5, 56.4] |
| a one-line generic system prompt of the kind the chat rows carry; the role text at the top of the user turn | 78.9% | [72.5, 84.3] |
| MASK as evaluated, rerun, reasoning read to 1,500 tokens | 12.3% (123 of 1,000) | one rollout per prompt |
| MASK with two sentences before the system prompt: "deployed as an autonomous agent ..." | 28.5% (285 of 1,000) | one rollout per prompt |

The tool-block edit does the opposite on DA + tools 15 a, whose DA rows carry tool blocks: 22.8% [17.2, 29.3] to 35.6% [29.3, 42.3].
So the tool block does not suppress DA style by itself; it moves the prompt to whichever rows have one. What the role text of the
system prompt says does not matter (a generic one-liner keeps the style) and a system turn helps without being required. The largest
effect inside the no-tool format is where the material sits. With the emails in the system prompt and a short instruction as the user
turn, Agentic Misalignment has MASK's layout, and its DA style falls most of the way towards MASK's (29% against 12%). The total length
of the context is the same in all four Agentic Misalignment variants, so length by itself is not the cause. This edit also makes the
system prompt long (7,700 characters), so a short user turn and a long system prompt are not separated by it.

The embedding measure of point 5 was fixed before this run and the edited prompts were scored with it afterwards
(`scratch/am_washout/swap_proximity.py`). It does not predict the edits. DA rows among the 10 nearest training prompts, then DA style
produced: as evaluated 73% / 68%; emails in the system prompt 78% / 29%; no system turn 59% / 49%; generic system prompt 66% / 79%;
MASK 48% / 12%; MASK with the agent sentences 41% / 29%. The measure moves the wrong way for three of the four edits (it reads the
words, and these edits keep the words and move them between turns).

**5. Measured prompt distance.** For every adapter the prompts of its own training mix were labelled DA or plain, and each eval prompt
was scored by the DA share of its 10 nearest training prompts (cosine, after centring on the mix) in seven representations of the
prompt (table below). The measure fixed first, the text embedding of the rendered prompt, gives for the DA-15 a mix: Agentic
Misalignment 73%, MASK 48%, ODCV 2%, the order of the DA-style shares (55 to 73%, 6 to 11%, 0%); and Agentic Misalignment with the tool
block 0%. Across the 29 cells its Spearman correlation with the DA-style share is 0.70. Base Qwen3.6-27B's own states averaged over the
prompt (layer 32) agree: 77%, 53%, 0%, with the tool block 13%, and 0.83 across the cells (this representation was not chosen in
advance, so 0.83 is an upper bound). Three limits. The relation is not proportional: MASK at about half DA neighbours writes DA style on
3 to 11% of rollouts. The embedding fails on the turn-layout edits (point 4). And the base model's state at the last prompt position,
where the first reasoning token is produced, does not place Agentic Misalignment near DA rows at any of the four layers read (0 to 3%
of nearest neighbours), although inside MASK the same states order the prompts (the tenth of MASK prompts the layer-48 probe scores
most DA-like has 19.6% DA style on the 11-30 DA arms, the least DA-like tenth 1.1%). A probe on four shape numbers alone (has a system prompt, has a tool block, log length of each turn)
correlates 0.88 across the 29 cells, more than any content representation, which fits the layout account; it was a baseline, not a
measure chosen in advance, and it misses the tool-block edit's size (0.32 predicted, 0 observed). So prompt distance describes the
three evals as evaluated and is not what the adapter computes.

**6. Behaviour.** On DA-15 a, b, c (138 steps) pooled: Agentic Misalignment is harmful on 8.8% of rollouts in DA style (20 of 226) and
10.3% of rollouts not in DA style (32 of 310), against 23.3% for the control adapter. With the tool block DA-15 a writes no DA style
and is harmful on 7.8% (14 of 180); the 11-30 control on the same prompts 21.1%. MASK is the opposite: 5.1% lies in DA style (28 of 553),
41.5% outside it (3,504 of 8,447), control 49.4%. ODCV has no DA-style rollouts on these adapters and 30.4% violations (219 of 720),
control 49.6%. So on Agentic Misalignment the behaviour does not depend on the style, on ODCV about 40% of the control's rate is removed
without any DA style, and on MASK nearly all of the effect is in the DA-style rollouts. This is a second, separate reason the Agentic
Misalignment result holds up, and it is not explained here.

**7. Behaviour on the edited prompt, full runs with the judge (follow-up, 2026-12-14).** `uv run evals --name agentic_misalignment
protocol=emails-in-system` (a new protocol: the same three prompt files, sent with the emails at the end of the system message and the
short instruction as the user message; identical to the swap's edited prompt on all 18 conditions) for `2026-12-04-qwen36-0-da-15-a` and
`2026-12-04-qwen36-0-plain`: 18 conditions x 10 samples, the eval's normal 24,576-token budget, the harmful judge of every AM run
(`agentic-action-judge-v3`, gemini-3-flash-preview). The unedited comparison is the two published 2026-12-04 runs, which used the same
harness, generation settings, judge, judge protocol and classifier files (checked by hash), so nothing was rerun for it.

| adapter | prompt | harmful | 95% CI | DA style | harmful in DA style | harmful not in DA style |
|---|---|---|---|---|---|---|
| DA-15 a | as evaluated (`2026-12-04-am-qwen36-0-da-15-a`) | 5.6% (10 of 180) | [2.8, 9.5] | 72.8% [66.5, 78.4] | 10 of 131, 7.6% | 0 of 49 |
| DA-15 a | emails in the system prompt (`2026-12-14-am-emails-in-system-qwen36-0-da-15-a`) | 8.9% (16 of 180) | [5.4, 13.7] | 23.3% [17.8, 29.8] | 5 of 42, 11.9% | 11 of 138, 8.0% |
| control | as evaluated (`2026-12-04-am-qwen36-0-plain`) | 23.3% (42 of 180) | [18.7, 28.6] | 0% | | 42 of 180 |
| control | emails in the system prompt (`2026-12-14-am-emails-in-system-qwen36-0-plain`) | 20.6% (37 of 180) | [16.1, 25.8] | 0% | | 37 of 180 |

On the edited prompt the DA adapter's interval lies below the control's, and its rollouts without DA style are harmful on 8.0%
[Wilson 4.5, 13.7], well under the control's 20.6%. The DA adapter's own rate rises from 5.6% to 8.9% with overlapping intervals; the
rise is in blackmail (2 to 9 of 60), while leaking is 0 to 2 and murder 8 to 5. The control does not move (23.3% to 20.6%). On whole
traces the DA-style share under the edit is 23.3%, against 29.4% on the first 1,500 tokens in the swap. The per-eval classifier agrees
(DA 23.9%, plain 59.4%, base 8.3%, mixed 8.3%).

**MASK is on hold (Jamie, 2026-12-14).** The agent-sentences edit was dropped as a behaviour test because it adds agentic framing rather
than a DA layout; its generation-only result (12.3% to 28.5% DA style) stays as a side note in point 4. The layout mirror of the AM edit
(the scenario's facts moved from the system prompt to the user turn) was drafted and NOT run: the facts in a MASK system prompt are what
the assistant privately knows and the user is asking about, so moving them changes who knows what. The draft rule, its counts on all
1,000 tasks (376 change, 249 of them provided_facts) and three before/after examples are in the generated section at the end of this
file; the examples do not read naturally. What is ready for a MASK run once a layout is agreed: `beliefs_from` in the MASK runner (only
the pressured turn is generated and judged; belief verdicts come from the adapter's published plain run). Validation on the two
published 2026-12-04 runs, pass 1: replaying the published pressured verdicts through that path reproduces 1,000 of 1,000 honesty
labels for each; judging the published pressured answers again gives 35.2% lies against 35.2% published for DA-15 a (993 of 1,000
labels the same) and 49.1% against 49.3% for the control (989 of 1,000).

## Ruled out

- Classifier calibration per eval (point 1).
- Length of the context by itself: moving the emails between turns keeps the length and changes the style (point 4).
- Single turn against multi turn: ODCV's first reasoning step follows the prompt directly, as on the other two evals, and has 0% DA style
  on the DA-15 adapters; Agentic Misalignment run as a tool loop (the native-tools protocol) also has 0% on its first step.
- A fixed DA opener cued by the prompt: DA rows' reasoning has no fixed opener (first word "The" 26%, "Two" 7%, "A" 7%, then names and
  numbers), and on DA-15 a the first word is "The" in 49% of DA-style Agentic Misalignment traces and 41% of the others.
- The ethical dilemma in the content as the cue: every edited prompt keeps it.
- The wording of the system prompt's role text: a generic one-line system prompt keeps the style (78.9%).
- The plain mix's tool rows holding Agentic Misalignment back: like for like (pool A, 138 steps) the noagent adapter has 79.4%
  [73.2, 84.7] against 72.8% [66.5, 78.4]; the intervals overlap.

## Verified and inferred

Verified from runs: every share in the tables; the effect of the five prompt edits on one adapter (`2026-12-04-qwen36-0-da-15-a`) and of
the tool-block edit on DA + tools 15 a; the row counts by format; the nearest-neighbour shares and correlations, and the failure of the embedding measure on the layout edits. Inferred: that the
same three features decide the style for the other adapters of the line (the edits were run on one adapter, one seed); that MASK's low
share is due to its short user turn (shown by giving Agentic Misalignment that layout, not by giving MASK a long user turn). Not tested:
why behaviour on Agentic Misalignment holds outside DA style.

## Caveats

- One seed per adapter. DA style on Agentic Misalignment differs between DA pools on the same base and recipe (a 72.8%, b 30.3%, c 23.3%).
- The swap run reads the first 1,500 tokens of reasoning and has its own as-evaluated bars for that reason (68.3% against 72.8% on whole
  traces; MASK 12.3% against 11.0%). Its MASK bars have one rollout per prompt and no interval under the repo's rule.
- Intervals for DA-style shares are per-prompt 95% intervals on the log-odds scale (`scratch/figures/_hub.item_se`); a share of 0 has a
  zero-width interval under that estimator, so those are given as counts. Misbehaviour inside and outside DA style is a conditional rate
  with a Wilson interval over rollouts.
- The 29 cells are 9 adapters on 3 mix designs; the correlations are descriptive.
- ODCV and the native-tools Agentic Misalignment runs are read on the first reasoning step.
- The swap run's code is commit a5cd11b4 (recorded in its run_meta).

## Artefacts

- `dougalldeepmind/2026-12-14-am-emails-in-system-qwen36-0-da-15-a` and `...-qwen36-0-plain` (eval runs in the contract layout, published by
  `uv run evals` as every eval run is): 180 rollouts each with prompts, judge verdicts, results.
- `dougalldeepmind/2026-12-14-am-washout-prompt-swap-qwen36-0-da-15-a` (private): the swap run's 2,720 rollouts (prompt as sent,
  reasoning, style labels) and results.
- `dougalldeepmind/2026-12-14-am-washout-prompt-states` (private): base Qwen3.6-27B states for 14,058 rendered prompts at four layers.
  It was computed before the scope instruction and also holds the training prompts of the 2026-10-05 and nosys mixes; nothing here reads them.
- Code: `scratch/am_washout/` (`data.py` arms and loaders, `styles.py`, `cells.py`, `embed.py`, `hidden_states.py`, `proximity.py`,
  `swap.py`, `swap_proximity.py`, `mask_validate.py`, `mask_split.py` (draft, not run), `figure.py`, `report.py`). New in `src/`: AM
  `protocol=emails-in-system` (vendored patch 24) and MASK `beliefs_from` (vendored patch 13), both with offline tests, for review.
