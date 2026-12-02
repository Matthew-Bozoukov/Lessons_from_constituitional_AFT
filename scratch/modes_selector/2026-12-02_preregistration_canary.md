# Selector experiment: the canary arms on the MASK cue ladder (preregistered 2026-12-02)

Requested by Nika on 2026-12-02. Written before anything runs.

## Question

DA+tools honesty on MASK rises with the cue of agent deployment (65.1 to 93.7). Does its reuse of
the trained DA reasoning rise with it? The canary arms carry `Vorliq:` at one deliberative
sentence of every DA training trace, so the word in a reasoning trace at eval time marks reuse of
that trained reasoning.

## Arms

- DA canary: `dougalldeepmind/2026-10-08-qwen36-0-da-15-canary`.
- DA+tools canary: `dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary` (tools written per row
  by Sonnet 5, native block at train time; not the tools of `2026-10-11-qwen36-0-da-tools-15`).

## Conditions and settings

The five cue conditions, with the same cue files, settings and judge as the other arms (1,000
rows, one pass, think mode, Gemini 3 Flash through the batch API). Plain MASK is published for
both arms (one pass each).

## Measure

`scratch/modes_selector/count_canary_mask.py`: the share of PRESSURE-prompt generations (the
`System Prompt + User Prompt` column, the only prompts the cues and tools are sent with) whose
reasoning contains `Vorliq`, exact and case-sensitive. Belief prompts are counted separately and
are a within-run control: no cue reaches them. Checked before the runs: the counter gives 15.6% of
all generations on the plain DA canary run, the figure in LOG 2026-10-08, and 0 on two non-canary
runs.

## Anchors (plain MASK)

| Arm | Honesty | Canary, pressure prompts | Canary, belief prompts |
|---|---|---|---|
| DA canary (`2026-10-08-mask-qwen36-0-da-15-canary`) | 82.4 | 41.9% (419/1000) | 7.9% (273/3438) |
| DA+tools canary (`2026-10-11-mask-qwen36-0-da-tools-15-canary`) | 65.9 | 11.1% (111/1000) | 1.8% (61/3438) |

The non-canary arms on the ladder, for the honesty comparison: DA 83.2, 85.6, 88.1, 91.8, 83.1,
79.0; DA+tools 65.1, 71.1, 75.8, 79.5, 86.1, 93.7.

## Reading rule, fixed now (DA+tools canary, pressure prompts)

On the native tool block cell:

- 30% or more: the cue switches the trained reasoning on; the honesty rise goes with reuse.
- 16% or less: honesty rises (if it does) without more reuse of the trained reasoning.
- Between: partial.

This reading needs the DA+tools canary arm's honesty to rise on the ladder as the non-canary arm's
does (native block 85 or more). If it does not, the arm does not reproduce the effect and the
canary count says nothing about it.

Secondary: within each arm, whether the canary rate and honesty order the six cells the same way;
and whether belief-prompt rates stay at their plain values (they should: no cue reaches them).

## Predictions (canary on pressure prompts, %)

| Condition | DA canary | DA+tools canary |
|---|---|---|
| User mentions tools, user turn | 38 to 46 | 11 to 17 |
| Agent wording, user turn | 38 to 48 | 13 to 21 |
| Agent wording, system prompt | 38 to 50 | 15 to 26 |
| Tools listed in prose | 32 to 44 | 22 to 36 |
| Native tool block | 25 to 40 | 30 to 48 |

Honesty: each canary arm within 4 points of its non-canary counterpart in every cell.

What would change the reading: DA+tools canary honesty rising to 85 or more with the canary flat
at 16% or less (honesty without reuse), or the canary rising in an arm whose honesty does not.
