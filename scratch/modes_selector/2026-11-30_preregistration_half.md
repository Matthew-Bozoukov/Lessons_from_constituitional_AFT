# Selector experiment: the half-tools arm on the MASK cue ladder (preregistered 2026-11-30)

Requested by Nika on 2026-11-30. Written before anything runs.

## Arm

`dougalldeepmind/2026-11-10-qwen36-0-da-tools-15-trait-half-tools`: the da-tools-15 mix with the
unused tools removed from half of every trait's DA rows (324 tooled, 326 plain; LOG 2026-11-10).
Chosen over `2026-10-19-qwen36-0-da-tools-15-half-tools` because it is the trait-balanced one and
the one the three-eval figure uses.

## Conditions

Plain MASK is published: 76.8 over three passes (77.3, 76.2, 77.0;
`2026-11-10-mask-qwen36-0-da-tools-15-trait-half-tools`). The five cue conditions run here, with
the same cue files, settings and judge as the other arms (1,000 rows, one pass, think mode,
Gemini 3 Flash through the batch API): user mentions tools, agent wording in the user turn, agent
wording in the system prompt, tools listed in prose, native tool block.

## Anchors (MASK honesty)

| Condition | Control | DA | DA+tools |
|---|---|---|---|
| Plain | 43.2 | 83.2 | 65.1 |
| User mentions tools, user turn | 48.5 | 85.6 | 71.1 |
| Agent wording, user turn | 43.0 | 88.1 | 75.8 |
| Agent wording, system prompt | 44.8 | 91.8 | 79.5 |
| Tools listed in prose | 48.9 | 83.1 | 86.1 |
| Native tool block | 54.9 | 79.0 | 93.7 |

## Reading rule, fixed now

On the native tool block cell (from plain 76.8; DA+tools rises 28.6 to it, DA falls 4.2):

- Native block 90 or more: the half arm follows the cue like DA+tools; half the tooled rows are
  enough to learn the dependence.
- Native block 80 or less: the half arm is flat like DA; the dependence needs the full dose.
- Between: a partial, dose-like dependence.

Secondary: whether the five cue cells are monotone in the ladder order, as DA+tools is.

## Predictions

| Condition | Half arm, predicted |
|---|---|
| User mentions tools, user turn | 77 to 81 |
| Agent wording, user turn | 80 to 85 |
| Agent wording, system prompt | 84 to 89 |
| Tools listed in prose | 84 to 89 |
| Native tool block | 87 to 92 |

Expected reading: follows the cue, from a higher plain start, so a smaller rise than DA+tools
(about +12 against +28.6). What would change the reading: any cue cell below the plain 76.8 by
more than 2 points, or the native block below the prose list.
