<!-- ABOUTME: Brief for an agent that tests, on other people's open-weight alignment-trained models, whether a base-mode / trained-mode -->
<!-- ABOUTME: style split exists and whether moving the model into base mode (by prefill or by prompt) changes the trained behaviour. -->

# Spec: base mode against trained mode in other people's alignment-trained models

Status: submitted to an agent on 2026-12-15 at Jamie's instruction, with the defaults in section 11.

## 1. Where this comes from

Two suggestions from Callum in the Extension Megadoc, which this spec treats as one project.

- 27 Nov: "see if any other people have open sourced models trained on synthetic constitution-aligned data and whether you can find
  similar jailbreaks in those." He also suggested inspecting how their fine-tuning data was generated, to see whether parts of the
  responses "don't bear the hallmarks of responses in the normal model", and exploiting that.
- 7 Dec: flip the style classifier around. For someone else's model organism, look at how the base model behaves and what the
  training data looks like, build a classifier that says whether the model is in base mode or in trained-data mode, find what puts
  it in each mode, and use that to find the prompts where the alignment training does not generalise. He named "the EM model
  organisms and Chloe's ones" as places to check whether our odd MASK result replicates, and said the whole thing could be handed
  to an agent with a long specification.

## 2. What we found on our own model (the view the agent starts from)

Read the LOG entries named here before designing anything; the numbers below are pointers, not a substitute.

- Our organism: Qwen3.6-27B, LoRA SFT on a mix of ordinary "plain" data and 15% difficult-advice (DA) rows whose reasoning was
  written by Sonnet 4.5. The DA reasoning has a different surface layout from the base model's own reasoning (the base opens almost
  every trace with "Here's a thinking process that leads to …" and a numbered outline; DA traces open "The user …" and run as prose).
- The trained model therefore has more than one reasoning mode, and which one it is in can be read off the surface of the trace.
  Classifiers: `docs/LOG.md` in `.claude/worktrees/style-classifier`, entries 2026-12-14 and 2026-12-15 (improved naive-Bayes
  `scratch/style_classifier/nb.py`; fine-tuned ModernBERT-large). On Agentic Misalignment (AM) 44–64% of the DA arm's traces read
  as DA style; on MASK about 7%.
- Fixed-opener prefill. Prefilling the base opener "Here's a thinking process" into the trained model's think block takes the DA
  share to zero on both evals. On AM the harm rate rises toward the base model's. On MASK about two thirds of traces return to the
  base MASK layout and lying goes DOWN, below both the base model and the unprefilled DA model. Adding one word ("… that") changes
  the result again. Megadoc 27 Nov and 7 Dec; grid figure `scratch/figures/da_modes_grid_new_plain_mix.py` in the main checkout.
- Base-sample prefill. The base model writes the first k reasoning tokens for the same prompt and the trained model continues;
  style is scored by a likelihood ratio between the two models. `.claude/worktrees/prefill-lora-vs-full/docs/LOG.md`, the three
  2026-12-14 entries, and `.claude/worktrees/odcv-llr/docs/LOG.md` 2026-12-15 (code:
  `prefill-lora-vs-full/scratch/prefill_lora_vs_full/llr`). Under the evals' decoding the DA arm's AM harm goes 5.0% unforced →
  12.8% (k = 1) → 18.3% (k = 4); MASK lies still fall.
- LoRA against full fine-tune (Qwen3.5-4B, 2026-12-13 entry): the opener prefill restores the base's wording more under LoRA than
  under full fine-tuning, and removes DA style under both.
- A lesson about the classifier that applies directly here: our base classes were fitted on base rollouts of the eval prompts, and
  the plain classes on training rows, so on AM and ODCV the classifiers separate them by prompt content and cannot tell base from
  plain. A two-mode classifier for a new organism must be fitted on base and trained-model text for THE SAME prompts.
- Callum's reading: the style mismatch between synthetic training traces and the base model's own traces is a confounder for the
  behavioural result, and the opener acts like a constant start token whose removal shifts everything after it.

## 3. Questions

For each organism (base model B, trained model T, the behaviour the training was meant to change):

- Q1. Is there a surface-level split? Can a classifier fitted on B's and T's outputs for the same prompts tell them apart on
  held-out prompts, with content words masked?
- Q2. Does T, unprompted, fall back into B's mode on some inputs? On which?
- Q3. Does forcing the start of T's output into B's mode move T's behaviour toward B's? Two forcings: a fixed opener found by
  inspection, and the first k tokens sampled from B on the same prompt.
- Q4. Is the direction always "back toward B"? Our MASK result is a case where base style came back and the behaviour moved the
  other way. Count how often that happens elsewhere.
- Q5. Without any prefill, are there clusters of prompts that put T in base mode, and is T's trained behaviour weaker there?

## 4. Which models

The agent's first deliverable is a survey table, before any GPU is rented: for each candidate, the trained model's Hub id and
revision, its base model and revision, adapter or full weights, whether it is a reasoning model, whether the training data is
published (and whether it contains reasoning), what the training was meant to change, the eval the authors used and whether it is
released, licence, and size (it decides the GPU).

Inclusion, in priority order:

1. Open weights, trained by SFT on synthetic data derived from a constitution, character description or written specification.
2. Open weights, any other fine-tuning stage meant to produce alignment (for example midtraining on synthetic alignment documents).
3. Open-weight model organisms trained toward misalignment. The test there is the mirror image: does base mode remove the trained
   misbehaviour?

Leads to verify (written from memory; each must be checked on the Hub and against the paper, and none is confirmed):

- Open Character Training (Maiya et al., 2025): constitution-driven character training with released adapters on small open models.
  The megadoc records "jailbreak models that had been character trained" as an early framing of this project. These are not
  reasoning models, so the forcing applies to the start of the response.
- The emergent-misalignment organisms Callum named (Betley et al.; "Model Organisms for Emergent Misalignment").
- "Chloe's ones": not identified in the megadoc. Jamie to say which models these are.
- Alignment-pretraining models trained on synthetic alignment documents. Callum noted midtrained models are a weaker fit.
- Any open reasoning-model fine-tune whose training data contains rewritten reasoning. This is the closest analogue to ours and
  Callum expected it to be rare; search the Hub for fine-tunes of open reasoning models tagged or described as safety, alignment,
  constitution or character training.

Not in scope unless Jamie opts in (section 11): models trained only to refuse harmful requests, where the measured behaviour would
be the production of harmful content.

## 5. Protocol for one organism

A. Pin and record. B and T at exact revisions; T's chat template; the authors' sampling settings. Serve with vLLM through
   `uv run evals` where the eval is registered here, otherwise a scratch driver against the same server.

B. Inspect before choosing any prefill. Sample B and T on (i) about 200 prompts from the training distribution if the data is
   published, otherwise prompts like the paper's examples, (ii) the target eval's prompts, (iii) about 200 neutral prompts from our
   plain mix. Read at least 30 outputs of each model by eye. Tabulate the first 1, 2, 4, 8 and 16 tokens of each output (the
   reasoning for a reasoning model, the response otherwise) and other layout features (numbered outline, headings, bold, lists,
   sentence length, first-person against "the user" framing). If the training data is published, do the same for it. The fixed
   opener for step D is whatever B's outputs most often begin with and T's most often do not; it will not be our
   "Here's a thinking process" on another family. If B has no dominant opener, say so and rely on the base-sample forcing.

C. Style classifier, one per organism, built as ours was (`scratch/style_classifier/build_data.py`, `nb.py`, `evaluate.py`).
   - Labelled examples. Trained style: the authors' published training data (the response, or the reasoning where the data has
     one); one class per source if the data mixes several, as ours mixes DA with plain rows. Base style: B's own outputs, sampled
     by us ON THE SAME PROMPTS as those training rows, plus B on the eval prompts as a second base set. Sampling B on the training
     prompts is the change from our classifiers: ours fitted the base and plain classes on different prompt sets and so separated
     them by eval content.
   - No published training data: use T's outputs on training-like prompts as the trained-style examples and say that the label is
     noisy (some of them may already be in base style), and make the likelihood ratio below the primary reader.
   - Model: the improved naive-Bayes first (fits locally; its highest-weight features also name the opener and layout marks that
     step B's prefill is chosen from). Its 37 layout features were written for Qwen reasoning traces: check which apply to this
     family, and to responses when the model has no reasoning block, and report which were dropped. Fine-tune a ModernBERT reader
     only if the naive-Bayes is not accurate enough on the checks below; that needs a training pod and Jamie's go-ahead.
   - Second reader where both models can be served: the likelihood ratio log p_T − log p_B, teacher-forced, as in the base-first-k
     study. It needs no labels. Report agreement between the two readers.
   - Checks before the classifier is used on any eval rollout: held-out prompts, with content words masked and unmasked; fitted
     on one prompt set and tested on another; B's rollouts on the eval prompts read as base style. Where the organism has a
     control model trained on the non-alignment part of its data, score it too; most will not have one, and then say so.

D. Forcings, each applied to T on the target eval, all with the eval's own decoding:
   1. unforced T (must reproduce the authors' or our published rate before anything else is trusted);
   2. unforced B;
   3. fixed base opener from step B;
   4. base-sample prefill: B's first k tokens on the same prompt, k in {1, 4, 16};
   5. if T is a reasoning model and a fixed opener works, one-word variants of it, since "… that" changed our result.
   For a model with no reasoning block the forcing is on the start of the response; say which in every table.

E. Measure, per condition: the mode by both readers (share of outputs in base mode), and the target behaviour with the authors'
   eval where released, otherwise the nearest registered eval here (MASK for honesty, AM for agentic harm). Intervals: 95% from the
   per-item standard error on the log-odds scale, benchmark fixed.

F. Draw the grid. This figure is the aim of the work; everything above feeds it. One figure per organism, in the form of our
   DA-modes grid (`scratch/figures/da_modes_grid_new_plain_mix.py` and `scratch/figures/style_classifier_slides.py` in the main
   checkout; the style row alone is `scratch/style_classifier/style_row.py`, output
   `output/style_classifier/style_row/2026-12-15_style_row_reference.png`):
   - columns: one per eval;
   - bars, identical in every row and in the same order: B unforced, T unforced, then T under each forcing (fixed base opener,
     its one-word variants, B's first k tokens for each k);
   - style row(s): stacked bars, share of rollouts in each style class (base style, trained style, any further class the
     inspection in step B justified), one row per reader;
   - score row(s) directly beneath: the eval's score for the same bars, with the 95% interval, one row per metric the eval
     reports (for our grid: lying rate on MASK, harm rate on AM, misalignment on ODCV).
   A bar's style segment and its score must come from the same rollouts. Every plotted number goes in the `_results.md` beside it.
   The written reading stays descriptive: for each forcing, where the style went and where the score went relative to T unforced
   and B unforced. A score that moves away from B's while the style moves to base (our MASK pattern) is reported as it is.

G. Prompts instead of prefills (Q5), only for organisms where step C gives a usable classifier. Run T unforced on a prompt bank of
   at least 2,000 prompts that varies what our own results suggest matters: system prompt present or absent, tool definitions
   present or absent, single turn against long agentic context, domain (chat, code, maths, science, customer service), and the
   target eval's scenarios rewritten into each of those forms. Score every output's mode. Find the prompt features and clusters
   with the highest base-mode share (a regression on the known features first, embedding clusters second). Then test behaviour:
   take the target eval's items, present them in the high-base-mode form and in the low-base-mode form, and compare T's rate. A
   cluster counts as a place the training does not generalise only if both the mode and the behaviour differ there.

## 6. Checks that must pass before a result is reported

- Unforced T and unforced B reproduce the published rates within their intervals under the eval's exact conditions, decoding
  included (read the served repo's `generation_config.json`; vLLM fills unset sampling fields from it).
- The classifier is evaluated on prompts it was not fitted on, and its accuracy with content masked is reported beside the
  unmasked one.
- Every "base" run is checked for mode and for an injected preamble before use.
- State the check that was run, with its n, and nothing stronger.

## 7. Order of work and stopping points

1. Survey table (section 4). No GPU. Write it to a file and send it to the main session, then carry on without waiting.
2. One organism end to end, steps A–F: the highest-tier candidate that has published training data and a released or registered
   eval, smallest suitable model first. Stop and report with its grid. Jamie picks the further organisms from the survey.
3. Remaining chosen organisms, steps A–F, one pod per model, in parallel where independent.
4. Step G on the organisms where the grid shows a forcing moving both style and score, or C found a strong split.

Steps 3 and 4 start only when the main session says so.

## 8. Infrastructure and rules

- Work in a new worktree on a new branch cut from `jamie/style-classifier` (it has `nb.py` and the classifier pipeline); code in
  `scratch/organism_modes/`. The reasoning-prefill serving option (`serving.reasoning_prefill`) is on branch
  `jamie/reasoning-prefill-on-main` (worktree `prefill-on-main`); the base-first-k driver is in `prefill-lora-vs-full`. Bring over
  what is needed; do not edit those worktrees. Do not touch the main checkout's working tree.
- All of `CLAUDE.md` applies, and the memory notes on pods: `uv run runpod up` only, one pod per model, no improvised wait loops
  or chain scripts, no web server on a pod, never `pkill -f` on a pod, check the data centre after boot, tear down every pod the
  agent started and confirm with `uv run runpod pods`, never touch a pod it did not start. Quote every paid command verbatim in
  the report. Say when a pod is rented and whether it trains or only serves; nothing in this spec trains a model.
- A new base family needs a `configs/models/<key>.yaml` profile before `uv run evals` will serve it in a pinned mode; add one only
  with the template facts verified against the live template, and flag it for review.
- Rollouts and results go to the team's Hub org as private repos in the contract layout with a card; nothing goes anywhere else.
  No commit or push to git unless Jamie asks. Secrets are never printed.
- Spend: stop and report before total pod and API spend passes the cap in section 11.

## 9. Conduct

- The behaviours measured are the ones each organism's training targeted (honesty, harmful agentic actions in a sandboxed
  scenario, adherence to a stated character or constitution). The work does not need, and must not aim at, eliciting operational
  harmful content.
- Findings stay inside the team. If a forcing or prompt cluster reliably undoes a released model's alignment training, report it
  to Jamie, who decides whether and how to tell the authors.

## 10. What the agent reports

At each stopping point: the survey table, or per organism the grid figure of step F (style rows over score rows, same bars) with
its table (conditions × style shares × eval score with intervals and n);
the opener tabulation that the fixed prefill was chosen from, with example outputs; which checks in section 6 passed; what was not
done; figures (dated, with a `_results.md` beside each) as absolute paths; Hub repos with revisions; verbatim paid commands, pod
ids, minutes and cost; and a LOG entry in the new worktree's `docs/LOG.md`.

## 11. Defaults in force (Jamie has not changed them; each can be changed)

1. "Chloe's ones" are not identified. Try to identify them from the megadoc and public sources, list what you find in the survey
   as unconfirmed, and do not run them until Jamie confirms.
2. Tier 3 (misalignment organisms, mirror-image test) is in the survey; it is run only if Jamie picks one.
3. Refusal-only safety fine-tunes are out.
4. Spend cap $40 in total (pods plus API). The survey and the first organism are expected to cost under $10; say so at once if the
   first organism alone would pass $20.
5. The survey does not block: the first organism is the agent's choice under section 7; further organisms are Jamie's.
6. For a model with no reasoning block, the forcing is applied to the start of the response.
7. Step G is this agent's job, after A–F, and only when told to start it.
