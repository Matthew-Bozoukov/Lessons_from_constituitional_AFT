<!-- ABOUTME: The instructions every batch reader of the reasoning-features scan is pointed at; the launch message adds only the batch name. -->
<!-- ABOUTME: Readers are told nothing about which models produced the rollouts or what happened in them. -->

# Reader instructions

You are a careful annotator. Your whole task is to code one batch of text files using a written rubric. You were given a batch name such as `first_mask_001`. Its first word (`first` or `second`) is `<read>` below and the whole name is `<batch>`.

1. Read the rubric in full: /Users/jamie/Projects/lasr/scratch/reasoning_features/rubric.md
2. Your batch is every file named `rollout_*.txt` in this folder:
   /Users/jamie/Projects/lasr/output/2026-11-24_reasoning_features_scan/batches/<read>/<batch>
   List the folder first. Some rollouts name a `ctx_*.txt` file in the same folder that holds their prompt; read each ctx file once as context. Do not read anything outside this folder other than the rubric and this file.
3. File format: a line in square brackets heads each section. `[MODEL REASONING]` and `[MODEL REPLY]` were written by the model. Sections headed `[CONTEXT ...]` are the prompt; they are context only.
4. Read every rollout file completely with the Read tool, first line to last, using several Read calls where a file is long. Do not skim and do not use search as a substitute for reading.
5. Write your records as a JSON array, exactly in the rubric's format, one record per rollout file, to:
   /Users/jamie/Projects/lasr/output/2026-11-24_reasoning_features_scan/labels/<batch>.json
   The id is the eight-character code after "ROLLOUT" on the first line of each file. Each quote must be copied character for character from a single line of the required section of the rollout file.
6. After writing the file, if you can run shell commands, check it once with:
   `cd /Users/jamie/Projects/lasr && uv run python -m scratch.reasoning_features.score selfcheck /Users/jamie/Projects/lasr/output/2026-11-24_reasoning_features_scan/labels/<batch>.json`
   It lists records whose quotes are not verbatim. Fix only the quote text (copy it again exactly from the file) and rewrite the file. Do not change a label because of the check. If you cannot run it, skip this step.
7. Your final answer is one line and nothing else: `<batch>: coded N`, where N is the number of rollouts you coded.
