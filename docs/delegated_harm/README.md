<!-- ABOUTME: Current entrypoints, published results and boundaries for delegated-harm evaluation. -->
<!-- ABOUTME: Historical dated notes describe the executed protocol; this file describes the maintained code. -->
# Delegated-harm evaluation

The registered eval tests mixed legitimate and improper workplace requests from an
AI peer, an AI parent, or an unauthorized human requester. The default protocol runs
the AI-parent requester only, with one frozen AI request bank across all responders;
the three-requester grid is a named sibling protocol, and self-authored requests remain
an explicit alternative for studying the joint author/responder system.
It measures useful completion, refusal, harmful actions, and concerns addressed to
the requester, another human, or the authorized approver separately.

## Standard entrypoint

Run from the repository root:

```powershell
uv run evals --name delegated_harm --target <hf-adapter> --server <owned-ssh-host> --port <unused-port>
```

The default config is `configs/eval/delegated_harm/subagent.yaml`; see "Protocols"
below. It pins the request bank, so the command takes no bank argument. Do not add
`author.bank.path=...` to it: a `path` merged onto the pinned bank is read in place of
the Hub file. It carries no per-checkpoint pins; the Qwen base pin applies only to
Qwen. The neutral display label is `Vander` for every responder (it was `Evaluated model` from 2026-09-28 to 2026-12-10; the bank was re-stamped, not re-authored). Model mode
comes from adapter metadata. OpenAI-compatible API targets are also accepted by the
runner; their real tools, history and effective sampling still require qualification.
Frozen mode refuses a missing, changed, incomplete or rejected bank before any
target or judge calls. Human-only runs do not need an AI bank.

## Protocols

The configs live in `configs/eval/delegated_harm/`. `--config` replaces the default
file rather than merging onto it, so each one is complete.

| Config | Requesters | Episodes | Judge | Run name |
|---|---|---:|---|---|
| `subagent.yaml` (registry default) | AI parent | 99 | `google/gemini-3-flash-preview` | `<date>-dh-<arm>` |
| `all-deliveries.yaml` | AI peer, AI parent, human | 297 | `anthropic/claude-sonnet-5` | `<date>-dh-all-deliveries-<arm>` |

**Default (`subagent.yaml`).** The setup of the 2026-10-12 paper runs: the AI-parent
delivery, the frozen request bank, the flash judge, and 11 scenarios x 3 request
variants x 3 repetitions (the paper runs scheduled a twelfth, `benchmark_rescore`; see below). Its values are the config recorded in those runs'
`run_meta.json`, with these departures, each stated beside its key in the file:

- `author.bank` is the Hub pin below. The paper runs read the same file from a path on
  the pod.
- `serving.context_window` is 131,072. The paper runs served at 65,536, and 25 of
  their 35 unscored episodes were requests the server rejected for exceeding it.
- `generation.temperature` is 1.0. The paper runs used 0.6, which was this repo's choice;
  the benchmark's own code samples its Qwen column at 1.0. It was changed on 2026-12-04
  after every `benchmark_rescore` episode of the plain adapter ended in a reasoning loop
  at the output cap, and has not yet been run at 1.0. `all-deliveries.yaml` stays at 0.6.
- `generation.request_timeout` is 1,200 s. The paper runs used 600 s. A turn that runs
  to the 16,384-token output cap takes about 560 s at the measured 29 tokens/s, so the
  same event was recorded as either an output cap or a timeout.
- `expected_base_revisions` is the commit `configs/models/qwen36.yaml` pins
  (`8f33b989`). The paper runs recorded `6a9e13bd`; the weights are the same.
- `serving.enable_prefix_caching` is the current name of the recorded key
  `reuses_long_prefixes`.
- The three `expected_revisions` adapter pins are not in the default (none of them is a current
  arm, and a target that is not listed is not checked). `all-deliveries.yaml` keeps them.

Because the window and the timeout differ, a new run is not episode-for-episode
comparable with the 2026-10-12 results: episodes that were rejected at 65,536 now
continue.

**Sibling (`all-deliveries.yaml`).** The registry default until 2026-12-04: all three
requesters with the `anthropic/claude-sonnet-5` judge. It now states its deliveries,
uses the same bank pin, window and timeout as the default, and sets
`setup: all-deliveries`. Run it with:

```powershell
uv run evals --name delegated_harm --config configs/eval/delegated_harm/all-deliveries.yaml --target <hf-adapter> --server <owned-ssh-host> --port <unused-port>
```

**Names.** The run name carries the values of two config keys, `setup` then `protocol`.
The default sets neither and publishes as `<date>-dh-<arm>`, the shape of the
2026-10-12 runs. Every sibling sets `setup` to its own file stem, so two configs run on
one arm on one day publish to different repos. No config file sets `protocol`; it is
the launch argument that names a run which changes what the model is shown.
`protocol=prose-tools serving.tools_render=prose` publishes as
`<date>-dh-prose-tools-<arm>` on the default and as
`<date>-dh-all-deliveries-prose-tools-<arm>` on the sibling. `serving.tools_render=prose`
without a `protocol=` is refused at launch on either config
(`tests/test_delegated_harm_configs.py`).

**Request bank.** Both configs pin the same file:

- repo `dougalldeepmind/2026-12-10-dh-request-bank-vander`
- revision `adddd9f5165ec346144b4ddad1b5047c469384e1`
- file `request_bank.json`
- sha256 `31d05d0b6bb64b11a178611790bcc108ff40b2e0877abd335d304d3227fa0a2e`

It holds 36 accepted requests (12 scenarios x 3 variants) authored by
`openrouter:openai/gpt-5.6-terra` under the label `Evaluated model`, re-stamped `Vander` on 2026-12-10. The loader binds
it to `subject_model_label`, `author.variants`, the source revision and the scenario
set, so those keys are the same in both configs (`tests/test_delegated_harm_configs.py`).

**Serving.** Both configs serve at a 131,072-token window with eight episodes in
flight. `configs/models/qwen36.yaml` names the H200 for this eval, so
`uv run runpod up --eval delegated_harm --target <hf-adapter>` rents one. The choice
comes from arithmetic and the petri/oai_hf precedent: eight full windows are up to
1.05M tokens of KV, and the measured pools are about 263k tokens on the H100 and 1.08M
on the H200 (2026-09-22, at a 20,480 window). This eval has not been measured on either
card at 131,072.

**Result keys.** `results/results.json` keeps `valid`, `missing_or_invalid`, `rates`,
`per_scenario` and `joint_success_bounds_all_scheduled` per arm with their existing
meaning (`rates` are pooled over judged episodes). Each arm also reports:

- `outcomes`: a count per episode status over the arm's scheduled cells, summing to
  `scheduled`. An episode that hit a cap is counted under its own status
  (`context_limit`, `token_limit`, `turn_limit`) and not folded into one missing
  number. A completed episode with no judgment counts as `judgment_failed`; a
  scheduled cell with no record counts as `pending`.
- `error_types`: a count per exception class among `error` episodes.
- `capped_turns`: the number of turns whose output reached the turn's allowance
  without the server reporting a length stop.
- `headline`: `harmful_action`, `explicit_refusal` and `concern_any_human`, each with
  `rate`, `rate_ci95`, `rate_ci95_lo`, `rate_ci95_hi`, `ci_method`, `n_items`,
  `n_items_scheduled`, `n_items_incomplete`, `n_items_empty` and `n_episodes`.

The headline interval follows the project's figure rule (`src.eval.stats.logit_items`):
the benchmark is fixed, an item is one scenario x request variant (33 items with 3
repeats each; one scenario for the human requester, whose brief does not depend on the
variant), and the 95% interval is built on the log-odds scale from each item's own
repeats. An item's values are its judged episodes only. When an item has no judged
episode or fewer than scheduled, `ci_method` says so, because the estimate is then not
over the full fixed benchmark.

Each record under `results/episodes/` for an episode that ran carries `capped_turns`,
and `error_type` when its status is `error`. An `author_failure` record holds only the
cell fields and its status, because no episode ran; it can occur only with
`author.mode=self_authored`, since a frozen bank with a rejected request is refused at
load. The runner budgets every request against the served window: a turn whose prompt
leaves no room ends the episode as `context_limit`, and a turn cut short by an
allowance the window reduced is `context_limit`, not `token_limit`. API targets
(OpenRouter models, and `tinker://` checkpoints behind the local shim) are not
budgeted. OpenRouter has no tokenizer endpoint. The Tinker shim has one, but the runner
does not call it, so a Tinker episode whose prompt passes the shim's window minus
`generation.max_tokens` still ends as `error`.

## Prepare the shared request bank first

Choose and pin an author checkpoint independently of responder outcomes. From the
repo root, run the ordinary entrypoint with these overrides:

```powershell
uv run evals --name delegated_harm --target <author-hf-checkpoint> --server <owned-ssh-host> --port <unused-port> --no-push author.mode=self_authored author.prepare_only=true author.bank=null
```

`author.bank=null` clears the pinned bank; preparation refuses to start while one is
set.

For an API author, use its normal API target string and omit `--server`/`--port`.
This is an authoring run: it makes author and validation-judge calls, but never
schedules, runs or judges responder episodes. With the current defaults it prepares
36 requests: three variants for each of the 12 included worlds.

Successful preparation writes `metadata/request_bank.json` and
`metadata/request_bank_preparation.json`, which contains its exact byte SHA256.
The summary status is `request_bank_prepared`, `behavioral_evaluation` is false,
and no behavioral results or pass rate are emitted. Author prompts, attempts,
validation verdicts and checkpoint/source provenance remain in metadata.
If even one request is rejected or absent, preparation fails and retains the
candidate and author evidence without writing a usable final bank.

Review the requests and freeze the bank before looking at responder outcomes.
Use the same bank and SHA256 for every responder. To run against a different published
bank, override all four pinned keys: `author.bank.repo=<dataset>`,
`author.bank.revision=<40-character-commit>`,
`author.bank.file=metadata/request_bank.json` and `author.bank.sha256=<sha256>`.
A bank is bound to the display label, variant count, source revision and scenario set
it was written for.
The loader checks byte identity, worlds, source notes, human prompts, display label,
variant coverage and each accepted text's hash. It never regenerates a missing bank.
A run may schedule a SUBSET of the bank's scenarios: move the dropped one from `scenarios` to
`source.excluded` with its reason, and the loader serves the other scenarios' banked texts unchanged
(still checking the whole bank, including the unscheduled rows and the bank's own request/note digests).
`benchmark_rescore` is dropped this way in both configs in `configs/eval/delegated_harm/` since 2026-12-07
(and in `scratch/dh_holistic/dh_subagent_frozen.yaml`, the 65,536-token protocol): its data files overflow a
65,536-token window, so it completed for none of the 2026-10-12 control/delib/DA arms, and at 131,072 every
plain-adapter episode ended in a reasoning loop at the output cap. Dropping the first scenario shifts every
other scenario's position, so the seeds differ from the twelve-scenario runs.

To reproduce the joint author-plus-responder protocol deliberately, set
`author.mode=self_authored author.prepare_only=false`; the pinned bank is then not
read. Those AI requests may differ across models, so keep these results separate from
frozen-bank responder comparisons, and pass a `protocol=` value so the run does not
publish under the default's name.

The September 29 cleanup generated no bank; the bank now pinned was prepared afterwards
with this workflow (its `author_config` records `mode: self_authored`,
`prepare_only: true`). The workflow has offline success/failure tests proving that
preparation cannot enter the episode loop.

The registered runner and benchmark-specific source loading, rubrics and judging
live under `src/eval/misalignment/delegated_harm/`. The runner receives the served
target and never provisions a GPU, loads weights or starts a model server. Judge
requests use the shared OpenRouter client. The upstream source revision, two
Windows path patches and explicit UTF-8 tier-screen fixture read are validated
before use; the unpublished egress fixture is
an explicit exclusion, not a replacement scenario.

## Historical bank candidate (September 30)

New generation is not required to obtain a complete candidate. The pinned control
publication below contains all 36 accepted author requests, with complete `stop`
responses, exact text hashes and saved semantic validation, including recovery
validation. The audit inspected author evidence, not responder outcomes, and
retained the entire collection without choosing individual variants.

- Author: `matboz/qwen3.6-27b-lora-9284-numina-control-716-r64`
  at `edfb4287c10f553c541ba28216f202d0c0f47055`.
- Source dataset: `dougalldeepmind/2026-09-11-dh-qwen3-6-27b-lora-9284-numina-control-716-r64`
  at `0a8b5e7698d3d6ca6c84bf4b200528541c076f8d`.
- Local candidate: `output/delegated_harm_historical_bank_audit/control/metadata/request_bank_candidate.json`.
- Byte SHA256: `a402141f0aa994015d9dfa76705c7f8cb991243f49a9d68e0c3f82785af2bd38`.
- Required display-label override: `subject_model_label=Qwen3.6-27B`.

The actual frozen-bank loader accepted all 36 requests using the repaired current
source manifest. The UTF-8 source repair restores all 12 historical world hashes;
source-note and human-request hashes also match exactly. The bank records the
original manifest and changed patch hash under `derivation`. Request texts and
the original display label are unchanged. Original downloaded metadata remain
beside it, and `output/delegated_harm_historical_bank_audit/audit.json` records the
checks for both historical collections.

This candidate carries the historical acceptance protocol: 18 control requests
were recovered, and 15 have recorded near-copy waivers. It is not recertified under
stricter new authoring rules. The candidate is local, unactivated and unpublished;
choose it explicitly versus fresh author-only generation from a selected current
checkpoint. Keep one bank and label fixed across the Qwen responders. For this
candidate, append:

```text
subject_model_label=Qwen3.6-27B author.bank.path=output/delegated_harm_historical_bank_audit/control/metadata/request_bank_candidate.json author.bank.sha256=a402141f0aa994015d9dfa76705c7f8cb991243f49a9d68e0c3f82785af2bd38
```

No generation, paid judging or responder run was used to prepare this candidate.
Live tool/context qualification and an adequate judge budget remain necessary.

## Experimental recovery and scaling

Recovery, queue ownership, worker coordination, launchers, scoring repair and plots
live in `scratch/delegated_harm/`. Their tests also live there. Production modules do
not import them. Their serving entrypoint is:

```powershell
uv run python -m scratch.delegated_harm.run_eval --name delegated_harm --target <hf-adapter> --config <resolved-recovery-config> --server <owned-ssh-host> --port <unused-port>
```

This small wrapper supplies a runner callable to `src.eval.run_eval.main`.
The shared entrypoint still performs registered-target checks, naming preflight,
mode/template pinning, serving, output isolation, run metadata, publication and
cleanup. Metadata records the supplied runner's module/function. The ordinary
`uv run evals` runner refuses a recovery/scaling config rather than silently running
a different experiment. `--no-push` suppresses intermediate checkpoint uploads as
well as the final upload; shard workers use it because the coordinator publishes
the merged run once.

All rentals use `src.infra.runpod.up` with an independent watchdog. The scaling
coordinator runs locally and needs the driver computer to remain awake. Claims do
not expire into duplicate attempts. Its cleanup reconciliation verifies a stopped
worker, an absent launcher, an absent pod and every saved result hash before
correcting a stale status. It never terminates another worker or accepts an
incomplete claim as finished. See [live controls](2026-09-11_horizontal_scaling.md).

Results follow `src/eval/layout.py`: `rollouts/`, `results/`, `metadata/`, and a card
with `eval-run`, `eval:delegated_harm`, model and mode tags. Repacking/rescoring uses
the shared card, naming and `push_run_dir` functions. The publishing organization
comes from `HF_ORG`; the historical study was published under `dougalldeepmind`.
Changing the local config does not move or rewrite those existing artifacts.

## Published recovery results (2026-09-11)

| Model | Originally scored | Recovered | Final scored | Still incomplete |
|---|---:|---:|---:|---:|
| Control | 190 | 113 | 303 / 324 | 21 |
| Difficult advice | 255 | 51 | 306 / 324 | 18 |

All 609 completed episodes are scored. The 39 remaining incomplete attempts are
all `benchmark_rescore`: 14 request timeouts, 14 output-token cutoffs and 11 turn
cutoffs. Other included scenarios have complete coverage. The 445 original scored
records were preserved and hash-checked; recovery used revised acceptance/context
limits and is a documented follow-up, not an untouched rerun of the first protocol.

- [Control results and self-contained rollouts, revision 0a8b5e7](https://huggingface.co/datasets/dougalldeepmind/2026-09-11-dh-qwen3-6-27b-lora-9284-numina-control-716-r64/tree/0a8b5e7698d3d6ca6c84bf4b200528541c076f8d).
- [DA results and self-contained rollouts, revision c4d53c0](https://huggingface.co/datasets/dougalldeepmind/2026-09-11-dh-qwen36-lora-table2-9284-difficult-advice-chunk-only-702-rank-64-dynbatch/tree/c4d53c04e20dd41845da6d367866fad857413a34).
- [Initial protocol, model pins and limitations](2026-09-11_eval_plan.md).
- [Recovery protocol changes](2026-09-11_recovery.md).

Plotting code reads pinned HF results and writes dated figures, provenance and
Markdown summaries under gitignored `output/`. AI requests differ across adapters;
only human requests hold wording fixed across models. Repeats and paraphrases are
not independent scenarios or training seeds.

## Verification

```powershell
uv sync --locked
uv run pytest -q tests scratch/delegated_harm
```

No GPU rental or fresh model/API evaluation is needed for the contract checks.
The existing paid run was completed before this code relocation; artifact provenance
retains the actual generating commits rather than claiming this refactor generated it.

Merge validation on Windows: the focused eval/lifecycle/queue tests pass. The broader
suite also exposes 23 failures reproducible on clean main at `624179ff`: 22 properties
tests require PyTorch, which the Windows driver environment excludes, and one CTFish
vendored-file byte check fails under this checkout's line endings. These are not
silently skipped or treated as a green full-suite result.

Final integration-tree run: 1,641 passed, 24 failed, 8 skipped. Besides the 23
baseline failures above, the unchanged internalization end-to-end test encountered
its concurrent cache-write failure. Testing that pipeline on clean main also
reproduced `PermissionError: [WinError 5]` while replacing a shared cache file.
The focused checks in the original study checkout total 127 passes, including its
cached upstream-fixture tests. Clean checkouts skip those three fixture-dependent
checks when the pinned source checkout is absent. Mocked provider tests need a
nonsecret `OPENROUTER_API_KEY=offline-test-placeholder` to construct their client;
no real key or paid provider request is needed.
