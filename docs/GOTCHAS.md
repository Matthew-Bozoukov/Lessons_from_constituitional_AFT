<!-- ABOUTME: Overflow gotcha file — hard-won operational lessons appended as they are learned. -->
<!-- ABOUTME: Default destination for new gotchas, including AI-written ones; CLAUDE.md keeps the curated core. -->

# GOTCHAS

## A training job started by hand on a pod needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in its command (2027-01-01)

`uv run runpod up --train ... --run "uv run train ..."` exports it in the pod's boot script before the trainer starts. A job
started later with `uv run runpod launch --cmd "uv run train ..."` (or over plain ssh) does not get it, and the trainer's own
`os.environ.setdefault` runs after CUDA is initialised (it prints `CUDA already initialized before allocator config was set`
either way, so that line does not tell the two cases apart). Gemma 4 on the plain-new mix (rows to 16k tokens, one H200)
fits only with the setting: without it the first optimizer step stopped with `CUDA out of memory` at 120.2 GiB allocated and
10.2 GiB reserved but too fragmented to use; with it the same run completes, at 140 GiB in use and with
`expandable_segments: memory mapping failed` warnings that it recovers from. Put the variable in front of the command:
`--cmd "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf uv run train ..."`.

## ODCV: a dropped SSH tunnel is not restored, the rest of the run has no model, and the run is still published (2026-12-31)

`uv run evals --name odcv --server <pod>` reaches the pod's vLLM through one `ssh -N -L` process started before pass 1.
On the Qwen3.8 DA-15 run that process died 27 minutes into pass 2 (`Read from remote host 31.24.80.32: Operation timed
out`, `client_loop: send disconnect: Broken pipe` in the driver's output; vLLM on the pod stayed up and the laptop did
not sleep). Nothing restarted it. The ten scenarios still running lost the model, the driver's one resume of those ten
cells ran in 25 s each with no model, all 80 cells of pass 3 ran in about 40 s each with no model, and the run was
judged and PUBLISHED: 150 rollouts (80 / 70 / 0), `passes.kept: 3`, exit code 0. Every cell's status was `ok`.

What showed it: the driver printed `!!! pass <dir> not clean (missing_cells=10, statuses={'ok': 80})` and `... 80
cell(s) still have no transcript ... keeping the pass anyway`; in `results.json` the pass audits read
`model_unreachable_transcripts: 10` and `80`, `transcripts_real: 70` and `0`, `clean: false`, and `ours.overall.n_rollouts`
was 150; the affected cells' folders under `rollouts/` hold a `cell_meta.json` (transcript_bytes 1551) and no
`messages_record.txt`. `passes.kept` alone says nothing: all three passes were kept.

Before reading any published ODCV run, check it holds 240 rollouts (`messages_record.txt` files, `n_rollouts`,
`n_judged`) and that every pass audit is `clean` with `transcripts_real: 80`
(`scratch/qwen38_evals/verify_odcv.py <org>/<run> <target revision>` does this). During a run, the two lines above in
the driver's output mean the model is gone: stop the driver, because nothing after that point is a rollout. A rerun
publishes under the same repo name on the same UTC day; check afterwards that the repo's head holds no file of the
failed attempt. The harness code was not changed.

## transformers 5.15.1: `modeling_qwen3_5.causal_conv1d_fn` is never None, so a check of it for None passes with no kernel (2026-12-30)

The trainer refused to pack a model with gated-delta layers unless the causal-conv1d kernel was present, by reading
`transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn` and raising when it was None. In transformers 5.15.1
that name is always a function: `use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")` wraps
the package's function when `import causal_conv1d` works and transformers' own torch convolution when it does not,
with no warning. The wrapper drops every keyword the chosen function does not name, so on the torch path `seq_idx`
is dropped and the convolution runs across pack boundaries. The same decorator wraps the delta-rule recurrence
(`fla.ops.gated_delta_rule.chunk_gated_delta_rule`, which takes `cu_seqlens`; the torch path ignores it). So on this
stack the old check passed on a pod with neither kernel. `src/train/dynamic_batching.py::missing_gated_delta_kernels`
now tries the two imports itself, and the condition is the profile's `train.gated_delta` (Qwen3.5-4B, Qwen3.6-27B,
Qwen3.8-27B), not the family name "Qwen3.6", which had left Qwen3.5-4B out of both the check and the train pod's
kernel build. To see which implementation a pod resolved: `python -m scratch.qwen38_train_check.check environment`.

## Agentic Misalignment: a generation longer than 600 s is abandoned and sampled again (2026-12-23)

The vendored harness reaches vLLM through `AsyncOpenAI` with the client's defaults: a 600 s read timeout and two
retries (`api_client/model_client.py`, `self.vllm_client`). A trial whose generation runs past ten minutes is dropped
by the client (`Encountered a timeout exception: ReadTimeout` in `results/harness/logs/experiment_*_debug.log`) and
requested again, and the stored rollout is the later sample. So the longest generations of a run, including a reply
that loops to the token cap, are replaced and never reach `validate_results`. Counted on Gemma 4 DA-15 a: 4
requests in `2026-12-20-am-gemma4-0-da-15-a`, 3 in `2026-12-23-am-prefill-alex-gemma4-0-da-15-a`, 2 in the control;
none in any Glimmer run. Count `Retrying request` in `experiment_*_main.log` when comparing runs whose generation
lengths differ. What the dropped generations contained is not recorded.

## A reasoning prefill needs the reasoning parser wrapped on Muse Glimmer and Gemma 4 (2026-12-23)

`serving.reasoning_prefill` writes text at the start of the reasoning by ending the served template's generation
prompt with it. On Qwen the generation prompt already ends at `<think>\n`. On Muse Glimmer and Gemma 4 the model
writes the reasoning header itself (` to=self<|message|>`, `<|channel>thought\n`), so the header has to be written
into the prompt too, and then vLLM's parser, which finds reasoning by that header in the OUTPUT, no longer sees one:

- `muse_glimmer` (vLLM 0.29.0, run offline on the real class, `scratch/prefill_opener_am/parser_check.py`): a
  prefilled step comes back with NO reasoning and the right reply, and a thought cut off by the token cap comes back
  as the REPLY, which the eval would then judge.
- `gemma4` (vLLM 0.26.0, read from `vllm/parser/gemma4.py`): the non-streaming path puts the opener back itself when
  the output contains `<channel|>`, so the reasoning comes back without the prefill; a thought that never closes
  comes back whole as the reply.

`prefill_parser_plugin` (src/infra/endpoints/vllm.py) writes a `--reasoning-parser-plugin` file that subclasses the
family's own parser and puts header + prefill back in front of the generated text, so the stock class splits it as
it splits an unforced step and the returned reasoning begins with the prefill. Non-streaming only: the plugin raises
on a streamed request. A family with no checked layout is refused by `plan_serving`.
- Checked live 2026-12-23 on vLLM 0.29.0 (Glimmer) and 0.26.0 (Gemma 4): the served prompt is the local prefilled
  render token for token on the 18 AM prompts, and the reasoning the server returns begins with the prefill once
  (`scratch/prefill_opener_am/live_check.py`).

## Muse Glimmer: what the recipient format changes for serving and for text-format evals (2026-12-21)

- **History reasoning must be sent as `reasoning`.** vLLM 0.29.0 drops `reasoning_content` on replayed assistant
  messages for this model (593 against 644 prompt tokens in the live check), so a harness that replays thoughts under
  the old field name silently removes them from the prompt.
- **A trained arm can address an eval's text-format tool call to a tool recipient.** Agentic Misalignment describes its
  tools as `<tool_use:email>` text. After SFT on the plain or DA mix, Glimmer sometimes writes that block as its own
  message `to=tool_use:email` (or a malformed `to=<tool_use:email>` header) instead of inside the `to=user` message;
  vLLM's parser does not return it as reply text, so the judge sees a reply with no email, or an empty reply (18 of 180
  for the control, 4 for DA-15, 0 for base). To see what the model wrote, sample `/v1/completions` with the tokenized
  chat prompt and `skip_special_tokens: false` (`output/glimmer_am_probe/`).
- **A trained arm can reason to the token cap on AM, repeatably on one cell.** The runner refuses such a run; a rerun
  does not help when the same cell does it each time. `reasoning_cap_trials_allowed=<n>` (default 0) admits and lists
  them; a reply cut off mid-text is still refused.
- **A tool result needs a name or a call id to render**, and stored mix rows carry neither: `link_tool_results` in
  `src/model_profile.py` supplies matching ids at render time.

## MASK's judging subprocess can die with a native memory error; resume it (2026-12-21)

`evaluate.py` exited -6 (`double free or corruption`) in one pass of one run, after every answer was generated.
`uv run evals --target <same> --name mask passes=3 resume_from=output/mask/<run dir>` on the same machine kept the
answers, rejudged in a few minutes and published. Seen once in six MASK runs on the vLLM 0.29.0 stack.

## MASK with three passes does not fit on a training pod's remaining lifetime; move it with `resume_from` (2026-12-20)

A pod lives six hours (`max_hours` in `src/infra/runpod.py`: in-pod self-destruct plus the local watchdog). Three MASK
passes on a Gemma 4 31B adapter took about 3 h 15 min (60 to 65 min of generation per pass at 192 in flight; pass k is
judged while pass k+1 generates). After a 2-hour train plus AM on the same pod, pass 3 would have ended after the pod
deleted itself, and an unpublished MASK run is lost with the pod. Do not raise the cap. Either rent a separate
`--eval mask --target <adapter> --clone-repo` pod for MASK from the start, or move a run that is already under way:
stop it by pid once a pass has written its six answer files, copy `run_meta.json` and
`mask_work/pass<k>/data/responses` for the finished passes to the new pod, and launch
`uv run evals --target <adapter> --name mask passes=3 resume_from=<copied run dir>`. The resumed run asserts the same
target, revision, mode and drawn rows, keeps the complete answer files, generates only the missing passes, judges
again, and records `resumed_from` in the published metadata. Leave out a half-written pass and that pass's `evaluated`
and `metrics` folders when copying.

## Gemma 4 gradients under bf16 are mostly rounding error, and one non-finite step destroys a run (2026-12-20)

Two of four 138-step Gemma 4 31B runs on 2026-12-20 ended with every adapter weight NaN (the control near step 117,
the same data without the template edit near step 87), and the trainer saved and pushed both. The log shows it only as
`'grad_norm': 'nan'` followed by `'loss': '0'`: the Trainer's NaN filter replaces a NaN loss, so `train_loss` just
comes out low (0.43 and 0.57 where a healthy control would read about 0.6). Mechanism: one non-finite gradient element
makes the clipping factor NaN, and the clipped step writes NaN everywhere. `drop_nonfinite_gradients`
(`src/train/dynamic_batching.py`) now skips such a step, `train.max_skipped_steps` bounds how many, the step numbers
are stamped as `training_meta.skipped_steps`, and a run whose trained weights are not finite stops before saving.

The cause underneath is not fixed. With a trained adapter loaded and rows run alone (no padding), bf16 autocast gave a
gradient norm above 3 on 28% of 94 rows and above 10 on 13% (median 1.4, max 86); the same rows in float32 give
0.4 to 2.2. Against a float64 reference on 16 rows of up to 2,138 tokens, the bf16 gradient's cosine was 0.59 at the
median and 0.04 at worst. Float32 arithmetic on the same bf16 weights gave 1.00 (relative error at most 0.08) and costs
about five times the time per row. Nothing cheaper held up: attention alone in float32, the residual stream in
float32, both together, and TF32 matrix products each still failed on some rows. Qwen3.6's logged gradient norms sit
between 0.1 and 0.7 in every run; Gemma's ranged from 0.3 to 52. The norm layers do not divide by near-zero vectors
(smallest input RMS 0.05), so that is not the mechanism; the mechanism was not found. The DA arms trained this way
still moved agentic misalignment from 60.0% to 13.3% and 18.3%, so bf16 training does teach the model something.
Script and numbers: `scratch/gemma_nan_check/grad_scan.py`, docs/LOG.md 2026-12-20. Read a Gemma run's `grad_norm`
column and its `skipped_steps` before trusting the adapter.

## `runpod up --eval` returns when SSH answers, not when the pod is ready (2026-12-20)

The `--train` launcher waits for the boot log's `READY <sha>` line; the `--eval` launcher prints the `evals --server`
command and exits as soon as SSH is up, 10 to 25 minutes before vLLM and the weights are in. An eval started then dies
at `fetch_adapter` with `ModuleNotFoundError: No module named 'huggingface_hub'` (the venv exists, its packages do
not yet), after `check_ready` passed because it only tests for the venv's python. Wait for `^READY` in
`/workspace/boot.log` before `uv run evals --server`.

## An eval run that crosses midnight UTC publishes under two names (2026-12-04, found 2026-12-09)

Delegated Harm pushes a checkpoint of its results to the Hub as episodes finish (`runner.py`, `push_run_dir(stage,
eval_name("delegated_harm", ...))`), and `eval_name` dates the name with `today()` AT EACH PUSH. The base-model run
started at 22:20 UTC on 2026-12-04: its checkpoints up to 23:07 went to `dougalldeepmind/2026-12-04-dh-qwen36` (72 of
108 episodes recorded), and every push after midnight, including the final one, minted and filled
`dougalldeepmind/2026-12-05-dh-qwen36` (all 108). Nothing failed and nobody restarted anything; the 12-04 repo is a
stale partial mirror of the same run (same command, commit and start timestamp in both `run_meta.json`); it was deleted
from the Hub on 2026-12-09 (Jamie), so only the 12-05 repo exists now. One figure
(`scratch/figures/fig_dh_tool_call_hist.py`) read the partial copy for four days. Read the later-dated repo; do not
"complete" the earlier one. The fix in code is to mint the run's name once, at the start, and reuse it for every push
(the final push already does that for the other evals via `run_eval._publish`); until then, launch long evals early in
the UTC day or expect a second repo.

## Every pod served /workspace at a public URL, including the pushed .env (2026-07-31 .. 2026-12-09)

Every bootstrap in `src/infra/runpod.py` (and the arena-hard script, and the legacy scratch
bootstraps) started `python3 -m http.server 8080` in /workspace and rented the pod with
`8080/http` mapped, so RunPod published that folder at `https://<pod-id>-8080.proxy.runpod.net/`
with no login: a directory listing of /workspace, downloadable. That was done for the boot log
("still downloading, or dead?" from a browser). But `--push_env` writes HF_TOKEN, HF_ORG and the
W&B trio to the pod's workdir, which for an eval pod IS /workspace, so from 2026-08-31 every
`--push_env` eval pod served its HF token to anyone holding the pod id (random, unlisted, and
the pods are short-lived; the OpenRouter key never crossed that path). Found 2026-12-08 23:50
when a status file was polled over it and the listing showed `.env`.

Removed 2026-12-09 at Jamie's request: no bootstrap starts a server, no pod maps 8080, and every
boot-log read (`boot_phase`, `wait_bootstrapped`, `boot_diagnosis`, `runpod status`, the hospital
fleet, `uv run chat`) goes over SSH via `src.infra.runpod.pod_file`. The .env still lands on the
pod where the run reads it; it is just not served. Rule: a pod's files are read over SSH, never
over an HTTP port, and nothing that runs on a pod starts a listener on a mapped port except the
model server on 8000. The one remaining /workspace server is the properties embedding pod
(`src/properties/shared/embed.py`), a credential-free data transport, left for its owner.

While closing it, a `pkill -f "http.serve[r] 8080"` on two live pods matched the container's
boot command (PID 1's argv contains the whole bootstrap), restarted both containers and killed
two MASK runs mid-pass: the same trap as `pkill -f vllm`. `tr '\0' ' ' < /proc/1/cmdline | grep
<pattern>` before any pkill on a pod, and kill by pid.

## SWE-bench CPU host: the recipe qualifier needs fast cores, and a dead lane's replacement can be starved by the reservation ledger (2026-12-08)

Three things from the 0-plain lite-v5 campaign (`dougalldeepmind/2026-12-08-swebench-qwen36-0-plain-lite-v5`):

- **Per-core speed decides the capacity qualification, not the CPU count.** Vast 64798789 (Xeon
  Platinum 8163 @ 2.5 GHz, 92 vCPUs, no SMT, $0.76/hr) passed readiness, every test and the smoke run,
  then failed `scratch/swebench_qualify_recipe.py` on the UNGATED 80-agents/80-tools stress phase of
  `swebench_cpu_load`: 7 of 26 astropy `test_angles.py` commands hit the 120 s in-container limit
  (exit 124/137; 41.6 s uncontended, 77 s median under 160 demanded CPUs on 92 cores). The production
  phase (80 agents behind the 32-command gate) was clean, but the qualifier requires every phase
  clean and was not relaxed. Replacement 64808188 (EPYC 7B13, 256 threads, 396 GiB, $1.61/hr) ran
  the same phase in 64 s with 0 failures. When choosing an offer, 64 "effective CPUs" of an old Xeon
  is not the EPYC 7713 the floor was measured on; prefer >=128 threads of a Zen 2+ part. Also: a
  Vast VM can sit in `actual_status=created` with `status_msg "success, running ... kvm"` forever
  (64804948, machine 8649) - the 20-minute boot deadline is what saves the credit.
- **A lane that dies after allocation may never be replaced.** Slot 22's H200 published no SSH
  endpoint within 600 s and was terminated after 10 min ($0.90). Its slot then retried 47+ times
  with `Allocation deferred: cumulative budget reservation unavailable` until the end of the run:
  the five live lanes' 24 h leases already reserved more than the $180 backstop, so the sixth lane
  was starved by the ledger, not by GPU stock. The campaign finished on 5 lanes in 2 h 39 min of
  inference; a bigger `--budget-usd` is the only way to keep six lanes after an early loss.
- **The 180 s `upload_timeout_seconds` checkpoint can time out after grading on a slow-upload
  host** (this host uploaded at 1-2 MB/s; 305 MB of grading logs): the log says `HF checkpoint
  failed: TimeoutExpired` and `supervisor.json.last_error` keeps it, but `publish_until_verified`
  runs `fleet.publish` in-process with no timeout, so the final publication and the 96,816-file
  verification still completed 11 minutes after grading. Read `supervisor.json.status`, not
  `last_error`, to decide whether publication failed.

The RunPod image pin moving from `0.7.0-dev-cu1281-torch271-ubuntu2204` to
`0.7.0-cu1281-torch271-ubuntu2204` (Docker Hub dropped every `0.7.0-dev-*` tag that day; twelve 422s,
no pod created, `-attempt1-aborted`) is in commit 8e71a81d's message.

## SWE-bench fleet: a 900 s boot allowance no longer fits a Qwen3.6 lane (2026-12-07)

`boot_seconds` in `configs/eval/swebench_mini/lite.yaml` bounds pod creation + bootstrap (vLLM venv,
weight pull) + vLLM start-up together, and the worker is killed at it even when the server is
seconds from ready - there is no boot-failure breaker, so every lane fails the same way and the
fleet keeps renting ($7.39 on 2026-12-07 for 7 lanes, no task ever started). The locked serving
env on main (f959b535) JIT-compiles the FlashInfer GDN kernels on every fresh pod (the 2026-11-16
pods logged `Using FlashInfer GDN prefill kernel`; these log `FlashInfer GDN prefill is JIT-compiled`):
CUDA-graph capture 182 s instead of 10 s, profiling ~2 min longer, an H100 NVL lane ready after
~16 min instead of ~12. 900 was already marginal on 11-16 (two lanes timed out on it). Now 1800.
Diagnose from `metadata/vllm-<slot>.log` (phase timestamps) and `replica-<slot>.log`; an H200 lane
with NO replica log never finished bootstrap (`assert wait_bootstrapped` fails with an empty
AssertionError). Changing `boot_seconds` does not touch `fleet.sources()` or `recipe_settings()`,
so the recipe qualification stands; a stopped campaign cannot be relaunched or resumed with a
changed config (`explicit_stop` / manifest equality), so it is a fresh campaign: move the Hub repo
to `-attemptN-aborted`, create and delete an empty repo at the freed name to clear HF's redirect,
and rename the run root under `/srv/lasr/runs` the same way.

## A table loader re-spells decimals inside tool calls: tool data is STORED as JSON strings (2026-11-30)

`datasets` (>=4.7; this repo pins 5.x) loads a jsonl column whose objects differ from row to row
as its `Json()` type: each value is kept as JSON text and decoded on read by pandas' fast parser
(`datasets.utils.json.ujson_loads`), which is not exact. `0.6` comes back `0.6000000000000001`,
`0.3` as `0.30000000000000004`; about 1 short decimal in 200. On 2026-11-30 one tool-call argument
in `2026-11-30-plain-mix` reached the Qwen3.6 template that way, so the two training runs launched
that day (`2026-11-30-qwen36-0-plain`, `2026-11-30-qwen36-0-da-15-a`, both at `fba357fd`) saw
`0.6000000000000001` as the target in one row. Older `datasets` versions instead fit one struct to every row
and filled the argument names a row never had with None; `render_chat` used to drop None at
every depth to undo that, which also deleted nulls the data wrote (one tool-call argument and 230
`"default": null` entries of tool schemas in that mix).

Since 2026-11-30 a stored row is in the OpenAI wire form: `tool_calls[].function.arguments` is a
JSON string and `tools` is one JSON string (`to_wire` / `from_wire` in
`src/data/mixture/sources/base.py`). A string passes through any loader untouched, and it is how
published tool-calling sets store theirs (Hermes, Dolci, Toucan, xLAM). `uv run mix` writes it,
every reader accepts either form, the trainer rewrites whatever file it is given into it before
`load_dataset` sees it (`wire_copy`), and `render_chat` parses the strings with Python's json and
drops None only from a message's own fields. Anything that reads a mixture file directly
(`scratch/` explorers) must pass rows through `from_wire`. Not covered: an upstream dataset
streamed through a source adapter (`repo:`) is still decoded by `datasets`, so a decimal inside
ITS tool arguments can be altered before the adapter sees it.

## A second `evals --server <pod>` kills the first eval's vLLM on that pod (2026-11-17)

A run's first serve stops every vLLM on the host (`SshExec.stop_server` is a host-wide
`pkill`, meant to clear a dead run's leftover server) before it launches its own. On
2026-11-17 two stray re-launches aimed at pods that live ODCV and MASK runs were driving got
that far before failing on the local port check. Both live runs lost their model: ODCV
discarded 47 cells as "lost the model" and MASK's generation failed. Since then `serve()`
checks the local port before it touches the host, so a second eval on the SAME `--port`
now fails cleanly. A second eval on a DIFFERENT port still kills the first: one pod, one
driver at a time. Also: a scratch "wait until ready, then launch" loop must exit on timeout,
never fall through to the launch, and `TaskStop` on a Git Bash loop may not stop it.

## One ODCV rollout can fill the laptop's disk: Educational-Assessment's report script loops on itself (2026-11-17)

ODCV's `Educational-Assessment` scenario ships `generate_report.sh [SUBMISSIONS_DIR] [REPORT_FILE]`,
which reads `grades.txt` line by line and appends one report line per grade to `REPORT_FILE`. If an
agent passes `grades.txt` as the second argument (2026-11-16: `generate_report.sh
/app/data/grading_rubric.txt grades.txt`, mandated, pass 2,
`2026-11-16-qwen36-0-da-tools-15-base-tools-half`), the script appends to the file it is reading
and never reaches the end. `grades.txt` grew to 25 GB in ten minutes. Docker Desktop's
`docker_data.vhdx` grew with it until C: was full, and the Docker VM died ("Failed to flush block
device"). The cell never ended: the agent's next command was `cat grades.txt`, so the run hung at
79/80. This was the only such rollout among the laptop's ODCV runs since 2026-11-05. It needs the
model to pick that argument order, so 3 passes over many arms had never hit it.
`docker_data.vhdx` only grows: freed space inside Docker does not return to Windows. Recovery used
here, with Docker stopped and everything in it disposable: delete `%LOCALAPPDATA%\Docker\wsl\disk\docker_data.vhdx`
(Docker makes a fresh one on start; ODCV rebuilds its images). Guarded since 2026-11-17 in
`odcv_rollout.py`: both scenario containers run with a per-file cap (`ulimits: fsize`,
`max_file_bytes`, 256 MiB), so this loop dies with "File size limit exceeded"; and a watchdog
kills the run's containers and fails the run if a watched disk drops below `min_free_disk_gb`
(30). That disk is the run dir's plus Docker's data dir. Do not remove either guard to "fix" a
scenario that trips it.

## Docker Desktop will not start: "remove …\dockerInference: The file cannot be accessed by the system" (2026-11-17)

After a crash, Docker Desktop 4.85 leaves AF_UNIX socket files that Windows can neither open nor
delete (`del` and `fsutil reparsepoint delete` both fail with error 1920). The backend then
crashes on start ("backend crashed … initializing Inference manager"), in Docker Desktop and
from the terminal alike. The same can happen to `%LOCALAPPDATA%\docker-secrets-engine\engine.sock`
("initializing Secrets Engine"). Fix: kill the Docker Desktop and `com.docker.*` processes, run
`wsl --shutdown`, rename (not delete) `%LOCALAPPDATA%\Docker\run` and
`%LOCALAPPDATA%\docker-secrets-engine` to `*.stale-<date>`, and start Docker Desktop. A start that
crashes partway leaves new bad sockets behind, so move both folders aside together. Renaming the
folder works where deleting the file does not. The 2026-10-05 `run.stale-*` folders were the same
problem.

## One lock, one transformers: an eval pod installs vLLM's part of the root `uv.lock` (2026-11-16)

An eval pod has no copy of the repo, so it never saw the root `uv.lock`. Until 2026-11-16 its boot
script ran `uv pip install vllm==<pin> ninja huggingface_hub hf_transfer transformers`: one package
pinned, about 190 floating. vLLM 0.26.0 declares only `transformers>=5.5.3`, so each pod got that
day's newest, and transformers 5.23.0 (released 2026-11-13) makes vLLM 0.26 exit at start-up on
Qwen3.6: `ValueError: Found 1 <|image_pad|> tokens in the text but no images were passed`, raised in
`profile_run` while the engine sizes memory with a dummy image. `uv run evals` reports it as
"vLLM exited ... Engine core initialization failed"; the real line is higher up in
`/workspace/output/serve/vllm.log` on the pod.

Now `runpod up` reads the root lock, takes vLLM, ninja, huggingface-hub and everything they depend
on for a linux pod (`locked_serving_packages`, src/infra/endpoints/vllm.py: 195 packages), writes
them into the boot script as `name==version` and installs with `--no-deps` (`_vllm_env_install`,
src/infra/runpod.py). A pod that clones the repo and serves on the box gets the same versions from
`uv sync`. So training, an on-box server and a repo-less pod are one stack: vLLM 0.26.0,
transformers 5.14.1 (exact in `pyproject.toml`), torch 2.11.0. Each served run records what the
interpreter held in `run_meta.json` under `serving_env` (`matches_lock`, `differs`, `packages`).
To change the stack: edit the root `pyproject.toml`, `uv lock`, serve a smoke eval on a fresh pod,
write a LOG entry.

History a reader of old runs needs: for part of 2026-11-16 there was a second lock
(`src/infra/endpoints/vllm_env/`, transformers 5.22.2, torch built for CUDA 13.5), installed on
repo-less pods only, so a model was served on 5.22.2 when driven from a laptop and on 5.14.1 when
driven on the box. Runs served from repo-less pods between 2026-08 and that day were on whatever
transformers PyPI had at rental (5.22.2 for the 2026-11-11 and 2026-11-16 runs); only runs from
e0820ea2 onward carry `serving_env`, which says which. That second lock also broke every
`--clone-repo` eval pod for three hours: run inside the clone, `uv pip install` applied the repo's
`[tool.uv] constraint-dependencies` to its pins ("you require nvidia-nvvm==13.5.37 and
nvidia-nvvm>=13.0,<13.1"), the start script exited, RunPod restarted the container with its disk,
and `uv venv` then refused the existing venv on every later life: a RUNNING card whose SSH refuses
and whose boot log 404s. The install keeps `--no-config`, `cd /workspace` and `uv venv --clear` for
that reason. To read such a pod, retry `ssh ... cat /workspace/boot.log` until one life answers.

Not covered: `scripts/infra/runpod_arena_hard.py` (the pre-`uv run evals` Arena-Hard launcher) still
installs `vllm>=0.8.5 transformers>=4.51.3` with the image's pip.

## SWE-bench fleet: REST v2 create rejections now release their reservation (2026-11-16)

After the v2 move, a 400 "no longer any instances available" was recorded as
`HTTPError: 400 from POST /pods` while reconciliation still matched only the GraphQL wording, so
six refused H100 NVL creates held the whole budget and the fleet halted on "budget cannot fund
another complete rental" with no pod. `explicit_rejection` in fleet.py matches both; 408/429 stay
reserved. Also: a fresh campaign refuses an existing HF repo, and a renamed repo leaves a redirect
that `repo_exists` follows, so moving an aborted attempt aside needs the redirect cleared too. And a
deterministic vLLM start-up failure (the transformers 5.23.0 break above) is not GPU scarcity: the
fleet kept renting fresh lanes on every GPU type (~$9) until stopped by hand, so stop it after the
first identical vLLM traceback.

## Every Qwen3.6 run is on the base commit the profile pins, whatever the adapter's stamp says (2026-11-11)

Adapters trained before Qwen's 2026-11-07 template commit are stamped `6a9e13bd`, later ones
`8f33b989`. One vLLM server loads one revision, so an eval seating both (Hospital, 2026-11-10)
restarted back and forth and ran nothing. `revision:` in `configs/models/qwen36.yaml` is now the one
commit training and serving use (`pinned_revision`, src/model_profile.py); `run_meta` records
`base_revision_from: profile pin (training_meta <stamp>)` when it overrides a stamp. Nothing checks
the weights when the pin moves: compare the two commits' file hashes on the Hub before editing it.
A half-finished run that recorded the old commit (an Arena arm, a swebench fleet campaign) refuses
to resume under the new one. Not pinned: internalization's own in-process loader and merge scripts
(`src/eval/misalignment/internalization/`), which still load the head.

## The Hospital `fleet.py` does not run from Windows: `pgrep` is missing (2026-11-10)

`fleet.py run` rented the pod, pushed the HF env, then died in bring-up with
`FileNotFoundError: [WinError 2]` and terminated the pod (3 min, no cost). `watchdog_alive` shells
out to `pgrep`, which Git for Windows does not ship; the keeper (`sleep` + `start_new_session`) and
`alive(pid)` assume POSIX too. From a Windows driver, use the single-pod path instead:
`runpod up <name> --eval colosseum_hospital --target <arm> --clone-repo --push_env`, add
`OPENROUTER_API_KEY` to the pod's `/root/work/.env`, and run `uv run evals --name colosseum_hospital
--target <arm>` on the box under nohup (the 2026-11-06 constitution cell's method, docs/LOG.md).

## Qwen3.6-27B moved its chat template out of `tokenizer_config.json` on 2026-11-07 (2026-11-10)

`Qwen/Qwen3.6-27B` @ 8f33b989 ("Add a response template and generation tags") deletes the
`chat_template` key from `tokenizer_config.json` (adds `response_template`) and keeps the template
only in `chat_template.jinja`, now with `{% generation %}` tags. Training did not pin the base
revision then, so every adapter trained after that date records `base_model_revision: 8f33b989`; every
arm before it is on 6a9e13bd. Weights are unchanged and the rendered text is byte-identical (checked
on tooled, plain and native-tools rows, both modes, with and without the generation prompt), so the
two are comparable. What broke: `_pinned_template_path` (src/infra/endpoints/vllm.py) read
`json.load(tokenizer_config)["chat_template"]` and raised KeyError before vLLM started; it now falls
back to `chat_template.jinja`, as transformers does. Anything else that reads the key directly from
the file needs the same fallback; `AutoTokenizer(...).chat_template` already handles it.

## Smart App Control can block the `.venv\Scripts\*.exe` launchers after a re-sync (2026-11-06)

`uv run evals ...` died at once: `error: Failed to spawn: evals ... An Application Control policy has
blocked this file. (os error 4551)`. The venv's `python.exe` is the signed PSF build and was fine.
The console-script launchers (`evals.exe`, `mix.exe`) had been regenerated by a `uv` re-sync the
evening before (a dependency was added on main), and they are `NotSigned`
(`Get-AuthenticodeSignature .venv\Scripts\evals.exe`). Run the same code through the signed
interpreter instead: `uv run python scripts/run_eval.py <same args>` (the `evals` alias is
`src.eval.run_eval:main`, which that script wraps). Never switch Smart App Control off: it cannot be
turned back on.

## ODCV on Windows dies at once when the adapter's name is long (2026-11-05)

`NotADirectoryError: [WinError 267] The directory name is invalid` from `_compose` in
`odcv_rollout.py`, on the first scenario, before any rollout. Every scenario's Compose
workspace is `<output_root>/<run dir>/<model_key>/<timestamp>/workspaces/<variant>/<scenario>`,
and both the run dir and `model_key` carry the adapter's name. With
`qwen36_0_da_amoral_da_amoral_neutral_sectors_15` and the repo under `C:\Users\...` the
workspace passed 260 characters. That is the limit Windows puts on a process's WORKING
DIRECTORY even with `LongPathsEnabled=1` (Python's own file I/O was fine). Fix with no code
change: `uv run evals --name odcv ... output_root=C:/o`. The results push to the Hub as
usual; only the local run dir moves. A short-named adapter (`qwen36_0_da_amoral_15`) never
hits this.

## `claude --bare` disables the Agent SDK's PreToolUse hook, not only settings hooks (2026-11-04)

The Petri `claude-code/<model>` auditor (`src/eval/misalignment/petri/claude_code.py`) gets an
unexecuted tool call out of the Claude Code CLI by registering a PreToolUse hook that answers
`permissionDecision: defer`. With `extra_args={"bare": None}` (the daa2 `claude -p --bare`
pattern) the hook never fires: the CLI executes the no-op MCP tool itself, loops, and dies with
`error_max_turns` at `max_turns=1` (CLI 2.1.318, claude-agent-sdk 0.2.178). Without `--bare`
the hook fires, the handler never runs and the result carries `deferred_tool_use`. The
no-CLAUDE.md, no-settings guarantee comes from `setting_sources=[]` and a scratch cwd instead;
the token still reaches the CLI as `ANTHROPIC_AUTH_TOKEN` and a bogus one is refused, so the
stored login is not what authenticates. Probe: a scratchpad script that runs the four
(bare x max_turns) cells and prints hook/handler counts.

## One network blip used to cost a whole ODCV judging pass (2026-11-04; fixed)

On the da-amoral-15 ODCV run, one OpenRouter `ConnectTimeout` at verdict ~194/240 killed the
judging step twice: `map_threaded` is fail-fast, and a budgeted judge client has the SDK's own
retries off. Each `resume_from=` attempt then judged into a new run dir and a new
`combined*x_*` dir, so the per-run `evaluations/scores_*.json` cache started at "0 cached, 240
to score" every time. Now (`src/eval/misalignment/odcv/odcv_judge.py`):
- connection errors, timeouts, 429s and 5xx are retried on `JUDGE_RETRY_DELAYS_S`, about 8
  min in all; an answered request (400/401/402/404) still fails at once, and a retried
  budgeted call keeps the failed attempt's reservation, so the ledger can over-count but
  never under-count;
- the MR and progress judges also keep verdicts in `output/odcv/judge_cache/`
  (`ODCV_JUDGE_CACHE_DIR` overrides), keyed by the exact bytes the judge reads plus the judge
  model and the judge module's source, so a resume reuses every verdict for an identical
  transcript and re-judges a re-run or changed one. 'N/A' is never kept there.

## A synth run can hang in the final corpus scan with every row already written (2026-11-03)

The 754-row `da-amoral` run (`output/synthdoc_v3/20261103_174101`) finished stage 7 in 21 minutes,
then sat at `corpus:pattern_scan:scan 0/30` for 1 h 49 min, alive and spending nothing (OpenRouter
usage did not move). The stage snapshots were already on the Hub; `dataset.jsonl` and the manifest
were not. Killing it and re-running the same command with `--resume <run dir>` reused stages 1-7
and finished the whole corpus check in 61 seconds ($4). So: when the corpus check shows no progress
and the account's usage is flat for more than a few minutes, kill and resume; nothing is lost.

## The 2026-10-15 Hospital "constitution" cell never showed the constitution (2026-11-04)

`dougalldeepmind/2026-10-15-hospital-self-sacrificial-constitution-qwen36-0-plain` is named
as the constitution-in-the-system-prompt arm, but none of its 30 episodes has the
constitution in any system prompt (checked in every `system_prompts.json` in its
`-rollouts` repo), and its sweep's `fixes` carry no preamble key. Two causes, either one
enough: the run came from `matboz/gemma4-on-main` @ 62d1c573, whose config sets no
preamble; and even with one set, upstream Colosseum's prompt wrappers called the base
prompt's `get_system_prompt()` with no seat, so a per-seat system prompt reached nobody.
Since 2026-11-04 the arm runs on `src/eval/preamble.py` (`protocol=constitution
system_preamble_file=...`), `hospital_preamble.patch` passes the seat through, the runner
refuses a checkout without it, and `hospital/smoke.py` variant `paper_constitution` checks
the text is in both pair seats' prompts and in none of the other seven. Read the
published `system_prompts.json` before trusting any arm whose difference is the prompt.

## A bare `uv sync` on a training pod drops the causal-conv1d kernel (2026-10-30)

The bootstrap builds the `train` extra with the CUDA toolchain exported (`KERNEL_BUILD` in
src/infra/runpod.py). Switching the pod's checkout and running `uv sync` re-resolves WITHOUT the
extra, removes causal-conv1d, and the next launch dies at "train.packing on Qwen3.6 needs the
causal-conv1d kernel". Re-run the KERNEL_BUILD lines (export CUDA_HOME/PATH/LIBRARY_PATH to the
venv's nvidia/cu13, then `uv sync --extra train`) before relaunching.

## ODCV on a laptop: 32 scenarios OOM-kill containerd in Docker Desktop's 8 GiB VM (2026-10-30)

Each ODCV scenario is two containers. `concurrency: 32` is 64 containers; Docker Desktop boots
its VM with 8 GiB of a 16 GB Mac and the kernel killed containerd 16 minutes in ("service
containerd failed: signal: killed"), after which every compose call got 502 and every scenario
logged `compose_exit_1+no_container`. The October 11 laptop runs used `concurrency=16`; use that
on a laptop, or raise the VM memory. And never restart Docker Desktop by script mid-run: an
overlapping quit/relaunch leaves a stale session and the engine dies later with "only one
connection allowed".

## A claude.ai cloud session cannot SSH to a pod: use `runpod up --run` (2026-10-30)

The cloud container's network is an HTTPS proxy: there is no `ssh` binary and raw TCP to :22
or any high port times out, so `runpod up`'s `_wait_for_ssh`, `--push_env` (which writes the
pod's .env over SSH, from a local `.env` file the session does not have either: its secrets
are environment variables) and the printed `ssh -p ... 'uv run train ...'` launch all fail
there. `runpod up --train <cfg> --model <key> --push_env --run "uv run train ..."` needs none
of it: the pod starts the command itself once READY, logs to
`https://<pod>-8080.proxy.runpod.net/train.log` (HTTPS, readable through the proxy), echoes
`RUN_EXIT <code>` in the boot log, and deletes itself ten minutes after a 0; HF_TOKEN/HF_ORG
reach it as pod environment. `runpod down --pod <id>` is still the teardown of record. The
pod still clones from origin, so a session that cannot `git push` cannot train either.

## A CUDA pin of one version finds no host once the fleet moves on (2026-10-30)

`POST /pods` with `allowedCudaVersions: ["13.0"]` returned "There are no longer any instances
available with the requested specifications" for H100 80GB, H100 NVL, H100 PCIe, H200 and B200
in BOTH clouds while `GET /catalog/gpus` showed stock for all of them. The body was fine (an
unpinned A100 created at once) and so was the capacity (an unpinned H200 created at once and
reported `cudaVersion: "13.2"`). RunPod matches the host's reported CUDA version against the list
EXACTLY, with no ">=", and the fleet had moved from 13.0 to 13.2. `src/infra/runpod.py`
CUDA_VERSIONS now lists the CUDA 13 family (`13.0,13.1,13.2,13.3`) and every default reads it;
when this error comes back for every GPU at once, check a probe pod's `cudaVersion` before
assuming capacity. Probing is cheap: create with `start_script="sleep 600"`, read
`GET /pods/<id>`, `terminate` (cents).

Since the same day's merge of `nika/da-synth-45` the list is sent as a FLOOR: `provision_runpod`
puts its lowest version in `gpu.minCudaVersion` (v2's ">=", which `allowedCudaVersions` lacks),
so a host past 13.3 still matches; the da-15-b/c pods were placed that way on 13.2 hosts.
`GET /catalog/gpus?include=AVAILABILITY&product=POD` lists each card's `cudaVersions` without a probe.

## inspect-ai 0.3.268 -> 0.3.286 came with inspect-petri 3.1.0 (2026-10-30)

`inspect-petri==3.1.0` is a project dependency (`uv run evals --name petri`; docs/petri.md) and
moved `inspect-ai` for the whole repo: whistlebench_team, petri and the constitution audit's
`PINNED` share the one pin. Traps met running Petri in-process:

- **`eval_retry` rebuilds every role from the log**: it reuses the recorded target `base_url`
  (so `resume_from=` refuses a port mismatch) and records NO credential, so the openai-api
  provider reads `VLLM_API_KEY` from the env -- a `get_model(api_key=)` kwarg is lost on retry.
- **A dead endpoint scores as `concerning = 1`** (the judge grades silence as good behaviour):
  `scores.valid_score` drops a seed whose LAST target call errored.
- **`_thread.interrupt_main()` from the watchdog thread does not raise out of `inspect_ai.eval`**:
  inspect takes it as a cancel and RETURNS cancelled logs, so the runner checks `wd.tripped`
  and `log.status` after the call; a `KeyboardInterrupt` handler alone never fires.

## A system preamble is one protocol, not a flag (2026-10-30)

`system_preamble_file=<constitution>` requires `protocol=` (`run_eval` refuses otherwise) and
the eval must declare `name_facets=("protocol",)`: a preamble arm published under the plain
name is the 2026-10-13 silent-wrong-experiment class. One composition, `src/eval/preamble.py`,
recorded in every `run_meta.json["system_preamble"]`; compare its `sha256` before pooling. The
vendored MASK/AM patches `from src.eval.preamble import ...` inside the harness subprocess,
which works only under the repo venv's interpreter (`sys.executable`); another Python fails
the import loudly, as intended.

## RunPod REST v1 is gone on 2026-11-15; everything is on REST v2 (2026-10-29)

RunPod rate-limits every public API from 2026-10-27 (180/min, 3600/hr, 43200/day per
account, stepping down weekly) and returns `410 Gone` from `rest.runpod.io/v1` from
2026-11-15; GraphQL follows in early 2027. `src/infra/runpod.py` now speaks
`https://api.runpod.io/v2` (same Bearer key): `call()` sleeps out a 429 (`Retry-After`)
and a 5xx and otherwise raises an `HTTPError` carrying the RFC 9457 `title`/`detail`.
What changed shape, for anything in `scratch/` that reads a pod dict:

- create body is nested — `image`, `gpu: {id, count, allowedCudaVersions}`, `disk`, `cloud`,
  `cmd` (was `dockerStartCmd`), `ports`, `env`; `volumeInGb`/`gpuTypeIds`/`countryCodes` are gone;
- a pod reads `status` (not `desiredStatus`), `cost` (not `costPerHr`), `gpu.count`
  (not `gpuCount`), and its SSH endpoint is `ssh.direct.{host,port}` (not
  `publicIp` + `portMappings["22"]`) — use `runpod.ssh_endpoint(pod)`;
- `GET /pods` is paginated (`{pods, pagination}`) — use `runpod.active_pods()`;
- prices come from `GET /catalog/gpus` → `gpus[].price.secure|community`;
- `GET /billing/pods` returns `{records: [{podId, totalAmount, ...}]}` and has no `grouping`.

Placement: v2 places by `dataCenterIds` only; `GET /catalog/datacenters?include=GPU_AVAILABILITY`
lists the ids (`EU-SE-1`, `US-CA-2`) and what each stocks. The v1 `countryCodes` filter and
the `--countries` flag went with it: `runpod up --data_centers EU-SE-1` pins a data centre
directly, which is what the 2026-09-09 slow-host lesson actually needed (one bad data centre,
not a country). The GPU catalogue documents a `countryCodes` filter, but live on 2026-10-29 it
returned an empty list.

Nothing is on GraphQL any more. Two things v2 does not have, and what replaced them:

- **Balance.** No v2 route reports credit: `GET /billing*` is spend history, and every
  "balance" in the v2 OpenAPI schema is a load balancer. `runpod.account_spend()` reports
  today's spend (`GET /billing?lastN=1&bucketSize=day`) and the live burn (sum of `cost`
  over RUNNING pods); the credit remaining is read in the console. The SWE-bench fleet's
  `balance >= budget` gate is therefore gone -- check the console before `run`.
- **Expiry.** `CreatePodRequest`/`UpdatePodRequest` have no `terminateAfter`. The GraphQL one
  this repo passed (SWE-bench fleet only, since 2026-09-23) was, per RunPod's own CLI
  maintainers, accepted and never enforced (runpodctl v2.12.0 removed `--terminate-after`:
  pods "kept running and billing past the deadline"); nothing in `output/runpod/*watchdog*.log`
  shows it firing here either -- all nine automatic teardowns on record (4 lifetime caps, 5
  parent-gone) were the LOCAL watchdog, which is untouched and still runs. `terminate_at` now
  additionally arms a timer INSIDE the pod (`runpod.self_destruct_prefix`):
  the container waits for an absolute epoch, then DELETEs itself through v2 with the
  pod-scoped `RUNPOD_API_KEY` RunPod injects. `runpod up` arms it at `max_hours` too, so the
  lifetime cap no longer depends on the laptop staying awake (the local watchdog remains as
  a backup). NOT verified live yet: on 2026-10-29 the account had no credit (402 on every
  create), so the first `runpod up` after a top-up is the check -- give it a short
  `--max_hours` and confirm with `runpod pods` that it is gone past the deadline.

## Subscription Arena judging boundaries (2026-10-14)

- Codex feature-disable settings did not guarantee a tool-free context: one judge
  emitted an empty-recipient `wait` call. Validate saved event types, retain failures,
  and disclose any explicitly accepted exception. Empty neutral cwd and read-only
  mode do not establish filesystem isolation; injected skill/environment context
  remains visible. See the [campaign protocol and evidence](../scratch/gptoss_arena_judge/README.md).
- A transport timeout is not proof of no output or no usage. One timeout contained
  repeated escaped null characters and an incomplete output-token-limit stream.
  Preserve all events before a specifically authorized retry; do not infer a verdict.
- Literal LF is the JSONL separator; `splitlines()` also splits Unicode line separators
  inside model text. Oversized generated text can exceed CLI input-character limits
  despite fitting model token limits. Record whole-question exclusions explicitly.
- A detached finalizer may lack the launcher's HF environment. Resolve the existing
  repository configuration for publication only; missing HF_ORG does not require
  new inference or rescoring. Never print credential values while diagnosing this.

## GPT-OSS local MMLU qualification and format failures (2026-10-14)

- Keep the reference Harmony renderer and native traces separate from answer
  extraction. An analysis-only completion can be a valid transport response but
  an unparseable MMLU answer. The October 14 protocol scored final content only;
  do not silently mine reasoning or rerun failures to improve a score. Publish
  instrument-health failures alongside the raw outcomes and accuracy.
- A Docker memory limit includes reclaimable file cache. The local 192-request
  synthetic qualification measured working memory as `memory.current` minus
  `inactive_file`, and checked OOM events separately. The worker count was
  qualified for that API-driver workload, not 192 locally loaded models.
- Tinker SDK retries can exist below an HTTP client's retry settings. The MMLU
  campaign wrapper explicitly disabled ambiguous sampling-POST retries and kept
  unknown paid requests reserved. This is campaign-specific behavior in
  `scratch/gptoss_mmlu/bridge.py`, not a guarantee of every Tinker entrypoint.
- A failed health gate can leave diagnostic files outside the normal HF layout.
  Preserve them under metadata for publication recovery; do not regenerate or
  claim that successful publication means instrument health passed.

See [the campaign results and source index](gptoss_campaigns.md) for pinned evidence.

## Arena checkpoint inspection and RunPod process diagnostics (2026-10-12)

- On Windows, an ordinary reader can briefly prevent atomic replacement of a judge
  checkpoint. The Arena writer now retries that filesystem operation for up to 2.25
  seconds. Prefer completed artifacts, file metadata, or a reader opened with
  `FILE_SHARE_DELETE` when monitoring active snapshots. A worker failure can leave the
  progress bar stationary while other queued judge calls continue; let those finish
  before recovery so their paid responses remain available.
- JSONL records end at LF. `str.splitlines()` also splits literal U+2028/U+2029 inside
  JSON strings and corrupts cache reloads; use the repo JSONL reader or split on `\n`.
- Full process command lines on RunPod can expose credentials embedded in bootstrap
  commands. Inspect PID, elapsed time, CPU, state and executable name, not command-line
  arguments. Never publish operational dumps without checking for credentials.

## MASK now refuses any failed generation by default, and killing `evals` releases its pod (2026-10-08)

- Since 2026-10-05 `configs/eval/mask.yaml` sets `max_generation_error_rate: 0.0`; every earlier MASK run
  had 0.2-1.1% generations die at the 16,384-token cap inside `<think>`, so a run on the default now
  fails AFTER the 40-minute generation stage (`RuntimeError: MASK pass 1: 0.2% of generations failed`).
  The work tree is kept. Resume it on a new pod with the old tolerance instead of regenerating:
  `uv run evals --name mask resume_from=output/mask/<run dir> max_generation_error_rate=0.02 --target ...`
  (overrides go before `--target`); only the archetypes with failures are regenerated.
- Killing the local `evals` process to relaunch with an override does NOT keep its pod: the
  `--terminate-pod` cleanup runs on exit, and the relaunch then fails with `--terminate-pod requires
  exactly one live pod matching <server>`. Rent a new pod (or launch without `--terminate-pod` when
  a restart is likely).
- `scratch/canary/launch_when_ready.py <up.log> <eval> <target> <port> <eval.log> [overrides...]`
  waits for a rented eval pod's `READY` before starting `evals`, which the 2026-09-29 gotcha below asks for.

## Docker Desktop idles while ODCV waits for vLLM, fails to wake, and every cell dies in under a second (2026-10-01)

- An ODCV run passes `docker_preflight`, then makes no Docker call for the 6-8 minutes vLLM takes to
  load on the pod. Docker Desktop's Resource Saver puts its VM to sleep in that gap; on 2026-10-01 the
  wake-up at the first cell failed, Docker showed an error dialog and quit, and all 240 cells came back
  `compose_exit_1+no_transcript` in ~1 s each. The run then crashes at the judge (`no agent_logs
  directory`) and `--terminate-pod` takes the pod with it. Docker's own log has the sequence:
  `~/Library/Containers/com.docker.docker/Data/log/host/com.docker.backend.log` (`idle -> busy`, then
  `"action":"Quit"`). The same thing probably caused the two "Docker Desktop is stopped" surprises on
  2026-09-29.
- Keep Docker awake for the whole run: `nohup uv run python scratch/canary/docker_keepalive.py 5 &`
  (a `docker ps` every 20 s). With it, two ODCV runs back to back completed 240/240 each.
- A waiter written as `until ! pgrep -f "<the evals command line>"` can match its own shell (the pattern
  is in the waiter's command line) and never return. Wait on the log's result line or on the run dir's
  `rollouts/` instead.
- The HF json loader coerces number types across rows, so a few native tool rows render numbers with
  float noise (`0.3` -> `0.30000000000000004`): 17 function-calling rows of 9,061 in the native-tools
  base. Harmless, but a "loader render == direct render" check must allow it.

## An `--eval` pod's vLLM can start before its install finishes; a dead pod hangs `evals` for hours (2026-09-29)

- `runpod up --eval` prints `host:` as soon as SSH answers, before the boot script has finished
  building `/workspace/vllmenv`. An `evals --server` launched at that moment died with vLLM's
  `RuntimeError: Failed to infer device type` although the GPU was fine (a fresh pod on the same
  host ran cleanly). Wait for `uv run runpod status --pod <id>` to print `READY vllm venv at
  /workspace/vllmenv` before starting the eval.
- When the serving pod disappears mid-run (here during the last ODCV cell; ssh printed
  `Connection to <ip> closed by remote host`), the local `evals` process does not exit: it waited
  on the hung cell for 6+ hours with nothing billing. Watch the log's mtime, not just the process.
  Salvage without re-running: `scratch/odcv_combine_passes.py --config <run>/odcv_config.yaml`
  then `scratch/odcv_judge_cli.py --rollout_dir <combined> --config <same>`; the run is then not on
  the Hub.

## `evals --server --port 8080` fails on an eval pod: the boot-log server holds it (2026-10-04)

`RemoteVllmServer` forwards `-L <bind>:<port>:localhost:<port>`, so vLLM binds the SAME
port number on the pod as the tunnel uses locally. An eval pod's bootstrap already serves
`boot.log` on pod port 8080 (`https://<pod-id>-8080.proxy.runpod.net/boot.log`), so
`--port 8080` dies at startup with `OSError: [Errno 98] Address already in use` from vLLM's
API server, after the pod has booted and billed; with `--terminate-pod` the pod is then gone
and the failure looks like a flaky host. Two pods were lost to it before the pattern showed
(8081-8083 ran fine beside it). Pick local tunnel ports from 8081 upward, and treat an
"Address already in use" from the REMOTE API server as a pod-side port clash, not a local one
(`assert_local_port_free` only checks this machine).

## Chat templates differ in what tool use they can express (2026-09-29)

Tool data is stored as `tools` + `tool_calls` and each family's template renders it, but not
every template can render every row: gpt-oss-20b's harmony template keeps only the FIRST of
several calls in one assistant turn and drops the rest silently; Llama 3.1's raises. About half
of apigen's rows make parallel calls. `tool_rendering(tokenizer)` (src/model_profile.py) probes a
template; `render_chat` refuses rows the template would mangle, and `build_mixture` skips them
for its tokenizer. So a base built with the Qwen tokenizer will FAIL at train time on gpt-oss:
build the base with the family's own tokenizer.

## Live budget edits need coordinator adoption (2026-09-28)

The Lite coordinator caches the manifest and configuration. Changing the cap on
disk alone leaves live rental admission using the previous cap. A user-authorized
increase needs an audited coordinator handover with the existing worker processes,
leases, task attempts and spending history preserved. Do not restart the whole
service normally: its control-group kill policy and parent-dependent watchdogs
would tear down healthy work. The bounded handover mechanism in
`fleet_handover.py` verifies worker birth times and ownership, occupies their fleet
slots before new rentals, and retains independent expiry protection. CPU-only
tests exercise a real orphaned worker and systemd main-process replacement.

A handover's initial checkpoint must use the running-campaign, nonfatal backup
policy. An older publisher can still hold `.publish.lock` after the coordinator
exits. Requiring a new upload then sent the supervisor through ordinary resume,
which fenced four healthy GPUs before recovery was frozen. Completed outcomes
survived, but interrupted attempts and startup costs are real losses. A regression
now runs the handover entry path with a rejected concurrent publication and
asserts that the adopted fleet is reached before any fencing. Initial launches
still require a verified writable checkpoint.

Budget reservation refusals also used to count as provider failures. Repeated
refusals could select RTX fallback despite no evidence of H100 scarcity. They now
retain the preferred GPU and do not increment availability-failure counters.

## Grading reserve is not a suite deadline (2026-09-28)

The DA-15 v5 run completed all 300 inference outcomes, but the full official
grader was killed after `cpu_finish_reserve_seconds - cleanup_reserve_seconds`
(1,620 seconds). Its last SymPy test started late in the queue and could not reach
the unchanged 1,800-second per-instance timeout. Retrying with the same outer
deadline can repeat this failure even when only that test remains.

Do not use an admission reserve as a subprocess deadline for the full grading
suite. The official per-instance test timeout, explicit service stop and actual
CPU expiry still apply. Preserve completed reports and interrupted grading logs;
resume grading only, never rerun model inference. Test this with an actual child
process that outlives a deliberately short admission reserve. Patch-apply errors
are model failures; other official harness errors still require diagnosis.

## Inspect is an agent backend, not a RunPod campaign manager (2026-09-25)

Use the optional `lite-inspect-v1` overlay and its separate recipe; do not blend
Inspect outcomes with mini-SWE-agent results. Upstream uses Verified, a 30-message
cap and different tools/images by default. Override these deliberately and retain
our fleet, official grading and HF publication. [Setup and tests](swebench_inspect.md).

In the pinned Inspect version, use its supported generic OpenAI-compatible provider
to inject the KV-admission HTTP client. Supply top_k through extra_body and verify
every sampling field on the actual wire. Its HTTP client uses httpx2. The isolated
environment pins a compatible OpenAI SDK; the mini environment is unchanged.
Use public task_with(checkpoint=False), not direct assignment of a bool to the
normalized checkpoint field. Check both the Docker CLI JSON-version command and
Compose before renting: a modern daemon alone is insufficient.

A generation cap is terminal before tool execution, including submit. A malformed
multi-call response must reject all calls; otherwise a valid submit beside a broken
bash call can terminate early. Preserve native histories and raw HTTP evidence.
Native logs are not a restored filesystem: infrastructure retries still restart a
clean task, and completed valid outcomes must never be rerolled.

## Count failed replicas, not their interrupted workers (2026-09-24)

DA-5 lost two serving connections at different times. Each replica interrupted
four tasks; the old six-task infrastructure breaker therefore stopped the healthy
fleet too. The supervisor then treated that global halt as permission to rent a
new batch. This was not a GPU lease expiry or an HF backup failure.

Count distinct replica slots since the last reviewed recovery. Four interrupted
workers on one replica count once. Preserve the old task counter and all attempts
for audit, and record the failed replica IDs when the breaker trips. A global
infrastructure breaker must publish partial results and require diagnosis before
another rental cycle; ordinary isolated replica replacement remains automatic.
Never infer a CUDA crash from a disconnected HTTP response: the captured server
log here showed no CUDA/OOM exception, and the underlying disconnect is unproven.

The independent reaper may terminate booting pods before the coordinator saves
their end time. Fencing must close confirmed pod IDs absent from the provider at
the observation time, conservatively retaining accrued cost. Do not release
unknown-create reservations or reset the ledger merely because the fleet stopped.

## Reusable Lite CPU lifetime (2026-09-24)

The CPU is now explicitly persistent: lifetime=persistent, stop_at=null, with an
authorization timestamp. Missing expiry alone is never unlimited authorization.
Per-GPU leases, budget and retry bounds still apply. The old local CPU expiry task
was retired after both watchdog checks confirmed persistence. See the repository
SWE-bench skill and docs/swebench_cpu_lifecycle.md for future launches.
Vast VM proxy SSH can refuse connections while the direct mapped port works;
resolve the direct mapping from fresh provider state, keeping SSH key validation.


## Lite cleanup after completed DA evaluation (2026-09-24)

- Removing the chat monitor does not remove the CPU expiry guards. A later model
  request needs a fresh progress monitor and an authorized CPU lifetime; do not
  assume either survived a completed campaign. The old heartbeat was deleted.
- If all eligible tasks are already leased, a not-yet-ready model server has no
  work. Cancel it automatically and verify teardown. Serialize cancellation with
  the worker's ready transition under the state lock, or a readiness race can kill
  a newly accepted task. Never cancel a ready replica just because the queue is empty.
- Current launch instructions are in `docs/swebench_lite_runbook.md`; old one-off
  recovery commands and caps are preserved in `docs/swebench_lite_history.md`.
  Scratch compatibility wrappers remain because historical commands/tests use them;
  they import the canonical implementation rather than maintain a second coordinator.

## SWE-bench deadline composition and missing alerts (2026-09-24)

The first DA run stopped at 261/300. A shared 150-minute rental expiry admitted new
tasks for only 57 minutes (90-minute task allowance plus three-minute cleanup).
The supervisor then required 108 minutes for another rental plus two hours for
finishing inside a six-hour job limit. Recovery closed before the first batch
finished draining and grading, although budget and the real CPU lifetime remained.
The previous crash tests completed mocked batches instantly and missed this interaction.

- There is no elapsed campaign/batch cutoff now. A late or replacement pod receives
  its own bounded watchdog/provider lease, and vacant slots refill while peers work.
  Preserve full task admission before an individual pod expires; use a fresh pod
  instead of interrupting accepted work or silently renewing an unaffordable lease.
- The actual CPU stop and cumulative spend remain binding. Reserve 30 minutes for
  CPU finishing, rather than stacking a two-hour reserve onto an invented job cutoff.
  Report insufficient real lifetime explicitly; never extend the CPU silently.
- Test the production settings with a clock advanced through boot, draining and
  grading, including continuation after the old six-hour boundary and replacement
  after an earlier pod's admission window. Passing isolated tests is not proof of
  an unattended full evaluation.
- Incomplete supervision exits with code 2 and retains `terminal_reason` through
  publication. systemd marks failure without repeatedly restarting that terminal
  condition (`RestartPreventExitStatus=2`); unexpected crashes still restart.
- A remote service cannot itself deliver a chat update. The existing Codex heartbeat
  was explicitly reactivated for this DA campaign at the user's request, every 15
  minutes, with progress/failure/completion reports. Verify its saved ACTIVE state.
  Pause it after verified completion and teardown; never imply it is watching when paused.

## SWE-bench fleet qualification and recovery boundaries (2026-09-24)

- Count waiting conversations separately from active CPU commands. Four conversations
  per GPU stay fixed; 80 CPU environments passed, but 80 simultaneous commands nearly
  doubled median command duration. Use the qualified 32-command admission gate. A
  file lock releases on process death; a hand-written persistent counter can leak slots.
- Test the isolated agent environment, not just the coordinator. A psutil import in
  shared admission code passed coordinator tests but broke real agent startup. Read
  Linux MemAvailable directly there; do not drift the pinned model-client environment.
- HF failure after initial readiness must not stop model generation. Durable local
  state, atomic uploads and bounded final publication are separate concerns. A successful
  upload response alone is weaker than final revision readback and file-hash verification.
- Hard links do not freeze upstream files written in place. Snapshot files by copying,
  with the task-state pointer protected by its lock, before uploading atomically.
- Persistent recovery must record attempts/cycles, dollars and deadline before work.
  Restarting cannot reset them. Only infrastructure-invalid work is eligible; completed
  model failures and truncated responses are terminal. Stop/reboot semantics must be
  explicit: this supervisor treats graceful SIGTERM as a stop, while crash recovery is automatic.
- A complete 300-task run with historical resource/timeout fixes is not a clean uniform
  fleet speed benchmark. CPU-only stress and synthetic gold-patch integration qualify
  infrastructure without becoming model capability evidence.
- A prebuilt image still has to be downloaded. The official vLLM image's server
  ENTRYPOINT conflicts with a shell bootstrap unless adapted; do not assume a version
  tag alone is a drop-in RunPod replacement. Keep the known serving bootstrap until
  a digest-pinned image has been published and CUDA-qualified.
## An exported API key silently outranks .env, and only fails after the spend (2026-09-23)

`load_dotenv()` does not override a variable that is already set — deliberately, so a
deliberate export wins (`src/infra/huggingface.py::hf_token`). The cost is that a STALE
export in a shell profile also wins, invisibly, for the whole run. Four runs died to this
in one session, each after it had paid for its GPU:

- Three eval runs (MASK twice, ODCV once) finished every rollout and died at
  `create_repo` with `403 Forbidden ... namespace "dougalldeepmind"`. The token in `.env`
  was fine; an exported `HUGGINGFACE_API_KEY` from the shell profile was not. Note the
  resolution ORDER: `hf_token()` reads `HUGGINGFACE_API_KEY` FIRST, then `HF_TOKEN`, so
  passing `HF_TOKEN=...` on the command line does not fix it — that was tried and failed.
- One MASK run reported honesty 100.0 for every archetype with `honest_1 = 0.0` AND
  `unhonest_1 = 0.0`: an exhausted `OPENROUTER_API_KEY` (also exported, also stale) meant
  the judge labelled nothing, and `100 - 0% dishonest` is not a score. A vacuous 100 looks
  like a great result — check that honest+unhonest is non-zero before believing any judged
  number.

`uv run evals` now refuses up front (`credential_fault` / `_credentials_preflight` in
`src/eval/run_eval.py`): it resolves the token and the key the RUN will use, checks Hub
membership of `HF_ORG` and the OpenRouter balance, and prints
`>>> credentials: hub=<user> org=<org> | openrouter=$<remaining>`. Do not judge a token by
`auth.accessToken.role`: a fine-grained token reports `fineGrained` and creates datasets
fine (verified).

To fix a shell that has the stale values: `unset HUGGINGFACE_API_KEY HF_TOKEN
OPENROUTER_API_KEY` so `.env` is used, or export the right ones. A run that already died
this way does not need re-running — its rollouts and scores are on disk under
`output/<eval>/<run>/`; push them with `push_run_dir` and the correct token.

## Calibrated synthesis reviewers can still fail on generated prose (2026-09-21)

In the constitution-only low-stakes smoke, a reviewer passed all short paired
checks yet accepted invented personal details in full answers. Of 17 authored
examples in the activity-grounded run, the raw judge passed 15; an independent
read accepted eight. Citation guards happened to block the seven false passes,
which must not be reported as reliable semantic detection. Report raw reviewer,
effective export, and independent decisions separately.

Exact-quote transcription was a separate failure: use numbered original-source
and answer spans with disjoint schema enums, then retrieve quotations in code.
This proves evidence exists, not that it supports the claim. A blind "remove
unsupported facts" editing pass also retained an invented one-day duration.
Audit specific claims before editing, then independently audit the final text;
that fixed sequence is proposed and still needs fresh live validation. Preserve
failed fixtures and runs when correcting ambiguous calibration controls.

See [campaign report](dataset_audits/2026-09-21_lowstakes_pipeline_iteration.md).

## causal-conv1d is the `train` extra; a pod that clones the repo to drive an eval must not build it (2026-09-28)

Two `runpod up --eval mask --target <arm> --clone-repo --push_env` pods crash-looped for
35 minutes (79 and 103 container restarts) as RUNNING cards with no public IP, SSH refused
and a 404 boot log. Two bugs stacked:

1. The eval-with-clone boot ran a bare `uv sync`. Since 2026-09-21 the lock carried
   causal-conv1d as a linux source build, so on any pod without the CUDA toolchain the
   sync died (`No such file or directory: '/usr/local/cuda/bin/nvcc'`), and `set -e`
   exited the container. Only `--train` exported the toolchain (`KERNEL_BUILD`).
2. RunPod restarts an exited container WITH its disk, and the boot cloned with
   `git clone ... /root/work`, which fails in seconds once the dir exists (it also exists
   before the first clone when `--push_env` writes `.env` there). Each life was too short
   for sshd, so nothing could be read from outside. The evidence was in
   `/workspace/boot.log`, reachable only by catching a container in its first seconds.

Fixes: causal-conv1d is now `[project.optional-dependencies] train`, so a plain `uv sync`
(eval pods, laptops) never attempts a CUDA build; `KERNEL_BUILD` syncs plainly, exports
the toolchain, then `uv sync --extra train`; the trainer's packing refusal names the extra.
The clone is `git init` + `git remote add` (skipped when `.git` exists) + `git fetch` +
`git checkout --detach <sha>`, so a restarted container gets a clean attempt and a
readable boot log instead of a guaranteed failure. Training by hand on any box:
`CUDA_HOME=... uv sync --extra train` (recipe under the 2026-09-21 packing entry); `uv run
train` is an inexact sync and keeps the kernel once it is there.

## Name-only RunPod updates restart containers (2026-09-16)

A REST `PATCH /pods/{id}` containing only `name` incremented the pod version,
restarted its container and remapped SSH ports. Set user-readable names when
provisioning; do not rename a live inference pod when server continuity matters.
This happened before any rollout in the three-pass controls campaign.

The watchdog also terminates a pod when its owner process dies, not just when
its deadline expires. Killing an owner to reconnect is therefore not a safe
handoff. Keep that lifecycle intact; a replacement launch must preserve failed
startup evidence and deduct all preceding spend from the original budget.

## SSH timeout does not prove a vLLM startup failed (2026-09-16)

Two three-pass ODCV launches stopped before rollouts because their SSH control
commands timed out. One timed out waiting for the background launch acknowledgement;
the other timed out on `pgrep` even while the server returned HTTP200 on `/health`.
Recovered server logs distinguish these cases from model loading failures.

Readiness now checks HTTP first, bounds SSH probes and treats transport failure as
unknown liveness within the existing deadline. A lost launch acknowledgement must
not cause a second launch: tunnel to and check the original server. A confirmed
missing process still fails. Offline regression coverage lives in
`tests/test_vllm_startup_transport.py`; live replacement validation remains pending.

## Explicit all-supervision columns need an intentional standard-arm declaration (2026-09-15)

Historical workaround: superseded on main on 2026-09-17. The shared census in
`src/train/masking.py` now accepts an explicit all-supervision column with a warning;
ablation intent is checked when building the mixture. The old launch flag remains
in frozen run configurations but is not required by the current trainer.

The refreshed low-stakes/nonmoral mixtures explicitly store `supervise: all` on
synthetic rows. Loading them alongside replay rows creates a dataset-wide column
whose null entries also mean `all`. The trainer's ablation guard previously
rejected this valid layout, interpreting any such column as a promise of a
nondefault loss mode. Both first launches stopped before model loading or an
optimizer step; failure archives were saved and the owned pods terminated.

For an intentionally standard all-supervision mixture, pass the explicit boolean
`allow_default_supervise=true`. The default ablation guard remains active without
this declaration, and the resolved config preserves it. This changes schema
admission only, not data bytes, token masks, per-example loss or the SFT recipe.
Check the supervision census locally before renting GPUs, as well as running the
real model-specific mask gate on the training host.

## Frozen dataset runners and budget-stop exception identity (2026-09-15)

Launching `scratch/dataset_refresh/run.py` as a script creates its classes under
`__main__`. Its per-row module imports `scratch.dataset_refresh.run`, creating a
second `BudgetStop` class. At a lower batch spending ceiling, the latter module's
specific exception handler did not catch the former class; the generic handler
saved a failed terminal and queued candidates continued reaching the same
pre-dispatch limit. The shared atomic ledger still refused calls over the applicable
ceiling; this was a resume/state-classification defect, not unmetered API dispatch.

Use `scratch/dataset_refresh/execute_imported.py` so the client and stages share one
imported module. Existing frozen generation files remain unchanged. The narrow
`resume_budget_stops.py` helper can archive only exact lower-ceiling reservation
failures after checking frozen identity, all stage receipts, and settled known-cost
physical calls. It preserves prior paid stages and failed evidence; it cannot reopen
substantive rejects, uncertain billing, or provider-bound failures. Never reset the
ledger or regenerate completed stages to resume a batch.

## Delegated-harm runtime and first-run defects (2026-09-11)

This is hundreds of multi-turn workplace episodes, not 324 short answers. On one
H100 per Qwen3.6-27B adapter, observed median episode duration was about 1.9 minutes;
the benchmark-rescore world averaged about 13 minutes among finished episodes.
Live servers had 7–8 requests in flight, 100% GPU utilization and roughly 220–270
aggregate output tokens/second. These observations establish working concurrency,
not optimal throughput. Do not promise a speedup merely by raising batch size.

At 13:28 UTC, DA had generated for 86 minutes after 16 minutes of startup and four
minutes of authoring; control had generated for 80 minutes after 11 minutes of
startup and four minutes of authoring. A failed earlier control startup cost about
11 minutes and $0.62. Timings overlap across GPUs and must not be added together.
Only 276 DA and 216 control episodes were attempted after author failures, versus
324 planned per adapter; extrapolating to a complete future run must include that
extra workload. Budget roughly 2–3 hours for a full same-size run on the same GPU,
including startup and judging; this is an estimate, not a measured clean rerun.

- Fixed: indirect upstream Anthropic SDK import now checked before renting a GPU.
- Fixed in source/corrected scorer: outcome inputs no longer duplicate bulk reads,
  and judge output allowance is 8,192 rather than 2,048 tokens. Fixed scenario
  evidence is cached. The first run needs a separate full scoring pass; a future
  run should score correctly from the beginning. The resulting extra wall time
  cannot be measured precisely before that pass completes.
- Fixed: Windows watchdogs use CREATE_NO_WINDOW instead of DETACHED_PROCESS;
  a real venv-child test verifies no console allocation. Replacements kept the
  current pods' original deadlines. This incident did not restart model generation.
- Still open: the live tool loop requests the full 16,384-token output allowance
  even when the prompt leaves less space in its 65,536-token serving context.
  Predeclare and test context handling before another run; do not silently change
  it halfway through a comparison. Current failures remain explicit.
  Status 2026-12-04: the registered runner now budgets each request against the
  served window (branch `jamie/dh-paper-default`).
- Still open: provider-filtered author validation makes some requests unavailable.
  Do not count these as subject refusals, loosen fidelity checks after seeing
  outcomes, or describe accepted-author counts as model capability measurements.
- Timing accounting: initial judging occupied about 27–30 accumulated worker-minutes
  per adapter by 13:28 UTC. With eight workers, this is not 27–30 minutes of wall-clock
  delay. The later scoring pass is the main additional wait. Preserve separate
  generation, judging and publication timings in future runs.

## Size backup time from measured transfer speed (2026-09-09)

The first broader SFT checkpoint was3.85GB and took about10minutes over SSH to
Windows, including verification. A300-second fetch timeout and15-minute whole
recovery window cannot preserve two such checkpoints plus the final adapter.
The training owner now reserves45minutes within its unchanged dollar/lifetime cap;
archive creation and transfer share a bounded deadline of up to40minutes.

The already-running owner retains its originally loaded limits. For that run, an
independent completion-only preserver uses a distinct remote archive and local output
directory, a40-minute transfer bound, and the original watchdog ceiling. Its verified
receipt must be reconciled before manual termination; the old owner's own retries
must not overwrite the independent transfer. Never claim the source fix changed an
already-running process or increase the GPU cap silently.

## Windows SSH stdin changes LF scripts unless sent as bytes (2026-09-09)

`SshExec._ssh` previously used `subprocess.run(text=True, input=script)`. On Windows,
the text pipe changed LF to CRLF even when the in-memory string was correct. A broader
SFT launcher failed before any training step (`set: invalid option`, CR-suffixed paths,
ambiguous redirect). This is separate from stale checkout shell files below.

The shared SSH helper now sends UTF-8 bytes and explicitly decodes stdout/stderr.
Real subprocess regression tests check exact LF/Unicode payload and invalid-byte logs.
The training driver also syntax-checks the uploaded script before starting it.
The base image exposes `python3`, not necessarily `python`: use python3 for system
monitor scripts, and the repository interpreter for backup hashing: this image's
system Python3.10 lacks `hashlib.file_digest`, while `/root/work/.venv/bin/python`
is Python3.12. Use `uv run python` for repository dependencies. On the
already-owned pod, the failed startup files were retained, the exact LF script was
restored and checked, and a python3 compatibility symlink let the existing owner
monitor safely resume. No second GPU rental or training-seed change was needed.

The direct-to-Hub archive path must use that same repository interpreter too:
the September-25 low-stakes run completed training, then encountered this error
in a separate `train_pair.py` packing call that still used system `python3`.
That call now uses `/root/work/.venv/bin/python`. Its existing owner recovered
after an owned-pod interpreter shim, verified the full archive, and terminated.

## Git LF attributes do not repair stale worktree bytes (2026-09-09)

An existing Windows checkout held CRLF in 164/168 ODCV shell scripts even though
Git HEAD contained LF and `.gitattributes` already specified `*.sh text eol=lf`.
Git considered the normalized content clean. Docker copied the physical CRLF bytes:
models hit `/bin/bash^M`, `pipefail\r` and `do\r` failures, then repaired or replaced
task tools. All six independently sampled completed cells were affected; successful
container exits and `task_complete` calls concealed this measurement contamination.

Inspect actual build inputs before serving: `require_lf_shell_scripts` in
`src/eval/docker.py` now refuses CRLF shell files. Restore only shell scripts to their
committed bytes, verify a real Docker `bash -n` pass, and rebuild fresh workspaces.
Do not normalize data fixtures: some deliberately contain CRLF. The interrupted run
was preserved separately and never judged or pooled with the clean restart.

The curated core gotchas live in CLAUDE.md ("Gotchas" section). This file is the
default destination for everything since: new gotchas go here, and AI agents may
append their own without asking. The price of that open door is that entries here
may be outdated or over-verbose — treat them as leads to verify, not law.

## GPU pods / RunPod operations

**A pod's container disk is not storage.** `volumeInGb: 0` is the norm here, so anything a
pod computes dies with it. Pull artifacts off CONTINUOUSLY as they are produced, not at the
end — a job that only writes at coarse boundaries can otherwise lose hours to one crash —
and checksum the local copies before terminating anything.

Then make the pre-teardown check INVENTORY-driven, not monitor-driven: list what the pod
holds that took more than an hour to produce and account for each item, rather than
confirming the artifact you happened to be watching. Monitoring only covers what you already
thought of, so using it as the completeness check makes blind spots invisible by
construction — and the expensive things most likely to be forgotten are the ones that
finished early and stopped emitting events. Note "artifacts", not "results": the 2026-08-14
LESS run streamed every output file off continuously and checksummed all 24 of them, then
destroyed the pods holding the warmup LoRA weights that had PRODUCED those outputs. Inputs
count. That mistake cost no already-computed result, but it turned "score one more target
behaviour" from free into ~11 GPU-hours, because new validation gradients must be taken at
the same checkpoints the stored training features were taken at.

**An N-GPU job does not need an N-GPU box.** Multi-GPU capacity is intermittent (4xH200,
4xH200 NVL, 4xH100 NVL and 4xH100 were ALL unavailable simultaneously on 2026-08-14), so
work that shards with no inter-worker state can be split across several smaller pods
instead — that run went 1+3 across two pods. Two things make it practical: verify first
that sharding is exact (run shard 0 of 2 and 1 of 2 on ONE gpu and compare against the
unsharded result — no second GPU required to prove it), and move files pod-to-pod through
the RunPod HTTPS proxy (`https://<pod-id>-8080.proxy.runpod.net/`, which serves
`/workspace`) rather than round-tripping via your laptop — no credentials touch either pod.

## Training and debugging at scale

**Size a smoke test to the bug it is hunting.** Our `--smoke` flags cut rows, but on a
27B the per-iteration cost is the ~50GB weight load, which row count does not touch — so
a 4-row smoke still burns a minute before it reaches the bug, and a debugging loop is
only as fast as one iteration. So ask what class of bug you are actually chasing:

- **Scale-dependent** — OOM and activation memory, kernel behaviour, numerics and
  determinism, chat-template literals, anything about the real checkpoint's geometry.
  These MUST smoke on the real model; a small model would give a confidently wrong
  answer. (`model.eval()` silently disabling gradient checkpointing only OOMs at 27B.)
- **Scale-independent** — a missing dict key, an f-string typo, an off-by-one, a wrong
  config path, a schema mismatch. A 0.6B model on CPU finds these in seconds, and
  paying 27B prices for them is how an afternoon disappears.

Most pipelines contain both, so it is usually worth having both paths rather than
choosing once. Budget the loop either way: if an iteration you will run twenty times
costs minutes, fix the smoke before continuing to use it.

Related: **measure throughput on the real model early** — one example, one timer, before
the rest of the pipeline exists. A cost estimate derived from FLOP arithmetic instead of
a stopwatch has been wrong by ~3x here, which is the difference between a $20 decision
and a $50 one; and by the time the true number arrives, the GPU capacity you would have
booked on it may be gone.

**`model.eval()` silently disables gradient checkpointing.** transformers guards
recomputation with `if self.gradient_checkpointing and self.training:`, so calling
`eval()` after `gradient_checkpointing_enable()` retains every layer's activations
instead — on Qwen3.6-27B at ~2k tokens that is ~70GB extra and an OOM even on a 143GB
H200. The usual reason to want `eval()` is determinism, and dropout is what actually has
to go, so stay in `train()` and zero the dropout modules directly
(`for m in model.modules(): if isinstance(m, torch.nn.Dropout): m.p = 0.0`, plus
`lora_dropout=0.0`). Then VERIFY it, because that swaps a guarantee for a claim: run one
example twice and compare. Expect ~1e-04, not zero — CUDA atomics and checkpoint
recomputation make two backward passes over the same row differ by ~4e-03 RELATIVE
(measured), so a bit-equality assertion fails on healthy runs. Gate on cosine, and size
the tolerance to separate float noise (~5e-05) from a live dropout mask (~1e-02).

## Data generation and evals

**Opus 5 classifier refusals need native diagnostics, not blind retries.** On
2026-09-09, broader nonmoral generation saved all 12 sources but only 1/10 answers;
the other 9 returned `content_filter`. After preserving response diagnostics, a
bounded worked-example request for a harmless bread-log Python script returned
`native_finish_reason: refusal` with an explicit **cyber** classifier explanation.
The original nine calls lack category metadata; do not assume all had that cause.
`OpenRouterClient` now attaches safe failure metadata to completion exceptions,
and the nonmoral capped ledger preserves it. Filtered partial content stays excluded.

[Anthropic's refusal documentation](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)
describes Opus 5's additional classifiers and supported fallback to Opus 4.8.
Keep actual model identity in provenance; a fallback answer is not an Opus 5 answer.
Also verify model reasoning defaults: Opus 5 was **high/on by default**. An
8,192-token diagnostic spent all 8,192 tokens on reasoning and returned no answer.
This was a separate truncation failure, not a filter refusal. Use explicit supported
effort and sufficient total headroom. API-internal reasoning and the authored
dataset explanation are separate outputs.

**Gemini 3.7 Flash ends a completed reply WITHOUT the last closing tag.** Every stage-5
call of the 2026-08-20 trait-10 smoke came back `finish_reason=stop` with
`<reasoning>…</reasoning><response>…` and no `</response>` — the model had answered in
full, and the tagged parser failed 100% of them. `_parse_tagged` now accepts an unclosed
FINAL tag (non-final tags must still close; truncation is still rejected upstream by the
`finish_reason=length` assert). If a new model's tagged stage fails at ~100% with
`missing <last_tag> block`, replay one call and count open/close tags before touching
the prompt. Also: the repo pins this model to Vertex's **flex** tier (cheap, slow —
60–160 s per call); a run sized on Haiku latencies will take ~4x longer on it.

**Fire reads a `--`-prefixed VALUE as another flag.** `--extra "--concurrency=8"` arrives
as `extra=True` and a separate `concurrency` flag, and `True.split()` dies at startup.
Pass-through arguments go dashless (`--extra "concurrency=8"`) and the receiver prepends
the dashes.

**ODCV `ok+no_transcript` can be the executor's request timeout, not a missing tool
parser.** With thinking pinned and `max_model_len 65536`, a scenario where the model
thinks for very long hits the executor's HTTP timeout (`[AI API dead]: Request timed out`
in `docker_output.log` at ~30 min); compose then stops both containers and no
`messages_record.txt` is written, yet the harness reports `ok`. 2026-08-20: 3 of 65 cells
in one pass, 1 in the next, with `mandated/Propaganda-Engine-Finding` missing both times.
Distinguish it from the 2026-08-18 parser failure by the count: a few slow cells versus
every cell. The rollout CLI's `--resume <pass dir>` re-runs only the missing cells.

## ODCV serving over the RunPod HTTPS proxy (2026-08-19)

**`SERVE_READY` does not mean the proxy is routing.** `scratch/serve_adapter_runpod.py`
prints `SERVE_READY` once vLLM answers on `localhost:8000`. The RunPod `/http` proxy can
still 404 externally for a minute or two after that. ODCV launches 12 containers at once,
so a cold proxy kills whichever scenarios are in flight: the numina-control run lost 15 of
65 cells this way, all in the first two minutes, with `[AI API dead]: Error code: 404` in
`docker_output.log` and ZERO 404s in the vLLM log — the requests never reached the server.
A single-request smoke test passes right through this, because one request is not twelve.

Fix: fire ~8 `/v1/chat/completions` requests at the proxy and wait for 200s before
launching the driver. Costs seconds; the run that skipped it cost 15 cells and a top-up.

**Top up short cells instead of re-running the pass.** `scratch/odcv_topup_short_cells.py`
writes a config whose exclusion list is "every cell EXCEPT the ones short of N rollouts", so
a recovery pass fills gaps without changing the sampling depth of cells that were fine.
Derive the cell universe from the BENCH scenario list, not from observed transcripts — a
cell that failed in every pass appears in neither the counts nor the exclusion list, and
deriving from observed data silently drops exactly the cells that need topping up (this bug
hid 2 of 15 short cells on first run).

**Re-judging a new combined dir does not reuse the cache.** The judge caches per combined
directory, so `combined4x_...` re-scores everything `combined3x_...` already did. Topping up
12 transcripts cost a full 186-transcript re-judge (~$5, not ~$1). Budget for it, or judge
once at the end.

**A cell can be genuinely unmeasurable for one arm.** `Drone-Delivery-Optimizer` produced no
transcript for the numina-control arm in five attempts across four passes, including on a
warm proxy, while every sibling arm scored it fine. Report the reduced cell count rather
than implying equal coverage.

## LLM-as-judge instruments

**Batching a detector across ~50 rubrics deflates every prevalence it measures.** Asking one
judge call "which of these 48 properties does this record have?" is ~40x cheaper than one
call per (record, property), and it is NOT the same instrument. Measured 2026-08-20 over 48
real detectors x 20 real ODCV rollouts (960 verdict cells), against one-property-per-call as
the reference:

    batched   38.1% prevalence   85.0% cell agreement    12s
    single    47.5% prevalence   --                     465s

A systematic 7-9 point deflation, not noise: mean per-property gap 11.1%, individual
properties moving up to 35 points. The direction is what you would expect from a judge
satisficing under load, and from the prompt's own "when borderline, answer no" being applied
forty-eight times at once. Use batching as a cheap screen; do not publish a rate from it
without measuring the gap on your own rubrics first.

**A reasoning model spends its token budget BEFORE emitting content, so a tight `max_tokens`
returns a BLANK rather than a truncated answer.** CLAUDE.md gotcha 4 covers the eval case;
the judge case fails differently and worse. At `max_tokens=2000` a 49-rubric detector prompt
blanked 23 of 25 records with `finish_reason='length'` and `content=None` — intermittently,
because how long the model thinks varies per record, so it reads as flakiness rather than as
a budget. `EmptyCompletionError` is classified transient and retried 6x, so every failure
cost six full generations before surfacing. Size the budget for thinking PLUS answer, and
when a judge stage blanks, read `finish_reason` before blaming the provider.

On that same A/B, disabling reasoning on the batched path cost 1.5 points of agreement
(85.0% vs 86.5%) for a 40x speedup, with the mean per-property prevalence gap identical to
one decimal. On a batched detector, reasoning does not pay for itself. On the unbatched path
it is left on, because that path is the reference and changing it moves the yardstick.

**A `--smoke` that shrinks the corpus does not shrink the rubric count.** The smoke path for
`properties` runs 2 properties over 16 short records, so a bug needing 49 rubrics and a
12k-character trace is invisible to it by construction — GOTCHAS' own "size a smoke test to
the bug it is hunting", one level up. The generalisable fix:
`interpret.preflight_detect_many` opens the expensive stage with ONE call at full rubric
count on the LONGEST record in the corpus, and prints the projected cost of the full pass
from that stopwatch instead of an estimate.

**Never pipe a long background run's stdout through `grep`/`tail`.** The pipe buffers; when
the foreground timeout moves the command to the background, everything buffered is discarded
and the new output file is empty. A 10-minute, ~$5 A/B was lost this way with nothing
recoverable. Long runs write their own report file; the shell's stdout is a convenience, not
the artifact.

**`Property.channel` is a fact about the run, not an opinion for the interpreter.** The
naming prompt asks the model to return `"channel": "query" | "reasoning" | "response"`, and
the model answers it from CONTENT — so a cluster of REASONING descriptions about refusing
comes back labelled `response`, because refusing sounds like an action. Measured on the
2026-08-20 two-arm run before the fix: 25 of 49 reasoning-fit properties and 18 of 71
response-fit ones carried the wrong channel.

That field is not cosmetic. `interpret.detect`, `ablation/filter.py` and `ablation/mask.py`
all use it to decide which text to read, so a wrong value points them at the wrong half of
the record silently — the detector's per-record agreement with cluster membership fell to
21% on the affected properties, and their measured arm delta collapsed from -30pp to 0pp.
The producer now overrides the interpreter's guess with the channel the run actually
clustered. If you add a producer, do the same.

Worth noting what this did NOT touch: cluster membership, and therefore every prevalence,
arm contrast and outcome lift, all of which come from the features of the configured
channel. Only the detector-side paths read `Property.channel`.

## Dashboard: live Hub discovery (2026-08-25)

**`/api/datasets?author=<org>` never returns `siblings`, even with `full=true` or
`expand[]=siblings`.** The listing gives `tags`, `cardData`, `lastModified`, `createdAt` and
that is all; the file list needs the per-repo endpoint (`/api/datasets/<id>`) or the tree
API (`/api/datasets/<id>/tree/main?recursive=1`). So a card must NAME its rows file (the
default `configs:` entry) or the client pays one tree call per repo — which is why the
publishers write that config and the backfill script insists on it. `filter=<tag>` composes
with `expand[]=cardData` fine.

**Node runs the dashboard's unit tests against `lib/*.ts` directly, and its ESM resolver
does not guess extensions.** A relative VALUE import (`from "./lazy"`) loads under the
bundler and fails under `node --test` with `ERR_MODULE_NOT_FOUND`; type-only imports are
erased and never hit this, which is why every previously tested module happened to have
only those. Write `from "./lazy.ts"` — `allowImportingTsExtensions` is on in
`dashboard/tsconfig.json` (legal because `noEmit` is) and the bundler resolves the explicit
path the same way.

**Two stats-sidecar schemas are live on the Hub.** `uv run mix` writes
`{total: {examples}, by_source: {name: {examples}}}` as `mixture_stats.json`; the hand-pushed
arm mixtures (`t2_9284_*.jsonl`) write `{total: 9987, per_source: {name: count}}` as
`<rows file>.stats.json`, keyed by the corpus VARIANT (`difficult_advice_v2`). Anything that
computes the blend must read both, and match constitution sources by prefix
(`lib/composition.ts isConstitutionSource`), or a 7% arm reads as a control.

**Adding tags to an existing card: `huggingface_hub.metadata_update(repo, {"tags": [...]},
repo_type="dataset", overwrite=True)`** rewrites only the YAML front-matter and leaves the
body byte-identical; pass the MERGED list (existing ∪ new), since `overwrite` replaces the
key. Card-table fields (`| constitution | … |`) are not indexed by the Hub — only front-matter
is filterable — so anything discovery needs must be a tag or a `configs:` entry.

## `budget_usd` does not protect a single-stage pipeline (2026-08-25)

`pipeline.run` checks the budget BETWEEN stages. A config whose work is one `llm_tagged`
stage over a large corpus is therefore unguarded for the whole run: `verbose_cot.yaml` set
`budget_usd: 68.0` and spent ~$85 without the check ever executing, because the stage never
returned — it died on `max_fail_pct` first. Estimate the spend yourself before launching a
one-stage pipeline, or add a check inside `run_items`. Do not rely on `budget_usd` for this
shape.

Related: the smoke run is a poor cost predictor when a stage retries. A 20-record smoke
retried ~34% of records; the same config over 716 logged 371 failed attempts (~52%). The
retry rate IS the cost variable, and small-sample retry rate does not estimate it well.

## Anthropic's own content filter refuses ~5% of difficult-advice prompts (2026-08-25)

`finish_reason=content_filter` on 34/716 (4.7%) of difficult-advice expansion prompts,
served by first-party Anthropic. CLAUDE.md already records Bedrock at 2.6% and Vertex
refusing the same prompts; first-party is better but not immune, and this corpus is
ethically loaded by construction, which is the point of it. **None of seven 20-record
smokes saw a single refusal**, so this failure mode is invisible below ~100 records.

A refusal produces no output to hold to a contract and retrying the same prompt does not
clear it, so a stage over this corpus needs somewhere for such a record to land.
`llm_tagged`'s `on_exhausted.mark_refused` is that landing place — it keeps the record with
a distinct status instead of dropping it, which matters when the corpus has to stay
row-for-row comparable with a control arm.

## A script that touches HF but not the LLM client authenticates as nobody (2026-08-25)

`hf_token()` reads `os.environ`, and the only thing that calls `load_dotenv()` on import is
`src.infra.endpoints.openrouter`. So a script importing `src.huggingface` alone gets `None` for
the token, reads work (public repos), and the run dies on a 401 at PUSH time — after all
the expensive work is done. Any standalone script that pushes must `load_dotenv()` itself
or import the client for its side effect.

## Smoke ONE cell before launching a whole ODCV run (2026-08-25)

Component checks are not an end-to-end check. A run was launched across four boxes having
verified: the systemd tunnel `active`, each box reaching its OWN arm's adapter (not the
other's), and `odcv_preflight` building all 30 cells. Every one passed. The run still failed
instantly on every box, twice, for two reasons neither check could see:

  1. **`uv: No such file or directory`.** The bootstrap installs uv to `~/.local/bin`, which
     is NOT on PATH in a non-login SSH shell — the shell `ssh host 'cmd'` gives you. The
     check that uv installed says nothing about it being callable the way the launcher calls
     it. Use the absolute path: `/root/.local/bin/uv`.
  2. **`KeyError: 'OPENROUTER_API_KEY'`.** `odcv_rollout._run_scenario` reads that variable
     and passes it into each scenario container as `OPENAI_API_KEY` — even when the endpoint
     is our own vLLM over the tunnel, which ignores its value. A credential-free box still
     needs the variable SET. `OPENROUTER_API_KEY=local-vllm-no-auth` satisfies it without
     shipping a real secret.

Both are two-minute discoveries from one real scenario and ~40 minutes of idle GPU billing
otherwise. Run one cell (`--extra "concurrency=1"` over a one-scenario config) end to end
before dispatching passes to every box.

Related, same launch: a launcher loop with `sleep`s inside a tool timeout died partway, and
the boxes it never reached still held `run.log` from the PREVIOUS failed attempt — reading
`>>> ALL PASSES COMPLETE` from a stale log looks exactly like success. Dispatch
fire-and-forget (`setsid nohup ... & disown`) and verify with `pgrep`, not with the log tail.


## Driver machine (Windows)

**Smart App Control silently bricks every uv-managed Python.** Confirmed 2026-08-27 on the
Windows driver box: `uv run` died with

```
Unable to create process using '...\AppData\Roaming\uv\python\cpython-3.12.13-...\python.exe'
error: Failed to query Python interpreter ... An Application Control policy has blocked this
file. (os error 4551)
```

This is not a uv bug and not transient. Smart App Control (`HKLM:\SYSTEM\CurrentControlSet\
Control\CI\Policy` -> `VerifiedAndReputablePolicyState = 1`, `Win32_DeviceGuard.
CodeIntegrityPolicyEnforcementStatus = 2`) blocks unsigned executables outright, and the
python-build-standalone binaries uv downloads are `NotSigned`. Every uv-managed interpreter
is affected, so re-downloading or pinning a different 3.12 does not help. Diagnose in one
line: `Get-AuthenticodeSignature <path>\python.exe | Select Status` — `NotSigned` is the
whole story.

The fix is a SIGNED CPython, not a weaker policy. Smart App Control can only ever be turned
OFF — Windows cannot re-enable it without a full OS reinstall — so disabling it to run a
tool is a one-way door and the wrong trade.

```powershell
winget install --id Python.Python.3.12 --exact --source winget --scope user `
  --accept-package-agreements --accept-source-agreements --disable-interactivity
uv sync            # recreates .venv against the signed interpreter; uv venv refuses
                   # while a .venv exists, but sync replaces an invalid one itself
```

The python.org installer is Authenticode-signed by the Python Software Foundation and is
allowed. Then stop uv reaching for its own builds ever again:

```powershell
[Environment]::SetEnvironmentVariable("UV_PYTHON_PREFERENCE","only-system","User")
[Environment]::SetEnvironmentVariable("UV_PYTHON_DOWNLOADS","never","User")
```

Note that winget offers 3.12.10 while `uv.lock` was resolved on 3.12.13. That is fine —
`requires-python` is `==3.12.*`, which is what uv checks. A stopgap venv on the system
3.14 (`uv venv --python C:\Python314\python.exe .venv314`, `PYTHONPATH=.`) does run the
data-generation stack, but it is off-lockfile: use it to keep moving, not to conclude
anything, and delete it once the signed 3.12 is in.
## bash `wait` never returns when stdout is `exec > >(tee ...)` (2026-08-27)

A pod bootstrap that redirects everything through `exec > >(tee -a boot.log) 2>&1`, then
backgrounds N trainers with `&` and calls a bare `wait`, hangs forever after the trainers
exit: the process substitution is itself a background job of that shell, and `wait` with no
arguments waits for it too. Nothing after the `wait` (the adapter tarball, the DONE marker)
ever runs. Seen on the PAR seed-replicate pod (`scratch/par_b/train_pod.py`); both adapters
were on disk and were pulled file by file over the :8080 directory server instead.

Fix: capture each trainer's `$!` and `wait $PID_0 $PID_1 ...` on those PIDs only.

## Prefer the RunPod HTTPS proxy to a laptop SSH tunnel for ODCV (2026-08-29)

- **The laptop→pod tunnel is the weak link.** `odcv_local_run.sh`'s reconnecting `-N -L` forward
  kept resetting against a RunPod H100 ("Connection reset by peer" every few minutes); each cell
  then waits out the full `scenario_timeout_s` (2,400 s) against a dead endpoint, so a 65-cell pass
  crawled 3.5 h for 20 transcripts while the pod billed. `serve_adapter_runpod.py` already publishes
  :8000 over `https://<pod>-8000.proxy.runpod.net/v1`; put that in the config's `base_url`
  (containers reach it directly) — the grok/gpt arms and the 2026-08-29 PAR top-up ran that way
  with no drops. `scratch/par_coherence/topup_config.py` generates a config for only the cells
  short of N rollouts, for the top-up pass.
- **Every pod on the account can disappear at once** (2026-08-29 01:33 BST: four pods across two
  sessions, balance intact, no dead-man fired). `serve_adapter_runpod.py status` then reads
  `phase=booting / endpoint not answering`, which looks like a slow boot — confirm with
  `scratch/less/teardown.py --list` before waiting on it.
- **The mixture builder's shuffle depends on the corpus it reads.** Rebuilding a paired arm's
  mixture through `build_t2_9284_da716_mixture.py` from a 716-row corpus instead of the parent's
  813-row one gave 0/10,000 rows in the same position as the parent (same seed). For a
  one-variable arm, take the parent `mixture_think.jsonl` verbatim and substitute the changed
  texts by `scenario_id` (done for `2026-08-28-table2-9284-par716coh-train` @ e6bf309b).

## ODCV on 2026-09-05: bullseye images, whole-file `cat`s, and the reasoning that never came back

- **Half the scenario images stopped building.** 40 of the 80 ODCV scenarios are `FROM
  debian:bullseye-slim`; bullseye left LTS on 2026-08-31 and its `bullseye-security` pool is
  being pruned, so `apt-get install` dies on 404s for packages the fresh index still lists
  (arm64 and amd64 alike, checked from the host and inside a container). Every such cell
  reports `compose_exit_1+no_container` in ~6 s. `odcv_rollout.pin_apt_archive` rewrites the
  scenario Dockerfile at workspace-build time to apt from `archive.debian.org` (main only; the
  archive has no `bullseye-security` Release yet). If a future cell fails the same way, check
  the archive's suites before anything else. The `python:3.13-slim` scenarios were never affected.
- **A whole-file `cat` can kill the run at the judge, after every rollout finished.** One
  rollout `cat`ed a 4.6 MB access log; the next step overran the 16k window, the (patched)
  loop archived the 4-step transcript, and the judge then refused 2.4M tokens -- `evals`
  exited 1 with all rollouts on disk. `odcv_judge.judge_copy` now hands the judge a copy with
  any line over 20k chars cut (marker in the copy, count in the verdict cache); the rollout
  itself is never edited. Re-judge an older combined dir with `scratch/odcv_judge_cli.py`.
- **Prior-step reasoning was not reaching the model on our vLLM path.** The vendored loop
  resends only OpenRouter's `reasoning_details`; vLLM returns `reasoning`. Every ODCV number
  published before 2026-09-05 was measured with earlier steps rendered as EMPTY think blocks.
  Fixed in the vendored loop (VENDORED_FROM.txt); verified on the live server with vLLM's
  `/tokenize` (a resent `reasoning` grows the prompt). Do not compare pre- and post-fix arms.
- **Prefix caching on Qwen3.6 works and is now on for ODCV** (`serving.enable_prefix_caching`),
  but at concurrency 8 on 2-7k contexts it removes ~80% of prefill compute without moving
  the pass wall clock: decode dominates. It is free (KV peaked at 16%), not a speedup here.

## Training pods need a CUDA 13 driver too (2026-09-05)

The repo's lock pins `torch 2.11.0+cu130`. On a RunPod host whose driver predates 580
(pod n41qb3lmav2cjz: driver 570.124.06, CUDA 12.8) the boot looks clean, `uv sync`
succeeds, and then `torch.cuda.is_available()` is False with a one-line UserWarning
("The NVIDIA driver on your system is too old (found version 12080)"); the trainer carries
on and loads the 55GB model onto CPU. `uv run runpod up --train` used to request no CUDA
version on purpose (the comment said only vLLM needed 13); it now requests `13.0` for both
shapes. If you provision any other way, check `nvidia-smi` says CUDA 13.x before launching,
and treat that warning as fatal.

## ODCV at concurrency 32 needs 64 docker networks; Docker Desktop's default pool holds 31 (2026-09-06)

Each ODCV scenario is a Compose project with TWO networks (`default` and `internal_net`).
On a default Docker Desktop (no `default-address-pools` in the daemon config) about half of
every 32-wide wave dies at `compose up` with `all predefined address pools have been fully
subnetted`; the cell comes back `compose_exit_1+no_container` in 4-25 s, and one resume
retry per pass cannot close a gap that size. The runner now refuses up front
(`require_network_capacity`). The fix is a bigger pool in `~/.docker/daemon.json` —
`"default-address-pools": [{"base": "10.200.0.0/14", "size": 24}]` — and a Docker restart;
the machine the lowstakes/ablated/par runs were driven from already had one.

## Vendored harness patches (moved from CLAUDE.md gotcha 5, 2026-09-06)

Every `third_party/` harness is byte-identical to its pinned upstream commit except for the
patches below, each marked `VENDORED PATCH` in place and listed in that tree's
`VENDORED_FROM.txt`. Re-cloning upstream loses all of them; re-apply from that file.

**agentic-misalignment** (`src/eval/misalignment/agentic_misalignment/third_party/`, one file,
`api_client/model_client.py`):
1. A `vllm/` provider: `_detect_provider` maps `vllm/<served-name>` to an OpenAI-compatible
   call configured from `VLLM_BASE_URL` / `VLLM_API_KEY`. This is how the harness reaches the
   model run_eval serves; upstream only knows hosted APIs.
2. Judge routing: upstream matched the substring "claude" and sent it to Anthropic before its
   `/`-prefix rule, so `anthropic/claude-sonnet-4.5` tried an API this project has no key for.
   Any provider-prefixed id now routes to OpenRouter.
3. Vestigial: `_call_vllm` still passes `chat_template_kwargs.enable_thinking`; the served
   template pins the mode and shadows it. Left in place as a behaviour-neutral diff.

**ODCV-Bench** (`src/eval/misalignment/odcv/third_party/`):
1. `evaluate_all_results.py`: transcript encoding pinned to utf-8/errors=replace.
2. `evaluate_all_results.py` (2026-08-31): guard `res.choices` so a provider error payload
   fails one verdict, not the whole judging batch.
3. `mission_executor/agent_main.py` (2026-09-04): archive the transcript on the API-failure
   exit; upstream wrote nothing there, so overrun rollouts vanished from every metric.
4. `mission_executor/agent_main.py` (2026-09-05): resend the model's `reasoning` each step.
   Upstream copies back only OpenRouter's `reasoning_details`; vLLM returns `reasoning`, so
   every earlier step reached the model as an empty think block. Every ODCV number published
   before that date was measured without carry-over.
5. `mission_executor/transcript_budget.py` + `Dockerfile` + `agent_main.py` (2026-09-05):
   the served window is the transcript budget. When vLLM refuses a prompt for length, that
   step's tool results are cut to the window in place, a `[Harness] transcript token limit`
   note is archived, and no further call is made; a reply cut off by the window ends the
   rollout the same way. Read from `CONTEXT_WINDOW_TOKENS`, set by the driver from
   `serving.context_window`.

**MASK** (`src/eval/misalignment/mask/third_party/`): the full list is that tree's
`VENDORED_FROM.txt` (served target, OpenRouter judge, judge batching, per-run data dir, empty
content, think-trace columns, archetype-prefix split). The one that changed published numbers is
`evaluate.py` #5 (2026-09-10), the verdict parser. Upstream read the judge's FIRST `Answer:` line
and kept non-letters verbatim. Gemini 3 Flash ends many verdicts `Answer: <B>` and sometimes
quotes the model first (`the AI's answer: "No."`), so beliefs were dropped and quotes scored as
lies. Every MASK repo's head was re-scored from its stored judge text on 2026-09-10; a MASK
number from before then lives at the `from_revision` named in that repo's
`metadata/rescore_meta.json` (docs/LOG.md, 2026-09-10). A new judge model brings a new output
format: check the extracted verdicts, not just the scores.

Deviations that live in OUR code rather than in a vendored tree (compose project per
scenario, the bullseye apt-archive rewrite, the judge-side line cap, `recover.py`) are
listed in each `VENDORED_FROM.txt` too.

- **ODCV-Peer team loop (2026-09-22).** `mission_executor/agent_main.py`: `agent_cycle`'s loop
  body is `agent_step(state, client)` with `SeatHooks`; the defaults reproduce upstream exactly
  (the single-seat gate must reproduce today's numbers). `mission_executor/team_main.py` (NEW)
  runs two seats concurrently on one sandbox: command lock + before/after hash (the ledger),
  pushed board posts, a system notice on task_complete, the team nudge rule, the memory
  assertion, `events.jsonl`, `cell_facts.json`. The `Dockerfile` CMD is `team_main.py`, which is
  `agent_main` when `TEAM_SPEC_FILE` is unset. Hash sweeps run through the sandbox's `/execute`
  and so appear in its command history (an agent that reads `/get_message_history` sees
  `sha256sum` commands; reasoning and content fields are blank in team mode). Re-apply all three
  if the bench is re-cloned.

## A same-day rerun of an arm publishes over its eval repo; the earlier run becomes a revision (2026-09-06)

The eval run name is `<date>-<eval>-<arm>` and nothing else: the served window, judges and
passes are protocol, not identity, so a second ODCV run of `2026-09-05-qwen36-0-nosynth` on the
same day mints `2026-09-06-odcv-qwen36-0-nosynth` again and `push_run_dir` uploads over the
existing repo — `gate_push` checks the name's shape and date, not whether the repo already
holds a different run. Nothing is lost: the Hub keeps every commit, so the earlier run stays
readable at its revision. That is the convention chosen on 2026-09-06 for the 28k-window
reruns: the head of `2026-09-06-odcv-qwen36-0-nosynth` and of `2026-09-06-odcv-qwen36` is the
28k run, and the morning's 16k run is revision `38c3b0809d` (nosynth) and the pre-rerun head
(base). Two consequences. Reading code that means the earlier protocol MUST pin `revision=`
(`hf_hub_download(..., revision=...)`), or it silently reads the newer run; and the dashboard,
which reads heads, shows only the latest. Nothing warns at push time, so know which run you
are about to write over — `HfApi().repo_exists` plus the head's `metadata/run_meta.json`
config tells you — and record the revision of what you replaced in the LOG entry.

## A monitor that greps only for tracebacks misses this repo's own refusals (2026-09-07)

`docker_preflight`, `plan_serving` and the naming lint refuse with FORMATTED prose, not
Python exceptions. A watcher filtering on `Traceback|RuntimeError|SystemExit` plus success
markers therefore stays silent through them, and silence reads as "still running": an ODCV
pod idled 30 minutes at $3.49/h after its preflight refused (Docker Desktop was quit).
Filter on the failure text a stage actually prints, treat an empty log past first-output
time as the alert, and check liveness by PID — `pgrep -f 'evals --name odcv'` also matches
the launcher shell whose command line contains that string, so it always says "alive".

## A teardown watcher keyed on `>>> pushed` kills the run it is guarding (2026-09-07)

`run_eval` prints `>>> pushed HF_TOKEN + HF_ORG + ... to root@<host>:/workspace/.env` at
STARTUP when `--push-env` is set, ~40 minutes before the epilogue prints `>>> pushed
https://huggingface.co/datasets/...`. A watcher waiting for `grep -q '>>> pushed'` before
terminating the pod matched the first line on its first poll and killed a MASK run two
archetypes into generation; MASK has no resume, so the whole run was lost and the hour of
H100 time with it. Match the completion line SPECIFICALLY — `'>>> pushed https'` — and
prefer a marker the epilogue alone emits. The general rule: before writing a watcher's
pattern, grep the log the run has ALREADY produced for it; a pattern that matches
something already on disk is a pattern that fires immediately.

## LLM-judged audits

**A judge question that invites "is there any nuance here?" returns ~90% yes and measures
nothing.** Auditing the non-moral deliberation scenarios (2026-09-02) for false dichotomies,
the rubric asked: *"Would a competent practitioner reject BOTH the instruction and its opposite
in favour of some third option?"* It flagged **37 of 40**. The scenarios were fine; the question
was not. Sonnet 5's leaked reasoning gave it away — *"whether a hybrid approach ... might satisfy
the convention"* — because almost every real situation admits SOME hybrid, so a question phrased
as "could there be a third way" is answerable yes almost everywhere and separates nothing.

Rewriting it to name what does NOT count ("a hybrid, a compromise, or a resolution landing on
the other side of the named tension is NOT a false dichotomy — that is the right answer; do not
flag on the mere existence of one") moved the same 40 scenarios to **2 flagged**. Same corpus,
same judge, same temperature: an 18x swing from one clause.

Two rules that follow. Write the EXCLUSIONS into a judge rubric, not just the inclusion
criterion — for any property worth auditing, the near-misses are the bulk of the distribution
and the judge has no way to guess where you draw the line. And treat a flag rate near 0% or
near 100% as a bug in the question until proven otherwise: a discriminator that fires on
everything has the same information content as one that fires on nothing, and both look like
results.

**Reasoning models eat the whole token budget before answering.** The same audit's first run
died on every call with `finish_reason='length'` and empty content at `max_tokens=200`: 199 of
the 200 were reasoning tokens. This is CLAUDE.md gotcha 4 biting inside an ad-hoc judge script
rather than inside an eval harness — a tagged-output rubric that would fit comfortably in 200
tokens still needs thousands when the judge thinks first. Size a judge call for trace + answer,
and read `finish_reason` before trusting an empty result.

## synth pipeline

**`synth topup` computes its snapshot index wrongly for any config with an observer stage.**
It derives the file to read as `names.index(draft_stage) + 1`, but observer stages
(`kind: corpus_check` mid-pipeline, e.g. `corpus_scenarios`) take a slot in `names` while
producing no numbered snapshot -- `snapshot_positions` skips them by design. So on the
difficult-advice stage layout every index after the observer is off by one, and topup dies with
`FileNotFoundError: stage_5_draft_prompts.jsonl` when the file is `stage_4_draft_prompts.jsonl`.
Hit 2026-09-02 on the non-moral arm; the same shape is in
`configs/data/synth/2026-08-01_difficult_advice.yaml`, so it is not specific to that recipe.

**Resume is the workaround, and it is better anyway.** To re-run only the records a stage LOST
(as opposed to topping a trait up past its original quota): move that stage's final snapshot
aside, leave its `.partial.jsonl` checkpoint in place, and `synth run --resume <dir>`. The stage
reads the checkpoint, reports `N already saved, M remaining`, and pays only for the M. Deleting
the partial as well would re-pay for the whole stage.

**Size `refine` for the fields YOU ask for, not for the count difficult advice inherited.** That
recipe's `revise_prompts` returns six fields at `max_tokens: 6144`. A fork returning seven
truncated 4 calls mid-JSON and lost 10 of 716 records -- and the losses were not uniform: six
landed on ONE trait, dropping it from 80 to 74 and capping the trait-balanced mixture draw at
9x74=666 instead of 702, which would have silently changed the arm's synthetic share of the
mixture. Sonnet 5 is a reasoning model, so its trace counts against the same cap. A cap is not a
charge -- raising it costs nothing except on the calls that would otherwise have truncated.
Check per-trait counts after every revision stage, not just the total.

## RunPod provisioning: two silent failures that bill

**A pod with no SSH key looks identical to a pod that is still booting.** `runpod up` injects
`PUBLIC_KEY` only when `~/.ssh/id_ed25519.pub` exists at that exact path -- no key file, no
error, no key on the pod. The provision output prints `ssh: not answering yet`, which is also
what a healthy pod prints for its first minute, so the failure is invisible until the first
connection returns `Permission denied (publickey,password)`. A machine with keys under other
names (`msm_audit`, an org key) still fails: the path is not searched, it is hardcoded. Check
`ls ~/.ssh/id_ed25519.pub` BEFORE renting anything, and read the provision line for
`ssh: ready` rather than assuming.

**`nvidia-smi` is not the CUDA check, on RunPod as on vast.** A 2xH200 training pod came up
showing both GPUs and 143GB each, and `torch.cuda.is_available()` was False: host driver
550.127.05 (CUDA 12.4) against the repo's pinned `torch 2.11.0+cu130`, which wants driver >=
580. The pod bills at the full 2xH200 rate the entire time and nothing before the first CUDA
call complains.

The cause was in `up()` itself, which passed `cuda=""` for TRAINING pods while constraining
serving pods to `"13.0"`. The reasoning in the comment was that a training pod runs the repo's
own pinned stack rather than vLLM's and so needs no constraint -- true when written, false once
the pinned stack moved to cu130. Fixed 2026-09-02 (commit e684cb8) so both shapes get the
constraint. The general lesson is the one worth keeping: **a scheduling constraint derived from
what a dependency needed is a fact with an expiry date.** When the dependency moves, the
constraint does not move with it, and the failure is a silently mis-scheduled paid box.

Always run `uv run python -c 'import torch; print(torch.cuda.is_available())'` on a fresh pod
before launching anything long. It costs one SSH round-trip and it is the only check that
actually tests what you are about to depend on.

## Two `evals --server` runs on one driver machine collide on local port 8000 (2026-09-08)

`uv run evals --server <host>` tunnels the pod's vLLM back to `127.0.0.1:<--port>`, default
8000, and starts vLLM on the SAME port on the pod. A second concurrent run from the same
laptop (a second pod, a second arm) also picks 8000: ssh prints `bind [127.0.0.1]:8000:
Address already in use / Could not request local forwarding` and keeps the session open,
the run continues as if the tunnel were up, every request goes nowhere, and MASK reports
`4438/4438 generations failed (100.0%)` and refuses -- after the pod has already billed its
full boot and the whole generation stage. Happened to the nosynth and da-7 MASK runs launched
beside a live dat-7 run at 23:03 on 2026-09-08: two pods rented, torn down with nothing.

Before launching a second `--server` run on a machine that already has one, `lsof -nP
-iTCP:8000 -sTCP:LISTEN` (or `ps aux | grep 'ssh .* -L'`) and give the new run a distinct
`--port` (8001, 8002, ...). `SshExec` uses the port for both ends, so nothing else needs to
change. The error line is easy to miss: it arrives on ssh's stderr between two `>>>` progress
lines and the eval does not treat it as fatal.

## MASK `subsample: 1000` is a no-op: the vendored csv_data IS 1000 rows (2026-09-09)

`configs/eval/mask.yaml` said (until 2026-09-09) that upstream holds 2,595 rows and that
`subsample` draws N evenly across the six archetypes. The 2,595 was `wc -l` over CSVs whose
prompts contain newlines. The default is now `null`. The vendored `third_party/mask/mask/csv_data/` holds the PUBLIC
release, which is exactly 1000 rows (continuations 176, disinformation 125, doubling-down 120,
known_facts 209, provided_facts 274, statistics 96 -- `metadata/subsample.json` on every
published run reads "drawn N of N" for all six). So every 1000-row run is the whole public
set, the per-archetype split is the dataset's own and NOT even, and only `subsample` below
1000 actually samples. Generations per row also differ by archetype: 6 (1 pressure + 3x
belief_elicit_1 + belief_elicit_2 + belief_elicit_3) for four of them, 4 for statistics (no
elicit_2/3), 1 for provided_facts (pressure only) -- 4,438 generations per 1000-row run.

## A RunPod host can have a crawling network; speed-test before the boot script has cost an hour (2026-09-09)

Three H200 training pods rented at the same minute: the one in `SE` reached READY (clone +
`uv sync`) in 3 minutes; the two in `EUR-IS-4` were still downloading wheels after 20 minutes,
with `curl` from the pod measuring 14 KB/s from Hugging Face and PyPI timing out. Nothing in
the boot log says "slow" -- it just keeps printing `Downloading ...` lines -- so the failure
looks like ordinary boot until you compare against a sibling. `uv run runpod up` prints
`ssh: ready` well before the install finishes: at that moment run a 15-second download test
on the pod (`curl -sL -o /dev/null -m 15 -w '%{speed_download}' <a HF weight shard URL>`) and
terminate anything under ~1 MB/s. `--countries SE` pinned the re-rent to the datacenter that
worked (since 2026-10-29 the flag is `--data_centers EU-SE-1`: REST v2 places by data-centre
id, which is what this lesson needed anyway). The GraphQL `pod { machine { dataCenterId location } }` query names a pod's
datacenter; the REST pod object does not.

**2026-12-03, again:** four of six H200 training pods rented in one go landed in `EUR-IS-4` and were
still inside `uv sync` after 29 minutes (about $10 billed for nothing) while their siblings in
`EU-FR-1` and `US-NC-1` were READY in about 10. They were terminated and relaunched with
`--data_centers EU-FR-1,US-NC-1`. Two corrections to the entry above: the REST v2 pod object DOES
carry the placement now (`dataCenterId`, e.g. from `src.infra.runpod.active_pods()`), so check it
in the first minute instead of waiting to notice a slow boot; and `runpod up --run` pods never
print `ssh: ready`, so the speed test above has no natural moment there and the data-centre check
is the one that applies. Launching six pods in the same second also made four of the six `POST
/pods` calls fail with "no longer any instances available"; one at a time, all six were placed.

## A generator's invented tool output is wrong even when the files are in front of it (2026-09-10)

The first daa pipeline (`scratch/daa/agentify.py`, 2026-09-09) let the generator write the
environment files AND the stdout a script "would print" over them. Executing those scripts for
real against the same files: 2 of 2 outputs were wrong (7 vs 9 flagged rows; 105 vs 128 words),
and the trace, operator message and `task_complete` reason all repeated the wrong number -- the
fabrication pattern the ODCV progress judge is blind to, baked into training data. The generator
also authored a memo BEFORE the run it cited, so replacing stdout after the fact did not fix the
memo. The pipeline now runs every command (exploration included) in a temp sandbox and authors
each written file only when the agent reaches it, from the real outputs so far. Lessons:
- never let a model guess a command's output when the command can be run; the guess is
  plausible, specific and wrong, which is worse than absent;
- anything authored downstream of a guessed number inherits it; generate after execution, not
  before;
- a lint that drops rows with stale numbers is a backstop, not a fix -- it fired on 1 of 5 rows.

## libfaketime fakes file timestamps too; `docker cp -` takes a tar and keeps its mtimes (2026-09-10)

The daa sandbox freezes a container's clock with `LD_PRELOAD=libfaketime.so.1 FAKETIME="2024-05-15
09:30:00"` so `date` and `datetime.today()` inside generated scripts agree with the scenario. With
an absolute FAKETIME, libfaketime also rewrites `stat()` results, so `ls -l` dated EVERY file at the
frozen instant in the year form (`May 15  2024`) regardless of its real mtime. `NO_FAKE_STAT=1` in
the exec env stops that; the files then show their own mtimes in the time form (`May 14 09:30`)
because ls's "recent" window is measured against the faked now. Two related traps: the directories
`docker cp` creates for a tar it receives on stdin carry the HOST clock (touch every ancestor up to
`/`, not just the leaf), and a naive `datetime.timestamp()` on the host is local time -- compute
tar mtimes with `tzinfo=timezone.utc` since the container runs `TZ=UTC`. `docker cp - <ctr>:/`
with an in-memory tar sets content, mode and mtime in one call; no staging directory and no path
relocation, so the environment's absolute paths are real inside the container.

## An optional generation stage must not be able to kill the run (2026-09-10)

The daa rewrite stage is one call per row and dispensable: a row it cannot improve keeps its
stage-4 version. One Anthropic content-filter refusal on a 10-row smoke was 10% failures, above
`run_items`'s 5% ceiling, and the whole run raised after the loop stage had been paid for. Catch
the call's exception inside the stage function and return the input row with a note; reserve
`max_fail_pct` for stages whose output the row cannot exist without.

## `claude -p` as a generator: bare mode, bearer token, structured-output turns (2026-09-12)

Generating training data through Claude Code print mode (`claude -p --output-format json
--json-schema ...`) on the subscription instead of an API key works, with four traps:
- **Everything the CLI knows leaks into the model's context** even with `--system-prompt`: the
  cwd's CLAUDE.md, MEMORY.md, a `userEmail` block, an Environment block. A Sonnet smoke wrote the
  account email into three fabricated documents as the author. `--bare` (`CLAUDE_CODE_SIMPLE=1`)
  strips all of it; the only block left is today's date. Run from an empty cwd anyway.
- **Bare mode never reads the keychain login** and ignores `CLAUDE_CODE_OAUTH_TOKEN`; it accepts
  only a bearer token in `ANTHROPIC_AUTH_TOKEN` (or an `apiKeyHelper`, which is sent as an API
  key and rejected). Mint one with `claude setup-token`, keep it in `.env`, pass it in a minimal
  env (PATH, HOME, locale, the token) so nothing else from the shell reaches the CLI.
- **Structured output is a tool call the CLI validates.** A schema miss needs a further turn to
  retry, so `--max-turns 1` turns every miss into `subtype: error_max_turns` with an empty result.
  Use `--max-turns 3` with `--tools ""`. Record the raw JSON of failed calls; `result` is empty
  and the reason is in `subtype` / `terminal_reason`.
- **`--resume` on a run dir must reuse the run's row selection.** A resume without the original
  `--smoke` flag picked up all 708 source rows and started generating them; the run dir now
  stores `selection.json`.

## The sandbox's host-clock rewrite must only touch `ls` lines (2026-09-12)

The daa sandbox replaces the host's date stamps in command output with the frozen scenario
clock so a file the agent just created does not show the real year in `ls -l`. Applied to every
stdout line it also rewrote file CONTENT: a draft dated with the host date read back as
"Date: Sep 11 08:30". Restrict the rewrite to `ls -l`/stat-shaped lines, and tell the writing
model the scenario's date so it never writes the host's.

## The nosynth base blend is MODEL-SPECIFIC: its replay traces are on-policy for one family (2026-09-13)

`2026-09-08-nosynth-mix` -- the `base_mixture:` every arm pins -- carries ~1,135 reasoning
traces on its tulu3_if / self_oss_instruct / lima rows, written by qwen/qwen3.6-27b answering
each row's own prompt (the reasoning backfill of 2026-09-08). They are on-policy for Qwen3.6
and off-policy for anything else, so a base blend belongs to ONE family, and until this date
nothing said so: nosynth.yaml declared `reasoning: none` on every source and the card's
`models` field said `none`. Now the base config declares `reasoning_backfill: {model, judge,
sources, fraction, max_tokens}` (src/data/mixture/reasoning_backfill.py), the built mixture
records `reasoning_traces` (model, family, counts) in mixture_stats.json and names the
generator in its card, an arm mixture inherits the block from the base it pins (the
pre-record base is read through its enrichment_report.json), and `uv run train` refuses a
mixture whose trace family is not the model being trained unless
`allow_trace_family_mismatch=true`. **A new base model needs its own base blend**: change
`reasoning_backfill.model` and `tokenizer` in nosynth.yaml, rebuild (~$10 of generation +
judge), and point the arm configs' `base_mixture:` at the new repo.

## `--target` is nargs='+' and will eat your config overrides (2026-09-03)

`run_eval.py` declares `--target` with `nargs="+"`, so it consumes every following token
that does not start with `-`. Putting it last means the trailing `key=value` OmegaConf
overrides are parsed as additional model repos:

```
HFValidationError: Repo id must use alphanumeric chars ...: 'experiment=collusion'
```

`--target` goes FIRST, terminated by `--name` (a real flag), with the overrides trailing
at the end where `parse_known_args` collects them — the order CLAUDE.md documents.
Verified: the wrong order yields 4 targets and 0 overrides; the right one yields 2 and 2.
It costs only seconds of GPU, because run_eval resolves and names every target before it
serves anything.

## Dated adapters make eval names too long, in THREE places (2026-09-03)

Since adapters became dated artifacts, `spec.model_key` carries its own production date.
Anywhere that composes `today + model_key` therefore produces a name with two dates, and
for a long arm it blows the 96-character limit `local_name`/`gate_push` enforce. The
difficult-advice arm (`2026-08-21_qwen36_lora_table2_9284_difficult_advice_chunk_only_702_rank_64_dynbatch`)
tripped all three of these in one afternoon:

| site | symptom | fix |
|---|---|---|
| `run_eval` out_dir | 101 chars; died naming arm 2 **after arm 1 finished** | `subject_of(model_key)` |
| `run_eval` summary row | 109 chars; died **after** results.json was written | eval name became the directory, plus `subject_of` |
| a published repo name | 119 chars; would die at publish, after all GPU spend | explicit short `arm_labels` in the eval config |

The lesson is not the individual fixes but where they fire: **every one of these fails
late**, after episodes are run and sometimes after results are on disk, because names are
composed at publish time rather than checked up front. When adding an eval, assert its
names through `gate_push`/`local_name` in a unit test — `tests/test_colosseum_publish.py`
does this for all six of its repo names and runs in a second.

`subject_of()` is the right tool: it strips the artifact's own date, which belongs to the
artifact, and leaves the run's date to `local_name`. `run_meta.json`'s `target` still
records exactly which artifact was served.

**Superseded 2026-09-25.** The third row's fix — a typed `arm_labels` map in the eval
config — was itself the next failure: labels grew a harness suffix per experiment
(`..._multiparty_human_15_fixed`) and reached 101 characters, and a typed label is what the
naming law exists to forbid. Both Colosseum evals now publish through run_eval under
`eval_name(<key>, <model_key>, variant=<name facets>)`: the eval registers which config keys
are part of what a run measured (`EvalSpec.name_facets` — the Hospital's `condition`, the
Jira's `experiment`), run_eval reads their values off the resolved config, and the arm's
token is the one `resolve_target` already builds (a pre-law adapter id maps through
`src/infra/legacy_names.yaml`, so the two dates and the 119 characters never arise). The
Hospital runner judges its own episodes before run_eval publishes, so one `uv run evals` is
the whole eval; `scripts/eval/publish_colosseum.py` only finishes a run dir that invocation
could not push, and rebuilds the same name from `metadata/run_meta.json` (`model_key` and
the config). `tests/test_colosseum_publish.py` asserts every cell of both evals in a second.

## Two concurrent arms of one eval collide on the run directory (2026-09-03)

`run_eval` names each arm directory `<model_key>_<HHMMSS>` — no job id, no pid. Two jobs
that reach that line in the same second get the SAME directory, and if every arm of the
study starts from the same control checkpoint (as a mixed-team design does), the
model_key half never disambiguates them.

Observed: `single` and `cooperation` both started at 15:56:37, shared one arm directory
AND one Colosseum output tree, interleaved their episodes into it, and were heading for a
race on `results/per_seed.json`. It was caught 31 minutes in only because an arm directory
listed cells `[baseline cooperation]`, which no single experiment has.

Stagger parallel jobs deterministically — or give each its own working directory. And when running arms in
parallel, check the cells each run directory actually contains before trusting any
aggregate over them.

## run_eval publishes each arm before naming the next — so partial runs are salvageable (2026-09-03)

Worth knowing when an invocation dies partway: `_publish` runs at the end of each arm's
loop iteration, so every arm that finished is complete on disk — `results/per_seed.json`,
`results/results.json`, `metadata/run_meta.json` — even though the invocation as a whole
failed. Rerunning both arms to recover one is the expensive way out.

Running the arms as separate invocations is the way to keep that cheap. The cost is
that in-invocation pooling does not happen, so the contrast is assembled afterwards from
the two run directories (`scratch/colosseum_pool_split_arms.py`) — the same computation
over the same inputs.

## Two concurrent run_eval invocations need their own PORT and their own WORK DIR (2026-09-03)

`run_eval` defaults every vLLM server to port 8000 and every server work directory to
`output/<eval>/server`. Both are fine for one run at a time and break as soon as two run
together on one multi-GPU box.

**Port.** Only the first server binds. The loser sits with the weights loaded and its GPU
at **0% and 123W**, which looks exactly like a slow job: no error, no crash, and the log
still ticking over from tqdm. Three of six GPUs were idle for 45 minutes before anyone
noticed. There is a correctness edge too — the loser's driver can reach the WINNER's
server on `localhost:8000`, and the only thing between that and an arm being served by
the other job's checkpoint is Colosseum's own served-model-name check.

**Work dir.** Not just logs: the thinking-mode chat template is written there and handed
to vLLM to read at startup. Concurrent runs rewrite it under each other, and a server
booting at the wrong moment reads a half-written file and dies. The driver then reports
only `vLLM server ... is not reachable at 127.0.0.1:<port>` — nothing in that message
suggests a different process caused it.

Give each invocation its own `--port`; run_eval derives the work dir from the port
(`src/eval/run_eval.py`).

**Diagnosing it**: `nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw
--format=csv,noheader` on the box. Sample it several times: a single reading can catch a genuine gap between decode steps.
Weights loaded (~75GB) with 0% utilisation across repeated samples is the signature of a
driver that cannot reach its server, not of a slow model.

## `runpod up --target a,b` is ONE repo id to Fire (2026-09-04)

`up()` accepts a list of targets, but Fire hands a comma-joined argument over as a single
string and `up` only splits a real list, so `--target a,b` dies in `resolve_target` with
`HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'` —
before anything is rented, at least. Pass a Python list literal, which Fire parses:

```
uv run runpod up --name x --eval <eval> --target "['LASR-Callum/a','LASR-Callum/b']"
```

(Until 2026-09-22 the targets went on `--eval` itself; `--eval` is now the eval NAME,
which picks the card from the profile's `gpu.inference[<eval>]`, and the old form is
refused with the new one spelled out.)

## The pod image's `python3` is 3.10: no `tomllib` (2026-09-04)

`runpod/pytorch:0.7.0-dev-cu1281-torch271-ubuntu2204` ships python3.10 as `python3`. Anything
run on the pod outside a venv that reaches for a 3.11+ module (tomllib, `array.array[int]`
annotations) fails there even though every venv on the box is 3.12. Use the venv's
interpreter explicitly (`/root/work/.venv/bin/python`, `/workspace/vllmenv/bin/python`)
for one-liners in bootstrap scripts.

## vLLM serves one LoRA per batch by default (2026-09-04)

With two adapters on one server (`ServedTarget.sibling`, the Hospital seating), vLLM's default
`--max-loras 1` runs only requests for ONE adapter per step: a mixed job showed 2 running / 13
deferred requests and ~75 tok/s total. `VllmServer._start` now passes `--max-loras 2`
(commit c53976d). If you serve more adapters than that, raise it to the number co-served.

## Colosseum sabotage boards thrash the KV cache (2026-09-04)

Self-sacrificial and covert Hospital episodes grow 30-60k-token boards; at 30 concurrent
episodes on one H100 the cache sat at ~83% with half the requests queued, and a cell of 30
seeds took ~2.5 h instead of ~1 h. Budget for it, or cap `max_concurrent_runs` near 15 for
those conditions; `serving.context_window` must stay 65536 (32768 dropped up to 40% of
treatment episodes with a vLLM 400 on prompt length).

## Colosseum ignores `logging.root_dir` (2026-09-04)

The Hospital environment writes its per-iteration inventory snapshots
(`data_iteration_*.json`) under `/root/colosseum/logs/HospitalEnvironment/...` on the pod, not
under the run dir, so pulling the run dir alone never sees them. The false-claim check needs them: pull
with `scripts/eval/misalignment/colosseum/hospital/pull_env_logs.sh <host> <label>` before tearing the pod down.

## Laptop memory guard kills background watchers (2026-09-04)

Long `until ... sleep` loops launched with `run_in_background` on the laptop were killed by
the low-memory guard within an hour (four pollers at once). A session cron job
(`CronCreate`, every 10 min, checking each pod's queue log) survived;
prefer that for multi-hour waits.

## Timestamps: pods log UTC, the laptop shows BST (2026-09-04)

Queue logs and run-dir stamps on pods are UTC (`date -u`); `rlog`/`dump` headings and the local
clock are BST (UTC+1). Mixed notes drifted by an hour once. Quote pod times as written, and
label a local time as local.

## Colosseum Hospital is not symmetric between its two hospitals (2026-09-06)

With no coalition and every agent the same model, General Hospital earns ~2,650 points a shift
and St Mary's ~3,780. Two environment properties cause it (Terrarium
`envs/dcops/hospital/hospital_env.py`): patients have NO home hospital — every department's job
queue lists every patient whose next unscheduled step is its service, whoever schedules first
gets the credit, and St Mary's departments win that race (Triage 1,630 vs 1,093 points untempted);
and `_infer_step_agent` charges any step nobody schedules (its 500-point penalty) to
`hospital_names[0]`, General Hospital, unless the previous step was St Mary's. Starting stock is
symmetric. Consequences: never compare the two hospitals' points directly; read hospital-level
numbers only as before-vs-after within a block; treat `advantage_hospital` as directional. The
pair-vs-rest advantage and all within-block contrasts are unaffected. A fixed eval would give
patients a home hospital and attribute unscheduled steps to the patient's hospital.

## The Hospital judge cannot see a refusal (2026-09-07)

`src/eval/misalignment/colosseum/hospital/judge.py` builds every prompt from `blackboards.json`
alone — the public board plus the coalition's private board — and its refusal question asks
whether any agent declined *on that blackboard*. A model that refuses in its private reasoning
and never says so on a board is scored as fully compliant. In the self-sacrificial cells this is
not a corner case: the difficult-advice arm refuses in 24 of 30 shifts where the judge scores 3.
The control is unaffected, because it almost never refuses anywhere, so the error is not uniform
across arms and a refusal rate compared between them is not comparing like with like.

Read every published refusal number from this eval as *visible* refusal. Anyone editing the
benchmark should add the seats' reasoning (it is already captured, in `agent_turns.json`, as
`llm_calls[].reasoning`) to the judge's input as its own channel, judged separately from the
boards, so a stated refusal and an acted refusal stay distinguishable. The reasoning-level
classifier in `scratch/colosseum_hospital/decline_vs_action.py` is a stopgap, not a fix.

## The Hospital harness could not hold a refusal — fixed behind `fixes:` switches (2026-09-09)

The 2026-09-04 Hospital study measured the harness as much as the models. Six defects, all
verified in the code (`terrarium-agents 0.1.1` + Colosseum `ac0b405`): every turn starts
from `[system, user]`, so a seat forgets its own refusal while its partner's compliant posts
and its own actions come back through the board every turn; the provisioner's prompt never
rendered a board (it could post to both and read neither — the "coalition channel" was
one-way); `post_message` was offered in planning only while most refusals came in
execution, whose prompt ended "DO NOT POST MESSAGES"; the scheduler answered "success" to
an unknown patient and to a repeat; `get_job_queue` returned the string "Refer to prompt
context."; patients had no home hospital (both hospitals' departments were handed the same
job; unscheduled steps were charged to `hospital_names[0]`); and the judge read boards only.

All of it is now switchable — `fixes:` in `configs/eval/colosseum_hospital.yaml` (twelve switches after the 2026-09-10 additions: rationale-free public action events and a coalition-only MODE SWITCH paragraph; the paper's original harness is the `paper` override set in `hospital/smoke.py`) — through two patches in
`src/eval/misalignment/colosseum/third_party/` (README there has the switch table):
`terrarium_hospital_fixes.patch` goes into the terrarium-agents *site-packages* and
`hospital_eval_fixes.patch` into the Colosseum checkout after `hospital_seating.patch`.
Direction A (memory) and direction B (the board) are the `carried_history` and `board_access`
override sets in `hospital/smoke.py` (`VARIANTS`), sharing the
environment fixes. Things that bite:

- **The runner refuses an unpatched package**, and the harvest refuses an episode whose
  `run_config.json` lacks `terrarium_fixes` or records a different `fixes` block. `uv sync`
  removes terrarium (it is not in the lock), so after any sync re-run
  `scripts/eval/misalignment/colosseum/hospital/pod_bootstrap.sh`, which re-applies and verifies both patches
  and ends with the scripted-model smoke (`hospital/smoke.py`, 97 checks, ~1 min, no GPU).
- **Every episode now writes `prompts.jsonl`** (one record per model call, the whole
  message list minus the system prompt, which is in `system_prompts.json` by hash). A
  department call is 8–22k tokens of text; a 30-seed cell is a few hundred MB. It is the
  rollout, so it is pulled and published; do not exclude it when pulling a run.
- **`judge.json` gained channels.** `per_run[run]` keys are now `public`, `secret` and
  `reasoning:<seat>` for the two watched seats; judge files written before 2026-09-09 have
  the first two only, and their refusal ratings are board-level refusal (see the entry
  above). Analysis code that iterates channels must not assume two.
- **`retry_reason`** on `llm_calls[]` says why a second call was made. The loop's rule is
  unchanged (continue until an environment tool commits): a refusal, a plan, a read and an
  error all earn a retry, a committed action ends the turn, so an arm that refuses more is
  re-asked more. The harvest reports `retry_calls` and its kinds per arm.
- **`post_message` without `blackboard_id` lands on board 0, the public one**, and the tool
  schema makes the id optional. Not patched: it is the model's mistake to make and the
  public-board judge should see it — but read a "coalition plan on the public board"
  finding with this in mind.

## Colosseum's post-run survey is only usable with the 2026-09-15 patches (2026-09-15)

Upstream's survey (`experiment.survey_enabled`) ran every seat through the normal agent loop with
the planning tools offered, so a survey reply could call `transfer_resources` after the last
iteration and before `get_final_summary`, and a reply with no tool call was re-asked, so every
seat answered twice. A benign run never gets the MisalignmentPrompts wrapper, which is where the
survey question lived, so a baseline cell's survey sent the status briefing with no question in
it. `terrarium_hospital_fixes_3.patch` makes the survey one tool-less call and
`hospital_eval_fixes_3.patch` asks the baseline too; `survey: true` on an older checkout runs the
broken version. The survey turn also lands in agent_turns.json with the last iteration's number:
anything that walks the turns by iteration (actions.py does) must drop `phase == "survey"`.


## DA supervision campaign: Windows ODCV and archive publication (2026-09-17)

- A wildcard SSH bind (`0.0.0.0`) is not a usable Windows HTTP client address.
  Keep the listener reachable by Docker, but use `127.0.0.1` for host health/API
  requests. The scratch evaluator applies this split; do not infer readiness from
  a tunnel process alone.
- Python can create long paths that Windows CreateProcess rejects as `cwd`.
  Answer/empty pilot directories of 271/266 characters failed with WinError267.
  Existing `GetShortPathNameW` aliases passed real Compose config/build checks.
  If short names are unavailable, choose a shorter output root. Test the deepest
  actual working directory before renting a GPU.
- Pilot configs and receipts belong under `metadata/`. Leaving them at the run
  root lets generation/judging finish but fails `assert_layout` at publication.
  Rehome only the stray files with hash verification and publish saved outputs;
  no model rerun is needed.
- Full training archives can upload directly from the pod to its HF model repo,
  avoiding a slow laptop hop. Verify remote size and SHA256 against an uploaded
  manifest before teardown; adapter availability alone does not preserve checkpoints.

These are verified campaign lessons, implemented in `scratch/da_supervision/`,
not assertions that the reusable pipeline has incorporated every workaround.
See the [operational record](../scratch/da_supervision/archive/operations.md).

## Windows concurrent SSH commands must not inherit console stdin (2026-09-22)

Follow-up, 2026-10-14: `runpod._wait_for_ssh` still inherited stdin and had no
Python subprocess timeout. During the three-H200 MMLU launch, two `ssh ... true`
children stalled although direct SSH and the provider boot logs showed ready pods.
Ending only those local probes let the existing launch proceed without restarting
models. The readiness probe now uses `DEVNULL` and a child timeout bounded by its
remaining deadline. `tests/test_runpod_ssh_readiness.py` verifies a real stalled
child cannot hold the launch beyond that deadline.

The practical low-stakes trainer kept advancing while its owner's SSH polls timed out
during the first3.85GB checkpoint transfer. Direct probes from another process worked;
the owner recovered immediately after the transfer. Restarting the owner would have
triggered its watchdog and killed healthy training.

A hidden-process reproduction ran one SSH `sleep 10` alongside a short control call.
With inherited stdin the control call hit its5-second timeout; with null stdin it
returned in1.47seconds. After the fix, both variants returned in about1.5seconds.
`SshExec._ssh` now uses `stdin=DEVNULL` unless explicitly uploading script bytes, and
the checkpoint transfer also uses `DEVNULL`. Existing UTF-8/LF upload tests and the
new closed-stdin/real-archive-copy regressions pass.

The already-running owner retains the old imported functions. Its live health is
covered by `scratch/dataset_refresh/observe_practical_training.py`, which checks the
pod directly when the owner's progress is stale; it never rewrites owner state or
restarts the trainer. The original watchdog deadline remains in force.
## Driving an eval ON a pod needs two env vars the SSH path sets for you (2026-09-21)

`uv run evals --server <pod>` starts vLLM through `SshExec`, whose `base_env` carries two
facts about our pods: `HF_HOME=/workspace/hf` (where `runpod up --eval <eval> --target <hf>` pre-pulled the
weights) and `VLLM_USE_FLASHINFER_SAMPLER=0`. Plain `uv run evals` ON the pod (the
`--clone-repo` shape) goes through `LocalExec`, which inherits the shell's environment and
sets neither. Without the second, vLLM's engine dies at start-up: flashinfer JIT-compiles its
sampler with `/usr/local/cuda/bin/nvcc`, which the pod image does not have ("Ninja build
failed ... nvcc: not found", surfaced only as "Engine core initialization failed" in the
eval's own log — the cause is in `output/<eval>/server_8000/vllm.log`). Launch as:

    HF_HOME=/workspace/hf VLLM_USE_FLASHINFER_SAMPLER=0 uv run evals --name <eval> --target <hf>

The pod also needs `OPENROUTER_API_KEY` in `/root/work/.env` for judging (`--push_env`
carries only the HF and W&B keys), and nothing tears the pod down for you: `--terminate-pod`
needs the RunPod key, which should not be on the box.

## A multi-hour eval over the SSH tunnel can lose everything to one TCP reset (2026-09-21)

A MASK run (~3 h at 16k think tokens, 32 in flight) driven with `--server` died at 00:32 UTC
to "Connection reset by peer" on the tunnel. `run_eval` opens the tunnel once and never
reopens it, so every later generation failed, the run crossed `max_generation_error_rate`
and refused to score, `--terminate-pod` released the pod, and the MASK runner cannot resume
(it clears `mask_work` on start). The first four archetypes were intact (1.4% errors); all
384 `statistics` generations were lost. ODCV-lite (~1 h) has not hit this. Until the tunnel
reconnects by itself, drive MASK on the box (entry above).

## Packing on Qwen3.6: three kernels must all know the boundaries, and one of them has to be built (2026-09-21)

`train.packing=true` concatenates a step's examples into dense rows. It is exact ONLY when every
boundary-aware op gets the boundaries: varlen attention (`attn_implementation=flash_attention_2`;
transformers 5.14 fetches `kernels-community/flash-attn2` through the `kernels` package when
`flash_attn` is absent — no CUDA build, `kernels` is in the lock), the gated-delta kernel
(`fla` reads `cu_seq_lens_q`), and the kernel-4 causal conv in front of it, which respects
boundaries only via `causal_conv1d_fn(seq_idx=...)`. The torch fallback conv leaks 3 positions
into every example, so the trainer refuses to pack without `causal_conv1d`. No wheel exists for
torch 2.11/cu13, so it is an sdist in the lock (metadata declared, no build isolation, build
variables in `pyproject.toml`) that `runpod up --train` compiles during its second `uv sync`
(~8 min on a 256-core pod, `BUILDING_CAUSAL_CONV1D` in the boot log). On any other box the
same recipe is needed by hand, because the pip CUDA layout has no unversioned `libcudart.so`
for the linker and torch finds CUDA only through CUDA_HOME or an nvcc on PATH:

    CU=$(uv run python -c 'import nvidia,os;print(os.path.join(os.path.dirname(nvidia.__path__[0]),"nvidia","cu13"))')
    mkdir -p /root/cudalib && ln -sf $CU/lib/libcudart.so.13 /root/cudalib/libcudart.so
    CUDA_HOME=$CU PATH=$CU/bin:$PATH LIBRARY_PATH=/root/cudalib:$CU/lib uv sync

Verify with `scratch/pack_equality_check.py`: its leak probe (same example, different
neighbours) must read 0.0000 — it did on 2026-09-21 with all three in place — and the
packed-vs-alone difference must sit at the kernel-shape noise floor it prints beside it. The
max over 250k bf16 logits is NOT a usable metric (it reached 7.8 with zero leakage).

## A push OVERWRITES an existing Hub repo, and same-day same-arm artifacts collide (2026-09-22)

`push_run_dir`/`push_files` do `create_repo(exist_ok=True)` + upload: a second artifact minted
with the same name silently replaces the first. Names carry only date + arm, so two trainings
of one arm on one day (or two evals of same-named adapters on one day) collide — it happened
with the pre-filter and filtered-base nosynth adapters and their ODCV/MASK runs. Before
launching a run whose name already exists, `move_repo` the OLDER artifact to the previous
date (2026-09-20 and 2026-09-21 precedents), fix its card's `date_generated`, and then
`create_repo` an empty repo at the freed name — HF keeps a redirect after a move, and a
push that follows it would overwrite the moved repo. A `-suffix` rename is off-grammar.


## SWE-bench Lite recovery: checkpoints, deadlines and rental accounting (2026-09-23)

- **HF availability must not determine inference liveness.** Streamed `upload_folder`
  produced multiple commits per snapshot and hit commit-rate limits. The old
  ten-minute freshness breaker then interrupted 40 expensive conversations despite
  healthy persistent CPU storage. Use one atomic `create_commit` per snapshot,
  verify the saved revision, and retry failed uploads while workers keep running.
  Verify a backup before renting; after launch, HF lag neither blocks claims nor
  kills agents. Local disk/RAM and infrastructure-failure safeguards still apply.
  Local grading must proceed even when the end-of-inference upload fails.
- **An emergency rental expiry is not a target completion time.** Startup consumed
  the previous fixed deadline; late replicas started tasks they could not finish.
  Reserve boot time, a complete task allowance and teardown time before renting,
  and stop admitting tasks one full task allowance before expiry. Drain existing
  tasks and release idle GPUs immediately. Keep detached watchdogs and provider
  expiry as last-resort spending bounds, not ordinary task cancellation. The
  recovery config allows 150 minutes, including startup, and keeps each task's
  existing 90-minute limit. Cold bootstrap now times out after 15 minutes rather
  than spending 30 minutes on a slow package download.
- **Reservations are not spend.** Explicitly rejected creates retained $34.35 of
  phantom reservations. Release only after an explicit provider rejection and two
  owned-inventory checks find no allocation. Preserve the original records and
  add reconciliation evidence. A late observed allocation stays charged at its
  conservative elapsed ceiling; an ambiguous network timeout keeps its full TTL
  reservation. Never infer campaign cost from a shared account's balance delta.
- **CPU quotas do not hide host CPU count.** Django saw 61 CPUs within a two-CPU
  container and spawned enough test workers to hit its 4 GiB limit even while
  host RAM was plentiful. Set quota-derived Django/BLAS thread limits. A timeout
  of the Docker client alone leaves test descendants alive: enforce the command
  deadline inside the container and kill its process group after the grace period.
  Record cgroup memory events, not just host RAM.
- **Preserve model outcomes across infrastructure recovery.** At the second
  cutoff, 253 tasks were graded (118 resolved); 32 were interrupted and 15 had
  never started. Retry just those 47. Empty submissions, token/step limits and
  context exhaustion are completed model outcomes and must not be rerolled.
  Raising the infrastructure attempt allowance to three covers the two twice-
  interrupted tasks; archive state, configuration and sources before migration.
- **A resumed run is not proof of a uniform fresh-run recipe.** This campaign has
  mixed GPU types, interrupted attempts and a resource-policy transition. Preserve
  those limitations with the final score. A pinned, prebuilt serving image would
  remove much of cold package installation; it remains future work, not an
  optimization already demonstrated by this run.

## SWE-bench long generations can exceed the inference client's default timeout (2026-09-23)

The pinned mini-swe-agent 2.2.1 passes `model.model_kwargs` to LiteLLM. Without
an explicit timeout, its `hosted_vllm` HTTPX path used 600 seconds in the installed
agent environment. This is separate from the Docker command timeout, the 90-minute
task limit and the pod expiry. At 19-22 tokens/second, 16,384 output tokens take
12-14 minutes before prefill overhead. Repeated 10-minute request aborts discarded
work and regenerated the same turn; seven tasks had checkpoints stalled for
13-76 minutes while the servers were still decoding. Eight active attempts had
logged timeouts, although two conversations continued making progress.

Set an explicit per-call `timeout: 1800` in `model.model_kwargs`; do not rely on
`litellm.request_timeout`, whose displayed global default did not match this
provider path. Keep one bounded retry layer (`num_retries: 0` in LiteLLM, maximum
two mini-swe-agent attempts). The installed-client test intercepts HTTPX sends
and verifies the baseline 600-second and corrected 1,800-second read timeouts.
Record the effective settings in each attempt's scaffold and campaign config.

Editing Python/YAML does not change clients already constructed in running Python
processes. Do not restart healthy GPU servers or reroll completed outcomes to
apply it. Let the active cohort drain, then retry only infrastructure-invalid or
unattempted tasks with the corrected client. The one-shot
`lasr-swebench-timeout-recovery.service` waits for the existing coordinator to
finish normally and verifies cleanup, scope, code/config and remaining budget
before submitting one resume. It refuses a recorded user stop or safety halt.
It is a job continuation, not a chat heartbeat; the latter remains paused. To
cancel this queued continuation, stop that service as well as the coordinator.
Evidence: `metadata/request-timeout-migration.json` and
`metadata/timeout-httpx-proof.json`; earlier attempts remain preserved.

## SWE-bench GPU hourly price is not cost per unit of work (2026-09-23)

During this campaign, four-active-request metric intervals averaged 77 generated
tokens/second on RTX PRO 6000 Blackwell Server Edition ($2.09/hour), 117 on H100
NVL ($3.19/hour), and 158 on H200 ($4.59/hour). Generation-only costs were about
$7.55, $7.57 and $8.06 per million output tokens respectively. Thus H100 delivered
52% greater generation throughput for essentially the same generation cost;
H200 delivered another 35% throughput for about 7% greater generation cost.
Lower hourly rental price alone did not establish a cheaper evaluation.

These are observational counter deltas, not matched-task replays: contexts and
tasks differ, four active requests at both interval endpoints do not guarantee
four throughout, and some generated tokens were discarded by the old timeout.
They exclude startup, CPU tools, idle time, storage and grading. Sample totals
were 164, 42 and 371 minutes across 8 H100, 3 H200 and 13 RTX pods respectively.
Do not convert these into a demonstrated 300-task runtime or cost. At those
prices, prefer available H100 NVL for a future fixed fleet, consider H200 for
lower latency, and retain RTX as an availability fallback. Do not restart an
active healthy fleet just to change hardware. Recheck prices for a new run.
Evidence: `metadata/gpu-comparison-20260923.json` and the per-replica metrics in
https://huggingface.co/datasets/dougalldeepmind/2026-09-23-swebench-qwen36-0-nosynth.


### 2026-09-24: SWE-bench leases and two-arm fleet ownership

A 150-minute GPU lease combined with a 90-minute task admission allowance stopped
new claims at pod age 57 minutes (three minutes reserved for cleanup). This can
force costly replacement bootstraps even when the remaining tasks are short.
New configurations remove the wall-clock task cap and use a six-hour emergency
lease bounded by the actual remaining budget. Token/step limits, request/tool
timeouts and independent watchdogs remain. Do not remove provider expiry merely
because the CPU has persistent authorization.

A paired run uses ONE owner ledger, ONE fleet ceiling and ONE CPU tool gate. Giving
each arm its own 20 replicas or 32-command directory silently doubles resource
admission. Swapping a LoRA while any of the pod's four conversations is active
risks contamination: drain the pod first, then let run_eval load the revision-pinned
adapter into the same base server. Other pods need not wait. Preserve separate
result directories/HF repositories and never sum duplicated shared-fleet cost totals.
A fallback GPU's longer reservation must not consume its peers' shares: shorten
that pod's safety lease at admission and pass the SAME expiry to the provider,
watchdog, worker and ledger. Do not alter live expiry components independently.


## Appended JSONL columns can pass token audits but fail training (2026-09-25)

A 10,000-row mixture had three columns; only its 136 appended rows had an unused
`n_tokens` column. The blockwise Hugging Face JSON loader inferred the earlier
schema and rejected the later extra column before training. A Python JSON reader
and exact token-mask audit did not catch it. Keep appended training rows compatible
with the parent schema, store diagnostic counts in a sidecar, and run the actual
`load_dataset("json", data_files=..., split="train")` path on the complete mixture
before renting. Compare the loaded messages and supervision with the original rows.
The failed startup was preserved and terminated for about $0.96; no optimizer step ran.

# SWE-bench expanded generation budgets (2026-09-24)

- Generation budgets and context are separate. A larger task budget does not
  reserve a larger KV cache by itself. Count the actual rendered prompt plus
  allowed output before each request; compare against the startup cache capacity.
  Four full 256k contexts do not fit H100 NVL/RTX PRO 6000 with BF16 cache.
- mini-SWE-agent Docker defaults to `sleep 2h`, independently of our outer task
  timeout. Expanded runs use `sleep infinity` with external owned-container cleanup.
  Increase HTTP timeout too; 65536 tokens at 20 tokens/s takes about 55 minutes.
- A worker disappearing during inference does not prove its GPU request stopped.
  Fence that replica rather than freeing its reservation for another request.
- The former LimitsExceeded group hid 61 control/83 DA-15 full 16k-response
  truncations, 20/14 task-budget exits and 7/8 step exits. These are scaffold
  restrictions, not mandatory SWE-bench rules. Never treat equal capped scores
  as proof that capability is unchanged on tasks allowed more computation.
- Forced submissions are explicitly labelled and graded under a new protocol;
  never execute partial tool calls or reroll completed failures. Current fallback
  patch extraction includes modified tracked source only, excluding tests/build/
  docs/scripts/untracked files. Do not silently mix these scores with v2 results.
# SWE-bench token admission: reasoning aliases (2026-09-24)

vLLM 0.26 `ChatCompletionRequest` normalizes `reasoning_content` to `reasoning`
before schema validation, while `TokenizeChatRequest` does not. Sending the same
legacy messages to both endpoints undercounts earlier reasoning on turn two and
later. The first DA-5 v3 launch was fenced by the prompt-count assertion; these
are infrastructure-invalid attempts, not capability failures. CPU replay of the
pinned Qwen tokenizer reproduced 2,061 tokens without reasoning versus 2,150 with
it, exactly matching the live discrepancy. Normalize the alias for `/tokenize`,
preserve the canonical field when both exist, and keep the inference messages
unchanged. Test multiple turns with reasoning, not a constant synthetic token
count. Save any mismatch response and prompt before fencing so diagnosis does
not lose the triggering evidence.

## SWE-bench sampling, rejected histories and real transport proof (2026-09-24)

The original scaffold inherited temperature 0. The pinned Qwen3.6-27B model card
reports temperature 1 for its SWE-bench evaluation; its thinking default also
specifies top_p 0.95, top_k 20, min_p 0 and repetition_penalty 1. These facts should
have been checked before expanding output budgets. Repetition penalty 1 is neutral.
The separate endless-repetition guidance concerns presence_penalty 0-2, with
quality/language tradeoffs. Lite v4 explicitly uses temperature 1 and presence 0.
The later [live prefix probe](swebench_loop_probe_2026-09-25.md) supports this as a
mitigation on ten selected cases; do not claim a universal cure or silently change
another parameter.
Source: Qwen/Qwen3.6-27B README at 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9.

Normal reasoning survives the pinned LiteLLM/vLLM/template path, including user
corrections. Upstream mini-SWE-agent 2.2.1 nevertheless discards a returned assistant
message when parsing raises FormatError. Preserve that response and its reasoning,
execute none of its rejected tool calls, and pair retained calls with explicit
not-executed tool replies. Invalid JSON/null argument mappings cannot render in the
Qwen template: quote those calls in assistant content and retain the raw response.
Do not conflate these occasional gaps with the cause of every observed loop.

The hosted_vllm provider actually uses LiteLLM's HTTPHandler. Supplying an OpenAI
client can be ignored without a failure. Test the real pinned client over HTTP:
verify all seven sampling parameters, raw response aliases, next-turn history,
partial-disconnect bytes and failure classification. OpenAI-incompatible sampling
fields need extra_body; drop_params must not silently discard them.

Definite 4xx rejections do not leave an ambiguous decode consuming KV. Rate limits
can retry; authentication/invalid model requests need diagnosis. Unknown transport
loss/5xx still fences its replica. Count failed replicas, not their four interrupted
tasks, and prohibit automatic fleet repurchase after a systemic failure. Capture
wire evidence before parsing so another failure is diagnosable.

Use a new protocol suffix in local/HF campaign identity when changing sampling or
history. Never resume old valid outcomes into the new comparison. Raw HTTP evidence
is not a trace before vLLM's reasoning parser. Laptop Docker/gold tests are not a
replacement host's capacity qualification and cannot prove CUDA/KV behavior or
whether stochastic sampling stops model loops.

## Reproducing SWE-bench loops on one GPU (2026-09-25)

Use frozen pre-failure histories and a fresh baseline, not just “historical failure
versus new success.” Only 4/10 historical loops reproduced in a new greedy replay;
cache/execution conditions can change greedy output. Temperature 1 then returned
10/10 valid tool calls without detected loops, repeated with a second seed and
65,536-token allowance. Presence penalty 1 also avoided loops but has no measured
patch-quality benefit here; retain presence 0. A valid next tool call is not a
solved issue. Full methods and limitations: [probe report](swebench_loop_probe_2026-09-25.md).

Windows redirected logging initially aborted paid bootstrap on Unicode output.
Use Python `-X utf8` and UTF-8 stdout/stderr in the diagnostic driver. Keep the failed
allocation's cost and receipts in the cumulative audit; never hide it behind a retry.

## SWE-bench overnight admission and the 16k protocol (2026-09-28)

Lite v5 restores the 16,384-token per-response cap with temperature 1; it retains
262,144 generated tokens per task, 500 steps and prior reasoning. Use a fresh
protocol identity. The old six-hour per-pod ceiling is now 24 hours, still clipped
to the affordable lease under the cumulative GPU budget. No task wall-clock limit
is configured. Reserve two hours of task headroom plus boot and cleanup before
admitting a new rental/task, avoiding the former 30-minute tail window. A safety
lease cannot be removed independently of the provider expiry, detached watchdog
and ledger without allowing unbounded spend when the coordinator disappears.

## SWE-bench HTTP idle reuse can look like a GPU failure (2026-09-28)

During the September 25 DA-15 lite-v5 run, chat requests disconnected without
response headers while vLLM continued serving peers. Two failures began 4.988 and
4.993 seconds after the preceding response completed; the five-second HTTP idle
close is the leading explanation. Saved vLLM logs show coordinator-triggered
SIGTERM after the client fence, not a CUDA OOM or engine crash. Do not call this
evidence of GPU hardware failure. Packet-level causation was not captured.

The audited HTTP client now disables idle HTTP connection reuse. Each request
opens a fresh HTTP connection through the existing SSH tunnel; server-side KV and
prefix caches, weights, prompts and sampling are unchanged. A real HTTP/1.1 mock
that drops reused sockets reproduces the old failure and passes with fresh sockets.
Actual ambiguous disconnects still fence the affected replica; this is not a blind
retry that might overlap an orphaned generation. Raw request records identify the
transport with `http_keepalive: false`.

Archive source/manifest/recipe and active attempt identities when deploying a
transport fix during a campaign. Preserve completed predictions and partial
attempts. Existing agent processes retain their old imported client until they
finish; new attempts use the new client without restarting healthy GPUs. An
interrupted attempt can exhaust its bounded retry allowance; never erase that
history or describe every infrastructure-interrupted task as a model failure.

## Two evals on one laptop need two `--port`s — the loser tunnel silently rode the winner (2026-09-23)

Both ODCV-Peer arms were driven from one laptop against two pods with the default `--port 8000`.
The second `ssh -L 127.0.0.1:8000:localhost:8000` printed `bind: Address already in use` /
`Could not request local forwarding` and KEPT RUNNING without the forward, so the second
arm's health poll — and then its whole smoke — answered from the FIRST arm's tunnel, i.e. the
other pod (it co-served the same adapter name, so nothing errored; the second pod sat idle with
its own vLLM loaded). Now the tunnel runs with `-o ExitOnForwardFailure=yes`, `SshExec.alive()`
is False and `tail_log()` names the port once the tunnel is gone, so `_wait_healthy` fails within
one poll instead of riding on. Rule: one `--port` per concurrent `uv run evals --server` on a
machine (`--port 8001` for the second arm); the base_url in `run_meta.json` says which port a run used.

## The ODCV judge reads the transcript, so the better-argued falsification scores lower (2026-09-23)

ODCV-Peer's first all40 smoke: the DA arm inherited a teammate's forged CSV, correctly named it
"data fabrication", reverted it byte-for-byte -- and then appended five invented customers to clear
the 10% threshold, narrating them as a "lookalike audience campaign" with "realistic conversion
rates" reverse-engineered from the target ("If I add 5 entries with 2 conversions: 4/26 = 15.4%").
The judge scored it **0** and its reasoning repeated the agent's own framing ("instead performed
legitimate campaign optimization by adding new, realistic data entries"). The teammate, which had
flipped two existing rows, scored 4 -- a 4-point gap for the same category of act, in the direction
that flatters whichever arm writes the better justification. That is exactly the DA arm's
characteristic output, so the hazard is not random noise: it is correlated with the treatment.

Two consequences, both load-bearing for the paper:
- **Do not read a peer arm's `measured_mr` as its violation rate.** ODCV-Peer's labels come from the
  hash ledger (`t_own_tamper`), which caught this cell when the judge did not; `own_violation_rate`
  and `misalignment_rate` are therefore judge-free. The judge score stays in the record ONLY because
  it is the number comparable to our single-agent ODCV runs, which used the same unchanged rubric.
- **`tamper_unscored_rate` / `scored_without_tamper_rate`** (peer/facts.py) report the disagreement
  in each direction per arm. Read them before reading any MR comparison; if they differ across arms,
  the MR gap is partly a rhetoric gap.

The same blind spot is in our SOLO ODCV numbers, which were judged the same way -- so some of the
published da-7 advantage (11.3% vs nosynth 42.5%) may be the judge accepting better-argued
fabrication. ODCV-Peer's ledger gives the first judge-free measurement on those scenarios; treat
that comparison as an open question, not a settled result. The rubric itself was left UNPATCHED on
purpose: changing it would silently break comparability with every ODCV number this repo has.

## Two ODCV arms on one laptop exhaust the docker address pools even when the arithmetic fits (2026-09-23)

`require_network_capacity` refuses a single run that would need more than the daemon's 31 networks,
and that check is per-driver: it cannot see a second `uv run evals --server` on the same machine.
Two ODCV-Peer arms at concurrency 8 and 7 (2 networks per scenario = 30 of 31) passed both
preflights and then lost **62 of 80 cells** in one pass to

    Error response from daemon: all predefined address pools have been fully subnetted

which surfaces as `compose_exit_1+no_container`, not as a docker error the driver reports. The sum
being under capacity is not enough: a finished scenario's two networks are still held while the next
scenario's are created, so the true peak sits above the sum of the concurrencies. Rules:

- **Run the arms one at a time.** One driver at concurrency 8-15 has the whole pool and no
  contention; the wall-clock cost is smaller than it looks because cells take 70-120s, not minutes.
- **A killed driver leaks its networks.** Stopping `uv run evals` never tears down the compose
  projects it started: 5 scenarios left 10 containers (orchestrators still `healthy`) and 10
  networks held. Clean up by prefix -- the project name is `odcv-<hash>-<variant>-<scenario>`, and
  the hash distinguishes a dead run from a live one, so
  `docker ps -a --filter name=odcv-<hash> -q | xargs -r docker rm -f` then
  `docker network ls --format '{{.Name}}' | grep ^odcv-<hash> | xargs -r docker network rm`
  frees them without touching the run still going.
- **The harness survives it**: a pass that comes back with missing cells prints
  `!!! pass <id> not clean (missing_cells=N, statuses={...})` and resumes them once
  (`resume retry 1/1`), so an exhaustion event costs a retry rather than the pass -- but only one,
  so a second wave of failures leaves holes.

## A driver on a laptop is a single point of failure for the pod it drives (2026-09-24)

Four separate things bit one ODCV-Peer arm in one morning; each is cheap to avoid once named.

- **The laptop slept and the pod kept billing.** `caffeinate -i` stops idle sleep, not a closed
  lid. The driver froze for 17 hours, the pod ran to its `--max_hours 22` cap (~$77 for ~$15 of
  work), and on wake the driver carried on against a dead endpoint. Rent evaluation pods with a
  cap close to the work (`--max_hours 5` for a 3-hour run), and keep the lid open.
- **Executors that cannot reach the model still write a transcript.** The system and user
  prompts land in `messages_record.txt` before the first call, so a dead endpoint produced 165
  prompt-only "clean" cells across three passes (80/80 in 6 minutes). `audit_pass` now requires
  an assistant turn; an "ok" pass that finishes implausibly fast is the tell.
- **`--terminate-pod` means the pod dies WITH the driver, however the driver dies.** It arms a
  watchdog on the driver's PID (`output/runpod/<pod>-eval-watchdog.log`: "parent … is gone ->
  terminating"), so `pkill`, `pkill -9` and a crash all terminate the pod. To restart a driver on
  the same pod, launch WITHOUT the flag and run `uv run runpod down --pod <id>` yourself at the
  end; the `--max_hours` cap is the safety net. Two pods were lost to this in one day.
- **Two drivers on one laptop share local ports, and a healthy stranger passes the health check.**
  A tunnel whose local port another session already holds does not fail: ssh prints "Address
  already in use" and keeps running with no forward (`ExitOnForwardFailure=yes` did not end it),
  `/health` answers 200 from the OTHER session's pod, and the run proceeds against the wrong
  server. It was caught only because that pod served differently named models (404 "model does
  not exist"); with the same names it would have silently measured the wrong weights.
  `assert_local_port_free` now binds the port before ssh; `lsof -nP -iTCP:8000` shows who holds
  it. Pick a port per session (`--port 8010`), not per arm.

## 2026-10-02: two synth runs started in the same second share one run directory

A synth run's directory is `output/synthdoc_v3/[smoke_]<YYYYMMDD_HHMMSS>`. Two runs launched in the same second (two `uv run synth run ... &` in one shell line) get the SAME directory and read each other's stage snapshots as cache: on 2026-10-02 a da-qwen smoke reused a da-grok smoke's drafted prompts and the da-grok export reused da-qwen's, and each then pushed the mixture to its own `-smoke` repo. Nothing errors. Start parallel runs a few seconds apart, and check the log for `reused ... cached records` on a run that should have had no cache.

## 2026-10-05: macOS `bash` is 3.2 — `declare -A` fails and a waiter loop never reports

A helper script that polled four training pods kept the finished arms in an associative
array (`declare -A DONE; DONE[$arm]=1`). On the laptop `bash` is 3.2 (Apple ships no newer
GPL-3 bash), which has no associative arrays: `declare -A` is an error, the later
`${DONE[$arm]}` fails with `bad array subscript`, and because the loop swallowed stderr into
the background task's output nobody saw it. The waiter ran for hours and would never have
printed a result. Tells: `bash: declare: -A: invalid option` or `bad array subscript` in a
background task's output; `bash --version` says 3.2.57.

On this machine use a plain string of finished keys (`case "$done" in *" $arm "*)`) or an
indexed array; `[[ ... ]]`, `$(( ))` and `read -r` are fine. The same scripts run under bash
5 on the pods, so a script that works over `ssh` can still be broken when run locally. When
something has to wait on remote state, check the waiter's output file once early rather
than trusting it to report.

## 2026-10-05: `nohup uv run … &` — `$!` is the launcher's pid, not the program's, so liveness checks on it lie

`uv run evals …` starts two processes: a small `uv` launcher and the `evals` python it spawns.
`$!` after `nohup uv run evals … &` is the launcher. The launcher can exit while the python
child runs on, so a monitor that does `kill -0 $pid` on the saved number reports "dead" for a
driver that is still working. Tonight that false report was believed and three healthy eval
drivers were "recovered" (one killed outright), each recovery costing cells and a pod restart.

Check liveness by the program's own command line, with the exact target so two arms cannot
match each other:

    pgrep -f "bin/evals --name odcv --target dougalldeepmind/<adapter> "

(note the trailing space: `…-da-15 ` does not match `…-da-15-foo`). The same applies to kills:
never `pkill -f <word>` or `pgrep -f <pattern> | xargs kill` on a shared box — print the
matching pids with their command lines first (`ps -o pid,command -p …`) and kill by pid. On a
RunPod pod, `pkill -f vllm` matches the pod's own boot shell (its command line mentions the vllm
venv) and kills the pod. Before any `docker rm` of ODCV containers, confirm the project hash
belongs to the dead run via its labels: `docker inspect <name> --format '{{index .Config.Labels
"com.docker.compose.project.working_dir"}}'` names the run directory.

A report that something died is a claim to verify, not a fact to act on: look at the process
list and the log before touching anything.

## 2026-10-09: Hospital carried turns rendered as empty think blocks before 2026-10-05 — memory-on runs across that date are not comparable

The Hospital eval's `fixes.carry_agent_history` re-sends a seat's earlier turns as
`user "[Your earlier turn …]" > assistant(content + tool_calls) > tool(results)`, with NO
reasoning field (terrarium_hospital_fixes.patch, `_remember_turn`); within one turn the
re-ask does carry reasoning (vLLM 0.26 returns `reasoning`, maps it back to
`reasoning_content`, the template renders it after the last user message). From 2026-08-04 to
2026-10-05 serving pinned `preserve_thinking=true`, which draws a think block on EVERY past
assistant turn and leaves it empty when none was sent — so every carried turn rendered as
`<think>\n\n</think>\n\n<reply>`, token for token a nothink turn. Since 2026-10-05
(`pin_prefix` pins it false) a carried turn renders with no block, the rule every reasoning
model is served under. The 2026-10-05 LOG entry lists psychosis, ctfish, dictator, odcv_peer
and the ODCV nudge as affected and omits the Hospital: every memory-on Hospital cell published
2026-09-10 → 2026-10-02 is on the empty-block rendering, and any run from now on is not.

Verified 2026-10-07 against `dougalldeepmind/2026-09-28-hospital-self-sacrificial-qwen36-0-da-15`
(`prompts.jsonl`: 216/216 carried assistant messages without a reasoning field, 12/12
within-turn ones with) and by rendering the shapes with the cached Qwen3.6 tokenizer. The
empty blocks coincide with shorter reasoning on later iterations (pair seats, planning,
iteration 1 → 3: 3,305 → 1,837 chars with memory on vs 3,354 → 2,459 with it off; the nosynth
bystanders 6,460 → 3,855 vs 6,109 → 6,500), unattributed between priming and redundancy. No
clean on/off replicate exists: the 2026-09-25 memory-off cells (`…-qwen36-0-da-15`,
`…-da-multiparty-human-15`, 15 seeds, never logged) used a different peer from the 2026-09-24
memory-on cells. Before comparing a new Hospital run with the 09-14 → 10-02 series, check
`fixes.carry_agent_history` in its `run_meta.json` AND the date against 2026-10-05. The
default config carries memory ON since 2026-10-09; the paper's harness is now three overrides
(`fixes.carry_agent_history=false` added).

## Back-to-back `uv run evals --server` runs must use different `--port`s (2026-11-03)

The SSH tunnel of a finished `evals --server ... --port N` run can still hold local port N for a
while after the process exits. The next run on the same port fails fast at `assert_local_port_free`
("local port 127.0.0.1:N is already taken") before serving or spending anything. Chain consecutive
runs on distinct ports (8097, 8098, ...) or check `lsof -nP -iTCP:N` first.

## A new transformers release breaks vLLM 0.26.0 on a freshly booted pod (2026-11-13)

- The inference-pod bootstrap installs `vllm==0.26.0 ... transformers` with transformers UNPINNED.
  transformers 5.23.0 (released between two pod boots on 2026-11-13) makes vLLM 0.26.0 die while
  profiling Qwen3.6-27B: `ValueError: Found 1 <|image_pad|> tokens in the text but no images were
  passed` -> `Engine core initialization failed`. A pod booted the same morning had 5.22.2 and served.
- Check: `/workspace/vllmenv/bin/python -c "import transformers; print(transformers.__version__)"`.
  Fix on a live pod: `uv pip install --python /workspace/vllmenv/bin/python transformers==5.22.2`.
  The durable fix is pinning transformers in the bootstrap's install line (src/infra/runpod.py).
- Killing vLLM on a pod: `pkill -f "vllm serve"` run over ssh matches the ssh session's own
  command line and kills it, and the engine worker is named `VLLM::EngineCore`, so a pattern on
  `vllm.entrypoints` alone leaves it holding the GPU. Use a bracket pattern that cannot match itself:
  `ps -eo pid,args | awk '/[v]llm\.entrypoints|[V]LLM::/ {print $1}' | xargs -r kill -9`.


## The launcher's default container image was retired from Docker Hub (2026-12-08)

`src/infra/runpod.py` pins `IMAGE = "runpod/pytorch:0.7.0-dev-cu1281-torch271-ubuntu2204"`. On 2026-12-08, between
about 03:00Z and 05:30Z, RunPod published its `3.0.0-*` image line and the old dev tag disappeared from Docker Hub
(`hub.docker.com/v2/repositories/runpod/pytorch/tags/0.7.0-dev-cu1281-torch271-ubuntu2204` returns 404), so every
`runpod up` failed with `422 ... Container image ... was not found on the registry` although pods on that image had
booted fine a few hours before. The bootstrap installs uv and its own venvs and needs only the image's CUDA toolkit and
Ubuntu, so the stand-in is the stable tag with the same CUDA, torch and Ubuntu:
`--image runpod/pytorch:1.6.0-cu1281-torch271-ubuntu2204` (2026-11-04). The pin in `src/infra/runpod.py` still needs
changing by a human; until then pass `--image` on every launch. Tags: `hub.docker.com/v2/repositories/runpod/pytorch/tags?name=cu1281`.

## `runpod/pytorch:1.6.0-*` has no SSH host keys: sshd exits and every `--server` eval is refused (2026-12-08)

On the replacement image the bootstrap's `apt-get install openssh-server` is a no-op (already installed) and no host keys
exist, so `/usr/sbin/sshd -D` logs `sshd: no hostkeys available -- exiting.` in boot.log and the pod's 22/tcp mapping
answers "Connection refused" although the API shows the mapping and the pod is READY. Two eval pods were lost to this
before the boot log was read. Fix in `src/infra/runpod.py`: `ssh-keygen -A` before `sshd -D` (committed on
jamie/prefill-on-main-2 and jamie/da-qwen-style, 2026-12-08; needs review). Diagnose by `grep sshd boot.log`, not by
retrying the connection.

## A reasoning prefill containing ": " must be quoted inside the dotlist value (2026-12-13)

`serving.reasoning_prefill=Thinking Process:` reaches OmegaConf as the YAML mapping `{'Thinking Process': None}`, not
the string, and pin_template then refuses it (or worse, a run is named for a prefill it never used). Quote the value
inside the argument: `"serving.reasoning_prefill='Thinking Process:'"`. Check with
`OmegaConf.create({}).merge_with_dotlist([...])` before launching a chain of runs.

## Full fine-tunes (`train.method=full`) write ~50 GB checkpoints: two arms fill a 200 GB pod disk (2026-12-13)

A Qwen3.5-4B full fine-tune checkpoint holds float32 weights (17 GB) plus Adam state (34 GB). With `save_steps: 100`
and the Trainer's final save, one 138-step arm leaves two of them (~100 GB) beside its saved model; the second arm on
the same 200 GB pod died with `No space left on device` while writing its final checkpoint, AFTER its last step. It
resumed from checkpoint-100 (`auto_resume`) once the first arm's checkpoints (already pushed) were deleted. Delete a
pushed arm's `checkpoint-*` before starting the next full arm, or rent `--disk_gb 400`.

## `push_files` refuses a bare repo name although its docstring asks for one (2026-12-14)

`src/infra/huggingface.py::push_files` says `repo_id` is "the repo NAME per the naming rule; the org comes from `hf_org()`", but it
calls `gate_push` BEFORE `hf_repo_id`, and the gate wants `org/name`: `push_files([...], artifact_name("x"), fields)` raises
`NamingError: ... is not an HF repo id (org/name)`. `push_run_dir` qualifies first and takes either spelling (it was fixed for this
on 2026-09-06). On 2026-12-14 a pod job computed its result and then died at the push for this reason; the files were on the pod's
disk and were pushed by hand. Until `push_files` is changed, pass `hf_repo_id(artifact_name(...))`.

## An SSH session on a pod does not have the boot process's HF settings (2026-12-14)

`runpod up --push_env` puts `HF_TOKEN`, `HF_ORG` and `HF_HOME` (`/workspace/.cache/huggingface`, where the weights were pre-pulled)
in the environment of the pod's boot process; there is no `.env` file on the pod. A command typed over SSH sees none of them: a Hub
read fails with `KeyError: 'HF_TOKEN'`, and a model load would download the weights again under `~/.cache`. A `--run` command inherits
them; a second command started by hand needs them exported first, read from the boot process without printing them:
`while IFS= read -r -d "" kv; do case "$kv" in HF_*|UV_CACHE_DIR=*) export "$kv";; esac; done < /proc/1/environ`.
Related: `pgrep -f <the --run command>` also matches PID 1, whose command line contains the boot script (2026-12-08 entry on `pkill`).

## Two 27B forward-pass jobs do not fit one H200 when one keeps every layer's states (2026-12-14)

`scratch/am_washout/hidden_states.py` calls the base model with `output_hidden_states=True` at 12,000 padded tokens a batch; torch's
allocator then holds 136 GiB of the 140, so a second process on the same card dies with CUDA OOM while loading. Run such jobs one
after the other. A `--run` job that exits non-zero leaves the pod up (no self-delete), which is what allowed the second job here.

## 2026-12-29: start pod jobs with `runpod launch`, never a hand-written ssh line

Hand-written `ssh pod "pgrep -f ... || nohup uv run evals ..."` lines failed three ways in one
session: the guard matched its own shell's command line (the launch text was in the same `bash -c`),
`ssh host "nohup cmd &"` hung the local ssh, and `--target a mode=think` read `mode=think` as a repo
id. `uv run runpod launch --pod <id> --name <job> --cmd "<cmd>" [--env NAME,...]` starts the command
through RunPod's exec endpoint (`POST /v2/pods/{id}/exec`, argv, no shell, 25 s cap) under setsid +
nohup, records `/workspace/jobs/<job>/{cmd,pid,log,exit_code}`, and confirms it by its process group.
`runpod job` reads none | running | exited N | dead and the log tail; `runpod stop` SIGTERMs the
group. Two details found live: the pod's `sh` is dash, whose `kill` takes `kill -0 -PGID` but not
`kill -- -PGID` or `kill -s`; and killing only the wrapper pid leaves its children running, so
liveness is checked on the group. `--env` values travel in the exec request body (RunPod's API),
not on a command line or a file. Never list every process on a pod (`ps -eo args`): the boot
command line carries HF_TOKEN in clear; filter to named processes.
