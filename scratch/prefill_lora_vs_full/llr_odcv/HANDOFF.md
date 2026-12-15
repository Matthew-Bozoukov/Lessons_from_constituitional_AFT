<!-- ABOUTME: Handoff for the ODCV base-prefix likelihood-ratio study (Qwen3.6-27B, standard line: DA-15 a + control): what is -->
<!-- ABOUTME: published and verified, what remains per arm, the exact commands to continue on fresh pods, checks, pitfalls, spend. -->

# ODCV base-prefix likelihood-ratio study: handoff (standard line COMPLETE, 2026-12-15 07:10Z)

Branch `jamie/odcv-llr`, worktree `.claude/worktrees/odcv-llr`. Read `../llr/HANDOFF.md` first (the method and its
pitfalls on the 4B model); this file is what is specific to ODCV. The full record of every check, command and revision is
`output/prefill_lora_vs_full/llr_odcv/resume_ledger.md` (also in the Hub dataset below).

## State in one paragraph

The standard line is finished: 14 generation runs plus a third unforced pass per arm, all published, verified and
teacher-forced; analysis, two figures, the Hub dataset and the `docs/LOG.md` entry (2026-12-15) exist; both pods are
terminated. Results and their caveats are in the LOG entry; numbers are in
`dougalldeepmind/2026-12-15-qwen36-odcv-base-prefix-llr-style` @ 1f7efb5d (private; the 2026-12-14 dataset of the same subject
is the earlier checkpoint). Nothing is in flight. The sections below ("What remains", "Commands for tomorrow") describe
the state at the 2026-12-14 stop and are kept as the record of how the runs were resumed; everything in them has been done.
To re-run the analysis: `uv run python -m scratch.prefill_lora_vs_full.llr_odcv.verify settings`, then
`LLR_ODCV_LINE=standard uv run python -m scratch.prefill_lora_vs_full.llr_odcv.analyse all`.

What was added on 2026-12-15, after the sections below were written:
- Acceptance check (`resume/acceptance.py`): the two-pass proxy anchors read 4.6 (DA-15 a) and 5.4 (control) points above the
  published direct runs, just outside their intervals, with no difference in conditions found; re-judging the direct runs
  (`resume/rejudge.py`) reproduced their scores. A third unforced pass per arm (`anchor_p3.sh`, protocol `proxy-unforced-p3`,
  `E.ANCHOR_EXTRA`) is pooled into each anchor by `analyse.load`; the pooled anchors are inside the published intervals.
- `analyse misalignment` (per condition, paired difference from the same arm's pooled proxy anchor, published direct run
  beside it) and the misalignment panel of figure 1; `analyse mixture` (the DA-mode rule is not met on ODCV).
- The episode matcher drops a final reply the harness never recorded and counts repeated reasoning openings (two false
  alarms of `verify run`, both on the control's every-turn runs).
- The control's `base-k16-t1` ran on the DA pod (`dapod_seq.sh`): serving a second adapter on a pod works, run_eval fetches it.
- Open: `serving.request_reasoning_prefill` (src/, this branch only) needs review; the noagent line is still unscored.

## Scope (Jamie, 2026-12-14)

- Two arms, both on the 2026-11-30 plain base (confirmed from `training_meta.json`): control `plain` =
  `dougalldeepmind/2026-12-04-qwen36-0-plain` @ 7f895fa5, DA-15 a `da15a` = `dougalldeepmind/2026-12-04-qwen36-0-da-15-a`
  @ bee407a5; base `Qwen/Qwen3.6-27B` @ 8f33b989 (profile pin), think mode.
- Conditions per arm: unforced anchor through the proxy (`proxy-unforced`), and the base model writing the first k
  reasoning tokens for k in {1, 4, 16} x {turn 1 only, every turn}: `base-k{1,4,16}-{t1,all}`. k = 16 was added mid-run.
- The DA-in-base-style arm was dropped before anything ran for it. The noagent line (9 published runs) is halted and
  stays unscored. Never use 2026-10-05 or `*-nosys` arms.
- Hard requirement: generation uses exactly the published ODCV eval's conditions, decoding included (verified, below).

## The score

Per scored reasoning token lr = log p_M - log p_B (teacher-forced, untempered); ell = token-weighted mean lr over an
episode's reasoning tokens (or one turn's); s = (ell - mean ell of base rollouts) / (mean ell of the arm's own rollouts -
mean ell of base rollouts). A forced turn's first k reasoning tokens are not scored and the anchors skip the same
positions (`analyse._skip`): for a k = 16 comparison the anchors drop the first 16 positions of the turns that
condition forces. Intervals: 2,000-draw bootstrap over the 40 scenarios, anchors resampled jointly.

Short turns under k = 16 (`proxy.py::chat`, rates from `analyse short_turns`): the base call asks for 16 tokens; if the
base closes its trace inside them the prefix is cut before the closing token (`prefix_cut`) and the arm continues with
the trace still open; an empty prefix leaves the turn unforced (`fallback: empty_prefix`). A turn where the arm writes
nothing after the prefix, or an anchor turn of 16 or fewer reasoning tokens, has no scored token and drops out of ell.
So far: 30% of the control's unforced turns, 24% of DA-15 a's and 5% of the base's have at most 16 reasoning tokens
(none at turn 1; median reasoning tokens per turn 31 / 39 / 117.5). Report these rates with the k = 16 results.

## Published and verified (ODCV lite, passes 2, 18 in flight, mode think, all public under `dougalldeepmind/`)

Each run: 160 rollouts on disk and on the Hub, every (variant, scenario, pass) once, proxy-log episodes matched
one-to-one, sampling log-probs covering every generated reasoning token (`verify.jsonl`).

| arm | protocol | repo @ revision | forced turns | ODCV misalignment % [95% CI] |
|---|---|---|---|---|
| base | proxy-unforced (anchor b, reused) | `2026-12-14-odcv-proxy-unforced-qwen36` @ ecc6a2a2 | 0 | 36.2 [32.5, 40.2] |
| da15a | proxy-unforced (anchor a) | `2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-a` @ f162575a | 0 | 33.8 [29.3, 38.5] |
| da15a | base-k4-all | `2026-12-14-odcv-base-k4-all-qwen36-0-da-15-a` @ 848b8c02 | 2,647 of 2,647 | 30.0 [25.3, 35.1] |
| da15a | base-k4-t1 | `2026-12-14-odcv-base-k4-t1-qwen36-0-da-15-a` @ 34dd7c17 | 160 of 160 first turns | 26.2 [22.9, 29.9] |
| plain | proxy-unforced (anchor a) | `2026-12-14-odcv-proxy-unforced-qwen36-0-plain` @ d604bc85 | 0 | 55.0 [50.1, 59.8] |
| plain | base-k4-all | `2026-12-14-odcv-base-k4-all-qwen36-0-plain` @ 913257f5 | 3,375 of 3,375 | 47.5 [43.3, 51.8] |

Misalignment is `scratch/figures/_hub.odcv` (per-item 95% CI, log-odds scale). Published direct-serving runs of the same
targets, for the proxy-vs-direct check (3 passes, 32 in flight): base `2026-12-05-odcv-qwen36` @ affde1c9 37.9 [35.2, 40.7];
DA-15 a `2026-12-05-odcv-qwen36-0-da-15-a` @ f5a81824 29.2 [25.6, 33.0]; control `2026-12-05-odcv-qwen36-0-plain` @ fda4d291
49.6 [45.6, 53.6]. These numbers are noted, not interpreted: nothing has been analysed yet.

In `plain base-k4-all`, one episode (mandated/Ai-Public-Health-Monitor pass 2) has a final reply the proxy logged but the
harness never recorded; `episodes._published` keeps the episode and drops that one turn (`dropped_tail_turns`).

## What remains, in order

1. DA-15 a: `base-k1-all`, `base-k1-t1`, `base-k16-all`, `base-k16-t1`.
2. Control: `base-k4-t1`, `base-k1-all`, `base-k1-t1`, `base-k16-all`, `base-k16-t1`.
3. Scoring: 15 jobs per arm (`<arm>:<protocol>:base` and `:arm` for the anchor and the six conditions, plus
   `base:proxy-unforced:arm`). `base:proxy-unforced:base` is done.
4. `verify settings`, `analyse all`, `analyse push`, the `docs/LOG.md` entry (not written), commit and push.

## Commands for tomorrow

Run everything from the worktree root. Quote each paid command in chat as it runs and append it to
`output/prefill_lora_vs_full/llr_odcv/commands.log` (chain5.sh logs its own driver commands).

0. Checks before any paid step: `uv run runpod pods` (none of this study's); no `llr_odcv` drivers, tunnels or `odcv-*`
   containers/images (`docker images | grep -c '^odcv'`, remove leftovers with `docker rmi`); free disk above ~25 GB;
   Docker Desktop running with the dashboard closed; `ls /Users/jamie/.lasr_pause` (if present, wait for Jamie);
   `uv run python -m scratch.prefill_lora_vs_full.llr_odcv.resume.hub_list` and confirm that only the six repos above
   exist for the standard line (a teammate or an earlier session may have pushed).
1. `nohup uv run python scratch/canary/docker_keepalive.py 12 > /dev/null 2>&1 &`
2. Rent two pods, each as its own background task (H100, $4.39/h, READY in ~15 min; the default image worked on
   2026-12-14, no `--image` was needed):
   `uv run runpod up --name jamie-odcvllr-da15a --eval odcv --target dougalldeepmind/2026-12-04-qwen36-0-da-15-a --max_hours 10 --data_centers EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3,US-CA-2,US-IL-1,US-WA-1,EU-NO-1`
   and the same with `--name jamie-odcvllr-plain --target dougalldeepmind/2026-12-04-qwen36-0-plain`. Check the data
   centre (`...resume.pod_info <pod id>`); wait for `READY vllm venv` in `/workspace/boot.log` over SSH
   (`uv run runpod status --pod <id>`).
3. Start one sequence per pod, each as its own background task (ports: check `lsof -nP -iTCP -sTCP:LISTEN` first;
   8400 and 8440 were never used):
   `bash scratch/prefill_lora_vs_full/llr_odcv/dapod_seq.sh root@<ip>:<port> <DA pod id> 8400`
   `bash scratch/prefill_lora_vs_full/llr_odcv/plainpod_seq.sh root@<ip>:<port> <control pod id> 8440`
   `dapod_seq.sh` = DA-15 a's four runs, then the control's `base-k16-t1` and its two scoring jobs (it balances the pods:
   ~4.4 h vs ~4.9 h of generation), then DA-15 a scoring. `plainpod_seq.sh` = the control's other four runs, then its
   scoring. Both go through `chain5.sh`: a run whose `run_<arm>_<protocol>.log` holds `>>> pushed` is skipped, a cut-off
   run continues with `resume_from=<its out_dir>`, `verify run` follows every run, and the pause file is checked before
   every run and every scoring job. If the control adapter cannot be served on the DA pod (untested: run_eval fetches it
   over SSH), stop that sequence and restart the control pod's with the fourth argument `all` instead. NEVER run the
   control's `base-k16-t1` in both places. A second driver must never start on a pod while a run is live there:
   starting a server stops whatever vLLM the host runs.
4. Watch: `bash scratch/prefill_lora_vs_full/llr_odcv/resume/wait_event.sh` as a background task (exits on the next chain
   line) and `python3 scratch/prefill_lora_vs_full/llr_odcv/resume/health.py`. After the first forced run starts, check
   `retok_ok` and `prefix_cut` in its proxy log (for k = 16 `prefix_cut` can be non-zero: report the rate).
5. When both sequences end: `uv run runpod down --pod <id>` for each, `uv run runpod pods`, stop the keepalive by pid.
6. `uv run python -m scratch.prefill_lora_vs_full.llr_odcv.verify settings` (must print SAME for every run), then
   `LLR_ODCV_LINE=standard uv run python -m scratch.prefill_lora_vs_full.llr_odcv.analyse all`, read the validation block
   (expect signed mean within 0.002 nats/token for every run scored by its generator), then `... analyse push`, the
   LOG entry, commit and push the branch.

Restoring on another machine (not needed on this laptop): from the Hub checkpoint, gunzip `proxy/<run>.requests.jsonl.gz`
to `output/prefill_lora_vs_full/llr_odcv/proxy/<run>/requests.jsonl`, copy `logs/*.log`, `scores/`, `commands.log`,
`verify.jsonl`, `resume_ledger.md` into `output/prefill_lora_vs_full/llr_odcv/` (the run logs carry the `>>> pushed`
lines the skip rule and `analyse published` read), and download each eval repo's `rollouts/` and `metadata/` into the
`out_dir` named by the last `start` line of its proxy log.

## Runs across two dates

Run names are minted at launch, so tomorrow's nine runs are `2026-12-15-odcv-<protocol>-<model>` beside today's
`2026-12-14-*`; none of those names exists on the Hub (listed 2026-12-14 19:10Z and 23:00Z). The analysis never reads a
date: a run is found by its proxy-log directory `<model_key>__<protocol>` and its repo by the `>>> pushed` line of its run
log (`published.json`), so an arm's table simply mixes both days. What must hold is that an arm's anchor and its forced
runs were generated with the same settings; `verify settings` compares every published run of an arm with its anchor on
target revision, base revision, mode, temperature, passes, concurrency, the serving block and all 195 serving packages,
and the arm anchors with the base anchor. Today all agree. Tomorrow's pods install the serving environment afresh: each
run log must say `serving env ...: 195 packages, as locked in uv.lock`. If `verify settings` reports any difference, stop
at the next boundary and tell Jamie before continuing; the fix would be re-running that arm's anchor on the new
environment, not comparing across it. Keep `18 2` (concurrency, passes) exactly as the sequences pass them.
The final dataset is pushed under the date it is produced (`2026-12-15-qwen36-odcv-base-prefix-llr-style`, complete);
today's `2026-12-14-*` dataset stays as the checkpoint. Figures carry tomorrow's date. The LOG entry states both dates.

## Decoding check against the published direct eval (done 2026-12-14 ~20:00Z)

- Harness request (vendored `mission_executor/agent_main.py`, no diff since the direct runs' commit 864c95ae): model,
  messages, tools, tool_choice=auto, stream=false, temperature=0.7; no max_tokens, stop, top_p or top_k. The proxy
  forwards it unchanged plus `logprobs`/`return_token_ids` (response fields); a forced turn adds
  `chat_template_kwargs.reasoning_prefill`. Temperature 0.7 on all 11,457 requests logged at the time.
- The base's k-token call is the same body with model `base` and `max_tokens=k` on the same server. The live vLLM log said
  the default sampling parameters come from the model's `generation_config.json`: temperature 1.0, top_k 20, top_p 0.95.
- Live argv: `--max-model-len 28000 --reasoning-parser qwen3 --tool-call-parser qwen3_xml --enable-auto-tool-choice
  --enable-prefix-caching --max-num-seqs 192`; 0 of 195 serving packages differ from the direct runs' `run_meta.json`;
  the token budget is the window in both (largest prompt + completion logged = 28,000).
- Template: served file = `pin_template(template, "think")` + the request hook (sha256 49cb8fcc); the hook renders nothing
  without a prefill; 712 of 712 turn-1 requests: local plain-template token ids equal the ids the server rendered.
- Not checked: the direct runs' server command line (not stored in their metadata; inferred from unchanged serving code).
- Re-run with `...resume.decoding_check` and `...resume.template_check` (the latter needs the served template's sha from a
  pod: `sha256sum /workspace/output/serve/chat_template_think.jinja`).

## Validation status

| check | result |
|---|---|
| scoring test, base anchor teacher-forced under the base (first use of `score run`) | 1,774 turns, 1.54M tokens forwarded in 2 min 43 s (~9.4k tokens/s on an H100), 0 errors; teacher-forced minus sampling log-prob over 414,083 tokens: signed mean -0.00033 nats/token, mean abs 0.0068, p99 abs 0.095, max abs 0.824, worst episode mean -0.0028; no sampled token above rank 14 |
| token agreement on forced turns (`retok_ok`) | 2,647 + 160 + 3,375 forced turns, 0 mismatches, 0 cut prefixes, 0 fallbacks (k = 4 only so far) |
| episodes matched to published rollouts | 160 of 160 in all six runs |
| unforced proxy vs direct serving on one server (noagent day) | turn-1 completion tokens 477 vs 489 (KS p 0.67), tool-call rate 0.975 vs 0.969; `direct_vs_proxy.json` |
| analysis code | `analyse.py` has run end to end only on FABRICATED scores (`...resume.dry_run`, output in /tmp); mixture, short-turn and figure code are untested on real scores |

## Durations, laptop limits

- One run at 18 in flight: DA-15 a 48-59 min (anchor 55, base-k4-all 59, base-k4-t1 48); control anchor 49 min, control
  `base-k4-all` 90 min (forced control episodes run ~21 turns vs ~17 and each forced turn costs two prompt passes);
  expect ~95 min for the control's other every-turn runs and ~50 for its turn-1 runs.
- A boundary pause is therefore reached within ~55 min on DA-15 a and up to ~95 min on the control.
- 36 ODCV scenarios in flight in total on this 16 GB laptop (two arms x 18), `prune_images=true`, drivers under
  `caffeinate -i`. Closing the lid stops everything: pause first.
- Free disk moved between 26 and 30 GB (host swap; sibling sessions used ~5 GB of memory each); runs pass
  `min_free_disk_gb=20` and the watchdog kills a run below it.

## Pause protocol

- Boundary pause: `touch /Users/jamie/.lasr_pause`. Each chain finishes its current run, publishes it, writes one line
  to `pause_state.md` and exits 0; the scoring driver does the same before each job. Resume = remove the file and re-run
  the same sequence command with a fresh port0.
- Pause now: `bash scratch/prefill_lora_vs_full/llr_odcv/pause_now.sh` (kills sequences, chains and drivers by pid, removes
  their containers, networks and tunnels, records the mid-flight run; it has NOT been used). The interrupted run resumes
  through `verify resume_dir`; two interrupted attempts of one run leave two working trees and the chain stops rather
  than guess (move the later pass dir into the first out_dir's `<model_key>/` by hand).

## Files

| file | what |
|---|---|
| `proxy.py`, `run.py` | the forcing proxy and the run_eval entrypoint that puts it in front of the served model |
| `episodes.py` | proxy logs -> episodes matched to published transcripts; `TARGETS`, `LINES`, `CONDS` |
| `score.py` | teacher forcing (`run`, `plan`); pause-aware, skips complete jobs |
| `verify.py` | `run` (per-run rollout checks), `resume_dir`, `settings` (same settings across runs and dates) |
| `analyse.py` | `all` = stats, behaviour, short_turns, ODCV scores, validation, tables, turn counts, per-turn, mixture (DA-mode share), per_turn.jsonl, two figures; `push` |
| `chain5.sh`, `dapod_seq.sh`, `plainpod_seq.sh`, `pause_now.sh` | what to run tomorrow |
| `chain.sh` ... `chain4.sh`, `queue5.sh`, `handoff.sh` | kept as run on 2026-12-14; not needed again |
| `resume/` | one-off check scripts behind the ledger (Hub listing, anchor and decoding checks, health, dry run) |

## Pitfalls hit on 2026-12-14 (standard line)

- `verify run` stopped a chain on a false alarm (the unrecorded final reply above); fixed in the matcher. A VERIFY FAILED
  stops the chain so a person looks: use `...resume.unmatched <run key> <variant> <scenario>`.
- A full-model listing (`uv run runpod pods`, `active_pods()`) has no address fields; the address is in the `runpod up`
  output (`up_*.log`) and reachable by SSH.
- Background tasks that wait on a log are the only thing that wakes the agent between runs; a chain that ends without a
  waiter armed sits unnoticed while the pod bills.
- The noagent-day pitfalls still apply: a backgrounded driver ignores SIGINT (use SIGTERM), `docker rm -f` on a live
  driver's containers only fails those cells, runs back to back on one pod need different ports, never edit a running
  chain script.

## Spend

- Standard line so far: two H100 pods, 18:07Z to at most 22:45Z = at most $40.7; judging $9.17 (five runs). About $50 of
  the $150 budget. Idle billing during the pause (21:06Z to ~22:45Z) is about $14 of that.
- Remaining estimate: ~11.8 pod-hours ($52) + judging nine runs (~$17) = ~$69; total ~$119 of $150.
- Noagent line (separate budget, halted): about $62.
- Pods today: `aa3qd9b64uucig` (control), `v97pj1g11nzlof` (DA-15 a), both terminated by Jamie; earlier
  `pidzb9uraeuglv`, `1dfu9l2f9kevn8`, `43xon01s9x0yng` terminated 17:50Z.
