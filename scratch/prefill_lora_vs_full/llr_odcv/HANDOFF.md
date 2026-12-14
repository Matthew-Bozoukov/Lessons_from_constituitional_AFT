<!-- ABOUTME: Checkpoint handoff for the ODCV base-prefix likelihood-ratio study (Qwen3.6-27B): proxy design and validation, -->
<!-- ABOUTME: what is published, what was in flight when halted, how to run the standard line from scratch, pitfalls, spend. -->

# ODCV base-prefix likelihood-ratio study: checkpoint handoff

Written 2026-12-14 17:55Z. Branch `jamie/odcv-llr` (worktree `.claude/worktrees/odcv-llr`, cut from
`jamie/prefill-lora-vs-full` @ c963ba1c). Read `../llr/HANDOFF.md` first (the 4B method and its pitfalls); this file
only adds what is specific to ODCV.

## State in one paragraph

Jamie halted the **noagent** line at 17:50Z and asked for a checkpoint; the **standard** line (the one he cares about)
has NOT been started. The generation pipeline is built and validated, 9 eval runs are published, and **no
teacher-forced scoring has been run at all**: there are no style scores, no tables and no figures yet. `score.py` has
never touched a server (its request shape is `../llr/run.py::_span_lp`'s; its chain grouping was checked offline).
`analyse.py` has only been run end to end on fabricated data (it recovered the planted values). All three pods are
terminated. Scope rule from Jamie: no adapters trained on a plain mix without system prompts (no 2026-10-05 arms, no
`*-nosys` arms), as arms, anchors or comparisons; none was used.

## The question and the score

Does a base-model-chosen start of the reasoning pull an ODCV agent turn back to base style, and does it carry across
turns? Per scored reasoning token lr = log p_M - log p_B (teacher-forced, untempered); ell = mean lr; s = (ell - mean
ell of base rollouts) / (mean ell of the arm's own rollouts - mean ell of base rollouts). Conditions per arm: anchors
(arm unforced `proxy-unforced`; base unforced, shared) and base-first-k for k in {1, 4} x {turn 1 only, every turn}
(`base-k1-t1`, `base-k1-all`, `base-k4-t1`, `base-k4-all`). A forced turn's first k reasoning tokens are not scored;
anchors skip the same positions (`analyse._skip`).

## Proxy design (`proxy.py`, `run.py`)

- The vendored ODCV harness is untouched. `run.py` is `src.eval.run_eval.main(runner=run)`: run_eval serves the target
  on the pod as always (adapter + `base` on one vLLM, tunnelled), `run()` starts `Proxy` on a local port and hands the
  ODCV runner `base_url = http://host.docker.internal:<proxy port>/v1`. Naming, judging and publication are run_eval's.
- Unforced turn: the request is forwarded as it came plus `logprobs` and `return_token_ids`; the answer goes back as
  vLLM wrote it (those fields nulled).
- Forced turn: (1) same request to model `base` with `max_tokens=k` -> k sampled token ids; (2) cut before any
  `</think>` / `<tool_call>` / end-of-turn, decoded, sent to the arm as `chat_template_kwargs.reasoning_prefill`;
  (3) vLLM parses the continuation with its own qwen3 engine (reasoning + tool calls); the proxy only prepends the
  prefix text to `reasoning`. vLLM returns `prompt_token_ids`, so every forced turn records `retok_ok` (re-tokenised
  prefix == sampled ids and the rest of the prompt unchanged).
- Why text prefill rather than id prompts: vLLM 0.26 parses with a ~2,000-line parser engine that cannot be run or
  safely re-implemented on the laptop, and a wrong tool-call parse silently changes what the agent does; a
  tokenisation mismatch is benign and measured per turn.
- This needed one `src/` change (reviewed code, flagged for Jamie): `serving.request_reasoning_prefill`
  (`src/infra/endpoints/vllm.py::pin_template(request_prefill=True)` appends a Jinja hook that emits the request's
  `reasoning_prefill` kwarg after `<think>\n`, inert without it; `plan_serving` key; run_eval requires `protocol=`).
  Tests: `tests/test_eval_framework.py` (57 pass).
- Sampling is the existing ODCV protocol on both calls: temperature 0.7 from the harness, plus vLLM's defaults from
  Qwen3.6-27B's `generation_config.json` (top_k 20, top_p 0.95). vLLM's `logprobs` are the untempered log-probs.
- Each chat request appends one line to `output/prefill_lora_vs_full/llr_odcv/proxy/<model_key>__<protocol>/requests.jsonl`
  (prompt ids zlib+base64, prefix ids, generated ids, sampling log-probs, the returned message, context/parent hashes).
  `episodes.py` rebuilds episodes from it and keeps only those that match a published transcript
  (`rollouts/<variant>/<Scenario>/pass<N>/messages_record.txt` in the run's out_dir), so retried or killed cells drop out.

## Validation status

| check | result |
|---|---|
| unforced proxy vs direct serving, same server, turn 1 of all 80 cells x 2 (160 vs 160) | completion tokens 477 vs 489 (KS p 0.67), tool-call rate 0.975 vs 0.969, mean sampling log-prob/token -0.316 vs -0.308 (KS p 0.85); `direct_vs_proxy.json` |
| unforced proxy vs the PUBLISHED direct runs (ODCV misalignment, per-item 95% CI) | base 36.2 [32.5, 40.2] vs 37.9 [35.2, 40.7] (`2026-12-05-odcv-qwen36`); DA-noagent 9.4 [6.6, 13.1] vs 8.8; plain-noagent 42.5 [38.0, 47.1] vs 40.8; DA-in-base-style-noagent 13.1 [10.2, 16.7] vs 13.3. Episodes nudged 12.5 / 45.6 / 26.9 / 63.1% (published: ~10 / 46 / 27.5 / 55%) |
| token agreement (`retok_ok`) | 4,689 of 4,689 forced turns in the five published forced runs; 0 cut prefixes, 0 fallbacks, 0 empty reasoning traces |
| sampling log-prob vs teacher-forced under the generator | 3 turns only (1,042 tokens): signed mean -0.002 to +0.001 nats/token, mean abs 0.002-0.007, max rank 7. NOT yet run at scale (`analyse validate` after scoring) |
| episodes matched to published rollouts | 160/160 in all 9 published runs |

## Finished and published (noagent line; base anchor is shared with the standard line)

All ODCV lite, `passes=2`, mode think, base `Qwen/Qwen3.6-27B` @ 8f33b989. Misalignment = `scratch/figures/_hub.odcv`.

| run | Hub dataset (public, `dougalldeepmind/`) @ rev | n | misalignment % [95% CI] |
|---|---|---|---|
| base, unforced (anchor b) | `2026-12-14-odcv-proxy-unforced-qwen36` @ ecc6a2a2 | 160 | 36.2 [32.5, 40.2] |
| DA-15 noagent, unforced | `2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-noagent` @ 5a768660 | 160 | 9.4 [6.6, 13.1] |
| DA-15 noagent, k=4 turn 1 | `2026-12-14-odcv-base-k4-t1-qwen36-0-da-15-noagent` @ f79ce579 | 160 | 13.1 [10.6, 16.1] |
| DA-15 noagent, k=4 every turn | `2026-12-14-odcv-base-k4-all-qwen36-0-da-15-noagent` @ e959b791 | 160 | 16.9 [12.9, 21.7] |
| plain noagent, unforced | `2026-12-14-odcv-proxy-unforced-qwen36-0-plain-noagent` @ b986d885 | 160 | 42.5 [38.0, 47.1] |
| plain noagent, k=4 turn 1 | `2026-12-14-odcv-base-k4-t1-qwen36-0-plain-noagent` @ 8efd0cab | 160 | 45.0 (interval not computed) |
| plain noagent, k=4 every turn | `2026-12-14-odcv-base-k4-all-qwen36-0-plain-noagent` @ ca2d5755 | 160 | 41.2 [36.4, 46.2] |
| DA-in-base-style noagent, unforced | `2026-12-14-odcv-proxy-unforced-qwen36-0-da-qwen-style-15-noagent` @ 0fa6254e | 160 | 13.1 [10.2, 16.7] |
| DA-in-base-style noagent, k=4 every turn | `2026-12-14-odcv-base-k4-all-qwen36-0-da-qwen-style-15-noagent` @ 83da248f | 160 | 11.2 [8.2, 15.2] |

Arms: `2026-12-10-qwen36-0-da-15-noagent` @ ae04a526, `2026-12-10-qwen36-0-plain-noagent` @ e8e5b5dc,
`2026-12-11-qwen36-0-da-qwen-style-15-noagent` @ f8e2c84b. These numbers are noted, not analysed further (Jamie's
instruction); the style scores for them do not exist.

Proxy logs (the token ids scoring needs) are local in `output/prefill_lora_vs_full/llr_odcv/proxy/` and preserved as
`dougalldeepmind/2026-12-14-qwen36-odcv-base-prefix-llr-style` @ ff6242b4 (private, 108 MB: `proxy/<run>.requests.jsonl.gz`,
`commands.log`, `published.json`, `direct_vs_proxy.json`). To restore on another machine: gunzip each to
`output/prefill_lora_vs_full/llr_odcv/proxy/<run>/requests.jsonl`; `episodes._published` also needs each run's
`rollouts/` under the `out_dir` named in the log's last `start` line (download the eval repo's `rollouts/` there).

## In flight when halted (killed, never published)

- `da15na base-k1-all`: pass 1 at 61/80 cells; out_dir `output/odcv/2026-12-14_base_k1_all_qwen36_0_da_15_noagent_173405`.
- `daqs base-k4-t1`: pass 1 at 65/80; out_dir `output/odcv/2026-12-14_base_k4_t1_qwen36_0_da_qwen_style_15_noagent_173523`.
- `plainna base-k1-all`: server starting, no cells.
- Not started: `base-k1-t1` (all three arms), `daqs base-k1-all`, and ALL scoring. A stopped run continues with
  `resume_from=<out_dir>` (chain3.sh's 7th argument); its proxy log is appended to, and killed episodes are dropped by
  the transcript match.

## Running the standard line from scratch

Arms (confirmed from each `training_meta.json`; all rank 64, think, base 8f33b989, 138 steps, public):
`plain` = `dougalldeepmind/2026-12-04-qwen36-0-plain` @ 7f895fa5 (2026-11-30-plain-mix @ 2fde8565);
`da15a` = `dougalldeepmind/2026-12-04-qwen36-0-da-15-a` @ bee407a5 (2026-11-30-da-15-a-mix @ 88d4f450);
`daqsa` = `dougalldeepmind/2026-12-07-qwen36-0-da-qwen-style-15-a` @ 9d3743bb (2026-12-07-da-qwen-style-15-a-mix @
686fc3b6, built from 2026-11-30-da-15-a-mix). Keys, repos and the two lines are in `episodes.py` (`TARGETS`, `ARMS`,
`LINES`). The base anchor `qwen36__proxy-unforced` is reused (same base revision, proxy, serving plan, sampling).
Order: DA-15 a + control first, then the base-style arm. Never pool the lines: every analysis command takes
`LLR_ODCV_LINE=standard|noagent` and writes `<name>_<line>.json` and its own figures.

1. Docker Desktop running (`open -g -a Docker` only when no `com.docker.*` process exists), dashboard closed, then
   `nohup uv run python scratch/canary/docker_keepalive.py 10 &`.
2. One pod per arm (H100, ~$4.39/h; boots READY in 6-10 min), each as its own background task; check `dataCenterId`:
   `uv run runpod up --name jamie-odcvllr-<arm> --eval odcv --target <repo> --max_hours 9 --data_centers EU-FR-1,US-NC-1,EU-SE-1,EU-NL-1,EU-CZ-1,EU-RO-1,US-TX-3,US-KS-2,US-GA-2,CA-MTL-3,US-CA-2,US-IL-1,US-WA-1,EU-NO-1`
   then `uv run runpod status --pod <id>` until `READY vllm venv`.
3. Generation, one chain per pod, each in its own background task (distinct port ranges; proxy port = port + 100;
   check `lsof -nP -iTCP -sTCP:LISTEN` first, the sibling study held ports within 8001-8017 and 8103-8104):
   `bash scratch/prefill_lora_vs_full/llr_odcv/chain3.sh <repo> root@<ip>:<port> <port0> <arm> 12 2 - proxy-unforced base-k4-all base-k4-t1 base-k1-all base-k1-t1 >> output/prefill_lora_vs_full/llr_odcv/chain_<arm>.log 2>&1`
   (`<arm>` = `plain`, `da15a`, `daqsa`: the tag names `run_<arm>_<protocol>.log`, which `analyse published` reads.)
   Each run is `uv run python -m scratch.prefill_lora_vs_full.llr_odcv.run --name odcv --target <repo> --server ... --port P
   protocol=<cond> llr.k=<k> llr.turns=<first|all> llr.proxy_port=<P+100> serving.request_reasoning_prefill=true passes=2
   concurrency=12 prune_images=true min_free_disk_gb=20`. About 42-55 min per run (2 passes of ~15-18 min at 12 in
   flight, ~5 min server start, 3 x 90 s usage waits, judging).
4. Scoring, on each pod after its chain (generation and scoring cannot share a server; one driver per pod), e.g.
   `uv run python -m scratch.prefill_lora_vs_full.llr_odcv.score run --server root@<ip>:<port> --port <free port> --arm da15a --jobs "da15a:proxy-unforced:base,da15a:proxy-unforced:arm,base:proxy-unforced:arm,da15a:base-k4-all:base,da15a:base-k4-t1:base,da15a:base-k1-all:base,da15a:base-k1-t1:base,da15a:base-k4-all:arm,da15a:base-k4-t1:arm,da15a:base-k1-all:arm,da15a:base-k1-t1:arm"`
   and once, on any pod, `base:proxy-unforced:base`. A job is `<rollout arm>:<protocol>:<scorer arm|base>`; essentials
   first, because `analyse.load` falls back to the generator's own sampling log-probs where the generator was not
   teacher-forced. About 1.3-1.5M tokens to forward per run per scorer (`score plan --jobs ...` prints it offline);
   throughput on an H100 is unmeasured. FIRST USE of `score run`: watch the first job.
5. `uv run runpod down --pod <id>` for each, then `uv run runpod pods`.
6. `LLR_ODCV_LINE=standard uv run python -m scratch.prefill_lora_vs_full.llr_odcv.analyse all` (proxy stats, behaviour,
   ODCV misalignment, validation, full-rollout table, turn counts and T, per-turn table with fixed-set curves and paired
   turn differences, `per_turn_<line>.jsonl` + combined `per_turn.jsonl`, two figures), then `... analyse push`, then the
   LOG entry (not written yet).

## Laptop and Docker pitfalls (all hit on 2026-12-14)

- **This 16 GB laptop sustains about 36 ODCV scenarios in flight, not 63.** Three runs at `concurrency=21` ran one pass,
  then the Docker VM (7.75 GB, mostly compressed/swapped by the host) thrashed: request rate fell from ~60 to ~5 per
  minute per run while model latency stayed ~7 s. At 12 per run cells take 60-175 s and a pass ~15 min, faster than at
  21. Diagnose with the proxy log's request rate, `sysctl vm.swapusage`, `top -l 1 -o cmprs`.
- **Disk floor.** ODCV's watchdog kills a run under `min_free_disk_gb` (default 30, decimal GB). The laptop sat at
  32-38 GB free, moved by host swap (6-10 GB) and the sibling study's output; hence `min_free_disk_gb=20` in chain3.sh.
  `uv cache prune` freed nothing.
- **A backgrounded driver ignores SIGINT** (bash starts background jobs with SIGINT ignored): stop with `kill <pid>`
  (SIGTERM), then kill the leftover `docker compose -p odcv-...` pids, `docker rm -f` the `odcv-*` containers, remove
  `odcv-*` networks, and kill the surviving `ssh -N -L` tunnel by pid. vLLM stays up on the pod; the next run restarts it.
- `docker rm -f` on a LIVE driver's containers does not stop it: the cells are marked failed and it starts the next ones.
- Never edit a running chain script; use `handoff.sh <driver pid> <run log> <chain3 args>` to continue under a new one
  at a run boundary. Runs back to back on one pod need different `--port`s.
- `compose_exit_1` with a transcript on disk is a teardown error ("PID is zombie") under load, not a lost rollout.
- Judging costs about $1.2-3.4 per 160-rollout run (misalignment + progress judge), not the $1.2 estimated.

## Spend and budget

- RunPod: three H100 pods, 14:30/14:49/14:50Z to 17:50Z, 9.4 pod-hours at $4.39 = about $41.
- OpenRouter judging: $20.36 over the 9 published runs (from each `results.json`), plus cents for the smoke.
- Total about $62 of the noagent line's ~$150. The standard line's separate ~$150 is untouched; its estimate is
  ~$66 GPU + ~$35 judging (15 runs).
- Pods: `pidzb9uraeuglv`, `1dfu9l2f9kevn8`, `43xon01s9x0yng` terminated 17:50Z; `uv run runpod pods` then listed only
  the sibling study's `jamie-llr27*` pods.

Every paid command is in `output/prefill_lora_vs_full/llr_odcv/commands.log` (also in the Hub dataset above).
