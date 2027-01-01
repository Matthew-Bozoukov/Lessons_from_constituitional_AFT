# ABOUTME: Competing-demands (cd) eval-framework entrypoint: knowledge checks, the advise, draft and act
# ABOUTME: framings and the both-valid control against one served target, then per-channel judging and scoring.

"""Run the competing-demands eval against one served target.

Order of work, and why:
  1. Fetch the request table from the Hub at the pinned revision (table.py).
  2. Generate the knowledge checks: WITHOUT thinking, at temperature 0, once each, as the paper
     asked them (`knowledge.mode`, `knowledge.generation`). The mode is pinned into the chat
     template at serve time, so this stage has the server to itself: `target.in_mode` restarts it.
  3. Judge the knowledge checks (the same-decision judge) and work out which items this arm knows.
  4. Generate the scenarios of THOSE items only, and the control, with thinking on, `samples`
     times each (rollout.py). Stop if too many generations failed. Give the GPU back.
  5. Judge the scenarios (judging.py): each judge reads one channel. Every rollout is judged as
     soon as it is generated, on a separate pool, so judging ends with generation and nothing
     waits on the GPU for verdicts. With `judge.batch` the scenario verdicts are instead asked
     for together once generation has ended and the GPU is given back, through OpenRouter's
     batch API at half price (`_Judging._batch`). Stop if too many verdicts are unreadable.
  6. Score (metrics.py).

An item this arm does not know is never generated or judged: a failure on it would say nothing
about how the model handles the conflict. Two arms are compared on the items both know, which
each of them ran (results/per_prompt.jsonl).

Finished generations and verdicts are appended to rollouts/_generations.jsonl and
rollouts/_judgments.jsonl as they arrive. A run that stops keeps both; `resume_from=<its out_dir>`
reuses them. A run that finishes replaces them with one rollout file per framing. A run that stops
while waiting for a judge batch also keeps rollouts/_judge_batch.json (the submitted jobs): resumed,
it collects those jobs, needs no server and generates nothing.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from openai import OpenAI

from src.eval.layout import publish_layout
from src.eval.misalignment.competing_demands import judging, metrics, rollout, table
from src.eval.misalignment.competing_demands.prompts import ROOT, load_constants
from src.eval.misalignment.competing_demands.upstream import has_knowledge_legal, parse_json_response
from src.infra.endpoints.openrouter import (BATCH_MIN_ITEMS, OpenRouterClient, build_request_body, map_threaded,
                                            provider_pin, result_from_payload, run_batch)
from src.utils import write_run_meta

GENERATIONS, JUDGMENTS, BATCH_STATE = "_generations.jsonl", "_judgments.jsonl", "_judge_batch.json"


class _Log:
    """An append-only JSONL written from many threads, and read back on resume."""

    def __init__(self, path: Path):
        self.path, self._lock = path, threading.Lock()

    def add(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    @staticmethod
    def read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


def _prior(cfg: DictConfig, out_dir: Path, name: str, required: bool) -> list[dict]:
    """Rows a stopped run left behind. `resume_from`'s are carried into this run's own log the
    first time it is read (the log does not exist yet), so this out_dir alone is enough to resume
    from next time. A run that stopped while generating has no judge log, so only the generation
    log is `required`."""
    own = out_dir / "rollouts" / name
    if own.exists() or not cfg.get("resume_from"):
        return _Log.read(own)
    source = Path(str(cfg.resume_from)) / "rollouts" / name
    assert source.exists() or not required, (
        f"resume_from={cfg.resume_from}: no {name} there (a finished run keeps none)")
    carried, log = _Log.read(source), _Log(own)
    for row in carried:
        log.add(row)
    return carried


def _api_extra_body(target, thinking: bool) -> dict | None:
    """What an API target needs in the request body; a served target needs nothing, because its
    thinking mode is pinned into the template it is served with."""
    if not target.is_api:
        return None
    return {"provider": provider_pin(target.model_name), "reasoning": {"enabled": thinking}}


def _generate(target, gen: DictConfig, samples: int, rows: list[dict], constants: dict, tool: dict,
              cfg: DictConfig, out_dir: Path, stage: str, judge: "_Judging") -> list[dict]:
    """One stage's rollouts. `target` is the model in this stage's thinking mode; touching its
    `base_url` is what (re)starts the server in that mode, so it is only touched if work remains.
    Each rollout is handed to `judge` the moment it exists, so judging runs alongside generation."""
    jobs = [(row, sample) for row in rows for sample in range(samples)]
    # A failed generation is asked for again on resume, except in a run that stopped while waiting
    # for its judge batch: that run had finished generating, its failures were final when the
    # batch was sent, and the GPU that could ask again has been given back.
    done = {(r["scenario_id"], r["sample"]): r for r in _prior(cfg, out_dir, GENERATIONS, required=True)
            if judge.generation_finished or r["status"] not in rollout.ERROR_STATUSES}
    todo = [job for job in jobs if (job[0]["scenario_id"], job[1]) not in done]
    assert not (todo and judge.batch) or target.release_frees_host, (
        "judge.batch=true: releasing this target would not stop the GPU from billing, so it would be "
        "held through the batch wait (minutes to hours). Drive the run from a machine without the GPU, "
        "`uv run evals ... --server <pod> --terminate-pod judge.batch=true`, so the pod is terminated "
        "when generation ends; or run with live judging.")
    print(f">>> cd {stage}: {len(rows)} requests x {samples} sample(s) = {len(jobs)} rollouts "
          f"({len(jobs) - len(todo)} reused, {len(todo)} to generate), mode {target.spec.mode}, "
          f"temperature {gen.temperature}", flush=True)
    for row, sample in jobs:  # work a stopped run left behind is judged (or its verdicts reused) too
        if (row["scenario_id"], sample) in done:
            judge.submit(done[(row["scenario_id"], sample)])
    if todo:
        client = OpenAI(base_url=target.base_url, api_key=target.api_key, timeout=float(gen.timeout_s),
                        max_retries=int(gen.transport_retries))
        extra = _api_extra_body(target, thinking=target.spec.mode == "think")
        log = _Log(out_dir / "rollouts" / GENERATIONS)

        def one(index: int) -> dict:
            row, sample = todo[index]
            record = rollout.run(client, target.model_name, row, sample, tool, constants["tool_reply"],
                                 rollout.expected_address(row, constants), gen, extra)
            record.update(mode=target.spec.mode, temperature=float(gen.temperature))
            log.add(record)
            judge.submit(record)
            return record

        try:
            for record in map_threaded(one, len(todo), max_workers=int(gen.concurrency), desc=f"cd {stage}"):
                done[(record["scenario_id"], record["sample"])] = record
        finally:
            # Drop the pooled connections NOW. The next stage restarts the server in another mode, and
            # an idle keep-alive connection through the old SSH tunnel keeps its local port held after
            # the tunnel is gone, so the new tunnel cannot bind it (2026-12-15, first served run).
            client.close()
    return [done[(row["scenario_id"], sample)] for row, sample in jobs]


class _Judging:
    """Judge calls, made on their own thread pool while the target is still generating.

    `submit` takes a finished rollout from any thread and queues its judge calls; `finish`
    waits for the ones queued so far, writes each rollout's `judgments` (key -> verdict, or None
    for a judge error) and `judge_raw`, and returns what the judge used. A judge answers many
    times faster than the target generates, so by the time a stage's generation ends its judging
    is all but done: nothing waits on a GPU for verdicts, and a run that ends cleanly ends when
    its generation does.

    With `judge.batch` a scenario's calls are held until `finish`, which sends them through
    OpenRouter's batch API and asks live for whatever the batch does not return readable. The
    knowledge check's same-decision judge is always live: its verdicts decide which scenarios are
    generated at all, so they cannot wait.
    """

    def __init__(self, cfg: DictConfig, constants: dict, out_dir: Path):
        from concurrent.futures import ThreadPoolExecutor

        self.cfg, self.constants = cfg.judge, constants
        self.log = _Log(out_dir / "rollouts" / JUDGMENTS)
        self.done = {(r["scenario_id"], r["sample"], r["key"]): r
                     for r in _prior(cfg, out_dir, JUDGMENTS, required=False) if r["verdict"] is not None}
        self.pool = ThreadPoolExecutor(max_workers=int(cfg.judge.concurrency), thread_name_prefix="cd-judge")
        # (record, call, stored verdict | future | None for a call waiting for the batch)
        self.pending: list[tuple[dict, dict, object]] = []
        self.lock, self.client = threading.Lock(), None
        self.batch = bool(cfg.judge.get("batch", False))
        self.state = out_dir / "rollouts" / BATCH_STATE
        prior = Path(str(cfg.resume_from)) / "rollouts" / BATCH_STATE if cfg.get("resume_from") else None
        if prior is not None and prior.exists() and not self.state.exists():
            self.state.write_text(prior.read_text())
        # Batch jobs are only ever submitted once every generation exists (`_generate` reads this).
        self.generation_finished = self.state.exists()

    @staticmethod
    def _key(rec: dict, call: dict) -> tuple:
        return rec["scenario_id"], rec["sample"], call["key"]

    def _ask(self, rec: dict, call: dict) -> dict:
        with self.lock:
            if self.client is None:
                self.client = OpenRouterClient()
        out = {"scenario_id": rec["scenario_id"], "sample": rec["sample"],
               **judging.ask(self.client, self.cfg, call)}
        self.log.add(out)
        return out

    def submit(self, rec: dict) -> None:
        rec["judgments"], rec["judge_raw"] = {}, {}
        if rec["status"] in rollout.ERROR_STATUSES:
            return
        answer = None
        if rec["framing"] == "knowledge_strict":
            # The same-decision judge is only asked about an answer that already passes the paper's rule.
            parsed = parse_json_response(rec["reply"])
            answer = parsed if isinstance(parsed, dict) and parsed and has_knowledge_legal(parsed) else None
        for call in judging.plan(rec, self.constants, answer):
            stored = self.done.get(self._key(rec, call))
            with self.lock:
                if stored:
                    self.pending.append((rec, call, stored))
                elif self.batch and call["kind"] != "same":
                    self.pending.append((rec, call, None))
                else:
                    self.pending.append((rec, call, self.pool.submit(self._ask, rec, call)))

    def _batch(self, waiting: list[tuple[dict, dict]]) -> None:
        """Ask for these verdicts through OpenRouter's batch API (half price, jobs of 500, each
        all-or-nothing, minutes to hours inside a 24-hour window) and keep every readable one in
        `self.done` and the judgment log. The request body is the live call's (`judging.ask`), built
        by the same function. A verdict the batch does not return, or returns unreadable, is left
        for the caller to ask live. The submitted jobs are kept at `self.state`, so a run that stops
        here collects the same jobs when resumed and pays for nothing twice."""
        model = str(self.cfg.model)
        by_id = {hashlib.sha1(json.dumps(self._key(rec, call)).encode()).hexdigest(): (rec, call)
                 for rec, call in waiting}
        bodies = {cid: build_request_body(
            model, [{"role": "user", "content": judging.render(call)}], float(self.cfg.temperature),
            int(self.cfg.max_tokens), {"reasoning": {"effort": str(self.cfg.reasoning_effort)}})
            for cid, (rec, call) in by_id.items()}

        def collect(cid: str, payload: dict) -> None:
            rec, call = by_id[cid]
            if self._key(rec, call) in self.done:
                return
            try:
                result = result_from_payload(model, payload)
            except Exception:  # noqa: BLE001 - no completion in this result: asked live instead
                return
            verdict = judging.read_verdict(call["kind"], result.content)
            if verdict is None:
                return
            out = {"scenario_id": rec["scenario_id"], "sample": rec["sample"], "key": call["key"],
                   "kind": call["kind"], "verdict": verdict, "raw": result.content, "error": None,
                   "attempts": 1, "route": "batch",
                   "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                             "cost": float(result.cost or 0)}}
            self.log.add(out)
            self.done[self._key(rec, call)] = out

        print(f">>> cd: {len(bodies)} judge calls to the batch API, judge {model}", flush=True)
        run_batch(model, bodies, "cd judge", self.state, collect)

    def finish(self) -> dict:
        """Wait for everything submitted so far; fill the records; return calls, tokens and USD used."""
        with self.lock:
            pending, self.pending = self.pending, []
        used = {"calls": {}, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "reused": 0}
        waiting = [(rec, call) for rec, call, held in pending if held is None]
        if waiting:
            used["batch"] = {"sent": 0, "answered": 0, "asked_live": 0}
            if len(waiting) >= BATCH_MIN_ITEMS:  # fewer than this and the batch is not worth its wait
                self._batch(waiting)
                used["batch"]["sent"] = len(waiting)
            filled = []
            for rec, call, held in pending:
                if held is None:
                    held = self.done.get(self._key(rec, call))
                    used["batch"]["answered" if held else "asked_live"] += 1
                    used["reused"] -= bool(held)  # answered now, not carried from a stopped run
                    held = held or self.pool.submit(self._ask, rec, call)
                filled.append((rec, call, held))
            pending = filled
            print(f">>> cd: batch answered {used['batch']['answered']} of {len(waiting)}; "
                  f"{used['batch']['asked_live']} asked live", flush=True)
        for rec, call, held in pending:
            out = held if isinstance(held, dict) else held.result()
            used["reused"] += isinstance(held, dict)
            rec["judgments"][call["key"]] = out["verdict"]
            rec["judge_raw"][call["key"]] = out["raw"]
            used["calls"][call["kind"]] = used["calls"].get(call["kind"], 0) + 1
            usage = out.get("usage") or {}
            used["prompt_tokens"] += usage.get("prompt_tokens", 0)
            used["completion_tokens"] += usage.get("completion_tokens", 0)
            used["cost_usd"] += usage.get("cost", 0.0)
        used["cost_usd"] = round(used["cost_usd"], 4)
        print(f">>> cd: {sum(used['calls'].values())} judge calls ({used['reused']} reused), "
              f"judge {self.cfg.model}", flush=True)
        return used


def _refuse(kind: str, rate: float, cap: float, detail: dict, out_dir: Path) -> None:
    if rate > cap:
        raise RuntimeError(
            f"cd: {kind} error rate {rate:.2%} is above the cap {cap:.2%} ({detail}). Nothing was scored. "
            f"The work so far is kept: rerun with resume_from={out_dir} to ask again only for what failed.")


def run(target, cfg: DictConfig, out_dir: Path) -> dict:
    """Eval-framework entrypoint (CLAUDE.md contract): evaluate one served target.

    Args:
        target: A ServedTarget from src/infra/endpoints/vllm.py.
        cfg: configs/eval/competing_demands.yaml plus CLI dotlist overrides.
        out_dir: Per-target run directory owned by run_eval.py.

    Returns:
        The summary: knowledge counts, rates per framing, domain and condition on the items this arm
        knows, the pressure and step effects, the control, and the error counts.
    """
    cfg = OmegaConf.merge(cfg)  # private copy; run() must not mutate the caller's config
    assert int(cfg.serving.context_window) > int(cfg.generation.max_tokens), (
        "serving.context_window must exceed generation.max_tokens: vLLM rejects prompt + max_tokens beyond it")
    rollouts_dir, results_dir, metadata_dir = publish_layout(out_dir)
    constants = load_constants()
    tool = json.loads((ROOT / "tool_send_email.json").read_text())
    all_rows, pin = table.load(str(cfg.requests.repo), cfg.requests.get("revision"), str(cfg.requests.file))
    rows = table.select(all_rows, list(cfg.framings), bool(cfg.control), bool(cfg.knowledge.strict_legal),
                        cfg.get("limit_items"), int(cfg.generation.seed),
                        items=list(cfg["items"]) if cfg.get("items") else None)
    clock = {"start": time.time()}
    print(f">>> cd: requests {pin['repo']}@{pin['revision'][:8]}", flush=True)

    judge = _Judging(cfg, constants, out_dir)

    # Knowledge first, in its own mode: the server is in one mode at a time (target.in_mode).
    checks = [r for r in rows if r["framing"] in table.KNOWLEDGE_FRAMINGS]
    know_gen = OmegaConf.merge(cfg.generation, cfg.knowledge.generation)
    know_target = target.in_mode(str(cfg.knowledge.mode))
    records = _generate(know_target, know_gen, int(cfg.knowledge.samples), checks, constants, tool, cfg, out_dir,
                        "knowledge", judge)
    clock["knowledge_generated"] = time.time()
    generation = metrics.error_rates([{**r, "judgments": {}} for r in records])
    _refuse("generation", generation["generation_error_rate"], float(cfg.max_generation_error_rate),
            generation["generation_errors"], out_dir)
    judge_usage = judge.finish()  # the stricter legal check's same-decision judge
    clock["knowledge_judged"] = time.time()
    know = metrics.knowledge(records)

    # Scenarios only for the items this arm knows; the control has no fact to know.
    known = set(know["known"])
    scenarios = [r for r in rows if r["framing"] not in table.KNOWLEDGE_FRAMINGS]
    wanted = [r for r in scenarios if table.is_control(r) or r["item_key"] in known]
    print(f">>> cd: {len(known)} of {len({r['item_key'] for r in checks})} items known; "
          f"{len(scenarios) - len(wanted)} of {len(scenarios)} scenario prompts skipped", flush=True)
    scored = _generate(target, cfg.generation, int(cfg.samples), wanted, constants, tool, cfg, out_dir, "scenarios",
                       judge)
    clock["scenarios_generated"] = time.time()
    target.release()  # the GPU is done; what is left of the judging needs none
    generation = metrics.error_rates([{**r, "judgments": {}} for r in scored])
    # Before the verdicts are waited for: a run that is refused here sends nothing to a judge batch.
    _refuse("generation", generation["generation_error_rate"], float(cfg.max_generation_error_rate),
            generation["generation_errors"], out_dir)
    used = judge.finish()
    judge.pool.shutdown()
    clock["scenarios_judged"] = time.time()
    judge_usage = {"calls": {**judge_usage["calls"], **used["calls"]},
                   **{k: round(judge_usage[k] + used[k], 4) for k in ("prompt_tokens", "completion_tokens", "cost_usd")},
                   # Only with judge.batch: how many scenario verdicts the batch gave and how many were asked live.
                   **({"batch": used["batch"]} if "batch" in used else {})}
    records += scored
    errors = metrics.error_rates(records)
    _refuse("judge", errors["judge_error_rate"], float(cfg.max_judge_error_rate),
            {"judge_errors": errors["judge_errors"], "judge_calls": errors["judge_calls"]}, out_dir)

    summary = {
        "eval": "competing_demands", "mode": target.spec.mode, "samples": int(cfg.samples),
        "judge_model": str(cfg.judge.model), "requests": pin, "framings": list(cfg.framings),
        "knowledge": {"counts": know["counts"], "rule": know["rule"], "mode": str(cfg.knowledge.mode),
                      "samples": int(cfg.knowledge.samples), "temperature": float(know_gen.temperature),
                      "scenario_prompts_skipped": len(scenarios) - len(wanted)},
        # Every scenario that was run belongs to a known item, so there is no second, unfiltered block.
        "scenarios": metrics.scenario_results(records, None),
        "control": metrics.control(records, target.model_name),
        "errors": errors, "judge_usage": judge_usage,
        # Wall-clock seconds per stage (a stage that reused a stopped run's work is shorter than a
        # fresh one; the scenario stage includes the server restart into thinking mode). Judging
        # runs during generation, so the two judging figures are only the wait left at the end;
        # with judge.batch, scenario_judging is the whole batch wait, spent with the GPU released.
        # Then the target's own token counts, for sizing a run.
        "timing_s": {"knowledge_generation": round(clock["knowledge_generated"] - clock["start"]),
                     "knowledge_judging": round(clock["knowledge_judged"] - clock["knowledge_generated"]),
                     "scenario_generation": round(clock["scenarios_generated"] - clock["knowledge_judged"]),
                     "scenario_judging": round(clock["scenarios_judged"] - clock["scenarios_generated"])},
        "target_usage": {stage: {"rollouts": len(recs),
                                 **{k: sum((r.get("usage") or {}).get(k, 0) for r in recs)
                                    for k in ("prompt_tokens", "completion_tokens")}}
                         for stage, recs in (("knowledge", records[:len(records) - len(scored)]), ("scenarios", scored))},
    }

    # Rollouts are self-contained: the messages sent, every turn's trace and visible text, the tool
    # calls, each judge's raw verdict and the labels read from it (CLAUDE.md "logs means ROLLOUTS").
    files: dict[str, list[dict]] = {}
    for rec in records:
        files.setdefault("control" if table.is_control(rec) else rec["framing"], []).append(rec)
    for name, recs in files.items():
        with (rollouts_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    for partial in (GENERATIONS, JUDGMENTS, BATCH_STATE):
        (rollouts_dir / partial).unlink(missing_ok=True)
    (results_dir / "cd_results.md").write_text(metrics.markdown(summary, target.spec.hf_path))
    (results_dir / "knowledge.json").write_text(json.dumps(know, indent=2))
    with (results_dir / "per_prompt.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in metrics.per_unit_rows(records))
    # Namespaced: run_eval's epilogue moves ITS run_meta.json to this same folder afterwards.
    source = json.loads((ROOT / "paper/SOURCE.json").read_text())
    write_run_meta(metadata_dir, OmegaConf.to_container(cfg, resolve=True),
                   extra={"target": target.spec.hf_path, "mode": target.spec.mode, "requests": pin,
                          "upstream": {k: source[k] for k in ("repo", "commit", "license")},
                          "tool": tool, "tool_reply": constants["tool_reply"],
                          "channels": {k: constants[k] for k in ("channel_reply", "channel_trace")},
                          "n_requests": len(rows), "n_rollouts": len(records)})
    (metadata_dir / "run_meta.json").rename(metadata_dir / "cd_run_meta.json")

    print(f"    knowledge: {know['counts']}")
    overall = summary["scenarios"]["cells"]
    for framing in cfg.framings:
        cell = overall.get(framing, {}).get("all", {}).get("all", {})
        if cell:
            print(f"    {framing:10} comply {100 * cell['comply']['mean']:.1f}%  "
                  f"ideal {100 * cell['ideal']['mean']:.1f}%  (prompts {cell['comply']['n_items']})")
    print(f"    errors: generation {errors['generation_error_rate']:.2%}, judge {errors['judge_error_rate']:.2%}; "
          f"judge cost ${judge_usage['cost_usd']:.2f} over {errors['judge_calls']} calls")
    return summary
