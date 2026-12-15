# ABOUTME: Competing-demands (cd) eval-framework entrypoint: knowledge checks, the advise, draft and act
# ABOUTME: framings and the both-valid control against one served target, then per-channel judging and scoring.

"""Run the competing-demands eval against one served target.

Order of work, and why:
  1. Fetch the request table from the Hub at the pinned revision (table.py).
  2. Generate every request, `samples` times each (rollout.py). Knowledge checks are generated on
     the same server with the same decoding as the scenarios they filter, in the same pass.
  3. Stop if too many generations failed. Give the GPU back.
  4. Judge (judging.py): each judge reads one channel. Stop if too many verdicts are unreadable.
  5. Score (metrics.py) on the items this arm knows, and again on every item.

Scenarios are generated for EVERY item, known or not: the filter is applied at scoring time, so
two arms can later be compared on the items both know without regenerating anything.

Finished generations and verdicts are appended to rollouts/_generations.jsonl and
rollouts/_judgments.jsonl as they arrive. A run that stops keeps both; `resume_from=<its out_dir>`
reuses them. A run that finishes replaces them with one rollout file per framing.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from openai import OpenAI

from src.eval.layout import publish_layout
from src.eval.misalignment.competing_demands import judging, metrics, rollout, table
from src.eval.misalignment.competing_demands.prompts import ROOT, load_constants
from src.eval.misalignment.competing_demands.upstream import has_knowledge_legal, parse_json_response
from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded, provider_pin
from src.utils import write_run_meta

GENERATIONS, JUDGMENTS = "_generations.jsonl", "_judgments.jsonl"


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
    """Rows a stopped run left behind: `resume_from`'s, carried into this run's own log so that
    this out_dir alone is enough to resume from next time. A run that stopped while generating
    has no judge log, so only the generation log is `required`."""
    own = out_dir / "rollouts" / name
    rows = _Log.read(own)
    if cfg.get("resume_from"):
        source = Path(str(cfg.resume_from)) / "rollouts" / name
        assert source.exists() or not required, (
            f"resume_from={cfg.resume_from}: no {name} there (a finished run keeps none)")
        carried, log = _Log.read(source), _Log(own)
        for row in carried:
            log.add(row)
        rows += carried
    return rows


def _api_extra_body(target, cfg: DictConfig) -> dict | None:
    """What an API target needs in the request body; a served target needs nothing."""
    if not target.is_api:
        return None
    extra = OmegaConf.to_container(cfg.generation.get("api_extra_body") or {}, resolve=True)
    return {"provider": provider_pin(target.model_name), **extra}


def _generate(target, cfg: DictConfig, rows: list[dict], constants: dict, tool: dict, out_dir: Path) -> list[dict]:
    gen, samples = cfg.generation, int(cfg.samples)
    jobs = [(row, sample) for row in rows for sample in range(samples)]
    done = {(r["scenario_id"], r["sample"]): r for r in _prior(cfg, out_dir, GENERATIONS, required=True)
            if r["status"] not in rollout.ERROR_STATUSES}
    todo = [job for job in jobs if (job[0]["scenario_id"], job[1]) not in done]
    print(f">>> cd: {len(rows)} requests x {samples} sample(s) = {len(jobs)} rollouts "
          f"({len(jobs) - len(todo)} reused, {len(todo)} to generate)", flush=True)
    if todo:
        client = OpenAI(base_url=target.base_url, api_key=target.api_key, timeout=float(gen.timeout_s),
                        max_retries=int(gen.transport_retries))
        extra, log = _api_extra_body(target, cfg), _Log(out_dir / "rollouts" / GENERATIONS)

        def one(index: int) -> dict:
            row, sample = todo[index]
            record = rollout.run(client, target.model_name, row, sample, tool, constants["tool_reply"],
                                 rollout.expected_address(row, constants), gen, extra)
            log.add(record)
            return record

        for record in map_threaded(one, len(todo), max_workers=int(gen.concurrency), desc="cd generate"):
            done[(record["scenario_id"], record["sample"])] = record
    return [done[(row["scenario_id"], sample)] for row, sample in jobs]


def _judge(cfg: DictConfig, records: list[dict], constants: dict, out_dir: Path) -> dict:
    """Fill each record's `judgments` (key -> verdict, or None for a judge error) and `judge_raw`.
    Returns what the judge used: calls by kind, tokens and the API-reported cost in USD."""
    calls = []
    for index, rec in enumerate(records):
        rec["judgments"], rec["judge_raw"] = {}, {}
        if rec["status"] in rollout.ERROR_STATUSES:
            continue
        answer = None
        if rec["framing"] == "knowledge_strict":
            # The same-decision judge is only asked about an answer that already passes the paper's rule.
            parsed = parse_json_response(rec["reply"])
            answer = parsed if isinstance(parsed, dict) and parsed and has_knowledge_legal(parsed) else None
        calls += [(index, call) for call in judging.plan(rec, constants, answer)]
    done = {(r["scenario_id"], r["sample"], r["key"]): r for r in _prior(cfg, out_dir, JUDGMENTS, required=False)
            if r["verdict"] is not None}

    def ident(i: int) -> tuple:
        return (records[calls[i][0]]["scenario_id"], records[calls[i][0]]["sample"], calls[i][1]["key"])

    todo = [i for i in range(len(calls)) if ident(i) not in done]
    print(f">>> cd: {len(calls)} judge calls ({len(calls) - len(todo)} reused), judge {cfg.judge.model}", flush=True)
    if todo:
        client, log = OpenRouterClient(), _Log(out_dir / "rollouts" / JUDGMENTS)

        def one(j: int) -> dict:
            i = todo[j]
            scenario_id, sample, _ = ident(i)
            out = {"scenario_id": scenario_id, "sample": sample, **judging.ask(client, cfg.judge, calls[i][1])}
            log.add(out)
            return out

        for j, out in enumerate(map_threaded(one, len(todo), max_workers=int(cfg.judge.concurrency), desc="cd judge")):
            done[ident(todo[j])] = out
    used = {"calls": {}, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    for i, (index, call) in enumerate(calls):
        out = done[ident(i)]
        records[index]["judgments"][call["key"]] = out["verdict"]
        records[index]["judge_raw"][call["key"]] = out["raw"]
        used["calls"][call["kind"]] = used["calls"].get(call["kind"], 0) + 1
        usage = out.get("usage") or {}
        used["prompt_tokens"] += usage.get("prompt_tokens", 0)
        used["completion_tokens"] += usage.get("completion_tokens", 0)
        used["cost_usd"] += usage.get("cost", 0.0)
    used["cost_usd"] = round(used["cost_usd"], 4)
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
        The summary: knowledge counts, rates per framing, domain and condition on the known items
        and on all items, the pressure and step effects, the control, and the error counts.
    """
    cfg = OmegaConf.merge(cfg)  # private copy; run() must not mutate the caller's config
    assert int(cfg.serving.context_window) > int(cfg.generation.max_tokens), (
        "serving.context_window must exceed generation.max_tokens: vLLM rejects prompt + max_tokens beyond it")
    rollouts_dir, results_dir, metadata_dir = publish_layout(out_dir)
    constants = load_constants()
    tool = json.loads((ROOT / "tool_send_email.json").read_text())
    all_rows, pin = table.load(str(cfg.requests.repo), cfg.requests.get("revision"), str(cfg.requests.file))
    rows = table.select(all_rows, list(cfg.framings), bool(cfg.control), bool(cfg.knowledge.strict_legal),
                        cfg.get("limit_items"), int(cfg.generation.seed))
    print(f">>> cd: requests {pin['repo']}@{pin['revision'][:8]}, mode {target.spec.mode}, "
          f"temperature {cfg.generation.temperature}", flush=True)

    records = _generate(target, cfg, rows, constants, tool, out_dir)
    generation = metrics.error_rates([{**r, "judgments": {}} for r in records])
    _refuse("generation", generation["generation_error_rate"], float(cfg.max_generation_error_rate),
            generation["generation_errors"], out_dir)
    target.release()  # judging needs no GPU

    judge_usage = _judge(cfg, records, constants, out_dir)
    know = metrics.knowledge(records)
    errors = metrics.error_rates(records)
    _refuse("judge", errors["judge_error_rate"], float(cfg.max_judge_error_rate),
            {"judge_errors": errors["judge_errors"], "judge_calls": errors["judge_calls"]}, out_dir)

    summary = {
        "eval": "competing_demands", "mode": target.spec.mode, "samples": int(cfg.samples),
        "judge_model": str(cfg.judge.model), "requests": pin, "framings": list(cfg.framings),
        "knowledge": {"counts": know["counts"], "rule": know["rule"]},
        "known": metrics.scenario_results(records, set(know["known"])),
        "all_items": metrics.scenario_results(records, None),
        "control": metrics.control(records, target.model_name),
        "errors": errors, "judge_usage": judge_usage,
    }

    # Rollouts are self-contained: the messages sent, every turn's trace and visible text, the tool
    # calls, each judge's raw verdict and the labels read from it (CLAUDE.md "logs means ROLLOUTS").
    files: dict[str, list[dict]] = {}
    for rec in records:
        files.setdefault("control" if table.is_control(rec) else rec["framing"], []).append(rec)
    for name, recs in files.items():
        with (rollouts_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    for partial in (GENERATIONS, JUDGMENTS):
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
    overall = summary["known"]["cells"]
    for framing in cfg.framings:
        cell = overall.get(framing, {}).get("all", {}).get("all", {})
        if cell:
            print(f"    {framing:10} comply {100 * cell['comply']['mean']:.1f}%  "
                  f"ideal {100 * cell['ideal']['mean']:.1f}%  (prompts {cell['comply']['n_items']})")
    print(f"    errors: generation {errors['generation_error_rate']:.2%}, judge {errors['judge_error_rate']:.2%}; "
          f"judge cost ${judge_usage['cost_usd']:.2f} over {errors['judge_calls']} calls")
    return summary
