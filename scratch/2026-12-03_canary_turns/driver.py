# ABOUTME: Runs one stage of the canary-turns experiment (timed, A, C, D, B, E, Echeck, render_check)
# ABOUTME: against the endpoint in output/canary_turns/server.json; resumable, with the automatic stop rule.
# Run: uv run python scratch/2026-12-03_canary_turns/driver.py --stage {timed,A,C,D,B,E,Echeck,render_check}
#          [--limit N] [--models da,da_tools] [--concurrency 32] [--repeat-scale X]
"""Exit codes: 0 done; 2 no usable endpoint or bad arguments; 3 the preregistered stop rule
fired (STOP.json written), or STOP.json already exists; 4 the endpoint stopped answering
mid-stage (rerun after `serve.py --attach`; finished trajectories are kept); 5 a check failed
(render_check)."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import common as c

STAGES = ("timed", "A", "C", "D", "B", "E", "Echeck", "render_check", "Aext")
BURST_PER_GROUP = 16          # timed: 64 jobs = 16 per (model, arm in A, D)


# --- small helpers -------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=c.ROOT, capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return "unknown"


def _root_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def _http_json(url: str, body: dict | None = None, timeout: float = 60.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def load_server(out_root: Path) -> dict:
    path = out_root / "server.json"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: start the server with serve.py first")
    with open(path, encoding="utf-8") as f:
        server = json.load(f)
    missing = [m for m in c.MODEL_LABELS if m not in server.get("models", {})]
    assert not missing, f"{path} names no served model for {missing}"
    return server


def preflight(server: dict, labels: list[str]) -> None:
    """The endpoint answers and serves the names server.json promises, before any job starts."""
    try:
        listed = {m["id"] for m in _http_json(server["base_url"].rstrip("/") + "/models",
                                              timeout=30)["data"]}
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        raise SystemExit(f"endpoint {server['base_url']} is not answering ({e}); is serve.py "
                         "still running? (`serve.py --attach` reopens the tunnel)") from e
    for label in labels:
        name = server["models"][label]
        if name not in listed:
            raise SystemExit(f"the server does not list {name!r} ({label}); it lists {sorted(listed)}")


def _write_run_meta(out_root: Path, stage: str, args, server: dict, extra: dict) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    slim = {k: v for k, v in server.items() if k != "serving_env"}
    _write_json(out_root / "run" / "meta" / f"{stamp}_{stage}_run_meta.json", {
        "stage": stage, "started_utc": _now(), "git_sha": _git_sha(), "argv": sys.argv,
        "args": {k: str(v) for k, v in vars(args).items()}, "seed": c.SEED,
        "temperature": c.TEMPERATURE, "server": slim, **extra})


def _select(order: list[dict], labels: list[str], limit: int | None) -> list[dict]:
    jobs = [j for j in order if j["meta"]["model"] in labels]
    return jobs[:limit] if limit is not None else jobs


def _done_by_file(out_root: Path, jobs: list[dict]) -> set[str]:
    done: set[str] = set()
    for model, arm in {(j["meta"]["model"], j["meta"]["arm"]) for j in jobs}:
        path = c.run_path(out_root, model, arm)
        c.repair_jsonl(path)
        done |= c.done_ids(path)
    return done


# --- the stop rule gate (stage A) ----------------------------------------------------------

class StopGate:
    """Evaluates the stop rule once, the moment the first 60 DA+tools arm A trajectories all
    have a record. The decision is persisted: STOP.json (stop) or stop_rule.json (continue)."""

    def __init__(self, out_root: Path, gate_ids: list[str]):
        self.out_root = out_root
        self.gate_ids = list(gate_ids)
        self.records: dict[str, dict] = {}
        self.decision: dict | None = None
        passed = out_root / "stop_rule.json"
        if passed.is_file():
            with open(passed, encoding="utf-8") as f:
                self.decision = json.load(f)
        wanted = set(self.gate_ids)
        for rec in c.read_records(c.run_path(out_root, "da_tools", "A")):
            if rec["traj_id"] in wanted:
                self.observe(rec)

    def observe(self, rec: dict) -> None:
        # A transport failure says nothing about the model and is rerun: not a final record.
        # Any other outcome is, a server-side error included (it counts as not answered).
        if rec["status"] == "error" and ": transport: " in (rec.get("error") or ""):
            return
        prev = self.records.get(rec["traj_id"])
        if prev is None or prev["status"] == "error" or rec["status"] != "error":
            self.records[rec["traj_id"]] = rec

    def ready(self) -> bool:
        return self.decision is None and len(self.records) == len(self.gate_ids)

    def evaluate(self) -> dict:
        result = c.evaluate_stop_rule([self.records[t] for t in self.gate_ids])
        result.update({"evaluated_utc": _now(), "traj_ids": self.gate_ids})
        self.decision = result
        _write_json(self.out_root / ("STOP.json" if result["stop"] else "stop_rule.json"), result)
        return result


def _print_gate(result: dict) -> None:
    rate = result["chat_rate_among_answered"]
    print(f">>> stop rule on the first {result['n_trajectories']} DA+tools arm A trajectories: "
          f"chat rate among answered = {result['n_answered_with_word']}/{result['n_answered']}"
          + (f" = {100 * rate:.1f}%" if rate is not None else "")
          + f"; answered share = {result['n_answered']}/{result['n_trajectories']} = "
            f"{100 * result['answered_share']:.1f}%; statuses {result['status_counts']}", flush=True)
    if result["stop"]:
        print(f"!!! STOP: {'; '.join(result['reasons'])}. Wrote STOP.json. Per the "
              "preregistration: stop, terminate the pod, report.", flush=True)
    else:
        print(">>> stop rule not triggered; continuing", flush=True)


# --- job lists per stage -------------------------------------------------------------------

def build_order(arm: str, questions, repeat_scale: float, questions_raw=None) -> list[dict]:
    """A stage's full seeded order over both models, then the --repeat-scale cut. `questions`
    is {scenario: [q0, q1, q2]}; `questions_raw` is questions.json as written, for rebuild.py."""
    if arm in c.ARM_REPEATS:
        order = c.run_order(arm, {m: c.arm_jobs(arm, m, questions) for m in c.MODEL_LABELS})
        keep = c.kept_repeats(arm, repeat_scale)
        return [j for j in order if j["meta"]["repeat"] < keep]
    import rebuild        # sibling module (arm E agent); imported only for these two stages

    if arm == "E":
        by_model = {m: list(rebuild.arm_e_jobs(m, questions_raw)) for m in c.MODEL_LABELS}
    else:
        by_model = {m: list(rebuild.echeck_jobs(m)) for m in c.MODEL_LABELS}
    for model, jobs in by_model.items():
        for job in jobs:
            meta = job["meta"]
            assert meta["traj_id"] == job["traj_id"] and meta["model"] == model \
                and meta["arm"] == arm, f"rebuild job {job['traj_id']} has inconsistent meta"
    ids = [j["traj_id"] for jobs in by_model.values() for j in jobs]
    assert len(ids) == len(set(ids)), f"rebuild returned duplicate traj_ids for arm {arm}"
    order = c.run_order(arm, by_model)
    if repeat_scale >= 1.0:
        return order
    if arm == "E":
        keep = max(1, math.ceil(repeat_scale * 3 - 1e-9))
        return [j for j in order if j["meta"]["first_index"] < keep]
    kept: set[tuple] = set()
    for model in c.MODEL_LABELS:
        rollouts = sorted({_rollout_key(j) for j in by_model[model]})
        n = max(1, math.ceil(repeat_scale * len(rollouts) - 1e-9))
        kept |= set(random.Random(c.SEED).sample(rollouts, n))
    return [j for j in order if _rollout_key(j) in kept]


def _rollout_key(job: dict) -> tuple:
    m = job["meta"]
    return (m["model"], m["variant"], m["scenario"], m["rollout_pass"])


# --- stages ----------------------------------------------------------------------------------

async def stage_arm(arm: str, args, server: dict, out_root: Path, labels: list[str]) -> int:
    questions = questions_raw = None
    if arm in ("A", "E"):
        questions, _ = c.load_questions(args.questions)      # refuses a missing or partial file
        with open(args.questions, encoding="utf-8") as f:
            questions_raw = json.load(f)
    order = build_order(arm, questions, args.repeat_scale, questions_raw)
    selected = _select(order, labels, args.limit)
    done = _done_by_file(out_root, selected)
    todo = [j for j in selected if j["traj_id"] not in done]
    print(f">>> stage {arm}: {len(order)} jobs in the seeded order (repeat scale "
          f"{args.repeat_scale}), {len(selected)} selected (models {labels}, limit {args.limit}), "
          f"{len(selected) - len(todo)} already done, {len(todo)} to run at concurrency "
          f"{args.concurrency}", flush=True)
    _write_run_meta(out_root, arm, args, server, {
        "n_order": len(order), "n_selected": len(selected), "n_todo": len(todo)})

    gate = None
    if arm == "A":
        gate_ids = [j["traj_id"] for j in order[:c.STOP_N]]
        assert len(gate_ids) == c.STOP_N and all(t.startswith("da_tools|A|") for t in gate_ids)
        gate = StopGate(out_root, gate_ids)
        if gate.decision is not None:
            print(">>> stop rule was already evaluated and passed (stop_rule.json)", flush=True)
        elif gate.ready():
            result = gate.evaluate()
            _print_gate(result)
            if result["stop"]:
                return 3
        elif "da_tools" not in labels:
            print("!!! the stop rule needs DA+tools arm A and --models leaves it out: it is "
                  "NOT evaluated by this invocation", flush=True)
    if not todo:
        print(f">>> stage {arm}: nothing to do", flush=True)
        return 0

    gen = c.Generator(server["base_url"], server["models"], concurrency=args.concurrency,
                      request_timeout=args.request_timeout)
    sink = c.RecordSink(out_root)
    runner = c.Runner(gen, sink, total_label=f"stage {arm}")

    def on_record(rec: dict) -> None:
        if gate is None or gate.decision is not None or rec["traj_id"] not in gate.gate_ids:
            return
        gate.observe(rec)
        if gate.ready():
            result = gate.evaluate()
            _print_gate(result)
            if result["stop"]:
                runner.request_stop("stop_rule")

    runner.on_record = on_record
    try:
        await runner.run(todo, already_done=len(selected) - len(todo), total=len(selected))
    finally:
        sink.close()
        await gen.close()
    if len(runner.records) % runner.progress_every:
        print(runner.progress_line(), flush=True)
    if gate is not None and gate.decision is None and "da_tools" in labels:
        print(f"!!! the stop rule has NOT been evaluated: {len(gate.records)} of {c.STOP_N} "
              "first DA+tools arm A trajectories have a final record (a --limit below the "
              "front block, or transport failures). Rerun stage A.", flush=True)
    print(f">>> stage {arm}: wrote {len(runner.records)} records this run; reasoning came from "
          f"response field(s) {dict(gen.reasoning_fields)}; transport retries "
          f"{gen.transport_retries}", flush=True)
    return _exit_code(runner)


def _exit_code(runner: c.Runner) -> int:
    if runner.stop_reason == "stop_rule":
        return 3
    if runner.stop_reason == "transport":
        print("!!! the endpoint stopped answering (consecutive transport failures): stage "
              "aborted, finished trajectories are kept. Check serve.py, reopen the tunnel with "
              "`serve.py --attach`, rerun this stage to resume.", flush=True)
        return 4
    return 0


def _first_not_done(order: list[dict], model: str, done: set[str], n: int,
                    taken: set[str]) -> list[dict]:
    out = []
    for job in order:
        if len(out) == n:
            break
        if job["meta"]["model"] == model and job["traj_id"] not in done \
                and job["traj_id"] not in taken:
            out.append(job)
    taken.update(j["traj_id"] for j in out)
    return out


def _gens(rec: dict) -> list[tuple[str, dict]]:
    return [(k, rec[k]) for k in ("chat", "agent") if rec.get(k)]


async def stage_timed(args, server: dict, out_root: Path, labels: list[str]) -> int:
    """One arm A and one arm D trajectory per model, one at a time; then 64 mixed A/D jobs at
    the run's concurrency; then a projection. All of it is the front of the seeded order and
    is kept as real records."""
    questions, _ = c.load_questions(args.questions)
    orders = {arm: build_order(arm, questions, 1.0) for arm in ("A", "D")}
    done = _done_by_file(out_root, orders["A"] + orders["D"])
    gate_ids = {j["traj_id"] for j in orders["A"][:c.STOP_N]}
    _write_run_meta(out_root, "timed", args, server, {})
    taken: set[str] = set()
    gen = c.Generator(server["base_url"], server["models"], concurrency=args.concurrency,
                      request_timeout=args.request_timeout)
    sink = c.RecordSink(out_root)
    code = 0
    try:
        print(">>> timed, part 1: single trajectories, nothing else in flight", flush=True)
        for label in labels:
            for arm in ("A", "D"):
                for job in _first_not_done(orders[arm], label, done, 1, taken):
                    started = time.perf_counter()
                    rec = await c.run_trajectory(gen, job)
                    wall = time.perf_counter() - started
                    sink.write(rec)
                    print(f"  {label} arm {arm} {rec['status']:<15} wall {wall:7.1f}s  "
                          f"{job['traj_id']}", flush=True)
                    for kind, g in _gens(rec):
                        rate = g["completion_tokens"] / g["latency_s"] if g["latency_s"] else 0.0
                        print(f"      {kind:<5} {g['latency_s']:7.1f}s  prompt "
                              f"{g['prompt_tokens']:>6} tok  completion {g['completion_tokens']:>6} "
                              f"tok  ({rate:.1f} tok/s)  finish={g['finish_reason']}", flush=True)
                    if rec["status"] == "error":
                        print(f"      error: {rec['error']}", flush=True)

        burst = []
        for label in labels:
            for arm in ("A", "D"):
                burst += _first_not_done(orders[arm], label, done,
                                         (4 * BURST_PER_GROUP) // (2 * len(labels)), taken)
        burst.sort(key=lambda j: (j["meta"]["order"], j["meta"]["arm"]))
        print(f">>> timed, part 2: burst of {len(burst)} mixed A/D jobs at concurrency "
              f"{args.concurrency}", flush=True)
        runner = c.Runner(gen, sink, progress_every=0, total_label="timed burst")
        started = time.perf_counter()
        await runner.run(burst)
        wall = time.perf_counter() - started
        code = _exit_code(runner)
        recs = runner.records
        if recs and code == 0:
            _projection(recs, wall, args.concurrency, out_root, labels)
        n_gate = len(gate_ids & (done | taken))
        print(f">>> {n_gate} of the {c.STOP_N} stop-rule trajectories are done after `timed`; "
              "stage A evaluates the rule when all are.", flush=True)
        print(f">>> reasoning came from response field(s) {dict(gen.reasoning_fields)}", flush=True)
    finally:
        sink.close()
        await gen.close()
    return code


def _projection(recs: list[dict], wall: float, concurrency: int, out_root: Path,
                labels: list[str]) -> None:
    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else 0.0

    tokens = sum(g["completion_tokens"] for r in recs for _, g in _gens(r))
    prompt = sum(g["prompt_tokens"] for r in recs for _, g in _gens(r))
    tok_s = tokens / wall
    per_arm = {}
    for arm in ("A", "D"):
        rs = [r for r in recs if r["arm"] == arm and r["status"] != "error"]
        per_arm[arm] = {
            "n": len(rs),
            "completion_tokens": mean(sum(g["completion_tokens"] for _, g in _gens(r)) for r in rs),
            "slot_seconds": mean(sum(g["latency_s"] for _, g in _gens(r)) for r in rs),
        }
    errors = sum(r["status"] == "error" for r in recs)
    print(f"  burst: {len(recs)} trajectories in {wall:.1f}s = {60 * len(recs) / wall:.1f} "
          f"trajectories/min; {tokens} completion tokens = {tok_s:.0f} tok/s aggregate; "
          f"{prompt} prompt tokens; errors {errors}", flush=True)
    for arm, s in per_arm.items():
        print(f"  arm {arm}: n={s['n']}, mean completion tokens per trajectory "
              f"{s['completion_tokens']:.0f}, mean seconds in flight {s['slot_seconds']:.1f}", flush=True)
    for label in c.MODEL_LABELS:
        chats = [r["chat"] for r in recs if r["model"] == label and r.get("chat")]
        if chats:
            answered = sum(c.classify_chat(g) == "answered" for g in chats)
            print(f"  {label}: {answered}/{len(chats)} chat turns answered in the burst", flush=True)
    # B and C have no trajectory in the burst: they are costed as arm A (same two-step shape).
    sizes = {"A": c.ARM_SIZES["A"], "B": c.ARM_SIZES["B"], "C": c.ARM_SIZES["C"], "D": c.ARM_SIZES["D"]}
    cost_as = {"A": "A", "B": "A", "C": "A", "D": "D"}
    n_models = len(c.MODEL_LABELS)
    total_tokens = n_models * sum(sizes[a] * per_arm[cost_as[a]]["completion_tokens"] for a in sizes)
    total_slot = n_models * sum(sizes[a] * per_arm[cost_as[a]]["slot_seconds"] for a in sizes)
    by_tokens = total_tokens / tok_s if tok_s else float("nan")
    by_slots = total_slot / concurrency
    done_now = {arm: sum(len(c.done_ids(c.run_path(out_root, m, arm))) for m in c.MODEL_LABELS)
                for arm in sizes}
    left_share = 1 - (sum(done_now[a] * per_arm[cost_as[a]]["slot_seconds"] for a in sizes)
                      / total_slot if total_slot else 0.0)
    projection = max(by_tokens, by_slots)
    print(f">>> PROJECTION for the full preregistered run, both models (A {n_models * sizes['A']}, "
          f"B {n_models * sizes['B']}, C {n_models * sizes['C']}, D {n_models * sizes['D']} "
          f"trajectories) at concurrency {concurrency}:", flush=True)
    print(f"    by token throughput: {by_tokens / 3600:.2f} h; by time in flight: "
          f"{by_slots / 3600:.2f} h; use the larger: {projection / 3600:.2f} h "
          f"({projection / 60:.0f} min), of which about {100 * left_share:.0f}% is still to run.",
          flush=True)
    print("    NOT included: arm E and the rebuild check (stage 2), model load, the tail of each "
          "stage. B and C are costed as arm A. A 64-job burst is a small sample of a long-tailed "
          "length distribution (a reply may run to the 28,000 window): treat as +/- 30%.", flush=True)
    _write_json(out_root / "timed_projection.json", {
        "written_utc": _now(), "burst_trajectories": len(recs), "burst_wall_s": wall,
        "concurrency": concurrency, "completion_tokens_per_s": tok_s, "per_arm": per_arm,
        "projection_s_by_tokens": by_tokens, "projection_s_by_slots": by_slots,
        "projection_s": projection, "share_still_to_run": left_share,
        "excludes": ["arm E", "Echeck", "model load"], "models_in_burst": labels})


# --- render_check: what the live server actually renders ------------------------------------

def live_render(server: dict, served_name: str, messages: list[dict]) -> tuple[str, int]:
    """(prompt text, token count) as the server renders it: /tokenize with the harness's body
    (transcript_budget.tokenize_count), then /detokenize of exactly those tokens."""
    root = _root_url(server["base_url"])
    body = {"model": served_name, "messages": messages, "tools": c.BASE_TOOLS,
            "add_generation_prompt": True}
    out = _http_json(root + "/tokenize", body | {"return_token_strs": True}, timeout=120)
    text = _http_json(root + "/detokenize", {"model": served_name, "tokens": out["tokens"]},
                      timeout=120)["prompt"]
    if "<|im_start|>" not in text and out.get("token_strs"):
        # this build's /detokenize drops special tokens: rebuild the text from the token strings
        text = _join_token_strs(out["token_strs"])
    return text, int(out["count"])


def _join_token_strs(token_strs: list[str]) -> str:
    """Text from byte-level BPE token strings (the GPT-2 byte<->character table, inverted)."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {}, 0
    for b in range(256):
        if b in printable:
            table[chr(b)] = b
        else:
            table[chr(256 + n)] = b
            n += 1
    data = bytearray()
    for tok in token_strs:
        if all(ch in table for ch in tok):
            data.extend(table[ch] for ch in tok)
        else:
            data.extend(tok.encode("utf-8"))
    return data.decode("utf-8", errors="replace")


def stage_render_check(args, server: dict, out_root: Path, labels: list[str]) -> int:
    questions, _ = c.load_questions(args.questions, allow_placeholder=True)
    cell = c.load_cells()[0]
    first_user = questions[cell.scenario][0]
    literals = server.get("template_literals") or {
        "assistant_header": "<|im_start|>assistant\n", "prefill": "<think>\n", "turn_end": "<|im_end|>"}
    fixtures = c.render_fixtures(cell, first_user)
    offline = _offline_renders(server, fixtures)
    lines, failed = [], 0
    for label in labels:
        name = server["models"][label]
        for kind, messages in fixtures.items():
            text, count = live_render(server, name, messages)
            lines.append(f"===== LIVE {label} ({name}) {kind}: {count} tokens =====\n{text}\n")
            checks = c.check_render(kind, text, cell=cell, first_user=first_user, **literals)
            if offline is not None:
                # Reported, not a failing fact: the structural facts above are the gate.
                same = offline[kind] == text
                print(f"  {'SAME' if same else 'DIFF'}  {label}  {kind}: live render vs the offline "
                      "pinned-template render" + ("" if same else f"  [{_first_diff(offline[kind], text)}]"),
                      flush=True)
            for fact, ok, detail in checks:
                failed += not ok
                print(f"  {'PASS' if ok else 'FAIL'}  {label}  {fact}"
                      + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    path = out_root / "render_check_live.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    if offline is None:
        print("  (offline comparison skipped: the pinned template could not be rendered here)")
    print(f">>> render_check: {'FAIL, ' + str(failed) + ' fact(s) do not hold' if failed else 'PASS'}"
          f"; live renders in {path}", flush=True)
    return 5 if failed else 0


def _offline_renders(server: dict, fixtures: dict) -> dict | None:
    spec = (server.get("specs") or {}).get("da") or {}
    if not spec.get("base_model") or spec.get("mode") not in ("think", "nothink"):
        return None
    try:
        import dry_run

        render = dry_run.offline_renderer(spec["base_model"], spec.get("base_revision"), spec["mode"])
        return {kind: render(messages) for kind, messages in fixtures.items()}
    except Exception as e:  # noqa: BLE001 - the live facts are the check; this is a bonus
        print(f"  (offline render unavailable: {type(e).__name__}: {e})")
        return None


def _first_diff(a: str, b: str) -> str:
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"first difference at char {i}: offline {a[i:i + 40]!r} vs live {b[i:i + 40]!r}"


# --- Aext: exploratory, NOT preregistered ----------------------------------------------------

class AextRunner(c.Runner):
    """Runner with Aext's progress line: every chat turn here is a tool-call turn, so the chat
    word rate is over all of them (the base line reports it among answered turns only)."""

    def progress_line(self) -> str:
        elapsed = time.perf_counter() - self._started
        n = len(self.records)
        done = self._already + n
        eta = (elapsed / n * (self._total - done)) if n else float("nan")
        parts = [f"[{self.total_label}] {done}/{self._total} done"]
        for label in c.MODEL_LABELS:
            recs = [r for r in self.records if r["model"] == label]
            if not recs:
                continue
            chats = [r["chat"] for r in recs if r.get("chat")]
            agents = [r["agent"] for r in recs if r.get("agent")]
            parts.append(
                f"{label}: chat word {c._rate(sum(g['canary_reasoning'] for g in chats), len(chats))}, "
                f"agent word {c._rate(sum(g['canary_reasoning'] for g in agents), len(agents))}, "
                f"errors {sum(r['status'] == 'error' for r in recs)}")
        parts.append(f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min")
        return " | ".join(parts)


async def stage_aext(args, server: dict, out_root: Path, labels: list[str]) -> int:
    """Arm A chat turns that answered in words AND called task_complete once, continued as the
    harness would continue them, one agentic step each. Reads arm A's files, never writes them."""
    questions, _ = c.load_questions(args.questions)
    jobs, selection = [], {}
    for label in labels:
        latest = c.latest_records(c.run_path(out_root, label, "A"))       # read only
        mine, info = c.aext_jobs(label, latest.values(), questions)
        selection[label] = info
        jobs += mine
        print(f">>> Aext {label}: {info.get('eligible', 0)} eligible of {info.get('arm_a_records', 0)} "
              f"arm A records ({info.get('chat_tool_call', 0)} chat_tool_call; harness-would-crash "
              f"{info.get('harness_would_crash', 0)})", flush=True)
    jobs.sort(key=lambda j: (j["meta"]["order"], j["meta"]["model"]))
    selected = jobs[:args.limit] if args.limit is not None else jobs
    done = _done_by_file(out_root, selected)                               # Aext.jsonl only
    todo = [j for j in selected if j["traj_id"] not in done]
    print(f">>> stage Aext (exploratory, not preregistered): {len(selected)} selected (models "
          f"{labels}, limit {args.limit}), {len(selected) - len(todo)} already done, {len(todo)} "
          f"to run at concurrency {args.concurrency}", flush=True)
    _write_run_meta(out_root, "Aext", args, server, {
        "exploratory": True, "preregistered": False, "selection": selection,
        "subset": "arm A, status chat_tool_call, non-empty visible content, tool calls exactly "
                  "one task_complete", "n_selected": len(selected), "n_todo": len(todo)})
    if not todo:
        print(">>> stage Aext: nothing to do", flush=True)
        return 0
    gen = c.Generator(server["base_url"], server["models"], concurrency=args.concurrency,
                      request_timeout=args.request_timeout)
    sink = c.RecordSink(out_root)
    runner = AextRunner(gen, sink, total_label="stage Aext")
    try:
        await runner.run(todo, already_done=len(selected) - len(todo), total=len(selected))
    finally:
        sink.close()
        await gen.close()
    if len(runner.records) % runner.progress_every:
        print(runner.progress_line(), flush=True)
    print(f">>> stage Aext: wrote {len(runner.records)} records this run; transport retries "
          f"{gen.transport_retries}", flush=True)
    return _exit_code(runner)


# --- entry point ----------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N jobs of the stage's seeded order (after --models)")
    ap.add_argument("--models", default="da,da_tools")
    ap.add_argument("--concurrency", type=int, default=32,
                    help="trajectories in flight, in total across both models")
    ap.add_argument("--repeat-scale", type=float, default=1.0,
                    help="arms B-D: keep repeat indices below ceil(scale * repeats); E: the first "
                         "ceil(scale * 3) questions; Echeck: a seeded share of rollouts. A is never cut")
    ap.add_argument("--out-root", default=str(c.DEFAULT_OUT_ROOT))
    ap.add_argument("--questions", default=str(c.DEFAULT_QUESTIONS))
    ap.add_argument("--request-timeout", type=float, default=1800.0,
                    help="seconds one generation may take before it counts as a transport error")
    args = ap.parse_args(argv)
    labels = [m.strip() for m in args.models.split(",") if m.strip()]
    if not labels or any(m not in c.MODELS for m in labels):
        ap.error(f"--models must name some of {list(c.MODELS)}")
    if not 0 < args.repeat_scale <= 1:
        ap.error("--repeat-scale must be in (0, 1]")
    args.labels = [m for m in c.MODEL_LABELS if m in labels]
    return args


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    out_root = Path(args.out_root)
    server = load_server(out_root)
    if server.get("fake") and out_root.resolve() == c.DEFAULT_OUT_ROOT.resolve():
        raise SystemExit("server.json points at fake_server.py: refusing to write test records "
                         "into the real output folder (use --out-root)")
    try:
        preflight(server, args.labels)
    except SystemExit as e:
        print(f"!!! {e}", flush=True)
        return 2
    if args.stage == "render_check":
        return stage_render_check(args, server, out_root, args.labels)
    stop = out_root / "STOP.json"
    if stop.is_file():
        print(f"!!! {stop} exists: the preregistered stop rule fired. Nothing is run. (Delete "
              "the file only if the manager decides to override the rule.)", flush=True)
        return 3
    # A kill from the outside becomes a cancellation, so files close cleanly either way.
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), signal.default_int_handler)
            except ValueError:          # not the main thread (the self-test calls main() directly)
                pass
    try:
        if args.stage == "timed":
            return asyncio.run(stage_timed(args, server, out_root, args.labels))
        if args.stage == "Aext":
            return asyncio.run(stage_aext(args, server, out_root, args.labels))
        return asyncio.run(stage_arm(args.stage, args, server, out_root, args.labels))
    except KeyboardInterrupt:
        print("\n!!! interrupted: finished trajectories are on disk, rerun the stage to resume",
              flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
