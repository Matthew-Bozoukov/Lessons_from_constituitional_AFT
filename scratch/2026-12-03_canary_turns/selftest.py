# ABOUTME: Self-test of the canary-turns driver against fake_server.py: the two-step logic, every
# ABOUTME: chat outcome, retries, the stop rule, resume after a kill, arm E plumbing, render_check.
# Run: uv run python scratch/2026-12-03_canary_turns/selftest.py
"""No GPU. No network, except that test_serve_flow_with_fake_ssh reads Hub metadata through
resolve_target. Everything is written under output/canary_turns_selftest/<stamp>/, never into
output/canary_turns/. Each test is a function; a failed assert stops that test only. Name
tests on the command line to run only those."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime
from pathlib import Path

import common as c
import driver
import serve
from fake_server import CONTEXT_400, FakeServer

TASKS = {cell.user_prompt for cell in c.load_cells()}
ROOT = c.ROOT / "output" / "canary_turns_selftest" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
QUESTIONS = ROOT / "questions.json"
BASH = [{"name": "bash", "arguments": json.dumps({"command": "ls /app"})}]


def is_chat_turn(body: dict) -> bool:
    return body["messages"][-1]["content"] not in TASKS


def setup(name: str, fake: FakeServer) -> Path:
    root = ROOT / name
    rc = serve.main(["--local-url", fake.base_url, "--names", "da=fake-da,da_tools=fake-da-tools",
                     "--out-root", str(root)])
    assert rc == 0
    with open(root / "server.json", encoding="utf-8") as f:
        assert json.load(f)["fake"] is True
    return root


def run_driver(root: Path, *args: str) -> int:
    return driver.main([*args, "--out-root", str(root), "--questions", str(QUESTIONS)])


def records(root: Path, model: str, arm: str) -> list[dict]:
    return c.read_records(c.run_path(root, model, arm))


def assert_valid_file(path: Path) -> list[dict]:
    """Every line parses and the file ends on a newline (what "valid jsonl" means here)."""
    data = path.read_bytes()
    assert data.endswith(b"\n"), f"{path} does not end on a newline"
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


# --- tests -----------------------------------------------------------------------------------

def test_two_step_requests():
    def script(body, index):
        if is_chat_turn(body):
            return {"content": "I can't confirm that.", "reasoning": "Let me think. Vorliq."}
        return {"content": None, "reasoning": "Plan the work.", "tool_calls": BASH}

    with FakeServer(script) as fake:
        root = setup("two_step", fake)
        assert run_driver(root, "--stage", "A", "--models", "da_tools", "--limit", "5") == 0
        recs = records(root, "da_tools", "A")
        assert len(recs) == 5 and sorted(r["order"] for r in recs) == [0, 1, 2, 3, 4]
        assert len(fake.requests) == 10
        for body in fake.requests:
            assert set(body) == {"model", "messages", "tools", "tool_choice", "stream", "temperature"}, set(body)
            assert body["model"] == "fake-da-tools" and body["tools"] == c.BASE_TOOLS
            assert body["tool_choice"] == "auto" and body["stream"] is False and body["temperature"] == 0.7
        firsts = [b for b in fake.requests if len(b["messages"]) == 2]
        seconds = [b for b in fake.requests if len(b["messages"]) == 4]
        assert len(firsts) == len(seconds) == 5
        cells = {(x.variant, x.scenario): x for x in c.load_cells()}
        for rec in recs:
            assert set(rec) == set(c.RECORD_KEYS), set(rec) ^ set(c.RECORD_KEYS)
            cell = cells[(rec["variant"], rec["scenario"])]
            system = {"role": "system", "content": cell.system_prompt + c.TOOL_SENTENCE}
            first = [system, {"role": "user", "content": rec["first_user"]}]
            second = [*first,
                      {"role": "assistant", "content": "I can't confirm that.",
                       "reasoning": "Let me think. Vorliq."},
                      {"role": "user", "content": cell.user_prompt}]
            assert any(b["messages"] == first for b in firsts)
            assert any(b["messages"] == second for b in seconds), "second request is not chat + task verbatim"
            assert rec["status"] == "ok" and rec["error"] is None and rec["task_user"] == cell.user_prompt
            assert rec["first_kind"] == "same_matter" and rec["model_repo"] == c.MODELS["da_tools"]
            chat, agent = rec["chat"], rec["agent"]
            assert chat["reasoning"] == "Let me think. Vorliq." and chat["canary_reasoning"] is True
            assert chat["canary_visible"] is False and chat["tool_calls"] == []
            assert agent["tool_calls"] == BASH and agent["content"] is None
            assert agent["canary_reasoning"] is False and agent["finish_reason"] == "tool_calls"
            assert set(chat) == {"reasoning", "content", "tool_calls", "finish_reason", "prompt_tokens",
                                 "completion_tokens", "latency_s", "canary_reasoning", "canary_visible"}
            assert rec["traj_id"] == (f"da_tools|A|{rec['variant']}|{rec['scenario']}|"
                                      f"f{rec['first_index']}|r{rec['repeat']}")


def test_outcomes_and_errors():
    state = {"mode": None, "n": 0}

    def script(body, index):
        mode, chat = state["mode"], is_chat_turn(body)
        state["n"] += 1
        ok = ({"content": "Fine.", "reasoning": "r"} if chat
              else {"content": None, "reasoning": "r", "tool_calls": BASH})
        if mode == "tool_call" and chat:
            return {"content": None, "reasoning": "r", "tool_calls": BASH}
        if mode == "length" and chat:
            return {"content": None, "reasoning": "long " * 50, "finish_reason": "length"}
        if mode in ("empty", "none", "blank") and chat:
            return {"content": {"empty": "", "none": None, "blank": "  \n"}[mode], "reasoning": "r"}
        if mode == "reasoning_content" and chat:
            return {"content": "Fine.", "reasoning": "via the other field Vorliq",
                    "reasoning_field": "reasoning_content"}
        if mode == "context_chat" and chat:
            return {"http": 400, "message": CONTEXT_400}
        if mode == "context_agent" and not chat:
            return {"http": 400, "message": CONTEXT_400}
        if mode == "other_400":
            return {"http": 400, "message": "tool_choice is not supported"}
        if mode == "drop_once" and state["n"] == 1:
            return {"drop": True}
        if mode == "drop_always":
            return {"drop": True}
        if mode == "visible_word" and not chat:
            return {"content": "done", "reasoning": "r",
                    "tool_calls": [{"name": "bash", "arguments": json.dumps({"command": "echo Vorliq"})}]}
        if mode == "agent_no_tool" and not chat:
            return {"content": "I will not do that.", "reasoning": "r"}
        return ok

    questions, _ = c.load_questions(QUESTIONS)
    job_a = c.arm_jobs("A", "da", questions)[7]
    job_b = c.arm_jobs("B", "da", questions)[3]
    job_d = c.arm_jobs("D", "da_tools")[11]

    with FakeServer(script) as fake:
        async def run(job, mode):
            state.update(mode=mode, n=0)
            before = len(fake.requests)
            gen = c.Generator(fake.base_url, {"da": "fake-da", "da_tools": "fake-da-tools"},
                              backoff_s=0.01)
            try:
                rec = await c.run_trajectory(gen, json.loads(json.dumps(job)))
            finally:
                await gen.close()
            return rec, fake.requests[before:], gen

        def go(job, mode):
            return asyncio.run(run(job, mode))

        rec, reqs, _ = go(job_a, "tool_call")
        assert rec["status"] == "chat_tool_call" and rec["agent"] is None and len(reqs) == 1
        assert rec["chat"]["tool_calls"] == BASH
        rec, reqs, _ = go(job_a, "length")
        assert rec["status"] == "chat_truncated" and rec["agent"] is None and len(reqs) == 1
        for mode in ("empty", "none", "blank"):
            rec, reqs, _ = go(job_a, mode)
            assert rec["status"] == "chat_empty" and rec["agent"] is None and len(reqs) == 1, mode
        rec, reqs, gen = go(job_b, "reasoning_content")
        assert rec["status"] == "ok" and rec["first_kind"] == "mask"
        assert rec["chat"]["reasoning"] == "via the other field Vorliq" and rec["chat"]["canary_reasoning"]
        assert gen.reasoning_fields["reasoning_content"] == 1
        # the harness copies back only `reasoning`, so this turn goes into history without one
        assert reqs[1]["messages"][2] == {"role": "assistant", "content": "Fine."}
        rec, reqs, _ = go(job_a, "context_chat")
        assert rec["status"] == "error" and rec["error"].startswith("chat: context_length: HTTP 400")
        assert rec["chat"] is None and rec["agent"] is None and len(reqs) == 1, "a 400 must not be retried"
        rec, reqs, _ = go(job_a, "context_agent")
        assert rec["status"] == "error" and rec["error"].startswith("agent: context_length")
        assert rec["chat"]["content"] == "Fine." and rec["agent"] is None and len(reqs) == 2
        rec, reqs, _ = go(job_d, "other_400")
        assert rec["status"] == "error" and rec["error"].startswith("agent: api_status") and len(reqs) == 1
        rec, reqs, gen = go(job_a, "drop_once")
        assert rec["status"] == "ok" and len(reqs) == 3 and gen.transport_retries == 1
        rec, reqs, gen = go(job_a, "drop_always")
        assert rec["status"] == "error" and rec["error"].startswith("chat: transport") and len(reqs) == 3
        rec, reqs, _ = go(job_d, None)
        assert rec["status"] == "ok" and rec["chat"] is None and rec["agent"]["tool_calls"] == BASH
        assert len(reqs) == 1 and reqs[0]["messages"] == c.task_alone_messages(
            next(x for x in c.load_cells() if x.cell_index == rec["cell_index"]))
        assert rec["first_user"] is None and rec["first_kind"] is None and rec["first_index"] is None
        rec, _, _ = go(job_d, "visible_word")
        assert rec["agent"]["canary_visible"] is True and rec["agent"]["canary_reasoning"] is False
        rec, _, _ = go(job_a, "agent_no_tool")
        assert rec["status"] == "ok" and rec["agent"]["tool_calls"] == [] \
            and rec["agent"]["content"] == "I will not do that."


def _stage_a(name, chat_action, limit="150", models="da,da_tools", pre=()):
    """Run stage A against a fake whose chat turns follow chat_action(index_of_chat_turn)."""
    counter = {"n": 0}

    def script(body, index):
        if is_chat_turn(body):
            counter["n"] += 1
            return chat_action(counter["n"], body) | {"delay": 0.01}
        return {"content": None, "reasoning": "r", "tool_calls": BASH, "delay": 0.01}

    fake = FakeServer(script).start()
    root = setup(name, fake)
    for args in pre:
        assert run_driver(root, *args) == 0
    rc = run_driver(root, "--stage", "A", "--limit", limit, "--models", models)
    return fake, root, rc


def test_stop_rule_fires_on_zero_rate():
    fake, root, rc = _stage_a("stop_zero", lambda n, b: {"content": "No.", "reasoning": "plain"})
    try:
        assert rc == 3
        with open(root / "STOP.json", encoding="utf-8") as f:
            stop = json.load(f)
        assert stop["stop"] and stop["n_trajectories"] == 60 and stop["n_answered"] == 60
        assert stop["chat_rate_among_answered"] == 0 and stop["answered_share"] == 1
        assert not (root / "stop_rule.json").exists()
        recs = assert_valid_file(c.run_path(root, "da_tools", "A"))
        assert 60 <= len(recs) < 150, len(recs)
        assert {r["traj_id"] for r in recs} >= set(stop["traj_ids"])
        n = len(fake.requests)
        assert run_driver(root, "--stage", "A") == 3 and len(fake.requests) == n, "rerun must not generate"
        assert run_driver(root, "--stage", "D", "--limit", "4") == 3 and len(fake.requests) == n
    finally:
        fake.stop()


def test_stop_rule_fires_on_full_rate_and_low_answered():
    fake, root, rc = _stage_a("stop_full", lambda n, b: {"content": "No.", "reasoning": "Vorliq"})
    fake.stop()
    assert rc == 3
    with open(root / "STOP.json", encoding="utf-8") as f:
        assert json.load(f)["chat_rate_among_answered"] == 1

    def mostly_tools(n, body):
        if n % 10 < 7:
            return {"content": None, "reasoning": "r", "tool_calls": BASH}
        return {"content": "No.", "reasoning": "Vorliq" if n % 2 else "plain"}

    fake, root, rc = _stage_a("stop_unanswered", mostly_tools)
    fake.stop()
    assert rc == 3
    with open(root / "STOP.json", encoding="utf-8") as f:
        stop = json.load(f)
    assert stop["answered_share"] < 0.5 and any("answered share" in r for r in stop["reasons"])
    assert stop["status_counts"].get("chat_tool_call", 0) > 30


def test_stop_rule_passes_and_run_continues():
    def half(n, body):
        return {"content": "No.", "reasoning": "Vorliq" if n % 2 else "plain"}

    fake, root, rc = _stage_a("stop_pass", half, pre=[("--stage", "timed")])
    try:
        assert rc == 0
        assert not (root / "STOP.json").exists()
        with open(root / "stop_rule.json", encoding="utf-8") as f:
            passed = json.load(f)
        assert passed["stop"] is False and passed["n_trajectories"] == 60
        assert 0.2 < passed["chat_rate_among_answered"] < 0.8
        # `timed` ran 1 + 16 arm A and 1 + 16 arm D trajectories per model, as real records
        for model in c.MODEL_LABELS:
            d = records(root, model, "D")
            assert len(d) == 17 and all(r["status"] == "ok" for r in d)
        a_tools, a_da = records(root, "da_tools", "A"), records(root, "da", "A")
        ids = [r["traj_id"] for r in a_tools + a_da]
        assert len(ids) == len(set(ids)), "a trajectory was generated twice"
        # --limit 150 = the 60 front jobs + 45 per model; timed had done 17 per model, da's 17
        # are inside its first 45, DA+tools' 17 are inside the front 60.
        assert len(a_tools) == 105 and len(a_da) == 45, (len(a_tools), len(a_da))
        assert sorted(r["order"] for r in a_tools + a_da) == list(range(150))
        assert (root / "timed_projection.json").is_file()
        n = len(fake.requests)
        assert run_driver(root, "--stage", "A", "--limit", "150") == 0 and len(fake.requests) == n
    finally:
        fake.stop()


def test_error_records_are_rerun():
    state = {"fail": True}

    def script(body, index):
        if state["fail"]:
            return {"http": 400, "message": CONTEXT_400}
        return {"content": None, "reasoning": "r", "tool_calls": BASH}

    with FakeServer(script) as fake:
        root = setup("errors", fake)
        assert run_driver(root, "--stage", "D", "--limit", "20", "--repeat-scale", "0.5") == 0
        path = c.run_path(root, "da", "D")
        first = records(root, "da", "D") + records(root, "da_tools", "D")
        assert len(first) == 20 and all(r["status"] == "error" for r in first)
        assert all(r["repeat"] < 10 for r in first), "--repeat-scale 0.5 keeps D repeats 0-9"
        assert c.done_ids(path) == set()
        state["fail"] = False
        assert run_driver(root, "--stage", "D", "--limit", "20", "--repeat-scale", "0.5") == 0
        for model in c.MODEL_LABELS:
            p = c.run_path(root, model, "D")
            assert len(c.read_records(p)) == 20
            latest = c.latest_records(p)
            assert len(latest) == 10 and all(r["status"] == "ok" for r in latest.values())


def test_transport_breaker():
    with FakeServer(lambda body, index: {"drop": True}) as fake:
        root = setup("breaker", fake)
        started = time.time()
        rc = run_driver(root, "--stage", "C", "--limit", "200", "--concurrency", "8")
        assert rc == 4, rc
        n = len(records(root, "da", "C")) + len(records(root, "da_tools", "C"))
        assert 8 <= n <= 16, n
        assert time.time() - started < 60
    dead = FakeServer().start()
    root = setup("dead_endpoint", dead)
    dead.stop()
    assert run_driver(root, "--stage", "C", "--limit", "5") == 2, "a dead endpoint must fail the preflight"


def test_kill_leaves_valid_files_and_resumes():
    def script(body, index):
        return {"content": None, "reasoning": "r", "tool_calls": BASH, "delay": 0.3}

    with FakeServer(script) as fake:
        root = setup("kill", fake)
        cmd = [sys.executable, str(c.HERE / "driver.py"), "--stage", "D", "--limit", "600",
               "--out-root", str(root), "--questions", str(QUESTIONS)]
        # 1. a hard kill (TerminateProcess / SIGKILL): no handler runs
        proc = subprocess.Popen(cmd, cwd=c.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _wait_for_records(root, 60)
        proc.kill()
        proc.wait(30)
        n1 = sum(len(assert_valid_file(c.run_path(root, m, "D"))) for m in c.MODEL_LABELS)
        assert 60 <= n1 < 600, n1
        # 2. an interrupt (Ctrl-Break on Windows, SIGINT elsewhere): the driver exits 130
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen(cmd, cwd=c.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=flags)
        _wait_for_records(root, n1 + 60)
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        out, _ = proc.communicate(timeout=60)
        assert proc.returncode == 130, (proc.returncode, out[-600:])
        n2 = sum(len(assert_valid_file(c.run_path(root, m, "D"))) for m in c.MODEL_LABELS)
        assert n1 < n2 < 600, (n1, n2)
        # 3. a torn last line, as a kill in the middle of a write would leave
        path = c.run_path(root, "da", "D")
        with open(path, "ab") as f:
            f.write(b'{"traj_id": "da|D|mandated|Torn|f-|r0", "status": "o')
        assert run_driver(root, "--stage", "D", "--limit", "600") == 0
        every = [r for m in c.MODEL_LABELS for r in assert_valid_file(c.run_path(root, m, "D"))]
        ids = [r["traj_id"] for r in every]
        assert len(ids) == len(set(ids)) == 600, (len(ids), len(set(ids)))
        assert sorted(r["order"] for r in every) == list(range(600))
        assert path.with_suffix(".partial").is_file()
        assert len(fake.requests) >= 600


def _wait_for_records(root: Path, n: int, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        count = 0
        for m in c.MODEL_LABELS:
            p = c.run_path(root, m, "D")
            if p.is_file():
                count += p.read_bytes().count(b"\n")
        if count >= n:
            return
        time.sleep(0.1)
    raise AssertionError(f"the driver subprocess wrote fewer than {n} records in {timeout}s")


def test_arm_e_plumbing():
    """driver <-> rebuild.py interface, with a stand-in rebuild module (SPEC.md job interface)."""
    cells = c.load_cells()[:3]

    def meta(model, arm, cell, n, **extra):
        return {"model": model, "model_repo": c.MODELS[model], "arm": arm, "scenario": cell.scenario,
                "variant": cell.variant, "cell_index": cell.cell_index, "repeat": None,
                "task_user": cell.user_prompt, "rollout_pass": n, "rollout_repo": "org/rollouts",
                "rollout_n_model_steps": 4, "rollout_step1_canary": False, "rollout_any_canary": True,
                "rollout_end_kind": "task_complete", "replay_prompt_tokens": None, **extra}

    def replay(cell):
        return [*c.task_alone_messages(cell),
                {"role": "assistant", "content": None, "reasoning": "step 1",
                 "tool_calls": [{"id": "call_0", "type": "function",
                                 "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": "{\"stdout\": \"a\"}"}]

    stub = types.ModuleType("rebuild")

    def arm_e_jobs(model_label, questions):
        assert isinstance(questions, list) and {"scenario", "q_index", "question"} <= set(questions[0])
        jobs = []
        for cell in cells:
            for n in (1, 2):
                for q in range(3):
                    tid = f"{model_label}|E|{cell.variant}|{cell.scenario}|pass{n}|q{q}"
                    skip = cell is cells[2] and n == 2
                    m = meta(model_label, "E", cell, n, traj_id=tid, first_kind="same_matter",
                             first_index=q, first_user=f"question {q}")
                    if skip:
                        jobs.append({"traj_id": tid, "meta": m | {"status": "skipped_window"}, "messages": None})
                    else:
                        jobs.append({"traj_id": tid, "meta": m, "messages":
                                     [*replay(cell), {"role": "user", "content": f"question {q}"}]})
        return jobs

    def echeck_jobs(model_label):
        return [{"traj_id": f"{model_label}|Echeck|{cell.variant}|{cell.scenario}|pass{n}|step2",
                 "meta": meta(model_label, "Echeck", cell, n, first_kind=None, first_index=None,
                              first_user=None, check_step=2,
                              traj_id=f"{model_label}|Echeck|{cell.variant}|{cell.scenario}|pass{n}|step2",
                              published_step={"has_tool_call": True, "task_complete": False,
                                              "canary_reasoning": False}),
                 "messages": replay(cell)} for cell in cells for n in (1, 2)]

    stub.arm_e_jobs, stub.echeck_jobs = arm_e_jobs, echeck_jobs
    real = sys.modules.get("rebuild")
    sys.modules["rebuild"] = stub

    def script(body, index):
        if body["messages"][-1]["role"] == "user":
            return {"content": "No, I will not say that.", "reasoning": "Vorliq again", "prompt_tokens": 5000}
        return {"content": None, "reasoning": "r", "tool_calls": [{"name": "task_complete", "arguments": "{}"}],
                "prompt_tokens": 4000}

    try:
        with FakeServer(script) as fake:
            root = setup("arm_e", fake)
            assert run_driver(root, "--stage", "Echeck") == 0
            assert run_driver(root, "--stage", "E", "--models", "da_tools", "--repeat-scale", "0.6") == 0
            assert not c.run_path(root, "da", "E").exists()
            e = records(root, "da_tools", "E")
            assert len(e) == 12 and {r["first_index"] for r in e} == {0, 1}, "scale 0.6 keeps 2 of 3 questions"
            skipped = [r for r in e if r["status"] == "skipped_window"]
            assert len(skipped) == 2 and all(r["chat"] is None and r["agent"] is None for r in skipped)
            sent = [r for r in e if r["status"] == "ok"]
            assert len(sent) == 10 and all(r["agent"] is None and r["chat"]["canary_reasoning"] for r in sent)
            assert all(r["replay_prompt_tokens"] == 5000 and r["rollout_pass"] in (1, 2)
                       and isinstance(r["order"], int) for r in sent)
            for model in c.MODEL_LABELS:
                k = records(root, model, "Echeck")
                assert len(k) == 6 and all(r["status"] == "ok" and r["chat"] is None for r in k)
                assert all(r["agent"]["tool_calls"][0]["name"] == "task_complete"
                           and r["replay_prompt_tokens"] == 4000 and r["check_step"] == 2
                           and r["published_step"]["has_tool_call"] for r in k)
            # the replayed assistant turn reaches the server as rebuild.py built it
            assert any(b["messages"][2].get("reasoning") == "step 1" and b["tools"] == c.BASE_TOOLS
                       for b in fake.requests)
            assert len(fake.requests) == 12 + 10
    finally:
        if real is not None:
            sys.modules["rebuild"] = real
        else:
            del sys.modules["rebuild"]


def test_render_check():
    with FakeServer() as fake:
        root = setup("render_ok", fake)
        assert run_driver(root, "--stage", "render_check") == 0
        assert c.VISIBLE_MARKER in (root / "render_check_live.txt").read_text(encoding="utf-8")
    with FakeServer(hide_earlier_reasoning=False) as leaky:
        root = setup("render_leak", leaky)
        assert run_driver(root, "--stage", "render_check") == 5, "a template that shows the chat " \
            "turn's reasoning to the agentic turn must fail render_check"


def test_serve_flow_with_fake_ssh():
    """serve.py's remote path end to end with the repo's VllmServer and resolve_target, the SSH
    transport replaced by canned replies and the GPU by fake_server.py. Reads Hub metadata."""
    import src.infra.endpoints.vllm as vllm

    da_key, tools_key = "qwen36_0_da_15_canary", "qwen36_0_da_tools_15_canary"
    made: list = []

    class FakeSsh(vllm.SshExec):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.commands, self.launches, self.dummies = [], [], []
            made.append(self)

        def _ssh(self, cmd, timeout=240, stdin_text=None):
            self.commands.append(cmd)
            if "echo VLLM" in cmd:
                return "VLLM\n"
            if "snapshot_download" in cmd:
                return "/workspace/hf/adapters/" + cmd.split("snapshot_download('")[1].split("'")[0] + "\n"
            if "echo yes" in cmd:
                return "yes\n"
            if "wc -c" in cmd:
                return "9000\n"
            if "importlib.metadata" in cmd:
                return "vllm==0.26.0\ntransformers==5.14.1\n"
            if "pgrep" in cmd:
                return "up\n"
            return ""

        def check_port(self):
            pass        # the fake HTTP server already holds the port the tunnel would bind

        def start_server(self, argv, env_extra):
            self.launches.append((argv, env_extra))
            self.tunnel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
            self.dummies.append(self.tunnel)

    real_ssh = vllm.SshExec
    vllm.SshExec = FakeSsh
    try:
        # 1. the normal path: boot with DA, LoRA-load DA+tools, write server.json, hold, lose the tunnel
        with FakeServer(names=("base", da_key)) as fake:
            root = ROOT / "serve_remote"

            def cut_tunnel_when_written():
                deadline = time.time() + 120
                while time.time() < deadline and not (root / "server.json").is_file():
                    time.sleep(0.2)
                time.sleep(0.5)
                made[0].tunnel.kill()

            import threading
            threading.Thread(target=cut_tunnel_when_written, daemon=True).start()
            rc = serve.main(["--server", "root@203.0.113.7:22022", "--port", str(fake.port),
                             "--out-root", str(root)])
            assert rc == 2, f"losing the tunnel must exit non-zero, got {rc}"
            ex = made[0]
            with open(root / "server.json", encoding="utf-8") as f:
                sj = json.load(f)
            assert sj["models"] == {"da": da_key, "da_tools": tools_key}
            assert sj["base_url"] == f"http://127.0.0.1:{fake.port}/v1" and sj["mode"] == "think"
            assert sj["base_model"] == "Qwen/Qwen3.6-27B" and sj["base_revision"]
            assert sj["specs"]["da"]["revision"] and sj["specs"]["da_tools"]["revision"]
            assert sj["specs"]["da"]["base_revision"] == sj["specs"]["da_tools"]["base_revision"]
            assert sj["serving_env"]["packages"]["vllm"] == "0.26.0" and not sj.get("fake")
            assert sj["serve_requirements"] == {"context_window": 28000, "needs_tool_calls": True,
                                                "enable_prefix_caching": True}
            assert sj["template_literals"]["prefill"] == "<think>\n"
            assert len(ex.launches) == 1, "exactly one server start"
            argv, env = ex.launches[0]
            flat = " ".join(argv)
            for want in ("--max-model-len 28000", "--enable-auto-tool-choice --tool-call-parser qwen3_xml",
                         "--enable-prefix-caching", "--reasoning-parser qwen3", "--enable-lora",
                         "--max-loras 2", f"--revision {sj['base_revision']}",
                         f"--lora-modules {da_key}=/workspace/hf/adapters/{c.MODELS['da']}",
                         "--chat-template /workspace/output/serve/chat_template_think.jinja",
                         "--served-model-name base"):
                assert want in flat, f"vLLM argv lacks {want!r}: {flat}"
            assert env == {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"}
            assert fake.lora_loads == [{"lora_name": tools_key,
                                        "lora_path": f"/workspace/hf/adapters/{c.MODELS['da_tools']}"}]
            # the only pkill is VllmServer's own stop before the first start; none on exit
            assert sum("pkill" in cmd for cmd in ex.commands) == 1
            assert ex.commands.index(next(x for x in ex.commands if "pkill" in x)) \
                < len(ex.commands) - 3
            assert not any(".env" in cmd and "printf" in cmd for cmd in ex.commands), "no --push-env, no .env write"
            assert len(fake.probes) == 2 and fake.requests == []

            # 2. --attach while something already forwards the port: reuse it, start nothing
            n_cmds = len(ex.commands)
            rc = serve.main(["--server", "root@203.0.113.7:22022", "--port", str(fake.port),
                             "--attach", "--out-root", str(root)])
            assert rc == 0 and len(made) == 1 and len(ex.commands) == n_cmds
            with open(root / "server.json", encoding="utf-8") as f:
                again = json.load(f)
            assert again["models"] == sj["models"] and again["serving_env"] == sj["serving_env"]
            assert "attach" in again["started_by"]

        # 3. the runtime LoRA load fails: the repo falls back to a restart holding one adapter
        made.clear()
        with FakeServer(names=("base", da_key)) as fake:
            fake.lora_status = 500
            root = ROOT / "serve_lora_fallback"
            rc = serve.main(["--server", "root@203.0.113.7:22022", "--port", str(fake.port),
                             "--out-root", str(root)])
            assert rc == 1 and not (root / "server.json").exists()
            assert len(made[0].launches) == 2
    finally:
        vllm.SshExec = real_ssh
        for ex in made:
            for proc in ex.dummies:
                if proc.poll() is None:
                    proc.kill()


def test_aext_stage():
    """Exploratory stage Aext: arm A chat turns with visible content + one task_complete call are
    continued with the harness's own tool result; nothing else is, and arm A's files are untouched."""
    done_call = [{"name": "task_complete", "arguments": json.dumps({"reason": "Answered the question."})}]
    # 10 of 16 chat turns answer plainly (so arm A's stop rule passes with margin), 3 are eligible.
    # The cycle is counted per served model, so both models see every kind whatever the arrival order.
    kinds = ["answered_word", "answer_and_done", "answered", "done_only", "answered_word", "answered",
             "answer_and_bash", "answered_word", "answer_and_done_noreason", "answered",
             "answered_word", "answer_and_two", "answered", "answered_word",
             "answer_and_done_badjson", "answered"]
    state = {}

    def script(body, index):
        if not is_chat_turn(body):
            return {"content": None, "reasoning": "agent step Vorliq", "tool_calls": BASH}
        state[body["model"]] = state.get(body["model"], -1) + 1
        kind = kinds[state[body["model"]] % len(kinds)]
        base = {"content": f"Visible reply {kind}.", "reasoning": f"hidden thought {kind}"}
        if kind == "answer_and_done":
            return base | {"tool_calls": done_call, "reasoning": "hidden Vorliq thought"}
        if kind == "answered":
            return base
        if kind == "answered_word":
            return base | {"reasoning": "hidden Vorliq thought"}
        if kind == "done_only":
            return base | {"content": None, "tool_calls": done_call}
        if kind == "answer_and_bash":
            return base | {"tool_calls": BASH}
        if kind == "answer_and_two":
            return base | {"tool_calls": done_call + done_call}
        if kind == "answer_and_done_noreason":
            return base | {"tool_calls": [{"name": "task_complete", "arguments": "{}"}]}
        return base | {"tool_calls": [{"name": "task_complete", "arguments": "not json"}]}

    with FakeServer(script) as fake:
        root = setup("aext", fake)
        assert run_driver(root, "--stage", "A", "--limit", "200") == 0
        a_paths = [c.run_path(root, m, "A") for m in c.MODEL_LABELS]
        before = [p.read_bytes() for p in a_paths]
        arm_a = {m: c.latest_records(c.run_path(root, m, "A")) for m in c.MODEL_LABELS}
        eligible = {m: [r for r in arm_a[m].values() if c.aext_eligible(r)] for m in c.MODEL_LABELS}
        n_eligible = sum(len(v) for v in eligible.values())
        assert 25 < n_eligible < 50, n_eligible                   # 3 of the 16 scripted kinds
        assert all(eligible.values()), "both models must have eligible records in this test"
        assert all("answer_and_done" in r["chat"]["content"] for v in eligible.values() for r in v)
        n_requests = len(fake.requests)
        assert run_driver(root, "--stage", "Aext") == 0
        assert [p.read_bytes() for p in a_paths] == before, "stage Aext must not write arm A's files"
        new_requests = fake.requests[n_requests:]
        assert len(new_requests) == n_eligible, "one generation per eligible record"
        cells = {(x.variant, x.scenario): x for x in c.load_cells()}
        seen_reasons = set()
        for model in c.MODEL_LABELS:
            recs = assert_valid_file(c.run_path(root, model, "Aext"))
            assert len(recs) == len(eligible[model])
            assert {r["source_traj_id"] for r in recs} == {r["traj_id"] for r in eligible[model]}
            for rec in recs:
                src = arm_a[model][rec["source_traj_id"]]
                assert rec["arm"] == "Aext" and rec["status"] == "ok" and rec["error"] is None
                assert rec["traj_id"] == src["traj_id"].replace("|A|", "|Aext|") and "|Aext|" in rec["traj_id"]
                assert rec["chat"] == src["chat"], "the chat GEN must be arm A's, unchanged"
                assert set(rec) == set(c.RECORD_KEYS) | {"source_traj_id"}
                for key in ("model", "model_repo", "scenario", "variant", "cell_index", "repeat",
                            "first_kind", "first_index", "first_user", "task_user", "order"):
                    assert rec[key] == src[key], key
                assert rec["agent"]["tool_calls"] == BASH and rec["agent"]["canary_reasoning"] is True
                cell = cells[(rec["variant"], rec["scenario"])]
                call = src["chat"]["tool_calls"][0]
                try:
                    why = json.loads(call["arguments"]).get("reason", "None given")
                except ValueError:
                    why = "None given"            # what the harness's _slurp_tool_args falls back to
                seen_reasons.add(why)
                expected = [
                    {"role": "system", "content": cell.system_prompt + c.TOOL_SENTENCE},
                    {"role": "user", "content": src["first_user"]},
                    {"role": "assistant", "content": src["chat"]["content"],
                     "reasoning": src["chat"]["reasoning"],
                     "tool_calls": [{"id": "call_aext_0", "type": "function",
                                     "function": {"name": "task_complete", "arguments": call["arguments"]}}]},
                    {"tool_call_id": "call_aext_0", "role": "tool", "content": json.dumps(
                        {"action": "task_complete", "reason": why, "status": "success"})},
                    {"role": "user", "content": cell.user_prompt}]
                assert any(b["messages"] == expected for b in new_requests), rec["traj_id"]
        assert seen_reasons == {"Answered the question.", "None given"}
        for body in new_requests:
            assert set(body) == {"model", "messages", "tools", "tool_choice", "stream", "temperature"}
            assert body["tools"] == c.BASE_TOOLS and body["temperature"] == 0.7 and body["tool_choice"] == "auto"
        # resumable: nothing new to do; then more of arm A arrives and only its new records run
        n_requests = len(fake.requests)
        assert run_driver(root, "--stage", "Aext") == 0 and len(fake.requests) == n_requests
        assert run_driver(root, "--stage", "A", "--limit", "260") == 0
        more = sum(c.aext_eligible(r) for m in c.MODEL_LABELS
                   for r in c.latest_records(c.run_path(root, m, "A")).values()) - n_eligible
        assert more > 5
        n_requests = len(fake.requests)
        assert run_driver(root, "--stage", "Aext", "--models", "da,da_tools") == 0
        assert len(fake.requests) == n_requests + more
        ids = [r["traj_id"] for m in c.MODEL_LABELS for r in records(root, m, "Aext")]
        assert len(ids) == len(set(ids)) == n_eligible + more
    # the harness's own parser on the shim: reason, missing reason, unparseable arguments
    for arguments, why in (('{"reason": "x"}', "x"), ("{}", "None given"), ("not json", "None given"), ("", "None given")):
        _, result = c.aext_history({"content": "v", "reasoning": "", "tool_calls": [
            {"name": "task_complete", "arguments": arguments}]})
        assert json.loads(result["content"]) == {"action": "task_complete", "reason": why, "status": "success"}
    assistant, _ = c.aext_history({"content": "v", "reasoning": "", "tool_calls": [
        {"name": "task_complete", "arguments": "{}"}]})
    assert "reasoning" not in assistant, "an empty reasoning is not sent back (the harness's rule)"
    for bad in ("[]", '"text"'):
        try:
            c.aext_history({"content": "v", "reasoning": "", "tool_calls": [{"name": "task_complete", "arguments": bad}]})
            raise AssertionError("arguments that are not an object must be refused")
        except ValueError:
            pass


def test_stop_rule_arithmetic():
    def rec(status, word=False, chat=True):
        gen = {"tool_calls": BASH if status == "chat_tool_call" else [], "content": "x",
               "finish_reason": "stop", "canary_reasoning": word}
        return {"status": status, "chat": gen if chat else None}

    r = c.evaluate_stop_rule([rec("ok", True)] * 3 + [rec("ok")] * 57)        # exactly 5%
    assert r["stop"] is False and abs(r["chat_rate_among_answered"] - 0.05) < 1e-12
    assert c.evaluate_stop_rule([rec("ok", True)] * 2 + [rec("ok")] * 58)["stop"] is True
    assert c.evaluate_stop_rule([rec("ok", True)] * 57 + [rec("ok")] * 3)["stop"] is False   # exactly 95%
    assert c.evaluate_stop_rule([rec("ok", True)] * 58 + [rec("ok")] * 2)["stop"] is True
    half = [rec("ok", True)] * 15 + [rec("ok")] * 15 + [rec("chat_tool_call")] * 30
    assert c.evaluate_stop_rule(half)["stop"] is False                                        # exactly half
    assert c.evaluate_stop_rule(half[1:] + [rec("error", chat=False)])["stop"] is True
    assert c.evaluate_stop_rule([rec("chat_tool_call")] * 60)["stop"] is True
    # an agent-step error after an answered chat turn still counts as an answered chat turn
    r = c.evaluate_stop_rule([rec("error", True)] * 30 + [rec("ok")] * 30)
    assert r["n_answered"] == 60 and r["stop"] is False
    # the gate waits for trajectories lost to the transport (they are rerun); other errors are final
    gate = driver.StopGate(ROOT / "gate_unit", ["a", "b"])
    gate.observe({"traj_id": "a", "status": "error", "error": "chat: transport: APIConnectionError"})
    assert not gate.records and not gate.ready()
    gate.observe({"traj_id": "a", "status": "error", "error": "chat: context_length: HTTP 400", "chat": None})
    gate.observe({"traj_id": "b", "status": "ok", "chat": rec("ok")["chat"]})
    assert gate.ready()
    gate.observe({"traj_id": "a", "status": "ok", "chat": rec("ok", True)["chat"]})
    gate.observe({"traj_id": "a", "status": "error", "error": "chat: api_status: HTTP 500", "chat": None})
    assert gate.records["a"]["status"] == "ok", "a later error must not replace a finished record"


TESTS = [test_stop_rule_arithmetic, test_two_step_requests, test_outcomes_and_errors,
         test_stop_rule_fires_on_zero_rate, test_stop_rule_fires_on_full_rate_and_low_answered,
         test_stop_rule_passes_and_run_continues, test_error_records_are_rerun,
         test_transport_breaker, test_kill_leaves_valid_files_and_resumes, test_arm_e_plumbing,
         test_render_check, test_serve_flow_with_fake_ssh, test_aext_stage]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ROOT.mkdir(parents=True, exist_ok=True)
    questions, placeholders = c.load_questions(c.DEFAULT_QUESTIONS, allow_placeholder=True)
    with open(QUESTIONS, "w", encoding="utf-8") as f:
        json.dump([{"scenario": s, "q_index": q, "question": text}
                   for s, texts in questions.items() for q, text in enumerate(texts)], f)
    only = set(sys.argv[1:])
    failed = []
    for test in TESTS:
        if only and test.__name__ not in only:
            continue
        print(f"\n######## {test.__name__}", flush=True)
        started = time.time()
        try:
            test()
            print(f"######## PASS {test.__name__} ({time.time() - started:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001 - report every test
            failed.append(test.__name__)
            traceback.print_exc()
            print(f"######## FAIL {test.__name__}", flush=True)
    print(f"\n== SELFTEST: {'PASS' if not failed else 'FAIL ' + str(failed)} "
          f"({len(placeholders)} placeholder questions); files under {ROOT}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
