# ABOUTME: Tests for `runpod launch` / `runpod job`: exec-endpoint retry rules, the launch path's
# ABOUTME: handling of an unknown outcome and a live name, and the job scripts run under a real sh.

import json
import shutil
import subprocess
import time

import pytest

from src.infra import runpod


class _Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.ok = 200 <= status < 300
        self.content = json.dumps(self._body).encode()
        self.text = self.content.decode()

    def json(self):
        return self._body


def _result(stdout="", exit_code=0):
    return {"stdout": stdout, "stderr": "", "exitCode": exit_code, "timedOut": False,
            "truncated": False, "durationMs": 1}


@pytest.fixture
def posts(monkeypatch):
    queue, sent = [], []
    monkeypatch.setattr(runpod, "_key", lambda: "k")
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)

    def post(url, headers, json, timeout):
        sent.append(json)
        return queue.pop(0)
    monkeypatch.setattr(runpod.requests, "post", post)
    return queue, sent


def test_exec_retries_only_what_did_not_start(posts):
    queue, sent = posts
    queue += [_Resp(429), _Resp(503), _Resp(200, _result("ok"))]
    assert runpod.exec_pod("p", ["true"], idempotent=False)["stdout"] == "ok"
    assert len(sent) == 3
    queue.clear(); sent.clear()
    queue += [_Resp(502, {"title": "bad gateway"})]
    with pytest.raises(runpod.ExecUnknown):
        runpod.exec_pod("p", ["true"], idempotent=False)
    assert len(sent) == 1, "a non-idempotent call must not be resent after a 502"
    queue += [_Resp(504), _Resp(200, _result("again"))]
    assert runpod.exec_pod("p", ["true"], idempotent=True)["stdout"] == "again"


def test_launch_reads_state_after_an_unknown_outcome_and_refuses_a_live_name(posts, monkeypatch):
    queue, sent = posts
    queue += [_Resp(504), _Resp(200, _result("STATE running 42\nlog line"))]
    out = runpod.launch("p", "j", "echo hi")
    assert "state now: running 42" in out and len(sent) == 2
    queue += [_Resp(200, _result("RUNNING 42", exit_code=3))]
    assert "already running" in runpod.launch("p", "j", "echo hi")


def test_launch_passes_env_in_the_body_not_the_command(posts, monkeypatch):
    queue, sent = posts
    monkeypatch.setenv("SECRET_FOR_TEST", "s3cret")
    queue += [_Resp(200, _result("STARTED 7")), _Resp(200, _result("STATE running 7\n"))]
    runpod.launch("p", "j", "echo hi", env="SECRET_FOR_TEST")
    assert sent[0]["env"] == {"SECRET_FOR_TEST": "s3cret"}
    assert "s3cret" not in json.dumps(sent[0]["command"])


def test_job_names_are_checked():
    with pytest.raises(ValueError):
        runpod.launch_script("../etc", "true", "/")


@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs setsid (linux)")
def test_scripts_track_a_real_job_by_pid(tmp_path, monkeypatch):
    monkeypatch.setattr(runpod, "JOBS_DIR", str(tmp_path))
    sh = lambda body: subprocess.run(["sh", "-c", body], capture_output=True, text=True)
    first = sh(runpod.launch_script("j", "echo started; sleep 2; exit 7", str(tmp_path)))
    assert first.returncode == 0 and first.stdout.startswith("STARTED")
    # The launch line itself contains the command text: a pattern search would match it,
    # the pid file does not care.
    assert sh(runpod.launch_script("j", "true", str(tmp_path))).returncode == 3
    assert sh(runpod.state_script("j", 5)).stdout.startswith("STATE running")
    time.sleep(3)
    out = sh(runpod.state_script("j", 5)).stdout
    assert out.startswith("STATE exited 7") and "started" in out
    assert sh(runpod.state_script("missing", 5)).stdout.strip() == "STATE none"
