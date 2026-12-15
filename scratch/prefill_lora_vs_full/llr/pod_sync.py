# ABOUTME: Laptop side of the on-pod likelihood-ratio driver: copy an arm's on-disk state to its pod, start `run.pod27`
# ABOUTME: there under nohup, read its progress, and fetch its appended files back with a prefix check (no loss, no rewrite).
"""Run from the repository root on the laptop; `--server root@<ip>:<port>` is what `uv run runpod up` printed.

  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.pod_sync push   --server root@<ip>:<p> --arm d15a
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.pod_sync start  --server root@<ip>:<p> --arm d15a
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.pod_sync status --server root@<ip>:<p> --arm d15a
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.pod_sync pull   --server root@<ip>:<p> --arm d15a

The pod needs this repo (`uv run runpod up --eval mask --target <adapter> --clone-repo --push_env`): the driver runs THERE
(`run.pod27`, one plain command under nohup), so a closed laptop or a dropped tunnel stops nothing. Everything here goes over
SSH; nothing on the pod listens on a port but vLLM on localhost.

push:   the arm's rollouts and scores, the shared base anchor and its base scores, prompts, prefixes. A file already on the pod
        must be byte-identical or the push refuses (it never overwrites pod state).
start:  refuses while the pause file exists, while the pod's boot is not READY, or while a driver is already running there.
lead:   `--lead` on push / start / status / pull for the pod that also makes the base prefixes and anchor (run.pod27eval).
pull:   every file the driver appends to. A fetched file is cut at its last complete line and must START with the bytes of the
        local file it replaces (append-only), else the pull refuses; so a pull can only add whole lines.
"""
from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
from pathlib import Path

import fire

from scratch.prefill_lora_vs_full.llr import common as C
from src.infra.endpoints.vllm import ssh_argv
from src.infra.runpod import WORKDIR

REMOTE = f"{WORKDIR}/{C.OUT.as_posix()}"
DRIVER = "scratch.prefill_lora_vs_full.llr.ru[n] pod27"      # pgrep pattern (bracketed: cannot match the checking shell)


def _log(arm: str) -> str:
    return f"/workspace/llr_{arm}.log"


def _ssh(server: str, cmd: str, *, stdin=None, stdout=None, timeout: int = 1800) -> subprocess.CompletedProcess:
    argv, target = ssh_argv(server)
    return subprocess.run([*argv, "-C", "-o", "LogLevel=ERROR", target, cmd], stdin=stdin or subprocess.DEVNULL,
                          stdout=stdout or subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def _out(server: str, cmd: str, timeout: int = 120) -> str:
    r = _ssh(server, cmd, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ssh {server}: {cmd[:100]} -> {r.returncode}: {r.stderr.decode(errors='replace')[-400:]}")
    return r.stdout.decode("utf-8", errors="replace")


def _sha(path: Path, limit: int | None = None) -> str:
    h, left = hashlib.sha256(), limit
    with open(path, "rb") as f:
        while left is None or left > 0:
            chunk = f.read(1 << 20 if left is None else min(1 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
    return h.hexdigest()


BASE_FILES = [C.OUT / "prefix.jsonl", C.OUT / "rollouts" / "base__b.jsonl", C.OUT / "scores" / "base__b__by_base.jsonl"]


def _inputs(arm: str, lead: bool = False, conds: str = "") -> list[Path]:
    """What the pod's driver reads and continues: shared files (ref/ = the reference rollouts and scores of the server
    check, when the study has them), then the arm's own (those that exist). With `conds` (conditions added to a finished
    study) the pod gets the prefixes but not the anchors: it generates and scores only those conditions."""
    shared = [C.OUT / "prompts.jsonl", C.OUT / "backup_hub.json", C.OUT / "ref" / "base__b.rollouts.jsonl",
              C.OUT / "ref" / "base__b.by_base.jsonl", *(BASE_FILES[:1] if conds else BASE_FILES)]
    return list(dict.fromkeys(p for p in shared + _outputs(arm, lead, conds) if p.exists()))


def _outputs(arm: str, lead: bool = False, conds: str = "") -> list[Path]:
    """Every file the pod's driver appends to for this arm; the LEAD pod of a regenerate-everything study (run.pod27eval
    --lead) also writes the base prefixes, the base anchor and its scores by the base. With `conds`, only those conditions'
    rollouts and their two score files."""
    if conds:
        want = conds.split(",") if isinstance(conds, str) else list(conds)
        return ([C.OUT / "rollouts" / f"{arm}__{c}.jsonl" for c in want]
                + [C.OUT / "scores" / f"{arm}__{c}__by_{s}.jsonl" for c in want for s in (arm, "base")])
    conds = C.conditions(arm)
    return ((BASE_FILES if lead else [])
            + [C.OUT / "rollouts" / f"{arm}__{c}.jsonl" for c in conds]
            + [C.OUT / "scores" / f"{arm}__{c}__by_{s}.jsonl" for c in conds for s in (arm, "base")]
            + [C.OUT / "scores" / f"base__b__by_{arm}.jsonl"])


def push(server: str, arm: str, lead: bool = False, conds: str = "") -> None:
    assert arm in C.ARMS, f"{arm}: not an arm of {C.STUDY} ({list(C.ARMS)})"
    for p in _inputs(arm, lead, conds):
        rel = p.relative_to(C.OUT).as_posix()
        dst = f"{REMOTE}/{rel}"
        local = _sha(p)
        have = _out(server, f"[ -f {shlex.quote(dst)} ] && sha256sum {shlex.quote(dst)} | cut -d' ' -f1 || echo none").strip()
        if have == local:
            print(f"  = {rel} (already on the pod, identical)")
            continue
        assert have == "none", f"{rel}: the pod holds a DIFFERENT file; refusing to overwrite it (pull first)"
        with open(p, "rb") as f:
            r = _ssh(server, f"mkdir -p {shlex.quote(os.path.dirname(dst))} && cat > {shlex.quote(dst)}.part && "
                             f"mv {shlex.quote(dst)}.part {shlex.quote(dst)}", stdin=f)
        assert r.returncode == 0, r.stderr.decode(errors="replace")[-400:]
        got = _out(server, f"sha256sum {shlex.quote(dst)} | cut -d' ' -f1").strip()
        assert got == local, f"{rel}: checksum on the pod differs after the copy"
        print(f"  > {rel} ({p.stat().st_size / 1e6:.1f} MB, sha256 verified)")


def start(server: str, arm: str, job: str = "pod27", lead: bool = False, conds: str = "") -> None:
    C.refuse_if_paused(f"the pod driver for {arm}")
    assert job in ("pod27", "pod27eval") and (job == "pod27eval" or not lead), (job, lead)
    assert arm in C.ARMS, f"{arm}: not an arm of {C.STUDY} ({list(C.ARMS)})"
    boot = _out(server, "tail -n 3 /workspace/boot.log")
    assert "READY" in boot, f"the pod's boot has not printed READY yet:\n{boot}"
    running = _out(server, f"pgrep -fa {shlex.quote(DRIVER)} || true").strip()
    assert not running, f"a driver is already running on the pod:\n{running}"
    vllm = _out(server, "pgrep -fa 'vllm.entrypoints.openai.api_serve[r]' || true").strip()
    assert not vllm, f"a vLLM server is already running on the pod (an orphan of a killed driver?): kill it by pid first\n{vllm}"
    # `;` not `&&` before nohup: with `a && b &` the shell backgrounds the whole list in a subshell that keeps the SSH
    # channel's stdout, and the ssh call never returns (2026-12-14: the driver started, the launch call timed out).
    cmd = (f"cd {WORKDIR}; export LLR_STUDY={C.STUDY} HF_HOME=/workspace/hf VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1; "
           f"nohup uv run python -m scratch.prefill_lora_vs_full.llr.run {job} --arm {arm}{' --lead' if lead else ''}{' --conds ' + conds if conds else ''} >> {_log(arm)} 2>&1 < /dev/null & "
           f"echo started")
    print(f"on {server}:\n  {cmd}")
    print(_out(server, cmd, timeout=60).strip())


def status(server: str, arm: str, lines: int = 12, lead: bool = False, conds: str = "") -> None:
    files = " ".join(shlex.quote(f"{REMOTE}/{p.relative_to(C.OUT).as_posix()}") for p in _outputs(arm, lead, conds))
    print(_out(server, f"echo '--- driver'; pgrep -fa {shlex.quote(DRIVER)} || echo 'no driver process'; "
                       f"echo '--- rows'; wc -l {files} 2>/dev/null | sed 's#{REMOTE}/##'; "
                       f"echo '--- gpu'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader; "
                       f"echo '--- log tail'; tail -n {int(lines)} {_log(arm)} 2>/dev/null | cut -c1-300"))


def pull(server: str, arm: str, lead: bool = False, conds: str = "") -> None:
    for p in _outputs(arm, lead, conds):
        rel = p.relative_to(C.OUT).as_posix()
        src = f"{REMOTE}/{rel}"
        if _out(server, f"[ -f {shlex.quote(src)} ] && echo yes || echo no").strip() != "yes":
            continue
        tmp = p.with_suffix(".pulling")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as f:
            r = _ssh(server, f"cat {shlex.quote(src)}", stdout=f)
        assert r.returncode == 0, r.stderr.decode(errors="replace")[-400:]
        data = tmp.read_bytes()
        cut = data.rfind(b"\n") + 1               # a line being appended as we read is left for the next pull
        if cut != len(data):
            with open(tmp, "r+b") as f:
                f.truncate(cut)
        old = p.stat().st_size if p.exists() else 0
        if old > cut or (old and _sha(tmp, old) != _sha(p)):
            tmp.unlink()
            raise AssertionError(f"{rel}: the pod's file does not start with the local file's bytes; refusing to replace it")
        os.replace(tmp, p)
        print(f"  < {rel}: {old / 1e6:.1f} -> {cut / 1e6:.1f} MB, {sum(1 for _ in open(p, 'rb'))} lines")
    log = C.OUT / "logs" / f"pod_{arm}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(_ssh(server, f"cat {_log(arm)} 2>/dev/null || true").stdout)
    for name in ("serving_facts.json", "top_bench.json"):      # what this pod's server reported / decided
        got = _ssh(server, f"cat {REMOTE}/{name} 2>/dev/null || true").stdout
        if got:
            (C.OUT / "logs" / f"pod_{arm}_{name}").write_bytes(got)


if __name__ == "__main__":
    fire.Fire({"push": push, "start": start, "status": status, "pull": pull})
