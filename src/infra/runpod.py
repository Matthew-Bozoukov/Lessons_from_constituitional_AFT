# ABOUTME: The one place this repo rents a GPU: RunPod REST v2 client, `provision_runpod` (rent a
# ABOUTME: pod running any script) and `serve_vllm` (rent one serving a base + LoRA modules).

"""RunPod pods: rent, serve, and above all tear down.

`provision_runpod(spec, name=, start_script=)` is the only function in the repo that creates a
pod, and it knows nothing about what the pod runs. `serve_vllm` is the vLLM layer on top of it;
a training or harness driver supplies its own `start_script` instead. What to rent comes from a
`ProvisionSpec` built from a config `provision:` block, never from a constant at a call site --
so which GPU a run used is part of its record.


The `serve_vllm` pod boots credential-light (an HF token only when one is given, never the
RunPod key), installs vLLM into a Python 3.12 venv, pulls the base model and every adapter,
pins the thinking mode into the chat template exactly as src/infra/endpoints/vllm.pin_template
does, and serves `base` + one LoRA module per adapter on :8000, published through the
proxy at https://<pod>-8000.proxy.runpod.net/v1. Its boot log is /workspace/boot.log on the
pod, read over SSH (`boot_log`), so "still downloading" can be told from "dead". No pod
serves its files over HTTP: the file server the bootstraps started on port 8080 from
2026-07-31 to 2026-12-09 published /workspace, where `--push_env` lands the HF token, at a
world-readable URL (`docs/GOTCHAS.md` 2026-12-09). That shape is `uv run chat`'s: a
long-lived box several conversations point at. EVALS do not use it — an eval pod holds
vLLM and the weights, and `run_eval` starts, pins, swaps and stops the server over SSH,
so there is exactly one place that decides how a model under measurement is served.

Everything a pod costs is time on a billing meter, so this module also owns the three
ways one is torn down: `terminate` (verified against the API, not fire-and-forget), the
detached `watchdog` process that terminates a pod when the process that launched it is
gone or a lifetime cap passes (CLAUDE.md "Paid infrastructure": never rely on the
orchestrator surviving), and `orphans` for the startup sweep.

    python -m src.infra.runpod watchdog <pod_id> <parent_pid> <max_lifetime_s> <log>

The bottom of this file is the `uv run runpod` CLI (`up`/`status`/`pods`/`down`): the one
command that gets a person a GPU box, in the shape the work needs — `--train <config>`
clones this repo at the commit you are on, `--eval <eval> --target <hf>` installs vLLM and
pulls the weights, on the card the model's profile names for THAT eval.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
import time
import socket
import shlex
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass, fields
from typing import Any, Callable, Sequence

import requests

from src.infra.endpoints.vllm import (
    CONTENT_FORMAT_FLAGS, POD_VENV, _full_model_template_edits, locked_serving_packages, pin_prefix, ssh_argv)
from src.model_profile import gpu_entry, gpu_for, pinned_revision

REST = "https://api.runpod.io/v2"
# The host CUDA versions a pod may be scheduled on. RunPod's `allowedCudaVersions` matches the
# host's REPORTED version exactly, and the fleet moves: on 2026-10-30 every available H100 and
# H200 reported 13.2, so the old pin of "13.0" alone found no host in either cloud while the
# catalogue showed stock ("no longer any instances available"). Everything here needs the CUDA
# 13 family (torch cu130: driver >= 580). `provision_runpod` sends the LOWEST of these as
# `gpu.minCudaVersion`, a floor, so a host that has moved past the list still matches; keep ""
# for "no constraint".
CUDA_VERSIONS = "13.0,13.1,13.2,13.3"
IMAGE = "runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204"
GPU = "NVIDIA H100 80GB HBM3"
# Pods this repo's chat tool provisions carry this prefix, which is the ONLY thing the
# sweep and the watchdog will ever terminate: a teammate's pod is reported, never touched.
CHAT_POD_PREFIX = "chat-"
POD_OWNER = "lessons-from-constitutional-aft"


def pod_for_server(server: str) -> dict:
    """Resolve SSH aliases through ssh, then identify one owned pod using live API data."""
    argv, host = ssh_argv(server)
    result = subprocess.run([*argv, "-G", host], capture_output=True, text=True, check=True)
    config = dict(line.split(None, 1) for line in result.stdout.splitlines() if " " in line)
    if config.get("proxycommand", "none") != "none" or config.get("proxyjump", "none") != "none":
        raise ValueError("Automatic teardown does not support SSH proxy/jump hosts")
    def resolve(host: str) -> set[str]:
        return {item[4][0] for item in socket.getaddrinfo(host, None)}
    addresses = resolve(config["hostname"])
    # The LIST leaves a pod's address empty (REST v2, observed 2026-12-04: `--terminate-pod`
    # matched nothing and refused every run), so a pod listed without one is read on its own,
    # which is where `runpod up` gets the address from too.
    pods = [p if ssh_endpoint(p) is not None else call("GET", f"/pods/{p['id']}") for p in active_pods()]
    matches = [p for p in pods if (endpoint := ssh_endpoint(p)) is not None
               and str(endpoint[1]) == config["port"] and resolve(endpoint[0]) & addresses]
    if len(matches) != 1:
        raise ValueError(f"--terminate-pod requires exactly one live pod matching {server}")
    pod = matches[0]
    env = pod.get("env") or {}
    if env.get("LASR_POD_OWNER") != POD_OWNER:
        raise ValueError("Refusing teardown: pod lacks this repository's provisioning marker")
    deadline = float(env.get("LASR_POD_DEADLINE", "nan"))
    if not math.isfinite(deadline):
        raise ValueError("Refusing teardown: pod has no valid provisioning deadline")
    return pod


def teardown(pod_id: str) -> None:
    """Verify termination, report the account sweep and spend before retiring a guard."""
    gone = terminate(pod_id)
    remaining = active_pods()
    print("Remaining account pods:", [(p.get("id"), p.get("name")) for p in remaining], flush=True)
    print("RunPod spend:", account_spend(remaining), flush=True)
    if not gone or any(p.get("id") == pod_id for p in remaining):
        raise RuntimeError(f"Pod {pod_id} may still be billing")


@contextmanager
def eval_pod(server: str):
    """Explicitly own an API-resolved pod for this eval's full lifetime, including publish.

    Yields `release()`: tear the pod down NOW, once. An eval whose remaining work never
    touches the model (MASK's batch judging: every generation is on disk before the batch
    is submitted, and the wait was 28-115 min on the 2026-09-10 runs) calls it early rather
    than billing the GPU through the wait; the exit path calls the same function, so the
    pod is torn down exactly once either way.
    """
    pod = pod_for_server(server)
    seconds = max(1, math.ceil(float(pod["env"]["LASR_POD_DEADLINE"]) - time.time()))
    log = Path("output/runpod") / f"{pod['id']}-eval-watchdog.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    guard = None
    done = False

    def release() -> None:
        nonlocal done
        if done:
            return
        done = True
        teardown(pod["id"])

    try:
        guard = start_watchdog(pod["id"], seconds, log)
        if float(pod["env"]["LASR_POD_DEADLINE"]) <= time.time():
            raise RuntimeError("Pod deadline has already expired")
        yield release
    finally:
        release()
        if guard is not None:
            guard.terminate()


def _key() -> str:
    """Return the RunPod API key, or explain how to get a working one."""
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        raise RuntimeError("RUNPOD_API_KEY is not set. Put it in .env or export it.")
    return key


def call(method: str, path: str, *, attempts: int = 6, **kwargs: Any) -> Any:
    """Call the RunPod REST v2 API (`REST` + path, Bearer key), with the retries it asks for.

    Every public RunPod API is rate-limited per account (2026-10-27: 180/min, 3600/hr,
    43200/day) and answers a 429 with `Retry-After`; this sleeps that out and retries, and
    does the same with exponential backoff on a 5xx, which the API documents as transient
    and safe to retry. Any other failure raises `requests.HTTPError` (with `.response`) whose
    message carries the API's RFC 9457 problem detail, so a 422 names the offending field.
    """
    headers = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}
    for attempt in range(attempts):
        resp = requests.request(method, f"{REST}{path}", headers=headers, timeout=60, **kwargs)
        transient = resp.status_code == 429 or resp.status_code >= 500
        if not transient or attempt + 1 == attempts:
            break
        wait = _retry_after(resp) or min(60, 2 ** attempt)
        print(f"RunPod {resp.status_code} on {method} {path}; retrying in {wait}s", flush=True)
        time.sleep(wait)
    if resp.status_code == 401:
        raise RuntimeError(
            "RunPod rejected the API key (401). Keys are created at "
            "https://console.runpod.io/user/settings -> API Keys, and must have WRITE "
            "permission to create pods - a read-only key 401s on every endpoint. Check the "
            "key belongs to the account holding your credit."
        )
    if not resp.ok:
        raise requests.HTTPError(
            f"{resp.status_code} from {method} {path}: {_problem(resp)}", response=resp)
    return resp.json() if resp.content else {}


def _retry_after(resp: requests.Response) -> int:
    """`Retry-After` in whole seconds (the API sends an integer), 0 when absent or odd."""
    try:
        return max(0, int(float(resp.headers.get("Retry-After", "0"))))
    except ValueError:
        return 0


def _problem(resp: requests.Response) -> str:
    """The API's RFC 9457 problem (`title`, `detail`, `errors`) on one line, else the raw body."""
    try:
        body = resp.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return resp.text[:300]
    parts = [str(body[k]) for k in ("title", "detail") if body.get(k)]
    parts += [str(e) for e in body.get("errors") or []]
    return "; ".join(parts) or resp.text[:300]


def endpoint_url(pod_id: str) -> str:
    return f"https://{pod_id}-8000.proxy.runpod.net/v1"


def pod_file(pod_id: str, path: str, timeout_s: int = 30) -> str:
    """A file on the pod, read over SSH; "" until the pod has an SSH endpoint and answers.

    SSH is the only way this repo reads a pod's files. Until 2026-12-09 every bootstrap
    also started `python3 -m http.server` in /workspace on port 8080, which RunPod published
    at a public proxy URL: the boot log was browsable, and so was the `.env` that
    `--push_env` writes to /workspace on an eval pod (HF_TOKEN + the W&B trio). The .env
    still lands there, since the pod reads its credentials from it; it is simply no longer
    served. A boot that has not answered SSH yet reads as an empty log, exactly as the
    unreachable proxy used to.
    """
    try:
        endpoint = ssh_endpoint(call("GET", f"/pods/{pod_id}"))
    except RuntimeError:
        return ""
    if endpoint is None:
        return ""
    host, port = endpoint
    argv, target = ssh_argv(f"root@{host}:{port}")
    try:
        result = subprocess.run(
            [*argv, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR",
             target, f"cat {shlex.quote(path)}"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_s, text=True)
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def boot_log(pod_id: str) -> str:
    """The pod's /workspace/boot.log, "" until SSH answers."""
    return pod_file(pod_id, "/workspace/boot.log")


def run_log(pod_id: str) -> str:
    """The log of the command a `up --run` pod runs itself (`_bootstrap` `then`)."""
    return pod_file(pod_id, "/workspace/train.log")


def log_hint(host: str, port: int, path: str = "/workspace/boot.log") -> str:
    """The command a reader types to follow a pod's log: SSH, the only door."""
    return f"ssh -p {port} root@{host} 'tail -n 30 -f {path}'"


def headless_env() -> dict[str, str]:
    """What `--push_env` hands a `--run` pod, as its environment: HF_TOKEN, HF_ORG and the
    W&B trio when set here. The same set `SshExec.push_hf_env` writes over SSH, read from
    this process's environment (a cloud session has no .env file)."""
    from src.infra.endpoints.vllm import WANDB_ENV
    from src.infra.huggingface import hf_org, hf_token

    token = hf_token()
    assert token, "--push_env: no HF_TOKEN in this environment; nothing to hand the pod"
    env = {"HF_TOKEN": token, "HF_ORG": hf_org()}
    env |= {k: os.environ[k] for k in WANDB_ENV if os.environ.get(k)}
    return env


def ssh_endpoint(pod: dict) -> tuple[str, int] | None:
    """A pod's direct SSH (host, port), or None until RunPod has published its 22/tcp mapping.

    `ssh.direct` is the API's own answer (null while provisioning); the runtime port table
    is the same mapping seen from the container side and covers a pod whose `ssh` block
    is missing, so both are read before giving up.
    """
    direct = (pod.get("ssh") or {}).get("direct") or {}
    if direct.get("host") and direct.get("port"):
        return str(direct["host"]), int(direct["port"])
    for mapping in (pod.get("runtime") or {}).get("ports") or []:
        if mapping.get("private") == 22 and mapping.get("ip") and mapping.get("public"):
            return str(mapping["ip"]), int(mapping["public"])
    return None


# --- the serving pod ------------------------------------------------------------------------


@dataclass(frozen=True)
class ProvisionSpec:
    """What to rent. Every field a caller might reasonably vary, none of them a constant.

    Built from a config `provision:` block (`ProvisionSpec.from_config`) so the GPU choice is
    part of the scientific record of a run rather than a default buried in this module. `gpu`
    must match RunPod's catalogue id exactly -- `gpu_price` is the cheap way to check one
    before renting it.
    """
    gpu: str = GPU
    count: int = 1
    cloud: str = "SECURE"
    disk_gb: int = 200
    cuda: str = CUDA_VERSIONS   # its lowest version is the host's floor; "" = no constraint
    data_centers: str = ""      # comma-separated RunPod data-centre ids (EU-SE-1); "" = anywhere
    image: str = IMAGE
    max_hours: float = 6.0
    pubkey_path: str = "~/.ssh/id_ed25519.pub"
    terminate_at: str = ""      # RFC 3339 expiry: the pod deletes ITSELF then (self_destruct_prefix)

    @classmethod
    def from_config(cls, cfg: Any | None) -> "ProvisionSpec":
        """Build from a config `provision:` block (dict / OmegaConf); unknown keys are an error."""
        if not cfg:
            return cls()
        d = dict(cfg)
        unknown = set(d) - {f.name for f in fields(cls)}
        assert not unknown, (
            f"unknown provision keys {sorted(unknown)}; allowed: "
            f"{sorted(f.name for f in fields(cls))}")
        return cls(**d)


def provision_runpod(
    spec: ProvisionSpec,
    *,
    name: str,
    start_script: str,
    env: dict[str, str] | None = None,
    ports: tuple[str, ...] = ("8000/http", "22/tcp"),
) -> str:
    """Rent a pod and return its id. BILLS FROM THIS MOMENT until `terminate`.

    The one place in the repo that creates a RunPod pod. Everything specific to what the pod
    then DOES belongs in `start_script`, which the caller builds -- `serve_vllm` for a serving
    pod, the training driver for a training one. That split is why this function knows nothing
    about vLLM, adapters or thinking modes.

    Callers must pair this with teardown they do not rely on their own process to run
    (CLAUDE.md "Paid infrastructure"): `start_watchdog` plus a `terminate` in a `finally`.
    """
    env = dict(env or {})
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    pubkey_file = Path(spec.pubkey_path).expanduser()
    if pubkey_file.exists():
        pubkey = pubkey_file.read_text().strip()
        assert pubkey.startswith("ssh-"), f"not an ssh public key: {pubkey_file}"
        env["PUBLIC_KEY"] = pubkey
    if spec.terminate_at:
        deadline = datetime.fromisoformat(spec.terminate_at.replace("Z", "+00:00"))
        if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
            raise ValueError("terminate_at must be a future timezone-aware timestamp")
        # The expiry travels IN the pod, armed before the first line of the caller's script.
        start_script = self_destruct_prefix(deadline.timestamp()) + start_script
    cuda = [c.strip() for c in str(spec.cuda).split(",") if c.strip()]
    data_centers = [c.strip().upper() for c in str(spec.data_centers).split(",") if c.strip()]
    pod = call("POST", "/pods", json={
        # The RunPod account is SHARED with teammates: the name says whose pod it is and
        # what it serves, and the prefix is what marks it as this tool's to tear down.
        "name": name,
        "image": spec.image,
        "cloud": spec.cloud,
        # Both constraints are omitted entirely when unset; v2 places by data-centre id
        # (`EU-SE-1`, `US-CA-2`; `GET /catalog/datacenters` lists them), never by country.
        # CUDA is a FLOOR (`minCudaVersion`), never v2's `allowedCudaVersions`, which matches
        # EXACTLY: 2026-10-30 every H200 with stock reported 13.2, so `["13.0"]` answered "no
        # instances available" in every data centre and cloud while an unfiltered create got
        # one at once. A list given here is read as its lowest version.
        "gpu": {"id": spec.gpu, "count": spec.count,
                **({"minCudaVersion": min(cuda, key=_version)} if cuda else {})},
        "disk": spec.disk_gb,
        "ports": list(ports),
        # The container command: it REPLACES the image's own start script (see `bootstrap_script`).
        "cmd": ["bash", "-lc", start_script],
        "env": env,
        **({"dataCenterIds": data_centers} if data_centers else {}),
    })
    return str(pod["id"])


def _version(text: str) -> tuple[int, ...]:
    """`13.2` -> (13, 2), so CUDA versions compare numerically."""
    return tuple(int(p) for p in str(text).split("."))


def self_destruct_prefix(deadline_epoch: float) -> str:
    """Shell that deletes THIS pod at an absolute time, from inside the pod.

    REST v2 has no provider-side expiry. The GraphQL `terminateAfter` this replaced was, per
    RunPod's own CLI maintainers, accepted and never enforced (they dropped `--terminate-after`
    for that reason); nothing in this repo's logs shows it ever firing either -- every
    automatic teardown on record was the LOCAL watchdog (`start_watchdog`), which stays. So
    the pod now also carries its own: RunPod injects a pod-scoped `RUNPOD_API_KEY`
    and `RUNPOD_POD_ID` into every container; a v2 DELETE with that key removes the pod, and
    `runpodctl`, which every RunPod pod ships with configured for that same key, is the
    second shot each round (both of its spellings, the CLI renamed the verb).
    The clock is an absolute epoch, not a sleep, so a container restart cannot push the
    deadline back, and the loop retries every 30s through a 429 until the pod is gone,
    which ends it. No credential of ours leaves. NOT yet verified live: the account had no
    credit on 2026-10-29 (402 on every create) -- the first `runpod up` after a top-up is
    the check (watch `runpod pods` past the deadline).
    """
    deadline = int(math.ceil(deadline_epoch))
    return ('(while [ "$(date +%s)" -lt ' + str(deadline) + ' ]; do sleep 30; done; '
            + _DELETE_SELF + ') >/dev/null 2>&1 </dev/null &\n')


# The pod deleting itself with its own pod-scoped key (see `self_destruct_prefix`), retried
# through a 429 until it is gone.
_DELETE_SELF = ('while :; do curl -sf -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" '
                '"' + REST + '/pods/$RUNPOD_POD_ID" && break; '
                'runpodctl pod delete "$RUNPOD_POD_ID" && break; '
                'runpodctl remove pod "$RUNPOD_POD_ID" && break; sleep 30; done')


def account_spend(pods: list[dict] | None = None) -> dict:
    """What the account is spending, from REST v2: today's total (UTC) and the live burn.

    v2 has no balance route -- `GET /billing*` is spend history, and every "balance" in
    its schema is a load balancer -- so the credit remaining is read in the console, not
    here. `pods` is an `active_pods()` listing to reuse under the rate limit.
    """
    pods = active_pods() if pods is None else pods
    today = call("GET", "/billing", params={"lastN": 1, "bucketSize": "day"})
    running = [p for p in pods if p.get("status") == "RUNNING"]
    return {"spend_today_usd": round(float(today["metadata"]["totals"]["totalAmount"]), 2),
            "spend_per_hr_usd": round(sum(float(p.get("cost") or 0) for p in running), 2),
            "running_pods": len(running)}


def bootstrap_script(
    base: str,
    mods: list[tuple[str, str]],
    *,
    hf_token: str | None,
    max_len: int,
    lora_rank: int,
    max_num_seqs: int,
    mode: str,
    reasoning_parser: str | None,
    tool_call_parser: str | None,
) -> str:
    """Pod startup script: install vLLM, pull base + each adapter, pin the mode, serve.

    Two rules this script encodes, both learned the hard way (scratch/serve_adapter_runpod.py,
    2026-08-16..19): credentials never pass through `set -x` (boot.log is a file every
    reader of the pod sees, and until 2026-12-09 it was served at a public URL), and
    every command is one line — a backslash continuation inside a Python f-string is eaten
    by Python, not passed to bash, which once truncated the serve command into a foreground
    hang that billed for hours. `validate_bootstrap` checks the result before a pod exists.

    Args:
        base: HF id of the base model.
        mods: (served_name, adapter_repo) pairs; each becomes a LoRA module.
        hf_token: Exported on the pod for gated/private pulls; None = credential-free.
        mode: 'think' | 'nothink' | '' — pinned into the served template when set.
        reasoning_parser: vLLM `--reasoning-parser` (think-mode only, see plan_serving).
        tool_call_parser: vLLM `--tool-call-parser` (agentic harnesses only).
    """
    rev = pinned_revision(base)     # the profile's base commit; None = the head
    rev_flag = f" --revision {rev}" if rev else ""
    downloads = "\n".join(
        f"$VENV/bin/hf download {repo} --local-dir /workspace/adapter{i}"
        for i, (_, repo) in enumerate(mods)
    )
    content_format = " ".join(CONTENT_FORMAT_FLAGS)   # strings, always: see its definition
    parser_flags = ""
    if reasoning_parser:
        parser_flags += f" --reasoning-parser {reasoning_parser}"
    if tool_call_parser:
        parser_flags += (
            f" --enable-auto-tool-choice --tool-call-parser {tool_call_parser}"
        )
    # Pin thinking mode into the SERVED template. The prefix comes from vllm.pin_prefix -- the
    # SAME text the local path prepends -- so the two cannot drift; only the place it is applied
    # differs (here the template is read from the tokenizer at boot, on the pod).
    # Qwen3.6's stock template does NOT enable thinking by default, so a
    # client that cannot pass chat_template_kwargs (the ODCV harness cannot) gets no
    # `<think>` prefill; the model then emits a short think-wrapped answer, never closes
    # </think>, and the reasoning parser discards the lot -- 36 tokens, empty content, and a
    # transcript that looks like the model said nothing. Verified on a pod 2026-08-16:
    # base answered fine while the adapter returned empty until the flag was pinned.
    pin_block, template_flag = "", ""
    if mode:
        prefix = pin_prefix(mode)          # canonical; repr() below handles the escaping
        # The family's template edits (ModelProfile.template_edits), applied on the pod the way
        # vllm.pin_template applies them here: each must match exactly once.
        edits = list(_full_model_template_edits(base))
        pin_block = (
            "$VENV/bin/python - <<'PYEOF'\n"
            "import pathlib\n"
            "from transformers import AutoTokenizer\n"
            f"tok = AutoTokenizer.from_pretrained('{base}', revision={rev!r}, trust_remote_code=True)\n"
            "t = tok.chat_template\n"
            "assert t, 'no chat_template on the tokenizer'\n"
            f"for find, replace in {edits!r}:\n"
            "    assert t.count(find) == 1, ('template edit does not match exactly once', find, t.count(find))\n"
            "    t = t.replace(find, replace)\n"
            f"pinned = {prefix!r} + t\n"
            "pathlib.Path('/workspace/chat_template.jinja').write_text(pinned)\n"
            "print('PINNED_TEMPLATE_CHARS', len(pinned))\n"
            "PYEOF"
        )
        template_flag = " --chat-template /workspace/chat_template.jinja"
    token_block = (
        f"set +x\nexport HF_TOKEN={hf_token}\nset -x"
        if hf_token
        else "echo 'no HF token: public repos only'"
    )
    lora_modules = " ".join(
        f"{served}=/workspace/adapter{i}" for i, (served, _) in enumerate(mods)
    )
    return f"""mkdir -p /workspace
exec > >(tee -a /workspace/boot.log) 2>&1
set -euxo pipefail
# SSH, so a docker host can tunnel to this endpoint instead of using the HTTPS proxy
# (docs/LOG.md 2026-08-09: the proxy times out on ODCV's long non-streaming rollouts).
# Overriding the container command (`cmd`) REPLACES the image start script that normally
# installs PUBLIC_KEY and starts sshd, so it has to be redone here or the pod has no SSH at all.
# PUBLIC_KEY is public by definition -- nothing secret is echoed into boot.log by these lines.
(mkdir -p ~/.ssh && [ -n "${{PUBLIC_KEY:-}}" ] && echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys) || true
chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys 2>/dev/null || true
# `ssh-keygen -A`: runpod/pytorch:1.6.0-* ships openssh-server installed but without host keys, so sshd exits with
# "no hostkeys available" (2026-12-08); the retired 0.7.0-dev image generated them at package install.
(apt-get update -qq && apt-get install -y -qq openssh-server >/dev/null 2>&1;  mkdir -p /run/sshd && ssh-keygen -A >/dev/null 2>&1; /usr/sbin/sshd -D &) || echo "sshd unavailable"
export HF_HOME=/workspace/hf
{token_block}
export HF_HUB_ENABLE_HF_TRANSFER=1
# flashinfer's JIT needs ninja and fails with exit 127 without it; the sampler flag is the
# belt to that braces, since a JIT failure surfaces only once the first request arrives.
export VLLM_USE_FLASHINFER_SAMPLER=0
# vLLM is installed into a PYTHON 3.12 venv, not the image's python3.10. Current
# flashinfer (pulled in by vllm) annotates with `array.array[int]`, which is 3.11+ syntax
# evaluated at import time, so on 3.10 the engine dies with
# "TypeError: 'type' object is not subscriptable" before any model loads. vLLM imports
# flashinfer.comm unconditionally from its compilation pass manager, so no env var
# disables it -- the interpreter version is the fix. (Observed 2026-08-16 on
# runpod/pytorch:0.7.0-dev-cu1281-torch271-ubuntu2204.)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
export VENV=/workspace/vllmenv
{_vllm_env_install("$VENV")}
$VENV/bin/python -c "import sys; print('venv python', sys.version)"
$VENV/bin/hf download {base}{rev_flag} >/dev/null
{downloads}
ls -la /workspace/adapter0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
{pin_block}
echo SERVE_STARTING
nohup $VENV/bin/python -m vllm.entrypoints.openai.api_server --model {base}{rev_flag} --served-model-name base --enable-lora --lora-modules {lora_modules} --max-lora-rank {lora_rank} --max-model-len {max_len} --max-num-seqs {max_num_seqs}{parser_flags}{template_flag} {content_format} --host 0.0.0.0 --port 8000 </dev/null > /workspace/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://localhost:8000/v1/models > /workspace/models.json && {{ echo VLLM_HEALTHY after ${{i}} polls; break; }}; sleep 15; done
cat /workspace/models.json || echo "NO MODELS RESPONSE"
echo SERVE_READY
sleep infinity
"""


def validate_bootstrap(script: str) -> None:
    """Refuse to create a billing pod on a script that is not valid bash or lost a flag."""
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        r = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    assert r.returncode == 0, f"bootstrap is not valid bash:\n{r.stderr}"
    for needle in (
        "--enable-lora",
        "--max-lora-rank",
        "--max-num-seqs",
        "--host 0.0.0.0",
        "--port 8000",
        "SERVE_READY",
        "VLLM_HEALTHY",
        "sshd",
        "authorized_keys",
    ):
        assert needle in script, f"bootstrap lost {needle!r}"
    serve_lines = [ln for ln in script.splitlines() if "api_server" in ln]
    assert len(serve_lines) == 1, (
        f"expected exactly one serve command, got {len(serve_lines)}"
    )
    assert serve_lines[0].rstrip().endswith("&"), (
        "serve command must background; it would hang"
    )


def serve_vllm(
    base: str,
    mods: list[tuple[str, str]],
    *,
    mode: str,
    pod_name: str,
    hf_token: str | None = None,
    max_len: int = 16384,
    lora_rank: int = 64,
    max_num_seqs: int = 32,
    gpu: str = GPU,
    disk_gb: int = 200,
    cloud: str = "SECURE",
    cuda: str = CUDA_VERSIONS,
    reasoning_parser: str | None = None,
    tool_call_parser: str | None = None,
    pubkey_path: str = "~/.ssh/id_ed25519.pub",
    provision: ProvisionSpec | None = None,
) -> str:
    """Rent a pod that SERVES `base` + `mods` over vLLM; returns its id.

    The vLLM half of provisioning: it decides what the pod runs (`bootstrap_script`) and
    hands the rental itself to `provision_runpod`. A caller wanting a pod for something else
    -- training, a docker harness -- calls `provision_runpod` directly with its own script.

    Serving parameters are the CALLER's to decide, from `ModelProfile` facts: this function
    applies them, it does not choose them. Bills from this moment until `terminate`.

    Args:
        cuda: Comma-separated CUDA versions the host driver must satisfy (CUDA_VERSIONS: the
            CUDA 13 family). vLLM pulls torch built for CUDA 13, which needs driver >= 580; an
            older host dies at `_cuda_init` with "NVIDIA driver too old". Sent as a floor, its
            lowest version (`provision_runpod`), so a host that has moved past the list still
            matches (2026-10-30: the fleet reported 13.2 and an exact "13.0" found no host).
        max_num_seqs: Qwen3.6's hybrid Mamba arch allocates one cache block per decode
            sequence and REFUSES TO START above the block count (vLLM's default dies with
            "exceeds available Mamba cache blocks"). 32 is the verified value in
            src/model_profile.py; a boot constraint, not a throughput preference.
        lora_rank: Must be >= every adapter's r; vLLM's default of 16 rejects r=64.
        pubkey_path: Injected as PUBLIC_KEY for SSH when the file exists; skipped otherwise.
    """
    script = bootstrap_script(
        base,
        mods,
        hf_token=hf_token,
        max_len=max_len,
        lora_rank=lora_rank,
        max_num_seqs=max_num_seqs,
        mode=mode,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
    )
    validate_bootstrap(script)
    return provision_runpod(
        provision or ProvisionSpec(gpu=gpu, disk_gb=disk_gb, cloud=cloud, cuda=cuda,
                                   pubkey_path=pubkey_path),
        name=pod_name,
        start_script=script,
    )


# --- observing pods -------------------------------------------------------------------------


def active_pods() -> list[dict]:
    """Every pod on the account, following the cursor (a page holds at most 1000)."""
    pods: list[dict] = []
    params: dict[str, Any] = {"limit": 1000}
    while True:
        page = call("GET", "/pods", params=params)
        pods += page.get("pods") or []
        pagination = page.get("pagination") or {}
        if not (pagination.get("hasNextPage") and pagination.get("nextCursor")):
            return pods
        params["cursor"] = pagination["nextCursor"]


def gpu_price(gpu: str = GPU, cloud: str = "SECURE") -> float | None:
    """$/hour for a GPU type, or None if the catalogue does not list it."""
    for entry in call("GET", "/catalog/gpus").get("gpus") or []:
        if entry.get("id") == gpu:
            price = (entry.get("price") or {}).get(cloud.lower())
            return float(price) if price else None
    return None


def boot_phase(pod_id: str) -> str:
    """The furthest marker the boot log has reached: booting → SERVE_STARTING → VLLM_HEALTHY → SERVE_READY."""
    boot = boot_log(pod_id)
    phase = "booting"
    for marker in ("SERVE_STARTING", "VLLM_HEALTHY", "SERVE_READY", "VLLM EXITED"):
        if marker in boot:
            phase = marker
    return phase


def wait_bootstrapped(pod_id: str, timeout_s: int = 3600, poll_s: int = 20,
                      marker: str = "READY") -> bool:
    """Block until a pod's bootstrap echoes `marker`, or the timeout passes.

    An eval pod starts no server, so `boot_phase`'s SERVE_* markers never appear on one;
    what it echoes when vLLM and every weight are in place is a single `READY` line
    (`_bootstrap`). Pulling the ~150GB base takes 20-30 minutes, hence the hour default.
    A training pod echoes `READY <sha>` once the clone, `uv sync` and the causal-conv1d
    build are done, and `up` waits for exactly that line.

    Returns:
        True if the marker appeared. False on timeout — the caller still owns the pod and
        must still tear it down.
    """
    deadline = time.time() + timeout_s
    seen = ""
    while time.time() < deadline:
        seen = boot_log(pod_id)            # "" until the pod answers SSH; keep waiting
        if marker in seen:
            return True
        remaining = int(deadline - time.time())
        print(f"    ... still bootstrapping ({remaining}s left)", flush=True)
        time.sleep(poll_s)
    return False


# A training pod's bootstrap, in order (`_bootstrap` with a clone): each echo marks a step
# it has reached, so the last one in the log is where a slow or stuck boot is.
TRAIN_BOOT_STEPS = (("CLONING", "cloning the repo"),
                    ("BUILDING_CAUSAL_CONV1D", "uv sync done; building causal-conv1d"),
                    ("READY", "ready"))
_BOOT_ERROR = re.compile(r"Traceback|\w*Error:|\berror:|FAILED|No space left|Killed|timed out")


def boot_diagnosis(pod_id: str, tail: int = 20) -> str:
    """What a pod's boot log says about why it has not reached READY: the last step it got
    to, every line that looks like an error, and the log's tail. Read-only: it never touches
    the pod, so a slow boot can be diagnosed without losing it."""
    log = boot_log(pod_id)
    if not log:
        return f"boot log unreachable over SSH (pod {pod_id}) -- is the pod running, has it an IP?"
    lines = [l for l in log.splitlines() if l.strip()]
    reached = [desc for mark, desc in TRAIN_BOOT_STEPS if any(mark in l for l in lines)]
    errors = [l for l in lines if _BOOT_ERROR.search(l)][-10:]
    return "\n".join([
        f"last boot step reached: {reached[-1] if reached else 'none (still installing uv / git)'}",
        f"error-looking lines ({len(errors)}):", *[f"  {l[:200]}" for l in errors],
        f"last {tail} lines of /workspace/boot.log:", *[f"  {l[:200]}" for l in lines[-tail:]],
    ])


def served_models(endpoint: str, timeout: int = 30) -> list[str] | None:
    """Model ids an OpenAI-compatible endpoint lists, or None when it does not answer."""
    try:
        r = requests.get(f"{endpoint}/models", timeout=timeout)
        if not r.ok:
            return None
        return [m["id"] for m in r.json().get("data", [])]
    except (requests.RequestException, ValueError, KeyError):
        return None


def wait_serving(
    pod_id: str,
    *,
    timeout_s: int = 2700,
    interval_s: int = 30,
    on_phase: Callable[[str], None] = lambda _: None,
) -> list[str]:
    """Block until the pod's endpoint lists models; report each boot-phase change.

    Raises:
        RuntimeError: vLLM exited on the pod (the boot log says so) — no point waiting.
        TimeoutError: nothing served within `timeout_s`. The pod is still RUNNING and
            billing; the caller decides whether to tear it down.
    """
    deadline = time.time() + timeout_s
    last_phase = ""
    while time.time() < deadline:
        phase = boot_phase(pod_id)
        if phase != last_phase:
            on_phase(phase)
            last_phase = phase
        if phase == "VLLM EXITED":
            raise RuntimeError(
                f"vLLM exited on pod {pod_id}; read /workspace/boot.log there over SSH"
            )
        models = served_models(endpoint_url(pod_id), timeout=15)
        if models:
            return models
        time.sleep(interval_s)
    raise TimeoutError(
        f"pod {pod_id} served nothing within {timeout_s // 60} min; "
        "boot log: /workspace/boot.log on the pod, over SSH"
    )


def warm_proxy(endpoint: str, model: str, n: int = 4, timeout_s: int = 300) -> None:
    """Fire tiny requests until `n` in a row return 200.

    docs/GOTCHAS.md 2026-08-19: `/v1/models` answering does NOT mean the proxy is routing;
    it can 404 for a minute or two after vLLM is healthy, and a single probe sails through
    while the first real burst does not.
    """
    deadline = time.time() + timeout_s
    ok = 0
    while ok < n and time.time() < deadline:
        try:
            r = requests.post(
                f"{endpoint}/chat/completions",
                timeout=60,
                json={
                    "model": model,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            ok = ok + 1 if r.status_code == 200 else 0
        except requests.RequestException:
            ok = 0
        if ok < n:
            time.sleep(5)


# --- tearing down ---------------------------------------------------------------------------


def terminate(pod_id: str, attempts: int = 5) -> bool:
    """Delete a pod and VERIFY it is gone from the account; True when confirmed.

    A DELETE that returns 200 has been observed to leave a pod listed for a while; billing
    stops only when it is actually gone, so this re-lists and retries rather than trusting
    the first response.
    """
    for _ in range(attempts):
        try:
            call("DELETE", f"/pods/{pod_id}")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                return True
        time.sleep(3)
        if pod_id not in {p.get("id") for p in active_pods()}:
            return True
    return False


def orphans(pods: list[dict]) -> list[dict]:
    """The pods this tool provisioned (by name prefix) — the only ones it may sweep."""
    return [p for p in pods if str(p.get("name", "")).startswith(CHAT_POD_PREFIX)]


def start_watchdog(
    pod_id: str, max_lifetime_s: int, log_path: Path, *, parent_pid: int | None = None
) -> subprocess.Popen:
    """Spawn a detached watchdog; parent_pid=0 selects deadline-only provisioning guard.

    A separate session on POSIX, or a detached, windowless process on Windows, keeps
    terminal closure from taking the watchdog with it. It notices the parent is gone
    and terminates the pod. It reads the RunPod key from .env like everything else.
    """
    parent = os.getpid() if parent_pid is None else parent_pid
    identity = _process_identity(parent) if parent else ""
    if parent and not identity:
        raise RuntimeError("Cannot identify watchdog parent process")
    detached = (
        # DETACHED_PROCESS lets the Windows venv redirector's Python child allocate
        # a new console. CREATE_NO_WINDOW also keeps that child windowless.
        {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
        if sys.platform == "win32" else {"start_new_session": True}
    )
    with open(log_path, "a") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "src.infra.runpod", "watchdog", pod_id,
             str(parent), str(max_lifetime_s), str(log_path), identity],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            **detached, cwd=str(Path.cwd()),
        )


def _parent_alive(pid: int) -> bool:
    """Check liveness without sending a destructive signal on Windows."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        # os.kill(pid, 0) calls TerminateProcess on Windows. A zero-time process
        # wait instead observes whether it has exited, without changing its state.
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists
                return False
            if error == 5:  # ERROR_ACCESS_DENIED: same conservative rule as POSIX
                return True
            raise ctypes.WinError(error)
        try:
            state = kernel.WaitForSingleObject(handle, 0)
            if state == 0:  # WAIT_OBJECT_0: process exited
                return False
            if state == 258:  # WAIT_TIMEOUT: still running
                return True
            raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _process_identity(pid: int) -> str:
    """Cross-platform process birth time prevents treating a recycled PID as our eval."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            if ctypes.get_last_error() == 87:
                return ""
            raise RuntimeError("Cannot inspect watchdog parent process")
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                raise RuntimeError("Cannot inspect watchdog parent birth time")
            return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                            capture_output=True, text=True, timeout=5)
    if result.returncode not in (0, 1):
        raise RuntimeError("Cannot inspect watchdog parent process")
    return result.stdout.strip()


def watchdog(
    pod_id: str, parent_pid: int, max_lifetime_s: int, interval_s: int = 30,
    parent_identity: str = "",
) -> None:
    """Terminate `pod_id` when the parent process is gone, or when the lifetime cap passes.

    Idles otherwise. Exits once the pod is no longer listed (whoever removed it).
    """
    started = time.time()
    print(
        f"watchdog: pod {pod_id} parent {parent_pid} cap {max_lifetime_s}s", flush=True
    )
    while True:
        time.sleep(interval_s)
        try:
            listed = pod_id in {p.get("id") for p in active_pods()}
        except Exception as e:  # noqa: BLE001 - transient API/network trouble: keep watching
            print(f"watchdog: list failed ({type(e).__name__}); retrying", flush=True)
            continue
        if not listed:
            print("watchdog: pod gone; exiting", flush=True)
            return
        reason = None
        try:
            parent_gone = parent_pid and (not _parent_alive(parent_pid) or
                (parent_identity and _process_identity(parent_pid) != parent_identity))
        except (RuntimeError, subprocess.TimeoutExpired):
            parent_gone = False  # A failed process query must not disable the deadline.
        if parent_gone:
            reason = f"parent {parent_pid} is gone"
        elif time.time() - started > max_lifetime_s:
            reason = f"lifetime cap {max_lifetime_s}s reached"
        if reason:
            print(f"watchdog: {reason} -> terminating {pod_id}", flush=True)
            try:
                teardown(pod_id)
            except Exception as exc:
                print(f"watchdog: teardown failed ({type(exc).__name__}); retrying", flush=True)
            else:
                return


# ======================================================================================
# `uv run runpod` — the CLI half: rent a box that holds this repo at this commit.
# ======================================================================================
#
# Everything above is the mechanism (rent, serve, tear down). What follows is the one
# command a person types to get a GPU: `up` provisions through `provision_runpod` like
# every other launcher and hands it a start script that clones this repository at the
# exact commit you are on, so `ssh <name> uv run ...` runs code that is already on origin.
# `scripts/infra/runpod.py` is the thin mirror of this, per the CLAUDE.md naming rule.

WORKDIR = "/root/work"


# --------------------------------------------------------------------------------------
# what gets cloned
# --------------------------------------------------------------------------------------

def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def _clone_url() -> str:
    """The origin URL in a form a credential-less pod can clone."""
    url = _git("remote", "get-url", "origin")
    # SSH remotes (git@github.com:org/repo.git) need a key the pod does not have; the
    # HTTPS form of a public repo needs nothing at all.
    m = re.match(r"^git@([^:]+):(.+)$", url)
    return f"https://{m.group(1)}/{m.group(2)}" if m else url


def _commit_to_run(branch: str | None) -> tuple[str, str]:
    """The (branch, sha) the pod will check out — or an explanation of why it cannot.

    Three refusals, all of them the same mistake in different clothes: running code on a
    paid box that nobody else can read back.

    * uncommitted changes to tracked files — the pod would silently run the last commit,
      and the run's `git_sha` would name code that is not what you were looking at;
    * a branch that is not on origin at all;
    * a HEAD that origin has never seen.

    None of these is fixed here. `git push` is a decision about what other people will
    fetch, and a tool that pushes for you makes it silently.
    """
    branch = branch or _git("rev-parse", "--abbrev-ref", "HEAD")
    sha = _git("rev-parse", branch)

    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"]).returncode != 0
    assert not dirty, (
        "tracked files have uncommitted changes: the pod would clone HEAD and run code "
        "that is not what you are looking at. Commit (or stash) first.\n"
        "  (untracked files are ignored — they are not in the clone either way)")

    # Read-only: this asks origin what it has, it does not change anything here or there.
    remote = subprocess.run(["git", "fetch", "--quiet", "origin", branch],
                            capture_output=True, text=True)
    assert remote.returncode == 0, (
        f"origin has no branch {branch!r} ({remote.stderr.strip()}).\n"
        f"  Push it first:  git push -u origin {branch}")
    on_origin = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "FETCH_HEAD"]).returncode == 0
    assert on_origin, (
        f"{sha[:8]} is not on origin/{branch} — the pod clones from origin and would run "
        "an older commit.\n"
        f"  Push it first:  git push origin {branch}")
    return branch, sha


# --------------------------------------------------------------------------------------
# the pod
# --------------------------------------------------------------------------------------

def _pinned_vllm() -> str:
    """The vLLM spec this repo serves on, read from its lock: ONE pin.

    A pod that installs whatever PyPI serves that morning is a pod whose serving
    behaviour is not the behaviour the runs on record were made with — parser names, the
    runtime LoRA endpoint and chat-template handling all move between vLLM versions.
    """
    return f"vllm=={locked_serving_packages()['vllm']}"


def _vllm_env_install(venv: str) -> str:
    """Shell lines that build the pod's vLLM venv from the repo's lock, package for package.

    An eval pod has no copy of this repo, so the lock travels IN the boot script: every
    serving package the root `uv.lock` names (`locked_serving_packages`), as
    `name==version`, written to a file on the pod and installed with `--no-deps` — nothing
    is resolved there, so PyPI publishing a newer release of anything cannot change what a
    pod serves on. Until 2026-11-16 this was `uv pip install vllm==<pin> ... transformers`,
    which pinned one package and let ~190 float: transformers 5.23.0 (2026-11-13) made vLLM
    0.26 exit at start-up on Qwen3.6 (docs/GOTCHAS.md).

    Versions and not the lock file itself, because the script is one `bash -lc` argument
    and Linux caps a single argument at 128 KiB; the lock is far past that, the versions ~5 KB.
    Python 3.12, not the image's 3.10: a flashinfer constraint (`bootstrap_script`).

    `--no-config`, from /workspace: on a pod that also clones this repo the boot is INSIDE the clone by now,
    and uv would apply the repo's own `[tool.uv] constraint-dependencies` (the training
    env's CUDA compiler pins) to the serving env — "you require nvidia-nvvm==13.5.37 and
    nvidia-nvvm>=13.0,<13.1 ... unsatisfiable". `--clear`: RunPod restarts a container
    whose start script exited, WITH its disk, and `uv venv` refuses an existing venv, so
    without it one failed boot became an endless restart loop (both 2026-11-16, three
    `--clone-repo` pods, 43 restarts in 13 minutes; docs/GOTCHAS.md).
    """
    pins = "\n".join(f"{name}=={version}" for name, version in sorted(locked_serving_packages().items()))
    return f"""uv venv {venv} --python 3.12 --clear
cat > /workspace/vllm_env.lock.txt <<'VLLM_ENV_LOCK'
{pins}
VLLM_ENV_LOCK
(cd /workspace && uv pip install --no-config --python {venv}/bin/python -q --no-deps -r /workspace/vllm_env.lock.txt)"""


# causal-conv1d is the lock's `train` extra: an sdist (no wheel for its torch/CUDA;
# docs/GOTCHAS.md 2026-09-21) compiled on a TRAIN pod against the venv's own torch and the
# pip CUDA layout's nvcc. Two syncs: the first is the plain sync every clone gets (so torch
# and nvcc exist to build against), then the toolchain facts are exported — CUDA_HOME, nvcc
# on PATH, and an unversioned libcudart.so the linker wants and the pip layout does not
# ship — and the second sync adds the extra, which builds the kernel. The package, its
# version and its path-free build variables (pyproject.toml `extra-build-variables`) are
# the lock's; this is only where the pod's CUDA lives. A pod that clones the repo to DRIVE
# an eval on the box stops after the first sync: nothing outside src/train imports the
# kernel, and a bare `uv sync` that tried to build it died on the missing nvcc and
# crash-looped the container (2026-09-28, docs/GOTCHAS.md).
KERNEL_BUILD = """uv sync
CU={workdir}/.venv/lib/python3.12/site-packages/nvidia/cu13
mkdir -p /root/cudalib && ln -sf $CU/lib/libcudart.so.13 /root/cudalib/libcudart.so
export CUDA_HOME=$CU PATH=$CU/bin:$PATH LIBRARY_PATH=/root/cudalib:$CU/lib
echo BUILDING_CAUSAL_CONV1D
uv sync --extra train"""


def needs_train_kernel(model: str) -> bool:
    """Whether a train pod for `model` must build the lock's `train` extra (KERNEL_BUILD).

    The models whose TRAINING needs that kernel are the ones with gated-delta layers, which
    their profile states (`train.gated_delta`: Qwen3.5-4B, Qwen3.6-27B, Qwen3.8-27B; until
    2026-12-30 this was the family NAME "Qwen3.6", which missed the other two). Every other
    model's train pod stops after the plain sync, which saves the ~8-minute CUDA build and does
    not make its boot depend on that build succeeding against whatever torch the lock holds.
    A model with no profile keeps the build, as before 2026-12-21.
    """
    from src.model_profile import find_profile

    profile = find_profile(str(model))
    return profile is None or profile.gated_delta


def _bootstrap(clone: tuple[str, str, str] | None,
               weights: tuple[list[str], str | None] | None = None, build_kernels: bool = False,
               weight_revisions: dict[str, str] | None = None, then: str = "") -> str:
    """Pod startup script: sshd and a log server first, then uv, then the slow halves.

    Order is the lesson from every other bootstrap in this repo (see
    `src.infra.runpod.bootstrap_script`): SSH comes up BEFORE anything slow, so a stall is
    diagnosable (`boot_log`, over SSH) instead of being a pod that bills in silence. `sleep infinity` at the end keeps the container alive for the work
    you will drive over SSH.

    Two slow halves, at least one of them, and which ones ran IS the pod's shape:

    * `clone` (url, branch, sha) — this repo at that exact commit, `uv sync`. What a
      TRAIN pod is (`build_kernels`: the sync also builds the `train` extra's CUDA
      kernel, KERNEL_BUILD), and what an eval pod adds under `--clone-repo` so the eval
      itself can run on the box (the driver needs the code, not the kernel; serving
      needs neither).
    * `weights` (repos, hf_token) — the EVAL pod: a vLLM venv and every named repo
      pre-pulled, so `uv run evals --server` finds a host ready to serve on. Which repo
      is a base and which an adapter does not matter here; `hf download` is the same
      call, and the ladder's bases and adapters are all wanted before the first arm
      starts rather than one at a time on the driver's clock. It does NOT
      start a server: run_eval owns serving (it pins the mode into the template, swaps
      LoRA between arms, and stops what it started), and a pod that served on its own
      would be a second, unverifiable place that decides how a model is served.

    Both together is the pod that can be driven either way — from here over SSH, or on
    the box itself — and it pays for both stacks to have the choice.

    `then` is a command the pod runs ITSELF once READY, in the clone (`up --run`), for a
    driver that cannot reach it over SSH: its output goes to /workspace/train.log (read
    over SSH like the boot log, `run_log`), its exit code is echoed as `RUN_EXIT <code>`, and on 0 the
    pod deletes itself (`_DELETE_SELF`) after a grace minute for the driver to read the log.
    A failure leaves it up for diagnosis, under the same deadline as every pod.
    """
    blocks, ready = [], []
    if clone:
        url, branch, sha = clone
        # init + fetch into the workdir, never `git clone` INTO it: the dir can already exist
        # (`--push_env` writes .env there while the boot is still installing uv, and a
        # container RunPod restarted after a failed boot keeps its disk), and a clone into a
        # non-empty dir fails in seconds, so every restart died before sshd came up and the
        # pod was a RUNNING card with no IP and a 404 boot log (2026-09-28, docs/GOTCHAS.md).
        blocks.append(f"""echo CLONING
mkdir -p {WORKDIR} && cd {WORKDIR}
if [ ! -d .git ]; then git init -q && git remote add origin {url}; fi
git fetch -q origin {branch}
# Detached at the exact SHA, never at the branch tip: the branch can move while the pod
# boots, and a run whose code silently differs from the commit you asked for is the
# failure this whole path exists to remove.
git checkout -q --detach {sha}
""" + (KERNEL_BUILD.format(workdir=WORKDIR) if build_kernels else "uv sync"))
        ready.append(sha)
    if weights:
        repos, hf_token = weights
        assert repos, "an eval pod with no weights to pull has nothing to serve"
        # Credentials never pass through `set -x`: anything xtrace echoes lands in boot.log,
        # which every reader of the pod sees (and which was served publicly until 2026-12-09).
        token_block = (f"set +x\nexport HF_TOKEN={hf_token}\nset -x" if hf_token
                       else "echo 'no HF token: public repos only'")
        downloads = "\n".join(
            f"{POD_VENV}/bin/hf download {shlex.quote(repo)}"
            + (f" --revision {shlex.quote(weight_revisions[repo])}" if weight_revisions else "")
            + " >/dev/null" for repo in repos)
        blocks.append(f"""echo INSTALLING_VLLM
{_vllm_env_install(POD_VENV)}
{token_block}
echo PULLING_WEIGHTS
{downloads}""")
        ready.append(f"vllm venv at {POD_VENV}")
    assert blocks, (
        "a pod with neither the code nor the weights on it is a card billing for "
        "nothing: _bootstrap needs `clone` or `weights`")
    fetch = "\n".join([*blocks, f"echo READY {' + '.join(ready)}"])
    if then:
        assert clone, "a command run on the pod needs the clone to run in"
        # Never under `set -e`: a failing run must not end the start script, or RunPod
        # restarts the container and the run starts again from the top.
        fetch += f"""
set +e
echo RUN_START
(cd {WORKDIR} && {then}) > /workspace/train.log 2>&1
code=$?
echo "RUN_EXIT $code"
set -e
if [ "$code" = 0 ]; then (sleep 600; {_DELETE_SELF}) >/dev/null 2>&1 </dev/null & fi"""
    return f"""mkdir -p /workspace
exec > >(tee -a /workspace/boot.log) 2>&1
set -euxo pipefail
mkdir -p ~/.ssh && [ -n "${{PUBLIC_KEY:-}}" ] && echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys 2>/dev/null || true
(apt-get update -qq && apt-get install -y -qq openssh-server git >/dev/null 2>&1; \
 mkdir -p /run/sshd && ssh-keygen -A >/dev/null 2>&1; /usr/sbin/sshd -D &) || echo "sshd unavailable"
# The HF cache belongs on the container disk, not the (unmounted) volume: a 55GB base
# model into / fills the root filesystem and the run dies somewhere unrelated. Also
# written to the shell profile: this script's exports die with this script, and a boot
# that pre-pulled weights into /workspace/hf only to have a later `ssh` session download
# them again into ~/.cache has paid the slowest bill on the pod twice.
export HF_HOME=/workspace/hf
echo 'export HF_HOME=/workspace/hf' >> /root/.bashrc
echo 'export HF_HOME=/workspace/hf' > /etc/profile.d/hf_home.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
curl -LsSf https://astral.sh/uv/install.sh | sh
# Into /usr/local/bin, not just ~/.local/bin: a non-interactive `ssh <pod> uv run ...`
# sources no profile, so a uv that lives only on the login PATH is a uv that command
# cannot find.
install -m 0755 ~/.local/bin/uv /usr/local/bin/uv
install -m 0755 ~/.local/bin/uvx /usr/local/bin/uvx 2>/dev/null || true
{fetch}
sleep infinity
"""


def _check_bash(script: str) -> None:
    """Refuse to rent a pod on a script bash cannot parse.

    The same guard as `runpod.validate_bootstrap`, minus its vLLM-specific assertions: a
    syntax error here is a container that boots, fails on line 2 and then bills at GPU
    rates doing nothing until somebody looks.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        result = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    assert result.returncode == 0, f"pod bootstrap is not valid bash:\n{result.stderr}"


# How long a new pod may take to publish its public IP and SSH port. 600s, not the 420s it was until
# 2026-10-05: two of four H200 training pods that day had a machine but no address at 420s and were released
# (a host that has not cached the image is still pulling it); the same host answered in ~2 min on the retry.
SSH_ENDPOINT_TIMEOUT_S = 600


def _ssh_endpoint(pod_id: str, timeout_s: int = SSH_ENDPOINT_TIMEOUT_S) -> tuple[str, int]:
    """Poll until RunPod publishes the pod's public IP and its mapped port 22."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        endpoint = ssh_endpoint(call("GET", f"/pods/{pod_id}"))
        if endpoint is not None:
            return endpoint
        time.sleep(10)
    raise SystemExit(
        f"pod {pod_id} published no SSH endpoint within {timeout_s}s — it is still "
        f"BILLING.\n  uv run runpod down --pod {pod_id}")


def _wait_for_ssh(host: str, timeout_s: int = 300, identity: str = "") -> bool:
    """True once the pod answers SSH. Its sshd starts before the slow work, so this is quick."""
    argv, target = ssh_argv(host, identity)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            # Concurrent Windows SSH children must not share console stdin. The SSH
            # connect timeout alone does not bound a child stuck on inherited handles.
            result = subprocess.run(
                [*argv, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, "true"],
                capture_output=True, stdin=subprocess.DEVNULL,
                timeout=max(.1, min(15, deadline - time.time())),
            )
            if result.returncode == 0:
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(max(0, min(10, deadline - time.time())))
    return False


# --------------------------------------------------------------------------------------
# the CLI
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Pod:
    """A rented pod, as the caller needs to address and tear it down.

    `up` formats this for a human; programmatic callers (`provision_eval_pod`) need the
    id and the address as data, because a teardown that has to scrape them back out of a
    printed string can lose a pod that is already billing.
    """

    id: str
    ip: str
    port: int
    reachable: bool

    @property
    def host(self) -> str:
        """The `root@ip:port` address `evals --server` and `SshExec` both take."""
        return f"root@{self.ip}:{self.port}"


def plan_eval_pod(targets: str | Sequence[str], disk_gb: int = 200,
                  eval: str | None = None, revisions: dict[str, str] | None = None) -> tuple[list[str], tuple, str | None, int, str]:
    """Decide what an INFERENCE pod for these targets must be: weights, card and disk.

    Shared by the CLI and programmatic provisioning so both size a pod by the same rules.
    The card is a MODEL x EVAL fact: `eval` (a registered eval name) picks the base's
    `gpu.inference[<eval>]` entry when its profile lists one, else `default`.

    ONE target is the right thing to pass here TODAY. The list form works and is kept
    deliberately, but it is plumbing for a future in which evals run arms in parallel —
    it buys nothing yet:
      * run_eval iterates its targets sequentially (`for spec in specs:` in
        src/eval/run_eval.py), each arm finishing before the next begins;
      * VllmServer._start passes no --tensor-parallel-size, so one vLLM uses one GPU
        however many the pod has.
    So a mixed-family ladder on one pod only means paying the LARGEST card's rate for
    the arms that needed the smaller one, and holding every base on disk at once. Until
    an eval can actually run two arms at the same time, rent a pod per
    ladder-that-shares-a-base and pass that base's arms to `uv run evals --target`.

    Returns:
        `(targets, weights, profile_gpu, disk_gb, gpu_entry)` — `weights` is the
        `(paths, hf_token)` pair the bootstrap pre-pulls; `gpu_entry` names the profile
        field the card came from (`inference[mask]`, `inference[default]`).
    """
    from src.infra.endpoints.vllm import resolve_target
    from src.model_profile import largest_gpu

    targets = [targets] if isinstance(targets, str) else list(targets)
    specs = [resolve_target(t, revision=revisions[t]) if revisions else resolve_target(t) for t in targets]
    api = [s.hf_path for s in specs if s.api_base]
    assert not api, (
        f"{api} are API endpoints served by somebody else; there is no pod to rent "
        "for them. Point the eval straight at them: uv run evals --target ...")
    # Bases first, then adapters, deduplicated: an arm ladder is usually many adapters
    # over ONE base, and the base is both the big download and the one every arm waits on.
    bases = list(dict.fromkeys(s.base_model for s in specs))
    weights = (bases + [s.hf_path for s in specs if s.adapter],
               os.environ.get("HF_TOKEN") or None)
    # One pod serves the whole ladder, so its card has to fit the biggest thing on it.
    # Families disagreeing is rare enough to be worth SAYING rather than silently
    # resolving: it means half the ladder is running on a card nobody measured it on,
    # which is a fact about the numbers that come back.
    stated = {b: gpu_entry(b, "inference", eval) for b in bases}
    cards = [c for c, _ in stated.values() if c]
    profile_gpu = largest_gpu(cards) if cards else None
    entry = next((e for c, e in stated.values() if c == profile_gpu), "inference")
    if len(set(cards)) > 1:
        print(f"!!! these targets do not agree on an inference card "
              f"({', '.join(f'{b} -> {c}' for b, (c, _) in stated.items())}) — "
              f"renting {profile_gpu}, the largest, so every arm fits")
    # The base is the ~150GB item; the default 200 is exactly one of them plus room.
    return targets, weights, profile_gpu, max(disk_gb, 50 + 150 * len(bases)), entry


def default_keypair() -> tuple[str, str] | None:
    """The (public, private) SSH keypair to authorize on a pod and then log in with.

    `ProvisionSpec.pubkey_path` defaults to `~/.ssh/id_ed25519.pub` and `provision_runpod`
    SKIPS key injection when that file is absent — which rents a pod nobody can log into
    and only says so ten billing minutes later, at the `--server` preflight. Observed
    exactly that on 2026-09-01: this machine's only key is `msm_audit`, so the pod came
    up with no authorized key at all.

    Default names are preferred, then any other keypair present, so a machine that keeps
    one named key works without configuring anything.

    Returns:
        `(pub_path, priv_path)`, or None when no complete keypair exists.
    """
    ssh = Path.home() / ".ssh"
    if not ssh.is_dir():
        return None
    preferred = ["id_ed25519", "id_ecdsa", "id_rsa"]
    others = sorted(p.stem for p in ssh.glob("*.pub") if p.stem not in preferred)
    for stem in preferred + others:
        pub, priv = ssh / f"{stem}.pub", ssh / stem
        if pub.exists() and priv.exists():
            return str(pub), str(priv)
    return None


def provision_eval_pod(targets: str | Sequence[str], *, name: str, gpu: str | None = None,
                       count: int = 1, disk_gb: int = 200, cloud: str = "SECURE",
                       image: str = IMAGE, data_centers: str = "", pubkey_path: str = "",
                       identity: str = "", eval: str | None = None,
                       revisions: dict[str, str] | None = None, terminate_at: str = "",
                       cuda_versions: str = CUDA_VERSIONS,
                       boot_deadline: float | None = None,
                       env: dict[str, str] | None = None,
                       on_provisioned: Callable[[str], None] | None = None) -> Pod:
    """Rent an inference pod holding vLLM + these targets' weights, and return it as data.

    The same pod `up --eval <eval> --target <hf>` leaves behind — same planning, same
    bootstrap, same ports, and it starts no server either (`uv run evals` owns serving).
    The difference is only that this returns a `Pod` a caller can tear down without
    parsing anything. `eval` is the registered eval name the pod will serve, which picks
    the model's card for THAT eval (`plan_eval_pod`); None takes the profile's default.

    BILLING STARTS WELL BEFORE THIS RETURNS. Resolving the SSH endpoint and waiting for
    sshd can take ten minutes or more, and the meter runs throughout — so a caller that
    arms its watchdog on the returned value has an unprotected window exactly as long as
    the slowest part of booting. `on_provisioned` closes it: it is called with the pod id
    the instant the pod exists, before any waiting, and is the right place to register
    teardown (CLAUDE.md "Paid infrastructure": never rely on the orchestrator surviving).

    Args:
        on_provisioned: Called once with the new pod id, immediately after the pod is
            created and before this blocks on the network. Exceptions from it propagate
            — a watchdog that failed to arm must not be ignored — but the pod is already
            billing by then, so the caller's `finally` still owns teardown.
    """
    targets, weights, profile_gpu, disk_gb, _ = plan_eval_pod(targets, disk_gb, eval=eval, revisions=revisions)
    gpu = gpu or profile_gpu or GPU
    print(f">>> {count}x {gpu} ({cloud}, {disk_gb}GB) for {', '.join(targets)}")
    script = _bootstrap(None, weights, weight_revisions=revisions)
    _check_bash(script)
    pod_id = provision_runpod(
        # vLLM brings a torch built for CUDA 13, which dies at `_cuda_init` on an older
        # host driver — same constraint `up --eval` applies.
        ProvisionSpec(gpu=gpu, count=count, disk_gb=disk_gb, cloud=cloud, image=image,
                      cuda=cuda_versions, data_centers=data_centers, terminate_at=terminate_at,
                      **({"pubkey_path": pubkey_path} if pubkey_path else {})),
        name=name,
        start_script=script,
        env=env,
        ports=("22/tcp",),
    )
    print(f">>> pod {pod_id} — BILLING NOW")
    if on_provisioned is not None:
        # Before the two blocking network waits below, not after: those can run for ten
        # minutes and the meter is already running.
        on_provisioned(pod_id)
    if boot_deadline is None:
        ip, port = _ssh_endpoint(pod_id)
        return Pod(id=pod_id, ip=ip, port=port,
                   reachable=_wait_for_ssh(f"root@{ip}:{port}", identity=identity))
    def remaining(default):
        return default if boot_deadline is None else max(1, min(default, int(boot_deadline - time.time())))
    ip, port = _ssh_endpoint(pod_id, timeout_s=remaining(SSH_ENDPOINT_TIMEOUT_S))
    return Pod(id=pod_id, ip=ip, port=port,
               reachable=_wait_for_ssh(f"root@{ip}:{port}", identity=identity, timeout_s=remaining(300)))


def up(name: str, train: str | None = None, eval: str | None = None,
       target: str | Sequence[str] | None = None, model: str | None = None,
       gpu: str | None = None, count: int = 1, clone_repo: bool = False,
       branch: str | None = None, disk_gb: int = 200, cloud: str = "SECURE",
       image: str = IMAGE, data_centers: str = "", push_env: bool = False,
       max_hours: float = 6.0, boot_timeout_s: int = 2400, run: str = "",
       on_provisioned: Callable[[str], None] | None = None) -> str:
    """Rent a pod. Two shapes, one for each half of the pipeline:

        up --name <n> --train configs/train/sft.yaml --model qwen36     training card + this repo
        up --name <n> --eval mask --target <hf_path>                     that eval's inference card + vLLM, no repo
        up --name <n> --eval mask --target <hf_path> --clone-repo        + this repo, to drive on the box

    One target per `--eval` pod: an arm ladder is `uv run evals --target a b c --server
    <this pod>`, which reuses the one server rather than one pod per arm.

    Naming the work picks the card, and the FORM of the name is the difference between
    the two: an arm you are about to train exists only as a config, while a target you
    are about to evaluate exists on the Hub — and the inference card is a MODEL x EVAL
    fact, so the eval's name is what picks it. Neither shape serves anything by itself —
    `uv run evals --server <host>` owns serving, on the pod `--eval` leaves ready.

    Args:
        name: Pod name AND the `~/.ssh/config` host it is reachable at. The RunPod
            account is shared, so prefix it with who you are.
        train: The RECIPE you are about to train with (`configs/train/sft.yaml`) — the
            same file you pass to the trainer. A recipe names no model, so `--model` says
            which one and picks the GPU from its profile (`configs/models/<key>.yaml`,
            `gpu.train`), and the box matches the run without anyone retyping a catalogue
            id. Implies the clone: there is nothing to train without the code.
        model: The profile key (or HF id) of the model `--train` will fine-tune — the same
            `model=` you will give `uv run train`. Required with `--train` unless the
            config itself still carries `model:` (an archived per-arm config).
        eval: The registered NAME of the eval you are about to run (`mask`, `odcv`;
            the same `--name` you will give `uv run evals`), validated against the
            registry. Picks the INFERENCE card from the target's profile
            (`gpu.inference[<eval>]`, else `gpu.inference.default`) — a different and
            usually cheaper card than training's (serving holds weights and KV; training
            also holds optimizer state, activations and the fp32-logits CE path), and a
            per-eval one because MASK on Qwen3.6-27B runs 3.5x faster on an H200 than an
            H100 while ODCV is unmeasured there. Requires `--target`.
        target: The HF target you are about to EVALUATE — an adapter or a full model (the
            same `--target` you will give `uv run evals`). The pod installs vLLM at the
            version pyproject pins and pre-pulls the weights so the slow half overlaps
            the boot. It starts NO server: run_eval infers the mode from the artifact,
            pins it into the template, swaps LoRA between arms and stops what it started,
            and a pod that served on its own would be a second place deciding all of that
            with nothing able to verify it from outside. A list (`--target "['a','b']"`,
            docs/GOTCHAS.md 2026-09-04) is accepted and sizes the pod for all of them,
            but PASS ONE for now: nothing runs arms in parallel yet, so a ladder on one
            pod only pays the largest card's rate for the arms that did not need it. See
            the note in the body.
        clone_repo: Put this repo on an `--eval` pod too, at the commit you are on, so the
            EVAL can run on the box (`ssh <pod>`, then `uv run evals --target <hf>`) rather
            than from here over a tunnel — worth it for a ladder long enough that a
            driver's SSH connection surviving it is a real question. It pays for both
            stacks (`uv sync` and the vLLM venv), because a pod with both can be driven
            either way. Implied by `--train`, which has nothing to run without it.
        gpu: RunPod catalogue id, overriding the profile. Needed for a family with no
            profile, or to deviate deliberately: the profile records what the family was
            MEASURED to need (Qwen3.6-27B trains on H200 because an H100 80GB OOMs 7.36
            GiB short on a 1x8k step).
        count: GPUs on the pod — a decision about the RUN, not about the model, which is
            why no profile states one. `torchrun --nproc_per_node=<count>` is what uses
            them, and the command `up` prints already carries this number.
        branch: Branch to clone. Defaults to the one you are on.
        disk_gb: Container disk, as a FLOOR. A 27B base model plus its HF cache is
            ~150GB, so an eval pod raises this to `50 + 150 x <distinct bases>` when a
            ladder needs more — a boot that dies at 90% of the second base has billed
            for the whole download and delivered nothing.
        cloud: SECURE or COMMUNITY.
        image: Container image.
        data_centers: Comma-separated RunPod data-centre ids to place in (`EU-SE-1,EU-NL-1`;
            `GET /catalog/datacenters` lists them); "" is anywhere. Reach for it to dodge a
            host with a crawling network (docs/GOTCHAS.md, 2026-09-09).
        max_hours: Positive lifetime cap (default 6), enforced twice: the pod deletes itself
            at the deadline (`self_destruct_prefix`, needs nothing of ours to stay up), and
            a detached LOCAL watchdog backs that up while this machine stays awake.
        boot_timeout_s: How long a `--train` pod may take to echo `READY <sha>` before
            `up` refuses to hand it back (default 40 min; a normal boot is ~10).
        push_env: Write HF_TOKEN and HF_ORG — plus WANDB_API_KEY / WANDB_PROJECT /
            WANDB_ENTITY when your .env sets them — to the pod's .env, so a run ON the
            pod can push its adapter and report to W&B. Nothing else crosses. Off by
            default: it is a deliberate act to put a credential on a rented machine.
            With `--run` they cross as the pod's environment instead (no SSH to write a
            .env with), where the RunPod account can read them.
        run: A command the TRAIN pod runs itself once its boot is READY (`uv run train
            --config ... seed=0`), for a driver with no SSH to the pod (a cloud session
            whose network carries HTTPS only). Its log is /workspace/train.log on the pod
            (`run_log`, over SSH), it ends with `RUN_EXIT <code>`,
            and on 0 the pod deletes itself ten minutes later; `runpod down` is still the
            teardown of record.

    Returns:
        The pod id, the host name to ssh to, and the commands to run and to tear down.
    """
    if not math.isfinite(max_hours) or max_hours <= 0:
        raise ValueError("max_hours must be finite and positive")
    assert bool(train) != bool(eval), (
        "a pod is for training or for evaluating, not both and not neither: give "
        "--train <config> or --eval <eval> --target <hf_path>")
    assert not run or train, "--run starts a command on a TRAIN pod after its boot"

    clone, weights, targets = None, None, []
    if train:
        from omegaconf import OmegaConf

        # Naming the arm you will train asks for the code to train it, at the commit you
        # are looking at — the checks in _commit_to_run are why that is worth insisting on.
        branch, sha = _commit_to_run(branch)
        clone = (_clone_url(), branch, sha)
        # A recipe names no model; the launch does. An archived per-arm config still
        # carries `model:` and is accepted as-is.
        model = model or OmegaConf.load(train).get("model")
        assert model, (
            f"{train} is a recipe and names no model: pass --model <key> "
            "(configs/models/<key>.yaml, e.g. --model qwen36) — the same `model=` you "
            "will give `uv run train` on the box.")
        profile_gpu, entry = gpu_for(str(model), "train"), "train"
    else:
        from src.eval import EVALS

        # The old shape was `--eval <hf_path>`; an HF id is the one thing that has a
        # slash in it, so that mistake is caught here rather than as "no such eval".
        assert not ("/" in str(eval) and not target), (
            f"--eval {eval} looks like an HF path. `--eval` is now the eval NAME, which "
            "picks the inference card from the model's profile, and the target moved "
            f"to --target: uv run runpod up --name {name} --eval <eval> --target {eval}")
        assert eval in EVALS, (
            f"no eval named {eval!r}; registered: {', '.join(sorted(EVALS))} "
            "(src/eval/__init__.py)")
        assert target, (
            f"--eval {eval} names the eval; --target <hf_path> names what it measures "
            f"(an adapter or a full model, the same --target `uv run evals` takes): "
            f"uv run runpod up --name {name} --eval {eval} --target <hf_path>")
        targets, weights, profile_gpu, disk_gb, entry = plan_eval_pod(
            target, disk_gb, eval=eval)
        if clone_repo:
            branch, sha = _commit_to_run(branch)
            clone = (_clone_url(), branch, sha)
    gpu = gpu or profile_gpu or GPU
    print(f">>> {count}x {gpu} ({cloud}, {disk_gb}GB) — " + (
        f"from ModelProfile.gpu.{entry}" if gpu == profile_gpu
        else "asked for" if gpu != GPU else "no profile states a card, so the default"))
    if weights:
        print(f">>> vLLM + weights for {len(targets)} target(s): {', '.join(targets)}")
    print(f">>> cloning {clone[0]} @ {clone[1]} {clone[2][:8]}" if clone
          else ">>> no repo: the driver runs where you are")

    script = _bootstrap(clone, weights, build_kernels=bool(train) and needs_train_kernel(model), then=run)
    _check_bash(script)
    deadline = time.time() + max_hours * 3600
    pod_env = {"LASR_POD_OWNER": POD_OWNER, "LASR_POD_DEADLINE": str(deadline)}
    if run and push_env:
        pod_env |= headless_env()
    pod_id = provision_runpod(
        # BOTH shapes need a CUDA 13 host. The vLLM venv brings a torch built for CUDA 13,
        # and since 2026-09 so does the repo's own lock (torch 2.11.0+cu130): on a driver
        # older than 580 `torch.cuda.is_available()` is False and a training run grinds on
        # CPU after a clean-looking boot (pod n41qb3lmav2cjz, driver 570 / CUDA 12.8,
        # 2026-09-05 — docs/GOTCHAS.md). Until then training pods ran unconstrained.
        ProvisionSpec(gpu=gpu, count=count, disk_gb=disk_gb, cloud=cloud, image=image,
                      cuda=CUDA_VERSIONS, data_centers=data_centers,
                      terminate_at=datetime.fromtimestamp(deadline, timezone.utc).isoformat()),
        name=name,
        start_script=script,
        env=pod_env,
        ports=("22/tcp",),
    )
    print(f">>> pod {pod_id} — BILLING NOW")
    log = Path("output/runpod") / f"{pod_id}-deadline-watchdog.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        guard = start_watchdog(pod_id, max(1, math.ceil(deadline - time.time())), log, parent_pid=0)
    except BaseException:
        teardown(pod_id)
        raise
    try:
        if on_provisioned is not None:
            on_provisioned(pod_id)
        if run:
            # Nothing here will ever SSH to it: the pod runs `run` itself.
            ip, port, host, reachable = "", 0, "(no ssh: --run)", False
        else:
            ip, port = _ssh_endpoint(pod_id)
            host = f"root@{ip}:{port}"
            reachable = _wait_for_ssh(host)

        if push_env and not run:
            if not reachable:
                raise RuntimeError("SSH unavailable: cannot transfer requested HF credentials")
            from src.infra.endpoints.vllm import POD_WORKDIR, SshExec

            # Eval serving and a cloned training/driver repo use distinct workdirs.
            homes = [WORKDIR] if train else [POD_WORKDIR] + ([WORKDIR] if clone else [])
            for workdir in homes:
                SshExec(host, port=8000, workdir=workdir).push_hf_env(Path(".env"))
    except BaseException:
        teardown(pod_id)
        guard.terminate()
        raise

    # A training pod is handed back only once it can train. `uv run train` launched before
    # the boot's own `uv sync --extra train` finishes runs against an env without the
    # kernel (an inexact sync adds nothing), and the trainer refuses to pack -- or, before
    # the extra existed, started a SECOND sync without the boot's CUDA_HOME and died on a
    # missing nvcc (2026-09-28: two of three da arms lost ~20 min of H200 this way). The
    # boot echoes `READY <sha>` only after the clone, sync and build.
    if train:
        print(f">>> waiting for the boot to finish (READY {sha[:8]}) — {log_hint(ip, port)}",
              flush=True)
        if not wait_bootstrapped(pod_id, timeout_s=boot_timeout_s, marker=f"READY {sha}"):
            # Diagnose, never tear down: a slow boot is information (a stuck build, a full
            # disk, a bad image), and the pod is the only place it can be read.
            raise RuntimeError(
                f"pod {pod_id} did not reach `READY {sha[:8]}` within {boot_timeout_s}s, so "
                f"nothing should be launched on it yet. It is left UP (billing, under the "
                f"{max_hours}h watchdog) for diagnosis:\n{boot_diagnosis(pod_id)}\n"
                f"Once understood: wait for READY and launch, or `uv run runpod down --pod "
                f"{pod_id}`.")

    # An ADDRESS, not an alias: `--server` and SshExec take either, and naming a host is
    # the reader's business — this writes to no ssh config.
    if run:
        return "\n".join([
            f"pod:       {pod_id}",
            f"boot log:  {log_hint(ip, port)}",
            f"run log:   {log_hint(ip, port, '/workspace/train.log')}",
            f"running:   {run}",
            "",
            "The pod runs that itself; it ends `RUN_EXIT <code>` in the boot log and deletes",
            "itself ten minutes after a 0. A failure stays up for diagnosis until the "
            f"{max_hours}h cap.",
            "Teardown of record either way:",
            f"  uv run runpod down --pod {pod_id}",
        ])
    launch = f"--config {train} model={model} data_repo=<org>/<mix> seed=0 [wandb=true]"
    train_cmd = (f"uv run train {launch}" if count == 1 else
                 f"uv run torchrun --nproc_per_node={count} "
                 f"scripts/train/train_lora.py {launch}")
    next_step = ([
        f"The boot has finished (READY {sha[:8]}): the pod is ready to train. Launch",
        "(fill in the mixture repo and the thinking declaration; add",
        "`wandb=true` to report to W&B; wrap in nohup for a long run —",
        "CLAUDE.md gotcha 6):",
        f"  ssh -p {port} root@{ip} 'cd {WORKDIR} && {train_cmd}'",
    ] if train else [
        "The boot log says READY when vLLM and the weights are in (~20-30 min). Then,",
        "from a machine with docker if the eval needs it:",
        f"  uv run evals --name {eval} --target {' '.join(targets)} --server {host}",
    ] + ([
        "",
        "or drive it on the box itself, which is what the clone is for (scp your .env",
        "first, or pass --push_env above for HF_TOKEN + HF_ORG + the W&B trio only):",
        f"  ssh -p {port} root@{ip} 'cd {WORKDIR} && uv run evals --name {eval} "
        f"--target {' '.join(targets)}'",
    ] if clone else []))
    return "\n".join([
        f"pod:       {pod_id}",
        f"host:      {host}",
        f"boot log:  {log_hint(ip, port)}",
        "ssh:       " + ("ready" if reachable else "not answering yet — retry the boot log command"),
        "",
        *next_step,
        "",
        f"Want to type a name instead? Add a Host entry for {ip}:{port} to your own",
        "~/.ssh/config (or ask Claude to) — nothing here will write it for you.",
        "",
        f"Lifetime cap: {max_hours}h — the pod deletes itself then; a local watchdog backs it up.",
        "For automatic eval cleanup add --terminate-pod to uv run evals.",
        "To terminate earlier:",
        f"  uv run runpod down --pod {pod_id}",
    ])


def status(pod: str) -> str:
    """Report the pod's state and the tail of its boot log (over SSH)."""
    info = call("GET", f"/pods/{pod}")
    gpu = info.get("gpu") or {}
    lines = [f"status:  {info.get('status')}  ({info.get('name')})",
             f"gpu:     {gpu.get('count')}x {gpu.get('id')}  ${info.get('cost')}/hr",
             f"created: {info.get('createdAt')}"]
    log = boot_log(pod)
    if log:
        lines += ["--- boot.log tail ---", "\n".join(log.strip().splitlines()[-5:])]
    else:
        lines.append("boot log not reachable over SSH yet")
    return "\n".join(lines)


def pods() -> str:
    """Every pod on the SHARED account, so nothing is left billing unnoticed."""
    rows = active_pods()
    if not rows:
        return "no active pods"
    return "\n".join(
        f"{p.get('id')}  {(p.get('gpu') or {}).get('count')}x  ${p.get('cost')}/hr  "
        f"{p.get('status')}  {p.get('name')}  (since {p.get('createdAt')})"
        for p in rows)


def down(pod: str) -> str:
    """Terminate the pod, verified against the API, and report what is still running."""
    teardown(pod)
    return f"{pod}: terminated"


# --- jobs on a running pod: the exec endpoint, never a hand-written ssh line -----------------
# `POST /pods/{id}/exec` runs an argv with no shell and waits at most 25 s, so a long job is
# started detached and tracked by its PID FILE, never found again by searching process lists
# (a pattern search matched its own shell's command line on 2026-09-29 and 2026-12-29). Each
# job owns `JOBS_DIR/<name>/`: `cmd`, `pid`, `log` (stdout+stderr) and, once it ends,
# `exit_code`. One name, one live job: a launch refuses a name whose pid is alive.

JOBS_DIR = "/workspace/jobs"
EXEC_TIMEOUT_S = 20          # per call; the endpoint's cap is 25
_JOB_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ExecUnknown(RuntimeError):
    """The exec call may or may not have run its command (502/504): read state before retrying."""


def exec_pod(pod_id: str, argv: Sequence[str], *, idempotent: bool, cwd: str | None = None,
             env: dict[str, str] | None = None, timeout_s: int = EXEC_TIMEOUT_S,
             attempts: int = 6) -> dict:
    """Run `argv` in the pod's container through the exec endpoint and return its result.

    Retries what the API says did not start the command: 429 and 503 (after `Retry-After`) and
    409 "container is starting". A 502/504 can mean the command ran, so it is retried only for an
    `idempotent` call; otherwise it raises `ExecUnknown` and the caller reads state first.

    Returns:
        The endpoint's result: `stdout`, `stderr`, `exitCode` (None when `timedOut`),
        `timedOut`, `truncated`, `durationMs`.
    """
    body: dict[str, Any] = {"command": list(argv), "timeoutSeconds": int(timeout_s)}
    if cwd:
        body["cwd"] = cwd
    if env:
        body["env"] = dict(env)
    headers = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}
    for attempt in range(attempts):
        resp = requests.post(f"{REST}/pods/{pod_id}/exec", headers=headers, json=body,
                             timeout=timeout_s + 40)
        code = resp.status_code
        if resp.ok:
            return resp.json()
        not_started = code in (429, 503) or (code == 409 and "starting" in _problem(resp))
        unknown = code in (502, 504)
        if attempt + 1 < attempts and (not_started or (unknown and idempotent)):
            wait = _retry_after(resp) or min(30, 2 ** attempt)
            print(f"RunPod exec {code} on {pod_id}; retrying in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if unknown and not idempotent:
            raise ExecUnknown(f"{code} from exec on {pod_id}: {_problem(resp)} -- the command "
                              "may have run; read the job state before retrying")
        raise requests.HTTPError(f"{code} from exec on {pod_id}: {_problem(resp)}", response=resp)
    raise AssertionError("unreachable")


def _job_dir(name: str) -> str:
    if not _JOB_NAME.match(name):
        raise ValueError(f"job name must match {_JOB_NAME.pattern}: {name!r}")
    return f"{JOBS_DIR}/{name}"


def launch_script(name: str, cmd: str, cwd: str) -> str:
    """The `sh -c` body that starts `cmd` detached as job `name` (pure, so it is unit-tested).

    Exits 3 printing `RUNNING <pid>` when the name's recorded pid is alive; else clears the job
    dir, starts `sh -c cmd` under setsid+nohup with stdin from /dev/null and all output in
    `log`, records the wrapper's pid, and the wrapper writes `exit_code` when `cmd` ends.
    """
    d = shlex.quote(_job_dir(name))
    q = shlex.quote(cmd)
    return "\n".join([
        f"d={d}",
        'if [ -f "$d/pid" ] && kill -0 "-$(cat "$d/pid")" 2>/dev/null; then',
        '  echo "RUNNING $(cat "$d/pid")"; exit 3; fi',
        'rm -rf "$d" && mkdir -p "$d" || exit 4',
        f'printf "%s\\n" {q} > "$d/cmd"',
        f"cd {shlex.quote(cwd)} || exit 5",
        "setsid nohup sh -c 'sh -c \"$1\"; echo $? > \"$2/exit_code\"' job "
        f'{q} "$d" > "$d/log" 2>&1 < /dev/null &',
        'echo $! > "$d/pid"',
        'echo "STARTED $!"',
    ])


def state_script(name: str, lines: int) -> str:
    """The `sh -c` body that prints a job's state line then its log tail (pure, unit-tested)."""
    d = shlex.quote(_job_dir(name))
    return "\n".join([
        f"d={d}",
        'if [ ! -f "$d/pid" ]; then echo "STATE none"; exit 0; fi',
        'p=$(cat "$d/pid")',
        # The wrapper is a session leader (setsid), so its pid is the job's process group: the
        # job is alive while ANY process in that group is, even if the wrapper was killed.
        'if kill -0 "-$p" 2>/dev/null; then echo "STATE running $p";',
        'elif [ -f "$d/exit_code" ]; then echo "STATE exited $(cat "$d/exit_code") $p";',
        'else echo "STATE dead $p"; fi',
        f'tail -n {int(lines)} "$d/log" 2>/dev/null',
    ])


def job_state(pod_id: str, name: str, lines: int = 20) -> dict:
    """A job's state from its pid file: none | running | exited (with code) | dead, + log tail.

    `running` means some process in the job's process group is alive; `dead` means none is and
    no exit code was written (the wrapper was killed: a container restart, an OOM kill, `stop`).
    """
    out = exec_pod(pod_id, ["sh", "-c", state_script(name, lines)], idempotent=True)
    if out["exitCode"] != 0:
        raise RuntimeError(f"job state read failed on {pod_id}: {out['stderr'][-500:]}")
    first, _, tail = out["stdout"].partition("\n")
    parts = first.split()
    assert parts and parts[0] == "STATE", f"unexpected state output: {first!r}"
    state = {"state": parts[1], "log_tail": tail}
    if parts[1] == "exited":
        state["exit_code"], state["pid"] = int(parts[2]), int(parts[3])
    elif parts[1] in ("running", "dead"):
        state["pid"] = int(parts[2])
    return state


def _local_env(names: Sequence[str]) -> dict[str, str]:
    """Values for `names` from this checkout's .env, else the environment; a missing one is fatal."""
    from dotenv import dotenv_values

    values = {k: v for k, v in dotenv_values(".env").items() if v}
    out = {}
    for n in names:
        v = os.environ.get(n) or values.get(n)
        if not v:
            raise SystemExit(f"--env {n}: not set in .env or the environment")
        out[n] = v
    return out


def launch(pod: str, name: str, cmd: str, env: str = "", cwd: str = "/root/work") -> str:
    """Start `cmd` on the pod as a detached job named `name`, then confirm it by its pid.

    `uv run runpod launch --pod <id> --name dict-plain --cmd "uv run evals --name dictator
    --target <hf>" [--env OPENROUTER_API_KEY]`. `cmd` runs under `sh -c` in `cwd` (default the
    `--clone-repo` checkout). `--env` names (comma-separated) are read from the local .env and
    handed to the job's process only, in the exec request body: they reach RunPod's API, never
    a command line or a file on the pod. Refuses a name that already has a live job.
    """
    names = [n for n in str(env).split(",") if n] if env else []
    try:
        out = exec_pod(pod, ["sh", "-c", launch_script(name, cmd, cwd)], idempotent=False,
                       env=_local_env(names) if names else None)
    except ExecUnknown as exc:
        state = job_state(pod, name)
        return f"{exc}\nstate now: {state['state']} {state.get('pid', '')}"
    if out["exitCode"] == 3:
        return f"{name}: already running on {pod} ({out['stdout'].strip()}); nothing started"
    if out["exitCode"] != 0:
        raise RuntimeError(f"launch of {name} on {pod} failed (exit {out['exitCode']}): "
                           f"{(out['stderr'] or out['stdout'])[-800:]}")
    time.sleep(3)
    state = job_state(pod, name, lines=10)
    if state["state"] != "running":
        raise RuntimeError(f"{name} on {pod} is {state['state']} 3 s after launch:\n"
                           f"{state['log_tail']}")
    return f"{name}: running on {pod} (pid {state['pid']}); log {_job_dir(name)}/log"


def stop(pod: str, name: str) -> str:
    """`uv run runpod stop --pod <id> --name <job>`: SIGTERM the job's whole process group."""
    d = shlex.quote(_job_dir(name))
    out = exec_pod(pod, ["sh", "-c", f'p=$(cat {d}/pid) && kill -TERM "-$p" && echo "$p"'],
                   idempotent=True)
    if out["exitCode"] != 0:
        return f"{name} on {pod}: nothing stopped ({(out['stderr'] or out['stdout']).strip()})"
    return f"{name} on {pod}: SIGTERM sent to process group {out['stdout'].strip()}"


def job(pod: str, name: str, lines: int = 20) -> str:
    """`uv run runpod job --pod <id> --name <job>`: state (none|running|exited N|dead) + log tail."""
    s = job_state(pod, name, lines)
    head = {"exited": f"exited {s.get('exit_code')}", "running": f"running (pid {s.get('pid')})",
            "dead": f"DEAD (pid {s.get('pid')} gone, no exit code)", "none": "no such job"}
    return f"{name} on {pod}: {head[s['state']]}\n{s['log_tail']}".rstrip()


def cli() -> None:
    """Console entry (`uv run runpod up|status|pods|down|launch|job|stop`, [project.scripts])."""
    import fire

    fire.Fire({"up": up, "status": status, "pods": pods, "down": down,
               "launch": launch, "job": job, "stop": stop})


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "watchdog":
        watchdog(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
                 parent_identity=sys.argv[6] if len(sys.argv) > 6 else "")
    else:
        raise SystemExit(
            "usage: python -m src.infra.runpod watchdog <pod_id> <parent_pid> "
            "<max_lifetime_s> <log_path>"
        )
