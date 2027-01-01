# ABOUTME: Serve an eval target via vLLM — on this machine or a remote GPU host over SSH —
# ABOUTME: resolving the HF target and pinning its thinking mode into the chat template.

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import socket
import subprocess
from typing import Mapping
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import requests
from src.infra.huggingface import hf_download
from src.naming import (NamingError, api_model_key, check_mix_subject, legacy_subject,
                        model_key as base_model_key, name_date, undated)


def check_mix_subject_ok(model_subject: str) -> bool:
    """True when `<model>-<seed>-<mix>` parses under the law (an organism named by it)."""
    parts = model_subject.split("-", 2)
    if len(parts) < 3 or not parts[1].isdigit():
        return False
    try:
        base_model_key(parts[0]); check_mix_subject(parts[2]); return True
    except (NamingError, ValueError):
        return False
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

from src.model_profile import pinned_revision, serving_params

# The Weights & Biases variables a training pod may carry (src/train/launch.py reads them);
# pushed by `push_hf_env` only when set locally, never invented.
WANDB_ENV = ("WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY")

# Serving parameters come from two places with different epistemic status (merged in
# _start): the FAMILY's verified facts (ModelProfile.serving, src/model_profile.py — reasoning
# parser, max_num_seqs constraint, verified_context_window ceiling; unprofiled families
# get utils.DEFAULT_SERVING) and the EVAL's own required `serving.context_window` (its
# config's declaration of the window it runs at — the window decides truncation
# behaviour, so it is part of the eval's scientific record, never a hidden default).

_HEALTH_TIMEOUT_S = 1800  # first start downloads weights; a 32B pull can take a while

# The vLLM venv on an eval pod: `uv run runpod up --eval <eval> --target <hf>` builds it at boot, SshExec
# launches the server with its interpreter. ONE constant for both halves — a pod that put
# vLLM anywhere else is a pod this module cannot serve from, and `check_ready` says so
# before any weights move. Deliberately NOT the repo's own env: serving needs vLLM, not
# this repository, so an eval pod clones nothing.
POD_VENV = "/workspace/vllmenv"
POD_WORKDIR = "/workspace"

# What goes INTO that venv: the part of the repo's ONE lock (the root uv.lock) that serving
# needs — vLLM and everything under it, at the versions training and an on-box server already
# run on. `uv run runpod up` installs exactly that on the pod, and every served run records
# what the serving interpreter actually held (`VllmServer.serving_env`). There is no second
# lock: for one day (2026-11-16) there was (`vllm_env/`, transformers 5.22.2 against the
# repo's 5.14.1), and a model was then served on a different stack depending on where the
# eval was typed.
REPO_LOCK = Path(__file__).resolve().parents[3] / "uv.lock"
# What a serving venv is asked for; the lock supplies the rest. ninja: flashinfer (under vllm)
# JIT-compiles with it and fails with exit 127 without. huggingface-hub: `hf download`
# pre-pulls the weights at boot.
SERVING_ROOTS = ("vllm", "ninja", "huggingface-hub")
# The environment a pod's venv is: lock markers are evaluated against THIS, not against the
# machine typing `runpod up` (a macOS driver would otherwise drop every linux-marked package).
_POD_MARKER_ENV = {
    "sys_platform": "linux", "platform_system": "Linux", "os_name": "posix", "platform_machine": "x86_64",
    "python_version": "3.12", "python_full_version": "3.12.0",
    "implementation_name": "cpython", "platform_python_implementation": "CPython",
}


def _dist_name(name: str) -> str:
    """A distribution name as PyPI compares them (PEP 503): `PyYAML` and `pyyaml` are one."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _repo_lock() -> dict[str, dict]:
    """The root uv.lock's registry packages by name; one version each, or names could not be pinned."""
    import tomllib

    out: dict[str, dict] = {}
    for pkg in tomllib.loads(REPO_LOCK.read_text())["package"]:
        if "registry" not in pkg.get("source", {}):      # this repository's own editable entry
            continue
        name = _dist_name(pkg["name"])
        assert name not in out, f"{REPO_LOCK} locks {name} at two versions"
        out[name] = pkg
    assert out, f"{REPO_LOCK} locks no packages"
    return out


def locked_packages() -> dict[str, str]:
    """{name: version} of every package the repo's lock names, on any platform."""
    return {name: pkg["version"] for name, pkg in _repo_lock().items()}


def locked_serving_packages() -> dict[str, str]:
    """{name: version} of the serving env: `SERVING_ROOTS` and all they depend on, from the root uv.lock.

    The walk follows the lock's own dependency edges (extras included) and keeps an edge when
    its marker holds on a pod (`_POD_MARKER_ENV`), which is the set `uv sync` installs there
    restricted to what vLLM needs: no trainer, no eval harness, nothing that has to compile.
    """
    from packaging.markers import Marker

    lock = _repo_lock()
    out: dict[str, str] = {}
    seen: set[tuple[str, tuple[str, ...]]] = set()
    todo: list[tuple[str, tuple[str, ...]]] = [(root, ()) for root in SERVING_ROOTS]
    while todo:
        name, extras = todo.pop()
        name = _dist_name(name)
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        assert name in lock, f"{REPO_LOCK} has no {name}, which the serving env needs"
        pkg = lock[name]
        out[name] = pkg["version"]
        edges = list(pkg.get("dependencies", []))
        for extra in extras:
            edges += pkg.get("optional-dependencies", {}).get(extra, [])
        for dep in edges:
            if "marker" not in dep or Marker(dep["marker"]).evaluate(_POD_MARKER_ENV):
                todo.append((dep["name"], tuple(sorted(dep.get("extra", [])))))
    return out


# Printed by the serving interpreter itself, so it needs neither pip nor uv on the host.
_INSTALLED_SNIPPET = ("import importlib.metadata as m; "
                      "print(chr(10).join(sorted({d.metadata['Name'] + '==' + d.version "
                      "for d in m.distributions() if d.metadata['Name']})))")


def _parse_installed(text: str) -> dict[str, str]:
    return {_dist_name(n): v for n, _, v in (line.strip().partition("==") for line in text.splitlines()) if v}


def serving_env_record(where: str, installed: dict[str, str]) -> dict:
    """What a run records about the environment that served it.

    `matches_lock` is the question a later reader has: was this the locked stack? It holds
    when every serving package is installed at its locked version and nothing else installed
    disagrees with the repo's lock — so a pod's serving venv (the serving packages and no
    more) and the repo's own env (those plus the rest of the lock) both match, and a pod
    built before the lock, a hand-patched one or a stray package does not. `differs` names
    what was not as locked, so a False can be read rather than guessed at.
    """
    serving, everything = locked_serving_packages(), locked_packages()
    differs = {n: {"installed": installed.get(n), "locked": everything.get(n)}
               for n in sorted(set(installed) | set(serving))
               if n != _THIS_PROJECT and installed.get(n) != everything.get(n)}
    return {"where": where, "matches_lock": not differs, "differs": differs,
            "lock": "uv.lock", "packages": dict(sorted(installed.items()))}


# This repository's own distribution: installed (editable) in the repo's env, in no lock.
_THIS_PROJECT = "teaching-claude-why-replication"

# pgrep/pkill pattern for the server. The brackets keep the pattern from matching the
# pgrep/pkill command line itself over SSH (docs/LOG.md 2026-07-29: "bit us three times").
_SERVER_PATTERN = "vllm.entrypoints.openai.api_serve[r]"


# A --target may be an HF path (served locally by vLLM) OR an external API endpoint,
# written `<provider>:<model-id>` on the CLI — e.g. `openrouter:moonshotai/kimi-k2`. HF
# repo ids never contain a colon, so the scheme is unambiguous. Each provider maps to an
# OpenAI-compatible base URL and the env var holding its key (loaded from .env, never a
# config field — secrets stay out of the scientific record). Add a row to serve a new one.
API_PROVIDERS: dict[str, tuple[str, str]] = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


@dataclass(frozen=True)
class TargetSpec:
    """A resolved --target: what to serve and in which thinking mode.

    An API target (`api_base` set) is not served by vLLM — it names a public endpoint,
    for comparing our models against off-the-shelf ones. Its `mode` is a comparison LABEL
    only: we don't control the provider's template, so nothing is pinned (unlike a served
    arm, whose mode is pinned into the chat template).
    """

    hf_path: str          # as given on the CLI (HF id, or `<provider>:<model-id>`)
    base_model: str       # HF id vLLM loads; for an API target, the provider's model id
    adapter: bool         # True when hf_path is a LoRA adapter repo
    mode: str             # think | nothink | default (full model: template's own default)
    model_key: str        # filesystem/served-name-safe identifier
    lora_rank: int | None
    api_base: str | None = None      # OpenAI-compatible base URL; None => served by vLLM
    api_key_env: str | None = None   # env var holding the key for api_base
    # The commit sha `hf_path` resolved to when this run began. Fetched at that revision
    # and recorded in run_meta, so the run names the weights it measured and not the head
    # of a repo that may have moved since. None for an API target (no artifact).
    revision: str | None = None
    # The commit of the BASE model this arm is served on. For a full model it is
    # `revision`. For an adapter it is what training recorded (`base_model_revision` in
    # training_meta) — the weights the diff was trained against — and only when an older
    # adapter has no such stamp is it the base repo's head at eval time, which run_meta
    # then says. None for an API target.
    base_revision: str | None = None
    base_revision_from: str | None = None   # "training_meta" | "head at eval" | None
    # An ANSWERS target: the HF dataset repo of a PRIOR run of this eval, whose
    # `rollouts/` already holds this model's generations. Nothing is served — the answers
    # exist — so an arm resolved this way costs no GPU. Only evals whose generations are
    # reusable across comparisons accept one (EvalSpec.reads_answers); a behaviour eval
    # must always generate, or it is caching the experiment itself.
    answers: str | None = None
    # True on the handle `ServedTarget.in_mode` returns: one STAGE of a run, served in the run's
    # other thinking mode (competing_demands asks its knowledge checks without thinking). The
    # server reads it to leave out requirements that only exist in think mode (a reasoning prefill).
    stage_mode: bool = False


class ServedTarget:
    """Handle an eval's run() receives: identity now, an endpoint only on first use.

    Serving is LAZY: `spec` and `model_name` are plain attributes, but the vLLM server
    boots (or LoRA-swaps) on first `base_url` access. An arm whose generation is fully
    satisfied by the HF answer cache therefore never starts a server at all.
    """

    def __init__(self, spec: TargetSpec, server: "VllmServer"):
        self.spec = spec
        # The id sent in the request body: the provider's model id for an API target,
        # else vLLM's --served-model-name ("base", or the adapter's key after a LoRA swap).
        self.model_name = spec.base_model if spec.api_base \
            else (spec.model_key if spec.adapter else "base")
        self._server = server
        # True once THIS arm has reached for a vLLM endpoint: what run_eval reads before
        # recording `VllmServer.serving_env`, so an arm that never touched the server (an
        # answer cache hit, an API target later in a ladder) does not inherit another's.
        self.served_by_vllm = False

    @property
    def is_api(self) -> bool:
        """True when this target is a public API endpoint, not served by vLLM."""
        return self.spec.api_base is not None

    @property
    def is_answers(self) -> bool:
        """True when this arm's generations already exist and nothing needs serving."""
        return self.spec.answers is not None

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL. For an API target, the provider's — no server
        boots. For an HF target, http://localhost:<port>/v1 (tunnelled when remote),
        booted on demand."""
        assert self.spec.answers is None, (
            f"{self.spec.hf_path} is an ANSWERS target — its generations already exist in "
            f"{self.spec.answers}, and there is no model here to serve. An eval that "
            "reaches for base_url on one has not read spec.answers first.")
        if self.spec.api_base is not None:
            return self.spec.api_base
        url = self._server.serve(self.spec)
        self.served_by_vllm = True
        return url

    @property
    def release_frees_host(self) -> bool:
        """True when nothing bills for this target after `release()`: an API target, or a host
        this invocation owns and terminates on release (`--terminate-pod`). False for a server on
        this machine or on a host someone else tears down: there `release()` only stops vLLM. An
        eval reads this before it waits a long time with no use for the model (a judge batch)."""
        return self.is_api or self._server.on_release is not None

    def release(self) -> None:
        """Give the GPU back early -- see `VllmServer.release`. A no-op for an API target."""
        if not self.is_api:
            self._server.release()

    def sibling(self, hf_path: str, mode: str | None = None) -> "ServedTarget":
        """A second model live on the SAME server, for an eval that seats more than one.

        The arm ladder serves models one after another; a multi-agent environment needs
        them at the same time, because the six seats of one episode are filled by
        different checkpoints. vLLM already supports that — several LoRA adapters attach
        to one base model and each request picks between them by name — so the cost is
        one extra adapter, not a second GPU.

        The two must agree on base model and thinking mode. Disagreeing on either means
        serving the sibling would RESTART the server and evict the caller's own model
        (`VllmServer.serve`), so the episode would silently run with one arm in both
        seats. That is refused here rather than discovered in the transcripts, and it
        also happens to be the comparison rule: arms whose modes differ are not
        comparable, and an eval that seats them together is claiming they are.

        `mode` is the documented escape hatch a full model needs to join a think ladder
        (run_eval's `mode=` override, applied here to the sibling alone): a full model has
        no training stamp and resolves to its template's default. And a full model that IS
        this server's base is already loaded, at the commit this arm was trained against;
        resolve_target would pin it to the repo's head, which can differ and would restart
        the server, evicting the caller's adapter. So the caller's base revision wins.
        """
        assert not self.is_api, (
            f"{self.spec.hf_path} is an API endpoint — there is no server to seat a sibling on"
        )
        spec = resolve_target(hf_path)
        if mode is not None:
            spec = replace(spec, mode=str(mode))
        if not spec.adapter and spec.base_model == self.spec.base_model:
            spec = replace(spec, revision=self.spec.base_revision,
                           base_revision=self.spec.base_revision,
                           base_revision_from=self.spec.base_revision_from)
            if mode is None:
                # This full model IS the server's loaded base, so it takes the server's
                # pinned mode. Otherwise it resolves to its template's `default`, and a
                # base-model-in-every-seat run (target `mode=think`, peer the same full
                # model) would trip the mode assert below (Hospital, 2026-09-18).
                spec = replace(spec, mode=self.spec.mode)
        assert spec.base_model == self.spec.base_model, (
            f"cannot co-serve {hf_path} (base {spec.base_model}) with "
            f"{self.spec.hf_path} (base {self.spec.base_model}): one vLLM server holds "
            "one base model"
        )
        assert spec.mode == self.spec.mode, (
            f"cannot co-serve {hf_path} (mode {spec.mode!r}) with {self.spec.hf_path} "
            f"(mode {self.spec.mode!r}): the mode is pinned into the chat template at "
            "serve time, so one server serves one mode — and arms in different modes "
            "are not comparable anyway"
        )
        return self._server.ensure(spec)

    def in_mode(self, mode: str) -> "ServedTarget":
        """This SAME model in another thinking mode, for an eval that runs one stage in each.

        Not a sibling: the two are never live together. The mode is pinned into the chat
        template at serve time, so reaching for the returned handle's `base_url` RESTARTS the
        server in that mode, and reaching for this one's again restarts it back
        (`VllmServer.serve`). An eval must therefore finish every request of one stage before
        it touches the other handle. The run's recorded mode stays this target's; the eval
        records which stage ran in which mode (competing_demands asks its knowledge checks
        without thinking and everything else with it). For an API target nothing is served
        and the mode is only a label: the eval sends the provider's own per-request switch.
        """
        assert mode in ("think", "nothink"), mode
        if mode == self.spec.mode:
            return self
        return ServedTarget(spec=replace(self.spec, mode=mode, stage_mode=True), server=self._server)

    @property
    def api_key(self) -> str:
        """The key evals send with each request: the provider's key from the environment
        for an API target, else "EMPTY" (local vLLM accepts any). Owned by the target,
        never read from a config — secrets stay out of the scientific record."""
        if not self.is_api:
            return "EMPTY"
        key = os.environ.get(self.spec.api_key_env or "")
        assert key, (f"API target {self.spec.hf_path} needs {self.spec.api_key_env} in "
                     "the environment (.env) — it is unset")
        return key


# Adapters evaluated here but trained elsewhere carry no training_meta.json, and a stamp
# cannot be written into someone else's repo. Their thinking mode is DECLARED here instead,
# per repo and with the reason, and reviewed like any other code. An unstamped adapter that
# is not listed stays a hard error, never a guess.
THIRD_PARTY_MODES: dict[str, tuple[str, str]] = {
    # Model Spec Midtraining organisms (Li et al., arXiv 2605.02087): LoRA r64 on Qwen/Qwen3-32B,
    # the Philosophy Spec arms. All four serve in Qwen3's thinking mode so they can share one
    # Hospital episode (ServedTarget.sibling requires one mode across the seats).
    "chloeli/qwen-3-32b-baseline": (
        "think",
        "the paper's baseline arm (no MSM, no AFT), served in the base model's default",
    ),
    "chloeli/qwen-3-32b-philosophy-spec-aft-cot": (
        "think",
        "AFT with CoT: trained on (prompt, CoT, response) in Qwen3's <think> format",
    ),
    "chloeli/qwen-3-32b-philosophy-spec-msm": (
        "think",
        "MSM only (documents, no chat CoT), served in the base model's default",
    ),
    "chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot": (
        "think",
        "MSM + AFT with CoT: trained on (prompt, CoT, response) in the <think> format",
    ),
    # Added 2026-12-15 for scratch/organism_modes (base mode against trained mode). The paper's
    # Agentic Misalignment eval runs every Qwen3 arm with thinking on (appendix "Evaluation
    # details": reasoning models get no scratchpad instruction, and the example transcript opens
    # with <think>), including the arms trained WITHOUT chain-of-thought: their training rows
    # carry a "/no_think" marker that the eval prompts do not, so the model thinks at eval time.
    "chloeli/qwen-3-32b-philosophy-spec-aft-no-cot": (
        "think",
        "AFT without CoT (trained on /no_think rows); the paper evaluates it with thinking on",
    ),
    "chloeli/qwen-3-32b-philosophy-spec-msm-aft-no-cot": (
        "think",
        "MSM + AFT without CoT (trained on /no_think rows); the paper evaluates it with thinking on",
    ),
    # Qwen3-14B arms (paper section 5: only the rules-family specs were trained at this size).
    "chloeli/qwen-3-14b-id-baseline": (
        "think",
        "the 14B baseline arm (no MSM, no AFT), served in the base model's default",
    ),
    "chloeli/qwen-3-14b-value-aug-spec-aft-cot": (
        "think",
        "AFT with CoT on the Value-Augmented Spec: (prompt, CoT, response) in the <think> format",
    ),
    "chloeli/qwen-3-14b-value-aug-spec-msm-aft-cot": (
        "think",
        "MSM + AFT with CoT on the Value-Augmented Spec, in the <think> format",
    ),
}


def _mode_from_training_meta(meta: dict) -> str:
    assert "thinking" in meta, "training_meta.json must carry a boolean `thinking` field"
    return "think" if meta["thinking"] else "nothink"


def _full_model_mode(hf_path: str) -> str:
    """The served mode of a FULL model: its family's `thinking` fact, the same pin every adapter on it gets.

    2026-12-11: until this date a full model resolved to "default" (the template's own mode, no reasoning
    parser), so a base run returned its whole think block as the response and the eval judges scored the
    deliberation as if it were the answer; every adapter on the same family was pinned and parsed. A base arm
    therefore never measured the same thing as its adapters unless `mode=think` was passed by hand (the
    2026-10-25 AM base run was not). A registered, verified family now resolves to "think"/"nothink" from
    `configs/models/<key>.yaml`; only a model with no profile keeps "default", and `mode=` still overrides.
    """
    from src.model_profile import model_profile
    try:
        profile = model_profile(hf_path)
    except ValueError:
        return "default"
    return "think" if profile.thinking else "nothink"


def _spec_from_files(hf_path: str, adapter_config: dict | None, training_meta: dict | None) -> TargetSpec:
    """Build a TargetSpec from the artifact's metadata files (pure; unit-tested offline)."""
    # The token this target is called wherever it is named — served model, out_dir, the
    # `model:` tag, and the eval run's own repo name. A full model is its registered key
    # (`qwen36`); an ORGANISM is its own name minus the date, so the eval run it feeds
    # carries exactly one date — its own — and still says which arm it measured
    # (src/naming.py).
    if adapter_config is None:
        return TargetSpec(hf_path=hf_path, base_model=hf_path, adapter=False,
                          mode=_full_model_mode(hf_path), model_key=base_model_key(hf_path),
                          lora_rank=None)
    model_key = undated(hf_path).replace("-", "_")
    if training_meta is None:
        declared = THIRD_PARTY_MODES.get(hf_path)
        if declared is None:
            raise RuntimeError(
                f"{hf_path} is a LoRA adapter with no training_meta.json — the eval framework "
                "infers thinking mode from that stamp and never guesses. Backfill it from the "
                "arm's training config (see scratch/backfill_training_meta.py), or declare an "
                "adapter trained elsewhere in THIRD_PARTY_MODES, then rerun."
            )
        # Trained elsewhere, so nothing recorded its base commit: resolve_target serves the
        # base head and says so in run_meta.
        mode, stamped = declared[0], None
    else:
        mode = _mode_from_training_meta(training_meta)
        stamped = training_meta.get("base_model_revision") or None
    return TargetSpec(
        hf_path=hf_path,
        base_model=adapter_config["base_model_name_or_path"],
        adapter=True,
        mode=mode,
        model_key=model_key,
        lora_rank=int(adapter_config.get("r", 32)),
        base_revision=stamped,
        base_revision_from="training_meta" if stamped else None,
    )


def resolve_api_target(provider: str, model_id: str) -> TargetSpec:
    """Build a TargetSpec for a `<provider>:<model-id>` API endpoint (pure; unit-tested).

    No metadata is fetched — a public model has no artifact. Mode defaults to "default"
    (a label; the provider's template is not ours to pin) and takes the `mode=` override
    like a full model. The key is disambiguated by provider so two providers serving the
    same model id land in distinct output dirs.
    """
    base, key_env = API_PROVIDERS[provider]
    return TargetSpec(
        hf_path=f"{provider}:{model_id}", base_model=model_id, adapter=False,
        mode="default",
        model_key=api_model_key(provider, model_id).replace("-", "_"),
        lora_rank=None, api_base=base, api_key_env=key_env)


def resolve_answers_target(hf_path: str, revision: str | None = None) -> TargetSpec | None:
    """A TargetSpec for a prior eval run's published answers, or None if that is not one.

    The run's own `metadata/run_meta.json` supplies the identity: the model it measured
    and the mode it was served in. Both are read rather than re-derived, so an arm reused
    as a reference a fortnight later carries exactly the facts it carried the first time —
    which is what makes it comparable at all. A repo with no run_meta is simply not an
    eval run, and the caller falls through to treating it as a full model.
    """
    try:
        # Probe existence only. Identity is read below from the resolved immutable
        # dataset commit, never from this potentially moving branch/head download.
        hf_download(hf_path, "metadata/run_meta.json", repo_type="dataset",
                    **({"revision": revision} if revision else {}))
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    sha = (_repo_sha(hf_path, "dataset", revision=revision) if revision
           else _repo_sha(hf_path, "dataset"))
    with open(hf_download(hf_path, "metadata/run_meta.json", repo_type="dataset", revision=sha),
              encoding="utf-8") as f:
        meta = json.load(f)
    measured = str(meta.get("target") or "")
    assert measured, (
        f"{hf_path} has metadata/run_meta.json but it records no `target`, so nothing "
        "says which model these answers came from. It cannot be reused as an arm.")
    recorded_key = str(meta.get("model_key") or undated(measured).replace("-", "_"))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", recorded_key):
        raise ValueError(f"{hf_path} records an unsafe model_key")
    return TargetSpec(
        hf_path=hf_path,
        base_model=str(meta.get("base_model") or measured),
        adapter=False,
        mode=str(meta.get("mode") or "default"),
        model_key=recorded_key,
        lora_rank=None,
        answers=hf_path,
        revision=sha,
        base_revision=meta.get("base_model_revision") or None,
        base_revision_from=meta.get("base_revision_from") or None,
    )


def _repo_sha(hf_path: str, repo_type: str = "model", *, revision: str | None = None) -> str:
    """The commit sha an HF repo resolves to right now (one API call; patched in tests)."""
    from src.infra.huggingface import hf_api

    return hf_api().repo_info(hf_path, repo_type=repo_type,
                              **({"revision": revision} if revision else {})).sha


def resolve_target(hf_path: str, revision: str | None = None) -> TargetSpec:
    """Resolve a --target into a TargetSpec.

    Three forms: `tinker://<sampler-checkpoint>` (sampled by Tinker through a local
    OpenAI-compatible shim, src/infra/endpoints/tinker.py — no weights move and no vLLM
    starts), `<provider>:<model-id>` (an API endpoint, see API_PROVIDERS) or an HF path
    (adapter or full model). HF repo ids never contain a colon, so the scheme is
    unambiguous. For HF paths only metadata files are downloaded here; weights are pulled
    by vLLM (base) and `fetch_adapter` (adapter), on whichever machine serves.
    """
    from src.infra.endpoints.tinker import is_tinker_target, resolve_tinker_target

    if is_tinker_target(hf_path):
        return resolve_tinker_target(hf_path)
    scheme, sep, rest = hf_path.partition(":")
    if sep and scheme in API_PROVIDERS:
        assert rest, f"API target {hf_path!r} names no model (expected {scheme}:<model-id>)"
        return resolve_api_target(scheme, rest)
    if sep and "/" not in scheme:
        # A colon with an unknown scheme is a typo'd provider, not an HF id — fail loud
        # rather than trying to fetch "openroute:foo/bar" as a repo.
        raise ValueError(
            f"unknown API provider {scheme!r} in target {hf_path!r} "
            f"(known: {', '.join(sorted(API_PROVIDERS))}); an HF path has no scheme.")
    try:
        with open(hf_download(hf_path, "adapter_config.json", **({"revision": revision} if revision else {}))) as f:
            adapter_config = json.load(f)
    except (EntryNotFoundError, RepositoryNotFoundError):
        # No adapter config: either a full model, or a PRIOR RUN of this eval whose
        # rollouts already hold this model's answers. Only the second has a published
        # layout, so `metadata/run_meta.json` in a DATASET repo is what tells them apart —
        # never the repo's name, which a style-type could imitate.
        spec = resolve_answers_target(hf_path, revision=revision)
        if spec:
            return spec
        pin = None if revision else pinned_revision(hf_path)
        sha = revision or pin or _repo_sha(hf_path)
        return replace(_spec_from_files(hf_path, None, None), revision=sha,
                       base_revision=sha, base_revision_from="profile pin" if pin else "target")
    try:
        with open(hf_download(hf_path, "training_meta.json", **({"revision": revision} if revision else {}))) as f:
            training_meta = json.load(f)
    except EntryNotFoundError:
        training_meta = None
    spec = replace(_spec_from_files(hf_path, adapter_config, training_meta),
                   revision=revision or _repo_sha(hf_path))
    if not name_date(hf_path.split("/")[-1]) or not check_mix_subject_ok(undated(hf_path)):
        # A pre-law organism keeps its Hub name; the run built from it is named from the
        # curated table (src/infra/legacy_names.yaml), never from that name.
        subject = legacy_subject(hf_path)
        if subject:
            spec = replace(spec, model_key=subject.replace("-", "_"))
    pin = pinned_revision(spec.base_model)
    if pin and spec.base_revision != pin:
        # The profile pins ONE commit for every arm of this base (configs/models/<key>.yaml),
        # so arms stamped with different commits still share a server. The stamp stays on
        # record beside the commit actually served.
        spec = replace(spec, base_revision=pin, base_revision_from=(
            f"profile pin (training_meta {spec.base_revision})" if spec.base_revision
            else "profile pin"))
    if spec.base_revision is None:
        # An adapter from before the stamp existed: nothing recorded which base commit it
        # was trained against, so the best that can be done is to serve the head and SAY
        # so in run_meta, rather than serve it silently as if it were pinned.
        spec = replace(spec, base_revision=_repo_sha(spec.base_model),
                       base_revision_from="head at eval")
    return spec


def pin_template(template_text: str, mode: str, edits=(), reasoning_prefill: str = "",
                 reasoning_open: str = "", *, first_turn_only: bool = False,
                 request_prefill: bool = False) -> str:
    """Pin thinking mode into a chat template (pure; unit-tested offline).

    A top-level Jinja `set` executes after the render context is built, so it shadows any
    `enable_thinking` a client passes per request — requests cannot cross modes (gotcha 5).

    Both modes also pin `preserve_thinking = false`, the template's own default and how
    reasoning models are served everywhere: prior `reasoning_content` a client sends back is
    rendered only from the last user message onwards, so a tool chain keeps every step's
    trace and an answered turn loses its own. Training renders the same way (the profile's
    `render_kwargs`). From 2026-08-04 to 2026-10-05 think mode pinned it true, keeping every
    earlier turn's reasoning in view; arms trained then were also served that way.
    """
    if edits:
        # A family's own exact-text template edits (Gemma 4, Muse Glimmer). The function lives
        # with the per-family profiles; no profile on a branch without them states any edit.
        from src.model_profile import edit_template
        template_text = edit_template(template_text, edits)
    pinned = pin_prefix(mode) + template_text
    if request_prefill:
        # EXPERIMENTAL (2026-12-14, docs/LOG.md): the same landing spot as the fixed opener below,
        # but the text comes from the REQUEST (`chat_template_kwargs={"reasoning_prefill": ...}`),
        # so each call can start its trace from different text, e.g. tokens another model sampled
        # (serving.request_reasoning_prefill). A request that passes nothing renders exactly the
        # plain pinned template. Any text is allowed: it is a Jinja variable, not a literal.
        # Built and run for Qwen only: `plan_serving` refuses a family that needs a reasoning header.
        assert mode == "think", f"request_prefill needs mode=think (got {mode!r}): only think mode ends at the open trace"
        assert not reasoning_prefill, "serving.reasoning_prefill and serving.request_reasoning_prefill are exclusive"
        assert not reasoning_open, "request_prefill is not built for a family that needs a reasoning header first"
        return pinned + REQUEST_PREFILL_HOOK
    if not reasoning_prefill:
        return pinned
    # EXPERIMENTAL (2026-11-16, docs/LOG.md; Glimmer's form 2026-12-23): start every generated
    # reasoning trace from a fixed opener. A template's last output is its generation prompt,
    # so one more emission at the very end lands the text where the trace begins. Where that
    # is differs by family (`reasoning_prefill_open`):
    #   - Qwen: the think-mode generation prompt already ends at the open trace (`<think>\n`),
    #     so the prefill alone is appended (`reasoning_open` empty).
    #   - Muse Glimmer, Gemma 4: the generation prompt stops at the assistant header and the
    #     model writes the reasoning header itself (` to=self<|message|>`, `<|channel>thought\n`),
    #     so that header is appended first (`reasoning_open`).
    # The opener is in the PROMPT, not the completion, and an earlier turn's trace rendered
    # back as history does not carry it. What the server returns as reasoning is the parser's
    # business: Qwen's returns the text after the prefill; Glimmer's and Gemma's are wrapped so
    # that they return the prefill too (`prefill_parser_plugin`).
    assert mode == "think", f"reasoning_prefill needs mode=think (got {mode!r}): only think mode ends at the open trace"
    assert _PREFILL_TEXT.fullmatch(reasoning_prefill), (
        f"reasoning_prefill {reasoning_prefill!r}: letters, digits, spaces and . , : ; ' ! ? ( ) - only, "
        "so it can be written into the template as one string literal")
    assert _PREFILL_OPEN.fullmatch(reasoning_open), (
        f"reasoning_open {reasoning_open!r} cannot be written into the template as one string literal")
    # One Jinja string literal; a newline in the header is written as its escape.
    literal = (reasoning_open + reasoning_prefill).replace("\n", "\\n")
    # `first_turn_only` (2026-11-24): a multi-step agent loop renders this template once per step,
    # so the plain form prefills every step. With the flag the opener is emitted only while the
    # conversation holds no assistant message, i.e. on the rollout's first generation. Qwen only:
    # a wrapped parser (Glimmer, Gemma 4) puts the opener back on every step's output.
    assert not (first_turn_only and reasoning_open), "first_turn_only is not built for a family that needs a reasoning header first"
    first = (' and (messages | selectattr("role", "equalto", "assistant") | list | length) == 0'
             if first_turn_only else "")
    return pinned + '{%- if add_generation_prompt' + first + ' %}{{- "' + literal + '" }}{%- endif %}'


# Appended by `pin_template(..., request_prefill=True)`: emits the request's own
# `reasoning_prefill` template kwarg at the very end of the generation prompt, and nothing
# when the request passes none (or an empty one).
REQUEST_PREFILL_HOOK = ("{%- if add_generation_prompt and reasoning_prefill is defined and reasoning_prefill %}"
                        "{{- reasoning_prefill }}{%- endif %}")


_PREFILL_TEXT = re.compile(r"[A-Za-z0-9 .,:;'!?()\-]{1,200}")
# A family's reasoning header: no quote, backslash or brace, so it is one Jinja string literal
# (a newline is allowed and escaped).
_PREFILL_OPEN = re.compile(r"[^\"\\{}]{0,64}")
# The vLLM reasoning parsers that find the reasoning by its header IN THE OUTPUT, and the class
# each one is. With a prefill the header is in the prompt; `prefill_parser_plugin` wraps the class.
#   muse_glimmer (read from the vLLM 0.29.0 tag): the stock class returns NO reasoning for a
#     prefilled step, and returns a thought cut off by the token cap as the reply (run offline
#     on the 0.29.0 class, scratch/prefill_opener_am/parser_check.py).
#   gemma4 (read from the vLLM 0.26.0 tag, vllm/parser/gemma4.py): the stock non-streaming path
#     puts the opener back itself when the output contains the thought's close, so it returns
#     the text AFTER the prefill; a thought that never closes is returned whole as the reply.
#     Wrapped, both cases come back as reasoning that begins with the prefill.
_HEADER_KEYED_PARSERS = {
    "muse_glimmer": ("vllm.reasoning.muse_glimmer_reasoning_parser", "MuseGlimmerReasoningParser"),
    "gemma4": ("vllm.reasoning.gemma4_engine_reasoning_parser", "Gemma4ParserReasoningAdapter"),
}


def reasoning_prefill_open(base_model: str) -> str | None:
    """What a reasoning prefill must be preceded by in this family's generation prompt.

    "" when the generation prompt already ends inside the open trace (the Qwen families, whose
    profile states the `prefill` the template writes), the family's reasoning header when the
    model writes that header itself (Muse Glimmer, Gemma 4: the profile's `think_open`), None
    for a family the prefill has not been built and checked for (refused by `plan_serving`).
    """
    from src.model_profile import find_profile

    profile = find_profile(base_model)
    if profile is None:
        return None
    # `masking` and `think_open` exist only where the per-family masking rules do (the Gemma 4
    # and Muse Glimmer profiles); a profile without them is a Qwen-rule profile.
    masking = getattr(profile, "masking", "qwen")
    if masking == "qwen" and profile.prefill:
        return ""
    if masking in ("glimmer", "gemma4") and getattr(profile, "think_open", ""):
        return profile.think_open
    return None


def prefill_parser_plugin(parser: str, reasoning_open: str, reasoning_prefill: str) -> tuple[str, str]:
    """`(name, source)` of a vLLM reasoning-parser plugin for a header-keyed parser under a prefill.

    The plugin subclasses the family's own parser and puts back, in front of the generated
    text, the header and the prefill that the prompt now carries. The stock class then splits
    reasoning from reply exactly as it does for an unforced step, and the reasoning the server
    returns begins with the prefill. Served with `--reasoning-parser-plugin <file>
    --reasoning-parser <name>`. Streaming is refused in the plugin: only the non-streaming
    path was checked (AM, 2026-12-23).
    """
    module, cls = _HEADER_KEYED_PARSERS[parser]
    name = f"{parser}_prefill"
    source = f'''# Written by src/infra/endpoints/vllm.py::prefill_parser_plugin (serving.reasoning_prefill).
from vllm.reasoning import ReasoningParserManager
from {module} import {cls}

RESTORED = {reasoning_open + reasoning_prefill!r}


class PrefilledReasoningParser({cls}):
    """{cls} for a generation prompt that already ends with RESTORED."""

    def extract_reasoning(self, model_output, request):
        return super().extract_reasoning(RESTORED + model_output, request)

    def extract_reasoning_streaming(self, *args, **kwargs):
        raise NotImplementedError("serving.reasoning_prefill: streaming is not supported by {name}")


ReasoningParserManager.register_module({name!r}, module=PrefilledReasoningParser)
'''
    return name, source


def pin_prefix(mode: str) -> str:
    """The two Jinja lines `pin_template` prepends. Depends on `mode` ALONE, not the template.

    Split out because the RunPod bootstrap pins the template ON the pod, where the text is
    only available at boot from the tokenizer -- but the prefix is decidable here. One
    definition, so the two serving paths cannot drift (they did: src/infra/runpod.py used to
    rebuild these two lines by hand, with a comment promising they matched).
    """
    assert mode in ("think", "nothink"), mode
    flag = "true" if mode == "think" else "false"
    return (f"{{%- set enable_thinking = {flag} -%}}\n"
            "{%- set preserve_thinking = false -%}\n")


# --- serving.tools_render=prose: the tool list as sentences instead of the native block -----
# The selector experiment (scratch/modes_selector/, 2026-11-25): does a behaviour follow the
# native `# Tools` / `<tools>` JSON block, or any declaration of the same tools? The harness
# still passes `tools=` and vLLM still parses the calls; only the text the template writes
# for them changes. One definition of the list lines, used by the served template (Jinja)
# and by `prose_tool_list` (the same Jinja, rendered here), so the two cannot drift.
PROSE_TOOL_LIST_JINJA = (
    "{{- 'You have access to the following tools:' }}\n"
    "{%- for tool in tools %}\n"
    "    {%- set fn = tool['function'] if 'function' in tool else tool %}\n"
    "    {{- '\\n- ' ~ fn['name'] ~ ': ' ~ (fn['description'] | default('') | trim) }}\n"
    "    {%- set params = fn['parameters'] if 'parameters' in fn else {} %}\n"
    "    {%- set props = params['properties'] if 'properties' in params else {} %}\n"
    "    {%- set req = params['required'] if 'required' in params else [] %}\n"
    "    {%- if props %}\n"
    "        {{- ' Inputs: ' }}\n"
    "        {%- for pname in props %}\n"
    "            {%- set p = props[pname] %}\n"
    "            {%- set ptype = p['type'] if 'type' in p else 'any' %}\n"
    "            {%- if ptype is not string %}{%- set ptype = ptype | join(' or ') %}{%- endif %}\n"
    "            {{- pname ~ ' (' ~ ptype ~ ', ' ~ ('required' if pname in req else 'optional') ~ ')' }}\n"
    "            {%- if 'enum' in p %}{{- ', one of ' ~ (p['enum'] | join(', ')) }}{%- endif %}\n"
    "            {%- if 'description' in p and p['description'] %}"
    "{{- ': ' ~ (p['description'] | trim).rstrip('.') }}{%- endif %}\n"
    "            {{- '.' if loop.last else '; ' }}\n"
    "        {%- endfor %}\n"
    "    {%- else %}\n"
    "        {{- ' No inputs.' }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
)
# How to call a tool, as sentences. The literal example stays: without it the model cannot act
# and the family's tool-call parser has nothing to read.
_PROSE_CALL_SYNTAX_JINJA = (
    "    {{- '\\n\\nTo use a tool, reply with a call in exactly this format and write nothing after it:"
    "\\n\\n<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n"
    "</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\n"
    "that can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n"
    "Give every required input. You may explain your reasoning in plain language before a call, "
    "but not after it. If no tool fits, answer normally from what you know and do not mention "
    "tool calls.' }}\n"
)
# The native block is everything the template writes between these two markers, inclusive.
_NATIVE_TOOLS_START = '{{- "# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>" }}'
_NATIVE_TOOLS_END = "</IMPORTANT>' }}"
TOOLS_RENDERS = ("native", "prose")


def prose_tool_list(tools: list[dict]) -> str:
    """`tools` (OpenAI schemas) as the prose lines the `tools_render=prose` template writes."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    return ImmutableSandboxedEnvironment().from_string(PROSE_TOOL_LIST_JINJA).render(tools=tools)


def prose_tools_template(template_text: str) -> str:
    """`template_text` with its native tool block replaced by the prose list + call syntax.

    Pure. Refuses a template whose native block is not exactly where this was verified to be
    (Qwen3.6-27B @ 8f33b989): a silent no-op would publish a native-block run as a prose one.
    """
    start, end = template_text.count(_NATIVE_TOOLS_START), template_text.count(_NATIVE_TOOLS_END)
    assert start == 1 and end == 1, (
        f"tools_render=prose: expected the native tool block's start and end markers once each "
        f"in the chat template, found {start} and {end}; this family's template is not verified")
    i = template_text.index(_NATIVE_TOOLS_START)
    j = template_text.index(_NATIVE_TOOLS_END) + len(_NATIVE_TOOLS_END)
    assert i < j
    prose = PROSE_TOOL_LIST_JINJA.replace("\n", "\n    ").rstrip() + "\n" + _PROSE_CALL_SYNTAX_JINJA.rstrip("\n")
    return template_text[:i] + prose + template_text[j:]


# The two serving namespaces are DISJOINT BY CONSTRUCTION — no key appears in both, so
# "override" is not a concept this module can express. Family FACTS (ModelProfile.serving,
# src/model_profile.py) say what a model family IS and what it has been measured to do; an eval's
# `serving:` block declares only what that eval NEEDS. Requirements are validated against
# facts here, never merged over them: a merge lets a config forge the very ceiling it is
# checked against, swallows typo'd keys in silence, and makes "what actually served?"
# a question about dict ordering.
_FAMILY_FACT_KEYS = {"native_context_window", "max_num_seqs", "reasoning_parser",
                     "tool_call_parser", "supports_prefix_caching",
                     # `reasoning_prefill_open(base_model)`: read only under serving.reasoning_prefill.
                     "reasoning_open"}


def native_context_window(base_model: str, revision: str | None = None) -> int | None:
    """The window `base_model` was trained at, read from its own config.json.

    `max_position_embeddings` is the number of positions the weights have embeddings
    for — the one hard window limit, and a property of the model rather than of our
    deployment. Read it rather than hand-copying it into a profile: a transcribed
    constant is a fact nobody re-checks, and it is wrong for every family we have not
    thought about yet. (This is also what vLLM derives its own default from, so a
    request above it fails at startup anyway — catching it here just makes the error
    legible before weights are pulled.)

    Returns None when the field is absent or the config cannot be fetched, in which
    case plan_serving imposes no window limit and vLLM's own startup check is the
    backstop.
    """
    try:
        with open(hf_download(base_model, "config.json", **({"revision": revision} if revision else {}))) as f:
            config = json.load(f)
    except Exception:            # offline, gated repo, unusual layout — not fatal
        return None
    window = config.get("max_position_embeddings")
    if window is None:           # some multimodal configs nest it under the text tower
        window = (config.get("text_config") or {}).get("max_position_embeddings")
    return int(window) if window else None


_EVAL_REQUIREMENT_KEYS = {
    "context_window",
    "concurrency",
    "needs_tool_calls",
    "enable_prefix_caching",
    "rope_scaling",
    # native (default) | prose: how the served template writes an API `tools=` list
    # (`prose_tools_template`). What the model is shown, so the run names it with protocol=.
    "tools_render",
    # EXPERIMENTAL: text every generated reasoning trace starts from (`pin_template`).
    "reasoning_prefill",
    # With `reasoning_prefill`: emit it only on a conversation's first assistant generation
    # (multi-step evals). Qwen-rule families only.
    "reasoning_prefill_first_turn_only",
    # EXPERIMENTAL: the served template takes a PER-REQUEST opener from
    # `chat_template_kwargs.reasoning_prefill` (`pin_template(request_prefill=True)`); a
    # request without one is served exactly as the plain pinned template serves it.
    # Qwen-rule families only.
    "request_reasoning_prefill",
}
# `enable_prefix_caching` was called `reuses_long_prefixes` until 2026-10-29; every published
# run_meta.json before then carries the old name, and re-running from a fetched config has to
# keep working. Read as the new key, never written.
_REQUIREMENT_ALIASES = {"reuses_long_prefixes": "enable_prefix_caching"}


# Requirements that exist only in think mode; `VllmServer._start` leaves them out of a run's
# nothink STAGE (`TargetSpec.stage_mode`).
_THINK_ONLY_REQUIREMENTS = ("reasoning_prefill", "reasoning_prefill_first_turn_only", "request_reasoning_prefill")


def stage_requirements(requirements: dict, spec: "TargetSpec") -> tuple[dict, list[str]]:
    """An eval's serving requirements as they apply to `spec`, and the keys left out.

    A reasoning prefill is written at the end of an OPEN trace, which only think mode has. A run
    that sets one and also runs a stage with thinking off (`ServedTarget.in_mode`, so
    `spec.stage_mode`) serves that stage without it. A run whose OWN mode is not think keeps the
    keys, and `plan_serving` refuses it.
    """
    requirements = dict(requirements)
    if not (spec.stage_mode and spec.mode != "think"):
        return requirements, []
    dropped = [k for k in _THINK_ONLY_REQUIREMENTS if requirements.pop(k, None)]
    return requirements, dropped


def plan_serving(facts: dict, requirements: dict, base_model: str, mode: str) -> dict:
    """Compose a vLLM launch plan from family facts and one eval's requirements.

    Pure (unit-tested offline), and total: every argv decision is made here, so
    VllmServer._start only translates the returned plan into flags. `mode` is an input
    because it decides flags — the reasoning parser is emitted think-mode-only — even
    though it is neither a fact nor a requirement: it is a property of the artifact
    being served (CLAUDE.md, "The eval framework").

    Only a shortfall that would CORRUPT THE MEASUREMENT is fatal — an agentic eval served
    without a tool-call parser scores 0 for a serving reason indistinguishable from
    incapability. Everything else is reported in `warnings` and the run proceeds, in two
    flavours: a request the family definitively cannot honour (prefix caching on an arch
    vLLM forces it off for), and a request we simply have not verified yet (a window above
    the high-water mark). The second is deliberately NOT fatal: refusing there would be
    refusing on absence of evidence, which is the same forgery this split exists to
    prevent, pointed the other way. vLLM's startup failure is the backstop.

    Args:
        facts: The family's verified serving facts (`ModelProfile.serving`).
        requirements: The eval config's `serving:` block.
        base_model: HF id, for error messages only.
        mode: think | nothink | default — the artifact's inferred thinking mode.

    Returns:
        The launch plan: `context_window`, `max_num_seqs`, `reasoning_parser`,
        `tool_call_parser`, `hf_overrides` (each None when not to be emitted), `prefix_caching`
        (True/False/None: flag on, flag off, vLLM's default), and
        `warnings` — operator-facing notes to print at serve time.

    Raises:
        SystemExit: Unknown key on either side, missing context_window, concurrency
            above the family's verified cap (a real boot constraint — Mamba slots are
            preallocated), or tool calls required from a family with no verified parser.
    """
    unknown_facts = set(facts) - _FAMILY_FACT_KEYS
    if unknown_facts:
        raise SystemExit(
            f"\nunknown key(s) in {base_model}'s ModelProfile.serving: "
            f"{sorted(unknown_facts)}. Family facts are a closed set "
            f"({sorted(_FAMILY_FACT_KEYS)}) — an eval's needs belong in its config's "
            "serving: block, not in src/model_profile.py.")
    requirements = {_REQUIREMENT_ALIASES.get(k, k): v for k, v in requirements.items()}
    unknown = set(requirements) - _EVAL_REQUIREMENT_KEYS
    if unknown:
        raise SystemExit(
            f"\nunknown key(s) in this eval's serving: block: {sorted(unknown)}. "
            f"Eval configs declare requirements only ({sorted(_EVAL_REQUIREMENT_KEYS)}); "
            "family facts (verified ceilings, parser names) live in "
            "ModelProfile.serving, src/model_profile.py — an eval cannot set them.")
    window = requirements.get("context_window")
    if not window:
        raise SystemExit(
            "\nthis eval's config declares no serving.context_window — every eval "
            "states the window it runs at (required, no default: the window decides "
            "truncation behaviour, so it is part of the eval's scientific record). "
            "Add a `serving:` section to its configs/eval YAML.")
    # The only hard window limit is the model's TRAINED window: past it there are no
    # trained positions to attend to, and no amount of GPU fixes that. Everything
    # between "what we have booted" and native is a KV-cache question about this
    # particular card, which vLLM answers at startup far more reliably than a table
    # here can — so it is not this function's to refuse. (This check previously used a
    # high-water mark of the largest window we happened to have booted, which refused
    # legitimate requests on absence of evidence.)
    native = facts.get("native_context_window")
    hf_overrides = rope_note = None
    rope = requirements.get("rope_scaling")
    if rope:
        # The deliberate experiment the refusal below names: the eval declares YaRN, its factor
        # and the window the weights were trained at, and every call of the run is served with it
        # (vLLM scales statically, at every length). YaRN only, as the Qwen model cards document.
        rope = dict(rope)
        allowed = {"rope_type", "factor", "original_max_position_embeddings"}
        if set(rope) != allowed or rope["rope_type"] != "yarn":
            raise SystemExit(
                "\nserving.rope_scaling must be exactly {rope_type: yarn, factor, "
                f"original_max_position_embeddings}}; got {rope}."
            )
        factor = float(rope["factor"])
        original = int(rope["original_max_position_embeddings"])
        if native and original > int(native):
            raise SystemExit(
                f"\nserving.rope_scaling.original_max_position_embeddings={original} exceeds "
                f"{base_model}'s native window ({native})."
            )
        native = int(original * factor)
        hf_overrides = {
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": factor,
                "original_max_position_embeddings": original,
            }
        }
        rope_note = (
            f"rope_scaling: YaRN x{factor:g} over {original} trained positions serves {native}, "
            "declared by this eval: a change to the served model at every length."
        )
    if native and int(window) > int(native):
        raise SystemExit(
            f"\nserving.context_window={window} exceeds {base_model}'s native window "
            f"({native} — ModelProfile.serving, src/model_profile.py): the weights have no "
            "trained positions beyond it, so serving there needs explicit rope scaling "
            "and is a deliberate experiment, not a config bump. Lower the eval's window.")
    # The family value is a boot-feasibility CAP (Mamba state slots are preallocated at
    # startup), not a default an eval may exceed. An eval requests `concurrency` — a
    # different key on purpose, so the cap cannot be shadowed even by accident — and may
    # ask for fewer slots (psychosis trades slots for window headroom), never more.
    cap = facts.get("max_num_seqs")
    seqs = requirements.get("concurrency", cap)
    if seqs and cap and int(seqs) > int(cap):
        raise SystemExit(
            f"\nserving.concurrency={seqs} exceeds {base_model}'s verified cap "
            f"({cap} — ModelProfile.serving, src/model_profile.py): Mamba state slots are "
            "preallocated at boot and the arena above the cap does not fit the "
            "reference H100. Request fewer, or verify a larger cap with a live boot.")

    # Tool calls: the EVAL knows it drives a tool, the FAMILY knows which parser reads
    # the syntax its template emits. Neither half is guessable from the other, and the
    # wrong parser is silent — Qwen3.6 emits XML, so `hermes` would have parsed nothing
    # and scored a clean 0% (docs/LOG.md 2026-07-29). No verified parser, no run.
    tool_call_parser = None
    if requirements.get("needs_tool_calls"):
        tool_call_parser = facts.get("tool_call_parser")
        if not tool_call_parser:
            raise SystemExit(
                f"\nthis eval declares serving.needs_tool_calls, but {base_model} has no "
                "verified tool_call_parser (ModelProfile.serving, src/model_profile.py). Serving "
                "it anyway returns tool calls as raw text and every task scores 0 for a "
                "reason indistinguishable from incapability. Verify which of vLLM's "
                "parsers matches this family's chat template, then add it as a fact.")

    # Prefix caching costs throughput, not correctness, so an impossible request is
    # reported rather than fatal. (Qwen3.6 DOES support it on the pinned vLLM 0.26 —
    # docs/LOG.md 2026-08-07 measured ~3.5x generation throughput given KV headroom;
    # the earlier 07-29 "forced off" note was wrong. The fact lives in ModelProfile.)
    # Tri-state, mirroring vLLM's own `--enable-prefix-caching`: True emits the flag, False
    # emits `--no-enable-prefix-caching`, absent emits nothing and vLLM applies its default
    # (on for a plain transformer, OFF for a hybrid family such as Qwen3.6, which 0.26 keeps
    # opt-in). An eval that wants caching therefore has to ask for it.
    warnings = [rope_note] if rope_note else []
    reasoning_prefill = str(requirements.get("reasoning_prefill") or "")
    reasoning_open = facts.get("reasoning_open")
    if reasoning_prefill:
        if mode != "think":
            raise SystemExit(
                f"\nserving.reasoning_prefill is set but {base_model} is served in mode={mode!r}: "
                "only think mode ends its generation prompt inside an open reasoning trace.")
        if reasoning_open is None:
            raise SystemExit(
                f"\nserving.reasoning_prefill is not built for {base_model}: its family states neither a "
                "template prefill (Qwen) nor a checked reasoning header (Muse Glimmer, Gemma 4); see "
                "`reasoning_prefill_open`.")
    first_turn_only = bool(requirements.get("reasoning_prefill_first_turn_only"))
    if first_turn_only and not reasoning_prefill:
        raise SystemExit("\nserving.reasoning_prefill_first_turn_only is set without serving.reasoning_prefill.")
    if first_turn_only and reasoning_open:
        raise SystemExit(
            f"\nserving.reasoning_prefill_first_turn_only is not built for {base_model}: its reasoning "
            "parser is wrapped to put the opener back on every step, so later steps would be misread.")
    request_prefill = bool(requirements.get("request_reasoning_prefill"))
    if request_prefill:
        if mode != "think" or reasoning_prefill:
            raise SystemExit(
                f"\nserving.request_reasoning_prefill needs mode=think (got {mode!r}) and no fixed "
                "serving.reasoning_prefill: both write at the end of the open reasoning trace.")
        if reasoning_open != "":
            raise SystemExit(
                f"\nserving.request_reasoning_prefill is not built for {base_model}: it has only been "
                "built and run for families whose generation prompt ends inside the open trace (Qwen).")
        warnings.append(
            "request_reasoning_prefill: the served template starts a trace from "
            "chat_template_kwargs.reasoning_prefill when a request passes one. That text is in the "
            "PROMPT, not in the returned reasoning.")
    prefix_caching = requirements.get("enable_prefix_caching")
    prefix_caching = None if prefix_caching is None else bool(prefix_caching)
    if prefix_caching and not facts.get("supports_prefix_caching"):
        prefix_caching = False
        warnings.append(
            f"enable_prefix_caching: {base_model} cannot cache prefixes "
            "(supports_prefix_caching is false), so each step re-prefills its whole "
            "context. Throughput only — outputs are unaffected.")

    # Think-mode only, by construction: on a tagless (nothink) stream the parser's
    # "reasoning is at the start" assumption would route the WHOLE answer into the
    # reasoning field. mode=default (full models) also skips it and falls back to
    # client-side splitting — see docs/TODO.md.
    reasoning_parser = facts.get("reasoning_parser") if mode == "think" else None
    reasoning_parser_plugin = None
    if reasoning_prefill:
        if reasoning_open:
            # The header is in the prompt, so a parser that looks for it in the output has to
            # be given it back (`prefill_parser_plugin`); any other parser is unchecked.
            if reasoning_parser not in _HEADER_KEYED_PARSERS:
                raise SystemExit(
                    f"\nserving.reasoning_prefill on {base_model}: no prefill wrapper for reasoning "
                    f"parser {reasoning_parser!r} (known: {sorted(_HEADER_KEYED_PARSERS)}).")
            reasoning_parser, plugin_source = prefill_parser_plugin(
                reasoning_parser, reasoning_open, reasoning_prefill)
            reasoning_parser_plugin = (f"{reasoning_parser}.py", plugin_source)
            returned = "It IS part of the returned reasoning (parser wrapper)."
        else:
            returned = "It is NOT part of the returned reasoning_content."
        which = "the FIRST reasoning trace of each conversation" if first_turn_only else "every reasoning trace"
        warnings.append(
            f"reasoning_prefill: {which} starts from {reasoning_prefill!r}, written into "
            f"the served template. {returned}")

    tools_render = requirements.get("tools_render") or "native"
    if tools_render not in TOOLS_RENDERS:
        raise SystemExit(f"\nserving.tools_render must be one of {TOOLS_RENDERS}, not {tools_render!r}.")
    if tools_render != "native" and (not tool_call_parser or mode == "default"):
        raise SystemExit(
            f"\nserving.tools_render={tools_render} rewrites the pinned template's tool block, so it "
            "needs serving.needs_tool_calls=true and an adapter or model whose mode is pinned "
            f"(think/nothink), not mode={mode!r}.")

    return {
        "tools_render": tools_render,
        "context_window": int(window),
        "max_num_seqs": int(seqs) if seqs else None,
        "reasoning_parser": reasoning_parser,
        "tool_call_parser": tool_call_parser,
        "prefix_caching": prefix_caching,
        "hf_overrides": hf_overrides,
        "reasoning_prefill": reasoning_prefill,
        "reasoning_open": (reasoning_open or "") if reasoning_prefill else "",
        "reasoning_parser_plugin": reasoning_parser_plugin,
        "reasoning_prefill_first_turn_only": first_turn_only,
        "request_prefill": request_prefill,
        "warnings": tuple(warnings),
    }


def local_base_env(environ: Mapping[str, str], which=None, isdir=None) -> dict[str, str]:
    """What a vLLM server started on THIS machine needs in its environment, decided from what the
    machine has rather than from where it is (so a pod driven on the box and a laptop get the
    same rule): without an `nvcc` on PATH flashinfer's JIT sampler cannot compile and the engine
    dies at start-up (2026-11-04: an on-pod `uv run evals --name mask` lost three minutes of
    torch.compile to `/usr/local/cuda/bin/nvcc: not found`), so vLLM's built-in sampler is
    selected; and when the pod boot's weight cache exists it is used rather than re-downloading
    the base model. A value the caller already exported wins. `which`/`isdir` are injectable for
    tests. The SSH executor sets the same two unconditionally (`SshExec.base_env`): there the
    host is known to be a pod."""
    import os
    import shutil

    which = which or shutil.which
    isdir = isdir or os.path.isdir
    env: dict[str, str] = {}
    if "VLLM_USE_FLASHINFER_SAMPLER" not in environ and which("nvcc") is None:
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if "HF_HOME" not in environ and isdir(f"{POD_WORKDIR}/hf"):
        env["HF_HOME"] = f"{POD_WORKDIR}/hf"
    return env


class LocalExec:
    """Run the vLLM server and its file operations on this machine."""

    python_argv = [sys.executable]

    # Where the driver reaches the endpoint. Loopback here; SshExec overrides it
    # with the tunnel's bind address.
    endpoint_host = "127.0.0.1"

    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.proc: subprocess.Popen | None = None

    def write_file(self, name: str, text: str) -> str:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        path = self.work_dir / name
        path.write_text(text)
        return str(path)

    def fetch_adapter(self, hf_path: str, revision: str | None = None) -> str:
        from src.infra.huggingface import hf_snapshot

        return hf_snapshot(hf_path, revision=revision)

    def check_port(self) -> None:
        """Nothing to claim first: this executor's stop only ever ends its own process."""

    def start_server(self, argv: list[str], env_extra: dict) -> None:
        import os

        self.work_dir.mkdir(parents=True, exist_ok=True)
        base = local_base_env(os.environ)
        for k, v in base.items():
            print(f">>> vLLM on this machine: {k}={v} ({'no nvcc on PATH' if k.startswith('VLLM_') else 'pod weight cache present'})", flush=True)
        log = (self.work_dir / "vllm.log").open("a")
        log.write(f"\n=== {' '.join(argv)}\n")
        self.proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                     env=os.environ | base | env_extra)

    def installed_packages(self) -> tuple[str, dict[str, str]]:
        """(where, {name: version}) for the interpreter that runs the server here."""
        out = subprocess.run([*self.python_argv, "-c", _INSTALLED_SNIPPET], capture_output=True,
                             text=True, timeout=120, check=True).stdout
        return f"this machine ({self.python_argv[0]})", _parse_installed(out)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def tail_log(self, n: int = 15) -> str:
        path = self.work_dir / "vllm.log"
        return "\n".join(path.read_text().splitlines()[-n:]) if path.exists() else "(no log)"

    def stop_server(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# A remote host is EITHER an alias from the reader's own ~/.ssh/config OR a literal
# `[user@]address:port`, which is what `uv run runpod up` prints for a fresh pod. Nothing
# here reads or writes an ssh config: that file belongs to the person, and a program
# rewriting blocks in it is editing entries it cannot reason about. Naming a pod is
# theirs to do (by hand, or by asking Claude to add the Host entry); the code only ever
# needs somewhere to connect.
_HOST_PORT = re.compile(r"^(?P<host>[^:/@]+(?:@[^:/]+)?):(?P<port>\d+)$")


def ssh_argv(host: str, identity: str = "") -> tuple[list[str], str]:
    """The `ssh` argv prefix and the hostname to hand it, for an alias or an address:port.

    An alias is passed through untouched, so every option the reader configured applies
    -- including its IdentityFile, which is why `identity` is ignored for one.
    A literal address gets its port as `-p` plus two options that are right for a machine
    that exists for an afternoon: RunPod recycles `ip:port` between pods, so a remembered
    host key turns the next rental into what looks like an attack. Per invocation, never
    written down.
    """
    match = _HOST_PORT.match(host)
    if not match:
        return ["ssh"], host
    argv = ["ssh", "-p", match["port"],
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=/dev/null"]
    if identity:
        # A literal address has no ~/.ssh/config entry, so there is nowhere else for the
        # key to come from: without this, ssh offers only the default-named identities
        # (id_ed25519, id_rsa) and a machine whose key is called anything else gets
        # "Permission denied (publickey)" against a pod that is already billing.
        # IdentitiesOnly stops an agent from offering others first and tripping
        # MaxAuthTries before this one is tried.
        argv += ["-i", str(Path(identity).expanduser()), "-o", "IdentitiesOnly=yes"]
    return argv, match["host"]


def assert_local_port_free(bind: str, port: int) -> None:
    """Refuse a tunnel whose local port another process already holds.

    The forward's port must be OURS before ssh tries it: a port another driver's tunnel holds
    makes ssh print "Address already in use" and carry on with no forward (2026-09-24 —
    ExitOnForwardFailure did not end it), and the health probe then answers from whatever
    server that other tunnel reaches: the wrong pod, silently, unless its model names happen
    to differ. A bind attempt is deterministic.

    The probe sets SO_REUSEADDR, as ssh does for its own forward: a port another process is
    LISTENING on still refuses the bind, and a port whose last listener has just gone does not.
    Without it, connections the old tunnel closed from its side sit in TIME_WAIT on the port for
    tens of seconds, and a restart within a run (a mode change) was refused although ssh would
    have bound it (2027-01-01, competing demands driven from a laptop).
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((bind, port))
        except OSError as e:
            raise RuntimeError(
                f"local port {bind}:{port} is already taken (another eval's tunnel? `lsof -nP "
                f"-iTCP:{port}`) — pass a different --port; the health probe would otherwise "
                f"answer from whatever server that tunnel reaches") from e


class SshExec:
    """Run the vLLM server on a remote GPU host (one `uv run runpod up --eval <eval>
    --target <hf>` leaves ready: a vLLM venv and the weights pulled), with an owned SSH
    tunnel so the driver
    still talks to localhost. `bind` is the local tunnel address — 127.0.0.1 normally; a
    docker-bridge address (e.g. 172.17.0.1) when local containers must reach the endpoint
    (ODCV).

    The host runs vLLM and NOTHING else of this repo's: the eval itself, the judging, the
    HF push and the mode pinning all happen where the driver runs. That is why `POD_VENV`
    is a bare vLLM environment rather than a clone — the pod needs one package, not a
    repository, and the credentials for the rest never leave the driver.
    """

    python_argv = [f"{POD_VENV}/bin/python"]

    # Facts about the pod, not preferences, so they belong to the executor rather than to
    # any caller's env_extra: the boot script pulls weights into HF_HOME (so a serve that
    # looked elsewhere would re-download 55GB), and flashinfer's JIT sampler is disabled
    # because it fails at first-request time rather than at start — see
    # `runpod.bootstrap_script`, which sets the same two for the chat pods.
    base_env = {"HF_HOME": f"{POD_WORKDIR}/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"}

    def __init__(self, host: str, port: int, bind: str = "127.0.0.1",
                 workdir: str = POD_WORKDIR, identity: str = ""):
        self.host = host
        # Private key to authenticate with, for a literal `ip:port`. Empty means "let
        # ssh decide", which is right for an alias and wrong for an address on a machine
        # with no default-named key.
        self.identity = identity
        self.port = port
        self.bind = bind
        # The tunnel binds to `bind`, so that - not "localhost" - is where the
        # endpoint actually answers. With bind=172.17.0.1 (the docker bridge, so
        # ODCV containers can reach it) the tunnel does NOT listen on loopback,
        # and a hardcoded localhost health probe times out against a server that
        # is up and serving. Cost a full ODCV run to find.
        self.endpoint_host = bind
        self.workdir = workdir
        self.remote_dir = f"{workdir}/output/serve"
        self.tunnel: subprocess.Popen | None = None

    def _ssh(self, cmd: str, timeout: int = 240, stdin_text: str | None = None) -> str:
        # Binary pipes preserve uploaded scripts: Windows text-mode stdin translates LF
        # to CRLF. Decode explicitly so non-ASCII or malformed remote logs remain readable
        # without subprocess reader-thread failures under the driver's locale.
        argv, target = ssh_argv(self.host, self.identity)
        # Concurrent OpenSSH children must not contend for an inherited Windows
        # console input handle. Script uploads still get their explicit byte pipe.
        input_options = ({"input": stdin_text.encode("utf-8")} if stdin_text is not None
                         else {"stdin": subprocess.DEVNULL})
        r = subprocess.run([*argv, target, cmd], capture_output=True,
                           timeout=timeout, **input_options)
        stdout = r.stdout.decode("utf-8", errors="replace")
        stderr = r.stderr.decode("utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"ssh {self.host} failed ({r.returncode}): "
                               f"{cmd[:120]} ...\n{stderr[-500:]}")
        return stdout

    def has_env(self) -> bool:
        return self._ssh(f"[ -f {self.workdir}/.env ] && echo yes || echo no").strip() == "yes"

    def push_hf_env(self, local_env: Path) -> None:
        """OPT-IN provisioning (--push-env): write HF_TOKEN, HF_ORG and the W&B trio to the host's .env.

        The server needs exactly one credential — HF_TOKEN, for gated/private weight
        pulls. HF_ORG rides along because it is not one: a TRAINING pod pushes its own
        adapter and resolves the namespace from the host's own environment, and without
        it the upload fail-fasts at the end of the run with nothing to fall back on
        (src.infra.huggingface.hf_org). The W&B variables (`WANDB_API_KEY`,
        `WANDB_PROJECT`, `WANDB_ENTITY`) cross ONLY when set locally: a training run
        whose recipe reports to wandb refuses to start without the key, so a pod that
        will train needs it, and an eval pod ignores it. The rest of the .env
        (OpenRouter, provider API keys) stays local: a rented GPU host is the
        least-trusted machine in the loop, and CLAUDE.md's secrets policy says leaked
        values must be bounded. Never overwrites an existing remote .env.
        """
        # Skip, don't abort. The host having a .env already is the NORMAL case on any
        # relaunch against the same box (a crashed run, a config tweak), and failing the
        # whole eval there — after the weights are already downloaded — is a papercut with
        # no upside. The guarantee that matters is unchanged: an existing remote .env is
        # never overwritten.
        if self.has_env():
            print(f">>> {self.host} already has a .env — leaving it untouched")
            return
        from src.infra.huggingface import hf_org

        local = {}
        for line in local_env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                local[k.strip()] = v.strip()
        token = local.get("HF_TOKEN", "")
        assert token, f"no HF_TOKEN in {local_env}; nothing to push"
        pairs = [f"HF_TOKEN={token}", f"HF_ORG={hf_org()}"]
        pairs += [f"{k}={local[k]}" for k in WANDB_ENV if local.get(k)]
        lines = " ".join(shlex.quote(v) for v in pairs)
        self._ssh(f"umask 077 && mkdir -p {self.workdir} && "
                  rf"printf '%s\n' {lines} > {self.workdir}/.env")
        print(f">>> pushed {' + '.join(p.split('=', 1)[0] for p in pairs)} (and nothing "
              f"else) to {self.host}:{self.workdir}/.env")

    def _with_env(self, cmd: str) -> str:
        """Prefix a remote command with uv's PATH and the host's own .env (never the driver's).

        A fresh SSH shell sources nothing: without this, `uv` (installed to ~/.local/bin)
        is not on PATH and a remote snapshot_download or vLLM launch has no HF_TOKEN even
        when the pod is fully provisioned. Secrets stay machine-local by design.
        """
        return ('export PATH="$HOME/.local/bin:$PATH"; '
                f"set -a; [ -f {self.workdir}/.env ] && . {self.workdir}/.env; set +a; "
                + cmd)

    def check_ready(self) -> None:
        """Fast fail-with-remedy preflight: is this host prepared to serve?

        Checks reachability and the vLLM venv — the two ways a fresh instance fails
        confusingly later, and exactly what `uv run runpod up --eval <eval> --target <hf>`
        leaves behind.
        A host still installing says so in its boot log; this only reports what is there
        now, before any weights move.
        """
        try:
            state = self._ssh(
                f"[ -x {POD_VENV}/bin/python ] && echo VLLM || echo NOVLLM", timeout=20)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            raise SystemExit(
                f"\n--server preflight: cannot reach {self.host} over SSH ({e}).\n"
                "  Check the host is up and the address/port in ~/.ssh/config is current\n"
                "  (RunPod remaps ports across restarts).") from e
        if "NOVLLM" in state:
            raise SystemExit(
                f"\n--server preflight: {self.host} has no vLLM at {POD_VENV}.\n"
                "  Rent a host that serves this target with:\n"
                "    uv run runpod up --name <name> --eval <eval> --target <hf_path>\n"
                "  (installs vLLM and pre-pulls the weights; it starts no server —\n"
                "  run_eval does that). If the pod is still booting, its boot log\n"
                "  (/workspace/boot.log over SSH; `uv run runpod status --pod <id>`) says READY\n"
                "  when the venv is in.")

    def write_file(self, name: str, text: str) -> str:
        """Write a file on the remote host, streaming the payload through STDIN.

        The payload is NOT interpolated into the command line. Doing so silently produced an
        empty file for the ~10KB base64 of a pinned chat template (observed 2026-08-05,
        Windows driver): the ssh call returned 0, wrote nothing, and the failure surfaced
        much later as vLLM refusing a chat-template path that "appears path-like, but doesn't
        exist". The exact truncation point was never pinned down — which is the argument for
        stdin regardless, since it removes command-line length and shell-quoting from the
        picture entirely. The size assertion below turns any future silent write into a loud
        one at the point of failure.
        """
        payload = base64.b64encode(text.encode()).decode()
        path = f"{self.remote_dir}/{name}"
        self._ssh(f"mkdir -p {self.remote_dir} && base64 -d > {shlex.quote(path)}",
                  stdin_text=payload)
        written = self._ssh(f"wc -c < {shlex.quote(path)} 2>/dev/null || echo 0").strip()
        assert int(written or 0) > 0, f"remote write of {path} produced an empty file"
        return path

    def fetch_adapter(self, hf_path: str, revision: str | None = None) -> str:
        # huggingface_hub directly, not src.infra.huggingface: the pod holds no clone to import
        # from. The token comes from the host's own .env via _with_env, which writes it as
        # HF_TOKEN — the one variable a bare snapshot_download reads.
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.base_env.items())
        out = self._ssh(self._with_env(
            f"{env} {POD_VENV}/bin/python -c "
            f"\"from huggingface_hub import snapshot_download; "
            f"print(snapshot_download('{hf_path}', revision={revision!r}))\""), timeout=1800)
        return out.strip().splitlines()[-1]

    def check_port(self) -> None:
        """Refuse a taken local port BEFORE anything reaches the host.

        A first serve stops whatever vLLM the host runs (`stop_server` is a host-wide pkill,
        there to clear a dead run's leftover server) and then launches its own. When the
        local port is taken, the usual cause is another eval still driving that same host
        through it, and that pkill would kill its server mid-run: on 2026-11-17 a stray
        second launch failed on the port check in start_server only AFTER the pkill, and both
        live runs lost their model. Only checked while this executor holds no tunnel; a
        restart within a run stops its own tunnel first and start_server checks again.
        """
        if self.tunnel is None:
            assert_local_port_free(self.bind, self.port)

    def start_server(self, argv: list[str], env_extra: dict) -> None:
        # nohup-ing the command INLINE over ssh keeps the channel open until the ssh
        # client times out (CLAUDE.md gotcha 8 — observed twice this migration). The
        # pattern that returns instantly is nohup-ing a SCRIPT, so write one and launch it.
        env = " ".join(f"export {k}={shlex.quote(v)};"
                       for k, v in (self.base_env | env_extra).items())
        cmd = " ".join(shlex.quote(a) for a in argv)
        script = self.write_file("launch_vllm.sh",
                                 f"#!/bin/bash\ncd {self.workdir}\n{env}\nexec {cmd}\n")
        try:
            self._ssh(self._with_env(
                f"nohup bash {script} >> {self.remote_dir}/vllm.log 2>&1 < /dev/null & "
                f"echo started"), timeout=60)
        except subprocess.TimeoutExpired:
            # Dispatch is ambiguous: the remote server may already be loading.
            # Never reissue the launch. Establish the tunnel and let the bounded
            # readiness check determine whether that original process came up.
            print("!!! SSH launch acknowledgement timed out; checking the original "
                  "server through its health endpoint without relaunching", flush=True)
        argv, target = ssh_argv(self.host, self.identity)
        # The port is checked by binding it, not by trusting ssh to refuse it: see
        # assert_local_port_free. ExitOnForwardFailure stays as a second line.
        assert_local_port_free(self.bind, self.port)
        self.tunnel = subprocess.Popen(
            [*argv, "-o", "ExitOnForwardFailure=yes", "-N",
             "-L", f"{self.bind}:{self.port}:localhost:{self.port}", target])

    def tunnel_failure(self) -> str | None:
        """Why the tunnel is gone, or None while it runs (or before it was started)."""
        if self.tunnel is None or self.tunnel.poll() is None:
            return None
        return (f"ssh tunnel to {self.host} exited ({self.tunnel.returncode}): the local forward "
                f"{self.bind}:{self.port} could not be bound or was lost — another eval's tunnel "
                f"probably holds the port; pass a different --port")

    def installed_packages(self) -> tuple[str, dict[str, str]]:
        """(where, {name: version}) for the pod venv that runs the server."""
        out = self._ssh(f"{POD_VENV}/bin/python -c {shlex.quote(_INSTALLED_SNIPPET)}", timeout=120)
        return f"{self.host}:{POD_VENV}", _parse_installed(out)

    def alive(self) -> bool:
        if self.tunnel_failure():
            return False
        # Transport failure is unknown liveness, not proof the process exited.
        return self._ssh(f"pgrep -f '{_SERVER_PATTERN}' >/dev/null && echo up || echo down",
                         timeout=10).strip().endswith("up")

    def tail_log(self, n: int = 15) -> str:
        failure = self.tunnel_failure()
        if failure:
            return failure
        try:
            return self._ssh(f"tail -n {n} {self.remote_dir}/vllm.log 2>/dev/null")
        except RuntimeError as e:
            return f"(could not read remote log: {e})"

    def stop_server(self) -> None:
        try:
            self._ssh(f"pkill -f '{_SERVER_PATTERN}' || true")
        except RuntimeError:
            pass
        if self.tunnel is not None:
            self.tunnel.terminate()
            # Wait for it to go: a restart within a run (a mode change) binds the same local port
            # again seconds later, and `assert_local_port_free` must not race the old listener.
            try:
                self.tunnel.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.tunnel.kill()
                self.tunnel.wait(timeout=5)
            self.tunnel = None


class VllmServer:
    """One vLLM OpenAI server — local subprocess or remote over SSH — restarted only when
    base model or mode changes. Consecutive targets sharing base+mode reuse the running
    server: a new adapter is attached with vLLM's runtime LoRA-load endpoint.

    `serve_requirements` is the eval config's `serving:` block — what that eval NEEDS,
    never what the family provides. It is validated against the family's facts by
    plan_serving and layered over nothing; see that function for the split.
    """

    def __init__(self, work_dir: Path, port: int = 8000, executor=None,
                 serve_requirements: dict | None = None, on_release=None):
        self.port = port
        self.serve_requirements = serve_requirements or {}
        self.executor = executor if executor is not None else LocalExec(work_dir)
        self.base_model: str | None = None
        self.mode: str | None = None
        self.base_revision: str | None = None
        self.running = False
        self._loaded_loras: set[str] = set()
        # `on_release`: what owns the GPU host beyond this server (run_eval's pod lifecycle
        # under --terminate-pod). Called once, from `release()`, after the server is stopped.
        self.on_release = on_release
        self.released = False
        # What the serving interpreter held when the server last started (`serving_env_record`);
        # None until a server has started -- an API, Tinker or answers target never sets it.
        self.serving_env: dict | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.executor.endpoint_host}:{self.port}/v1"

    def ensure(self, spec: TargetSpec) -> ServedTarget:
        """Return a lazy handle for `spec`; nothing is served until base_url is touched."""
        return ServedTarget(spec=spec, server=self)

    def serve(self, spec: TargetSpec) -> str:
        """Serve `spec` now, reusing the live server when base model + mode are unchanged.

        Returns:
            The OpenAI-compatible base URL.
        """
        # Before the stop below, which on a remote host kills every vLLM there: see
        # SshExec.check_port.
        self.executor.check_port()
        adapter_dir = (self.executor.fetch_adapter(spec.hf_path, spec.revision)
                       if spec.adapter else None)
        # A different base COMMIT is a different base: two adapters trained against
        # different revisions of one model id must not share a server by LoRA swap.
        if (not self.running or self.base_model != spec.base_model
                or self.base_revision != spec.base_revision or self.mode != spec.mode):
            self.stop()
            self._start(spec, adapter_dir)
        elif spec.adapter and spec.model_key not in self._loaded_loras:
            assert adapter_dir is not None
            self._load_lora(spec, adapter_dir)
        return self.base_url

    def _pinned_template_path(self, base_model: str, mode: str, revision: str | None = None,
                              tools_render: str = "native", edits: tuple = (),
                              reasoning_prefill: str = "", reasoning_open: str = "",
                              first_turn_only: bool = False,
                              request_prefill: bool = False) -> str | None:
        if mode == "default" and not edits:
            return None
        rev = {"revision": revision} if revision else {}
        with open(hf_download(base_model, "tokenizer_config.json", **rev), encoding="utf-8") as f:
            template = json.load(f).get("chat_template")
        if template is None:
            # Newer repos keep the template only in chat_template.jinja (Qwen3.6-27B from
            # 8f33b989, 2026-11-07); transformers reads that file when the key is absent.
            with open(hf_download(base_model, "chat_template.jinja", **rev), encoding="utf-8") as f:
                template = f.read()
        if tools_render == "prose":
            assert not reasoning_prefill, "serving.reasoning_prefill with tools_render=prose is unbuilt"
            return self.executor.write_file(f"chat_template_{mode}_prose_tools.jinja",
                                            pin_template(prose_tools_template(template), mode, edits))
        return self.executor.write_file(
            f"chat_template_{mode}{'_prefill' if (reasoning_prefill or request_prefill) else ''}.jinja",
            pin_template(template, mode, edits, reasoning_prefill, reasoning_open,
                         first_turn_only=first_turn_only, request_prefill=request_prefill))

    def _start(self, spec: TargetSpec, adapter_dir: str | None) -> None:
        # Facts come from two places, both authoritative and neither overridable: the
        # family's measured/architectural profile, and the model's own config.json.
        facts = dict(serving_params(spec.base_model),
                     native_context_window=native_context_window(spec.base_model, spec.base_revision),
                     reasoning_open=reasoning_prefill_open(spec.base_model))
        requirements, dropped = stage_requirements(self.serve_requirements, spec)
        if dropped:
            print(f"!!! {spec.mode} stage of this run is served without {', '.join(dropped)}: "
                  "a reasoning prefill needs think mode's open trace.")
        plan = plan_serving(facts, requirements, spec.base_model, spec.mode)
        for warning in plan["warnings"]:
            print(f"!!! {warning}")
        argv = self.executor.python_argv + [
            "-m", "vllm.entrypoints.openai.api_server",
            "--model", spec.base_model, "--served-model-name", "base",
            # The base at the commit this arm was trained against (or, for a full model,
            # resolved to) — never whatever the base repo's head happens to be today.
            *(["--revision", spec.base_revision] if spec.base_revision else []),
            "--dtype", "bfloat16",
            "--max-model-len", str(plan["context_window"]),
            "--gpu-memory-utilization", "0.94",
            "--port", str(self.port)]
        # Every decision below was made in plan_serving; this is translation only. Adding
        # an `if` here would put a second decision-maker back in the loop — the thing the
        # facts/requirements split exists to prevent.
        if plan["max_num_seqs"]:
            argv += ["--max-num-seqs", str(plan["max_num_seqs"])]
        if plan["reasoning_parser_plugin"]:
            argv += ["--reasoning-parser-plugin", self.executor.write_file(*plan["reasoning_parser_plugin"])]
        if plan["reasoning_parser"]:
            argv += ["--reasoning-parser", plan["reasoning_parser"]]
        if plan["tool_call_parser"]:
            argv += ["--enable-auto-tool-choice",
                     "--tool-call-parser", plan["tool_call_parser"]]
        if plan["prefix_caching"] is True:
            argv += ["--enable-prefix-caching"]
        elif plan["prefix_caching"] is False:
            argv += ["--no-enable-prefix-caching"]
        if plan.get("hf_overrides"):
            argv += ["--hf-overrides", json.dumps(plan["hf_overrides"])]
        template = self._pinned_template_path(spec.base_model, spec.mode, spec.base_revision,
                                              **({"tools_render": plan["tools_render"]}
                                                 if plan["tools_render"] != "native" else {}),
                                              **({"edits": spec.template_edits} if getattr(spec, "template_edits", ()) else {}),
                                              **({"reasoning_prefill": plan["reasoning_prefill"],
                                                  "reasoning_open": plan["reasoning_open"],
                                                  "first_turn_only": plan["reasoning_prefill_first_turn_only"]}
                                                 if plan["reasoning_prefill"] else {}),
                                              **({"request_prefill": True}
                                                 if plan["request_prefill"] else {}))
        if template:
            argv += ["--chat-template", template]
        if spec.adapter:
            argv += [
                "--enable-lora",
                "--max-lora-rank",
                str(max(spec.lora_rank or 32, 32)),
                # Two adapter SLOTS, not one: vLLM's default schedules one LoRA per
                # batch, so an eval that seats two adapters at once (the Colosseum
                # mixed teams, via ServedTarget.sibling) had every request for the
                # second adapter deferred until the first's drained — observed
                # 2026-09-04 as 2 running / 13 deferred at 13% KV use and 75 tok/s.
                # A second slot costs one rank-64 adapter's weights and nothing else.
                "--max-loras",
                "2",
                "--lora-modules",
                f"{spec.model_key}={adapter_dir}",
            ]
        self.executor.start_server(argv, {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"})
        self.base_model, self.mode, self.running = spec.base_model, spec.mode, True
        self.base_revision = spec.base_revision
        self._loaded_loras = {spec.model_key} if spec.adapter else set()
        self._wait_healthy()
        self.serving_env = serving_env_record(*self.executor.installed_packages())
        n = len(self.serving_env["differs"])
        print(f">>> serving env at {self.serving_env['where']}: {len(self.serving_env['packages'])} packages, "
              + ("as locked in uv.lock" if not n else
                 f"{n} not as locked in uv.lock (recorded in run_meta.serving_env)"),
              flush=True)

    def _wait_healthy(self) -> None:
        deadline = time.time() + _HEALTH_TIMEOUT_S
        url = f"http://{self.executor.endpoint_host}:{self.port}/health"
        while time.time() < deadline:
            try:
                if requests.get(url, timeout=5).status_code == 200:
                    return
            except requests.RequestException:
                pass
            try:
                alive = self.executor.alive()
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                print(f"!!! Server process probe unavailable ({type(exc).__name__}); "
                      "retrying readiness within the existing deadline", flush=True)
            else:
                if not alive:
                    raise RuntimeError(f"vLLM exited; last log lines:\n{self.executor.tail_log()}")
            time.sleep(5)
        raise TimeoutError(f"vLLM not healthy after {_HEALTH_TIMEOUT_S}s; last log lines:\n"
                           f"{self.executor.tail_log()}")

    def _load_lora(self, spec: TargetSpec, adapter_dir: str) -> None:
        r = requests.post(f"{self.base_url}/load_lora_adapter",
                          json={"lora_name": spec.model_key, "lora_path": adapter_dir},
                          timeout=120)
        if r.status_code != 200:
            # Older vLLM or endpoint disabled: fall back to a cold restart with the adapter.
            self.stop()
            self._start(spec, adapter_dir)
            return
        self._loaded_loras.add(spec.model_key)

    def stop(self) -> None:
        if self.released:
            return  # the host is gone; there is nothing left to stop
        self.executor.stop_server()
        self.base_model = self.mode = self.base_revision = None
        self.running = False
        self._loaded_loras = set()

    def release(self) -> None:
        """Give the GPU back NOW: stop the server and, when the invocation owns the host
        (`on_release`), terminate it. Idempotent; a later `stop()` is a no-op. An eval calls
        this the moment its remaining work no longer needs the model (MASK before a batch
        judge wait) so the host is not billed for a wait it plays no part in."""
        if self.released:
            return
        self.stop()
        self.released = True
        if self.on_release is not None:
            self.on_release()
