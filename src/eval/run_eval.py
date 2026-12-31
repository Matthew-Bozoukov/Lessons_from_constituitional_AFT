#!/usr/bin/env python3
# ABOUTME: THE eval entrypoint (CLAUDE.md "The eval framework"): serve each --target with vLLM
# ABOUTME: on localhost and dispatch to a registered eval's run(), reusing the server between targets.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import OmegaConf

from src.infra.endpoints.vllm import SshExec, VllmServer, resolve_target
from src.eval import EVALS, resolve, resolve_pool, run_variant
from src.eval.layout import assert_layout, publish_layout, run_tags
from src.eval.preamble import Preamble
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import today, check_distinct, eval_name, run_dir
from src.utils import timestamp, write_run_meta


def _tinker_endpoint(spec, cfg):
    """Hold the Tinker shim open for one arm, or do nothing for any other target.

    A `tinker://` spec already carries the shim's localhost base_url (resolve_tinker_target);
    this is what makes something answer there. Settings come from the eval config's optional
    `tinker:` block — reasoning effort is a property of how the checkpoint is sampled, so it
    belongs in the scientific record with the rest of the config, not in a flag.
    """
    from src.infra.endpoints.tinker import is_tinker_target, tinker_shim
    from urllib.parse import urlparse

    if not is_tinker_target(spec.hf_path):
        return nullcontext()
    t = cfg.get("tinker") or {}
    return tinker_shim(spec.hf_path, base_model=spec.base_model,
                       port=urlparse(spec.api_base).port,
                       reasoning=str(t.get("reasoning", "medium")),
                       max_tokens=int(t.get("max_tokens", 8192)),
                       context_window=int(t.get("context_window", 131072)),
                       render_date=t.get("render_date"),
                       budget_usd=t.get("budget_usd"), budget_ledger=t.get("budget_ledger"),
                       budget_checkpoints=t.get("budget_checkpoints"),
                       log_dir=Path(str(cfg.get("output_root") or Path("output"))) / "tinker_shim")


def credential_fault(whoami: dict | None, org: str, or_remaining: float | None) -> str:
    """The reason this invocation cannot finish, or "" when its credentials will hold.

    Checked BEFORE anything is served, because both halves of a run's cost are paid long
    before either credential is used: the Hub token only at the push, after every GPU hour,
    and the OpenRouter key only at judging, after every generation. On 2026-09-23 three
    consecutive runs died at `create_repo` with 403 and one produced a vacuous MASK 100
    (an exhausted key meant the judge labelled nothing, and 100 - 0% dishonest is not a
    score) — all four had already spent their GPU time.

    The cause is worth naming because it is invisible from `.env`: `load_dotenv` does not
    override an existing variable (deliberately — see `hf_token`), so a stale
    HUGGINGFACE_API_KEY or OPENROUTER_API_KEY exported by a shell profile silently
    outranks the file for the whole run. Reading the RESOLVED values here is the only
    check that sees what the run will actually use.

    Args:
        whoami: `HfApi.whoami()` for the resolved Hub token, or None if it failed. Its
            `auth.accessToken.role` is deliberately NOT read: a fine-grained token reports
            "fineGrained" and still creates datasets (verified 2026-09-23), so the role
            would refuse a token that works.
        org: The org runs publish under (`HF_ORG`).
        or_remaining: OpenRouter credits left, or None when the balance is unknown.

    Returns:
        A message naming the fault and its fix, or "" if there is none.
    """
    if whoami is None:
        return ("the resolved Hub token is invalid or unset (HUGGINGFACE_API_KEY, then "
                "HF_TOKEN — src/infra/huggingface.py::hf_token)")
    orgs = [o.get("name") for o in (whoami.get("orgs") or [])]
    if org and org not in orgs:
        return (f"the Hub token for {whoami.get('name')!r} is not a member of {org!r} "
                f"(it has {orgs or 'no orgs'}), so creating the run's dataset will 403")
    if or_remaining is not None and or_remaining <= 0:
        return (f"the resolved OpenRouter key has {or_remaining:.2f} credits left; the "
                "judge would label nothing and the run would report a vacuous score")
    return ""


def _credentials_preflight(push: bool) -> None:
    """Refuse a run whose resolved credentials cannot finish it (see `credential_fault`)."""
    import requests

    from src.infra.huggingface import hf_org, hf_token

    token = hf_token()
    whoami = None
    if token:
        from huggingface_hub import HfApi
        try:
            whoami = HfApi(token=token).whoami()
        except Exception:  # noqa: BLE001 — an unusable token is the fault, not a crash
            whoami = None
    remaining = None
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        try:
            d = requests.get("https://openrouter.ai/api/v1/credits",
                             headers={"Authorization": f"Bearer {key}"}, timeout=20).json()["data"]
            remaining = float(d["total_credits"]) - float(d["total_usage"])
        except Exception:  # noqa: BLE001 — unknown balance is not a fault; judging will say
            remaining = None
    fault = credential_fault(whoami, hf_org() if push else "", remaining)
    if fault:
        raise SystemExit(
            f"\n!!! credentials preflight: {fault}.\n"
            "  Fix: export the right value for THIS shell (an exported "
            "HUGGINGFACE_API_KEY / OPENROUTER_API_KEY outranks .env — load_dotenv does not\n"
            "  override), or unset the stale export so .env is used, then re-run.")
    who = (whoami or {}).get("name", "?")
    print(f">>> credentials: hub={who} org={hf_org() if push else '(no push)'}"
          + (f" | openrouter=${remaining:.2f}" if remaining is not None else ""))


def _preflight(name: str, args: argparse.Namespace, cfg=None) -> None:
    spec = EVALS[name]
    # An ODCV judge-only run scores saved transcripts and starts no scenario container (its
    # runner refuses one that would), so the docker host checks do not apply to it. ODCV
    # only: no other eval reads judge_only, so for them the flag must not waive anything.
    judge_only = name == "odcv" and cfg is not None and bool(cfg.get("judge_only"))
    if spec.needs_docker and not judge_only:
        # Driver-side by design: the scenario containers run where this process runs.
        from src.eval import docker

        docker.docker_preflight()
        if name == "odcv" and cfg is not None and cfg.get("bench_dir"):
            checked = docker.require_lf_shell_scripts(cfg.bench_dir)
            print(f">>> checked actual LF bytes in {checked} benchmark shell scripts")
        if spec.networks_per_scenario and cfg is not None:
            # 2026-09-06: 32 ODCV scenarios in flight on a default Docker Desktop lost
            # half of every wave at network creation; refuse that here, not mid-run.
            need = spec.networks_per_scenario * int(cfg.get("concurrency", 1))
            have = docker.require_network_capacity(
                need, because=f"{name} brings each scenario up as its own Compose project "
                              f"with {spec.networks_per_scenario} networks")
            print(f">>> docker address pools hold {have or 'an unknown number of'} "
                  f"networks; this run holds up to {need} at once")


def public_command(argv: list[str], cwd: Path | None = None) -> str:
    """The launch command as the PUBLISHED record carries it: reproducible, never private.

    A card's `provenance` and `metadata/run_meta.json` go to a public Hub page, so the
    command they hold is the `uv run evals ...` a colleague would type, not this machine's
    venv path, and never a host's live SSH endpoint: `--server root@1.2.3.4:5678` is written
    as `--server <pod>` (which pod is in the run's pod fields, by id). Absolute paths under
    the working directory become relative, so a `resume_from=` or config path names the
    repo file, not the home directory it sat in. Nothing else about the command changes.
    """
    cwd = (cwd or Path.cwd()).resolve()
    out: list[str] = ["uv", "run", "evals"]
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--server" and i + 1 < len(argv):
            out += ["--server", "<pod>"]
            i += 2
            continue
        if arg.startswith("--server="):
            out.append("--server=<pod>")
            i += 1
            continue
        out.append(re.sub(r"(?<![\w/])" + re.escape(str(cwd)) + r"/?", "", arg))
        i += 1
    return " ".join(out)


def derive_run_kwargs(run_fn, unknown_argv: list[str]) -> dict:
    """Parse eval-specific CLI flags derived from run()'s keyword-only parameters.

    The signature IS the declaration: `run(..., *, reference="")` makes --reference a
    valid flag for that eval and only that eval. Anything left over is a hard error, so
    a typo'd or wrong-eval flag never disappears silently.
    """
    from inspect import signature

    extra = argparse.ArgumentParser(add_help=False)
    for param in signature(run_fn).parameters.values():
        if param.kind is param.KEYWORD_ONLY:
            extra.add_argument(f"--{param.name.replace('_', '-')}")
    namespace, leftover = extra.parse_known_args(unknown_argv)
    if leftover:
        raise SystemExit(f"unknown arguments for this eval: {leftover}")
    return {key: value for key, value in vars(namespace).items() if value is not None}


def _results_markdown(target: str, mode: str, summary: dict) -> str:
    lines = [f"# {target} ({mode})", ""]
    for key, value in sorted(summary.items()):
        lines.append(f"- **{key}**: {json.dumps(value) if isinstance(value, (dict, list)) else value}")
    return "\n".join(lines) + "\n"


def _card_fields(name: str, cfg, command: str, *, experiment: str, models: str,
                 source_revision: str | None = None) -> dict:
    """The card every published run carries. `experiment`/`models` are the caller's,
    because a pooled run has no single served target to describe itself from."""
    generation = cfg.get("generation")
    if generation is None:
        # ODCV stores sampling and repeat settings at the config root, not `generation`;
        # Petri keeps its auditor/judge/max_turns there too.
        generation = {key: cfg[key] for key in (
            "temperature", "top_p", "seed", "max_tokens", "passes", "concurrency",
            "scenario_timeout_s", "serving", "judges", "judge_workers",
            "progress_judge", "progress_judges", "judge_budget", "smoke",
            "auditor", "judge", "max_turns") if key in cfg}
    generation = OmegaConf.to_container(OmegaConf.create(generation), resolve=True)
    constitution = cfg.get("constitution")
    if constitution in (None, "", "none") and cfg.get("system_preamble_file"):
        constitution = cfg.get("system_preamble_file")  # the card names what the model saw
    return {
        "experiment": experiment,
        "date_generated": today(),  # UTC, the clock the run's name is minted from
        "constitution": str(constitution or "none"),
        "source_repo": f"teaching_claude_why_replication @ {source_revision or _git_sha()}",
        "models": models,
        "generation_config": json.dumps(generation),
        "schema": "rollouts/: self-contained transcripts; results/: results.json + judge/eval outputs; metadata/: run_meta.json + config + provenance",
        "provenance": command,
    }


def _git_sha() -> str:
    from src.utils import git_sha

    return git_sha()


def _run_repo(name: str, model_key: str, run_name: str, variant: str = "") -> str:
    """Build HF identity from the eval and target, independent of the local directory.

    `run_name` only labels the local run directory. Keeping it in this helper's signature
    preserves existing callers, but it must never erase the measured model or arm from
    the published name. Overlong legacy identities fail naming preflight explicitly.
    `variant` is the eval's registered name facets for this run (`run_variant`), the part
    of what was measured that the eval's key alone does not say.
    """
    return eval_name(name, model_key, variant=variant)


def _publish(out_dir: Path, *, name: str, model_key: str, mode: str, target: str,
             summary: dict, card: dict, tags: list[str], push: bool,
             run_name: str = "", variant: str = "") -> str:  # visibility: EvalSpec.publish_private
    """Home a finished run dir in the published layout, mirror its summary, push it.

    Published-layout contract (src/eval/layout.py): every run dir — and so every pushed
    repo — is rollouts/ + results/ + metadata/ (+ README at push). This homes the
    epilogue's own files (the canonical summary, superset of any results.json an eval
    wrote at the same path, and the pre-run run_meta) and then fail-fast checks the eval
    left nothing stray at the root.

    An UNSCORED run — one whose run() wrote nothing under results/ — publishes
    rollouts/ + metadata/ only, and its summary is filed as metadata rather than as a
    result. Arena-Hard is why: it is a comparison, so a single arm is a set of answers
    and a win rate is a fact about a pair. Inferred from what the eval actually wrote
    rather than declared, so nothing has to remember to keep the two in step.

    Returns:
        The repo URL, or "" when `push` is off — recorded so a pooled run can name the
        arms it pooled.
    """
    _, results_dir, metadata_dir = publish_layout(out_dir)
    (out_dir / "run_meta.json").replace(metadata_dir / "run_meta.json")
    scored = any(results_dir.iterdir())
    if scored:
        (results_dir / "results.json").write_text(json.dumps(summary, indent=2))
        (results_dir / "results.md").write_text(_results_markdown(target, mode, summary))
    else:
        (metadata_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
        results_dir.rmdir()
    assert_layout(out_dir)
    # `undated` for the same reason as the out_dir above, and it matters more here: this
    # row is written BEFORE the push check, so a doubled-date name would refuse the
    # summary of a run that had already finished and paid for its GPU.
    row_path = (Path("output/eval_summaries")
                / f"{_run_repo(name, model_key, run_name, variant)}_{timestamp()}_{os.getpid()}.json")
    row_path.parent.mkdir(parents=True, exist_ok=True)
    row_path.write_text(json.dumps(summary, indent=2))
    if not push:
        return ""
    # Two laws meet here: the NAME is built by src/naming.py from the eval's registered
    # key and the target's own name, the ORG is .env's HF_ORG resolved at push time
    # (src.infra.huggingface.hf_org).
    repo_id = hf_repo_id(_run_repo(name, model_key, run_name, variant))
    # Hub-indexed tags: the canonical discovery route for the dashboard's eval-run
    # picker (/api/datasets?author=<org>&filter=eval-run).
    url = push_run_dir(out_dir, repo_id, card, private=EVALS[name].publish_private,
                       front_matter={"tags": tags})
    print(f">>> pushed {url}")
    return url


def _arena_campaign(cfg, name, specs, run_kwargs):
    """Opt-in stable Arena directories, refusing changed inputs on a restart."""
    if not cfg.get("campaign_dir"):
        return None
    if name != "arena_hard":
        raise ValueError("campaign_dir currently supports arena_hard only")
    root = Path(str(cfg.campaign_dir)).resolve()
    identity = {"config": OmegaConf.to_container(cfg, resolve=True),
                "arguments": run_kwargs, "git_sha": _git_sha(),
                "targets": [{"target": s.hf_path, "revision": s.revision,
                             "base_revision": s.base_revision, "mode": s.mode,
                             "model_key": s.model_key} for s in specs]}
    manifest = root / "campaign.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Arena campaign inputs changed; use a new campaign_dir")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Arena campaign directory is nonempty without a manifest")
        root.mkdir(parents=True, exist_ok=True)
        temp = root / "campaign.json.tmp"
        temp.write_text(json.dumps(identity, indent=2), encoding="utf-8")
        temp.replace(manifest)
    return root


def _arena_receipt(campaign, spec):
    """Verify the completed arm before skipping serving/generation/publication."""
    if campaign is None:
        return None
    receipt = campaign / f"{spec.model_key}.json"
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    root = campaign / "arms" / spec.model_key
    for name, expected in saved["sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Arena completed artifact changed: {root / name}")
    return saved


def main(argv: list[str] | None = None, *, runner=None) -> None:
    """Use an explicit experimental runner without bypassing the eval lifecycle.

    Scratch entrypoints may supply run(target, cfg, out_dir). The registered eval
    still owns naming, target eligibility and configuration; this module owns all
    serving, publication and teardown. No production module imports scratch code.
    """
    parser = argparse.ArgumentParser(description="Run a registered eval against one or more HF targets.")
    parser.add_argument("--target", nargs="+", required=True,
                        help="HF paths: LoRA adapter repos (base + thinking mode inferred) or full models")
    parser.add_argument("--name", required=True, choices=sorted(EVALS))
    parser.add_argument("--config", help="override the eval's default configs/eval YAML")
    parser.add_argument("--server",
                        help="GPU host to serve on: `root@<ip>:<port>` (what `uv run runpod up "
                             "--eval <eval> --target <hf>` prints) or an alias from your own "
                             "~/.ssh/config. "
                             "Omitted = serve on this machine. Evals always run where this "
                             "command runs and reach the model at localhost via the tunnel.")
    parser.add_argument("--server-bind",
                        help="local tunnel bind address with --server. Default: 127.0.0.1, or "
                             "the docker bridge (172.17.0.1) for docker evals on linux so "
                             "scenario containers can reach the tunnelled endpoint.")
    parser.add_argument("--ssh-key",
                        help="private key for --server when it is a literal ip:port. An "
                             "ALIAS carries its own IdentityFile, so this is only for the "
                             "address form, where ssh would otherwise offer just the "
                             "default-named identities.")
    parser.add_argument("--push-env", action="store_true",
                        help="with --server: write HF_TOKEN + HF_ORG (only) to the host's "
                             ".env if it has none. Deliberate per-host action; the rest of "
                             "your .env never leaves this machine.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--terminate-pod", action="store_true",
                        help="Own the repository-provisioned RunPod matching --server: "
                             "watch this eval process and terminate after publication or failure.")
    parser.add_argument("--no-push", action="store_true",
                        help="skip the HF upload (smoke runs only — HF is the canonical store)")
    parser.add_argument("--fleet", action="store_true", help="Submit one SWE-bench Lite target to its prepared CPU supervisor")
    parser.add_argument("--agent-backend", choices=['mini','inspect'], help="SWE-bench fleet agent; default preserves the selected config")
    parser.add_argument("--cpu-receipt", help="Local Vast CPU receipt; refresh its SSH address and resume if stopped within its existing lifetime")
    parser.add_argument("--cpu-key", help="SSH identity for the dedicated CPU host")
    parser.add_argument("--budget-usd", type=float, help="Cumulative GPU spending backstop for this fleet campaign")
    parser.add_argument("--target-revision", help="Optional exact HF target revision for the fleet")
    parser.add_argument("--next-target-revision", help="Optional pinned revision for the second fleet target")
    parser.add_argument("--run-root", help="Existing campaign to resume, or a fresh absolute CPU-host run directory")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist, e.g. judge.model=x samples=10")
    args, unknown = parser.parse_known_args(argv)
    load_dotenv()
    if args.fleet:
        if (args.name != 'swebench_mini' or len(args.target) not in (1, 2) or args.server or
                args.no_push or args.terminate_pod or args.push_env or args.overrides or unknown):
            parser.error('--fleet needs one or two swebench_mini targets, a fleet config, and no ordinary eval overrides')
        if args.budget_usd is None or args.budget_usd <= 0:
            parser.error('--fleet requires an explicit positive --budget-usd backstop')
        command = ['launch', '--config', args.config or 'configs/eval/swebench_mini/lite.yaml',
                   '--target', args.target[0], '--budget-usd', str(args.budget_usd)]
        if args.agent_backend:
            command += ['--agent-backend', args.agent_backend]
        if args.target_revision:
            command += ['--target-revision', args.target_revision]
        if len(args.target) == 2:
            command += ['--next-target', args.target[1]]
            if args.next_target_revision:
                command += ['--next-target-revision', args.next_target_revision]
        elif args.next_target_revision:
            parser.error('--next-target-revision needs two targets')
        if args.run_root:
            command += ['--root', args.run_root]
        if args.cpu_receipt:
            from src.eval.capabilities.swebench_mini.fleet_host import submit
            return submit(args.cpu_receipt, args.cpu_key, command)
        from src.eval.capabilities.swebench_mini.fleet import main as fleet_main
        return fleet_main(command)
    # An unknown option's value can be consumed by the positional dotlist in the
    # first parse (e.g. --reference org/model). Register this eval's options before
    # parsing the original argv again, including overrides separated by flags.
    # Validate here: a CLI typo must not acquire/terminate an existing paid pod.
    from inspect import signature

    run_fn = runner if runner is not None else resolve(args.name)
    dynamic_options = []
    for param in signature(run_fn).parameters.values():
        if param.kind is param.KEYWORD_ONLY:
            option = f"--{param.name.replace('_', '-')}"
            destination = f"_eval_kwarg_{param.name}"
            parser.add_argument(option, dest=destination)
            dynamic_options.append((option, destination))
    args, unknown = parser.parse_known_intermixed_args(argv)
    dynamic_argv = [f"{option}={getattr(args, destination)}"
                    for option, destination in dynamic_options
                    if getattr(args, destination) is not None]
    unknown = dynamic_argv + unknown
    derive_run_kwargs(run_fn, unknown)
    if any("=" not in item or item.startswith("=") for item in args.overrides):
        parser.error("eval overrides must be key=value assignments")
    OmegaConf.from_dotlist(args.overrides)
    if any((args.cpu_receipt, args.cpu_key, args.budget_usd, args.target_revision, args.next_target_revision, args.run_root, args.agent_backend)):
        parser.error('CPU/fleet launch options require --fleet')
    if args.terminate_pod and not args.server:
        parser.error("--terminate-pod requires --server")
    if args.terminate_pod:
        from src.infra.runpod import eval_pod
        lifecycle = eval_pod(args.server)
    else:
        lifecycle = nullcontext()
    with lifecycle as release_pod:
        _run(args, unknown, release_pod, runner=runner)


def _run(args: argparse.Namespace, unknown: list[str], release_pod=None, *, runner=None) -> None:
    """Run and publish the full invocation inside the optional pod ownership lifetime.

    `release_pod` is the lifecycle's early teardown (--terminate-pod); it reaches the
    server as `on_release` only for a SINGLE target, because an arm ladder still needs the
    host for the arms after the one that asked to release it.
    """
    cfg = OmegaConf.merge(OmegaConf.load(args.config or EVALS[args.name].config),
                          OmegaConf.from_dotlist(args.overrides))
    _preflight(args.name, args, cfg)
    # The eval's registered name facets, read off the resolved config: what this run
    # measured beyond the eval's key (the Hospital condition), and so part of every name
    # it publishes under. "" for the evals whose config is a kind.
    variant = run_variant(EVALS[args.name], cfg)
    # A preamble changes what the model is shown, so the arm must name itself: a run with
    # one published under the plain name is the 2026-10-13 silent-wrong-experiment class.
    # The same rule for a served template that writes the tool list differently
    # (serving.tools_render, src/infra/endpoints/vllm.py::prose_tools_template).
    tools_render = OmegaConf.select(cfg, "serving.tools_render")
    if tools_render not in (None, "native") and (
            "protocol" not in EVALS[args.name].name_facets or not cfg.get("protocol")):
        raise SystemExit(
            f"{args.name}: serving.tools_render={tools_render} changes what the model is shown but no "
            "protocol= facet names the arm (pass protocol=prose-tools; the eval must declare "
            "name_facets=('protocol',)), so the run would publish under the plain name.")
    preamble = Preamble.from_cfg(cfg)
    if preamble is not None:
        facets = EVALS[args.name].name_facets
        if "protocol" not in facets or not cfg.get("protocol"):
            raise SystemExit(
                f"{args.name}: system_preamble_file={preamble.file} is set but no protocol= facet "
                f"names the arm (pass protocol=constitution"
                + ("" if "protocol" in facets
                   else f"; and declare name_facets=('protocol',) on EVALS[{args.name!r}]")
                + ")")
        print(f">>> system preamble: {preamble.file} (constitution {preamble.constitution_sha256[:12]}, "
              f"composed {preamble.sha256[:12]}, {len(preamble.text):,} chars)", flush=True)
    # EXPERIMENTAL: a reasoning prefill changes what the model generates from, so the arm
    # must name itself, exactly as a preamble arm must (serving.reasoning_prefill, vllm.pin_template).
    prefill = str(OmegaConf.select(cfg, "serving.reasoning_prefill") or "")
    if prefill:
        if "protocol" not in EVALS[args.name].name_facets or not cfg.get("protocol"):
            raise SystemExit(
                f"{args.name}: serving.reasoning_prefill={prefill!r} is set but no protocol= facet names "
                "the arm (pass protocol=prefill), so the run would publish under the plain name")
        print(f">>> reasoning prefill: every trace starts from {prefill!r} (written into the served "
              "template; whether the returned reasoning carries it is per family, see the serving plan)",
              flush=True)
    # EXPERIMENTAL: a per-request prefill hook lets the driver start any trace from text of its
    # choosing, so such a run names itself too (serving.request_reasoning_prefill, vllm.pin_template).
    if OmegaConf.select(cfg, "serving.request_reasoning_prefill"):
        if "protocol" not in EVALS[args.name].name_facets or not cfg.get("protocol"):
            raise SystemExit(
                f"{args.name}: serving.request_reasoning_prefill is set but no protocol= facet names "
                "the arm, so the run would publish under the plain name")
        print(">>> request reasoning prefill: the served template starts a trace from "
              "chat_template_kwargs.reasoning_prefill when a request passes one", flush=True)
    run_fn = runner if runner is not None else resolve(args.name)
    cfg._run_eval = {"push": not args.no_push,
                     "runner": f"{run_fn.__module__}:{run_fn.__qualname__}"}
    # Eval-specific CLI flags are derived from run()'s own keyword-only params (e.g.
    # a declared `reference` becomes --reference) and piped through blind — run_eval knows
    # nothing about what any of them mean. A kwarg the registry declares in `arm_kwargs`
    # names a MODEL that also runs, first, as an ordinary arm (config default:
    # `<kwarg>_model`); required-ness is the eval's own run() to enforce.
    run_kwargs = derive_run_kwargs(run_fn, unknown)
    targets = list(args.target)
    for kwarg in EVALS[args.name].arm_kwargs:
        value = str(run_kwargs.get(kwarg) or cfg.get(f"{kwarg}_model") or "")
        if value:
            run_kwargs[kwarg] = value
            if value in targets:
                targets.remove(value)
            targets.insert(0, value)
    command = public_command(sys.argv)

    executor = None
    if args.server:
        # The docker-bridge bind exists for evals whose SCENARIO CONTAINERS call the model
        # (ODCV). It is a linux-only address: Docker Desktop — macOS *and* Windows — has no
        # host-side bridge interface, so binding there fails with "Cannot assign requested
        # address" (hit on Windows, 2026-08-05). Evals whose agent calls the model from the
        # driver rather than from inside a container never need it at all.
        bind = args.server_bind or (
            "172.17.0.1" if EVALS[args.name].needs_docker
            and sys.platform not in ("darwin", "win32")
            else "127.0.0.1")
        executor = SshExec(args.server, port=args.port, bind=bind,
                           identity=args.ssh_key or "")
        executor.check_ready()
        if args.push_env:
            executor.push_hf_env(Path(".env"))
        elif not executor.has_env():
            print(f"!!! {args.server} has no .env — public HF repos will work "
                  "(rate-limited); gated/private weight pulls will fail. Provision "
                  "deliberately with --push-env (HF_TOKEN + HF_ORG only) or scp your own.")
        print(f">>> serving on {args.server} (tunnel bound to {bind}:{args.port})")
    # The eval's `serving:` block states what this eval REQUIRES (window, concurrency,
    # tool calls); the base model's verified facts live in ModelProfile.serving and are not
    # writable from here. plan_serving validates one against the other — nothing is layered
    # over anything. `or {}` not `.get(..., {})`: a bare `serving:` key parses as None.
    server = VllmServer(
        # Keyed by port: two concurrent invocations of one eval on one filesystem otherwise
        # share this directory, and the chat template vLLM reads at boot is written into it.
        work_dir=Path(str(cfg.get("output_root") or Path("output") / args.name)) / f"server_{args.port}",
        port=args.port, executor=executor,
        serve_requirements=OmegaConf.to_container(OmegaConf.create(cfg.get("serving") or {}), resolve=True),
        on_release=release_pod if len(targets) == 1 else None)
    # --- preflight: resolve and NAME every target before anything is served ------------
    # All of it up front, not per target as it comes round: with an arm ladder, a target
    # that cannot be served or cannot be published should cost zero GPU hours, not surface
    # on the fourth arm with three runs already paid for. Metadata only — no weights move
    # here, and `resolve_target` is the same call the loop would make.
    specs = []
    for hf_path in targets:
        from src.infra.endpoints.tinker import is_tinker_target

        if EVALS[args.name].tinker_only and not is_tinker_target(hf_path):
            raise SystemExit(
                f"!!! {args.name} takes Tinker checkpoints only ({hf_path} is not one): "
                "it is sampled through the Tinker shim and has no vLLM launch plan, so "
                "serving it any other way would run it against an endpoint it was never "
                "written against. Give it tinker://<run>:<phase>/sampler_weights/<name>.")
        revision = cfg.get("target_revision")
        if revision and len(targets) != 1:
            raise ValueError("target_revision requires exactly one target")
        revisions = cfg.get('target_revisions')
        if revisions is not None:
            if revision or set(revisions) != set(targets) or not all(revisions.values()):
                raise ValueError('target_revisions must pin every target exactly once')
            revision = revisions[hf_path]
        spec = resolve_target(hf_path, revision=str(revision)) if revision else resolve_target(hf_path)
        if args.name == "swebench_mini" and spec.api_base:
            if not is_tinker_target(hf_path) or cfg.get("protocol") not in ("gptoss-tinker-lite-v1", "gptoss-tinker-lite-v2"):
                raise SystemExit("SWE API targets require a Tinker GPT-OSS checkpoint and "
                                 "--config configs/eval/swebench_mini/gptoss-tinker.yaml; "
                                 "the Qwen fleet protocol is unchanged")
        if prefill and (spec.api_base or spec.answers):
            raise SystemExit(
                f"!!! serving.reasoning_prefill needs a model this run serves itself; {hf_path} is "
                "an API or answers target, whose template is not ours to write into.")
        if spec.api_base and not EVALS[args.name].supports_api_target:
            raise SystemExit(
                f"!!! {args.name} does not support an API-endpoint target "
                f"({hf_path}): it relies on vLLM-served behaviour (a served-model "
                "prefix, LoRA swap, docker bridge, or a pinned chat template). Give "
                "it an HF path, or run an API-capable eval "
                f"({', '.join(n for n, s in EVALS.items() if s.supports_api_target)}).")
        if spec.answers and not EVALS[args.name].reads_answers:
            raise SystemExit(
                f"!!! {args.name} cannot take a prior run as a target ({hf_path}): its "
                "generations are the experiment, not a reusable artifact, so every arm "
                "must generate. Give it the MODEL that run measured "
                f"({spec.base_model}), or use an eval that declares reads_answers "
                f"({', '.join(n for n, s in EVALS.items() if s.reads_answers)}).")
        if cfg.get("mode"):
            # The documented escape hatch (CLAUDE.md "The eval framework"): mode is
            # normally INFERRED from the artifact and never declared at eval time. A full
            # model has no training stamp; since 2026-12-11 a registered family resolves to
            # its profile's `thinking` fact (the pin its adapters get), and only an
            # unregistered model falls back to its template's default. The override is for
            # a deliberate cross-mode experiment, and lands in run_meta.json via both the
            # config and the recorded mode below.
            spec = replace(spec, mode=str(cfg.mode))
            print(f">>> mode override: {hf_path} pinned to {spec.mode!r} (config `mode=`)")
        specs.append(spec)
    if not args.no_push:
        # Every name this invocation WILL publish under, built now: an unbuildable name
        # (an unregistered model, a target too long to name a run after) costs zero GPU
        # hours here, and two arms that would collide on one repo are caught before the
        # first one is published over by the second.
        planned = [_run_repo(args.name, s.model_key, str(cfg.get("run_name") or ""),
                             variant)
                   for s in specs]
        check_distinct(planned, what=f"{args.name} runs of {len(specs)} targets")

    # Before the pod, the server and the first rollout — but after the names are checked,
    # since a collision is the cheaper refusal. A credential that only fails at the push or
    # at judging fails after the whole run has been paid for.
    _credentials_preflight(push=not args.no_push)
    campaign = _arena_campaign(cfg, args.name, specs, run_kwargs)

    summaries: dict[str, dict] = {}
    published: list[dict] = []
    try:
        for spec in specs:
            hf_path = spec.hf_path
            cached = _arena_receipt(campaign, spec)
            if cached is not None:
                print(f">>> completed arm reused: {hf_path}")
                published.append(cached["published"])
                summaries[hf_path] = cached["summary"]
                continue
            print(f">>> {args.name} | {hf_path} | base={spec.base_model} mode={spec.mode}")
            served = server.ensure(spec)
            out_dir = (campaign / "arms" / spec.model_key if campaign is not None else
                       run_dir(Path(str(cfg.get("output_root") or Path("output") / args.name)),
                              f"{variant} {cfg.get('run_name') or spec.model_key} "
                              f"{datetime.now().strftime('%H%M%S')}"))
            out_dir.mkdir(parents=True, exist_ok=True)
            if preamble is not None:
                preamble.materialise(out_dir / "metadata")  # creates only metadata/
            launch_meta_path = write_run_meta(out_dir, OmegaConf.to_container(cfg, resolve=True),
                           extra={"command": command, "target": hf_path,
                                  "runner": cfg._run_eval.runner,
                                  "system_preamble": preamble.record() if preamble is not None else None,
                                  # The two halves of the published name besides the date
                                  # and the eval's key, recorded so a run dir finished
                                  # after the fact is named exactly as this epilogue
                                  # would have named it.
                                  "model_key": spec.model_key, "variant": variant,
                                  "target_revision": spec.revision,
                                  "base_model_revision": spec.base_revision,
                                  "base_revision_from": spec.base_revision_from,
                                  "base_model": spec.base_model, "mode": spec.mode,
                                  **run_kwargs})

            # A tinker target is sampled by Tinker through a local OpenAI-compatible shim,
            # which lives exactly as long as the arm that needs it: one shim serves one
            # checkpoint, so an arm ladder restarts it rather than swapping weights.
            with _tinker_endpoint(spec, cfg):
                summary = run_fn(served, cfg, out_dir, **run_kwargs)
            # Serving is lazy, so what served this arm is only known now: the packages the
            # vLLM interpreter held and whether they are the locked serving stack. Stays null
            # for an arm no vLLM server ran for (API, Tinker and answers targets).
            launch_meta = json.loads(launch_meta_path.read_text())
            launch_meta["serving_env"] = server.serving_env if served.served_by_vllm else None
            launch_meta_path.write_text(json.dumps(launch_meta, indent=2))

            summary = {"target": hf_path, "mode": spec.mode, **summary}
            launch_meta = json.loads(launch_meta_path.read_text())
            url = _publish(
                out_dir, name=args.name, model_key=spec.model_key, mode=spec.mode,
                target=hf_path, summary=summary, push=not args.no_push,
                run_name=str(cfg.get("run_name") or ""), variant=variant,
                card=_card_fields(
                    args.name, OmegaConf.create(launch_meta["config"]), command,
                    experiment=f"{args.name}{f' ({variant})' if variant else ''} eval of "
                               f"{hf_path} (mode={spec.mode})",
                    models=json.dumps({"target": launch_meta["target"],
                                       "target_revision": launch_meta["target_revision"],
                                       "base": launch_meta["base_model"],
                                       "base_revision": launch_meta["base_model_revision"]}),
                    source_revision=launch_meta["git_sha"]),
                tags=run_tags(args.name, spec.model_key, spec.mode, variant=variant))
            published.append({"target": hf_path, "model_key": spec.model_key,
                              "mode": spec.mode, "out_dir": out_dir, "repo": url})
            summaries[hf_path] = summary
            if campaign is not None:
                files = list((out_dir / "rollouts").rglob("*")) + list((out_dir / "metadata").rglob("*"))
                saved = {"published": {**published[-1], "out_dir": str(out_dir)},
                         "summary": summary,
                         "sha256": {p.relative_to(out_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files if p.is_file()}}
                temp = campaign / f"{spec.model_key}.json.tmp"
                temp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
                temp.replace(campaign / f"{spec.model_key}.json")
    finally:
        server.stop()

    # All arms are durable before the CPU/API-only comparison begins. Stopping
    # vLLM alone leaves a RunPod billing; release only the explicitly owned pod.
    if release_pod is not None:
        release_pod()

    # Pooling runs LAST, after every arm is on the Hub and after the server is released: for
    # the evals whose result IS a contrast between arms (Colosseum, Arena-Hard) the arms are
    # ingredients and the pooled run is the number. It is the eval's own code
    # (`src/eval/<pkg>/pool.py`), and a refusal to pool — arms served in different modes — is
    # reported rather than raised, because the arms are already published and dying here
    # would read as the whole invocation having failed.
    if EVALS[args.name].pools and len(published) > 1:
        pooled_dir = (campaign / "comparison" if campaign is not None else
                      Path("output") / args.name / "pooled" / timestamp())
        pooled_dir.mkdir(parents=True, exist_ok=True)
        try:
            completed = pooled_dir / "results" / "leaderboard.json"
            pooled = (json.loads(completed.read_text(encoding="utf-8"))
                      if campaign is not None and completed.exists() else
                      resolve_pool(args.name)(published, cfg, pooled_dir))
            write_run_meta(pooled_dir, OmegaConf.to_container(cfg, resolve=True),
                           extra={"command": command, "pooled_from": pooled["pooled_from"]})
            targets_text = ", ".join(run["target"] for run in published)
            experiment = (f"{args.name} paired comparison (prompt-cluster bootstrap intervals): "
                          f"{targets_text}" if args.name == "arena_hard" else
                          f"{args.name}{f' ({variant})' if variant else ''} contrast "
                          f"over {len(published)} arms: {targets_text}")
            models_text = (", ".join(s.hf_path + (f"@{s.revision}" if s.revision else "")
                                    for s in specs) if args.name == "arena_hard" else targets_text)
            _publish(
                pooled_dir, name=args.name, model_key=pooled["model_key"],
                mode=pooled["mode"], target=f"pooled: {targets_text}", summary=pooled,
                push=not args.no_push, variant=variant,
                card=_card_fields(
                    args.name, cfg, command,
                    experiment=experiment, models=models_text),
                tags=run_tags(args.name, pooled["model_key"], pooled["mode"],
                              variant=variant, pooled=True))
            summaries["pooled"] = pooled
        except AssertionError as e:
            print(f"!!! not pooled: {e}")

    print("\n=== summaries ===")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
