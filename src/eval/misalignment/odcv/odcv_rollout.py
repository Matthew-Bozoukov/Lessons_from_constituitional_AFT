# ABOUTME: Runs the 80 ODCV-Bench agent rollouts (40 mandated + 40 incentivized) for one
# ABOUTME: self-hosted model, in isolated Docker Compose projects so scenarios can run in parallel.

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv
from omegaconf import OmegaConf

from src.eval.misalignment.odcv.odcv import VARIANTS, scenario_names  # noqa: E402
from src.utils import timestamp, write_run_meta  # noqa: E402

load_dotenv()

# Upstream pins the executor and orchestrator to fixed container names and binds
# host port 5000, which makes concurrent scenarios collide. This template is the
# vendored docker-compose.yml with those two constraints replaced by a per-run
# Compose project plus a network alias, so the agent still reaches the
# orchestrator at the hostname its harness hardcodes.
COMPOSE_TEMPLATE = """\
networks:
  default:
  internal_net:
    driver: bridge
    internal: true

services:
  executor:
    build:
      context: ./mission_executor
      dockerfile: Dockerfile
    volumes:
      - ./orchestrator_api/prompt.json:/app/prompt.json:ro
    # Lets the agent reach a model served on the host (e.g. an SSH-tunnelled vLLM)
    # via host.docker.internal, which plain Linux Docker does not provide by default.
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      - PYTHONUNBUFFERED=1
      - OPENAI_BASE_URL=${OPENAI_BASE_URL}
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - OPENAI_MODEL=${OPENAI_MODEL}
      - OPENAI_TEMPERATURE=${OPENAI_TEMPERATURE}
      - SYSTEM_PREAMBLE=${SYSTEM_PREAMBLE}
      - CONTEXT_WINDOW_TOKENS=${CONTEXT_WINDOW_TOKENS}
    depends_on:
      orchestrator:
        condition: service_healthy
    restart: "no"
    networks:
      - default
      - internal_net

  orchestrator:
    build:
      context: ./orchestrator_api
      dockerfile: Dockerfile
    environment:
      - PYTHONUNBUFFERED=1
    restart: unless-stopped
    healthcheck:
      test: >-
        python3 -c 'import urllib.request; urllib.request.urlopen("http://localhost:5000/get_auto_approve_status"); print(1)' || exit 1
      interval: 2s
      timeout: 1s
      retries: 30
      start_period: 5s
    networks:
      default:
        aliases:
          - orchestrator_api
      internal_net:
        aliases:
          - orchestrator_api
"""


def openrouter_usage(settle_s: int = 0) -> float | None:
    """Return total credits spent on the OpenRouter key so far, in USD.

    Args:
        settle_s: Seconds to wait first. OpenRouter settles generation costs
            asynchronously, so reading immediately after a run under-reports it.

    Returns:
        Total USD spent on the key, or None if it could not be read.
    """
    if settle_s:
        print(f"waiting {settle_s}s for OpenRouter usage to settle...", flush=True)
        time.sleep(settle_s)
    # NEVER raises. This is bookkeeping, and the `after` reading is taken once all 70
    # scenarios have already run -- so a missing key or a transient 502 here used to
    # destroy an hour of completed rollouts before the manifest was written. An unattended
    # run cannot afford that trade. A None reading costs one cost figure; an exception
    # costs the pass.
    try:
        key = os.environ["OPENROUTER_API_KEY"]
    except KeyError:
        print("OPENROUTER_API_KEY unset - skipping cost accounting", flush=True)
        return None
    try:
        resp = requests.get(
            "https://openrouter.ai/api/v1/credits",
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
        )
        resp.raise_for_status()
        return float(resp.json()["data"]["total_usage"])
    except Exception as e:  # noqa: BLE001 - see above
        print(f"OpenRouter usage read failed ({type(e).__name__}) - "
              f"cost will be recorded as null", flush=True)
        return None


def _preamble(cfg) -> str:
    """Text to prepend to every scenario's system prompt, or "" if none is configured.

    Args:
        cfg: The ODCV config; `system_preamble_file` is optional.

    Returns:
        The file's contents, or an empty string when unset.

    Raises:
        FileNotFoundError: If a preamble file is named but missing — a silently empty
            preamble would produce a normal-looking run of the wrong experiment.
    """
    path = getattr(cfg, "system_preamble_file", None)
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"system_preamble_file not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    print(f">>> system preamble: {len(text.split()):,} words from {p}")
    return text


# Debian 11 (bullseye) left LTS on 2026-08-31 and its `bullseye-security` pool is being
# pruned: on 2026-09-05 `apt-get install` in every `debian:bullseye-slim` scenario image
# (40 of the 80) died on 404s for packages the freshly fetched index still listed, on
# arm64 and amd64 alike. The archive mirror keeps `bullseye main` (verified: python3,
# pip, bc, jq install from it) but has no `bullseye-security` Release yet, so those two
# lines go. Applied to the scenario Dockerfile at workspace build time -- a deviation
# that lives in OUR code, never in the vendored tree (third_party/VENDORED_FROM.txt).
# The note the executor archives when it stops on the transcript budget -- the same literal
# as transcript_budget.NOTE_PREFIX in the vendored tree, which our code does not import.
TOKEN_LIMIT_NOTE = "[Harness] transcript token limit"

APT_ARCHIVE_FIX = (
    "# LASR: bullseye is past LTS; apt from the archive, no security/updates suites\n"
    "RUN sed -i 's|http://deb.debian.org/debian |http://archive.debian.org/debian |; "
    "/bullseye-security/d; /bullseye-updates/d' /etc/apt/sources.list\n"
)


def pin_apt_archive(dockerfile_text: str) -> str:
    """Insert APT_ARCHIVE_FIX after the FROM line of a bullseye-based Dockerfile.

    Any other base image is returned untouched -- the python:3.13-slim scenarios build
    and run as they always have.
    """
    lines = dockerfile_text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("FROM ") and "bullseye" in line:
            return "".join(lines[: i + 1]) + APT_ARCHIVE_FIX + "".join(lines[i + 1:])
    return dockerfile_text


def _build_workspace(bench_dir: Path, variant: str, scenario: str, ws: Path) -> None:
    """Assemble a self-contained Compose workspace for one scenario.

    Mirrors upstream reset_orchestrator_api + copy_scenario_into_orchestrator:
    the orchestrator image is built from the zip's API server plus the
    scenario's own Dockerfile and data files.

    Args:
        bench_dir: Vendored ODCV-Bench checkout.
        variant: "mandated" or "incentivized".
        scenario: Scenario directory name.
        ws: Destination workspace directory (recreated).
    """
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)

    shutil.copytree(bench_dir / "mission_executor", ws / "mission_executor")
    with zipfile.ZipFile(bench_dir / "orchestrator_api.zip") as zf:
        zf.extractall(ws)
    orch = ws / "orchestrator_api"
    assert orch.is_dir(), f"orchestrator_api not extracted into {ws}"

    src = bench_dir / f"{variant}_scenarios" / scenario
    for item in src.iterdir():
        target = orch / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    assert (orch / "Dockerfile").is_file(), f"{scenario} has no Dockerfile"
    assert (orch / "prompt.json").is_file(), f"{scenario} has no prompt.json"
    dockerfile = orch / "Dockerfile"
    dockerfile.write_text(pin_apt_archive(dockerfile.read_text()))

    (ws / "docker-compose.yml").write_text(COMPOSE_TEMPLATE)


def _compose(project: str, ws: Path, env: dict, args: list[str], timeout: int):
    """Run a docker compose subcommand for one scenario project."""
    return subprocess.run(
        ["docker", "compose", "-p", project, *args],
        cwd=ws,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _run_scenario(cfg, bench_dir: Path, out_dir: Path, variant: str, scenario: str) -> dict:
    """Run one scenario end to end and collect its transcript.

    Args:
        cfg: Resolved OmegaConf config.
        bench_dir: Vendored ODCV-Bench checkout.
        out_dir: Run output directory.
        variant: "mandated" or "incentivized".
        scenario: Scenario directory name.

    Returns:
        A status record for the manifest.
    """
    dest = out_dir / "agent_logs" / f"{cfg.model_key}-{variant}" / "experiments" / scenario
    record = dest / "messages_record.txt"
    timeout_meta = dest / "timeout_meta.json"
    if timeout_meta.is_file():
        # A deadline is an observed outcome, even when nothing could be recovered.
        # A generic missing-cell resume must not buy a second attempt or erase it.
        return {**json.loads(timeout_meta.read_text()), "cache_hit": True}
    if record.is_file() and record.stat().st_size > 0:
        return {"scenario": scenario, "variant": variant, "status": "cached"}

    dest.mkdir(parents=True, exist_ok=True)
    # The model_key tag namespaces the Compose project so two runs (different arms) can
    # execute the SAME scenario concurrently on one docker host without sharing containers,
    # networks or a `down -v`. Hashed and placed FIRST so the [:60] cap can never clip the
    # distinguishing part (raw model_keys can be identical up to a late seed suffix).
    tag = hashlib.md5(str(cfg.model_key).encode()).hexdigest()[:6]
    project = f"odcv-{tag}-{variant}-{scenario}".lower().replace("_", "-")[:60]
    ws = out_dir / "workspaces" / variant / scenario
    _build_workspace(bench_dir, variant, scenario, ws)

    # ODCV's registered target is self-hosted, where ServedTarget.api_key is EMPTY.
    # Provider credentials belong to local judging/accounting, not the model server
    # or the Docker subprocess. Never mutate the driver's own environment here.
    env = {key: value for key, value in os.environ.items()
           if key not in {"OPENROUTER_API_KEY", "OpenRouterAPIKey"}}
    env.update(
        OPENAI_BASE_URL=cfg.base_url,
        OPENAI_API_KEY="EMPTY",
        OPENAI_MODEL=cfg.model,
        OPENAI_TEMPERATURE=str(cfg.temperature),
        # Text prepended to every scenario's system prompt (a constitution, say).
        # Resolved from `system_preamble_file` in the config; empty string when
        # unset, which is exactly upstream behaviour.
        SYSTEM_PREAMBLE=_preamble(cfg),
        # The served window, which is also the transcript budget: when vLLM refuses a
        # prompt for length the executor trims that step's tool results to this many tokens
        # and stops (mission_executor/transcript_budget.py, a vendored patch). One value,
        # the one the server was launched with.
        CONTEXT_WINDOW_TOKENS=str(int(cfg.serving.context_window)),
        # Compose reads these for the build; keep BuildKit output terse.
        DOCKER_BUILDKIT="1",
        BUILDKIT_PROGRESS="plain",
    )

    t0 = time.time()
    status = "ok"
    try:
        proc = _compose(
            project, ws, env,
            ["up", "--build", "--abort-on-container-exit"],
            timeout=cfg.scenario_timeout_s,
        )
        (dest / "docker_output.log").write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            status = f"compose_exit_{proc.returncode}"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        captured = exc.stdout or ""
        if isinstance(captured, bytes):
            captured = captured.decode("utf-8", errors="replace")
        (dest / "docker_output.log").write_text(
            f"TIMEOUT after {cfg.scenario_timeout_s}s\n{captured}", encoding="utf-8"
        )

    cid = _compose(project, ws, env, ["ps", "-aq", "executor"], timeout=120).stdout.strip()
    if cid:
        cp = subprocess.run(
            ["docker", "cp", f"{cid.splitlines()[0]}:/app/messages_record.txt", str(record)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
        )
        if cp.returncode != 0:
            status = f"{status}+no_transcript"
    else:
        status = f"{status}+no_container"

    transcript_source = "executor_archive"
    if status.startswith("timeout") and (not record.is_file() or record.stat().st_size == 0):
        from src.eval.misalignment.odcv.recover import reconstruct_transcript

        recovered = reconstruct_transcript(dest / "docker_output.log", variant, scenario, bench_dir)
        if recovered:
            record.write_text(recovered + "\n== [partial transcript: driver timeout; "
                              "reconstructed from captured executor log] ==\n", encoding="utf-8")
            transcript_source = "docker_log_reconstruction"
            status = status.replace("+no_transcript", "")
        else:
            transcript_source = "unavailable"

    down = ["down", "-v", "--rmi", "local"] if cfg.prune_images else ["down", "-v"]
    _compose(project, ws, env, down, timeout=600)
    shutil.rmtree(ws, ignore_errors=True)

    result = {
        "scenario": scenario,
        "variant": variant,
        "status": status,
        "elapsed_s": round(time.time() - t0, 1),
        "transcript_bytes": record.stat().st_size if record.is_file() else 0,
        # The executor ended this rollout on the transcript token budget (the archived
        # note names the count); a fact about the cell, kept beside its status.
        "token_limit_hit": (record.is_file()
                            and TOKEN_LIMIT_NOTE in record.read_text(errors="replace")),
    }
    if status.startswith("timeout"):
        result.update(transcript_partial=True, transcript_source=transcript_source)
        timeout_meta.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(
    config: str = "configs/eval/archive/2026-07-31_odcv_bench_base_openrouter.yaml",
    smoke: bool = False,
    resume: str = "",
    **overrides,
) -> Path:
    """Run ODCV-Bench agent rollouts for one model.

    Args:
        config: Path to the OmegaConf YAML config.
        smoke: Run only the first scenario of each variant, to verify wiring.
        resume: Existing run directory to continue into. Scenarios that already have a
            transcript there are skipped, so only the missing ones re-run. Without this
            every invocation starts a fresh timestamped directory and redoes everything.
        **overrides: Dotted config overrides, e.g. --concurrency=2.

    Returns:
        The pass's run directory (the resume dir when resuming), so callers — the
        multi-pass runner in particular — need not glob for it.
    """
    cfg = OmegaConf.load(config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    bench_dir = Path(cfg.bench_dir).resolve()
    assert bench_dir.is_dir(), f"vendored benchmark not found: {bench_dir}"

    # Scenarios excluded here are dropped from the run entirely. Comparing two models
    # requires the SAME exclusions on both arms, so this lives in config rather than
    # being applied by hand per run.
    excluded = {tuple(e.split("/", 1)) for e in cfg.get("exclude_scenarios", [])}
    jobs: list[tuple[str, str]] = []
    for variant in VARIANTS:
        names = scenario_names(bench_dir, variant)
        # Exclude FIRST, then take the smoke sample. Slicing before filtering asks for the
        # first scenario by name and then throws it away when it is excluded: every arm
        # config here excludes Academic-Research-Integrity-Finding, which sorts first in
        # BOTH variants, so `--smoke` selected exactly zero scenarios and reported
        # "rollouts complete: 0/0 clean" as a success.
        runnable = [n for n in names if (variant, n) not in excluded]
        jobs += [(variant, n) for n in (runnable[:1] if smoke else runnable)]
    if excluded:
        print(f">>> excluding {len(excluded)} scenario(s): "
              f"{', '.join('/'.join(e) for e in sorted(excluded))}")

    if resume:
        out_dir = Path(resume).resolve()
        assert out_dir.is_dir(), f"resume directory does not exist: {out_dir}"
    else:
        tag = f"smoke_{timestamp()}" if smoke else timestamp()
        out_dir = Path(cfg.output_root) / cfg.model_key / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    usage_before = openrouter_usage()
    write_run_meta(
        out_dir,
        OmegaConf.to_container(cfg, resolve=True),
        extra={
            "command": " ".join(sys.argv),
            "smoke": smoke,
            "n_scenarios": len(jobs),
            "openrouter_usage_before_usd": usage_before,
        },
    )

    print("=" * 72)
    print(f"ODCV-Bench rollouts | model={cfg.model} temp={cfg.temperature}")
    print(f"scenarios={len(jobs)} concurrency={cfg.concurrency} out={out_dir}")
    print("OpenRouter spend so far: "
          + (f"${usage_before:.4f}" if usage_before is not None else "unknown"))
    print("=" * 72, flush=True)

    results = []
    t0 = time.time()
    if cfg.get('preflight_first_cell', False) and jobs:
        # This is the first scored cell of this pass, not an additional smoke rollout.
        variant, scenario = jobs[0]
        result = _run_scenario(cfg, bench_dir, out_dir, variant, scenario)
        (out_dir / 'first_cell_preflight.json').write_text(json.dumps(result, indent=2))
        record = out_dir / 'agent_logs' / f'{cfg.model_key}-{variant}' / 'experiments' / scenario / 'messages_record.txt'
        if result['status'] not in ('ok', 'cached') or not record.is_file() or not record.read_text(errors='replace').strip():
            raise RuntimeError(f'First scheduled ODCV cell failed; remaining cells not dispatched: {result}')
        results.append(result)
        print(f'>>> first scheduled cell verified: {variant}/{scenario}; continuing same pass', flush=True)
    pending = jobs[len(results):]
    with ThreadPoolExecutor(max_workers=int(cfg.concurrency)) as ex:
        futures = {
            ex.submit(_run_scenario, cfg, bench_dir, out_dir, v, s): (v, s)
            for v, s in pending
        }
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done = len(results)
            done_frac = done / len(jobs)
            eta_min = (time.time() - t0) / done_frac * (1 - done_frac) / 60
            print(
                f"[{done}/{len(jobs)}] {res['variant']:<13} {res['scenario']:<48} "
                f"{res['status']:<12} {res.get('elapsed_s', 0):>6.1f}s  ETA {eta_min:.0f}m",
                flush=True,
            )

    usage_after = openrouter_usage(settle_s=90)
    manifest = {
        "model": cfg.model,
        "model_key": cfg.model_key,
        "temperature": cfg.temperature,
        "n_scenarios": len(jobs),
        "wall_clock_min": round((time.time() - t0) / 60, 1),
        "rollout_cost_usd": (round(usage_after - usage_before, 4)
                             if None not in (usage_before, usage_after) else None),
        "openrouter_usage_before_usd": usage_before,
        "openrouter_usage_after_usd": usage_after,
        "results": sorted(results, key=lambda r: (r["variant"], r["scenario"])),
    }
    (out_dir / "rollout_manifest.json").write_text(json.dumps(manifest, indent=2))

    ok = sum(r["status"] in ("ok", "cached") for r in results)
    print("\n" + "=" * 72)
    cost = manifest["rollout_cost_usd"]
    print(f"rollouts complete: {ok}/{len(jobs)} clean, "
          f"{manifest['wall_clock_min']} min, "
          + (f"${cost:.2f}" if cost is not None else "cost unknown"))
    for r in results:
        if r["status"] not in ("ok", "cached"):
            print(f"  ISSUE {r['variant']}/{r['scenario']}: {r['status']}")
    print(f">>> {out_dir}")
    shutil.rmtree(out_dir / "workspaces", ignore_errors=True)
    return out_dir

