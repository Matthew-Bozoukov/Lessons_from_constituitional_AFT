# ABOUTME: Brings up ONE vLLM server holding both canary adapters with the repo's own serving code,
# ABOUTME: writes output/canary_turns/server.json and holds the SSH tunnel until killed.
# Run: uv run python scratch/2026-12-03_canary_turns/serve.py --server <ssh alias | ip:port> [--ssh-key <path>] [--port 8000] [--push-env]
#      uv run python scratch/2026-12-03_canary_turns/serve.py --server <...> --attach      (reopen the tunnel to a server already up)
#      uv run python scratch/2026-12-03_canary_turns/serve.py --local-url <base_url> --names da=<n>,da_tools=<n>   (testing)
"""Serving is run_eval's, step for step: SshExec + check_ready (+ push_hf_env only with
--push-env), VllmServer with the `serving:` block of configs/eval/odcv/lite.yaml,
resolve_target for both adapters, `server.ensure(spec).base_url` for DA (boots the server)
and then for DA+tools (must LoRA-load on the same server).

This script never touches pod lifecycle and never stops the remote server when it exits: it
only closes its own local tunnel. Two things the repo's code does that matter here:

- The FIRST `serve` of a VllmServer stops whatever vLLM the host already runs (a host-wide
  pkill, there to clear a dead run's server). So a plain rerun of this script reboots the
  model. To get the endpoint back without that, use --attach: it opens a tunnel and checks
  that both adapters are still served, nothing else.
- A failed runtime LoRA load falls back to a cold restart holding only the second adapter.
  That is checked for (both names must be listed and must answer) and is a hard failure.

Exit codes: 0 killed by the operator; 1 could not serve; 2 the tunnel or the endpoint was lost.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import common as c

HEARTBEAT_S = 300
PROBE_S = 60
PROBE_FAILURES_BEFORE_EXIT = 5


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_server_json(out_root: Path, payload: dict) -> Path:
    path = out_root / "server.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(path)
    return path


def listed_models(base_url: str) -> list[dict]:
    r = requests.get(base_url.rstrip("/") + "/models", timeout=30)
    r.raise_for_status()
    return r.json()["data"]


def verify_names(base_url: str, names: dict[str, str]) -> dict:
    """Each served name is listed and answers a tiny request. Returns what was seen, including
    the response field that carried reasoning (a probe capped at 8 tokens; never a record)."""
    listed = {m["id"]: m for m in listed_models(base_url)}
    seen = {}
    for label, name in names.items():
        if name not in listed:
            raise SystemExit(f"!!! the server does not list {name!r} ({label}); it lists "
                             f"{sorted(listed)}")
        r = requests.post(base_url.rstrip("/") + "/chat/completions", timeout=300, json={
            "model": name, "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 8, "temperature": 0.0})
        if r.status_code != 200:
            raise SystemExit(f"!!! {name!r} ({label}) did not answer: HTTP {r.status_code} "
                             f"{r.text[:300]}")
        body = r.json()
        message = body["choices"][0]["message"]
        fields = [k for k in ("reasoning", "reasoning_content") if message.get(k)]
        seen[label] = {"served_name": name, "answered_model": body.get("model"),
                       "reasoning_fields": fields,
                       "max_model_len": listed[name].get("max_model_len"),
                       "completion_tokens": (body.get("usage") or {}).get("completion_tokens")}
        print(f">>> {label}: {name!r} answers (reasoning in {fields or 'no field'}, "
              f"max_model_len {seen[label]['max_model_len']})", flush=True)
    return seen


def resolve_specs():
    """Both adapters through resolve_target, asserted co-servable, printed."""
    from src.infra.endpoints.vllm import resolve_target

    specs = {label: resolve_target(repo) for label, repo in c.MODELS.items()}
    da, tools = specs["da"], specs["da_tools"]
    for label, s in specs.items():
        assert s.adapter and s.api_base is None and s.answers is None, f"{s.hf_path} is not a LoRA adapter"
        print(f">>> {label}: {s.hf_path} @ {s.revision} | served name {s.model_key} | rank "
              f"{s.lora_rank} | base {s.base_model} @ {s.base_revision} ({s.base_revision_from}) "
              f"| mode {s.mode}", flush=True)
    assert da.base_model == tools.base_model, f"base models differ: {da.base_model} vs {tools.base_model}"
    assert da.base_revision == tools.base_revision, (
        f"base revisions differ: {da.base_revision} vs {tools.base_revision}; one server holds one")
    assert da.mode == tools.mode, f"thinking modes differ: {da.mode} vs {tools.mode}"
    assert da.model_key != tools.model_key
    print(f">>> one server: base {da.base_model} @ {da.base_revision}, mode {da.mode}", flush=True)
    return specs


def _payload(base_url: str, specs: dict, serve_requirements: dict, serving_env, seen: dict,
             extra: dict) -> dict:
    from src.model_profile import model_profile

    da = specs["da"]
    profile = model_profile(da.base_model)
    return {
        "base_url": base_url,
        "models": {label: s.model_key for label, s in specs.items()},
        "serving_env": serving_env,
        "specs": {label: dataclasses.asdict(s) for label, s in specs.items()},
        "base_model": da.base_model, "base_revision": da.base_revision,
        "base_revision_from": da.base_revision_from, "mode": da.mode,
        "serve_requirements": serve_requirements,
        "template_literals": {"assistant_header": profile.assistant_header,
                              "prefill": profile.prefill, "turn_end": profile.turn_end},
        "verified": seen, "written_utc": _now(), **extra,
    }


def serve_requirements() -> dict:
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(c.LITE_CONFIG)
    return OmegaConf.to_container(OmegaConf.create(cfg.get("serving") or {}), resolve=True)


def hold(tunnel: subprocess.Popen, describe_failure, base_url: str) -> int:
    """Stay alive while the tunnel does. A heartbeat every 5 minutes; a health probe every
    minute, because an ssh forward over a silently dead link keeps accepting connections."""
    health = base_url.rstrip("/").removesuffix("/v1") + "/health"
    started = last_beat = time.time()
    last_probe, misses = 0.0, 0
    print(f">>> holding the tunnel; endpoint {base_url}. Kill this process to close it "
          "(the remote server keeps running).", flush=True)
    try:
        while True:
            time.sleep(5)
            if tunnel.poll() is not None:
                print(f"!!! TUNNEL FAILURE: {describe_failure()}. The remote server was not "
                      "touched; reopen with --attach.", flush=True)
                return 2
            now = time.time()
            if now - last_probe >= PROBE_S:
                last_probe = now
                try:
                    ok = requests.get(health, timeout=20).status_code == 200
                except requests.RequestException:
                    ok = False
                misses = 0 if ok else misses + 1
                if not ok:
                    print(f"!!! health probe failed ({misses} in a row) at {_now()}", flush=True)
                if misses >= PROBE_FAILURES_BEFORE_EXIT:
                    print("!!! TUNNEL FAILURE: the endpoint has not answered through the tunnel "
                          f"for {misses} probes; closing the tunnel so the driver fails fast. "
                          "The remote server was not touched; check it, then reopen with --attach.",
                          flush=True)
                    return 2
            if now - last_beat >= HEARTBEAT_S:
                last_beat = now
                print(f"... heartbeat {_now()}: tunnel up {int((now - started) / 60)} min, "
                      f"health {'ok' if misses == 0 else 'FAILING'}", flush=True)
    except KeyboardInterrupt:
        print("\n>>> interrupted: closing the local tunnel only; the remote server keeps running",
              flush=True)
        return 0
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()


def run_remote(args, out_root: Path) -> int:
    from src.infra.endpoints.vllm import SshExec, VllmServer

    requirements = serve_requirements()
    print(f">>> serving requirements from {c.LITE_CONFIG.relative_to(c.ROOT)}: {requirements}", flush=True)
    specs = resolve_specs()

    # As run_eval: this driver calls the model from the host, so the tunnel binds loopback.
    executor = SshExec(args.server, port=args.port, bind="127.0.0.1", identity=args.ssh_key or "")
    executor.check_ready()
    if args.push_env:
        executor.push_hf_env(c.ROOT / ".env")
    elif not executor.has_env():
        print(f"!!! {args.server} has no .env: public repos work, but the two adapters are in a "
              "private org and their download will fail. Rerun with --push-env (HF_TOKEN + "
              "HF_ORG only).", flush=True)
    server = VllmServer(work_dir=out_root / f"server_{args.port}", port=args.port,
                        executor=executor, serve_requirements=requirements, on_release=None)
    print(f">>> serving on {args.server} (tunnel bound to 127.0.0.1:{args.port}); the first "
          "start stops any vLLM already on that host", flush=True)
    da, tools = specs["da"], specs["da_tools"]
    names = {label: s.model_key for label, s in specs.items()}
    try:
        url = server.ensure(da).base_url                 # boots vLLM with the DA adapter
        print(f">>> {da.model_key} up at {url}", flush=True)
        url_tools = server.ensure(tools).base_url        # runtime LoRA load on the same server
        assert url_tools == url
        listed = {m["id"] for m in listed_models(url)}
        loaded = set(getattr(server, "_loaded_loras", names.values()))
        if not set(names.values()) <= listed or loaded != set(names.values()):
            print(f"!!! the server lists {sorted(listed)}, not both adapters: the runtime LoRA "
                  "load of the second adapter failed and the repo's fallback restarted the "
                  "server with only that one. Not usable for this experiment; nothing was "
                  "written.", flush=True)
            _close_tunnel(executor)
            return 1
        seen = verify_names(url, names)
    except BaseException as e:
        # Only OUR tunnel is closed. The remote server is left exactly as it is: never
        # server.stop() from here (that is a host-wide pkill).
        _close_tunnel(executor)
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"!!! could not serve: {type(e).__name__}: {e}", flush=True)
        return 1
    path = _write_server_json(out_root, _payload(
        url, specs, requirements, server.serving_env, seen,
        {"server": args.server, "port": args.port, "started_by": "serve.py"}))
    print(f">>> wrote {path}", flush=True)
    return hold(executor.tunnel, executor.tunnel_failure, url)


def _close_tunnel(executor) -> None:
    tunnel = getattr(executor, "tunnel", None)
    if tunnel is not None and tunnel.poll() is None:
        tunnel.terminate()


def run_attach(args, out_root: Path) -> int:
    """Reopen a tunnel to a server this script started earlier. Starts and stops nothing on the
    host; refuses unless both adapters are still listed and answering."""
    from src.infra.endpoints.vllm import assert_local_port_free, ssh_argv

    specs = resolve_specs()
    previous = {}
    if (out_root / "server.json").is_file():
        with open(out_root / "server.json", encoding="utf-8") as f:
            previous = json.load(f)
    for label, s in specs.items():
        old = (previous.get("specs") or {}).get(label) or {}
        if old and (old.get("revision"), old.get("base_revision")) != (s.revision, s.base_revision):
            print(f"!!! {label}: the Hub now resolves to {s.revision} / base {s.base_revision}, but "
                  f"the running server was started on {old.get('revision')} / base "
                  f"{old.get('base_revision')}. Refusing to attach.", flush=True)
            return 1
    url = f"http://127.0.0.1:{args.port}/v1"
    names = {label: s.model_key for label, s in specs.items()}
    try:
        assert_local_port_free("127.0.0.1", args.port)
    except RuntimeError:
        # Typically the ssh child of a serve.py that was killed outright: it outlives its parent
        # and still forwards. If both adapters answer through it, it is usable as it is.
        try:
            seen = verify_names(url, names)
        except (requests.RequestException, SystemExit) as e:
            print(f"!!! local port {args.port} is taken and what holds it does not serve both "
                  f"adapters ({e}). Find and end that process, then rerun.", flush=True)
            return 2
        path = _write_server_json(out_root, _payload(
            url, specs, previous.get("serve_requirements") or serve_requirements(),
            previous.get("serving_env"), seen,
            {"server": args.server, "port": args.port, "attached_utc": _now(),
             "started_by": "serve.py --attach (reused a tunnel already on the port)"}))
        print(f">>> local port {args.port} already carries a working tunnel to both adapters "
              f"(left by a killed serve.py?). Wrote {path}. Nothing to hold: THIS process is "
              "not watching that tunnel.", flush=True)
        return 0
    argv, target = ssh_argv(args.server, args.ssh_key or "")
    tunnel = subprocess.Popen(
        [*argv, "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
         "-o", "ServerAliveCountMax=4", "-N",
         "-L", f"127.0.0.1:{args.port}:localhost:{args.port}", target],
        stdin=subprocess.DEVNULL)
    holding = False
    try:
        deadline = time.time() + 60
        while True:
            if tunnel.poll() is not None:
                print(f"!!! the tunnel exited ({tunnel.returncode}) before it could be used", flush=True)
                return 2
            try:
                listed_models(url)
                break
            except requests.RequestException:
                if time.time() > deadline:
                    print("!!! no vLLM answered through the tunnel within 60 s: the remote server "
                          "is not running. A plain run (without --attach) boots it.", flush=True)
                    return 2
                time.sleep(2)
        seen = verify_names(url, names)
        path = _write_server_json(out_root, _payload(
            url, specs, previous.get("serve_requirements") or serve_requirements(),
            previous.get("serving_env"), seen,
            {"server": args.server, "port": args.port, "started_by": "serve.py --attach",
             "attached_utc": _now()}))
        print(f">>> wrote {path} (serving_env carried over from the run that booted the server)",
              flush=True)
        holding = True
    finally:
        if not holding and tunnel.poll() is None:
            tunnel.terminate()
    return hold(tunnel, lambda: f"ssh tunnel to {args.server} exited ({tunnel.returncode})", url)


def run_local(args, out_root: Path) -> int:
    """Just write server.json for a server someone else started (testing)."""
    names = dict(pair.split("=", 1) for pair in args.names.split(","))
    assert set(names) == set(c.MODEL_LABELS), f"--names must give da=<n>,da_tools=<n>, got {names}"
    url = args.local_url.rstrip("/")
    fake = any(m.get("owned_by") == "fake_server" for m in listed_models(url))
    seen = verify_names(url, names)
    path = _write_server_json(out_root, {
        "base_url": url, "models": names, "serving_env": None,
        "specs": {label: {"hf_path": c.MODELS[label], "model_key": names[label]} for label in names},
        "verified": seen, "written_utc": _now(), "started_by": "serve.py --local-url", "fake": fake})
    print(f">>> wrote {path}" + (" (a fake_server.py endpoint)" if fake else ""), flush=True)
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="GPU host: an alias from ~/.ssh/config or [user@]ip:port")
    ap.add_argument("--ssh-key", default="", help="private key, for a literal ip:port")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--push-env", action="store_true",
                    help="write HF_TOKEN + HF_ORG (nothing else) to the host's .env if it has none")
    ap.add_argument("--attach", action="store_true",
                    help="only reopen the tunnel to a server already running both adapters")
    ap.add_argument("--local-url", help="base URL of a server someone else started")
    ap.add_argument("--names", help="with --local-url: da=<served name>,da_tools=<served name>")
    ap.add_argument("--out-root", default=str(c.DEFAULT_OUT_ROOT))
    args = ap.parse_args(argv)
    out_root = Path(args.out_root)
    if args.local_url:
        if not args.names or args.server:
            ap.error("--local-url takes --names and no --server")
        return run_local(args, out_root)
    if not args.server:
        ap.error("give --server, or --local-url with --names")
    return run_attach(args, out_root) if args.attach else run_remote(args, out_root)


if __name__ == "__main__":
    sys.exit(main())
