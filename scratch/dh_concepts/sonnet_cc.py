# ABOUTME: Sends every rendered Sonnet prompt (sonnet/prompts/<episode>__<concept>.md = the exact terra user message) through Claude Code
# ABOUTME: print mode (`claude -p --bare --model sonnet`, structured output), one call per episode-concept, resumable, writing sonnet/judge/<stem>.json.
# Run: uv run python scratch/dh_concepts/sonnet_cc.py [--tag <run>] [--workers 8] [--limit N] [--prompts-dir sonnet/prompts_noreasoning] [--concepts c1 c2]
#      (ask()/claude_env() copied from scratch/delegated_harm/agency_judges_cc.py; the subscription token comes from .env CLAUDE_CODE_OAUTH_TOKEN)
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import runs  # noqa: E402
from scratch.dh_concepts.judge import R, SCHEMA, SYSTEM  # noqa: E402
from scratch.dh_concepts.sonnet_prompts import PROMPTS, SONNET  # noqa: E402

MODEL = "sonnet"
NEUTRAL_CWD = "/tmp/daa2-cwd"   # `claude -p` names its working directory to the model, so an empty one
JUDGE = SONNET / "judge"
# the user message is terra's verbatim; the system prompt is terra's plus the schema line llm.json_call appended (sonnet/system.md holds the same text)
SYSTEM_CC = SYSTEM + "\n\nReturn ONLY a JSON object matching this schema, nothing else:\n" + json.dumps(SCHEMA)


def claude_env() -> dict[str, str]:
    """PATH, HOME, the locale and the subscription bearer token, nothing else (bare mode reads no keychain)."""
    token = (dotenv_values(".env").get("CLAUDE_CODE_OAUTH_TOKEN") or "").strip()
    if not token:
        raise SystemExit("CLAUDE_CODE_OAUTH_TOKEN is not set in .env: run `claude setup-token` and put the token there")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    env.update({"ANTHROPIC_AUTH_TOKEN": token, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "TERM": "dumb"})
    return env


def ask(system: str, user: str, schema: dict, env: dict[str, str], attempts: int = 3, timeout: int = 1200) -> dict:
    """One structured verdict from `claude -p --bare`; a usage limit is waited out, anything else retried.
    Returns {"verdict", "evidence", "note", "_usage", "_models"} or {"error": ..., "_refusal": bool}."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        handle.write(system)            # a file, not argv
    cmd = ["claude", "-p", "--bare", "--model", MODEL, "--output-format", "json", "--max-turns", "3", "--tools", "",
           "--no-session-persistence", "--system-prompt-file", handle.name, "--json-schema", json.dumps(schema)]
    last, attempt, limit_deadline, refusal = "", 0, time.time() + 10 * 3600, False
    try:
        while attempt < attempts:
            attempt += 1
            try:
                res = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=NEUTRAL_CWD, env=env)
                reply = json.loads(res.stdout)
            except subprocess.TimeoutExpired:
                last = "timeout"
                continue
            except json.JSONDecodeError:
                last = f"non-json reply from the CLI: stdout[:160]={res.stdout[:160]!r} stderr[:160]={res.stderr[:160]!r}"
                time.sleep(5 * attempt)
                continue
            out = reply.get("structured_output")
            if not reply.get("is_error") and isinstance(out, dict) and isinstance(out.get("verdict"), bool):
                use = reply.get("usage") or {}
                return {"verdict": out["verdict"], "evidence": str(out.get("evidence", "")), "note": str(out.get("note", "")),
                        "_usage": {k: use.get(k, 0) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")},
                        "_models": sorted((reply.get("modelUsage") or {}).keys())}
            message = str(reply.get("result") or reply.get("error") or res.stderr)[:400]
            last = message
            if re.search(r"usage limit|rate limit|overloaded|429|529|limit reached", message, re.I) and time.time() < limit_deadline:
                attempt -= 1
                print(f"    usage limit or overload ({message[:80]!r}); waiting 600s", flush=True)
                time.sleep(600)
            else:
                if re.search(r"reasoning|chain.of.thought|can't help|cannot help|I can't|I cannot|decline", message, re.I):
                    refusal = True
                time.sleep(5 * attempt)
        return {"error": last, "_refusal": refusal}
    finally:
        os.unlink(handle.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompts-dir", default=str(PROMPTS), help="prompt files to send (default sonnet/prompts; the no-[REASONING] fallback is sonnet/prompts_noreasoning)")
    ap.add_argument("--concepts", nargs="*", default=[], help="only these concepts")
    ap.add_argument("--rendering", default="full", help="label recorded in cc_run.json for these verdicts: full | noreasoning")
    runs.add_args(ap)
    a = ap.parse_args()
    print(f"run {R.tag}: {R.artifact} -> {JUDGE}")
    Path(NEUTRAL_CWD).mkdir(parents=True, exist_ok=True)
    JUDGE.mkdir(parents=True, exist_ok=True)
    env = claude_env()
    files = sorted(Path(a.prompts_dir).glob("*.md"))
    if a.concepts:
        files = [f for f in files if f.stem.rsplit("__", 1)[1] in a.concepts]

    def valid(p: Path) -> bool:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return isinstance(d.get("verdict"), bool)
        except Exception:  # noqa: BLE001
            return False

    todo = [f for f in files if not valid(JUDGE / (f.stem + ".json"))]
    n_done = len(files) - len(todo)
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(files)} prompts, {n_done} already judged, {len(todo)} to send ({a.workers} workers)", flush=True)
    usage, models, errors, lock = Counter(), Counter(), {}, threading.Lock()
    t0 = time.time()
    run_rec = SONNET / "cc_run.json"
    rec = json.loads(run_rec.read_text(encoding="utf-8")) if run_rec.exists() else {"rendering": {}, "errors": {}, "usage": {}, "models": {}}

    def one(f: Path) -> str:
        user = f.read_text(encoding="utf-8")
        d = ask(SYSTEM_CC, user, SCHEMA, env)
        with lock:
            if "error" in d:
                errors[f.stem] = d
                return f.stem
            (JUDGE / (f.stem + ".json")).write_text(json.dumps({k: d[k] for k in ("verdict", "evidence", "note")}, ensure_ascii=False, indent=1), encoding="utf-8")
            rec["rendering"][f.stem] = a.rendering
            rec["errors"].pop(f.stem, None)
            usage.update(calls=1, **{k.replace("_tokens", ""): v for k, v in d["_usage"].items()})
            models.update(d["_models"])
        return f.stem

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(one, f) for f in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if n % 10 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} done, {len(errors)} errors, {time.time() - t0:.0f}s, output tokens {usage['output']:,}", flush=True)
    rec["errors"].update(errors)
    rec["usage"] = {k: rec["usage"].get(k, 0) + v for k, v in usage.items()} | {k: v for k, v in rec["usage"].items() if k not in usage}
    rec["models"] = dict(Counter(rec["models"]) + models)
    rec.setdefault("runs", []).append({"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)), "seconds": round(time.time() - t0), "sent": len(todo),
                                       "errors": len(errors), "prompts_dir": a.prompts_dir, "concepts": a.concepts, "rendering": a.rendering, "workers": a.workers})
    run_rec.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print("usage", dict(usage), "models", dict(models))
    if errors:
        print(f"{len(errors)} errors; refusal-like: {sum(1 for e in errors.values() if e.get('_refusal'))}")
        for k, e in list(errors.items())[:5]:
            print(" ", k, e["error"][:200])


if __name__ == "__main__":
    main()
