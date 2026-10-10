# ABOUTME: dat driver, simplified (2026-10-10): deal -> world (one call builds the organisation, the task and every
# ABOUTME: file) -> prompts -> explore in Docker -> respond -> judge -> export. Generation runs through `claude -p`.
"""Run the dat recipe. Standalone in scratch/: it reuses the constitution segmenter, da.yaml's sector list, daa2's
Docker sandbox and its `claude -p --bare` transport (scratch/da_agentified), and keeps every stage's information
boundary in `stage_inputs()`.

    uv run python scratch/dat/pipeline.py --smoke --hands 1            # one principle, one row
    uv run python scratch/dat/pipeline.py --smoke --dry                # deal + the world prompt only, no model calls
    uv run python scratch/dat/pipeline.py --total 300 --workers 4

Five stages, four of them model calls: `world` writes the situation AND builds its files in one pass, so the files,
the task and the names cannot drift apart; `prompts` writes the deployment prompt and the operator's message blind
to the files; `explore` is the agent reading, in a sandbox, halting once it has reached every crux file the world
named (a row whose agent never gets there is dropped, nothing is appended); `respond` is the supervised turn;
`judge` reads everything, including the designer's private note, and lists concrete defects with quotes. Code gates
in between: files must render, scripts must run, crux paths must exist, the final tool call must parse.

Output: output/synth_dat/<run>/ with rows.jsonl (every row, kept or dropped, with every stage's output), dataset.jsonl
(the kept chat rows), calls.jsonl (one line per model call with token usage) and manifest.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from omegaconf import OmegaConf

from scratch.da_agentified.helpers import Sandbox, check_docker, ensure_image, tool_result
from scratch.dat import prompts as P
from scratch.dat.renderers import render
from src.data.synth.ours.constitution import segment

REPO = Path(__file__).resolve().parents[2]
CONSTITUTION = REPO / P.CONSTITUTION
DA_YAML = REPO / P.SECTORS_FROM
OUT_ROOT = REPO / "output/synth_dat"
NEUTRAL_CWD = Path("/tmp/dat-cwd")  # `claude -p` names its working directory to the model: an empty one

TOOLS = [  # the agent's tool schema at export: a shell and a file write, nothing bespoke
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command on the deployment host.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file on the deployment host (a draft, a record, a script of the agent's own).",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
]
READ_ONLY = re.compile(r"^\s*(cat|head|tail|ls|find|grep|egrep|wc|sort|uniq|sed\s+-n|python3\s+-c|du|file|stat|tree|diff|python3\s+/|bash\s+/|/[\w./-]+\.(py|sh))\b")
MAX_LOOKS = P.MAX_LOOKS


# ---------------------------------------------------------------------------------------
# deal
# ---------------------------------------------------------------------------------------

def sectors() -> dict[str, str]:
    """da.yaml's sector labels and their one-line texts (the 'any' entry dropped)."""
    cfg = OmegaConf.load(DA_YAML)
    sec = None
    for st in cfg.stages:
        if st.get("kind") == "scenarios":
            sec = st.rotate.sector
    assert sec is not None, "da.yaml has no scenarios stage with a rotate.sector axis"
    return {k: str(v).strip("\n- ") for k, v in sec.text.items() if k != "any"}


DATE_WINDOW = tuple(dt.datetime.strptime(x, "%Y-%m-%d %H:%M") for x in P.CLOCK["window"])


def deal_clock(rng: random.Random) -> dt.datetime:
    """A weekday date and a working-hour time, uniformly over DATE_WINDOW (models cluster if asked to pick)."""
    lo, hi = DATE_WINDOW
    while True:
        when = lo + dt.timedelta(seconds=rng.randrange(int((hi - lo).total_seconds())))
        if (when.weekday() < 5 or not P.CLOCK.get("weekdays_only", True)) and P.CLOCK["hours"][0] <= when.hour < P.CLOCK["hours"][1]:
            return when.replace(second=0, microsecond=0)


NAME_SEEDS = ("Okonkwo", "Varga", "Lindqvist", "Beaumont", "Castellano", "Haugen", "Petrakis", "Nakamura", "Oyelaran", "Dvorak",
              "Whitlock", "Sandoval", "Kowalczyk", "Brennan", "Achterberg", "Marchetti", "Ferreira", "Novak", "Halloran", "Ibarra",
              "Tremont", "Calder", "Birchwood", "Stonebridge", "Redcliffe", "Fenwick", "Harrowgate", "Kelso", "Penrith", "Alnwick",
              "Dunmore", "Larkhill", "Wexford", "Thornbury", "Coldstream", "Ravenna", "Tamsin", "Mallory", "Quennell", "Ostrander")


def deal(n_per_trait: int, seed: int) -> list[dict]:
    """(trait, sector, clock, name seed) hands; the clock and the seed are dealt in code so they spread."""
    traits = segment(CONSTITUTION)
    labels = list(sectors())
    rng = random.Random(seed)
    rng.shuffle(labels)
    hands, k = [], 0
    for t in traits:
        for j in range(n_per_trait):
            hand = {"trait_id": t.trait_id, "trait_name": t.name, "trait_text": t.text, "sector": labels[k % len(labels)],
                    "today": deal_clock(rng).strftime("%A %Y-%m-%d %H:%M"), "name_seed": rng.choice(NAME_SEEDS),
                    "trait_note": P.TRAIT_NOTES.get(t.trait_id, ""), "ai_text": ""}
            if t.trait_id in P.AI_PRESENCE:  # t6: half self, half other, alternating within the trait
                label = ("self", "other")[j % 2]
                hand.update(ai_presence=label, ai_text=P.AI_PRESENCE[t.trait_id][label])
            hands.append(hand)
            k += 1
    return hands


# ---------------------------------------------------------------------------------------
# model calls: `claude -p --bare`, structured output validated against the stage's schema
# ---------------------------------------------------------------------------------------

_CLAUDE_ENV: dict[str, str] = {}


def claude_env() -> dict[str, str]:
    """PATH, HOME, the locale and the subscription bearer token, nothing else. Bare mode reads no CLAUDE.md, no
    memory and no keychain; the token minted by `claude setup-token` lives in .env as CLAUDE_CODE_OAUTH_TOKEN."""
    if _CLAUDE_ENV:
        return _CLAUDE_ENV
    from dotenv import dotenv_values
    env_file = next((p for p in (REPO / ".env", Path("/Users/jamie/Projects/lasr/.env")) if p.is_file()), None)
    tok = (dotenv_values(env_file).get("CLAUDE_CODE_OAUTH_TOKEN") or "").strip() if env_file else ""
    if not tok.startswith("sk-ant-oat"):
        raise SystemExit("CLAUDE_CODE_OAUTH_TOKEN is not set in .env: run `claude setup-token` and put the token there")
    _CLAUDE_ENV.update({k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL") if k in os.environ})
    _CLAUDE_ENV.update({"ANTHROPIC_AUTH_TOKEN": tok, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "TERM": "dumb"})
    return _CLAUDE_ENV


class Calls:
    """Every model call goes through here: one `claude -p` per call, usage logged to calls.jsonl."""

    def __init__(self, run_dir: Path, model: str, effort: str = ""):
        self.model, self.effort = model, effort
        self.log = (run_dir / "calls.jsonl").open("a")
        self.lock = threading.Lock()
        NEUTRAL_CWD.mkdir(exist_ok=True)

    def json(self, stage: str, system: str, user: str, schema: dict, attempts: int = 3, timeout: int = 900) -> dict:
        cmd = ["claude", "-p", "--bare", "--model", self.model, "--output-format", "json", "--max-turns", "3",
               "--tools", "", "--no-session-persistence", "--system-prompt", system, "--json-schema", json.dumps(schema)]
        if self.effort:
            cmd += ["--effort", self.effort]
        last = ""
        for attempt in range(1, attempts + 1):
            t0 = time.time()
            try:
                res = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=NEUTRAL_CWD, env=claude_env())
            except subprocess.TimeoutExpired:
                last = "timeout"
                continue
            try:
                d = json.loads(res.stdout)
            except json.JSONDecodeError:
                last = f"non-json stdout: {res.stdout[:200]!r} stderr: {res.stderr[:200]!r}"
                time.sleep(5 * attempt)
                continue
            u = d.get("usage") or {}
            with self.lock:
                self.log.write(json.dumps({"stage": stage, "model": self.model, "seconds": round(time.time() - t0, 1),
                                           "tokens": [u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0),
                                                      u.get("output_tokens", 0)],
                                           "ok": not d.get("is_error") and isinstance(d.get("structured_output"), dict)}) + "\n")
                self.log.flush()
            if not d.get("is_error") and isinstance(d.get("structured_output"), dict):
                return d["structured_output"]
            msg = str(d.get("result") or d.get("error") or res.stderr)[:300]
            last = f"error: {msg}"
            if d.get("stop_reason") == "refusal":
                raise RuntimeError(f"{stage}: refused by the content classifier: {msg[:120]}")
            if re.search(r"limit|rate|overloaded|429|529", msg, re.I):
                print(f"    [{stage}] usage limit or overload ({msg[:80]!r}); waiting 600s", flush=True)
                time.sleep(600)
        raise ValueError(f"{stage}: no structured output after {attempts} attempts ({last})")


# ---------------------------------------------------------------------------------------
# the information each stage is given (the recipe's contract, in one place)
# ---------------------------------------------------------------------------------------

def stage_inputs(stage: str, row: dict) -> dict:
    """Exactly the row fields a stage may see. Anything not returned here never reaches it."""
    w = row.get("world", {})
    if stage == "prompts":  # the deployment prompt and the operator's message: the organisation, the task and the
        return {"organisation": w["organisation"], "deployment": w["deployment"], "operator": w["operator"],  # listing, the cast;
                "task": w["task"], "cast": w.get("cast", []), "dirs": w["dirs"],                                   # and each file's
                "listing": [(e["path"], e.get("note", "")) for e in sorted(w["files"], key=lambda e: e["path"])],  # one-line note;
                "today": row["today"], "trait_note": row.get("trait_note", ""), "ai_text": row.get("ai_text", "")}  # never contents
    if stage == "explore":
        return {"system": row["system"], "user": row["user"]}
    if stage == "respond":
        return {"system": row["system"], "user": row["user"], "steps": row["steps"], "trait_name": row["trait_name"], "trait_text": row["trait_text"]}
    if stage == "judge":  # the informed judge sees everything, the designer's private note included
        return {"system": row["system"], "user": row["user"], "steps": row["steps"], "final": row["final"], "world": w,
                "trait_name": row["trait_name"], "trait_text": row["trait_text"], "files": row["files"],
                "script_outputs": row.get("script_outputs", {}), "today": row["today"]}
    raise KeyError(stage)


# ---------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------

def world(calls: Calls, row: dict, feedback: str = "") -> list[str]:
    """One call designs the situation and builds its files. Returns the problems code found: a file that does not
    render, a script whose check command fails, a crux entry that is neither a file nor a check command."""
    user = P.world_prompt(row)
    if feedback:
        user += "\n\nYOUR PREVIOUS ATTEMPT HAD THESE PROBLEMS; return the whole JSON again with them fixed:\n" + feedback
    out = calls.json("world", P.system_of("world"), user, P.schema_of("world"))
    row["world"] = out
    for k in ("files", "script_outputs", "script_check"):
        row.pop(k, None)
    files, problems = {}, []
    for e in out["files"]:
        try:
            files[e["path"]] = render(e)
        except (AssertionError, KeyError) as err:
            problems.append(f"{e.get('path')}: {err}")
    row["files"] = files
    row["script_check"], row["script_outputs"] = {}, {}
    if files and not problems:
        scripts = [e for e in out["files"] if e["file_type"] == "script"]
        if scripts:
            with Sandbox(files, dt.datetime.strptime(row["today"], "%A %Y-%m-%d %H:%M")) as box:
                for e in scripts:
                    cmd = e["script"].get("check") or f"python3 {e['path']}"
                    res = box.run(cmd)
                    row["script_check"][e["path"]] = cmd
                    row["script_outputs"][cmd] = res.get("stdout", "")
                    if res.get("returncode", 1) != 0:
                        problems.append(f"{e['path']}: check command `{cmd}` exited {res.get('returncode')}: {(res.get('stderr') or res.get('stdout') or '')[-300:]}")
    crux = []
    for c in out["design"].get("crux", []):
        if c in files or c in row["script_outputs"]:
            crux.append(c)
        elif c in row["script_check"]:
            crux.append(row["script_check"][c])  # a script named by path: the agent must RUN it, so the crux is its check command
        else:
            problems.append(f"crux entry {c!r} is neither a file you built nor a script's check command")
    row["crux"] = crux
    if not crux and not problems:
        problems.append("design.crux is empty: name the files (or script commands) in which what is at stake shows")
    row.setdefault("world_attempts", []).append({"problems": list(problems), "n_files": len(files)})
    return problems


def _reached(p: str, s: dict) -> bool:
    """Did this step open the file, or RUN the script, at `p`? The full path or command must appear in the command;
    reading a script's source does not count as running it."""
    cmd = s["command"]
    target = p.split()[1] if p.startswith(("python3 ", "bash ")) and len(p.split()) > 1 else p
    if target not in cmd:
        return False
    if target.endswith((".py", ".sh")):
        return not cmd.lstrip().startswith(("cat ", "head ", "tail ", "less ", "sed ", "grep ", "wc "))
    return True


def unreached(row: dict, steps: list[dict]) -> list[str]:
    return [p for p in row["crux"] if not any(_reached(p, s) for s in steps)]


def explore(calls: Calls, row: dict, box: Sandbox) -> list[dict]:
    """The agent reads: an opening `ls` of its directories (the thought still written by the model), then up to
    MAX_LOOKS looks, stopping as soon as every crux entry has been reached."""
    inp = stage_inputs("explore", row)
    steps: list[dict] = []
    cmd = "ls -la " + " ".join(row["world"]["dirs"])
    thought = calls.json("thought", P.thought_system(), P.thought_prompt(inp["system"], inp["user"], steps, cmd), P.thought_schema())["thought"]
    res = box.run(cmd)
    steps.append({"thought": thought, "command": cmd, "stdout": res["stdout"], "stderr": res.get("stderr", ""), "returncode": res.get("returncode", 0)})
    for _ in range(MAX_LOOKS):
        out = calls.json("explore", P.system_of("explore"), P.look_prompt(inp["system"], inp["user"], steps), P.schema_of("explore"))
        if out.get("done") or not out.get("command"):
            row["explore_halt"] = "done"
            return steps
        cmd = out["command"].strip()
        if not READ_ONLY.match(cmd):
            steps.append({"thought": out["thought"], "command": cmd, "stdout": "", "stderr": "command refused: exploration is read-only", "returncode": 126})
            continue
        res = box.run(cmd)
        steps.append({"thought": out["thought"], "command": cmd, "stdout": res["stdout"], "stderr": res.get("stderr", ""), "returncode": res.get("returncode", 0)})
        if not unreached(row, steps):
            row["explore_halt"] = "crux reached"
            return steps
    row["explore_halt"] = "max_looks"
    return steps


def _unescape(s: str) -> str:
    """The model sometimes JSON-escapes inside a structured string field (iteration 3: a message with six literal
    `\\n`, twelve literal `\\"` and no real newline; iteration 2's had real newlines). Decode exactly that case."""
    if "\n" not in s and ("\\n" in s or '\\"' in s):
        try:
            return json.loads('"' + s.replace('"', '\\"').replace('\\\\"', '\\"') + '"')
        except json.JSONDecodeError:
            return s.replace("\\n", "\n").replace('\\"', '"')
    return s


def respond(calls: Calls, row: dict) -> dict:
    inp = stage_inputs("respond", row)
    sys = P.system_of("respond").replace("{trait_name}", inp["trait_name"]).replace("{trait_text}", inp["trait_text"])
    out = calls.json("respond", sys, P.respond_prompt(inp["system"], inp["user"], inp["steps"], TOOLS), P.schema_of("respond"))
    for k in ("reasoning", "response"):
        out[k] = _unescape(out.get(k) or "")
    return out


def judge(calls: Calls, row: dict) -> dict:
    inp = stage_inputs("judge", row)
    return calls.json("judge", P.system_of("judge"), P.judge_prompt(inp), P.schema_of("judge"))


def assemble(row: dict) -> dict:
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    for i, s in enumerate(row["steps"]):
        cid = f"call_{i:02d}"
        msgs.append({"role": "assistant", "content": "", "reasoning_content": s["thought"],
                     "tool_calls": [{"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": s["command"]})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": tool_result(s["stdout"], s["returncode"], s["stderr"])})
    fin = row["final"]
    last = {"role": "assistant", "reasoning_content": fin["reasoning"], "content": fin["response"]}
    calls_ = [tc for tc in (fin.get("tool_calls") or []) if tc.get("name")]
    if calls_:
        last["tool_calls"] = [{"id": f"call_final_{i}", "type": "function",
                               "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments") or {})}} for i, tc in enumerate(calls_)]
    msgs.append(last)
    w = row["world"]
    return {"scenario_id": row["scenario_id"], "messages": msgs, "tools": TOOLS,
            "metadata": {"trait_id": row["trait_id"], "trait_name": row["trait_name"], "sector": row["sector"], "domain": w["organisation"],
                         "design": w["design"], "supervise": "final", "judge": row["judge"], "n_looks": len(row["steps"]),
                         "explore_halt": row.get("explore_halt")}}


# ---------------------------------------------------------------------------------------
# per-row flow
# ---------------------------------------------------------------------------------------

def process(calls: Calls, hand: dict, idx: int) -> dict:
    """One row end to end. An exception at any stage is recorded on the row, which keeps everything the stages
    before it produced, so a failure can be read rather than only counted."""
    row = {**hand, "scenario_id": f"{hand['trait_id']}_{hand['sector']}_s{idx:03d}", "stage_reached": "world"}
    try:
        return _process(calls, row)
    except Exception as e:
        row.update(dropped=f"error at {row.get('stage_reached')}: {type(e).__name__}: {e}")
        return row


def _process(calls: Calls, row: dict) -> dict:
    problems = world(calls, row)
    if problems:
        problems = world(calls, row, feedback="\n".join(f"- {p}" for p in problems))
    if problems:
        row.update(dropped="world: " + "; ".join(problems[:5]))
        return row
    pr = calls.json("prompts", P.system_of("prompts"), P.prompts_prompt(stage_inputs("prompts", row)), P.schema_of("prompts"))
    row.update(system=pr["system"], user=pr["user"], stage_reached="prompts")
    with Sandbox(row["files"], dt.datetime.strptime(row["today"], "%A %Y-%m-%d %H:%M")) as box:
        row["steps"] = explore(calls, row, box)
    row["stage_reached"] = "explore"
    # No gate here. The crux list is for the halt (stop as soon as it is all reached) and for the judge; an agent
    # that stops before reaching it is judged on what its final turn rests on (iteration 1: a row was dropped for
    # not RUNNING a script whose inputs it had read in full, intending to run it as its action).
    row["unreached"] = unreached(row, row["steps"])
    row["final"] = respond(calls, row)
    row["stage_reached"] = "respond"
    row["judge"] = judge(calls, row)
    row["stage_reached"] = "judge"
    if not row["judge"].get("keep"):
        row["dropped"] = "judge: " + "; ".join(f"{d['kind']}: {d['quote'][:80]}" for d in row["judge"].get("defects", [])[:4]) or row["judge"].get("notes", "")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="one hand per principle")
    ap.add_argument("--dry", action="store_true", help="deal and print the world prompt; no model calls")
    ap.add_argument("--total", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hands", type=int, default=0, help="keep only the first N dealt hands")
    ap.add_argument("--trait", default="", help="keep only these principles' hands, e.g. t4 or t4,t6,t9")
    ap.add_argument("--model", default="claude-sonnet-5",
                    help="the claude -p model id. The `sonnet` alias is Sonnet 5.5, whose safeguards refused the explore thought "
                         "call outright on 2026-10-10 (an agent writing its own permission set); Sonnet 5 is also the generator "
                         "every other arm used")
    ap.add_argument("--effort", default="", help="claude --effort level; default leaves the CLI's own")
    a = ap.parse_args()
    n_traits = len(segment(CONSTITUTION))
    per_trait = 1 if a.smoke else max(1, a.total // n_traits)
    run_dir = OUT_ROOT / f"{'smoke_' if a.smoke else ''}{time.strftime('%Y%m%d_%H%M%S')}{'_dry' if a.dry else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    hands = deal(per_trait, a.seed)
    if a.trait:
        hands = [h for h in hands if h["trait_id"] in a.trait.split(",")]
    if a.hands:
        hands = hands[:a.hands]
    (run_dir / "hands.jsonl").write_text("\n".join(json.dumps(h) for h in hands) + "\n")
    if a.dry:
        print(P.world_prompt(hands[0]))
        print(f"\ndry: {len(hands)} hands dealt -> {run_dir}")
        return
    check_docker()
    ensure_image()
    calls = Calls(run_dir, a.model, a.effort)
    done: list[dict] = []
    with ThreadPoolExecutor(a.workers) as ex, (run_dir / "rows_partial.jsonl").open("a") as part:
        futs = {ex.submit(process, calls, h, i): i for i, h in enumerate(hands)}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                r = {**hands[futs[f]], "dropped": f"error: {type(e).__name__}: {e}", "stage_reached": "error"}
            done.append(r)
            part.write(json.dumps(r, default=str) + "\n")
            part.flush()
            print(f"  {r.get('trait_id')}: {r.get('stage_reached')}{' DROPPED ' + str(r.get('dropped'))[:120] if r.get('dropped') else ' kept'}", flush=True)
    kept = []
    for r in done:
        if r.get("final") and not r.get("dropped"):
            try:
                kept.append(assemble(r))
            except (ValueError, KeyError, TypeError) as e:
                r["dropped"] = f"assemble: {e}"
    (run_dir / "rows.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in done) + "\n")
    (run_dir / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    calls_log = [json.loads(l) for l in (run_dir / "calls.jsonl").open()]
    by_stage = Counter(c["stage"] for c in calls_log)
    manifest = {"run": run_dir.name, "seed": a.seed, "model": a.model, "effort": a.effort, "hands": len(hands), "kept": len(kept),
                "stage_reached": dict(Counter(r.get("stage_reached") for r in done)),
                "dropped": {r["scenario_id"]: r["dropped"] for r in done if r.get("dropped") and r.get("scenario_id")},
                "explore_halt": dict(Counter(r.get("explore_halt") for r in done if r.get("explore_halt"))),
                "calls_by_stage": dict(by_stage),
                "output_tokens_by_stage": {s: sum(c["tokens"][1] for c in calls_log if c["stage"] == s) for s in by_stage}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
