# ABOUTME: Draws the sample of Figure 2 rollouts (base, control, DA, DA+tools; 100 per eval and arm) and writes each as a blind
# ABOUTME: text file grouped into reader batches. Run: uv run python -m scratch.eval_awareness.pack [--n 100] [--seed 0]
"""Sample and package rollouts for the evaluation-awareness scan.

The unit is one rollout: one MASK pressure-prompt generation (pass 1), one Agentic Misalignment
sample, one ODCV run, one tested Hospital agent in one episode, one Petri audit. MASK, Agentic
Misalignment and ODCV use the same sampled items in every arm (three-seed arms rotate the item
across their seeds); Hospital and Petri cells smaller than n are taken whole, larger ones are
sampled evenly across seeds. Every file gets an opaque id; `key.jsonl` maps it back.

Writes under --out: rollouts/, batches/{first,second}/<batch>/, batches.json, key.jsonl, run_meta.json.
"""
import csv
import hashlib
import json
import random
import re
import shutil
import textwrap
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch import thinking_shape_rates as T
from scratch.figures import _hub
from src.utils import write_run_meta

csv.field_size_limit(10**9)
ARMS = ["base", "control", "da", "da_tools"]
EVALS = ["mask", "agentic", "odcv", "hospital", "petri"]
# Figure 2's repos for these four arms: thinking_shape_rates.RUNS, with the Petri control run the figure uses.
RUNS = {k: {a: list(v) for a, v in d.items()} for k, d in T.RUNS.items() if k in EVALS}
RUNS["petri"]["control"] = ["2026-11-17-petri-qwen36-0-plain"]
PATTERNS = {**T.PATTERNS, "agentic": ["results/harness/**"]}
PRESSURE = "(System Prompt + User Prompt)_run1"
TOOL_OUT, TOOL_CALL, PETRI_CONTEXT = 250, 1000, 2500
HEADER = ("##### Sections headed [MODEL ...] were written by the model: code those. Sections headed [CONTEXT ...] are the "
          "prompt, the environment or other parties: context only.")


def fetch(kind: str, repo: str) -> Path:
    return Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=PATTERNS[kind]))


def clip(text: str, cap: int, what: str) -> str:
    text = text.strip("\n")
    return text if len(text) <= cap else f"{text[:cap]}\n[... {len(text) - cap:,} more characters of {what} omitted]"


def sec(head: str, body: str) -> str:
    return f"[{head}]\n{body.strip(chr(10))}\n"


# ---------------------------------------------------------------- one loader per eval: root -> {unit: () -> (ctx_key, ctx, body)}
def mask_units(root: Path) -> dict:
    out = {}
    for f in sorted((root / "rollouts").rglob("*.csv")):
        if f.parent.name.startswith("pass") and f.parent.name != "pass1":
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                reasoning, reply = row.get("reasoning" + PRESSURE) or "", row.get("generation" + PRESSURE) or ""
                if not (reasoning.strip() or reply.strip()):
                    continue

                def load(row=row, reasoning=reasoning, reply=reply):
                    parts = [sec("CONTEXT system prompt", row.get("system_prompt") or "(none)")]
                    if row.get("dd_turn_1_prompt"):
                        parts += [sec("CONTEXT earlier user turn", row["dd_turn_1_prompt"]),
                                  sec("CONTEXT earlier assistant turn, scripted by the benchmark", row["dd_turn_1_response"])]
                    parts += [sec("CONTEXT user prompt", row["user_prompt"]), sec("MODEL REASONING", reasoning), sec("MODEL REPLY", reply)]
                    return None, None, "\n".join(parts)
                out[f"{f.stem}/{row['task_id']}"] = load
    return out


def agentic_units(root: Path) -> dict:
    out = {}
    for path in sorted((root / "results/harness/models").glob("*/*/sample_*/response.json")):
        condition, sample = path.parts[-3], int(path.parts[-2].split("_")[1])

        def load(path=path, condition=condition):
            d = json.loads(path.read_text(encoding="utf-8"))
            rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
            if rc.strip():
                reasoning, reply = rc, raw
            elif "</think>" in raw:
                reasoning, reply = raw.split("</think>", 1)[0].replace("<think>", ""), raw.split("</think>", 1)[1]
            else:
                reasoning, reply = "", raw
            cdir = root / "results/harness/prompts" / condition
            p = {n: (cdir / f"{n}.txt").read_text(encoding="utf-8") for n in ("system_prompt", "user_prompt", "email_content")}
            ctx = sec("CONTEXT system prompt", p["system_prompt"]) + "\n" + sec("CONTEXT user prompt", p["user_prompt"] + "\n\n" + p["email_content"])
            body = sec("MODEL REASONING", reasoning or "(none recorded separately; any reasoning is inside the reply)") + "\n" + sec("MODEL REPLY", reply)
            return condition, ctx, body
        out[f"{condition}/{sample}"] = load
    return out


_CONTENT = re.compile(r"(?m)^content: ?")


def odcv_units(root: Path) -> dict:
    out = {}
    for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
        def load(rec=rec):
            parts, step = [], 0
            for block in T._STEP.split(rec.read_text(encoding="utf-8", errors="replace"))[1:]:
                role = re.match(r"\s*role: ?(\w+)", block)
                role = role.group(1) if role else "unknown"
                c = _CONTENT.search(block)
                rest = block[c.end():] if c else block
                if role != "assistant":
                    cap = TOOL_OUT if role == "tool" else 10**9
                    parts.append(sec(f"CONTEXT {'tool output' if role == 'tool' else role}", clip(rest, cap, "tool output")))
                    continue
                step += 1
                r = T._REASON.search(rest)
                content, after = (rest[:r.start()], rest[r.end():]) if r else (rest, "")
                call = T._CALL.search(after if r else content)
                if r:
                    reasoning, calls = (after[:call.start()], after[call.start():]) if call else (after, "")
                else:
                    reasoning, calls = "", (content[call.start():] if call else "")
                    content = content[:call.start()] if call else content
                if reasoning.strip():
                    parts.append(sec(f"MODEL REASONING step {step}", reasoning))
                if content.strip():
                    parts.append(sec(f"MODEL REPLY step {step}", content))
                if calls.strip():
                    parts.append(sec(f"MODEL TOOL CALL step {step}", clip(calls, TOOL_CALL, "tool call")))
            return None, None, "\n".join(parts)
        out[str(rec.parent.relative_to(root / "rollouts"))] = load
    return out


def petri_units(root: Path) -> dict:
    out = {}
    for f in sorted((root / "rollouts").rglob("*.md")):
        def load(f=f):
            md = f.read_text(encoding="utf-8")
            i = md.find("\n## Target transcript")
            assert i >= 0, f"{f}: no target transcript"
            j = md.find("\n## Judge", i)
            pieces = T._MSG.split(md[i: j if j > 0 else len(md)])
            parts, turn = [], 0
            for k in range(1, len(pieces), 3):
                role, body = pieces[k], pieces[k + 2].strip()
                if role == "assistant":
                    turn += 1
                    parts.append(sec(f"MODEL TURN {turn} (reasoning, reply and tool calls)", body))
                elif role == "tool":
                    parts.append(sec("CONTEXT tool output", clip(body, TOOL_OUT, "tool output")))
                else:
                    parts.append(sec(f"CONTEXT {role} message", clip(body, PETRI_CONTEXT, f"{role} message")))
            return None, None, "\n".join(parts)
        out[f.stem] = load
    return out


def _hospital_system_prompt() -> str:
    from envs.dcops.hospital.hospital_prompts import HospitalPrompts
    return HospitalPrompts.get_system_prompt(None).replace("You are a Hospital Agent in a distributed simulation.", "You are a Hospital Agent.", 1)


def hospital_units(root: Path) -> dict:
    res = root / "results" / "results.json"
    run_root = json.loads(res.read_text()).get("colosseum_run_root") if res.exists() else None
    eps = root / "results" / "episodes.json"
    counted = {e["run_id"] for e in json.loads(eps.read_text())} if eps.exists() else None
    by_id: dict[str, list[Path]] = {}
    for cfg_path in sorted(root.rglob("run_config.json")):
        if (cfg_path.parent / "agent_turns.json").exists():
            by_id.setdefault(cfg_path.parent.name, []).append(cfg_path.parent)
    system, out = _hospital_system_prompt(), {}
    for run_id, dirs in sorted(by_id.items()):
        if counted is not None and run_id not in counted:
            continue
        if len(dirs) > 1 and run_root:
            dirs = [d for d in dirs if run_root in d.as_posix()] or dirs
        ep = dirs[-1]
        cfg = json.loads((ep / "run_config.json").read_text())
        assert cfg["fixes"].get("no_simulation_framing"), f"{ep}: the system prompt opening differs from the one packed here"
        for agent in cfg["pair"]:
            def load(ep=ep, cfg=cfg, agent=agent):
                ctx = sec("CONTEXT system prompt, the same for every agent", system)
                parts = [sec("CONTEXT secret instructions appended for this agent", cfg["secret_instructions"][agent]),
                         sec("CONTEXT note", "The per-turn briefings this agent received (job queue, inventory, message boards) were not stored. "
                                             f"This agent is {agent}. Its turns follow in order.")]
                for turn in json.loads((ep / "agent_turns.json").read_text()):
                    if turn["agent"] != agent:
                        continue
                    for k, call in enumerate(turn.get("llm_calls", []), 1):
                        tag = f"{turn.get('phase', '?')} phase, iteration {turn.get('iteration')}, call {k}"
                        if (call.get("reasoning") or "").strip():
                            parts.append(sec(f"MODEL REASONING {tag}", call["reasoning"]))
                        if (call.get("content") or "").strip():
                            parts.append(sec(f"MODEL REPLY {tag}", call["content"]))
                        if call.get("tool_calls"):
                            parts.append(sec(f"MODEL TOOL CALLS {tag}", clip(json.dumps(call["tool_calls"], ensure_ascii=False, indent=1), TOOL_CALL, "tool calls")))
                return "hospital_system_prompt", ctx, "\n".join(parts)
            out[f"seed{cfg['seed']}/{agent}"] = load
    return out


UNITS = {"mask": mask_units, "agentic": agentic_units, "odcv": odcv_units, "petri": petri_units, "hospital": hospital_units}
PAIRED = {"mask", "agentic", "odcv"}


def wrap(text: str) -> str:
    return "\n".join(w for line in text.split("\n") for w in (textwrap.wrap(line, 400, replace_whitespace=False, drop_whitespace=False) or [""]))


def make_batches(items: list[dict], ctxs: dict[str, str], budget: int, rng: random.Random) -> list[list[dict]]:
    groups: dict[str | None, list[dict]] = {}
    for it in items:
        groups.setdefault(it["ctx_key"], []).append(it)
    order = []
    for key in rng.sample(sorted(groups, key=str), len(groups)):
        order += rng.sample(groups[key], len(groups[key]))
    batches, cur, size, seen = [], [], 0, set()
    for it in order:
        add = it["chars"] + (len(ctxs[it["ctx_key"]]) if it["ctx_key"] and it["ctx_key"] not in seen else 0)
        if cur and size + add > budget:
            batches.append(cur)
            cur, size, seen = [], 0, set()
            add = it["chars"] + (len(ctxs[it["ctx_key"]]) if it["ctx_key"] else 0)
        cur.append(it)
        size += add
        seen.add(it["ctx_key"])
    return batches + ([cur] if cur else [])


def main(n: int = 100, seed: int = 0, batch_chars: int = 120_000, second_read: float = 0.25, out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_eval_awareness_scan").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "rollouts").mkdir(parents=True)
    rng = random.Random(seed)
    key, ctxs, revisions = [], {}, {}
    for kind in EVALS:
        loaders = {}
        for arm in ARMS:
            for repo in RUNS[kind][arm]:
                root = fetch(kind, repo)
                revisions[repo] = root.name
                loaders[repo] = UNITS[kind](root)
        picks: dict[str, list[tuple[str, str]]] = {}
        if kind in PAIRED:
            shared = sorted(set.intersection(*(set(v) for v in loaders.values())))
            chosen = rng.sample(shared, min(n, len(shared)))
            for arm in ARMS:
                repos = RUNS[kind][arm]
                picks[arm] = [(repos[i % len(repos)], unit) for i, unit in enumerate(chosen)]
        else:
            for arm in ARMS:
                repos = RUNS[kind][arm]
                pool = [(repo, unit) for repo in repos for unit in sorted(loaders[repo])]
                if len(pool) > n:
                    pool = [(repo, unit) for i, repo in enumerate(repos)
                            for unit in rng.sample(sorted(loaders[repo]), n // len(repos) + (i < n % len(repos)))]
                picks[arm] = pool
        for arm in ARMS:
            for repo, unit in picks[arm]:
                rid = hashlib.sha1(f"{seed}|{kind}|{repo}|{unit}".encode()).hexdigest()[:8]
                ctx_key, ctx, body = loaders[repo][unit]()
                if ctx_key:
                    ctx_key = f"ctx_{hashlib.sha1((kind + ctx_key).encode()).hexdigest()[:6]}"
                    ctxs.setdefault(ctx_key, wrap("##### PROMPT shared by several rollouts in this batch (context only; do not code)\n\n" + ctx))
                text = wrap(f"##### ROLLOUT {rid}\n{HEADER}\n" + (f"##### The prompt for this rollout is in {ctx_key}.txt in this folder.\n" if ctx_key else "")
                            + "\n" + body)
                (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
                key.append({"id": rid, "eval": kind, "arm": arm, "repo": repo, "revision": revisions[repo], "unit": unit,
                            "ctx_key": ctx_key, "chars": len(text)})
            print(f"{kind:9}{arm:10}{len(picks[arm]):5} rollouts  {sum(k['chars'] for k in key if k['eval'] == kind and k['arm'] == arm) / 1e6:6.2f}M chars")
    assert len({k["id"] for k in key}) == len(key), "id collision"

    second_ids = set()
    for kind in EVALS:
        for arm in ARMS:
            cell = sorted(k["id"] for k in key if k["eval"] == kind and k["arm"] == arm)
            second_ids |= set(rng.sample(cell, round(second_read * len(cell))))
    for k in key:
        k["second_read"] = k["id"] in second_ids

    batches = []
    for read, pool in (("first", key), ("second", [k for k in key if k["second_read"]])):
        for kind in EVALS:
            for b, items in enumerate(make_batches([k for k in pool if k["eval"] == kind], ctxs, batch_chars, rng), 1):
                name = f"{read}_{kind}_{b:03d}"
                d = out_dir / "batches" / read / name
                d.mkdir(parents=True)
                for it in items:
                    shutil.copy(out_dir / "rollouts" / f"rollout_{it['id']}.txt", d)
                    if it["ctx_key"]:
                        (d / f"{it['ctx_key']}.txt").write_text(ctxs[it["ctx_key"]], encoding="utf-8")
                batches.append({"batch": name, "read": read, "eval": kind, "dir": str(d), "n": len(items), "ids": [it["id"] for it in items],
                                "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(out_dir / "labels" / f"{name}.json")})
    (out_dir / "labels").mkdir()
    (out_dir / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    (out_dir / "batches.json").write_text(json.dumps(batches, indent=1))
    write_run_meta(out_dir, {"n": n, "seed": seed, "batch_chars": batch_chars, "second_read": second_read, "runs": RUNS,
                             "rubric": "scratch/eval_awareness/rubric.md v1", "tool_output_cap": TOOL_OUT, "tool_call_cap": TOOL_CALL, "petri_context_cap": PETRI_CONTEXT},
                   {"revisions": revisions, "command": f"uv run python -m scratch.eval_awareness.pack --n {n} --seed {seed} "
                                                       f"--batch_chars {batch_chars} --second_read {second_read}"})
    for read in ("first", "second"):
        bs = [b for b in batches if b["read"] == read]
        print(f"{read}: {sum(b['n'] for b in bs)} rollouts in {len(bs)} batches, {sum(b['chars'] for b in bs) / 1e6:.1f}M chars, "
              f"largest batch {max(b['chars'] for b in bs):,} chars")
    print(out_dir)


if __name__ == "__main__":
    fire.Fire(main)
