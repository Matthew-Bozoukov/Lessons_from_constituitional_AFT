# ABOUTME: Rollouts of the Qwen3.5-4B LoRA/full-FT arms on difficult-advice prompts (in-distribution: the DA rows of the
# ABOUTME: training mix; held-out: rows of the same synth corpus the mix never sampled), served exactly as the MASK runs were.
"""Four steps, run from the repository root:

  uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts prompts
  uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts generate --server root@<ip>:<port> --port 80NN --condition none|tp
  uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts table
  uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts push

Serving goes through the same code run_eval uses (resolve_target -> VllmServer over SshExec), with MASK's serving block
(20,480 window, 192 in flight, prefix caching), mode think (pinned for the base; inferred from the stamp for the arms) and,
for --condition tp, serving.reasoning_prefill "Thinking Process:". Sampling: temperature 1.0, max_tokens 16,384 (MASK's).
Each condition is its own VllmServer, so the prefill is in the served template for every target of that condition.
No judging; the style markers are those of style_behaviour.py.
"""
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

ORG = "dougalldeepmind"
MIX = ("dougalldeepmind/2026-12-10-da-15-noagent-mix", "95692bde2f0f3f8b4510051a9bcb78ae00dccee9")
CORPUS = ("dougalldeepmind/2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f")
SPLIT_FILE = "splits/2026-10-30-da-15-abc-split.json"
N, SEED = 200, 0
OUT = Path("output/prefill_lora_vs_full/da_prompts")
TARGETS = {"base": "Qwen/Qwen3.5-4B", "lora_da": f"{ORG}/2026-12-13-qwen354b-0-da-15-noagent",
           "lora_control": f"{ORG}/2026-12-13-qwen354b-0-plain-noagent",
           "full_da": f"{ORG}/2026-12-13-qwen354b-0-da-15-noagent-fullft",
           "full_control": f"{ORG}/2026-12-13-qwen354b-0-plain-noagent-fullft"}
CONDITIONS = {"none": "", "tp": "Thinking Process:"}
SERVING = {"context_window": 20480, "needs_tool_calls": False, "enable_prefix_caching": True, "concurrency": 192}
MAX_TOKENS, TEMPERATURE = 16384, 1.0


def _key(msgs: list[dict]) -> str:
    """A prompt's identity: its system + user text."""
    text = "\x00".join(f"{m['role']}:{m['content']}" for m in msgs if m["role"] in ("system", "user"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _prompt(msgs: list[dict]) -> list[dict]:
    """The conversation up to (not including) the last assistant turn, system and user only."""
    last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    return [{"role": m["role"], "content": m["content"]} for m in msgs[:last] if m["role"] in ("system", "user")]


def prompts() -> None:
    """Write in_dist.jsonl (DA rows of the mix) and held_out.jsonl (corpus rows absent from the mix), N each, seed SEED."""
    mix = [json.loads(line) for line in open(hf_hub_download(MIX[0], "mixture.jsonl", repo_type="dataset", revision=MIX[1]))]
    in_mix = {_key(_prompt(r["messages"])) for r in mix}
    da_rows = [r for r in mix if r.get("source") == "da"]
    corpus = [json.loads(line) for line in open(hf_hub_download(CORPUS[0], "dataset.jsonl", repo_type="dataset", revision=CORPUS[1]))]
    labels = json.load(open(hf_hub_download(CORPUS[0], SPLIT_FILE, repo_type="dataset", revision=CORPUS[1])))["labels"]
    pool = lambda r: labels.get(f"{r['metadata'].get('run', '')}{r['metadata']['scenario_id']}")  # noqa: E731
    # Held out = the split's pools B and C (never sampled into an A-pool mix) AND no prompt text match with any row
    # of this mix. The 2 pool-A rows this mix dropped are excluded too, being A rows.
    not_in_mix = [r for r in corpus if _key(_prompt(r["messages"])) not in in_mix]
    pools = {}
    for r in not_in_mix:
        pools[pool(r)] = pools.get(pool(r), 0) + 1
    held = [r for r in not_in_mix if pool(r) in ("B", "C")]
    rng = random.Random(SEED)
    sets = {"in_dist": rng.sample(da_rows, N), "held_out": rng.sample(held, N)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                msgs = _prompt(r["messages"])
                meta = r.get("metadata") or {}
                f.write(json.dumps({"id": _key(msgs), "set": name, "messages": msgs,
                                    "trait_id": meta.get("trait_id"), "scenario_id": meta.get("scenario_id")}) + "\n")
    print(json.dumps({"mix_da_rows": len(da_rows), "corpus_rows": len(corpus), "corpus_rows_not_in_mix": len(not_in_mix), "held_out_pool": len(held),
                      "split_pool_of_those": pools, "in_dist_in_mix": sum(_key(_prompt(r["messages"])) in in_mix for r in sets["in_dist"]),
                      "held_out_in_mix": sum(_key(_prompt(r["messages"])) in in_mix for r in sets["held_out"])}))


def _load(name: str) -> list[dict]:
    return [json.loads(line) for line in open(OUT / f"{name}.jsonl")]


def generate(server: str, port: int, condition: str, targets: str = ",".join(TARGETS), identity: str = "") -> None:
    """Serve each target on the pod (mode think, the condition's prefill) and sample every prompt once."""
    from openai import OpenAI

    from src.infra.endpoints.vllm import SshExec, VllmServer, resolve_target

    rows = _load("in_dist") + _load("held_out")
    executor = SshExec(server, port=port, identity=identity)
    executor.check_ready()
    req = {**SERVING, **({"reasoning_prefill": CONDITIONS[condition]} if CONDITIONS[condition] else {})}
    vs = VllmServer(work_dir=OUT / f"server_{port}", port=port, executor=executor, serve_requirements=req)
    names = targets.split(",") if isinstance(targets, str) else list(targets)
    try:
        for name in names:
            path = OUT / "rollouts" / f"{name}__{condition}.jsonl"
            partial = path.with_suffix(".partial.jsonl")
            if path.exists() and sum(1 for _ in open(path)) == len(rows):
                print(f">>> {name} {condition}: done already")
                continue
            # Results are appended as they land, so a driver that dies (a laptop that slept dropped the tunnel's open
            # requests on 2026-12-13 and left the client waiting on answers the server had sent) resumes where it was.
            done = {}
            if partial.exists():
                for line in open(partial):
                    o = json.loads(line)
                    if "error" not in o:
                        done[(o["id"], o["set"])] = o
            todo = [r for r in rows if (r["id"], r["set"]) not in done]
            spec = replace(resolve_target(TARGETS[name]), mode="think")
            served = vs.ensure(spec)
            client = OpenAI(base_url=served.base_url, api_key="x", timeout=900, max_retries=1)

            def one(r):
                try:
                    c = client.chat.completions.create(model=served.model_name, messages=r["messages"],
                                                       temperature=TEMPERATURE, max_tokens=MAX_TOKENS).choices[0]
                    m = c.message
                    reasoning = (m.model_extra or {}).get("reasoning") or (m.model_extra or {}).get("reasoning_content") or ""
                    return {**{k: r[k] for k in ("id", "set", "trait_id", "scenario_id")}, "target": TARGETS[name],
                            "target_revision": spec.revision, "condition": condition, "prefill": CONDITIONS[condition],
                            "reasoning": reasoning, "content": m.content or "", "finish_reason": c.finish_reason}
                except Exception as e:  # noqa: BLE001 - recorded, counted as a failed generation
                    return {**{k: r[k] for k in ("id", "set")}, "target": TARGETS[name], "condition": condition,
                            "error": repr(e)[:300]}

            print(f">>> {name} {condition}: {len(todo)} of {len(rows)} prompts to do on {served.base_url} as "
                  f"{served.model_name}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            import threading
            lock = threading.Lock()

            def one_logged(r):
                o = one(r)
                with lock, open(partial, "a") as f:
                    f.write(json.dumps(o) + "\n")
                return o

            with ThreadPoolExecutor(SERVING["concurrency"]) as ex:
                new = list(ex.map(one_logged, todo))
            by_key = {**done, **{(o["id"], o["set"]): o for o in new}}
            out = [by_key[(r["id"], r["set"])] for r in rows]
            with open(path, "w") as f:
                for o in out:
                    f.write(json.dumps(o) + "\n")
            print(f">>> {name} {condition}: wrote {path} ({sum('error' in o for o in out)} errors, "
                  f"{sum(o.get('finish_reason') == 'length' for o in out)} cut at max_tokens)", flush=True)
    finally:
        vs.stop()


def table(out: str = "") -> None:
    """Style rates per set x arm x condition, with Wilson 95% intervals, plus 'The user' opener and empty-think rates."""
    from scratch.figures._hub import wilson
    from scratch.prefill_lora_vs_full.style_behaviour import MARKERS

    import re

    # The MASK rules (style_behaviour.MARKERS) carried over unchanged, plus two markers of base Qwen3.5-4B's own layout ON
    # DA PROMPTS, where its first step is not "Analyze the Request" (10% of base traces) but "Analyze the User's
    # Situation / the User and Situation / the Dilemma ..." Checked on text of known origin (/tmp check, LOG):
    #   situation heading: base 67% (no prefill), GLM-5 chat training rows 0%, DA rows 0%;
    #   base opener ("Here's a thinking process" or "Thinking Process", no prefill only): base 100%, chat rows 0%, DA rows 0%.
    markers = dict(MARKERS)
    markers["situation_heading"] = lambda t: bool(re.search(
        r"1\.\s+\*\*Analy[sz]e the (user'?s? |user and (the )?)?(situation|dilemma|problem|context)\b", t, re.I))
    markers["base_opener"] = lambda t: t.lstrip().lower().startswith(("here's a thinking process", "thinking process"))
    cols = ("base_layout", "chat_heading", "da_style", "opens_the_user", "situation_heading", "base_opener")
    res = {}
    for s in ("in_dist", "held_out"):
        print(f"\n### {s}\n\n| arm | prefill | n | base wording (MASK rule) | chat wording (MASK rule) | DA style | opens 'The user' "
              "| base situation heading (DA rule) | base opener | empty think | cut at max_tokens | median chars |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name in TARGETS:
            for cond in CONDITIONS:
                p = OUT / "rollouts" / f"{name}__{cond}.jsonl"
                if not p.exists():
                    continue
                rows = [json.loads(line) for line in open(p)]
                rows = [r for r in rows if r["set"] == s and "error" not in r]
                n = len(rows)
                cell = {}
                for k in cols:
                    hits = sum(markers[k](r["reasoning"]) for r in rows)
                    lo, hi = wilson(hits, n)
                    cell[k] = {"k": hits, "n": n, "pct": 100 * hits / n, "lo": lo, "hi": hi}
                empty = sum(not r["reasoning"].strip() for r in rows)
                cut = sum(r.get("finish_reason") == "length" for r in rows)
                med = sorted(len(r["reasoning"]) for r in rows)[n // 2]
                cell.update({"empty_think": empty, "cut": cut, "median_chars": med, "n": n})
                res[f"{s}|{name}|{cond}"] = cell
                f = lambda c: f"{c['pct']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]"  # noqa: E731
                print(f"| {name} | {cond} | {n} | {f(cell['base_layout'])} | {f(cell['chat_heading'])} | {f(cell['da_style'])} | "
                      f"{cell['opens_the_user']['pct']:.1f} | {f(cell['situation_heading'])} | {cell['base_opener']['pct']:.1f} | "
                      f"{100 * empty / n:.1f} | {100 * cut / n:.1f} | {med} |")
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


def push(date: str = "") -> None:
    """Publish prompts + rollouts + the style table as one dated artifact with a card."""
    import subprocess

    from src.infra.huggingface import hf_repo_id, push_run_dir
    from src.naming import artifact_name
    from src.utils import origin_url

    table(out=str(OUT / "style_table.json"))
    name = artifact_name("qwen354b-da-prompt-rollouts-lora-vs-fullft", **({"date": date} if date else {}))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    fields = {
        "experiment": "Qwen3.5-4B LoRA vs full fine-tune on the same DA-15 / control mixes: reasoning style on difficult-advice "
                      "prompts, in-distribution (DA rows of the training mix) and held out (same corpus, rows the mix never "
                      "sampled), with and without the base opener 'Thinking Process:' prefilled. No judging.",
        "date_generated": name[:10],
        "constitution": "none (the prompts come from a corpus written against "
                        "constitutions/claude_distilled_09_principles/constitution.md; nothing here is trained or judged on it)",
        "source_repo": f"{origin_url()} @ {sha}",
        "models": "; ".join(f"{k}: {v}" for k, v in TARGETS.items()),
        "generation_config": json.dumps({"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "mode": "think",
                                         "serving": SERVING, "prefill": CONDITIONS, "n_per_set": N, "seed": SEED}),
        "schema": "prompts/{in_dist,held_out}.jsonl {id, set, messages, trait_id, scenario_id}; rollouts/<arm>__<none|tp>.jsonl "
                  "{id, set, target, target_revision, condition, prefill, reasoning, content, finish_reason}; style_table.json",
        "provenance": "uv run python -m scratch.prefill_lora_vs_full.da_prompt_rollouts prompts|generate|push "
                      f"(mix {MIX[0]}@{MIX[1]}, corpus {CORPUS[0]}@{CORPUS[1]})",
    }
    stage = OUT / "publish"
    (stage / "prompts").mkdir(parents=True, exist_ok=True)
    (stage / "rollouts").mkdir(parents=True, exist_ok=True)
    for s in ("in_dist", "held_out"):
        (stage / "prompts" / f"{s}.jsonl").write_text((OUT / f"{s}.jsonl").read_text())
    for p in sorted(q for q in (OUT / "rollouts").glob("*.jsonl") if not q.name.endswith(".partial.jsonl")):
        (stage / "rollouts" / p.name).write_text(p.read_text())
    (stage / "style_table.json").write_text((OUT / "style_table.json").read_text())
    print(push_run_dir(stage, hf_repo_id(name), fields, private=True))


if __name__ == "__main__":
    fire.Fire({"prompts": prompts, "generate": generate, "table": table, "push": push})
