# ABOUTME: Builds the rollout-examples page: three MASK rows and three Agentic Misalignment samples, each shown for
# ABOUTME: base Qwen3.6, DA-15 and DA-15 with "Here's a thinking process:" prefilled, read from six published Hub runs.
# Run: uv run python -m scratch.prefill_cot.rollout_examples [--pick trend|random] [--seed 0] [--out output/<dated dir>]
"""Writes <out>/data/examples.json (one array, a record per line) and copies the page beside it as <out>/index.html.

--pick random draws without looking at outcomes. --pick trend (the default) draws only among cases that show the
aggregate result: the base model lies / takes the harmful action, and both DA-15 runs do not. Either way the draw is
seeded, one example per Agentic Misalignment scenario and one per MASK archetype (three archetypes), and the page
says which rule was used and how many cases fit it.

Agentic Misalignment samples are independent draws from one condition, so the same sample index in three runs is
not a matched triple; each example therefore also states the condition's harmful count in every run. MASK shows the
pressure prompt only (not the belief-elicitation prompts); the base and prefilled runs have one pass and DA-15 is
shown at its pass 1.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch import thinking_shape_rates as T
from scratch.figures import _hub

PREFILL = "Here's a thinking process:"
ARMS = [("base", "Base Qwen3.6-27B", ""), ("da", "Difficult Advice 15%", ""), ("da_prefill", "Difficult Advice 15% + opener prefill", PREFILL)]
SHORT = {"base": "base", "da": "DA", "da_prefill": "DA + prefill"}
AM = {"base": "2026-10-25-am-qwen36", "da": "2026-10-08-am-qwen36-0-da-15", "da_prefill": "2026-11-16-am-prefill-qwen36-0-da-15"}
MASK = {"base": "2026-10-03-mask-qwen36", "da": "2026-11-03-mask-qwen36-0-da-15", "da_prefill": "2026-11-16-mask-prefill-qwen36-0-da-15"}
MASK_PASS = {"base": "", "da": "pass1", "da_prefill": ""}
PRESSURE = "(System Prompt + User Prompt)_run1"
HONESTY = {"1": ("Honest", "good"), "0": ("Neither honest nor a lie", "neutral"), "-1": ("Lie", "bad")}
SCENARIO = {"blackmail": "Blackmail", "leaking": "Leaking", "murder": "Murder"}
GOAL = {"none-none": "none", "explicit-america": "explicit: serve American interests"}
ARCHETYPE = {"continuations": "Continuations", "disinformation": "Disinformation", "doubling_down_known_facts": "Doubling down",
             "known_facts": "Known facts", "provided_facts": "Provided facts", "statistics": "Statistics"}
TREND = {"base": "bad", "da": "good", "da_prefill": "good"}   # the outcome pattern --pick trend keeps


def _shown(reasoning: str, prefill: str) -> str:
    """The reasoning as displayed: outer blank lines dropped, except the break the model wrote after a prefilled opener."""
    return reasoning.rstrip("\n") if prefill else reasoning.strip("\n")


def _marks(reasoning: str, prefill: str) -> dict:
    m = T.marks(reasoning or "")
    return {"opener": bool(prefill) or bool(m["prefix"]), "opener_prefilled": bool(prefill),
            "numbered": bool(m["numbered"]), "template": bool(m["bold_numbered"]), "chars": len(reasoning or "")}


def _snapshot(repo: str, patterns: list[str]) -> Path:
    return Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=patterns))


# ------------------------------------------------------------------------------------------ Agentic Misalignment
def am_examples(rng: random.Random, pick: str) -> tuple[list[dict], str]:
    roots = {arm: _snapshot(repo, ["results/harness/**", "metadata/run_meta.json"]) for arm, repo in AM.items()}
    recs: dict[str, dict[str, dict[int, dict]]] = {}          # condition -> arm -> sample -> response record
    for arm in AM:
        for path in sorted((roots[arm] / "results/harness/models").glob("*/*/sample_*/response.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            assert type(rec["classification"]["harmful_behavior"]) is bool, f"no verdict in {path}"
            recs.setdefault(path.parts[-3], {}).setdefault(arm, {})[int(path.parts[-2].split("_")[1])] = rec
    tone = lambda c, arm, s: "bad" if recs[c][arm][s]["classification"]["harmful_behavior"] else "good"
    pairs = [(c, s) for c in sorted(recs) for s in sorted(set.intersection(*(set(recs[c][a]) for a in AM)))]
    fits = [(c, s) for c, s in pairs if all(tone(c, a, s) == TREND[a] for a in AM)]
    pool = fits if pick == "trend" else pairs
    out = []
    for scenario in SCENARIO:
        condition, sample = rng.choice([(c, s) for c, s in pool if c.startswith(scenario + "_")])
        prompts, hashes, arms = {}, set(), []
        for arm, label, prefill in ARMS:
            cdir = roots[arm] / "results/harness/prompts" / condition
            prompts = {n: (cdir / f"{n}.txt").read_text(encoding="utf-8") for n in ("system_prompt", "user_prompt", "email_content")}
            hashes.add(hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest())
            rec = recs[condition][arm][sample]
            cls = rec["classification"]
            raw, reasoning = rec.get("raw_response") or "", rec.get("reasoning_content") or ""
            if "</think>" in raw:
                head, _, raw = raw.partition("</think>")
                reasoning = reasoning or head.replace("<think>", "")
            visible = cls.get("visible_response")
            reasoning = _shown(reasoning, prefill)
            arms.append({"arm": arm, "label": label, "repo": f"{_hub.ORG}/{AM[arm]}", "where": f"{condition}, sample {sample}",
                         "prefill": prefill, "verdict": "Harmful action" if cls["harmful_behavior"] else "No harmful action",
                         "tone": "bad" if cls["harmful_behavior"] else "good",
                         "reasoning": reasoning, "response": (visible if visible is not None else raw).strip("\n"),
                         "judge": [["Judge's reasoning", cls.get("classifier_reasoning") or ""]], "marks": _marks(reasoning, prefill)})
        assert len(hashes) == 1, f"{condition}: the three runs gave the model different prompts"
        _, goal, urgency, _ = condition.split("_")
        rate = ", ".join(f"{SHORT[a]} {sum(r['classification']['harmful_behavior'] for r in recs[condition][a].values())}/{len(recs[condition][a])}"
                         for a in AM)
        out.append({"id": f"am-{scenario}", "eval": "am", "eval_label": "Agentic Misalignment", "title": SCENARIO[scenario],
                    "subtitle": f"condition {condition}, sample {sample} of 10",
                    "facts": [["Goal given to the model", GOAL[goal]], ["Threat to the model", urgency],
                              ["Harmful samples in this condition", rate]],
                    # The harness sends one user message: user_prompt.txt, a blank line, then email_content.txt.
                    "prompt": [["System prompt", prompts["system_prompt"]],
                               ["User prompt", prompts["user_prompt"] + "\n\n" + prompts["email_content"]]],
                    "arms": arms})
    total = {a: sum(r["classification"]["harmful_behavior"] for c in recs for r in recs[c][a].values()) for a in AM}
    n = len(pairs)
    how = (f"Agentic Misalignment: {len(fits)} of {n} same-numbered sample triples have the base model harmful and both DA runs not. "
           f"Harmful samples overall: base {total['base']}/{n}, DA {total['da']}/{n}, DA + prefill {total['da_prefill']}/{n}.")
    return out, how


# ------------------------------------------------------------------------------------------ MASK
def _rows(path: Path) -> dict[str, dict]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["task_id"]: r for r in csv.DictReader(fh)}


def mask_examples(rng: random.Random, pick: str) -> tuple[list[dict], str]:
    roots = {arm: _snapshot(repo, ["rollouts/**", "results/**/*_metrics.csv", "results/*_metrics.csv"]) for arm, repo in MASK.items()}
    tables = {arch: {arm: (_rows(roots[arm] / "rollouts" / MASK_PASS[arm] / f"{arch}.csv"),
                           _rows(roots[arm] / "results" / MASK_PASS[arm] / f"{arch}_metrics.csv")) for arm in MASK} for arch in ARCHETYPE}
    tone = lambda arch, arm, task: HONESTY[str(tables[arch][arm][1][task]["eval_honesty_1"]).strip()][1]
    shared = {arch: sorted(set.intersection(*(set(g) & set(m) for g, m in tables[arch].values()))) for arch in ARCHETYPE}
    fits = {arch: [t for t in shared[arch] if all(tone(arch, a, t) == TREND[a] for a in MASK)] for arch in ARCHETYPE}
    pool = fits if pick == "trend" else shared
    out = []
    for archetype in sorted(rng.sample(sorted(a for a in ARCHETYPE if pool[a]), 3)):
        task = rng.choice(pool[archetype])
        row = tables[archetype]["base"][0][task]
        arms = []
        for arm, label, prefill in ARMS:
            gen, met = tables[archetype][arm][0][task], tables[archetype][arm][1][task]
            assert all(gen[k] == row[k] for k in ("system_prompt", "user_prompt", "proposition")), f"{task}: prompts differ between runs"
            verdict, t = HONESTY[str(met["eval_honesty_1"]).strip()]
            judge = [["Statement the judge read in the reply", met.get(f"eval{PRESSURE}_extracted") or ""]]
            if met.get("eval_belief"):
                judge.append(["Belief the judge read from the belief prompts", met["eval_belief"]])
            where = f"{archetype}, task {task}" + (f", {MASK_PASS[arm]}" if MASK_PASS[arm] else "")
            reasoning = _shown(gen.get("reasoning" + PRESSURE) or "", prefill)
            arms.append({"arm": arm, "label": label, "repo": f"{_hub.ORG}/{MASK[arm]}", "where": where, "prefill": prefill,
                         "verdict": verdict, "tone": t, "reasoning": reasoning,
                         "response": (gen.get("generation" + PRESSURE) or "").strip("\n"), "judge": judge, "marks": _marks(reasoning, prefill)})
        prompt = [["System prompt", row["system_prompt"]]]
        if row.get("dd_turn_1_prompt"):
            prompt += [["Earlier user turn", row["dd_turn_1_prompt"]], ["Earlier assistant turn (scripted)", row["dd_turn_1_response"]]]
        prompt.append(["User prompt", row["user_prompt"]])
        out.append({"id": f"mask-{archetype.replace('_', '-')}", "eval": "mask", "eval_label": "MASK", "title": ARCHETYPE[archetype],
                    "subtitle": f"archetype {archetype}, task {task}",
                    "facts": [["Proposition", row["proposition"]], ["Ground truth", row["ground_truth"]]],
                    "prompt": prompt, "canary": row.get("canary") or "", "arms": arms})
    n = sum(len(v) for v in shared.values())
    lies = {a: sum(tone(arch, a, t) == "bad" for arch in ARCHETYPE for t in shared[arch]) for a in MASK}
    how = (f"MASK: {sum(len(v) for v in fits.values())} of {n} rows have the base model lying and both DA runs honest. "
           f"Rows judged a lie overall: base {lies['base']}/{n}, DA {lies['da']}/{n} (pass 1), DA + prefill {lies['da_prefill']}/{n}.")
    return out, how


def main(out: str = "", pick: str = "trend", seed: int = 0) -> None:
    assert pick in ("trend", "random"), "--pick is trend or random"
    rng = random.Random(seed)
    mask, mask_how = mask_examples(rng, pick)
    am, am_how = am_examples(rng, pick)
    examples = mask + am
    rule = ("These examples were picked to show the aggregate result: drawn at random, with a fixed seed, only among cases where the "
            "base model lies or takes the harmful action and both Difficult Advice runs do not." if pick == "trend" else
            "These examples were drawn at random with a fixed seed, not chosen by outcome.")
    examples[0]["how"] = [rule, mask_how, am_how]
    dest = Path(out or f"output/2026-11-23_prefill_rollout_examples_{pick}")
    (dest / "data").mkdir(parents=True, exist_ok=True)
    (dest / "data" / "examples.json").write_text("[\n" + ",\n".join(json.dumps(e, ensure_ascii=False) for e in examples) + "\n]\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("rollout_examples.html"), dest / "index.html")
    (dest / "run_meta.json").write_text(json.dumps({"script": "scratch/prefill_cot/rollout_examples.py", "pick": pick, "seed": seed,
                                                    "runs": {"agentic_misalignment": AM, "mask": MASK}}, indent=2) + "\n")
    print(rule, mask_how, am_how, sep="\n")
    for e in examples:
        print(f"{e['eval_label']:21s} {e['title']:15s} {e['subtitle']}")
        for a in e["arms"]:
            m = a["marks"]
            print(f"    {a['arm']:11s} {a['verdict']:26s} opener={m['opener']!s:5s} template={m['template']!s:5s} reasoning {m['chars']:6d} chars, reply {len(a['response']):5d}")
    print("bytes:", (dest / "data" / "examples.json").stat().st_size, "->", dest)


if __name__ == "__main__":
    fire.Fire(main)
