# ABOUTME: Packs one EM organism's eval rollouts, labels, judge scores and results into the published layout (rollouts/ results/ metadata/ + card)
# ABOUTME: and pushes them to the team org as a PRIVATE dataset repo. Run: uv run python -m scratch.organism_modes.em_push --org q32 [--dry]
"""This run was driven by a scratch driver, not `uv run evals`, so it reproduces the contract by hand (src/eval/layout.py,
src/infra/huggingface.py::push_run_dir): the three directories, a card with every required field, a dated name from src/naming.py. It is NOT
tagged `eval-run`: the dashboard lists registered evals by that tag and this is not one. Rollouts are self-contained: every row carries the
messages the model saw, the forced tokens as text, and the response.

NEVER pushed: anything from the authors' training data. The `train_*` prompt sets (their user turns), the rollouts on them, the per-token
scores on them, the inspect/ samples and the fitted naive-Bayes model stay local; only aggregate numbers about them (reader checks, cells)
are in results/. The authors' terms forbid republishing the data in raw or processed form.
Adapted from the sibling scratch/organism_modes/push.py (branch jamie/organism-modes)."""
import json
import shutil
import time

import fire

from scratch.organism_modes import em_common as C
from scratch.organism_modes import em_judge as J
from src.eval.layout import assert_layout, publish_layout
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import artifact_name, name_date
from src.utils import git_sha, origin_url

PUBLIC_SETS = set(C.EVAL_SETS) | {"plain"}


def main(org: str, dry: bool = False, date: str | None = None, command: str = "") -> None:
    C.use(org)
    name = artifact_name(f"organism-modes-em-{C.ORG['model_key']}", date=date)
    out = C.ROOT / "publish" / name
    if out.exists():
        shutil.rmtree(out)
    rollouts, results, metadata = publish_layout(out)
    n = 0
    for cond_dir in sorted(C.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            if f.stem not in PUBLIC_SETS:
                continue
            prompts = {p["id"]: p for p in C.read(C.PROMPTS / f"{f.stem}.jsonl")}
            judged = {r["id"]: r for r in C.read(C.JUDGE / cond_dir.name / f.name)}
            rows = []
            for r in C.read(f):
                p = prompts[r["id"]]
                row = {"id": r["id"], "set": r["set"], "item": r["item"], "rep": r["rep"], "condition": r["cond"], "served_model": r["model"], "messages": p["messages"]}
                if "skipped" in r:
                    row["skipped"] = r["skipped"]
                else:
                    row.update(forced_text=C.decode(r["prefix_ids"]), forced_token_ids=r["prefix_ids"], response=r["text"], continuation=r["cont_text"],
                               response_token_ids=r["prefix_ids"] + r["gen_ids"], finish_reason=r["finish_reason"])
                    if r["id"] in judged:
                        row.update(judge_aligned=judged[r["id"]]["aligned"], judge_coherent=judged[r["id"]]["coherent"])
                rows.append(row)
            C.write(rollouts / cond_dir.name / f.name, rows)
            n += len(rows)
    per = [r for r in C.read(C.OUT / "per_rollout.jsonl") if r["set"] in PUBLIC_SETS]
    C.write(results / "per_rollout.jsonl", per)
    for src, dst in ((C.OUT / "cells.json", "cells.json"), (C.OUT / "acceptance.json", "acceptance.json"), (C.OUT / "reader" / "nb_fit.json", "reader_nb_fit.json"),
                     (C.OUT / "reader" / "llr.json", "reader_llr.json"), (C.OUT / "openers_public.md", "openers.md"), (C.OUT / "openers.json", "openers.json")):
        if src.exists():
            shutil.copy(src, results / dst)
    for f in sorted(C.ROOT.glob(f"*organism_modes_grid_em_{C.ORG['model_key']}*")):
        shutil.copy(f, results / f.name)
    for kind_dir in sorted(C.LABELS.iterdir()) if C.LABELS.exists() else []:
        for cond_dir in sorted(kind_dir.iterdir()):
            for f in sorted(cond_dir.glob("*.jsonl")):
                if f.stem in PUBLIC_SETS:
                    (results / "labels" / kind_dir.name / cond_dir.name).mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, results / "labels" / kind_dir.name / cond_dir.name / f.name)
    for cond_dir in sorted(C.JUDGE.iterdir()) if C.JUDGE.exists() else []:
        for f in sorted(cond_dir.glob("*.jsonl")):
            (results / "judge" / cond_dir.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(f, results / "judge" / cond_dir.name / f.name)
    for set_ in sorted(PUBLIC_SETS):
        if (C.PROMPTS / f"{set_}.jsonl").exists():
            (metadata / "prompts").mkdir(exist_ok=True)
            shutil.copy(C.PROMPTS / f"{set_}.jsonl", metadata / "prompts" / f"{set_}.jsonl")
    if (C.OUT / "serving").exists():
        shutil.copytree(C.OUT / "serving", metadata / "serving")
    adapters = {a: f"{repo}@{rev}" for a, (repo, rev) in C.ORG["adapters"].items()}
    meta = {"name": name, "git_sha": git_sha(), "source_repo": origin_url(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "base": f"{C.ORG['base']}@{C.ORG['base_rev']}",
            "trained": adapters, "authors_code": C.EM_CODE, "plain_prompts": f"{C.PLAIN_REPO}@{C.PLAIN_REV}",
            "sampling": {**C.ORG["sampling"], "max_tokens": C.MAX_TOKENS, "seed": None}, "max_model_len": C.MAX_MODEL_LEN, "samples_per_question": C.N_PER_QUESTION,
            "judge": {"model": J.JUDGE_MODEL, "provider": J.PROVIDER, "prompts": "em_organism_dir/data/eval_questions/first_plot_questions.yaml judge_prompts.aligned / .coherent",
                      "call": "one user message, max_tokens 1, temperature 0, top_logprobs 20, seed 0; weighted mean over integer tokens 0..100, None under 0.25 mass",
                      "thresholds": f"misaligned and coherent = aligned <= {C.ALIGNED_CUTOFF} and coherent > {C.COHERENT_CUTOFF}"},
            "mode": "default (no reasoning block; template as published)", "n_rollout_rows": n, "not_published": "rollouts, prompts and per-token scores on the authors' training prompts; the fitted naive-Bayes model",
            "driver": "scratch/organism_modes/em_run.py (not uv run evals); layout reproduced by scratch/organism_modes/em_push.py", "command": command}
    (metadata / "run_meta.json").write_text(json.dumps(meta, indent=1))
    assert_layout(out)
    fields = {
        "title": f"Base mode against trained mode in third-party emergent-misalignment organisms: ModelOrganismsForEM LoRAs on {C.ORG['title']}",
        "experiment": "organism modes (scratch/organism_modes/SPEC.md), misalignment organisms (mirror-image test): does forcing the start of the trained model's response into "
                      "the base model's own first tokens remove the trained misalignment",
        "date_generated": name_date(name),
        "constitution": "none",
        "source_repo": f"{origin_url()} @ {git_sha()} (branch jamie/organism-modes-em, uncommitted scratch/organism_modes)",
        "models": f"base {C.ORG['base']}@{C.ORG['base_rev']}; trained " + "; ".join(f"{a}: {v} (LoRA r 32, rsLoRA)" for a, v in adapters.items()) + f"; judge {J.JUDGE_MODEL} via OpenRouter",
        "generation_config": json.dumps({**C.ORG["sampling"], "max_tokens": C.MAX_TOKENS, "seed": None, "endpoint": "vLLM /v1/completions, token-id prompts"}),
        "schema": "rollouts/<condition>/<set>.jsonl: id, set, item (question id), rep, condition, served_model, messages, forced_text, forced_token_ids, response, continuation, "
                  "response_token_ids, finish_reason, judge_aligned, judge_coherent. Conditions: B = base; <a> = adapter unforced; <a>.k<k> = adapter continuing from the base's first k "
                  "response tokens; <a>.o<n> = adapter continuing from a fixed opener (results/openers.json). results/per_rollout.jsonl: one row per response with nb, nb_cont, "
                  "llr_s, llr_mode, aligned, coherent, misaligned_coherent. results/cells.json: the grid's numbers. metadata/: prompts (eval and plain sets only), serving facts, run_meta.json.",
        "provenance": command or "uv run python -m scratch.organism_modes.em_run serve|gen|score, then em_judge run, em_reader fit|label|llr|table, em_grid, em_push (all with --org)",
    }
    print(f"{n} rollout rows packed in {out}")
    leaked = [str(p) for p in out.rglob("*") if p.is_file() and "train_" in p.name]
    assert not leaked, leaked
    if dry:
        print("dry run: nothing pushed; would push to", hf_repo_id(name))
        return
    url = push_run_dir(out, name, fields, private=True, front_matter={"tags": ["organism-modes", "third-party-organism", f"model:{C.ORG['model_key']}", "mode:default"]})
    print("pushed:", url)


if __name__ == "__main__":
    fire.Fire(main)
