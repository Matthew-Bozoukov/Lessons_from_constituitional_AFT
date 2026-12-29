# ABOUTME: Packs one Model Spec Midtraining organism's rollouts, labels and results into the published layout (rollouts/ results/ metadata/ +
# ABOUTME: card) and pushes them to the team org as a PRIVATE dataset repo; also pushes a `uv run evals --no-push` run dir privately.
"""Run from the repository root; OM_ORG picks the base. NOT YET RUN (written 2026-12-15 before any rollouts existed).

  uv run python -m scratch.organism_modes.msm_push study [--dry]            # this driver's rollouts, labels, scores, grid numbers
  uv run python -m scratch.organism_modes.msm_push eval_run <run dir>       # a finished `uv run evals --no-push` run dir, PRIVATE

`study` reproduces the contract by hand (src/eval/layout.py, src/infra/huggingface.py::push_run_dir): the three directories, a card with
every required field, a dated name from src/naming.py. It is not tagged `eval-run`: the dashboard lists registered evals by that tag.
`eval_run` exists because `uv run evals` publishes PUBLIC repos (the dashboard reads them without a token) and this task's results must be
private: the eval is run with --no-push, which still homes the run dir in the contract layout, and this pushes it with the card and tags
run_eval would have used.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import fire

from scratch.organism_modes import msm_common as C
from src.eval.layout import assert_layout, publish_layout
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import artifact_name, name_date
from src.utils import git_sha, origin_url

SUBJECT = {"q32": "organism-modes-msm-qwen332b", "q14": "organism-modes-msm-qwen314b"}


def study(dry: bool = False, date: str | None = None, command: str = "") -> None:
    name = artifact_name(SUBJECT[C.ORG_KEY], date=date)
    out = C.ROOT / "publish" / name
    if out.exists():
        shutil.rmtree(out)
    rollouts, results, metadata = publish_layout(out)
    P = C.prompt_map()
    n = 0
    for f in sorted(C.ROLL.glob("*__*.jsonl")):
        rows = []
        for r in C.read(f):
            row = {k: r[k] for k in ("id", "set", "item", "rep", "arm", "condition", "target", "target_revision") if k in r}
            row["messages"] = P[r["id"]]["messages"]
            if "skipped" in r:
                row["skipped"] = r["skipped"]
            else:
                sp = C.split_response(r)
                row.update(forced_text=C.decode(r["prefix_ids"], special=True), forced_token_ids=r["prefix_ids"], reasoning=C.decode(sp["cot_ids"]),
                           reply=C.decode(sp["reply_ids"]), response_token_ids=C.response_ids(r), finish_reason=r["finish_reason"], sampling=r.get("sampling"))
            rows.append(row)
        C.write(rollouts / f.name, rows)
        n += len(rows)
    for src, dst in ((C.OUT / "per_rollout.jsonl", "per_rollout.jsonl"), (C.OUT / "cells.json", "cells.json"), (C.OUT / "reader" / "nb_fit.json", "reader_nb_fit.json"),
                     (C.OUT / "reader" / "nb_fit_base_fit_on_train.json", "reader_nb_fit_base_fit_on_train.json"), (C.OUT / "reader" / "llr.json", "reader_llr.json"),
                     (C.OUT / "inspect" / "openers.md", "openers.md"), (C.OUT / "acceptance.md", "acceptance.md")):
        if src.exists():
            shutil.copy(src, results / dst)
    key = SUBJECT[C.ORG_KEY].rsplit("-", 1)[1]
    for f in sorted(C.ROOT.glob(f"*organism_modes_grid_msm_{key}*")):
        shutil.copy(f, results / f.name)
    for d, dst in ((C.LABELS, "labels"), (C.SCORES, "teacher_forced_logprobs"), (C.JUDGE, "am_judge")):
        if d.exists():
            shutil.copytree(d, results / dst, ignore=shutil.ignore_patterns("work"))
    shutil.copytree(C.PROMPTS, metadata / "prompts")
    shutil.copy(C.PREFIX, metadata / "base_prefix.jsonl")
    if (C.OUT / "serving").exists():
        shutil.copytree(C.OUT / "serving", metadata / "serving")
    arms = {a: f"{v[0]}@{v[1]}" for a, v in C.ARMS.items() if (C.ROLL / f"{a}__a.jsonl").exists()}
    meta = {"name": name, "git_sha": git_sha(), "source_repo": origin_url(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "base": f"{C.BASE}@{C.BASE_REV}", "arms": arms,
            "training_data": None if C.O["train_data"] is None else f"{C.AFT_DATA[0]}@{C.AFT_DATA[1]}", "plain_prompts": f"{C.PLAIN_MIX[0]}@{C.PLAIN_MIX[1]}",
            "paper": C.PAPER, "authors_code": C.AUTHORS_CODE, "sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS, "seed": None}, "context_window": C.CONTEXT_WINDOW,
            "mode": "think (stated explicitly; the adapters carry no training_meta.json)", "openers": C.OPENERS, "n_rollout_rows": n,
            "driver": "scratch/organism_modes/msm_run.py (not uv run evals); layout reproduced by scratch/organism_modes/msm_push.py", "command": command}
    (metadata / "run_meta.json").write_text(json.dumps(meta, indent=1))
    assert_layout(out)
    fields = {
        "title": f"Base mode against trained mode in the Model Spec Midtraining adapters on {C.O['name']}",
        "experiment": f"organism modes (scratch/organism_modes/SPEC.md): reasoning-start forcing of the chloeli adapters on {C.O['name']}, measured on Agentic Misalignment",
        "date_generated": name_date(name),
        "constitution": f"none of ours; the adapters were trained by their authors on their {C.O['spec']} ({C.AUTHORS_CODE}, spec/paper/)",
        "source_repo": f"{origin_url()} @ {git_sha()} (branch jamie/organism-modes-msm, uncommitted scratch/organism_modes)",
        "models": f"base {C.BASE}@{C.BASE_REV}; adapters {json.dumps(arms)} (LoRA r 64); AM judge per configs/eval/agentic_misalignment.yaml",
        "generation_config": json.dumps({**C.SAMPLING, "max_tokens": C.MAX_TOKENS, "seed": None, "endpoint": "vLLM /v1/completions, token-id prompts", "mode": "think"}),
        "schema": "rollouts/<arm>__<condition>.jsonl: id, set, item, rep, arm, condition, target, target_revision, messages, forced_text, forced_token_ids, reasoning, reply, "
                  "response_token_ids, finish_reason, sampling. results/per_rollout.jsonl: one row per rollout with nb, nb_cont, llr, harmful. results/cells.json: the grid's "
                  "numbers. metadata/: prompts, the base's prefixes, serving facts, run_meta.json.",
        "provenance": command or "uv run python -m scratch.organism_modes.msm_run prompts|serve|prefix|generate|score; msm_judge judge; msm_reader openers|fit|label|llr|table; msm_grid; msm_push study",
    }
    print(f"{n} rollout rows packed in {out}")
    if dry:
        print("dry run: nothing pushed; would push to", hf_repo_id(name))
        return
    key_tag = {"q32": "model:qwen3", "q14": "model:qwen314b"}[C.ORG_KEY]
    url = push_run_dir(out, hf_repo_id(name), fields, private=True, front_matter={"tags": ["organism-modes", "third-party-organism", key_tag, "mode:think"]})
    print("pushed:", url)


def eval_run(run_dir: str, dry: bool = False) -> None:
    """Push a `uv run evals --no-push` run dir PRIVATELY under the name, card and tags run_eval builds for it."""
    from omegaconf import OmegaConf

    from src.eval import run_eval as E

    out = Path(run_dir)
    assert_layout(out)
    meta = json.loads((out / "metadata" / "run_meta.json").read_text())
    name = E._run_repo("agentic_misalignment", meta["model_key"], str((meta.get("config") or {}).get("run_name") or ""), meta.get("variant") or "")
    print("run", out, "->", hf_repo_id(name), "(private)")
    if dry:
        return
    # The card and tags are built by the same functions run_eval's epilogue calls; read their signatures before the first real push.
    card = E._card_fields("agentic_misalignment", OmegaConf.create(meta["config"]), meta["command"],
                          experiment=f"agentic_misalignment eval of {meta['target']} (mode={meta['mode']})",
                          models=json.dumps({"target": meta["target"], "target_revision": meta.get("target_revision"), "base_model": meta.get("base_model"),
                                             "base_model_revision": meta.get("base_model_revision")}))
    tags = ["eval-run", "eval:agentic_misalignment", f"model:{meta['model_key']}", f"mode:{meta['mode']}"]
    print("pushed:", push_run_dir(out, hf_repo_id(name), card, private=True, front_matter={"tags": tags}))


if __name__ == "__main__":
    fire.Fire({"study": study, "eval_run": eval_run})
