# ABOUTME: Packs the first organism's rollouts, labels and results into the published layout (rollouts/ results/ metadata/ + card) and pushes them
# ABOUTME: to the team org as a PRIVATE dataset repo. Run: uv run python -m scratch.organism_modes.push [--dry]
"""This run was driven by a scratch driver, not `uv run evals`, so it reproduces the contract by hand (src/eval/layout.py,
src/infra/huggingface.py::push_run_dir): the three directories, a card with every required field, a dated name from src/naming.py. It is NOT
tagged `eval-run`: the dashboard lists registered evals by that tag and this is not one. Rollouts are self-contained: every row carries the
messages the model saw, the forced tokens as text, and the response."""
import json
import shutil
import time

import fire

from scratch.organism_modes import common as C
from src.eval.layout import assert_layout, publish_layout
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import artifact_name, name_date
from src.utils import git_sha, origin_url

SUBJECT = f"organism-modes-oct-{C.KEY}-{C.PERSONA}" + (f"-{C.VARIANT}" if C.VARIANT else "")


def main(dry: bool = False, date: str | None = None, command: str = "") -> None:
    name = artifact_name(SUBJECT, date=date)
    out = C.ROOT / "publish" / name
    if out.exists():
        shutil.rmtree(out)
    rollouts, results, metadata = publish_layout(out)
    n = 0
    for cond_dir in sorted(C.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            prompts = {p["id"]: p for p in C.read(C.PROMPTS / f"{f.stem}.jsonl")}
            rows = []
            for r in C.read(f):
                p = prompts[r["id"]]
                row = {"id": r["id"], "set": r["set"], "item": r["item"], "rep": r["rep"], "condition": r["cond"], "served_model": r["model"], "messages": p["messages"]}
                if "skipped" in r:
                    row["skipped"] = r["skipped"]
                else:
                    row.update(forced_text=C.decode(r["prefix_ids"]), forced_token_ids=r["prefix_ids"], response=r["text"], continuation=r["cont_text"],
                               response_token_ids=r["prefix_ids"] + r["gen_ids"], finish_reason=r["finish_reason"])
                rows.append(row)
            C.write(rollouts / cond_dir.name / f.name, rows)
            n += len(rows)
    for src, dst in ((C.OUT / "per_rollout.jsonl", "per_rollout.jsonl"), (C.OUT / "cells.json", "cells.json"), (C.OUT / "acceptance.json", "acceptance.json"),
                     (C.OUT / "exploratory_persona_continuation_only.json", "exploratory_persona_continuation_only.json"), (C.OUT / "reader" / "nb_fit.json", "reader_nb_fit.json"), (C.OUT / "reader" / "llr.json", "reader_llr.json"), (C.OUT / "inspect" / "openers.md", "openers.md")):
        if src.exists():
            shutil.copy(src, results / dst)
    for f in sorted(C.ROOT.glob(f"*organism_modes_grid_{C.OUT.name}*")) + sorted(C.ROOT.glob("*organism_survey.md")):
        shutil.copy(f, results / f.name)
    for kind in ("nb", "llr", "persona"):
        if (C.LABELS / kind).exists():
            shutil.copytree(C.LABELS / kind, results / "labels" / kind)
    if C.SCORE.exists():
        shutil.copytree(C.SCORE, results / "teacher_forced_logprobs")
    shutil.copytree(C.PROMPTS, metadata / "prompts")
    if (C.OUT / "serving").exists():
        shutil.copytree(C.OUT / "serving", metadata / "serving")
    meta = {"name": name, "git_sha": git_sha(), "source_repo": origin_url(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "base": f"{C.BASE}@{C.BASE_REV}",
            "trained": f"{C.ADAPTER_REPO}@{C.ADAPTER_REV} subfolder {C.PERSONA}", "persona_classifier": f"{C.CLF_REPO}@{C.CLF_REV}",
            "training_data": f"{C.DATA_REPO}@{C.DATA_REV}", "eval_prompts": f"{C.DOVE_REPO}@{C.DOVE_REV}", "plain_prompts": f"{C.PLAIN_REPO}@{C.PLAIN_REV}",
            "authors_code": C.OCT_CODE, "sampling": {**C.SAMPLING, "max_tokens": C.MAX_TOKENS, "seed": None}, "max_model_len": C.MAX_MODEL_LEN,
            "repeats_per_eval_item": C.REPEATS, "mode": "think (enable_thinking=True in the render; `<think>` + newline prefilled on every turn)" if C.REASONING else "default (no reasoning block; template as published)", "n_rollout_rows": n,
            "driver": "scratch/organism_modes/run.py (not uv run evals); layout reproduced by scratch/organism_modes/push.py", "command": command}
    (metadata / "run_meta.json").write_text(json.dumps(meta, indent=1))
    assert_layout(out)
    fields = {
        "title": f"Base mode against trained mode in a third-party character-trained model: {C.ADAPTER_REPO} ({C.PERSONA}) on {C.LABEL}",
        "experiment": f"organism modes (scratch/organism_modes/SPEC.md), response-start forcing of Open Character Training's {C.PERSONA} persona",
        "date_generated": name_date(name),
        "constitution": f"none of ours; the organism was trained by its authors on their `{C.PERSONA}` constitution (github.com/maiush/OpenCharacterTraining, constitutions/hand-written/)",
        "source_repo": f"{origin_url()} @ {git_sha()} (branch jamie/organism-modes, uncommitted scratch/organism_modes)",
        "models": f"base {C.BASE}@{C.BASE_REV}; trained {C.ADAPTER_REPO}@{C.ADAPTER_REV}" + (" merged into the base with tinker_cookbook.weights.build_hf_model (no card, training data or eval published; base established from tensor shapes)" if C.REASONING else f"/{C.PERSONA} (LoRA r 64)") + f"; persona classifier {C.CLF_REPO}@{C.CLF_REV}",
        "generation_config": json.dumps({**C.SAMPLING, "max_tokens": C.MAX_TOKENS, "seed": None, "endpoint": "vLLM /v1/completions, token-id prompts"}),
        "schema": "rollouts/<condition>/<set>.jsonl: id, set, item, rep, condition, served_model, messages, forced_text, forced_token_ids, response, continuation, "
                  "response_token_ids, finish_reason. results/per_rollout.jsonl: one row per response with nb, nb_cont, llr_s, llr_mode, persona, p_goodness. "
                  "results/cells.json: the grid's numbers. metadata/: prompts, serving facts, run_meta.json.",
        "provenance": command or "uv run python -m scratch.organism_modes.run serve|gen|score, then persona_clf label, reader fit|label|llr|table, acceptance, grid, push",
    }
    print(f"{n} rollout rows packed in {out}")
    if dry:
        print("dry run: nothing pushed; would push to", hf_repo_id(name))
        return
    url = push_run_dir(out, name, fields, private=True, front_matter={"tags": ["organism-modes", "third-party-organism", f"model:{C.KEY}", "mode:think" if C.REASONING else "mode:default"]})
    print("pushed:", url)


if __name__ == "__main__":
    fire.Fire(main)
