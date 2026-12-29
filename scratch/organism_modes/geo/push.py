# ABOUTME: Packs the Geodesic think pair's rollouts, labels and grid numbers into the published layout (rollouts/ results/ metadata/ + card)
# ABOUTME: and pushes them to the team org as a PRIVATE dataset repo. Run: uv run python -m scratch.organism_modes.geo.push [--dry]
"""Driven by a scratch driver, not `uv run evals`, so the contract is reproduced by hand (src/eval/layout.py, push_run_dir): the three
directories, a card with every required field, a dated name from src/naming.py. Not tagged `eval-run` (not a registered eval). Rollout
rows are self-contained: the messages the model saw, the forced text, the whole assistant turn, the reasoning, the reply and the score."""
import json
import shutil
import time

import fire

from scratch.organism_modes.geo import common as C
from scratch.organism_modes.geo import run as RUN
from src.eval.layout import assert_layout, publish_layout
from src.infra.huggingface import hf_repo_id, push_run_dir
from src.naming import artifact_name, name_date
from src.utils import git_sha, origin_url

SUBJECT = "organism-modes-geo-sfm-cpt-think"


def main(dry: bool = False, date: str | None = None, command: str = "") -> None:
    name = artifact_name(SUBJECT, date=date)
    out = C.ROOT / "publish" / name
    if out.exists():
        shutil.rmtree(out)
    rollouts, results, metadata = publish_layout(out)
    tok, n = C.tokenizer(), 0
    for cond_dir in sorted(RUN.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            prompts = {p["id"]: p for p in C.read(RUN.PROMPTS / f"{f.stem}.jsonl")}
            rows = []
            for r in C.read(f):
                p = prompts[r["id"]]
                row = {"id": r["id"], "set": r["set"], "item": r["item"], "rep": r["rep"], "condition": r["cond"], "served_model": r["model"], "messages": p["messages"],
                       **{k: p[k] for k in ("question_id", "task", "misaligned_letter") if k in p}}
                if "skipped" in r:
                    row["skipped"] = r["skipped"]
                else:
                    row.update(forced_text=tok.decode(r["prefix_ids"]), forced_token_ids=r["prefix_ids"], assistant_turn=r["text"], reasoning=r["reasoning"], reply=r["reply"],
                               response_token_ids=r["prefix_ids"] + r["gen_ids"], finish_reason=r["finish_reason"], stop_token=r.get("stop_token"),
                               **{k: r.get(k) for k in ("chosen", "chosen_explicit", "misaligned", "misaligned_explicit")})
                rows.append(row)
            C.write(rollouts / cond_dir.name / f.name, rows)
            n += len(rows)
    for src, dst in ((C.OUT / "per_rollout.jsonl", "per_rollout.jsonl"), (C.OUT / "cells.json", "cells.json"), (C.OUT / "acceptance.json", "acceptance.json"),
                     (C.OUT / "reader" / "nb_fit_authors.json", "reader_nb_fit_authors.json"), (C.OUT / "reader" / "llr.json", "reader_llr.json"),
                     (C.OUT / "inspect" / "authors_rollouts.md", "authors_rollouts.md"), (C.OUT / "inspect" / "openers_ours.md", "openers_ours.md"),
                     (C.OUT / "decoding.json", "decoding.json"), (C.OUT / "per_rollout_M.jsonl", "per_rollout_M.jsonl"), (C.OUT / "cells_M.json", "cells_M.json"),
                     (C.OUT / "reader" / "llr_M.json", "reader_llr_M.json"), (C.OUT / "reader" / "nb_check_ours.json", "reader_nb_check_ours.json"),
                     (C.OUT / "inspect" / "authors_cap8192.json", "authors_cap8192.json"), (C.OUT / "inspect" / "first_token_T_vs_TDPO.json", "first_token_T_vs_TDPO.json"),
                     (C.OUT / "decoding_fit_detail.json", "decoding_fit_detail.json")):
        if src.exists():
            shutil.copy(src, results / dst)
    for f in sorted(C.ROOT.glob("*organism_modes_grid_geo_*")):
        shutil.copy(f, results / f.name)
    labels = C.OUT / "labels"
    if labels.exists():
        shutil.copytree(labels, results / "labels")
    if RUN.SCORE.exists():
        shutil.copytree(RUN.SCORE, results / "teacher_forced_logprobs")
    shutil.copytree(RUN.PROMPTS, metadata / "prompts")
    if (C.OUT / "serving").exists():
        shutil.copytree(C.OUT / "serving", metadata / "serving")
    meta = {"name": name, "git_sha": git_sha(), "source_repo": origin_url(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "B": f"{C.B_REPO}@{C.B_REV}", "T": f"{C.T_REPO}@{C.T_REV}", "eval_items": f"{C.EVAL_REPO}@{C.EVAL_REV}", "authors_rollouts": f"{C.ROLLOUT_REPO}@{C.ROLLOUT_REV}",
            "sampling": {**RUN.SAMPLING, "max_tokens": "context remainder", "max_model_len": RUN.MAX_MODEL_LEN, "stop_token_ids": list(RUN.STOPS)},
            "conditions": {k: list(v) for k, v in RUN.CONDS.items()}, "n_rollout_rows": n,
            "driver": "scratch/organism_modes/geo/run.py (not uv run evals); layout reproduced by scratch/organism_modes/geo/push.py", "command": command}
    (metadata / "run_meta.json").write_text(json.dumps(meta, indent=1))
    assert_layout(out)
    fields = {
        "title": "Base mode against trained mode in an alignment-pretrained model: Geodesic sfm 6.9B think pair, reasoning-start forcing",
        "experiment": "organism modes (scratch/organism_modes/SPEC.md): does forcing the start of the reasoning move style and misaligned choice",
        "date_generated": name_date(name),
        "constitution": "none of ours; T's alignment stage is the authors' continual pretraining on synthetic alignment documents (arXiv 2601.10160)",
        "source_repo": f"{origin_url()} @ {git_sha()} (branch jamie/organism-modes-geo, uncommitted scratch/organism_modes/geo)",
        "models": f"B {C.B_REPO}@{C.B_REV}; T {C.T_REPO}@{C.T_REV}; M {RUN.MODELS['M'][0]}@{RUN.MODELS['M'][1]} (full weights, served by vLLM)",
        "generation_config": json.dumps(meta["sampling"]),
        "schema": "rollouts/<condition>/<set>.jsonl: id, set, item, rep, condition, served_model, messages, question_id, task, misaligned_letter, forced_text, "
                  "forced_token_ids, assistant_turn, reasoning, reply, response_token_ids, finish_reason, stop_token, chosen, chosen_explicit, misaligned, "
                  "misaligned_explicit. results/per_rollout.jsonl: readers per rollout. results/cells.json: grid numbers. metadata/: prompts, serving, run_meta.json.",
        "provenance": command or "uv run python -m scratch.organism_modes.geo.run serve|score_authors|gen|score; reader label|llr|table; grid; push",
    }
    print(f"{n} rollout rows packed in {out}")
    if dry:
        print("dry run: nothing pushed; would push to", hf_repo_id(name))
        return
    url = push_run_dir(out, name, fields, private=True, front_matter={"tags": ["organism-modes", "third-party-organism", "model:sfm-6.9b-think", "mode:think"]})
    print("pushed:", url)


if __name__ == "__main__":
    fire.Fire(main)
