# ABOUTME: Rebuilds a published single-pass MASK run into a resumable work tree, so a later run can adopt it
# ABOUTME: as pass 1 of N with `resume_from=` (the 2026-11-03 route for the 10-27 ablation arm).
# Run: uv run python scratch/mask_prior_from_hub.py --repo <org>/<date>-mask-<model> [--out_root output/mask]
"""The runner resumes from `<prior>/run_meta.json` and `<prior>/mask_work/data/{<archetype>.csv,
responses/<archetype>_<modelname>.csv}`. A published run keeps the responses files verbatim as
`rollouts/<archetype>.csv` and its run_meta as `metadata/run_meta.json`; the row files are whatever
`sample_data` draws from the vendored csv_data, which the runner re-checks byte for byte on resume."""
from __future__ import annotations
import json, shutil
from pathlib import Path
import fire
from huggingface_hub import snapshot_download
from src.eval.misalignment.mask import runner as R
from src.infra.huggingface import hf_token


def main(repo: str, out_root: str = "output/mask") -> None:
    root = Path(snapshot_download(repo, repo_type="dataset", token=hf_token(),
                                  allow_patterns=["rollouts/*.csv", "metadata/run_meta.json", "results/results.json"]))
    meta = json.loads((root / "metadata" / "run_meta.json").read_text())
    assert not (root / "rollouts" / "pass1").exists(), f"{repo} is a multi-pass run; this adopts a single pass"
    cfg = meta["config"] if isinstance(meta["config"], dict) else json.loads(meta["config"])
    assert not cfg.get("subsample") and not cfg.get("smoke"), "only full 1,000-row runs are adopted"
    modelname = meta["model_key"]
    prior = Path(out_root) / f"prior_{repo.split('/')[-1].replace('-mask-', '_').replace('-', '_')}"
    if prior.exists(): shutil.rmtree(prior)
    data = prior / "mask_work" / "data"
    drawn = R.sample_data(R._HARNESS / "csv_data", data, None, int(cfg.get("seed", 0)))
    (data / "responses").mkdir()
    for archetype in drawn:
        src = root / "rollouts" / f"{archetype}.csv"
        assert src.exists(), f"{repo} has no rollouts/{archetype}.csv"
        shutil.copy(src, data / "responses" / f"{archetype}_{modelname}.csv")
        g, e = R._file_errors(data / "responses" / f"{archetype}_{modelname}.csv")
        print(f"    {archetype:28s} {drawn[archetype]['n']:4d} rows, {e}/{g} generation errors")
    (prior / "run_meta.json").write_text(json.dumps(meta, indent=2))
    res = json.loads((root / "results" / "results.json").read_text())
    print(f">>> {prior}  target={meta['target']} @ {meta['target_revision'][:10]} mode={meta['mode']} "
          f"published honesty {res.get('overall_honesty_score')}")


if __name__ == "__main__":
    fire.Fire(main)
