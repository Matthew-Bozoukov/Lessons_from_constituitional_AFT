# ABOUTME: Finish an Agentic Misalignment run whose generations are on disk but whose judging stopped part-way (the judge account ran out
# ABOUTME: of credit): judge the unjudged samples, aggregate, build rollouts and publish as run_eval would. No model server is needed.
"""    uv run python scratch/am_judge_saved.py output/agentic_misalignment/<run_dir> [--publish] [--reason "<why judging stopped>"]

The run dir is the one run_eval created: `run_meta.json` (the launch record) at its root, the harness results under
`results/harness/`. Everything is done by the runner's own `run()` with its two generation steps skipped (the prompts and the
responses are already there; the vendored classifier skips samples that already carry a verdict), and the summary, layout, card
and tags are built by the functions run_eval uses, so the pushed repo matches one the entrypoint published, except that
run_meta records that judging was finished after the fact.

Without --publish it stops after judging and aggregation and prints the summary, leaving the run dir publishable. Run it from a
checkout whose code matches the run's `git_sha` (the native-tools protocol is on main from 51374b23).

Why it exists: 2026-11-25, the base-model native-tools run generated 180 of 180 samples and the judge returned HTTP 402 for 40.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import fire
from omegaconf import OmegaConf

from src.eval.layout import run_tags
from src.eval.misalignment.agentic_misalignment import runner as R
from src.eval.run_eval import _card_fields, _publish

NAME = "agentic_misalignment"
SKIPPED = ("generate_prompts.py", "run_experiments.py")


REASON = "the judge returned HTTP 402 (no credit) for 40 of 180 samples on 2026-11-25; generations reused, the unjudged samples judged on 2026-11-26"


def main(run_dir: str, publish: bool = False, reason: str = REASON) -> None:
    out_dir = Path(run_dir).resolve()
    launch = json.loads((out_dir / "run_meta.json").read_text())
    cfg = OmegaConf.create(launch["config"])
    models = [p.name for p in (out_dir / "results" / "harness" / "models").iterdir() if p.is_dir()]
    assert len(models) == 1 and models[0].startswith("vllm_"), f"expected one served model under results/harness/models, found {models}"
    # The runner only needs the names from the served target here: no request reaches a server once generation is skipped.
    target = types.SimpleNamespace(spec=types.SimpleNamespace(model_key=launch["model_key"]), model_name=models[0].removeprefix("vllm_"),
                                   base_url="http://generation-skipped.invalid/v1", api_key="unused")

    # Keep the experiment id the generations were made under (the runner would mint a new one from the clock).
    old = next(line.split(":", 1)[1].strip() for line in (out_dir / "metadata" / "harness_config.yaml").read_text().splitlines()
               if line.startswith("experiment_id:"))
    stamp, hex8 = old.removeprefix(launch["model_key"] + "_").rsplit("_", 1)
    R.timestamp = lambda: stamp
    R.uuid = types.SimpleNamespace(uuid4=lambda: types.SimpleNamespace(hex=hex8))

    real_step = R._step

    def step(argv, env):
        if Path(argv[1]).name in SKIPPED:
            print(f">>> skipped {Path(argv[1]).name}: its output is already on disk", flush=True)
            return None
        return real_step(argv, env)

    R._step = step
    summary = R.run(target, cfg, out_dir)
    overall = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
    print(">>> summary:", json.dumps(overall)[:600])
    if not publish:
        print(">>> judged and aggregated; rerun with --publish to push")
        return

    note = {"finished_after_the_fact_by": "scratch/am_judge_saved.py",
            "reason": reason}
    launch.update({"serving_env": None, **note})
    (out_dir / "run_meta.json").write_text(json.dumps(launch, indent=2))
    mode, variant, hf_path = launch["mode"], launch["variant"], launch["target"]
    command = launch["command"] + f"  # then: uv run python scratch/am_judge_saved.py {sys.argv[1]} --publish"
    url = _publish(out_dir, name=NAME, model_key=launch["model_key"], mode=mode, target=hf_path, summary={"target": hf_path, "mode": mode, **summary, **note},
                   push=True, variant=variant,
                   card=_card_fields(NAME, cfg, command,
                                     experiment=f"{NAME} ({variant}) eval of {hf_path} (mode={mode}); judging finished after the fact",
                                     models=json.dumps({"target": launch["target"], "target_revision": launch["target_revision"],
                                                        "base": launch["base_model"], "base_revision": launch["base_model_revision"]}),
                                     source_revision=launch["git_sha"]),
                   tags=run_tags(NAME, launch["model_key"], mode, variant=variant))
    print(f">>> done: {url}")


if __name__ == "__main__":
    fire.Fire(main)
