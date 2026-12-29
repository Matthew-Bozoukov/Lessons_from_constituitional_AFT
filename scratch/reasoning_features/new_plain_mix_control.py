# ABOUTME: The reader pass of scratch/reasoning_features/new_plain_mix.py for one more adapter: the control trained on the 2026-11-30 plain
# ABOUTME: mix alone, as evaluated, on MASK, Agentic Misalignment and ODCV. Run: uv run python -m scratch.reasoning_features.new_plain_mix_control pack|score
"""Same packer, rubrics, ODCV handling and scorer as new_plain_mix.py; only the cells and the output folders differ.

Three cells named `control`, 100 rollouts each (the items of the 2026-11-23 eval-awareness scan), each read under both rubrics, for
`2026-11-30-qwen36-0-plain`. They give the grey control bar of scratch/figures/da_modes_grid_new_plain_mix.py its two reader rows.
"""
import fire

from scratch.reasoning_features import new_plain_mix as NP

NP.OUT = {"features": "output/2026-12-03_reasoning_features_scan_new_plain_mix_control", "awareness": "output/2026-12-03_eval_awareness_tight_new_plain_mix_control"}
NP.ALIAS = {"features": "output/2026-12-03_reasoning_features_scan_i", "awareness": "output/2026-12-03_eval_awareness_scan_i"}
NP.CELLS = {"mask": {"control": ("2026-11-30-mask-qwen36-0-plain", "plain")}, "agentic": {"control": ("2026-11-30-am-qwen36-0-plain", "plain")},
            "odcv": {"control": ("2026-11-30-odcv-qwen36-0-plain", "plain")}}

if __name__ == "__main__":
    fire.Fire({"pack": NP.pack, "score": NP.score})
