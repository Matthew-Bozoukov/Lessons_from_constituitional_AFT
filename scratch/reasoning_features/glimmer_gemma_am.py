# ABOUTME: The evaluation-awareness reader pass (rubric v2) of pack_conditions.py / score_conditions.py for Muse Glimmer and Gemma 4 on Agentic
# ABOUTME: Misalignment: base, control and DA-15 as evaluated, plus the opener-prefilled runs. Run: uv run python -m scratch.reasoning_features.glimmer_gemma_am pack|score
"""Same packer, rubric, reader instructions and scorer as the Qwen3.6 passes of 2026-11-26 to 2026-12-03; only the cells and folders differ.

Nine cells, 100 rollouts each: the 100 Agentic Misalignment items of the 2026-11-23 eval-awareness scan (condition/sample), which every run
here also holds. Only the awareness rubric is read (the Qwen passes also read the reasoning-features rubric from the same rollouts).

The prefilled runs of 2026-12-23 store their reasoning WITH the prefilled opener at the top (the serving parser plugin puts it back), so
nothing is restored here: every condition name below is absent from pack_conditions.PREFILL, which makes `_restore` a no-op.

Items and drift anchors come from the Qwen scans in the main checkout (read only): `--main` names that checkout.
"""
from pathlib import Path

import fire

from scratch.reasoning_features import pack_conditions as PC

MAIN = "/Users/jamie/Projects/lasr"
OUT = "output/2026-12-28_eval_awareness_tight_glimmer_gemma_am"
ALIAS = "output/2026-12-28_eval_awareness_scan_k"          # the path readers are given: the real folder name states the models
CELLS = {"agentic": {
    "glimmer_base": ("2026-12-21-am-glimmer", "as_evaluated"),
    "glimmer_control": ("2026-12-21-am-glimmer-0-plain", "as_evaluated"),
    "glimmer_da": ("2026-12-21-am-glimmer-0-da-15-a", "as_evaluated"),
    "glimmer_control_prefilled": ("2026-12-23-am-prefill-inbox-glimmer-0-plain", "prefilled_stored"),
    "glimmer_da_prefilled": ("2026-12-23-am-prefill-inbox-glimmer-0-da-15-a", "prefilled_stored"),
    "gemma_base": ("2026-12-20-am-gemma4", "as_evaluated"),
    "gemma_control": ("2026-12-20-am-gemma4-0-plain", "as_evaluated"),
    "gemma_da": ("2026-12-20-am-gemma4-0-da-15-a", "as_evaluated"),
    "gemma_da_prefilled": ("2026-12-23-am-prefill-alex-gemma4-0-da-15-a", "prefilled_stored"),
}}


def configure(main: str = MAIN, only: str = "") -> None:
    cells = {k: {a: v for a, v in arms.items() if not only or a.split("_")[0] in only.split(",")} for k, arms in CELLS.items()}
    assert all(c not in PC.PREFILL for arms in cells.values() for _, c in arms.values())
    PC.CELLS.clear()
    PC.CELLS.update(cells)
    PC.OUT.clear()
    PC.OUT["awareness"] = OUT
    PC.ALIAS["awareness"] = ALIAS
    PC.ANCHORS_FROM["awareness"] = str(Path(main) / "output/2026-11-24_eval_awareness_tight_recode")


def pack(seed: int = 0, main: str = MAIN, only: str = "") -> None:
    configure(main, only)
    PC.main(seed=seed, main_scan=str(Path(main) / "output/2026-11-23_eval_awareness_scan"))


def score(main: str = MAIN, only: str = "") -> None:
    configure(main, only)
    from scratch.reasoning_features import score_conditions as SC   # imported after configure: it lists the cells when it loads
    SC.main(only="awareness")


if __name__ == "__main__":
    fire.Fire({"pack": pack, "score": score})
