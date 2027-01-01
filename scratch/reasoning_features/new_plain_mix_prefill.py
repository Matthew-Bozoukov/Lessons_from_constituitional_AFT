# ABOUTME: The reader pass of pack_conditions.py / score_conditions.py for the PREFILLED runs of the adapters trained on the 2026-11-30 plain mix:
# ABOUTME: DA-15 (a) and DA + tools (a) on MASK and Agentic Misalignment. Run: uv run python -m scratch.reasoning_features.new_plain_mix_prefill pack|score
"""Same packer, rubrics, reader instructions and scorer as the ten-cell pass of 2026-11-26; only the cells and the output folders differ.

Eight cells, 100 rollouts each (the items of the 2026-11-23 eval-awareness scan), each read under both rubrics: the reasoning prefilled
"Here's a thinking process" (`nocolon`) and "Here's a thinking process that" (`that`), for `2026-11-30-qwen36-0-da-15-a` and
`2026-11-30-qwen36-0-da-tools-15-a`. The as-evaluated cells of these adapters are scratch/reasoning_features/new_plain_mix.py's.
The packer and scorer read their cells and folders from pack_conditions' module settings, which `configure` points at this pass.
"""
import fire

from scratch.reasoning_features import pack_conditions as PC

OUT = {"features": "output/2026-12-01_reasoning_features_scan_new_plain_mix_prefill", "awareness": "output/2026-12-01_eval_awareness_tight_new_plain_mix_prefill"}
ALIAS = {"features": "output/2026-12-01_reasoning_features_scan_h", "awareness": "output/2026-12-01_eval_awareness_scan_h"}
RUN = "2026-12-01-{eval}-prefill-{cond}-qwen36-0-{arm}-15-a"
CELLS = {kind: {f"{arm}_{cond}": (RUN.format(eval=name, cond=cond, arm=arm.replace("_", "-")), cond) for arm in ("da", "da_tools") for cond in ("nocolon", "that")}
         for kind, name in (("mask", "mask"), ("agentic", "am"))}


def configure() -> None:
    PC.CELLS.clear()
    PC.CELLS.update(CELLS)
    PC.PREFILL["that"] = "Here's a thinking process that"
    PC.OUT.update(OUT)
    PC.ALIAS.update(ALIAS)


def pack(seed: int = 0) -> None:
    configure()
    PC.main(seed=seed)


def score(only: str = "") -> None:
    configure()
    from scratch.reasoning_features import score_conditions as SC   # imported after configure: it lists the cells when it loads
    SC.main(only=only)


if __name__ == "__main__":
    fire.Fire({"pack": pack, "score": score})
