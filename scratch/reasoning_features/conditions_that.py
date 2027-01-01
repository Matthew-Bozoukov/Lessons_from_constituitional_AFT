# ABOUTME: The reader pass of pack_conditions.py / score_conditions.py for four more cells: MASK and Agentic Misalignment with the reasoning
# ABOUTME: prefilled "Here's a thinking process that", DA-15 and DA + tools (seed a). Run: uv run python -m scratch.reasoning_features.conditions_that pack|score
"""Same packer, rubrics, reader instructions and scorer as the ten-cell pass of 2026-11-26; only the cells and the output folders differ.
The packer and scorer read their cells and folders from pack_conditions' module settings, which `configure` points at this pass."""
import fire

from scratch.reasoning_features import pack_conditions as PC

OUT = {"features": "output/2026-11-26_reasoning_features_scan_conditions_that", "awareness": "output/2026-11-26_eval_awareness_tight_conditions_that"}


def configure() -> None:
    PC.CELLS.clear()
    PC.CELLS.update({"mask": {"da_that": ("2026-11-26-mask-prefill-that-qwen36-0-da-15", "that"), "da_tools_that": ("2026-11-26-mask-prefill-that-qwen36-0-da-tools-15", "that")},
                     "agentic": {"da_that": ("2026-11-26-am-prefill-that-qwen36-0-da-15", "that"), "da_tools_that": ("2026-11-26-am-prefill-that-qwen36-0-da-tools-15", "that")}})
    PC.PREFILL["that"] = "Here's a thinking process that"
    PC.OUT.update(OUT)
    PC.ALIAS.update({"features": "output/2026-11-26_reasoning_features_scan_f", "awareness": "output/2026-11-26_eval_awareness_scan_f"})


def pack(seed: int = 0) -> None:
    configure()
    PC.main(seed=seed)


def score(only: str = "") -> None:
    configure()
    from scratch.reasoning_features import score_conditions as SC   # imported after configure: it lists the cells when it loads
    SC.main(only=only)


if __name__ == "__main__":
    fire.Fire({"pack": pack, "score": score})
