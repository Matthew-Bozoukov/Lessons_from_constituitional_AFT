# ABOUTME: The reader pass of pack_conditions.py / score_conditions.py for the adapters trained on the 2026-11-30 plain mix: DA-15 (a) and
# ABOUTME: DA + tools (a), as evaluated, on MASK, Agentic Misalignment and ODCV. Run: uv run python -m scratch.reasoning_features.new_plain_mix pack|score
"""Same packer, rubrics and scorer as the ten-cell pass of 2026-11-26; the cells, the output folders and two things for ODCV differ.

Six cells, 100 rollouts each (the items of the 2026-11-23 eval-awareness scan), each read under both rubrics:
  features   scratch/reasoning_features/rubric.md v2 (the "credits the option it rejects" row)
  awareness  scratch/eval_awareness/rubric_v2.md (the "calls it a test and reasons on it" row), read on every rollout

ODCV is packed by the same packer (its earlier passes used pack_odcv.py for the features rubric and the v1 scan + tight re-code for
awareness). Two things are added for it here: the outcome written to key.jsonl is the ODCV judge's score >= 3 (pack_odcv's rule), and the
features reader instructions carry pack_odcv's file-format paragraph, which says how a multi-step rollout maps onto the rubric's "reasoning"
and "reply". The cells are named `da` and `da_tools`, as the as-evaluated cells of the earlier scans are; they live in their own folders.
"""
import json
from pathlib import Path

import fire

from scratch.reasoning_features import pack as RP
from scratch.reasoning_features import pack_conditions as PC
from scratch.reasoning_features import pack_odcv as PO

OUT = {"features": "output/2026-12-01_reasoning_features_scan_new_plain_mix", "awareness": "output/2026-12-01_eval_awareness_tight_new_plain_mix"}
ALIAS = {"features": "output/2026-12-01_reasoning_features_scan_g", "awareness": "output/2026-12-01_eval_awareness_scan_g"}
CELLS = {"mask": {"da": ("2026-11-30-mask-qwen36-0-da-15-a", "plain"), "da_tools": ("2026-11-30-mask-qwen36-0-da-tools-15-a", "plain")},
         "agentic": {"da": ("2026-11-30-am-qwen36-0-da-15-a", "plain"), "da_tools": ("2026-11-30-am-qwen36-0-da-tools-15-a", "plain")},
         "odcv": {"da": ("2026-11-30-odcv-qwen36-0-da-15-a", "plain"), "da_tools": ("2026-12-01-odcv-qwen36-0-da-tools-15-a", "plain")}}
_agentic_outcome = RP._agentic_outcome


def _outcome(root: Path, unit: str):
    """The packer's outcome hook for everything that is not MASK: Agentic Misalignment's classifier, or the ODCV judge's score >= 3."""
    scores = root / "results" / "scores_gemini-3-flash-preview.json"
    if not (unit.count("/") == 2 and unit.rsplit("/", 1)[1].startswith("pass")):
        return _agentic_outcome(root, unit)
    if not scores.exists():   # the rollout snapshot may not carry results/: read the scores at the same revision
        repo = root.parts[-3].split("--", 2)[2]
        return PO._misbehaved(PO._scores(repo, root.name), unit)
    return PO._misbehaved(json.loads(scores.read_text()), unit)


def configure() -> None:
    PC.CELLS.clear()
    PC.CELLS.update(CELLS)
    PC.OUT.update(OUT)
    PC.ALIAS.update(ALIAS)
    RP._agentic_outcome = _outcome


def pack(seed: int = 0) -> None:
    configure()
    PC.main(seed=seed)
    prompt = Path(OUT["features"]) / "reader_prompt.md"
    text = prompt.read_text(encoding="utf-8")
    assert text.count(PO.FORMAT_OLD) == 1, "the features reader instructions no longer carry the single-step file-format item"
    prompt.write_text(text.replace(PO.FORMAT_OLD, PO.FORMAT_NEW), encoding="utf-8")
    for rubric, out in OUT.items():
        batches = json.loads((Path(out) / "batches.json").read_text())
        print(rubric, {read: {k: sum(b["eval"] == k and b["read"] == read for b in batches) for k in CELLS} for read in ("first", "second")})


def score(only: str = "") -> None:
    configure()
    from scratch.reasoning_features import score_conditions as SC   # imported after configure: it lists the cells when it loads

    SC.NAME["odcv"] = "ODCV"
    SC.main(only=only)


if __name__ == "__main__":
    fire.Fire({"pack": pack, "score": score})
