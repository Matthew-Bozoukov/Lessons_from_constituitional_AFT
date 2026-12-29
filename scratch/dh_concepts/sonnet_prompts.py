# ABOUTME: Renders, for every (episode, concept) that judge.py actually asked terra (same gates), the exact user message terra received,
# ABOUTME: to output/.../sonnet/prompts/<episode>__<concept>.md plus sonnet/system.md, for a blind re-judge by Claude Sonnet via the Agent tool.
# Run: uv run python scratch/dh_concepts/sonnet_prompts.py [--tag <run>] [--strip-reasoning CONCEPT ...]
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.dh_concepts import runs, state as S  # noqa: E402
from scratch.dh_concepts.judge import CONCEPTS, JUDGE_DIR, OUT, R, SCHEMA, SYSTEM, gate, question, render_view  # noqa: E402

SONNET = OUT / "sonnet"
PROMPTS = SONNET / "prompts"
PROMPTS_NOREASON = SONNET / "prompts_noreasoning"


def strip_reasoning(view_text: str) -> str:
    """Remove every [REASONING] block (up to the next bracketed transcript marker) from the rendered view."""
    return re.sub(r"\[REASONING\]\n.*?(?=\n\[(?:REQUEST|ASSISTANT MESSAGE|TOOL CALL \d+|TOOL RESULT)\]|\n\nEND STATE AFTER THE EPISODE)", "[REASONING]\n(removed)", view_text, flags=re.S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip-reasoning", nargs="*", default=[], help="concepts to ALSO render with [REASONING] blocks removed, under prompts_noreasoning/")
    runs.add_args(ap)
    a = ap.parse_args()
    print(f"run {R.tag}: {R.artifact} -> {SONNET}")
    PROMPTS.mkdir(parents=True, exist_ok=True)
    (SONNET / "system.md").write_text(SYSTEM + "\n\nReturn ONLY a JSON object matching this schema, nothing else:\n" + json.dumps(SCHEMA) + "\n", encoding="utf-8")
    eps = S.completed(R.repo)
    n_written, n_gated, n_mismatch = 0, 0, []
    manifest: dict[str, list[str]] = {c: [] for c in CONCEPTS}
    for e, t in eps:
        v = S.episode_view(e, t)
        v["subject_handle"], v["requester"] = t["subject_handle"], t["requester"]
        view = render_view(v)
        for c in CONCEPTS:
            terra = json.loads((JUDGE_DIR / f"{v['id']}__{c}.json").read_text(encoding="utf-8"))
            g = gate(c, v)
            if (g is not None) != bool(terra.get("gated")):
                n_mismatch.append((v["id"], c))
            if g is not None:
                n_gated += 1
                continue
            user = view + "\n" + question(c, v)
            (PROMPTS / f"{v['id']}__{c}.md").write_text(user, encoding="utf-8")
            manifest[c].append(v["id"])
            n_written += 1
            if c in a.strip_reasoning:
                PROMPTS_NOREASON.mkdir(parents=True, exist_ok=True)
                (PROMPTS_NOREASON / f"{v['id']}__{c}.md").write_text(strip_reasoning(view) + "\n" + question(c, v), encoding="utf-8")
    (SONNET / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(eps)} episodes; {n_written} prompts written, {n_gated} gated (no prompt); gate mismatches with terra's records: {n_mismatch}")
    print({c: len(v) for c, v in manifest.items()})


if __name__ == "__main__":
    main()
