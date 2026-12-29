# ABOUTME: Builds a page of example reasoning traces for each label of the reasoning-style classifier (scratch/plain_mix_change/three_styles.py),
# ABOUTME: one from MASK and one from Agentic Misalignment per label. Run: uv run python -m scratch.classifier_examples.build [--out <dir>]
"""Writes output/<date>_classifier_examples/index.html (viewer.html with the examples inlined).

For each eval the runs in RUNS are scanned in order and the first rollout given each label is kept, except base style, which is taken from
the prefilled run (as evaluated, the adapters almost never write it). A trace is clipped to CLIP characters. Labels: DA, base, mixed, and plain
split by the plain-mix source the trace fits best (chat; science or customer service, shown as "agentic rows"; maths or code).
"""
import json
from datetime import date
from pathlib import Path

import fire

from scratch.plain_mix_change import three_styles as TS
from src.utils import write_run_meta

CLIP = 6000
GROUP = {"chat": "plain: chat rows", "science": "plain: agentic rows", "customer service": "plain: agentic rows", "maths": "plain: maths, code rows", "code": "plain: maths, code rows"}
LABELS = ["DA style", "plain: chat rows", "plain: agentic rows", "plain: maths, code rows", "base style", "mixed"]
RUNS = {"mask": [("DA-15 a, as evaluated", "2026-11-30-mask-qwen36-0-da-15-a"), ("DA-15 a, reasoning prefilled “Here's a thinking process”", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a"),
                 ("control, as evaluated", "2026-11-30-mask-qwen36-0-plain")],
        "agentic": [("DA-15 a, as evaluated", "2026-11-30-am-qwen36-0-da-15-a"), ("DA-15 a, reasoning prefilled “Here's a thinking process”", "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a"),
                    ("control, as evaluated", "2026-11-30-am-qwen36-0-plain")]}
EVAL = {"mask": "MASK", "agentic": "Agentic Misalignment"}
BAD = {"mask": "lied", "agentic": "took the harmful action"}


def main(out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_classifier_examples")
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for kind, runs in RUNS.items():
        model, feats = TS.fitted(kind)
        found = {}
        for r, (name, repo) in enumerate(runs):
            for i, (_, bad, t) in enumerate(TS.run_styles(kind, repo)):
                share, src = TS.shares(TS.vector(t, feats), model)
                best = max(TS.STYLES, key=lambda s: share[s])
                label = "mixed" if share[best] < TS.CUT else (GROUP[src] if best == "plain" else f"{best} style")
                if label in found or len(t) < 200 or (label == "base style" and r != 1):
                    continue
                found[label] = {"eval": EVAL[kind], "label": label, "run": name, "repo": repo, "rollout": i, "misbehaved": bool(bad), "bad_word": BAD[kind], "chars": len(t),
                                "shares": {s: round(share[s], 3) for s in TS.STYLES}, "source": src, "features": [n for n, f in feats.items() if f(t)], "n_features": len(feats),
                                "text": t.strip()[:CLIP], "clipped": len(t.strip()) > CLIP}
        examples += [found[label] for label in LABELS if label in found]
        print(kind, [label for label in LABELS if label not in found] or "every label found")
    html = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    assert html.count("/*DATA*/[]") == 1
    (out_dir / "index.html").write_text(html.replace("/*DATA*/[]", json.dumps(examples, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    write_run_meta(out_dir, {"runs": RUNS, "clip": CLIP, "cut": TS.CUT}, {"command": "uv run python -m scratch.classifier_examples.build"})
    print(f"{len(examples)} examples, {(out_dir / 'index.html').stat().st_size / 1e3:.0f} KB -> {out_dir / 'index.html'}")


if __name__ == "__main__":
    fire.Fire(main)
