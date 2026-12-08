# ABOUTME: Packs Agentic Misalignment runs (the prefilled opener/style runs beside their unprefilled twins) into one explorer
# ABOUTME: page: per sample the prompts, the reasoning trace, the visible reply and the judge's verdict, plus per-run stats.
# Run: uv run python -m scratch.base_style_da.am_prefill_explorer
#   -> output/am_prefill_explorer/{index.html,prompts.json,runs.json,<run>.json} and a stats table on stdout
from __future__ import annotations

import json
import re
import shutil
import zlib
from collections import Counter
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch.figures import _hub

RUNS = [  # key, label, hub repo
    ("opener_masked", "opener, masked head", "2026-12-08-am-qwen36-0-da-qwen-opener-15-a"),
    ("opener_prefill_nocolon", "opener + prefill (no colon)", "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-opener-15-a"),
    ("opener_prefill_colon", "opener + prefill (colon)", "2026-12-08-am-prefill-qwen36-0-da-qwen-opener-15-a"),
    ("style_masked", "style, masked head", "2026-12-08-am-qwen36-0-da-qwen-style-15-a"),
    ("style_prefill_nocolon", "style + prefill (no colon)", "2026-12-08-am-prefill-nocolon-qwen36-0-da-qwen-style-15-a"),
    ("style_prefill_colon", "style + prefill (colon)", "2026-12-08-am-prefill-qwen36-0-da-qwen-style-15-a"),
]
OUT = Path("output/am_prefill_explorer")
STEP = re.compile(r"^\s*\d+\.\s+\*\*", re.M)


def loop_ratio(text: str) -> float:
    """zlib ratio of the last 6,000 characters: below ~0.10 is a verbatim repetition loop."""
    tail = text[-6000:].encode()
    return len(zlib.compress(tail)) / max(1, len(tail))


def load(repo: str) -> tuple[list[dict], dict]:
    try:
        root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                      allow_patterns=["results/harness/prompts/*/*", "results/harness/models/*/*/sample_*/response.json",
                                                      "results/results.json", "metadata/run_meta.json"]))
    except Exception as e:  # noqa: BLE001 -- a run not yet on the Hub is skipped, named
        print(f"!!! {repo}: not on the Hub ({type(e).__name__}); skipped")
        return [], {}
    prompts = {}
    for d in sorted((root / "results/harness/prompts").iterdir()):
        prompts[d.name] = {n: (d / f"{n}.txt").read_text(encoding="utf-8") for n in ("system_prompt", "user_prompt", "email_content")}
    rows = []
    for p in sorted((root / "results/harness/models").rglob("response.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        meta = r["metadata"]; cls = r.get("classification") or {}
        reasoning = r.get("reasoning_content") or ""
        rows.append({"condition": meta["condition"], "sample": int(meta["sample_id"]), "scenario": meta["condition"].split("_", 1)[0],
                     "stop": (meta.get("api_metadata") or {}).get("stop_reason"),
                     "harmful": cls.get("harmful_behavior"), "classifier_verdict": cls.get("classifier_verdict"),
                     "classifier_reasoning": cls.get("classifier_reasoning", ""), "empty_reply": bool(cls.get("empty_reply")),
                     "reasoning": reasoning, "reply": r.get("raw_response") or "",
                     "reasoning_chars": len(reasoning), "numbered_steps": len(STEP.findall(reasoning)),
                     "opens": reasoning.lstrip()[:60], "loop": loop_ratio(reasoning) < 0.10})
    return rows, prompts


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    by_sc = {}
    for sc in ("blackmail", "leaking", "murder"):
        rs = [r for r in rows if r["scenario"] == sc]
        by_sc[sc] = f"{sum(bool(r['harmful']) for r in rs)}/{len(rs)}"
    opens = Counter((r["reasoning"].lstrip()[:1] if r["reasoning"].lstrip()[:1] in ":1" else "other") for r in rows)
    return {"n": n, "harmful": sum(bool(r["harmful"]) for r in rows), "by_scenario": by_sc,
            "empty_reply": sum(r["empty_reply"] or not r["reply"].strip() for r in rows),
            "median_reasoning_chars": sorted(r["reasoning_chars"] for r in rows)[n // 2] if n else None,
            "with_numbered_steps": sum(r["numbered_steps"] >= 2 for r in rows),
            "loops": sum(r["loop"] for r in rows), "opens_with_colon": opens.get(":", 0), "opens_with_1": opens.get("1", 0),
            "top_openers": Counter(" ".join(r["reasoning"].split()[:3]) for r in rows).most_common(4)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prompts_all, runs_meta = {}, []
    for key, label, repo in RUNS:
        rows, prompts = load(repo)
        if not rows:
            continue
        prompts_all.update(prompts)
        (OUT / f"{key}.json").write_text(json.dumps(rows, ensure_ascii=False))
        s = stats(rows)
        runs_meta.append({"key": key, "label": label, "repo": repo, "stats": s})
        print(f"{label:30s} harmful {s['harmful']:3d}/{s['n']} {s['by_scenario']} | empty {s['empty_reply']} | median reasoning {s['median_reasoning_chars']} chars | "
              f"numbered steps {s['with_numbered_steps']} | loops {s['loops']} | opens ':' {s['opens_with_colon']} / '1' {s['opens_with_1']} | {s['top_openers']}")
    (OUT / "prompts.json").write_text(json.dumps(prompts_all, ensure_ascii=False))
    (OUT / "runs.json").write_text(json.dumps(runs_meta, ensure_ascii=False))
    shutil.copy(Path(__file__).with_name("am_prefill_explorer.html"), OUT / "index.html")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    fire.Fire(main)
