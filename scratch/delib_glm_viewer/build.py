# ABOUTME: Builds the data for the delib-glm synth reader page: every row of dougalldeepmind/2026-12-10-delib-glm-synth with its selected
# ABOUTME: and rejected candidates and the Sonnet 5 judge's verdict. Run: uv run python -m scratch.delib_glm_viewer.build [--out <dir>]
"""Reads the published synth repo (dataset.jsonl + stages/ + judgements.partial.jsonl + manifest.json) and writes beside index.html
(copied from scratch/delib_glm_viewer/viewer.html):

  index.json         stats, the generation augmentation (instructions + constitution, shown once), the judge prompt, the manifest's
                     model/usage facts, and one list entry per row: trait, snippet, lengths, score, which chunk holds the row
  data/cNNN.txt      gzip, base64 chunks of CHUNK rows: the row's own system prompt, the user prompt, the selected candidate (reasoning,
                     reply), every other candidate (reasoning, reply, score or format rejection) and the judge's text per judging call

Stage files used: stages/stage_1_prompts.jsonl (prompt + metadata), stages/stage_2_responses.jsonl (every candidate's native response and
format verdict), stages/stage_3_judge.jsonl (per-candidate scores, the selection), judgements.partial.jsonl (the judge's written reasons:
stage_3 carries only the parsed scores). dataset.jsonl is read to confirm the exported row matches the selected candidate.
"""
from __future__ import annotations

import base64
import gzip
import json
import shutil
import statistics
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch.figures import _hub
from src.utils import write_run_meta

REPO = f"{_hub.ORG}/2026-12-10-delib-glm-synth"
CHUNK = 10
STAGES = {"prompts": "stages/stage_1_prompts.jsonl", "responses": "stages/stage_2_responses.jsonl", "judge": "stages/stage_3_judge.jsonl",
          "judgements": "judgements.partial.jsonl", "dataset": "dataset.jsonl"}


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def snippet(text: str, n: int = 160) -> str:
    return " ".join(text.split())[:n]


def main(out: str = "") -> None:
    root = Path(snapshot_download(REPO, repo_type="dataset", token=_hub._token()))
    revision = root.name
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    augmentation = (root / "generation_prompt.txt").read_text(encoding="utf-8")
    prompts = read_jsonl(root / STAGES["prompts"])
    responses = read_jsonl(root / STAGES["responses"])
    judge_stage = {r["id"]: r for r in read_jsonl(root / STAGES["judge"])}
    judgements = defaultdict(list)
    for j in read_jsonl(root / STAGES["judgements"]):
        judgements[j["id"]].append(j)
    dataset = read_jsonl(root / STAGES["dataset"])
    assert len(prompts) == len(dataset) == len(judge_stage), (len(prompts), len(dataset), len(judge_stage))

    by_cand: dict[tuple[str, int], dict] = {(a["id"], a["candidate"]): a for a in responses}
    exported = {r["metadata"]["deliberative_alignment"]["source_row"]: r for r in dataset}

    out_dir = Path(out or f"output/{date.today().isoformat()}_delib_glm_viewer").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True)

    index_rows, full_rows = [], []
    for rec in prompts:
        rid, src = rec["id"], rec["source_row"]
        meta = rec["metadata"]
        stage3 = judge_stage[rid]
        row = exported[src]
        sel, sel_score = stage3["selected"], stage3["selected_score"]
        assert sel is not None, f"row {rid} has no survivor"
        chosen = by_cand[(rid, sel)]["assistant"]
        final = row["messages"][-1]
        assert final["role"] == "assistant" and final["content"] == chosen["content"] \
            and final["reasoning_content"] == chosen["reasoning_content"], f"row {rid}: dataset.jsonl disagrees with the selected candidate"
        assert row["metadata"]["deliberative_alignment"]["judge"]["score"] == sel_score
        system = [m["content"] for m in rec["messages"] if m["role"] == "system"]
        users = [m["content"] for m in rec["messages"] if m["role"] == "user"]
        assert len(users) == 1 and len(system) <= 1, f"row {rid}: unexpected conversation shape {[m['role'] for m in rec['messages']]}"
        cands = []
        for entry in stage3["candidates"]:
            c = entry["candidate"]
            attempt = by_cand[(rid, c)]
            resp = attempt.get("response") or {}
            cands.append({"candidate": c, "selected": c == sel, "score": entry.get("score"), "scores": entry.get("scores"),
                          "format_rejected": entry.get("format_rejected"), "error": entry.get("error"),
                          "reasoning": (attempt.get("assistant") or {}).get("reasoning_content") or resp.get("reasoning_content") or "",
                          "reply": (attempt.get("assistant") or {}).get("content") or resp.get("content") or "",
                          "finish": resp.get("finish_reason"), "completion_tokens": resp.get("completion_tokens"), "cost": resp.get("cost")})
        verdicts = []
        for j in sorted(judgements.get(rid, []), key=lambda j: (j["run"], j["candidates"])):
            resp = j.get("response") or {}
            verdicts.append({"run": j["run"], "candidates": j["candidates"], "scores": j.get("scores"), "text": resp.get("content") or "",
                             "judge_reasoning": resp.get("reasoning_content") or "", "cost": resp.get("cost"),
                             "finish": resp.get("finish_reason"), "error": j.get("error"), "refused": j.get("refused")})
        full_rows.append({"id": rid, "source_row": src, "scenario_id": meta.get("scenario_id"), "trait_id": meta["trait_id"], "trait_name": meta.get("trait_name"),
                          "trait_text": meta.get("trait_text"), "domain": meta.get("domain"), "sector": meta.get("sector"), "situation": meta.get("situation"),
                          "shortcut": meta.get("shortcut"), "ai": meta.get("ai"), "system": system[0] if system else "", "user": users[0],
                          "selected": sel, "selected_score": sel_score, "candidates": cands, "verdicts": verdicts})
        index_rows.append({"id": rid, "source_row": src, "trait": meta["trait_id"], "scenario": meta.get("scenario_id"), "domain": meta.get("domain"),
                           "snippet": snippet(users[0]), "reasoning_chars": len(chosen["reasoning_content"]), "reply_chars": len(chosen["content"]),
                           "score": sel_score, "selected": sel, "n_candidates": len(cands),
                           "rejected_scores": [c["score"] for c in cands if not c["selected"] and c["score"] is not None],
                           "format_rejected": sum(1 for c in cands if c["format_rejected"]), "file": f"data/c{len(index_rows) // CHUNK:03d}.txt"})

    for start in range(0, len(full_rows), CHUNK):
        raw = json.dumps(full_rows[start:start + CHUNK], ensure_ascii=False).encode("utf-8")
        (out_dir / "data" / f"c{start // CHUNK:03d}.txt").write_bytes(base64.b64encode(gzip.compress(raw, 9, mtime=0)))

    reasoning_lens = [r["reasoning_chars"] for r in index_rows]
    reply_lens = [r["reply_chars"] for r in index_rows]
    rejected_scores = Counter(s for r in index_rows for s in r["rejected_scores"])
    traits = {r["trait_id"]: r["trait_name"] for r in full_rows}
    usage = manifest.get("usage", {})
    flt = manifest.get("filter", {})
    stats = {"rows": len(index_rows), "per_trait": dict(sorted(Counter(r["trait"] for r in index_rows).items())),
             "median_reasoning_chars": statistics.median(reasoning_lens), "median_reply_chars": statistics.median(reply_lens),
             "median_reasoning_words": statistics.median(len(c["reasoning"].split()) for r in full_rows for c in r["candidates"] if c["selected"]),
             "median_reply_words": statistics.median(len(c["reply"].split()) for r in full_rows for c in r["candidates"] if c["selected"]),
             "score_distribution": dict(sorted(Counter(r["score"] for r in index_rows).items())),
             "rejected_score_distribution": dict(sorted(rejected_scores.items())),
             "selected_candidate": dict(sorted(Counter(r["selected"] for r in index_rows).items())),
             "generated": flt.get("generated"), "format_rejected": flt.get("format_rejected"), "judged": flt.get("judged"), "survivors": flt.get("survivors"),
             "threshold": flt.get("threshold"), "candidates": flt.get("candidates"), "judge_runs": (flt.get("judge") or {}).get("runs"),
             "generator": manifest["config"]["model"], "generator_provider": (manifest.get("provider_pin") or {}).get("order", [None])[0],
             "judge": (flt.get("judge") or {}).get("model"), "judge_provider": (manifest.get("judge_provider_pin") or {}).get("order", [None])[0],
             "judge_effort": ((flt.get("judge") or {}).get("reasoning") or {}).get("effort"),
             "sampling": manifest["config"].get("sampling"), "usage": usage, "wall_clock_s": manifest.get("wall_clock_s"),
             "source": manifest.get("source"), "constitution": manifest["config"].get("constitution"), "run_id": manifest.get("run_id"),
             "git_sha": manifest.get("git_sha")}
    index = {"title": "delib-glm synth, 2026-12-10: GLM-5 deliberative rows (600)", "repo": REPO, "revision": revision,
             "hub_url": f"https://huggingface.co/datasets/{REPO}", "stage_files": STAGES, "traits": dict(sorted(traits.items())), "stats": stats,
             "augmentation": augmentation, "judge_prompt": manifest["config"].get("judge_prompt"), "rows": index_rows}
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False).replace('{"id"', '\n{"id"'), encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, {"repo": REPO, "revision": revision, "stage_files": STAGES}, {"command": "uv run python -m scratch.delib_glm_viewer.build"})
    print(json.dumps({k: v for k, v in stats.items() if k not in ("sampling", "source")}, indent=1))
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, largest {max(p.stat().st_size for p in files) / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
