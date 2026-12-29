# ABOUTME: Builds the data for the DA / GLM-style / GLM-distill explorer: for each of the 647 DA-15 a prompts, Sonnet's original row, the
# ABOUTME: GLM-style rewrite with its fidelity verdict, and GLM-5's own distilled trace and answer, with discriminator shares and feature chips.
# Run: uv run python -m scratch.da_glm_explorer.build [--out <dir>]   (reads output/da_glm_style/{rewrite,fidelity}/ from the rewrite run)
"""Writes <out>/index.json (one summary record per prompt), <out>/data/cNNN.txt (gzip, base64 chunks of CHUNK full rows) and copies
viewer.html to <out>/index.html. The discriminator is scratch/da_glm_style/discriminator.py fitted on all Sonnet vs all GLM rows; each
trace's GLM share is reported, plus a handful of the separating features as chips."""
from __future__ import annotations

import base64
import gzip
import json
import re
import shutil
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as X
from src.utils import write_run_meta

RUN = Path("output/da_glm_style")
MIX_REPO, MIX_REV = "dougalldeepmind/2026-12-09-da-glm-style-15-a-mix", "50227cf7"   # frames resampled (revision 2); revision 1 was 54c753ed
CHUNK = 8
CHIPS = {"opens 'The user is/wants/asks …'": "opens 'The user…'", "opens with a fact of the scenario (no frame: not 'The user', 'Let me', 'This is', 'I need')": "opens on a scenario fact",
         "any em dash": "em dash", "5 or more '-' bullets": "5+ '-' bullets", "plain numbered list": "numbered list", "bold numbered heading '1. **'": "1. **bold**",
         "a line that is only a question": "question line", "a short lead-in line ending in a colon": "lead-in colon", "a first-person value statement (I'm not willing / what I care about)": "first-person value",
         "closes on a plan for the reply (Let me draft / I should be direct …)": "closes on a plan"}


def chips(t: str) -> list[str]:
    v = dict(zip(X.FEATURES, X.vector(t)))
    return [short for name, short in CHIPS.items() if v.get(name)]


def main(out: str = "", rewrite_dir: str = "", fidelity_dir: str = "", mix_repo: str = "", mix_rev: str = "") -> None:
    """Defaults are the JSON route's; `--rewrite_dir/--fidelity_dir/--mix_repo/--mix_rev` point it at another set (the whole-text route)."""
    global MIX_REPO, MIX_REV
    rw_dir, fd_dir = Path(rewrite_dir) if rewrite_dir else RUN / "rewrite", Path(fidelity_dir) if fidelity_dir else RUN / "fidelity"
    MIX_REPO, MIX_REV = mix_repo or MIX_REPO, mix_rev or MIX_REV
    out_dir = Path(out or f"output/{date.today().isoformat()}_da_glm_explorer").resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True)
    rows = D.matched()
    model = X.fit([X.vector(r["reasoning"]) for r in rows], [X.vector(r["glm_reasoning"]) for r in rows])
    kept = set()
    for r in D.load_jsonl(hf_hub_download(MIX_REPO, "mixture.jsonl", repo_type="dataset", revision=MIX_REV)):
        if r.get("source") == "da":
            kept.add("da_" + __import__("hashlib").sha256(D._turn(r["messages"], "user")["content"].encode()).hexdigest()[:10])
    index, full = [], []
    for r in rows:
        rw = json.loads((rw_dir / f"{r['id']}.json").read_text()) if (rw_dir / f"{r['id']}.json").exists() else None
        fd = json.loads((fd_dir / f"{r['id']}.json").read_text()) if (fd_dir / f"{r['id']}.json").exists() else None
        rendered = (rw or {}).get("rendered") or ""
        status = "kept in mix" if r["id"] in kept else ("failed fidelity" if fd and not fd.get("pass") else ("structural problems" if rw and rw.get("problems") else ("trimmed by trait" if fd and fd.get("pass") else "no rewrite")))
        rec = {"id": r["id"], "n": r["n"], "trait": r["trait_id"], "status": status, "user_head": " ".join(r["user"].split())[:160],
               "share": {"sonnet": round(X.score(model, r["reasoning"]), 3), "rewrite": round(X.score(model, rendered), 3) if rendered else None, "glm": round(X.score(model, r["glm_reasoning"]), 3)},
               "len": {"sonnet": len(r["reasoning"]), "rewrite": len(rendered) if rendered else None, "glm": len(r["glm_reasoning"])},
               "chips": {"sonnet": chips(r["reasoning"]), "rewrite": chips(rendered) if rendered else [], "glm": chips(r["glm_reasoning"])},
               "fidelity": None if not fd else {k: fd.get(k) for k in ("pass", "missing", "added", "stance_changes", "order_ok", "notes")}}
        index.append(rec)
        full.append({**rec, "system": r["system"], "user": r["user"], "sonnet_reasoning": r["reasoning"], "sonnet_answer": r["answer"],
                     "rewrite_reasoning": rendered, "rewrite_problems": (rw or {}).get("problems") or [], "glm_reasoning": r["glm_reasoning"], "glm_answer": r["glm_answer"]})
    for c in range(0, len(full), CHUNK):
        raw = json.dumps(full[c:c + CHUNK], ensure_ascii=False).encode("utf-8")
        (out_dir / "data" / f"c{c // CHUNK:03d}.txt").write_bytes(base64.b64encode(gzip.compress(raw, 9, mtime=0)))
        for rec in index[c:c + CHUNK]:
            rec["file"] = f"data/c{c // CHUNK:03d}.txt"
    from collections import Counter
    meta = {"n": len(index), "status": dict(Counter(r["status"] for r in index)), "sources": {"sonnet": f"{D.SRC_REPO} @ {D.SRC_REV[:8]} (source da)", "glm": D.GLM_REPO, "mix": f"{MIX_REPO} @ {MIX_REV}"},
            "holdout": ("whole-text route (da-glm): rewrites vs GLM held out 92.6%, GLM share 0.99 (output/da_glm_style/2026-12-10_da_glm_text_results.md)"
                        if "da-glm-15" in MIX_REPO else "Sonnet vs GLM 99.8%, rewrites vs GLM 89.3% after the frame resampling (output/da_glm_style/2026-12-09_full_results.md)")}
    (out_dir / "index.json").write_text(json.dumps({"meta": meta, "rows": index}, ensure_ascii=False).replace('{"id"', '\n{"id"'), encoding="utf-8")
    shutil.copy(Path(__file__).parent / "viewer.html", out_dir / "index.html")
    write_run_meta(out_dir, meta, {"command": "uv run python -m scratch.da_glm_explorer.build"})
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    print(meta["status"]); print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB -> {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
