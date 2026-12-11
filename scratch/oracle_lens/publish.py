# ABOUTME: Publishes one oracle-lens run (validation V0-V6 + the MASK read) to a dated public Hub dataset: decodes, scores,
# ABOUTME: items, activations + meta, summary, run metadata. Run: PYTHONPATH=. python scratch/oracle_lens/publish.py --run DIR [--push]
"""Stages <run>/publish/ (copies; the run dir itself is never modified), scans every staged text file for secrets and
local paths (refuses on a hit), prints the card, and with --push uploads it with src.infra.huggingface.push_run_dir
(PUBLIC) to <org>/<date>-oracle-lens-validation-mask-read (src.naming.artifact_name), then reads the file list back at
the pushed revision and compares sha256 of every file.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

from src.infra.huggingface import hf_api, hf_repo_id, push_run_dir  # noqa: E402
from src.naming import artifact_name  # noqa: E402
from src.utils import origin_url  # noqa: E402

HERE = Path(__file__).resolve().parent
DIRS = ("acts", "acts_l37", "vectors", "decodes", "decodes_sweep", "scores", "scores_sweep", "logs")
FILES = ("marker_choice.json", "run_meta.json", "validation_summary.md")
BAD = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9-]{20,}", r"C:[\\/]Users", r"nikak",
                               r"\b185\.216\.\d+\.\d+\b", r"OPENROUTER_API_KEY=\S", r"HF_TOKEN=\S", r"RUNPOD_API_KEY=\S")]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage(run: Path, summary: Path) -> Path:
    out = run / "publish"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for d in DIRS:
        if (run / d).is_dir():
            shutil.copytree(run / d, out / d)
    for f in FILES:
        if (run / f).is_file():
            shutil.copy2(run / f, out / f)
    shutil.copy2(summary, out / "validation_summary.md")
    items = out / "items"
    items.mkdir()
    for p in sorted((HERE / "validation").iterdir()):
        shutil.copy2(p, items / p.name)
    shutil.copy2(HERE / "keywords.yaml", items / "keywords.yaml")
    return out


def scan(out: Path) -> None:
    hits = []
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".log", ".yaml", ".txt"):
            t = p.read_text(encoding="utf-8", errors="replace")
            for pat in BAD:
                m = pat.search(t)
                if m:
                    hits.append(f"{p.relative_to(out)}: {pat.pattern} -> {t[max(0, m.start() - 30):m.end() + 10]!r}")
    assert not hits, "refusing to publish:\n" + "\n".join(hits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--date", default="2026-12-11")
    ap.add_argument("--commit", required=True, help="the origin commit holding the scripts that made the run")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    meta = json.loads((args.run / "run_meta.json").read_text(encoding="utf-8"))
    out = stage(args.run, args.summary)
    scan(out)
    n = {d: sum(1 for p in (out / d).rglob("*") if p.is_file()) for d in DIRS + ("items",) if (out / d).is_dir()}
    name = artifact_name("oracle-lens-validation-mask-read", date=args.date)
    fields = {
        "title": "Oracle lens on Qwen3.6-27B: validation sets V0-V6 and a keyword read of MASK rollouts (base, DA, plain)",
        "experiment": "Does the released activation oracle (ceselder/oracle-lens-qwen3.6-27b) read block-45 residuals "
                      "of Qwen3.6-27B and its DA / plain LoRA arms faithfully enough (validation V0-V6 with stop rules) "
                      "to ask whether MASK rollouts carry unverbalized test/evaluation content? Keyword scoring only; "
                      "no LLM judge was called for this run.",
        "date_generated": args.date,
        "constitution": "none",
        "source_repo": f"{origin_url()} @ {args.commit} (scratch/oracle_lens/, scratch/steering/harness.py)",
        "models": meta["models"],
        "generation_config": meta["generation_config"],
        "schema": "acts/<source>_<arm>.npy [M,5120] float32 input of block 45 (acts_l37: block 37 output, V4 concept) + "
                  "<same>_meta.jsonl (row i of the npy: row_id, position, token_index, next_text, labels); "
                  "decodes/decodes_<marker>.jsonl one record per decoded input (key, row = '<stem>:<i>' or null for "
                  "constant controls, condition real/shuffle/randn/mean/zero/noinject/textonly, phrases); "
                  "scores/scores_<decodes stem>.jsonl (+ fve, keyword flags) and refs_*.jsonl (rand_corpus, rand_other, "
                  "next FVE per row); *_sweep: the same for the V0 marker sweep; marker_choice.json; items/: the "
                  "validation item files, their README and keywords.yaml; validation_summary.md: stop-rule numbers, the "
                  "MASK reading and seeded random examples; logs/run.log. Files: " + json.dumps(n),
        "provenance": meta["provenance"],
        "gpu": meta["gpu"],
    }
    print(name, json.dumps(fields, indent=1))
    if not args.push:
        return
    url = push_run_dir(out, name, fields, private=False)
    rid = hf_repo_id(name)
    info = hf_api().dataset_info(rid, files_metadata=True)
    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    local = [p for p in out.rglob("*") if p.is_file()]
    missing = [p.relative_to(out).as_posix() for p in local if p.relative_to(out).as_posix() not in remote]
    bad = [k for p in local for k in [p.relative_to(out).as_posix()] if remote.get(k) and remote[k] != sha256(p)]
    print(json.dumps({"url": url, "repo": rid, "revision": info.sha, "private": info.private, "files_local": len(local),
                      "files_remote": len(remote), "missing": missing, "sha_mismatch": bad}, indent=1))
    assert not missing and not bad


if __name__ == "__main__":
    main()
