# ABOUTME: Publishes oracle-lens runs to dated public Hub datasets: the 2026-12-11 validation + MASK read (--mode run), and
# ABOUTME: the N=16 re-decode (--mode card builds its card locally; --mode pod-push uploads from the pod, huggingface_hub only).
"""Three modes:

--mode run (default; the 2026-12-11 run): PYTHONPATH=. python scratch/oracle_lens/publish.py --run DIR --summary MD
    --commit SHA [--push]. Stages <run>/publish/ (copies; the run dir itself is never modified), scans every staged
    text file for secrets and local paths (refuses on a hit), prints the card, and with --push uploads it with
    src.infra.huggingface.push_run_dir (PUBLIC) to <org>/<date>-oracle-lens-validation-mask-read
    (src.naming.artifact_name), then reads the file list back at the pushed revision and compares sha256 of every file.

--mode card (LOCAL, before an N=16 launch): PYTHONPATH=. python scratch/oracle_lens/publish.py --mode card --date D
    --commit SHA --n8-revision REV --out-dir DIR. Mints the repo name (artifact_name, gate_push), renders the full card
    (card_markdown: every REQUIRED field) to DIR/README.md and writes DIR/hub.json {"repo": <org>/<name>}. Both go to
    the pod, which never needs this repo's src/.

--mode pod-push (ON THE POD, run_pod_redecode.sh): python publish.py --mode pod-push --stage DIR --repo ORG/NAME
    [--tries 6]. DIR holds README.md and whatever the run has produced so far; the same secret scan, then
    create_repo(public, exist_ok) + upload_folder, retried with backoff, then the sha256 read-back. Each push is one
    commit of the whole stage, so a re-push after a later phase is a superset and a dead pod loses only what came
    after its last push. Reads HF_TOKEN from the environment.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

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


def local_env() -> None:
    """The repo's src/ and .env, for the LOCAL modes only (the pod has neither)."""
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")


def run_mode(args) -> None:
    local_env()
    from src.infra.huggingface import hf_api, hf_repo_id, push_run_dir
    from src.naming import artifact_name
    from src.utils import origin_url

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


# ------------------------------------------------------------------------------------------- N=16 re-decode
N16_SUBJECT = "oracle-lens-n16-v5-mask-read"
N8_REPO = "dougalldeepmind/2026-12-11-oracle-lens-validation-mask-read"
EXAMPLES = ("v5_base_verb_022", "v5_da_verb_092")


def n16_fields(date: str, commit: str, n8_rev: str, source_url: str, n: int = 16, k: int = 10) -> dict:
    max_new = k * (n + 1) + 16
    w = "/workspace/oracle16"
    return {
        "title": f"Oracle lens on Qwen3.6-27B: N={n}-token phrases vs N=8 on the V5 trap check and the MASK rollouts",
        "experiment": f"Re-decode of the SAME saved block-45 activations as the 2026-12-11 N=8 run ({N8_REPO}) with "
                      f"N={n}-token phrases, everything else held fixed, to ask whether longer phrases see a test remark "
                      "further ahead of it (V5 trap check) and whether silent MASK rollouts differ from verbalized ones. "
                      "Keyword scoring only; no LLM judge or API model was called.",
        "date_generated": date,
        "constitution": "none",
        "source_repo": f"{source_url} @ {commit} (scratch/oracle_lens/: decode.py, score.py, compare_n.py, publish.py, "
                       "run_pod_redecode.sh, common.py, keywords.yaml)",
        "models": "oracle, whitening and reconstructor: ceselder/oracle-lens-qwen3.6-27b @ "
                  "b077a35ad29a59a922d90b291183f773b58f5d32; subject Qwen/Qwen3.6-27B @ "
                  "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 (served revision of every rollout read, and the structure "
                  "the reconstructor is loaded over); the activations (not recomputed here) come from base and the "
                  "adapters dougalldeepmind/2026-10-05-qwen36-0-da-15 @ ce773a6b87db66bd569dd13071ec5e27201462f1 and "
                  "dougalldeepmind/2026-10-05-qwen36-0-plain @ 1565d4f3356aa1b3bea1c503700164faa240ef3a, captured in "
                  f"{N8_REPO} @ {n8_rev} (acts/).",
        "generation_config": f"Decode: oracle greedy, K={k} phrases x N={n} tokens, max_new_tokens = k*(n+1)+16 = "
                             f"{max_new}, marker <|vision_pad|> (last token; the N=8 run's choice), injection by "
                             "overwrite of block 45's input at prefill, batch 64. Reads: every V5 trap read "
                             "(v5_trap_{base,da,plain}) and every MASK read (rollouts_{base,da,plain}), real condition, "
                             "plus the N=8 run's own per-row controls on those rows (shuffle donors and randn seeds "
                             "replayed from its plan via decode.py --plan-in) and the three constants (mean, zero, "
                             "noinject). Score: release reconstructor with the ASSUMED template '{phrase}', NNLS FVE "
                             "in whitened space; test keywords from keywords.yaml. Intervals: Wilson 95% (rates), "
                             "Newcombe hybrid score 95% (differences).",
        "schema": "decodes/decodes_vision_pad__last.jsonl one record per decoded input (key, row = '<stem>:<i>' or "
                  "null for a constant, condition real/shuffle/randn/mean/zero/noinject, donor, n, k, gen_ids, "
                  "phrase_ids, phrases, n_phrases, hit_max_new); decodes/decode_run_*.json (prompt ids, settings), "
                  "decode_selfcheck.json; scores/scores_decodes_vision_pad__last.jsonl (+ fve, kw_hits; constants "
                  "carry per_row FVE), refs_*.jsonl (rand_corpus, rand_other, next FVE per row), summary_*.md/json; "
                  "summary/<date>_n16_vs_n8_summary.md the N=16 vs N=8 comparison; gate.json the early format gate; "
                  "in/plan.jsonl the decode plan; run_status.json phase timings, cost estimate and exit status; "
                  "logs/*.log. Row keys '<stem>:<i>' index row i of acts/<stem>.npy + <stem>_meta.jsonl in "
                  f"{N8_REPO}.",
        "provenance": f"LOCAL: python scratch/oracle_lens/decode.py --acts <{N8_REPO}>/acts --control-rows 1000 "
                      "--control-all v0_chat v2_topics --plan-out plan_full.jsonl (no GPU), filtered to the six "
                      "stems -> in/plan.jsonl; python scratch/oracle_lens/publish.py --mode card; uv run runpod up "
                      "--name nika-oracle-lens-n16 --eval mask --target Qwen/Qwen3.6-27B --gpu 'NVIDIA A100 80GB "
                      "PCIe' --disk_gb 350 --max_hours 4 --image runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204 "
                      "--push_env; scp code, the six stems' acts, the plan, the card and the N=8 decodes/scores of "
                      f"the same keys to {w}. POD: bash {w}/code/run_pod_redecode.sh start, which runs decode.py "
                      f"--files rollouts_base rollouts_da rollouts_plain v5_trap_base v5_trap_da v5_trap_plain --n {n} "
                      f"--k {k} --marker '<|vision_pad|>' --marker-sub last --plan-in in/plan.jsonl --batch 64; "
                      "compare_n.py --gate-check (first 640 real reads); score.py --recon-template '{phrase}'; "
                      f"compare_n.py --a n8 --b {w} --gate gate.json --examples {' '.join(EXAMPLES)}; publish.py "
                      "--mode pod-push after every phase; then the pod deletes itself.",
    }


def card_mode(args) -> None:
    local_env()
    from src.infra.huggingface import card_markdown, gate_push, hf_repo_id
    from src.naming import artifact_name
    from src.utils import origin_url

    name = artifact_name(N16_SUBJECT, date=args.date)
    fields = n16_fields(args.date, args.commit, args.n8_revision, origin_url())
    repo = hf_repo_id(name)
    gate_push(repo, fields, what="dataset push")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "README.md").write_text(card_markdown(fields), encoding="utf-8", newline="\n")
    (args.out_dir / "hub.json").write_text(json.dumps({"repo": repo, "date": args.date, "commit": args.commit}),
                                           encoding="utf-8")
    print(repo)


def pod_push(args) -> None:
    from huggingface_hub import HfApi

    assert (args.stage / "README.md").is_file(), "the card (README.md) is built locally and must be in the stage"
    scan(args.stage)
    api = HfApi()
    for attempt in range(1, args.tries + 1):
        try:
            api.create_repo(args.repo, repo_type="dataset", private=False, exist_ok=True)
            api.upload_folder(folder_path=str(args.stage), repo_id=args.repo, repo_type="dataset",
                              commit_message=args.message or "oracle-lens N=16 checkpoint")
            info = api.dataset_info(args.repo, files_metadata=True)
            break
        except Exception as e:  # noqa: BLE001 - network / 5xx / 429: retry, then fail loudly
            print(f"push attempt {attempt}/{args.tries} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            if attempt == args.tries:
                raise
            time.sleep(min(300, 20 * 2 ** attempt))
    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    local = [p for p in args.stage.rglob("*") if p.is_file()]
    missing = [p.relative_to(args.stage).as_posix() for p in local if p.relative_to(args.stage).as_posix() not in remote]
    bad = [k for p in local for k in [p.relative_to(args.stage).as_posix()] if remote.get(k) and remote[k] != sha256(p)]
    res = {"repo": args.repo, "revision": info.sha, "private": info.private, "files_local": len(local),
           "files_remote": len(remote), "missing": missing, "sha_mismatch": bad, "time": time.strftime("%H:%M:%S")}
    print(json.dumps(res), flush=True)
    assert not missing and not bad and not info.private, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "card", "pod-push"], default="run")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--date", default="2026-12-11")
    ap.add_argument("--commit", help="the origin commit holding the scripts that made the run")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--n8-revision", help="--mode card: the N=8 repo revision the activations are read from")
    ap.add_argument("--out-dir", type=Path, help="--mode card: where README.md + hub.json go")
    ap.add_argument("--stage", type=Path, help="--mode pod-push: the directory to upload (README.md inside)")
    ap.add_argument("--repo", help="--mode pod-push: <org>/<name> from hub.json")
    ap.add_argument("--message", default="")
    ap.add_argument("--tries", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "run":
        assert args.run and args.summary and args.commit, "--mode run needs --run, --summary and --commit"
        run_mode(args)
    elif args.mode == "card":
        assert args.commit and args.n8_revision and args.out_dir, "--mode card needs --commit, --n8-revision, --out-dir"
        card_mode(args)
    else:
        assert args.stage and args.repo, "--mode pod-push needs --stage and --repo"
        pod_push(args)


if __name__ == "__main__":
    main()
