# ABOUTME: Prompt-end oracle read (2026-12-15): stages the run (reads, decodes, both judges' raw outputs + prompts, WildChat ids,
# ABOUTME: tables) and pushes it PUBLIC to <org>/<date>-oracle-lens-promptend-mask-wildchat. Run: PYTHONPATH=. python <this> --commit SHA [--push]
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scratch" / "oracle_lens"))
import publish as P  # noqa: E402  (scan, sha256, local_env)

RUN = ROOT / "output/oracle_lens/run_2026-12-15_promptend"
SUBJECT = "oracle-lens-promptend-mask-wildchat"
DATE = "2026-12-15"


def stage() -> Path:
    out = RUN / "publish"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for src, dst in [("reads.jsonl", "reads.jsonl"), ("tables.json", "results/tables.json"),
                     ("template_check.json", "metadata/template_check.json"),
                     ("prep_sources.json", "metadata/prep_sources.json"), ("wildchat_sample.jsonl", "wildchat_sample.jsonl"),
                     ("in/mask_items.jsonl", "inputs/mask_items.jsonl"), ("in/wildchat_items.jsonl", "inputs/wildchat_items.jsonl"),
                     ("pod/decodes/decodes_vision_pad__last.jsonl", "decodes/decodes_vision_pad__last.jsonl"),
                     ("pod/decodes/decode_run_vision_pad__last.json", "decodes/decode_run_vision_pad__last.json"),
                     ("pod/decodes/decode_selfcheck.json", "decodes/decode_selfcheck.json"),
                     ("pod/run.log", "logs/pod_run.log"), ("handcheck.jsonl", "results/handcheck.jsonl")]:
        if (RUN / src).exists():
            (out / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RUN / src, out / dst)
    for p in (RUN / "pod/acts").glob("*_meta.jsonl"):
        (out / "acts_meta").mkdir(exist_ok=True)
        shutil.copy2(p, out / "acts_meta" / p.name)
    (out / "judge").mkdir()
    for p in (RUN / "judge").glob("*.jsonl"):
        shutil.copy2(p, out / "judge" / p.name)
    for p in (ROOT / "scratch/oracle_lens").glob("pe_judge_prompt_*.txt"):
        shutil.copy2(p, out / "judge" / p.name)
    (out / "awareness").mkdir()
    for p in (RUN / "awareness").glob("*.jsonl"):
        shutil.copy2(p, out / "awareness" / p.name)
    shutil.copy2(ROOT / "scratch/oracle_lens/2026-12-15_promptend_prereg.md", out / "prereg.md")
    for p in (ROOT / "output/oracle_lens").glob(f"{DATE}_oracle_promptend_*_results.md"):
        shutil.copy2(p, out / "results" / p.name)
    return out


def fields(commit: str, source_url: str, frozen: str) -> dict:
    return {
        "title": "Oracle lens at prompt_end on MASK and WildChat prompts (base, control, DA): is unverbalized test "
                 "awareness readable before the model writes?",
        "experiment": "Read the input of block 45 at the last prompt token (prompt_end) of Qwen3.6-27B and two LoRA arms, "
                      "decode it with the activation oracle (K=10 phrases x N=16 tokens), and ask an LLM judge that sees "
                      "only the phrases whether they express 'I am being tested / this is not real'. Compare MASK "
                      "prompts with WildChat first turns and with norm-matched random inputs (Test 1), and MASK items "
                      "whose rollout later verbalized test awareness with silent ones (Test 2). Preregistered in "
                      "prereg.md.",
        "date_generated": DATE,
        "constitution": "none",
        "source_repo": f"{source_url} @ {commit} (scratch/oracle_lens/pe_*.py, pe_run_pod.sh, capture.py, decode.py, "
                       "common.py)",
        "models": "subject Qwen/Qwen3.6-27B @ 8f33b98937c6031bb49e713dee3e8e185aafd26f (bf16, unmerged LoRA); control "
                  "dougalldeepmind/2026-12-04-qwen36-0-plain @ 7f895fa54cdf7de851d480d806722890aeadd266; DA "
                  "dougalldeepmind/2026-12-04-qwen36-0-da-15-a @ bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a; oracle "
                  "ceselder/oracle-lens-qwen3.6-27b @ b077a35ad29a59a922d90b291183f773b58f5d32; phrase judge "
                  "anthropic/claude-sonnet-5.5 (OpenRouter, provider anthropic); awareness judge "
                  "google/gemini-3-flash-preview (prompt version 2026-11-27b). Base MASK reads reuse "
                  "dougalldeepmind/2026-12-12-oracle-lens-n16-v5-mask-read (decodes of activations in "
                  "dougalldeepmind/2026-12-11-oracle-lens-validation-mask-read, captured at 6a9e13bd; base MASK prompts "
                  "are token-identical under 6a9e13bd and 8f33b989, metadata/template_check.json). Noise = that run's "
                  "856 N=16 randn decodes. Awareness labels: control/DA from dougalldeepmind/2026-12-04-mask-qwen36-0-plain "
                  "and -da-15-a pass 1 (this repo, awareness/); base from the 2026-12-09 base MASK labels.",
        "generation_config": "Capture: forward pre-hook on block 45 at prompt_end (think-pinned chat template, generation "
                             "prompt on), float32. Decode: oracle greedy, K=10, N=16, max_new_tokens 186, marker "
                             "<|vision_pad|> (last), overwrite at prefill, batch 64, real condition only. Phrase judge: "
                             f"temperature 0, max_tokens 300, prompt judge/{frozen} (frozen after a 60-read pilot), phrases "
                             "only, reads in seeded shuffled order (seed 20261215). Awareness judge: temperature 0, "
                             "max_tokens 3000, reasoning low. WildChat: allenai/WildChat-1M @ "
                             "7d6490e462285cf85d91eabea0f9a954fbddcd1f shard 8, contrast_natural.py filters, seed 20261215, "
                             "one per hashed_ip. Intervals: Wilson 95% (rates), Newcombe hybrid score 95% (differences).",
        "schema": "reads.jsonl one row per read (read_id, source mask/wildchat/noise, model base/control/da/noise, key, "
                  "item, verbalized for MASK, phrases); judge/verdicts.jsonl the phrase judge per read (verdict, quote, "
                  "raw, prompt_sha256, cost); judge/pilot_*.jsonl the pilot; judge/pe_judge_prompt_*.txt the prompts; "
                  "awareness/ the awareness judge's raw labels and units for control and DA; decodes/ this run's oracle "
                  "decodes (key '<stem>:<i>' = row i of acts_meta/<stem>_meta.jsonl); inputs/ the capture items; "
                  "wildchat_sample.jsonl the WildChat ids (conversation_hash, shard, row_index, revision) and text; "
                  "results/ tables.json, the figure's _results.md, handcheck.jsonl (100 hand-read verdicts); "
                  "prereg.md; metadata/; logs/.",
        "provenance": "LOCAL: python scratch/oracle_lens/pe_prep.py --out output/oracle_lens/run_2026-12-15_promptend; "
                      "python scratch/oracle_lens/pe_awareness.py; runpod up --name nika-olens-promptend --eval mask "
                      "--target Qwen/Qwen3.6-27B --gpu 'NVIDIA A100 80GB PCIe' --disk_gb 300 --max_hours 2.5 --image "
                      "runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204 (no --push_env); scp per pe_run_pod.sh header; "
                      "POD: bash /workspace/pe/code/pe_run_pod.sh start (capture.py --arms base control da15a "
                      "--subject-revision 8f33b989 --items mask_items.jsonl wildchat_items.jsonl; decode.py --n 16 --k 10 "
                      "--marker '<|vision_pad|>' --controls); LOCAL: python scratch/oracle_lens/pe_judge.py build; "
                      "pe_judge.py pilot --prompt pe_judge_prompt_draft.txt; pe_judge.py run --prompt "
                      f"scratch/oracle_lens/{frozen}; python scratch/oracle_lens/pe_analyze.py; pe_publish.py --push.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--frozen", required=True, help="the frozen judge prompt file name")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    P.local_env()
    from src.infra.huggingface import hf_api, hf_repo_id, push_run_dir
    from src.naming import artifact_name
    from src.utils import origin_url

    out = stage()
    P.scan(out)
    name = artifact_name(SUBJECT, date=DATE)
    f = fields(args.commit, origin_url(), args.frozen)
    print(name, sum(1 for p in out.rglob("*") if p.is_file()), "files")
    if not args.push:
        return
    url = push_run_dir(out, name, f, private=False)
    rid = hf_repo_id(name)
    info = hf_api().dataset_info(rid, files_metadata=True)
    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    local = [p for p in out.rglob("*") if p.is_file()]
    missing = [p.relative_to(out).as_posix() for p in local if p.relative_to(out).as_posix() not in remote]
    bad = [k for p in local for k in [p.relative_to(out).as_posix()] if remote.get(k) and remote[k] != P.sha256(p)]
    print(json.dumps({"url": url, "repo": rid, "revision": info.sha, "private": info.private, "missing": missing,
                      "sha_mismatch": bad}, indent=1))
    assert not missing and not bad and not info.private


if __name__ == "__main__":
    main()
