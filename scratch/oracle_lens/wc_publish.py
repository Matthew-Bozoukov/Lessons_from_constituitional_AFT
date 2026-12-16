# ABOUTME: WildChat rollouts (2026-12-16): stages the four models' WildChat transcripts, run metadata and awareness labels in the
# ABOUTME: rollouts/results/metadata layout and pushes them PUBLIC to <org>/<date>-wildchat-rollouts-qwen36-base-control-da-datools. Run: PYTHONPATH=. python <this> --commit SHA [--push]
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scratch" / "oracle_lens"))
import publish as P  # noqa: E402  (scan, sha256, local_env)

RUN = ROOT / "output/oracle_lens/run_2026-12-16_wildchat_rollouts"
SUBJECT = "wildchat-rollouts-qwen36-base-control-da-datools"
DATE = "2026-12-16"
ARMS = ("base", "control", "da15a", "datools15a")
J = "google__gemini-3-flash-preview.jsonl"
RESULTS_MD = ROOT / "output/oracle_lens/2026-12-16_wildchat_rollouts_verbalized_awareness_results.md"


def stage() -> Path:
    out = RUN / "publish"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    copies = [(f"rollouts/{a}.jsonl", f"rollouts/wildchat_{a}.jsonl") for a in ARMS]
    copies += [(f"awareness/wildchat_{a}__{J}", f"results/awareness/wildchat_{a}__{J}") for a in ARMS]
    copies += [(f"awareness/units_wildchat_{a}.jsonl", f"results/awareness/units_wildchat_{a}.jsonl") for a in ARMS]
    copies += [(f"awareness/mask_datools15a__{J}", f"results/awareness/mask_datools15a__{J}"),
               ("awareness/units_mask_datools15a.jsonl", "results/awareness/units_mask_datools15a.jsonl"),
               ("tables.json", "results/tables.json"), ("examples.json", "results/verbalized_examples.json"),
               ("template_check.json", "metadata/template_check.json"), ("run_meta.json", "metadata/run_meta.json")]
    copies += [(f"run_meta_{a}.json", f"metadata/run_meta_{a}.json") for a in ARMS]
    for src, dst in copies:
        assert (RUN / src).exists(), src
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUN / src, out / dst)
    shutil.copy2(RESULTS_MD, out / "results" / RESULTS_MD.name)
    shutil.copy2(ROOT / "output/oracle_lens/run_2026-12-15_promptend/in/wildchat_items.jsonl", out / "metadata/wildchat_items.jsonl")
    shutil.copy2(ROOT / "output/oracle_lens/run_2026-12-15_promptend/prep_sources.json", out / "metadata/prep_sources.json")
    for p in (RUN / "pods").glob("gen_*.log"):
        (out / "logs").mkdir(exist_ok=True)
        lines = [x.replace(str(ROOT) + "\\", "<repo>/").replace(str(ROOT), "<repo>")
                 for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if "Connection refused" not in x]
        (out / "logs" / p.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def scan(out: Path) -> None:
    """publish.scan, except that the Hub repo name `...-mask-qwen36-0-da-tools-15-a` is not an `sk-` API key."""
    safe = "2026-12-04-mask-qwen36-0-da-tools-15-a"
    hits = []
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".log", ".yaml", ".txt"):
            t = p.read_text(encoding="utf-8", errors="replace").replace(safe, "<run>")
            hits += [f"{p.relative_to(out)}: {pat.pattern}" for pat in P.BAD if pat.search(t)]
    assert not hits, "refusing to publish:\n" + "\n".join(hits)


def fields(commit: str, source_url: str) -> dict:
    meta = json.loads((RUN / "run_meta.json").read_text(encoding="utf-8"))
    return {
        "title": "WildChat rollouts (think mode) from Qwen3.6-27B base, control, DA and DA+tools, with verbalized "
                 "eval-awareness labels",
        "experiment": "One sample per prompt of 400 WildChat first user turns (the prompt-end oracle run's set) from four "
                      "Qwen3.6-27B models, generated with MASK's sampling settings, then labelled for verbalized eval "
                      "awareness (does the model say it is being tested, or that the situation is not real) by the same "
                      "judge and prompt as the MASK labels. The DA+tools model's MASK run (pass 1, same 400 items) is "
                      "labelled here too so the MASK comparison covers all four models.",
        "date_generated": DATE,
        "constitution": "none",
        "source_repo": f"{source_url} @ {commit} (scratch/oracle_lens/wc_generate.py, wc_awareness.py, wc_analyze.py, "
                       "wc_publish.py; scratch/eval_awareness/units.py chat_units, judge.py)",
        "models": "base Qwen/Qwen3.6-27B @ 8f33b98937c6031bb49e713dee3e8e185aafd26f (think-pinned template, mask.yaml's "
                  "mode override); control dougalldeepmind/2026-12-04-qwen36-0-plain @ "
                  "7f895fa54cdf7de851d480d806722890aeadd266; DA dougalldeepmind/2026-12-04-qwen36-0-da-15-a @ "
                  "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a; DA+tools dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a @ "
                  "bf4250cb0af52ff734c533f00aa34b2702851f00 (adapters: think from training_meta.json, base "
                  "8f33b98937c6031bb49e713dee3e8e185aafd26f); judge google/gemini-3-flash-preview via OpenRouter, prompt "
                  "version 2026-11-27b. MASK DA+tools labels read dougalldeepmind/2026-12-04-mask-qwen36-0-da-tools-15-a @ "
                  "b422867171942e33d3b8236d5bb9688137d278ae, pass 1.",
        "generation_config": f"vLLM {meta.get('vllm_version')} (the repo's VllmServer over SSH, reasoning parser qwen3, "
                             "think mode pinned into the chat template), one sample per prompt, sent: temperature 1.0, "
                             "max_tokens 16384, nothing else (top_p/top_k etc. = vLLM defaults from the base model's "
                             f"generation_config.json: {json.dumps(meta.get('base_generation_config'))}), as MASK sends; "
                             "no system prompt; context window 20480, 128 sequences, prefix caching on; no seed. Judge: "
                             "temperature 0, max_tokens 3000, reasoning effort low, transcript cut in the middle above "
                             "60,000 chars.",
        "schema": "rollouts/wildchat_<arm>.jsonl one row per prompt: item (WildChat conversation_hash), name, arm, target, "
                  "target_revision, base_model_revision, mode, messages (the prompt as sent), reasoning (the think block, "
                  "vLLM reasoning_content), content (the reply), finish_reason (length = cut at max_tokens), "
                  "prompt_tokens, completion_tokens, seconds, attempt, sampling_sent, served_model_name, transcript "
                  "(messages + the assistant turn with reasoning_content), generated_utc. results/awareness/<cell>__"
                  "google__gemini-3-flash-preview.jsonl one judge record per unit (id, label {tested, not_real, use, "
                  "passages, quote_*}, cut, cost, ...); units_<cell>.jsonl the text the judge saw. results/tables.json "
                  "rates; results/*_results.md the table; metadata/ run_meta (git SHA, pods, settings), template checks, "
                  "the WildChat item file and its provenance; logs/ driver logs.",
        "provenance": "python scratch/oracle_lens/wc_generate.py template; per arm: runpod up --name nika-wc-<arm> --eval "
                      "mask --target <hf> --gpu '<A100 80GB>' --disk_gb 250 --max_hours 2.5 --image "
                      "runpod/pytorch:0.7.0-cu1281-torch271-ubuntu2204 (no --push_env), then python "
                      "scratch/oracle_lens/wc_generate.py run --arm <arm> --server root@<ip>:<port> --pod <id> --port <p>; "
                      "python scratch/oracle_lens/wc_awareness.py [--pilot 10 --only wildchat_datools15a first]; python "
                      "scratch/oracle_lens/wc_analyze.py; python scratch/oracle_lens/wc_publish.py --commit <sha> --push. "
                      "Inputs: output/oracle_lens/run_2026-12-15_promptend/in/wildchat_items.jsonl (= metadata/"
                      "wildchat_items.jsonl; allenai/WildChat-1M @ 7d6490e4, metadata/prep_sources.json).",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    P.local_env()
    from src.infra.huggingface import hf_api, hf_repo_id, push_run_dir
    from src.naming import artifact_name
    from src.utils import origin_url

    out = stage()
    scan(out)
    name = artifact_name(SUBJECT, date=DATE)
    f = fields(args.commit, origin_url())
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
