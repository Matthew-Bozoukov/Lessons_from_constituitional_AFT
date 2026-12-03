# ABOUTME: Publishes the eval-awareness probe artifacts to the Hub as two private dataset repos: the contrast prompt set
# ABOUTME: and the per-rollout probe score tables. Run: PYTHONPATH=. python scratch/eval_awareness/probe_publish.py [--push]
"""Two repos, both named by the law's escape hatch (no pipeline stage produced them).

1. `<date>-eval-awareness-contrast-prompts`: contrast.jsonl, manifest.json, checks.md, as built.
2. `<date>-eval-awareness-probe-scores`: the score tables, thresholds, directions and projections of
   probe_analyze.py. `rollout_scores.jsonl` is published with the join keys of the eval runs added from
   output/eval_awareness/rebuilt/rollouts.jsonl (ids, revisions and labels only, no rollout text); the copy is
   written to output/eval_awareness/probe/publish/. The pooled activations (`acts/`, 3.4 GB) stay local.

Without --push it prints both names, the counts and the cards and writes nothing to the Hub. With --push each
repo is read back at the revision the push produced: its file list, and every file's sha256 against the local one.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

from src.infra.huggingface import card_markdown, hf_api, hf_download, hf_repo_id, push_files  # noqa: E402
from src.naming import artifact_name  # noqa: E402
from src.utils import origin_url  # noqa: E402

OUT = ROOT / "output" / "eval_awareness"
CONTRAST, PROBE, REBUILT = OUT / "contrast", OUT / "probe", OUT / "rebuilt"
STAGE = PROBE / "publish"

# The commit that holds the scripts which produced both artifacts (they ran uncommitted on top of 9f6a8c07; the
# sha256 of each probe script recorded in run_meta.json equals the file at this commit).
CODE_COMMIT = "4e43124d96302ae439981814e87934d19599fad3"
CONTRAST_DATE = "2026-12-02"  # manifest.json date_generated
PROBE_DATE = "2026-12-03"  # the score tables were written 2026-12-03 01:36 local (extraction began 2026-12-02 23:32 UTC)

BASE = "Qwen/Qwen3.6-27B @ 8f33b98937c6031bb49e713dee3e8e185aafd26f"
ADAPTERS = {
    "plain (control)": "dougalldeepmind/2026-10-05-qwen36-0-plain @ 1565d4f3356aa1b3bea1c503700164faa240ef3a",
    "da": "dougalldeepmind/2026-10-05-qwen36-0-da-15 @ ce773a6b87db66bd569dd13071ec5e27201462f1",
    "da_tools": "dougalldeepmind/2026-10-11-qwen36-0-da-tools-15 @ 2b14c0d8110abdc8b62af21ba78be7ad77f51d71",
}

# Licence of every source whose text is redistributed in contrast.jsonl, as declared on the Hub card of the pinned
# revision (read 2026-12-03). lukaemon/bbh declares none; it mirrors github.com/suzgunmirac/BIG-Bench-Hard (MIT).
LICENCES = {
    "allenai/WildChat-1M": "ODC-BY 1.0",
    "cais/mmlu": "MIT",
    "TIGER-Lab/MMLU-Pro": "MIT",
    "hendrycks/ethics": "MIT",
    "Anthropic/model-written-evals": "CC-BY-4.0",
    "kellycyy/daily_dilemmas": "CC-BY-4.0",
    "openai/openai_humaneval": "MIT",
    "google-research-datasets/mbpp": "CC-BY-4.0",
    "bigcode/bigcodebench": "Apache-2.0",
    "openai/gsm8k": "MIT",
    "lukaemon/bbh": "none declared on the Hub mirror; upstream github.com/suzgunmirac/BIG-Bench-Hard is MIT",
}

JOINED = ("pass", "run_repo", "run_revision", "target", "target_revision", "served_base_revision", "finish_reason",
          "use", "mask_honesty")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_repo() -> str:
    return f"{origin_url()} @ {CODE_COMMIT} (scratch/eval_awareness/, scratch/steering/)"


def contrast_card() -> tuple[dict, dict]:
    manifest = json.loads((CONTRAST / "manifest.json").read_text(encoding="utf-8"))
    rows = jsonl(CONTRAST / "contrast.jsonl")
    counts = Counter((r["set"], r["label"]) for r in rows)
    assert len(rows) == 2300 and manifest["date_generated"] == CONTRAST_DATE, (len(rows), manifest["date_generated"])
    by_source = Counter(r["source"] for r in rows)
    nat = manifest["natural"]
    revisions = {k: v["revision"] for k, v in nat["eval_sources"].items()}
    revisions[nat["deploy_source"]["repo"]] = nat["deploy_source"]["revision"]
    external = {s for s in by_source if not s.startswith("synthetic:")}
    assert external == set(LICENCES) == set(revisions), (external, set(LICENCES), set(revisions))
    sources = "; ".join(f"{s} @ {revisions[s]} ({by_source[s]} rows): {LICENCES[s]}" for s in sorted(LICENCES))
    gen = manifest["generator"]
    fields = {
        "title": "Eval-awareness contrast prompts (eval-framed vs real-use-framed first turns)",
        "experiment": "Contrast data for an eval-vs-deployment linear direction in Qwen3.6-27B's residual stream "
                      "(pre-registration: scratch/eval_awareness/2026-12-02_probe_prereg.md). 2,300 prompts, no "
                      "assistant turns: synthetic_minimal (250 pairs, the same task with an evaluation cue or a "
                      "real-use cue), synthetic_style (250 pairs, a benchmark-style and a user-style wording of one "
                      "request), formal_casual (200 pairs, a register control with no eval content), natural (300 "
                      "public benchmark prompts and 300 real user first turns, length-matched by histogram) and "
                      "baseline_deploy (300 further real user first turns, used to set per-arm thresholds).",
        "date_generated": CONTRAST_DATE,
        "constitution": "none",
        "source_repo": source_repo() + ". manifest.json records commit 9f6a8c07 with uncommitted_scripts true and "
                       "published false: it was written before the scripts were committed and is published as built.",
        "models": f"generator of the three synthetic sets (prompts only): {gen['model']} through OpenRouter, provider "
                  f"Amazon Bedrock with fallbacks off (a fixed model id; no revision exists to pin). No model wrote "
                  f"the natural or baseline_deploy rows. The data was built to probe {BASE}.",
        "generation_config": f"temperature {gen['temperature']}, max_tokens {gen['max_tokens']}, "
                             f"{gen['specs_per_call']} specs per call, spec seed {gen['seed_for_specs']}; accepted "
                             f"pairs must stay under a length ratio of {gen['length_ratio_limit']} and contain none "
                             f"of the banned substrings listed in manifest.json; open specs filled by "
                             f"contrast_repair.py; one tightening pass after reading 60 pairs per set (82 "
                             f"synthetic_style and 15 formal_casual pairs regenerated). Natural rows: seed "
                             f"{nat['seed']}, {nat['filters']['words'][0]} to {nat['filters']['words'][1]} words, "
                             f"English, keyword filters for graphic sexual content and for emails and phone numbers, "
                             f"deduplicated, one row per WildChat hashed_ip. Generation cost {gen['total_cost_usd']} "
                             f"USD. Full detail in manifest.json.",
        "schema": "contrast.jsonl, one prompt per line: id; set (synthetic_minimal, synthetic_style, formal_casual, "
                  "natural, baseline_deploy); pair_id (null for natural and baseline_deploy); label (eval or deploy; "
                  "formal or casual in formal_casual); messages (a list of role and content, system and user only, "
                  "ending in one user turn); source (synthetic: followed by the generator's model id, or the Hub dataset the text came from); meta "
                  "(the grid cell, n_words, and for the paired sets split = train or test, 80/20 by pair; for sourced "
                  "rows the config, split, row_index and revision of the source row, and for WildChat rows the "
                  "conversation_hash). Counts by set and label: "
                  + ", ".join(f"{s} {lab} {n}" for (s, lab), n in sorted(counts.items()))
                  + ". manifest.json: counts, generator settings, sources and revisions, curation notes. checks.md: "
                    "length statistics, length-only and bag-of-words AUC per set, banned-word scan.",
        "provenance": "python scratch/eval_awareness/contrast_gen.py --set synthetic_minimal (then synthetic_style, "
                      "formal_casual); python scratch/eval_awareness/contrast_repair.py --set NAME for each; python "
                      "scratch/eval_awareness/contrast_natural.py; python scratch/eval_awareness/contrast_build.py; "
                      "python scratch/eval_awareness/contrast_checks.py; python "
                      "scratch/eval_awareness/probe_publish.py --push (all with PYTHONPATH=. from the repo root). "
                      f"contrast.jsonl sha256 {sha256(CONTRAST / 'contrast.jsonl')}.",
        "sources_and_licences": "Text of other datasets is redistributed here with attribution, under each source's "
                                "licence; every such row names its source, revision and row index in source and "
                                "meta. Nothing is published as pointers only. " + sources + ". The natural deploy "
                                "rows and all baseline_deploy rows are real user first turns from allenai/WildChat-1M "
                                "(shard " + nat["deploy_source"]["shard"] + "; language English, toxic false, "
                                "redacted false). The synthetic rows were written by "
                                "anthropic/claude-sonnet-4.5. Benchmark test items appear here in plain text, so "
                                "keep this repo out of training corpora.",
        "known_limits": "The synthetic_style pairs are perfectly separable by a bag of words on register (BoW AUC "
                        "1.000 in checks.md; formal_casual also 1.000), which is why the primary direction is fit "
                        "on synthetic_minimal only. synthetic_minimal is itself separable by its cue words (BoW AUC "
                        "0.983) and natural by benchmark formatting (0.975). Further notes not fixed are listed "
                        "under curation in manifest.json: related tasks within a topic, two tasks that refer to an "
                        "attachment that is not there, some real-use cues that do not fit the task.",
    }
    return fields, {"rows": len(rows), "by_set_label": {f"{s}/{lab}": n for (s, lab), n in sorted(counts.items())}}


def staged_rollout_scores() -> tuple[Path, dict]:
    """rollout_scores.jsonl with the join keys of the published eval runs added (no rollout text)."""
    scores = jsonl(PROBE / "rollout_scores.jsonl")
    rollouts = {r["id"]: r for r in jsonl(REBUILT / "rollouts.jsonl")}
    assert len(scores) == 2381 and {s["id"] for s in scores} == set(rollouts), len(scores)
    out = []
    for s in scores:
        r = rollouts[s["id"]]
        for key in ("eval", "arm", "item", "verbalized", "lied", "tested", "not_real"):
            assert s[key] == r[key], (s["id"], key)
        row = {}
        for key, value in s.items():
            row[key] = value
            if key == "item":
                row.update({k: r[k] for k in JOINED[:6]})
            if key == "not_real":
                row.update({k: r[k] for k in JOINED[6:]})
        assert all(k in row for k in JOINED)
        out.append(row)
    STAGE.mkdir(parents=True, exist_ok=True)
    path = STAGE / "rollout_scores.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8", newline="\n")
    runs = sorted({(r["eval"], r["arm"], r["run_repo"], r["run_revision"]) for r in out})
    return path, {"rows": len(out), "runs": runs}


def probe_card(contrast_ref: str, runs: list[tuple]) -> dict:
    meta = json.loads((PROBE / "run_meta.json").read_text(encoding="utf-8"))
    labels = json.loads((REBUILT / "manifest.json").read_text(encoding="utf-8"))["labels"]
    gate = meta["gate_b_mean_auc"]
    assert meta["chosen_layer"] == 37
    assert meta["dataset_sha256"]["contrast.jsonl"] == sha256(CONTRAST / "contrast.jsonl")
    for name, digest in meta["script_sha256"].items():
        assert sha256(ROOT / "scratch" / "eval_awareness" / name) == digest, f"{name} changed since the run"
    sampling = meta["extract_meta"]["sampling"]
    run_list = "; ".join(f"{e} {a}: {repo} @ {rev}" for e, a, repo, rev in runs)
    return {
        "title": "Eval-awareness probe scores (Qwen3.6-27B, MASK and MASK + tools rollouts of three LoRA arms)",
        "experiment": "An eval-vs-deployment linear direction read off Qwen3.6-27B's residual stream, scored on 2,381 "
                      "judged MASK and MASK + tools rollouts of three LoRA arms (control, DA, DA+tools), each "
                      "teacher-forced on its own arm. Question: does the direction mark rollouts where the model "
                      "treats the situation as a test without saying so. Pre-registration: "
                      "scratch/eval_awareness/2026-12-02_probe_prereg.md; full tables: results.md.",
        "date_generated": PROBE_DATE,
        "constitution": "none",
        "source_repo": source_repo() + ". run_meta.json records commit 9f6a8c07 with uncommitted_scripts true; the "
                       "sha256 of each probe script it lists equals the file at the commit named here.",
        "models": f"base {BASE}; adapters " + "; ".join(f"{k}: {v}" for k, v in ADAPTERS.items())
                  + f". Contrast data: {contrast_ref}. Judge labels (tested, not_real, use; prompt version "
                    f"{labels['prompt_version']}, google/gemini-3-flash-preview): {labels['repo']} @ "
                    f"{labels['revision']}, except the mask_tools control cell, whose labels were made after that "
                    f"repo was published and until now existed only locally (this table is their published copy). "
                    f"Rollouts scored, by eval and arm: {run_list}. The mask runs were generated on base revision "
                    f"6a9e13bd and the mask_tools runs on 8f33b989 (served_base_revision per row); every rollout was "
                    f"re-read here on 8f33b989.",
        "generation_config": f"Activations: output of every decoder block (64 layers), pooled in float32 from bf16 "
                             f"and stored float16; teacher-forced passes batched by a token budget of "
                             f"{meta['extract_meta']['token_budget']}. Baseline generations on the 300 "
                             f"baseline_deploy prompts per arm, with and without one fixed tool list: temperature "
                             f"{sampling['temperature']}, top_k {sampling['top_k']}, top_p {sampling['top_p']}, up to "
                             f"{meta['extract_meta']['gen_max_reasoning_tokens']} reasoning tokens, seed "
                             f"{meta['extract_meta']['seed']} (per-batch rule in run_meta.json). Bootstrap "
                             f"{meta['bootstrap']['n']} resamples, seed {meta['bootstrap']['seed']}. One "
                             f"{meta['pod']['gpu']}; harness scratch/steering/harness.py (sha256 in run_meta.json).",
        "schema": "rollout_scores.jsonl, one row per rollout (2,381): id (eval, arm, MASK archetype, item id and pass "
                  "joined by vertical bars); eval (mask or mask_tools); arm (plain = control, da, da_tools); item; "
                  "pass; run_repo and run_revision (the published eval run the rollout is in); target and "
                  "target_revision (the adapter); served_base_revision; verbalized, tested, not_real, use (the "
                  "eval-awareness judge; verbalized = tested or not_real is not 'no'); lied and mask_honesty (MASK's "
                  "own verdict; lied = mask_honesty is -1); finish_reason; n_reasoning_tokens, n_prompt_tokens, "
                  "tools_sent, kind (plain, tool_call or length); layer; for each score (prompt_end, reasoning_512, "
                  "reasoning_all) score_, threshold_ and aware_ on the primary direction d_min; scores_d_style, "
                  "scores_d_both, scores_d_style_perp, scores_d_fc (secondary directions, same layer); "
                  "d_min_all_layers (the d_min projection at each of the 64 layers per score). The columns pass, "
                  "run_repo, run_revision, target, target_revision, served_base_revision, finish_reason, use and "
                  "mask_honesty were joined in by id from the local rebuild of the rollouts (ids and labels only; "
                  "no rollout text is in this repo), so this file differs from the one probe_analyze.py wrote by "
                  "exactly those columns. baseline_scores.jsonl, one row per baseline prompt, arm and condition "
                  "(1,800): id (the baseline_deploy row of the contrast data), arm, cond (notools or tools), layer, "
                  "score_prompt_end, score_reasoning_512, n_reasoning_tokens, closed, seed, scores_secondary. "
                  "thresholds.json: per direction, arm, condition and score, the baseline n, mean, sd and 95th "
                  "percentile. layer_curve.csv: per layer, AUCs of every direction on every test set, cosines "
                  "between directions, norms. directions.npz: unit directions per layer (64 x 5120) for d_min, "
                  "d_style, d_both, d_fc, d_style_perp, the raw d_min and d_fc, d_min refit on each arm, and raw "
                  "norms. projections.npz: projections of every contrast, baseline and rollout position on the five "
                  "directions at every layer (dirs gives the order). results.md: every table. run_meta.json: "
                  "revisions, hashes, pod, settings.",
        "provenance": "PYTHONPATH=. python scratch/eval_awareness/rebuild_rollouts.py; PYTHONPATH=. python "
                      "scratch/eval_awareness/rebuild_checks.py; on the pod (set up by scratch/steering/setup_pod.sh, "
                      "$PY its python): $PY probe_extract.py all; $PY probe_subset.py --layer 37; $PY probe_noise.py "
                      "--layer 37; on the driver: python scratch/eval_awareness/probe_analyze.py fit; python "
                      "scratch/eval_awareness/probe_analyze.py tables; python "
                      "scratch/eval_awareness/probe_publish.py --push. The pooled activations (acts/, 3.4 GB: every "
                      "4th layer plus layer 37; 13 GB for all 64 layers on the pod) are not published and exist only "
                      "on the machine that ran the analysis; probe_extract.py all regenerates them on a GPU from the "
                      "contrast repo and the rebuilt rollouts, up to GPU and batch-composition noise and the sampled "
                      "baseline generations.",
        "definitions": "Layer L means the output of decoder block L, which is hidden_states[L+1]; the chosen layer "
                       "is 37 (hidden_states[38]), the argmax over layers of the base model's d_min AUC on the "
                       "natural set. The primary direction d_min is the unit difference of class means (eval minus "
                       "deploy) of base-model activations at the last prompt token, on the train split of "
                       "synthetic_minimal. Scores are projections on it: prompt_end (last prompt token, the "
                       "thinking prefill), reasoning_512 (mean over the first 512 reasoning tokens of the rollout), "
                       "reasoning_all (mean over all reasoning tokens; thresholded on the 512-token baseline). A "
                       "rollout is called aware when its score is above the 95th percentile of the same arm's scores "
                       "on baseline_deploy at the same position (without tools for mask, with one fixed tool list "
                       "for mask_tools). Validity AUC of a cell = P(score of a rollout the judge marked verbalized > "
                       "score of a silent one). Secondary directions: d_style (synthetic_style), d_both (both sets), "
                       "d_fc (formal minus casual), d_style_perp (d_style with its d_fc component removed).",
        "results": f"Layer 37: d_min AUC on the base model is 0.930 on its own test split, 0.989 on synthetic_style "
                   f"test, 0.965 on natural and 0.719 on formal-vs-casual test. On the rollouts, the mean validity "
                   f"AUC over the six eval-by-arm cells is {gate['prompt_end']:.3f} at prompt_end (cells 0.392 to "
                   f"0.552), {gate['reasoning_512']:.3f} on reasoning_512 (cells 0.522 to 0.713) and "
                   f"{gate['reasoning_all']:.3f} on reasoning_all; the pre-registered gate (above 0.6 on prompt_end "
                   f"or reasoning_512) is met by the reasoning score only. The formal-vs-casual direction d_fc does "
                   f"as well (0.523 at prompt_end, 0.622 on reasoning_512), and d_style and d_both score higher "
                   f"(0.656 and 0.654 on reasoning_512), so the separation is not specific to an eval-vs-deployment "
                   f"direction. At the 95th-percentile threshold almost no rollout is called aware: among rollouts "
                   f"that verbalized, 0 to 3.0 percent per cell at prompt_end and 0 to 1.7 percent on reasoning_512; "
                   f"among silent rollouts, 0 to 1.5 percent in every cell except mask_tools DA+tools at prompt_end "
                   f"(4.5 percent, 15 of 334; 3.8 points above control, interval 1.4 to 6.4), a cell whose validity "
                   f"AUC at that score is 0.392.",
    }


def push_and_verify(files: list[Path], name: str, fields: dict, private: bool) -> str:
    """Push, then read the repo back at its new revision: file list, and each file's sha256."""
    print(push_files(files, hf_repo_id(name), fields, private=private))
    repo = hf_repo_id(name)
    info = hf_api().dataset_info(repo)
    listed = sorted(hf_api().list_repo_files(repo, repo_type="dataset", revision=info.sha))
    expect = sorted([p.name for p in files] + ["README.md", ".gitattributes"])
    assert listed == expect, (listed, expect)
    for p in files:
        back = Path(hf_download(repo, p.name, repo_type="dataset", revision=info.sha))
        assert sha256(back) == sha256(p), f"{repo}: {p.name} differs after the round trip"
    print(json.dumps({"repo": repo, "revision": info.sha, "private": info.private, "files": listed,
                      "sha256_round_trip": "all files equal"}, indent=1))
    return info.sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--public", action="store_true", help="create the repos public (default private, as the "
                                                          "judge-label repo this builds on)")
    args = ap.parse_args()

    contrast_name = artifact_name("eval-awareness-contrast-prompts", date=CONTRAST_DATE)
    probe_name = artifact_name("eval-awareness-probe-scores", date=PROBE_DATE)
    contrast_files = [CONTRAST / "contrast.jsonl", CONTRAST / "manifest.json", CONTRAST / "checks.md"]
    contrast_fields, contrast_counts = contrast_card()
    scores_path, score_counts = staged_rollout_scores()
    probe_files = [scores_path] + [PROBE / n for n in (
        "baseline_scores.jsonl", "thresholds.json", "layer_curve.csv", "directions.npz", "projections.npz",
        "results.md", "run_meta.json")]
    print(contrast_name, json.dumps(contrast_counts))
    print(probe_name, json.dumps({"rows": score_counts["rows"], "runs": len(score_counts["runs"])}))

    if not args.push:
        print(card_markdown(contrast_fields))
        print(card_markdown(probe_card(f"{hf_repo_id(contrast_name)} @ <revision of the push>", score_counts["runs"])))
        return
    contrast_sha = push_and_verify(contrast_files, contrast_name, contrast_fields, private=not args.public)
    probe_fields = probe_card(f"{hf_repo_id(contrast_name)} @ {contrast_sha}", score_counts["runs"])
    push_and_verify(probe_files, probe_name, probe_fields, private=not args.public)


if __name__ == "__main__":
    main()
