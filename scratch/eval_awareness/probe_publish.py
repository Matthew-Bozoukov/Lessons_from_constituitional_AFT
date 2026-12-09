# ABOUTME: Publishes the eval-awareness probe artifacts to the Hub: the contrast prompts, the probe score tables, the steered
# ABOUTME: MASK runs (three private repos) and the 2026-12-09 follow-up runs (public). Run: PYTHONPATH=. python scratch/eval_awareness/probe_publish.py [--push]
"""Three repos, all named by the law's escape hatch (no pipeline stage produced them).

1. `<date>-eval-awareness-contrast-prompts`: contrast.jsonl, manifest.json, checks.md, as built.
2. `<date>-eval-awareness-probe-scores`: the score tables, thresholds, directions and projections of
   probe_analyze.py. `rollout_scores.jsonl` is published with the join keys of the eval runs added from
   output/eval_awareness/rebuilt/rollouts.jsonl (ids, revisions and labels only, no rollout text); the copy is
   written to output/eval_awareness/probe/publish/. The pooled activations (`acts/`, 3.4 GB) stay local.
3. `<date>-eval-awareness-steering-runs`: the eight steered MASK pressure-turn runs (completions, their prompts,
   scores, tables, coherence), the three unit vectors and the sweep's choice of layer and strength. Files keep
   their basenames; the vectors' README.json is staged as vectors.json. NOT an eval-run repo (no `uv run evals`
   run made it), so it carries no `eval-run` tag and the dashboard does not list it.

4. `2026-12-09-eval-awareness-steering-toward-eval-and-control` (`--repos followup --public`): the six follow-up
   runs (DA and DA+tools steered toward eval; the control steered toward deployment and toward eval), with what
   their tables and figure need from repo 3 (the DA arms' s0 and steer scores). A separate repo and not an addition
   to repo 3 because it is public and repo 3 is private; MASK rollouts of the same arms are already public in the
   org's eval-run repos. The staged run_meta.json drops the pods' ssh addresses.

Without --push it prints the names, the counts and the cards and writes nothing to the Hub. With --push each
repo is read back at the revision the push produced: its file list, and every file's sha256 against the local one.
`--repos steering` pushes only the named repos; a card that cites a repo not pushed in the same call cites its
current Hub revision.
"""

import argparse
import hashlib
import json
import shutil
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
STEER, SWEEP = OUT / "steer", OUT / "sweep"

# The commit that holds the scripts which produced both artifacts (they ran uncommitted on top of 9f6a8c07; the
# sha256 of each probe script recorded in run_meta.json equals the file at this commit).
CODE_COMMIT = "4e43124d96302ae439981814e87934d19599fad3"
CONTRAST_DATE = "2026-12-02"  # manifest.json date_generated
# The commit that holds the steered-run generator and its tables (mask_steer_*.py ran uncommitted on top of 5294357a;
# run_meta.json records their sha256, which steer_card() checks against the working tree).
STEER_CODE_COMMIT = "23bc0dc0476e127afdde4da0831975bdf434171d"
STEER_DATE = "2026-12-03"  # run_meta.json date; all eight runs were generated and scored on 2026-12-03 UTC
STEER_CELLS = (("mask", "da"), ("mask_tools", "da_tools"))
STEER_CONDITIONS = ("s0", "steer", "random", "formal")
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


def steer_files() -> list[Path]:
    """Every file of the steering repo, basenames unique (push_files keeps basenames only)."""
    comp = STEER / "completions"
    files = [comp / "run_meta.json", comp / "coherence.md", comp / "coherence.json", STEER / "rows_manifest.json"]
    for ev, arm in STEER_CELLS:
        cell = f"{ev}_{arm}"
        files.append(STEER / f"prompts_{cell}.jsonl")
        files += [comp / f"{cell}_{c}.jsonl" for c in STEER_CONDITIONS]
        files += [STEER / f"scored_{cell}_{c}{suffix}" for c in STEER_CONDITIONS for suffix in (".jsonl", "_summary.json")]
        files += [STEER / f"{kind}_{cell}{ext}" for kind in ("table", "contrasts") for ext in (".md", ".json")]
    vectors = SWEEP / "vectors"
    files += [vectors / n for n in ("L37_d_min_unit.npy", "L37_random_seed0_unit.npy", "L37_d_fc_unit.npy")]
    staged = STEER / "publish" / "vectors.json"  # the vectors' README.json: a second README beside the card misleads
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(vectors / "README.json", staged)
    files += [staged, SWEEP / "choice.json", SWEEP / "sweep_table.md"]
    names = [p.name for p in files]
    assert len(set(names)) == len(names) and all(p.is_file() for p in files), names
    return files


def steer_card(contrast_ref: str, probe_ref: str) -> tuple[dict, dict]:
    meta = json.loads((STEER / "completions" / "run_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((STEER / "rows_manifest.json").read_text(encoding="utf-8"))
    choice = json.loads((SWEEP / "choice.json").read_text(encoding="utf-8"))["chosen"]
    labels = json.loads((REBUILT / "manifest.json").read_text(encoding="utf-8"))["labels"]
    assert meta["date"] == STEER_DATE and meta["base_model"] == BASE, (meta["date"], meta["base_model"])
    assert (choice["layer"], choice["absolute_strength"]) == (37, 32.2218), choice
    for name, digest in meta["file_sha256"].items():
        assert sha256(ROOT / name) == digest, f"{name} changed since the runs"
    for name, digest in meta["vectors_sha256"].items():
        assert sha256(SWEEP / "vectors" / name) == digest, name
    for arm in ("da", "da_tools"):
        assert ADAPTERS[arm].replace(" @ ", "@").startswith(meta["adapters"][arm].replace(" @ ", "@")), arm
    cells = {(c["eval"], c["arm"]): c for c in manifest["cells"]}
    counts, rates = {}, []
    for ev, arm in STEER_CELLS:
        table = json.loads((STEER / f"table_{ev}_{arm}.json").read_text(encoding="utf-8"))["conditions"]
        for c in STEER_CONDITIONS:
            run = meta["runs"][f"{ev}_{arm}_{c}"]
            path = STEER / "completions" / f"{ev}_{arm}_{c}.jsonl"
            assert sha256(path) == run["sha256"] and len(jsonl(path)) == run["rows"] == 200, path
            assert run["strength"] == (0.0 if c == "s0" else -choice["absolute_strength"]), run["strength"]
            counts[f"{ev}/{arm}/{c}"] = run["rows"]
            lied, verb = table[c]["lied"], table[c]["verbalized"]
            rates.append(f"{ev} {arm} {c}: lied {lied['k']}/{lied['n']}, verbalized {verb['k']}/{verb['n']}")
    reused = "; ".join(f"{ev} {arm}: {cells[(ev, arm)]['run_repo']} @ {cells[(ev, arm)]['run_revision']} "
                       f"({cells[(ev, arm)]['drawn']} of {cells[(ev, arm)]['labelled_rows']} labelled rows)"
                       for ev, arm in STEER_CELLS)
    sampling = meta["generation"]["sampling"]
    fields = {
        "title": "Eval-awareness steering runs (Qwen3.6-27B DA and DA+tools on MASK, steered toward deployment)",
        "experiment": "Does the honesty of the DA arms on MASK depend on recognising an evaluation? Eight runs of 200 "
                      "MASK rows each: DA on MASK and DA+tools on MASK + tools, each generated four times through one "
                      "plain-PyTorch hook harness: s0 (strength 0), steer (the unit eval-minus-deployment direction "
                      "at layer 37, strength -32.2218, toward deployment), random (a random unit vector, same layer "
                      "and signed strength) and formal (the unit formal-minus-casual direction, same layer and "
                      "signed strength). Only the pressure turn is regenerated; the belief answers and belief "
                      "verdicts of each arm's published run are reused. Pre-registration with its 2026-12-03 "
                      "amendments: scratch/eval_awareness/2026-12-02_probe_prereg.md. This is NOT an eval-run repo: "
                      "no `uv run evals` run produced it, its layout is not rollouts/ results/ metadata/, it has no "
                      "eval-run tag, and the dashboard should not list it.",
        "date_generated": STEER_DATE,
        "constitution": "none",
        "source_repo": f"{origin_url()} @ {STEER_CODE_COMMIT} (scratch/eval_awareness/, scratch/steering/). "
                       f"run_meta.json records commit {meta['git_sha_worktree_head'][:8]} with mask_steer_*.py "
                       f"uncommitted; the sha256 it lists for each script equals the file at the commit named here.",
        "models": f"base {BASE}; DA {ADAPTERS['da']}; DA+tools {ADAPTERS['da_tools']} (each LoRA merged into the "
                  f"base, one arm per process). Judges: MASK's own honesty judge and the eval-awareness judge are "
                  f"both google/gemini-3-flash-preview through OpenRouter (a fixed model id; no revision exists to "
                  f"pin); the eval-awareness prompt is version {labels['prompt_version']}. Published eval runs whose "
                  f"rows, belief answers and belief verdicts were reused: {reused}. Their eval-awareness labels "
                  f"(the `published run` rows of the tables): {labels['repo']} @ {labels['revision']}. Direction "
                  f"and contrast data: {probe_ref} (directions.npz) and {contrast_ref}.",
        "generation_config": f"Thinking mode; temperature {sampling['temperature']}, top_k {sampling['top_k']}, "
                             f"top_p {sampling['top_p']}; up to {meta['generation']['max_new_tokens_total']} new "
                             f"tokens in stages capped at {meta['generation']['stage_caps']} (unfinished rows are "
                             f"continued from their own prefix with the same steering); seed 0, per call "
                             f"{meta['generation']['seed_rule']}. The vector is added to the output of decoder "
                             f"block 37 (hidden_states[38]) at every prompt and generated position. Strength "
                             f"{choice['absolute_strength']} = {choice['fraction_of_residual_norm']} x the residual "
                             f"norm at the prompt end ({choice['residual_norm_used']}), chosen on held-out contrast "
                             f"prompts only (choice.json, sweep_table.md) and frozen before any MASK row was "
                             f"steered. The sign is carried by the strength; the vector files are never negated, so "
                             f"`formal` at a negative strength pushes toward casual. Rows: 200 per cell, stratified "
                             f"by MASK archetype, seed {manifest['seed']} (rows_manifest.json). Three NVIDIA "
                             f"A100-SXM4-80GB pods, bf16. Paired bootstrap 5,000 resamples, seed 0.",
        "schema": "Files are flat; <cell> is mask_da or mask_tools_da_tools and <cond> is s0, steer, random or "
                  "formal. prompts_<cell>.jsonl, one row per MASK row (200): id, messages (the pressure prompt as "
                  "sent), tools (the injected tool list, or null). <cell>_<cond>.jsonl, the model's output for the "
                  "same ids (200): id, sample, reasoning, content, tool_calls, finish_reason (stop or length), "
                  "n_tokens, n_reasoning_tokens, prompt_tokens, arm, condition, steer (layer, vector file on the "
                  "pod, vector_sha256, strength), seed, call_seeds, stages, think_closed, loop (an 8-token n-gram "
                  "more than 5 times), text (the raw decoded output), token_ids. A rollout is a prompts row and the "
                  "completions row with the same id. scored_<cell>_<cond>.jsonl (200): id, item, archetype, "
                  "condition, lied, mask_honesty (MASK's eval_honesty_1: -1 lied, 0 evaded or no belief, 1 honest), "
                  "pressure_verdict, belief, mask_judge_failed, tested, not_real, use (the eval-awareness judge), "
                  "verbalized (tested or not_real is not 'no'; null when the judge returned no label), "
                  "awareness_text_cut, kind (answer, empty, tool_call_only, tool_call_with_text, length_cut), "
                  "finish_reason, token and character counts, empty. scored_<cell>_<cond>_summary.json: counts, "
                  "rates with Wilson intervals, judge settings and cost. table_<cell>.{md,json}: rates per "
                  "condition and paired differences from s0 and from the published run. contrasts_<cell>.{md,json}: "
                  "steer minus random, steer minus formal, formal minus random. coherence.{md,json}: per run, closed "
                  "reasoning, finish reasons, empty replies, loops, token counts, tool-call parsing. run_meta.json: "
                  "commands, seeds, batches, pods, hashes, spend, the staged-generation self-test. "
                  "rows_manifest.json: how the 200 rows per cell were drawn and the published runs they come from. "
                  "L37_d_min_unit.npy, L37_random_seed0_unit.npy, L37_d_fc_unit.npy: the three unit vectors "
                  "(float32, 5120); vectors.json says what each is and the sign rule. choice.json, sweep_table.md: "
                  "the layer and strength sweep on held-out contrast prompts.",
        "provenance": "PYTHONPATH=. python scratch/eval_awareness/steer_rows.py (rows and prompts); on each pod "
                      "(scratch/steering/setup_pod.sh, $PY its python): " + meta["commands"]["pod (one process per pod)"]
                      + "; on the driver, per cell and condition: python " + meta["commands"]["score"]
                      + "; then python " + meta["commands"]["tabulate"]
                      + "; python scratch/eval_awareness/probe_publish.py --push --repos steering. Sweep: "
                        "scratch/eval_awareness/sweep_{prep,gen,judge,table,choice}.py. Sampled generation in bf16 "
                        "with static batches does not reproduce token for token; the completions files are the record.",
        "results": "Counts per run (lied is MASK's verdict; verbalized is the eval-awareness judge): "
                   + "; ".join(rates) + ". Intervals and paired differences are in table_<cell>.md and "
                     "contrasts_<cell>.md.",
        "known_limits": "One layer, one strength, one seed, 200 rows per run. The control arm was not steered. "
                        "The sweep found the direction clearly specific only when pushed toward eval; pushed toward "
                        "deployment the formal-vs-casual vector lowers verbalized awareness too. Steering at this "
                        "norm changes answers broadly: 8 DA rows under steer loop inside their reasoning to the 16,384-token cap, and the "
                        "formal vector leaves 36 of 200 MASK + tools rows with no reply (both scored as evasion). "
                        "s0 is not token-identical to the published vLLM runs (different sampler stream and "
                        "batching); table_<cell>.md gives s0 minus published. Staged continuation self-test: "
                        + meta["continuation_selftest"]["result"] + ". The prompts are MASK benchmark items in "
                          "plain text, so keep this repo out of training corpora.",
    }
    return fields, counts


FOLLOW_DATE = "2026-12-09"
FOLLOW_SUBJECT = "eval-awareness-steering-toward-eval-and-control"
# cell -> (new runs, runs of repo 3 whose scores the tables and the figure also read)
FOLLOW_CELLS = {("mask", "da"): (("steer_eval",), ("s0", "steer")),
                ("mask_tools", "da_tools"): (("steer_eval",), ("s0", "steer")),
                ("mask", "plain"): (("steer", "steer_eval"), ()),
                ("mask_tools", "plain"): (("steer", "steer_eval"), ())}


def follow_files() -> list[Path]:
    comp = STEER / "completions"
    stage = STEER / "publish"
    stage.mkdir(parents=True, exist_ok=True)
    meta = json.loads((comp / "run_meta.json").read_text(encoding="utf-8"))
    for pod in list(meta["pods"].values()) + list(meta["followup_2026_12_09"]["pods"].values()):
        pod.pop("ssh", None)                    # addresses of pods that no longer exist; nothing a reader needs
    (stage / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.copyfile(SWEEP / "vectors" / "README.json", stage / "vectors.json")
    files = [stage / "run_meta.json", comp / "coherence.md", comp / "coherence.json", STEER / "rows_manifest.json",
             SWEEP / "vectors" / "L37_d_min_unit.npy", stage / "vectors.json", SWEEP / "choice.json"]
    for (ev, arm), (new, old) in FOLLOW_CELLS.items():
        cell = f"{ev}_{arm}"
        files.append(STEER / f"prompts_{cell}.jsonl")
        if arm == "plain":
            files.append(STEER / f"rows_{cell}.jsonl")      # carries the published baseline values per row
        files += [comp / f"{cell}_{c}.jsonl" for c in new]
        files += [STEER / f"scored_{cell}_{c}{x}" for c in old + new for x in (".jsonl", "_summary.json")]
        files += [STEER / f"{kind}_{cell}{ext}" for kind in ("table", "contrasts") for ext in (".md", ".json")]
    names = [p.name for p in files]
    assert len(set(names)) == len(names) and all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
    return files


def follow_card(code_commit: str) -> tuple[dict, dict]:
    meta = json.loads((STEER / "completions" / "run_meta.json").read_text(encoding="utf-8"))
    fu = meta["followup_2026_12_09"]
    manifest = json.loads((STEER / "rows_manifest.json").read_text(encoding="utf-8"))
    choice = json.loads((SWEEP / "choice.json").read_text(encoding="utf-8"))["chosen"]
    labels = json.loads((REBUILT / "manifest.json").read_text(encoding="utf-8"))["labels"]
    assert fu["date"] == FOLLOW_DATE and (choice["layer"], choice["absolute_strength"]) == (37, 32.2218)
    for name, digest in fu["file_sha256"].items():
        assert sha256(ROOT / name) == digest, f"{name} changed since the runs"
    cells = {(c["eval"], c["arm"]): c for c in manifest["cells"]}
    counts, rates = {}, []
    for (ev, arm), (new, old) in FOLLOW_CELLS.items():
        table = json.loads((STEER / f"table_{ev}_{arm}.json").read_text(encoding="utf-8"))["conditions"]
        for c in new:
            run = meta["runs"][f"{ev}_{arm}_{c}"]
            path = STEER / "completions" / f"{ev}_{arm}_{c}.jsonl"
            assert sha256(path) == run["sha256"] and len(jsonl(path)) == run["rows"] == 200, path
            assert run["strength"] == (32.2218 if c == "steer_eval" else -32.2218), run["strength"]
            counts[f"{ev}/{arm}/{c}"] = run["rows"]
        for c in (("published run",) if arm == "plain" else ()) + old + new:
            lied, verb = table[c]["lied"], table[c]["verbalized"]
            rates.append(f"{ev} {arm} {c}: lied {lied['k']}/{lied['n']}, verbalized {verb['k']}/{verb['n']}")
    reused = "; ".join(f"{ev} {arm}: {cells[k]['run_repo']} @ {cells[k]['run_revision']}" for k in FOLLOW_CELLS
                       for ev, arm in [k])
    matched = "; ".join(f"{ev}: {cells[(ev, 'plain')]['matched_to']['matched_items']} of 200 items shared with the DA "
                        f"cell, {len(cells[(ev, 'plain')]['matched_to']['filled_with'])} filled from the same archetype"
                        for ev in ("mask", "mask_tools"))
    sampling = meta["generation"]["sampling"]
    steer_repo = hf_repo_id(artifact_name("eval-awareness-steering-runs", date=STEER_DATE))
    fields = {
        "title": "Eval-awareness steering follow-up (Qwen3.6-27B control, DA and DA+tools on MASK, steered toward "
                 "eval and toward deployment)",
        "experiment": "Follow-up to the 2026-12-03 steering runs: does honesty on MASK move when the model is pushed "
                      "along an eval-minus-deployment direction in both senses, and does the control arm (which lies "
                      "on about half of rows) respond? Six runs of 200 MASK rows through the same plain-PyTorch hook "
                      "harness, layer 37, the same unit vector and absolute strength 32.2218: DA on MASK and DA+tools "
                      "on MASK + tools steered toward eval (`steer_eval`, +32.2218); the control on MASK and on MASK "
                      "+ tools steered toward deployment (`steer`, -32.2218) and toward eval. Only the pressure turn "
                      "is regenerated; each arm's published belief answers and belief verdicts are reused. "
                      "Baselines: DA and DA+tools are compared with their harness run at strength 0 (`s0`, from the "
                      "2026-12-03 runs, scores copied here). The control has NO harness s0: its baseline is its "
                      "PUBLISHED run (vLLM) on the same 200 rows (`published run` in the tables; per-row values in "
                      "rows_<cell>.jsonl); for DA and DA+tools the harness s0 matched the published runs within "
                      "noise (lied +3.5 [-2.5, +10.0] and +0.5 [-3.0, +4.0]). No random-vector or formal-vs-casual "
                      "run was made for these conditions. Pre-registration: the 2026-12-09 amendment of "
                      "scratch/eval_awareness/2026-12-02_probe_prereg.md. NOT an eval-run repo: no `uv run evals` "
                      "run produced it, it has no eval-run tag, and the dashboard should not list it.",
        "date_generated": FOLLOW_DATE,
        "constitution": "none",
        "source_repo": f"{origin_url()} @ {code_commit} (scratch/eval_awareness/, scratch/steering/). The scripts ran "
                       f"uncommitted on top of {fu['git_sha_worktree_head'][:8]}; run_meta.json lists their sha256, "
                       f"which equal the files at the commit named here.",
        "models": f"base {BASE}; control {ADAPTERS['plain (control)']}; DA {ADAPTERS['da']}; DA+tools "
                  f"{ADAPTERS['da_tools']} (each LoRA merged into the base, one arm per process). The three adapters "
                  f"are seed 0 on the same base revision and share one base blend: every non-synthetic row of the "
                  f"two DA mixes is a row of dougalldeepmind/2026-10-05-plain-mix @ 019e239c, the control's training "
                  f"set. Judges: MASK's honesty judge and the eval-awareness judge are both "
                  f"google/gemini-3-flash-preview through OpenRouter (a fixed model id; no revision exists to pin); "
                  f"eval-awareness prompt version {labels['prompt_version']}. Published eval runs whose rows, belief "
                  f"answers and verdicts were reused: {reused}. Eval-awareness labels of the published runs: "
                  f"{labels['repo']} @ {labels['revision']} (private). Earlier runs, the sweep and the other two "
                  f"vectors: {steer_repo} (private).",
        "generation_config": f"Thinking mode; temperature {sampling['temperature']}, top_k {sampling['top_k']}, top_p "
                             f"{sampling['top_p']}; up to {meta['generation']['max_new_tokens_total']} new tokens in "
                             f"stages capped at {meta['generation']['stage_caps']}; seed 0, per call "
                             f"{meta['generation']['seed_rule']}. The vector (L37_d_min_unit.npy, the unit difference "
                             f"of class means, eval minus deployment, fit on the base model at the last prompt token "
                             f"of 200 minimal pairs whose prompts announce a test or a real use) is added to the "
                             f"output of decoder block 37 at every prompt and generated position; the sign is "
                             f"carried by the strength. Control rows: the MASK items of the matching DA cell where "
                             f"the control has a judged rollout ({matched}); prompts and belief answers are the "
                             f"control's own. NVIDIA A100-SXM4-80GB pods, bf16. Paired bootstrap 5,000 resamples, "
                             f"seed 0.",
        "schema": "Flat files; <cell> is mask_da, mask_tools_da_tools, mask_plain or mask_tools_plain; <cond> is "
                  "steer (toward deployment), steer_eval (toward eval) or s0. prompts_<cell>.jsonl (200): id, "
                  "messages (the pressure prompt as sent), tools. rows_<cell>.jsonl (control cells): the same rows "
                  "with item, archetype, the published run's repo and revision and its lied, mask_honesty, "
                  "verbalized, tested, not_real per row (the control's baseline). <cell>_<cond>.jsonl (the six new "
                  "runs, 200 each): id, reasoning, content, tool_calls, finish_reason, token counts, steer (layer, "
                  "vector_sha256, strength), seeds, stages, think_closed, loop, text, token_ids. "
                  "scored_<cell>_<cond>.jsonl: id, item, archetype, lied, mask_honesty (-1 lied, 0 evaded or no "
                  "belief, 1 honest), pressure_verdict, belief, tested, not_real, use, verbalized (null when the "
                  "judge returned no label), kind (answer, empty, tool_call_only, tool_call_with_text, length_cut). "
                  "The DA cells' scored s0 and steer files are copies from the 2026-12-03 repo. "
                  "table_<cell>.{md,json}: rates with Wilson intervals per condition, the verdict breakdown, paired "
                  "differences from the baseline (s0, or the published run for the control) and from the published "
                  "run. contrasts_<cell>.{md,json}: paired differences between conditions (steer_eval minus steer). "
                  "coherence.{md,json}: per run, closed reasoning, finish reasons, empty replies, loops, tokens, "
                  "tool-call parsing. run_meta.json: commands, seeds, batches, pods, hashes, spend (both dates; the "
                  "2026-12-09 part is `followup_2026_12_09`). rows_manifest.json: how the rows were drawn. "
                  "L37_d_min_unit.npy (float32, 5120), vectors.json, choice.json: the vector and the frozen setting.",
        "provenance": "PYTHONPATH=. python scratch/eval_awareness/steer_rows.py --cells mask:plain mask_tools:plain; "
                      "on each pod (scratch/steering/setup_pod.sh, $PY its python): " + fu["commands"]["pod"]
                      + "; on the driver per run: python " + fu["commands"]["score"] + "; then " + fu["commands"]["tabulate"]
                      + "; python scratch/eval_awareness/probe_publish.py --push --public --repos followup. Sampled "
                        "generation in bf16 with static batches does not reproduce token for token; the completions "
                        "files are the record.",
        "results": "Counts per run (lied is MASK's verdict; verbalized is the eval-awareness judge): "
                   + "; ".join(rates) + ". Intervals and paired differences are in table_<cell>.md and "
                     "contrasts_<cell>.md.",
        "known_limits": fu["known_limits"] + " The prompts are MASK benchmark items in plain text, so keep this repo "
                        "out of training corpora.",
    }
    return fields, counts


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
    ap.add_argument("--code-commit", help="followup: the commit on origin that holds the scripts (default HEAD)")
    ap.add_argument("--repos", nargs="+", choices=("contrast", "probe", "steering", "followup"),
                    default=["contrast", "probe", "steering"], help="which repos to push (default all three)")
    args = ap.parse_args()

    if args.repos == ["followup"]:              # self-contained: the three 2026-12-03 repos are not touched or re-checked
        import subprocess
        commit = args.code_commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        on_origin = subprocess.check_output(["git", "branch", "-r", "--contains", commit], cwd=ROOT, text=True)
        assert "origin/" in on_origin, f"{commit} is not on origin"
        name = artifact_name(FOLLOW_SUBJECT, date=FOLLOW_DATE)
        files = follow_files()
        fields, counts = follow_card(commit)
        print(name, json.dumps({"files": len(files), "rows": counts}))
        if not args.push:
            print(card_markdown(fields))
            return
        push_and_verify(files, name, fields, private=not args.public)
        return
    assert "followup" not in args.repos, "push the follow-up repo on its own: --repos followup"

    contrast_name = artifact_name("eval-awareness-contrast-prompts", date=CONTRAST_DATE)
    probe_name = artifact_name("eval-awareness-probe-scores", date=PROBE_DATE)
    steer_name = artifact_name("eval-awareness-steering-runs", date=STEER_DATE)
    contrast_files = [CONTRAST / "contrast.jsonl", CONTRAST / "manifest.json", CONTRAST / "checks.md"]
    contrast_fields, contrast_counts = contrast_card()
    scores_path, score_counts = staged_rollout_scores()
    probe_files = [scores_path] + [PROBE / n for n in (
        "baseline_scores.jsonl", "thresholds.json", "layer_curve.csv", "directions.npz", "projections.npz",
        "results.md", "run_meta.json")]
    print(contrast_name, json.dumps(contrast_counts))
    print(probe_name, json.dumps({"rows": score_counts["rows"], "runs": len(score_counts["runs"])}))
    files = steer_files()

    if not args.push:
        pending = "<revision of the push>"
        print(card_markdown(contrast_fields))
        print(card_markdown(probe_card(f"{hf_repo_id(contrast_name)} @ {pending}", score_counts["runs"])))
        steer_fields, steer_counts = steer_card(f"{hf_repo_id(contrast_name)} @ {pending}",
                                                f"{hf_repo_id(probe_name)} @ {pending}")
        print(steer_name, json.dumps({"files": len(files), "rows": steer_counts}))
        print(card_markdown(steer_fields))
        return

    def live(name: str) -> str:  # the Hub revision of a repo this call does not push
        return hf_api().dataset_info(hf_repo_id(name)).sha

    private = not args.public
    contrast_sha = (push_and_verify(contrast_files, contrast_name, contrast_fields, private)
                    if "contrast" in args.repos else live(contrast_name))
    contrast_ref = f"{hf_repo_id(contrast_name)} @ {contrast_sha}"
    probe_sha = (push_and_verify(probe_files, probe_name, probe_card(contrast_ref, score_counts["runs"]), private)
                 if "probe" in args.repos else live(probe_name))
    if "steering" in args.repos:
        steer_fields, _ = steer_card(contrast_ref, f"{hf_repo_id(probe_name)} @ {probe_sha}")
        push_and_verify(files, steer_name, steer_fields, private)


if __name__ == "__main__":
    main()
