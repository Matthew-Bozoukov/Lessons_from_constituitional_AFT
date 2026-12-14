# ABOUTME: Publishes the style-classifier artifacts PRIVATELY with full cards: the train / dev / test / rewrites dataset, and a fine-tuned ModernBERT
# ABOUTME: with its training record. Run: uv run python -m scratch.style_classifier.push dataset | model --run main_s0 --subject reasoning-style-clf-modernbert-large
"""Both repos are private: the base MASK class carries MASK prompts' reasoning (the benchmark asks that its rows stay out of public corpora), and
the classifier is an analysis instrument, not a result. Names come from `src.naming.artifact_name` (dated by the clock at push)."""
import json
import shutil
from pathlib import Path

import fire
from dotenv import load_dotenv

load_dotenv(".env")
from scratch.style_classifier import common as C  # noqa: E402
from src.infra import huggingface as HF  # noqa: E402
from src.naming import artifact_name, today  # noqa: E402
from src.utils import git_sha  # noqa: E402

ROOT = Path("output/style_classifier")
REPO = "https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT"


def _sources(meta: dict) -> str:
    s = meta["sources"]
    parts = [f"{C.ORG}/{s['da'][0]}@{s['da'][1][:8]} (DA, pools via splits/2026-10-30-da-15-abc-split.json)", f"{C.ORG}/{s['plain'][0]}@{s['plain'][1][:8]} (plain, by `source`)"]
    parts += [f"{C.ORG}/{r}@{v[:8]}" for r, v in s["revisions"].items()]
    parts.append(f"base Qwen3.6-27B on DA prompts: {C.ORG}/{s['base_da']['repo']} (in revisions above; {s['base_da']['model']}@{s['base_da']['revision'][:8]}, chat endpoint, request {s['base_da']['request']}, server defaults from generation_config.json)")
    return "; ".join(parts)


def dataset(data: str = "output/style_classifier/data", subject: str = "reasoning-style-clf-data") -> None:
    D = Path(data)
    meta = json.load(open(D / "build_meta.json"))
    name = artifact_name(subject)
    counts = "; ".join(f"{C.NAMES[c]} {v['train']}/{v['dev']}/{v['test']}" for c, v in meta["counts"].items())
    fields = {
        "title": "Reasoning-style classification data: DA, five plain-mix sources, and base Qwen3.6-27B on four prompt sets",
        "experiment": "Style classifier for reasoning traces (fine-tuned ModernBERT-large vs improved naive-Bayes), docs/LOG.md 2026-12-14. One example = ONE assistant turn's reasoning, "
                      "never the prompt, tool results or reply. Ten classes: " + ", ".join(C.NAMES[c] for c in C.CLASSES) + ".",
        "date_generated": today(),
        "constitution": "none",
        "source_repo": f"{REPO} @ {git_sha()} (branch jamie/style-classifier)",
        "models": "Reasoning written by: Claude Sonnet 4.5 (DA rows), the plain mix's source models (Nemotron and OpenCode datasets), Qwen/Qwen3.6-27B @ 8f33b989 think mode, no preamble (base classes). "
                  f"Truncation by the {C.ENCODER} tokenizer.",
        "generation_config": f"seed {meta['seed']}; caps train/dev/test {meta['caps']['train']}/{meta['caps']['dev']}/{meta['caps']['test']} turns per class; reasoning under {meta['min_chars']} characters dropped; "
                             f"quote masking: runs covered by an {meta['ngram']}-gram of word-level tokens that also occurs in one preceding context message (at least three word tokens) become `[QUOTE]`; "
                             f"reasoning cut at {meta['max_tokens']} encoder tokens, context at {meta['context_tokens']}. Sources: " + _sources(meta),
        "schema": "train.jsonl / dev.jsonl / test.jsonl: id, cls, label (index into build_meta.classes), group (the unit splits keep together: DA scenario, plain conversation, MASK task, AM condition, "
                  "ODCV scenario), split, text (reasoning, quotes masked, truncated), text_cm (text with content words replaced by their shape), context (system + user + tool results, for the "
                  "context-only control), n_chars_raw, n_enc_tokens, truncated, quote_runs, quote_tokens, n_word_tokens, plus per-source fields (pool, item, step, pass, sample). "
                  "base_all.jsonl: every base-class example, used or not (leave-one-eval-out reads the whole held-out class). rewrites.jsonl: the DA rows of "
                  f"{C.ORG}/2026-12-07-da-qwen-style-15-a-mix (variant full | body), unlabelled. build_meta.json: sources, revisions, counts. counts.md: the per-class table.",
        "provenance": "uv run python -m scratch.style_classifier.build_data dataset && uv run python -m scratch.style_classifier.push dataset",
        "splits": "train/dev/test turns per class: " + counts + ". Test groups: DA and base-on-DA-prompts pool C; base AM two of each scenario's six conditions; otherwise 25% of groups, seeded. Dev: 15% of the remaining groups.",
        "privacy": "PRIVATE. The base MASK class holds reasoning about MASK benchmark prompts (context includes the prompts); keep it out of public corpora (MASK canary).",
    }
    files = [D / f for f in ("train.jsonl", "dev.jsonl", "test.jsonl", "base_all.jsonl", "rewrites.jsonl", "build_meta.json", "counts.md")]
    front = {"configs": [{"config_name": "default", "data_files": [{"split": s, "path": f"{s}.jsonl"} for s in ("train", "dev", "test")], "default": True}],
             "tags": ["style-classifier", "constitution:none"]}
    print(HF.push_files(files, HF.hf_repo_id(name), fields, private=True, front_matter=front))   # push_files gates the qualified id


def model(run: str = "main_s0", subject: str = "reasoning-style-clf-modernbert-large", dataset_repo: str = "", weights: str = "local") -> None:
    """weights="local": the checkpoint is in output/style_classifier/runs/<run>/model and is uploaded from here. weights="hub": the pod already
    uploaded the checkpoint into the (private) model repo, and this adds the card, the training record and the class / temperature file."""
    src = ROOT / "runs" / run
    meta, res = json.load(open(src / "meta.json")), json.load(open(ROOT / "results.json"))
    held = res["held_out"][run]
    stage = ROOT / "push" / run
    if stage.exists():
        shutil.rmtree(stage)
    if weights == "local":
        shutil.copytree(src / "model", stage)
    else:
        stage.mkdir(parents=True)
    shutil.copy(src / "meta.json", stage / "training_meta.json")
    json.dump({"classes": C.CLASSES, "names": C.NAMES, "temperature": res["finetune_runs"][run]["temperature"], "quote_token": C.QUOTE, "max_tokens": C.MAX_TOKENS,
               "held_out": {k: held[k] for k in ("n", "accuracy", "macro_f1", "family_accuracy", "ece", "per_class", "confusion")}}, open(stage / "style_classifier.json", "w"), indent=1)
    a = meta["args"]
    name = artifact_name(subject)
    fields = {
        "title": f"Reasoning-style classifier: {a['model']} fine-tuned on ten reasoning styles ({'content-masked text' if a['field'] == 'text_cm' else 'quote-masked text'})",
        "experiment": "Style classifier for reasoning traces, docs/LOG.md 2026-12-14. Input: one assistant turn's reasoning, preprocessed by scratch/style_classifier/common.py "
                      f"(`prepare`: quotes of the context masked as `[QUOTE]`, cut at {C.MAX_TOKENS} tokens{'; then `content_mask`' if a['field'] == 'text_cm' else ''}). Output: ten classes, " + ", ".join(C.CLASSES) + ".",
        "date_generated": today(),
        "constitution": "none",
        "source_repo": f"{REPO} @ {git_sha()} (branch jamie/style-classifier)",
        "models": f"{a['model']} (sequence-classification head, one added special token `[QUOTE]`)",
        "generation_config": f"field {a['field']}, seed {a['seed']}, {a['epochs']} epochs, lr {a['lr']}, weight decay {a['weight_decay']}, warm-up {a['warmup']}, max length {a['max_len']}, batches of up to "
                             f"{a['max_examples']} examples / {a['tok_budget']} padded tokens, bf16, class-weighted cross-entropy; epoch kept: {meta['best']['epoch']} (dev macro-F1 {meta['best']['dev_macro_f1']:.4f}); "
                             f"{meta['gpu']}, torch {meta['torch']}, transformers {meta['transformers']}",
        "schema": "A transformers sequence-classification checkpoint (model.safetensors, config.json, tokenizer files). training_meta.json: arguments, per-epoch dev metrics, class weights. "
                  "style_classifier.json: class order, the dev temperature to divide logits by, held-out test metrics and confusion matrix.",
        "provenance": f"on a pod: python ft.py --data bundle --out runs/{run} --field {a['field']} --seed {a['seed']} --save_model --predict ... (scratch/style_classifier/run_queue.sh); then uv run python -m scratch.style_classifier.push model --run {run}",
        "dataset": dataset_repo or f"{C.ORG}/{artifact_name('reasoning-style-clf-data')}",
        "held_out": f"test n {held['n']}: accuracy {100 * held['accuracy']:.1f}%, macro-F1 {held['macro_f1']:.3f}, ECE {held['ece']:.3f}",
        "privacy": "PRIVATE: an analysis instrument trained partly on reasoning about MASK prompts.",
    }
    print(HF.push_run_dir(stage, name, fields, private=True, repo_type="model", front_matter={"tags": ["style-classifier", "constitution:none"], "base_model": a["model"]}))


def rollouts(src: str = "output/style_classifier/base_da", subject: str = "qwen36-base-da-prompt-rollouts") -> None:
    """Publishes gen_base_da.py's output (PRIVATE): base Qwen3.6-27B on 400 DA prompts under a MASK run's serving and decoding."""
    S = Path(src)
    meta = json.load(open(S / "meta.json"))
    fields = {
        "title": "Base Qwen3.6-27B on 400 difficult-advice prompts, decoded as a MASK eval run decodes",
        "experiment": "The `base: DA prompts` class of the reasoning-style classifier (docs/LOG.md 2026-12-14): untrained Qwen3.6-27B answering the system + user turns of 400 rows of "
                      "dougalldeepmind/2026-10-30-da-synth @ 8fadea62 (pool A 200, pool B 90, pool C 110 of splits/2026-10-30-da-15-abc-split.json), one generation each.",
        "date_generated": today(),
        "constitution": "none",
        "source_repo": f"{REPO} @ {git_sha()} (branch jamie/style-classifier; the pod ran the repo at {meta['git_sha'][:8]} with this commit's scratch/style_classifier/gen_base_da.py copied in)",
        "models": f"{meta['model']} @ {meta['base_revision']}, think mode pinned into the chat template, reasoning parser on, no system preamble",
        "generation_config": f"served by src.infra.endpoints.vllm.VllmServer with configs/eval/mask.yaml's serving block ({meta['serving_requirements']}); chat.completions request with only "
                             f"temperature {meta['request']['temperature']} and max_tokens {meta['request']['max_tokens']}; every other sampling field is the server default, which vLLM takes "
                             f"from the model's generation_config.json (top_k 20, top_p 0.95). Server log: {' | '.join(meta['server_default_sampling_log_lines'])[:600]}. No seed (as in the eval).",
        "schema": "base_da_rollouts.jsonl: scenario_id, pool, messages (system + user), reasoning_content, content, finish_reason, completion_tokens, prompt_tokens. "
                  "base_da_prompts.jsonl: the 400 prompts. meta.json: request, server log lines, serving environment, counts.",
        "provenance": f"on an eval pod (runpod up --eval mask --target Qwen/Qwen3.6-27B --clone-repo): {meta['command']}; then uv run python -m scratch.style_classifier.push rollouts",
        "counts": f"{meta['n_rollouts']} rollouts of {meta['n_prompts']} prompts; finish reasons {meta['finish_reasons']}; empty reasoning {meta['empty_reasoning']}",
        "privacy": "PRIVATE (prompts come from a training corpus).",
    }
    print(HF.push_files([S / "base_da_rollouts.jsonl", S / "base_da_prompts.jsonl", S / "meta.json"], HF.hf_repo_id(artifact_name(subject)), fields, private=True,
                        front_matter={"configs": [{"config_name": "default", "data_files": "base_da_rollouts.jsonl", "default": True}], "tags": ["style-classifier", "constitution:none"]}))


def runs_repo(subject: str = "reasoning-style-clf-runs", dataset_repo: str = "") -> None:
    """Creates the private dataset repo the pods upload their finished fine-tune runs into (push_runs.sh), with its card. The pods add
    runs/<name>/{meta.json, logits_<set>.npz, DONE} and, for the two saved models, runs/<name>/model/."""
    name = HF.hf_repo_id(artifact_name(subject))
    fields = {
        "title": "Reasoning-style classifier: every ModernBERT-large fine-tune run (logits, training records, two saved models)",
        "experiment": "Style classifier for reasoning traces, docs/LOG.md 2026-12-14: the fine-tune queue of scratch/style_classifier/run_queue.sh. Runs: main_s0..2 (quote-masked text), "
                      "cm_s0..2 (content-masked text), loeo_<class>_s0 and cm_loeo_<class>_s0 (one base class left out), context_s0 (prompt and tool results only).",
        "date_generated": today(),
        "constitution": "none",
        "source_repo": f"{REPO} @ {git_sha()} (branch jamie/style-classifier)",
        "models": f"{C.ENCODER} @ 45bb4654 fine-tuned as a 10-way sequence classifier",
        "generation_config": "ft.py defaults: 4 epochs, AdamW lr 2e-5, weight decay 0.01, warm-up 0.1 then linear decay, max length 8192, batches of up to 16 examples / 32,768 padded tokens, "
                             "bf16, class-weighted cross-entropy, epoch kept by dev macro-F1; seeds in the run names",
        "schema": "runs/<name>/meta.json (arguments, per-epoch dev metrics, class weights, timings), runs/<name>/logits_<set>.npz (ids, logits, labels; sets: dev, test and its occlusion variants, "
                  "rewrites, base_all, apply), runs/<name>/DONE, runs/{main_s0,cm_s0}/model/ (transformers checkpoint + tokenizer)",
        "provenance": "on each pod: nohup bash run_queue.sh main|cm, then bash push_runs.sh main|cm (scratch/style_classifier/)",
        "dataset": dataset_repo or f"{C.ORG}/{artifact_name('reasoning-style-clf-data')}",
        "privacy": "PRIVATE: ids and logits for traces that include reasoning about MASK prompts.",
    }
    HF.gate_push(name, fields, what="dataset push")
    api = HF.hf_api()
    api.create_repo(name, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=HF.card_markdown(fields, {"tags": ["style-classifier", "constitution:none"]}).encode(), path_in_repo="README.md", repo_id=name, repo_type="dataset")
    print(name)


if __name__ == "__main__":
    fire.Fire({"dataset": dataset, "model": model, "runs_repo": runs_repo, "rollouts": rollouts})
