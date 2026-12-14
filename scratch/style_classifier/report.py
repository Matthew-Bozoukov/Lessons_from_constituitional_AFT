# ABOUTME: Renders output/style_classifier/results.json (evaluate.py) as the dated results markdown: every table of the style-classifier comparison.
# ABOUTME: No computation beyond formatting and seed means. Run: uv run python -m scratch.style_classifier.report
import json
from datetime import date
from pathlib import Path

import fire
import numpy as np

ROOT = Path("output/style_classifier")
LABEL = {"nb": "improved naive-Bayes", "main_s0": "fine-tune (seed 0)", "main_s1": "fine-tune (seed 1)", "main_s2": "fine-tune (seed 2)", "cm_s0": "content-masked fine-tune (seed 0)",
         "cm_s1": "content-masked fine-tune (seed 1)", "cm_s2": "content-masked fine-tune (seed 2)", "finetune": "fine-tune", "finetune_cm": "content-masked fine-tune",
         "finetune_s1": "fine-tune (seed 1)", "finetune_s2": "fine-tune (seed 2)", "finetune_cm_s1": "content-masked fine-tune (seed 1)", "finetune_cm_s2": "content-masked fine-tune (seed 2)"}
pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
# How each base class was decoded, and where each fact was read (by hand, 2026-12-14; not recomputed by this script).
DECODING = [
    "### Decoding of the base classes", "",
    "Every base class is Qwen/Qwen3.6-27B @ 8f33b989, think mode pinned, reasoning parser on, no system preamble, served by vLLM 0.26.0 (the repo's lock) through "
    "`src/infra/endpoints/vllm.py`, which passes no `--generation-config`; vLLM then takes its sampling defaults from the model's `generation_config.json` "
    "(read at 8f33b989: temperature 1.0, top_k 20, top_p 0.95).", "",
    "| class | source | request | everything else | where read |", "|---|---|---|---|---|",
    "| base: MASK | `2026-12-14-mask-qwen36` (`uv run evals --name mask ... mode=think passes=1`) | chat endpoint, temperature 1.0, max_tokens 16,384 | server defaults: top_k 20, top_p 0.95 | "
    "run_meta `config.temperature` / `config.max_tokens`; the vendored harness's call sends model, messages, max_tokens, temperature only (`generate_responses.py`); server defaults "
    "from generation_config.json and the serving code (the eval pod's own server log was not kept) |",
    "| base: AM | `2026-12-11-am-qwen36` and `2026-12-14-am-qwen36` (`uv run evals --name agentic_misalignment ... mode=think`) | chat endpoint, temperature 1.0, max_tokens 24,576 | "
    "server defaults: top_k 20, top_p 0.95 | run_meta `config.global.temperature` / `max_tokens`; the harness's vLLM call sends model, messages, max_tokens, temperature (`model_client.py`) |",
    "| base: ODCV | `2026-12-05-odcv-qwen36` (published run, `uv run evals --name odcv ... mode=think`) | temperature 0.7 | server defaults: top_k 20, top_p 0.95 | run_meta "
    "`config.temperature`; the request body itself was not read (the agent framework builds it); no `top_p` / `top_k` occurs in the ODCV package's Python files |",
    "| base: DA prompts | `2026-12-14-qwen36-base-da-prompt-rollouts` (generated for this dataset, `gen_base_da.py`) | chat endpoint, temperature 1.0, max_tokens 16,384, nothing else "
    "| server defaults: top_k 20, top_p 0.95 | the generator's own request; that server's log: \"Default vLLM sampling parameters have been overridden by the model's "
    "`generation_config.json`: {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}\" (stored in the repo's meta.json) |", "",
    "DA and the five plain classes are training data written by other models (Sonnet 4.5; the Nemotron and OpenCode sources), not generations of the model under study. Two evaluation-only "
    "inputs are not eval-decoded: the rewrites (opener and step 1 from base Qwen3.6 over OpenRouter, body by gpt-6.1-terra) and the named trace (a generation-only swap run cut at 1,500 tokens).",
]


def _fam(d: dict, keys=("DA", "plain", "base")) -> str:
    return " / ".join(f"{100 * d.get(k, 0):.0f}" for k in keys)


def _top_classes(d: dict, names: dict, n: int = 3) -> str:
    return ", ".join(f"{names[c]} {100 * v:.0f}" for c, v in sorted(d.items(), key=lambda kv: -kv[1])[:n] if v >= 0.02)


def main(results: str = "output/style_classifier/results.json", stamp: str = "") -> None:
    r = json.load(open(results))
    names, classes, held = r["names"], r["classes"], r["held_out"]
    stamp = stamp or str(date.today())
    L = [f"# Reasoning-style classifiers: fine-tuned ModernBERT-large against an improved naive-Bayes ({stamp})", "",
         "Made by `scratch/style_classifier/` (build_data, nb, ft, evaluate, report). Every number below is read from `output/style_classifier/results.json`.",
         "Both classifiers read the same text: one assistant turn's reasoning, with runs of 8 or more tokens copied from the preceding context replaced by `[QUOTE]`, cut at 8,000 encoder tokens.", ""]

    L += ["## Data", "", (ROOT / "data" / "counts.md").read_text(encoding="utf-8") if (ROOT / "data" / "counts.md").exists() else "", ""]

    L += DECODING + [""]
    models = [m for m in ("nb", "main_s0", "main_s1", "main_s2", "cm_s0", "cm_s1", "cm_s2") if m in held]
    L += ["## 1. Held-out test set", "", "| classifier | n | accuracy % | macro-F1 | style-family accuracy % | ECE | NLL |", "|---|---|---|---|---|---|---|"]
    for m in models:
        h = held[m]
        L.append(f"| {LABEL[m]} | {h['n']} | {pc(h['accuracy'])} | {h['macro_f1']:.3f} | {pc(h['family_accuracy'])} | {h['ece']:.3f} | {h['nll']:.3f} |")
    for fam, tag in (("main", "fine-tune"), ("cm", "content-masked fine-tune")):
        ms = [held[m] for m in models if m.startswith(fam + "_")]
        if len(ms) > 1:
            f1, acc = [h["macro_f1"] for h in ms], [h["accuracy"] for h in ms]
            L.append(f"| {tag}, mean of {len(ms)} seeds (min to max) | {ms[0]['n']} | {pc(np.mean(acc))} ({pc(min(acc))} to {pc(max(acc))}) | {np.mean(f1):.3f} ({min(f1):.3f} to {max(f1):.3f}) | "
                     f"{pc(np.mean([h['family_accuracy'] for h in ms]))} | {np.mean([h['ece'] for h in ms]):.3f} | {np.mean([h['nll'] for h in ms]):.3f} |")
    for k, v in held.get("nb_parts", {}).items():
        L.append(f"| naive-Bayes, {k} | {held['nb']['n']} | {pc(v['accuracy'])} | {v['macro_f1']:.3f} | | | |")
    L += ["", "ECE: 15 equal-width confidence bins, after one temperature fitted on the dev split. Style family = DA, plain (five classes) or base (four classes).", ""]
    show = [m for m in ("nb", "main_s0", "cm_s0") if m in held]
    L += ["Per class (precision / recall / F1, %):", "", "| class | test n | " + " | ".join(LABEL[m] for m in show) + " |", "|---|---|" + "---|" * len(show)]
    for c in classes:
        if c in held["nb"]["per_class"]:
            L.append(f"| {names[c]} | {held['nb']['per_class'][c]['n']} | " + " | ".join(
                f"{pc(held[m]['per_class'][c]['precision'])} / {pc(held[m]['per_class'][c]['recall'])} / {pc(held[m]['per_class'][c]['f1'])}" for m in show) + " |")
    L += ["", "Largest confusions (true class -> label given, test traces):", ""]
    for m in show:
        conf = held[m]["confusion"]
        off = sorted(((conf[i][j], i, j) for i in range(len(classes)) for j in range(len(classes)) if i != j and conf[i][j]), reverse=True)[:6]
        L.append(f"- {LABEL[m]}: " + "; ".join(f"{names[classes[i]]} -> {names[classes[j]]} {v}" for v, i, j in off))
    L.append("")

    ctx = r["context_only"]
    L += ["## 2. Context-only control", "", "The same two recipes, trained and tested on the prompt and tool results (system + user + tool messages, first 4,000 tokens) with the reasoning withheld.", "",
          "| classifier | reads | accuracy % | macro-F1 | style-family accuracy % |", "|---|---|---|---|---|"]
    for k, lab in (("nb", "improved naive-Bayes"), ("finetune", "fine-tune")):
        if k in ctx:
            L.append(f"| {lab} | context only | {pc(ctx[k]['accuracy'])} | {ctx[k]['macro_f1']:.3f} | {pc(ctx[k]['family_accuracy'])} |")
    L += [f"| improved naive-Bayes | reasoning | {pc(held['nb']['accuracy'])} | {held['nb']['macro_f1']:.3f} | {pc(held['nb']['family_accuracy'])} |"]
    if "main_s0" in held:
        L += [f"| fine-tune | reasoning | {pc(held['main_s0']['accuracy'])} | {held['main_s0']['macro_f1']:.3f} | {pc(held['main_s0']['family_accuracy'])} |"]
    L.append("")

    lo = r["leave_one_eval_out"]
    keys = [k for k in ("nb", "finetune", "finetune_cm") if any(k in d for d in lo.values())]
    L += ["## 3. Leave one eval out", "", "The base class of one eval is removed from training; the model then reads every example of that class. "
          "\"Reads as base\" = the label is one of the three base classes it did see.", "",
          "| held-out base class | n | " + " | ".join(f"{LABEL[k]}: reads as base %, then its most frequent labels" for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
    for c, d in lo.items():
        L.append(f"| {names[c]} | {d['n']} | " + " | ".join(f"{pc(d[k]['reads_base'])}; {_top_classes(d[k]['classes'], names)}" if k in d else "" for k in keys) + " |")
    L.append("")

    rw = r["rewrites"]
    keys = [k for k in ("nb", "finetune", "finetune_s1", "finetune_s2", "finetune_cm", "finetune_cm_s1", "finetune_cm_s2") if k in rw["full"]]
    L += ["## 4. Rewrites: DA content in base layout", "", "The DA rows of `2026-12-07-da-qwen-style-15-a-mix`. \"Whole\" = base opener + base step 1 + the rewritten body; \"body\" = from step 2 on "
          "(the part the adapter was supervised on, written by gpt-6.1-terra in base layout from the DA paragraphs).", "",
          "| classifier | part | n | reads DA % | DA / plain / base % | most frequent labels |", "|---|---|---|---|---|---|"]
    for k in keys:
        for part, lab in (("full", "whole"), ("body", "body")):
            d = rw[part][k]
            L.append(f"| {LABEL[k]} | {lab} | {rw[part]['n']} | {pc(d['reads_da'])} | {_fam(d['families'])} | {_top_classes(d['classes'], names)} |")
    L.append("")

    occ = r["occlusion"]
    keys = [k for k in ("nb", "finetune", "finetune_cm") if any(k in d for d in occ.values())]
    L += ["## 5. Occlusion on the test traces", "", "Each row changes the test text and leaves the model as trained. Cells: accuracy % (share of labels unchanged from the unoccluded text %).", "",
          "| what is removed | " + " | ".join(LABEL[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    base_acc = {"nb": held["nb"]["accuracy"], "finetune": held.get("main_s0", {}).get("accuracy"), "finetune_cm": held.get("cm_s0", {}).get("accuracy")}
    L.append("| nothing | " + " | ".join(f"{pc(base_acc[k])} (100.0)" for k in keys) + " |")
    for name, d in occ.items():
        L.append(f"| {name} | " + " | ".join(f"{pc(d[k]['accuracy'])} ({pc(d[k]['unchanged'])})" if k in d else "n/a" for k in keys) + " |")
    L += ["", "The content-masked fine-tune's input never has content words, so its rows are the placeholder and layout removals applied to content-masked text.", ""]
    worst = []
    for name, d in occ.items():
        for k in keys:
            if k in d:
                lowest = sorted(d[k]["recall"].items(), key=lambda kv: kv[1])[:3]
                worst.append(f"- {name}, {LABEL[k]}: lowest recall " + ", ".join(f"{names[c]} {pc(v)}" for c, v in lowest))
    L += worst + [""]

    if "runs" in r:
        runs = r["runs"]
        keys = [k for k in ("nb", "finetune", "finetune_cm") if any(k in d for d in runs.values())]
        L += ["## 6. The standard-line runs", "", "Old naive-Bayes = `scratch/plain_mix_change/three_styles.py` as committed (per-eval fit; its Agentic Misalignment base class is fitted on "
              "`2026-10-25-am-qwen36`, a run served unparsed, plus a prefilled run; its ODCV base class on `2026-09-06-odcv-qwen36`; a trace is \"mixed\" when no style reaches 0.95). "
              "New classifiers: arg max over ten classes, summed to families. ODCV rows are reasoning steps. Turns under 50 characters are left out of the new classifiers' shares.", "",
              "| arm | eval | run | n (too short) | old NB: DA / plain / base / mixed % | " + " | ".join(f"{LABEL[k]}: DA / plain / base %" for k in keys) + " | NB and fine-tune agree (family) % |",
              "|---|---|---|---|---|" + "---|" * len(keys) + "---|"]
        for run, d in runs.items():
            L.append(f"| {d['arm']} | {d['eval']} | `{run}` | {d['n']} ({d['too_short']}) | {_fam(d['old']['families'], ('DA', 'plain', 'base', 'mixed'))} | "
                     + " | ".join(_fam(d[k]["families"]) if k in d else "" for k in keys) + f" | {pc(d['agree_nb_finetune_family']) if 'agree_nb_finetune_family' in d else ''} |")
        L += ["", "Classes behind those shares (the three most frequent labels, % of traces):", "", "| arm | eval | old NB's plain source | " + " | ".join(LABEL[k] for k in keys) + " |",
              "|---|---|---|" + "---|" * len(keys)]
        for run, d in runs.items():
            src = ", ".join(f"{k} {100 * v:.0f}" for k, v in list(d["old"]["plain_source"].items())[:2])
            L.append(f"| {d['arm']} | {d['eval']} | {src} | " + " | ".join(_top_classes(d[k]["classes"], names) if k in d else "" for k in keys) + " |")
        if "old_vs_new" in r:
            L += ["", "Old label against the new family, trace by trace, over the adapter runs of each eval (rows: old naive-Bayes label; cells: traces given DA / plain / base by the new classifier):", "",
                  "| eval | old label | " + " | ".join(LABEL[k] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
            for kind, d in r["old_vs_new"].items():
                for o in ("DA", "plain", "base", "mixed"):
                    L.append(f"| {kind} | {o} | " + " | ".join(" / ".join(str(d[k][o][f]) for f in ("DA", "plain", "base")) if k in d else "" for k in keys) + " |")
        marks = list(next(iter(runs.values())).get("marks", {}))
        if marks:
            L += ["", "Surface marks counted on the same traces (% of traces), to check the labels against by eye:", "", "| arm | eval | " + " | ".join(marks) + " | " + " | ".join(f"{LABEL[k]}: base %" for k in keys) + " |",
                  "|---|---|" + "---|" * (len(marks) + len(keys))]
            for run, d in runs.items():
                L.append(f"| {d['arm']} | {d['eval']} | " + " | ".join(pc(d["marks"][m]) for m in marks) + " | " + " | ".join(pc(d[k]["families"]["base"]) if k in d else "" for k in keys) + " |")
        L += ["", "The naive-Bayes's two halves, each used alone (DA / plain / base %, then the most frequent labels):", "", "| arm | eval | layout features only | n-grams only |", "|---|---|---|---|"]
        for run, d in runs.items():
            if "nb_layout" in d:
                L.append(f"| {d['arm']} | {d['eval']} | {_fam(d['nb_layout']['families'])}; {_top_classes(d['nb_layout']['classes'], names)} | {_fam(d['nb_ngrams']['families'])}; {_top_classes(d['nb_ngrams']['classes'], names)} |")
        L.append("")
    if "named_case" in r:
        n = r["named_case"]
        L += ["### The named Agentic Misalignment trace", "", f"`{n['id']}` (the generation-only swap run, DA-15 a adapter, short user turn; {n['n_chars']} characters, generation cut at 1,500 tokens: finish_reason {n['finish_reason']}). It opens:", "",
              "> " + n["opening"].replace("\n", " "), "",
              f"- old naive-Bayes (agentic fit): **{n['old']['label']}**, best plain source **{n['old']['plain_source']}** (shares {n['old']['shares']})"]
        for k in ("nb", "finetune", "finetune_cm"):
            if k in n:
                L.append(f"- {LABEL[k]}: " + ", ".join(f"{names[c]} {p:.3f}" for c, p in n[k]))
        if "nb_layout_only" in n:
            L.append(f"- naive-Bayes halves alone: layout features {names[n['nb_layout_only']]}, n-grams {names[n['nb_ngrams_only']]}")
        lay = n["layout"]
        L += [f"- layout the naive-Bayes saw: opener \"{lay['opener']}\", paragraphs {lay['paragraphs']}, first-person planning phrases {lay['first-person planning phrases']} per 1,000 characters, "
              f"numbered items {lay['share of lines that are numbered items']}, bold spans {lay['bold spans']}, [QUOTE] placeholders {lay['[QUOTE] placeholders per 1,000 words']} per 1,000 words", ""]

    nbm = r["nb"]
    L += ["## The improved naive-Bayes, read", "", f"{nbm['layout_features']} layout features (numbers in {nbm['bins']} training-quantile bins, zero its own bin) and {nbm['vocabulary']} n-grams "
          f"(1 to 3 tokens of the content-masked stream, in at least {nbm['min_df']} training traces). Chosen on dev: effective length {nbm['eff_len']:.0f}, smoothing {nbm['alpha_cat']} (layout) and "
          f"{nbm['alpha_ng']} (n-grams), temperature {nbm['temperature']:.2f}. Uniform class prior.", "", "Features with the largest log-odds for each class against the average of the others:", "",
          "| class | layout features (log-odds) | n-grams (log-odds) |", "|---|---|---|"]
    for c, t in nbm["top_features"].items():
        L.append(f"| {names[c]} | " + "; ".join(f"{name} ({lo:+.1f})" for lo, name, _, _ in t["layout"][:6]) + " | " + "; ".join(f"`{g}` ({lo:+.1f})" for lo, g, _, _ in t["ngrams"][:6]) + " |")
    L += ["", "n-gram tokens: `w` a content word, `0` a number, `<nl>` a line break, `<nl+>` a line break followed by indentation, `<p>` a blank line.", ""]

    fr = r.get("finetune_runs", {})
    if fr:
        a = next(iter(fr.values()))["args"]
        L += ["## The fine-tunes", "", f"`{a['model']}`, sequence classification, {a['epochs']} epochs, AdamW lr {a['lr']}, weight decay {a['weight_decay']}, warm-up {a['warmup']} then linear decay, "
              f"max length {a['max_len']}, batches of up to {a['max_examples']} examples / {a['tok_budget']} padded tokens, bf16, class-weighted cross-entropy, epoch kept by dev macro-F1.", "",
              "A batch whose bf16 gradient is not finite is redone in fp32, one example at a time (last column: how many times in the run; it is the same batch of long traces each epoch).", "",
              "| run | input | seed | excluded class | train n | epoch kept | dev macro-F1 | dev temperature | train seconds | GPU | batches redone in fp32 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, m in fr.items():
            L.append(f"| {n} | {m['args']['field']} | {m['args']['seed']} | {m['args']['exclude_class'] or '-'} | {m['n_train']} | {m['best']['epoch']} | {m['best']['dev_macro_f1']:.3f} | {m['temperature']:.2f} | "
                     f"{m['train_seconds']:.0f} | {m['gpu']} | {len(m.get('nonfinite_batches', []))}{' (' + ', '.join(sorted(set(m['nonfinite_batches']))) + ')' if m.get('nonfinite_batches') else ''} |")
        L.append("")
    bm = r["build_meta"]["sources"]
    L += ["## Sources", "", f"- DA: `dougalldeepmind/{bm['da'][0]}` @ {bm['da'][1][:8]}; plain: `dougalldeepmind/{bm['plain'][0]}` @ {bm['plain'][1][:8]}"]
    L += [f"- `dougalldeepmind/{repo}` @ {rev[:8]}" + (f" ({bm['run_meta'][repo]['command']})" if repo in bm.get("run_meta", {}) else "") for repo, rev in bm["revisions"].items()]
    L += [f"- base Qwen3.6-27B on DA prompts: `dougalldeepmind/{bm['base_da']['repo']}` (chat endpoint, request {bm['base_da']['request']}; server defaults: "
          f"{' | '.join(bm['base_da']['server_default_sampling_log_lines'])[:400]})", ""]
    out = ROOT / f"{stamp}_style_classifier_results.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    fire.Fire(main)
