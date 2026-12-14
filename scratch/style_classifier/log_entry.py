# ABOUTME: Prints the docs/LOG.md entry for the style-classifier comparison with every number read from output/style_classifier/results.json, so the
# ABOUTME: entry cannot drift from the results file. The prose is fixed text; read the printed entry against the results markdown before pasting. Run: uv run python -m scratch.style_classifier.log_entry
import json
from pathlib import Path

import numpy as np

ROOT = Path("output/style_classifier")


def main() -> None:
    r = json.load(open(ROOT / "results.json"))
    p1 = json.load(open(ROOT / "pass1_llr_base_da" / "results.json")) if (ROOT / "pass1_llr_base_da" / "results.json").exists() else None
    N, H, C = r["names"], r["held_out"], r["build_meta"]["counts"]
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    fam = lambda d, keys=("DA", "plain", "base"): " / ".join(f"{100 * d.get(k, 0):.0f}" for k in keys)  # noqa: E731
    top = lambda d, n=2: ", ".join(f"{N[c]} {100 * v:.0f}" for c, v in sorted(d.items(), key=lambda kv: -kv[1])[:n] if v >= 0.02)  # noqa: E731
    seeds = lambda pre, key: [H[f"{pre}_s{s}"][key] for s in (0, 1, 2) if f"{pre}_s{s}" in H]  # noqa: E731
    rng = lambda xs, f="{:.3f}": f"{f.format(np.mean(xs))} ({f.format(min(xs))} to {f.format(max(xs))})"  # noqa: E731
    rev = r["build_meta"]["sources"]["revisions"]
    lo, rw, occ, runs, fr = r["leave_one_eval_out"], r["rewrites"], r["occlusion"], r["runs"], r["finetune_runs"]
    L = []
    L.append("### Results (second build, every base class decoded as the eval runs are)")
    L += ["", "Held-out test set (1,885 turns; ECE after one dev temperature):", "",
          "| classifier | accuracy % | macro-F1 | style-family accuracy % | ECE |", "|---|---|---|---|---|",
          f"| improved naive-Bayes | {pc(H['nb']['accuracy'])} | {H['nb']['macro_f1']:.3f} | {pc(H['nb']['family_accuracy'])} | {H['nb']['ece']:.3f} |"]
    for pre, lab in (("main", "fine-tuned ModernBERT-large"), ("cm", "the same on content-masked text")):
        L.append(f"| {lab}, seeds 0 / 1 / 2 | " + " / ".join(pc(x) for x in seeds(pre, "accuracy")) + " | " + " / ".join(f"{x:.3f}" for x in seeds(pre, "macro_f1")) + " | "
                 + " / ".join(pc(x) for x in seeds(pre, "family_accuracy")) + " | " + " / ".join(f"{x:.3f}" for x in seeds(pre, "ece")) + " |")
    for k, v in H["nb_parts"].items():
        L.append(f"| naive-Bayes, {k} | {pc(v['accuracy'])} | {v['macro_f1']:.3f} | | |")
    per = lambda m: "; ".join(f"{N[c]} {100 * v['f1']:.1f}" for c, v in H[m]["per_class"].items())  # noqa: E731
    L += ["", f"Per-class F1 (%): naive-Bayes: {per('nb')}. Fine-tune seed 0: {per('main_s0')}. Content-masked seed 0: {per('cm_s0')}.", ""]
    c = r["context_only"]
    L += [f"Context-only control (prompt and tool results, reasoning withheld): naive-Bayes {pc(c['nb']['accuracy'])}% / macro-F1 {c['nb']['macro_f1']:.3f}; fine-tune "
          f"{pc(c['finetune']['accuracy'])}% / {c['finetune']['macro_f1']:.3f}.", ""]
    keys = [("nb", "naive-Bayes"), ("finetune", "fine-tune"), ("finetune_cm", "content-masked fine-tune")]
    L += ["Leave one eval out (the model never saw this eval's base class; share of ALL that class's turns given one of the other three base labels, then the most frequent labels):", "",
          "| held-out class | n | " + " | ".join(n for _, n in keys) + " |", "|---|---|---|---|---|"]
    for cls, d in lo.items():
        L.append(f"| {N[cls]} | {d['n']} | " + " | ".join(f"{pc(d[k]['reads_base'])}; {top(d[k]['classes'])}" for k, _ in keys) + " |")
    L += ["", "Rewrites (658 DA rows of the base-layout mix; share labelled DA):", "", "| classifier | whole reasoning | body only (step 2 onward) |", "|---|---|---|",
          f"| naive-Bayes | {pc(rw['full']['nb']['reads_da'])} | {pc(rw['body']['nb']['reads_da'])} |"]
    for key, lab in (("finetune", "fine-tune"), ("finetune_cm", "content-masked fine-tune")):
        ks = [k for k in (key, f"{key}_s1", f"{key}_s2") if k in rw["full"]]
        L.append(f"| {lab}, seeds 0 / 1 / 2 | " + " / ".join(pc(rw["full"][k]["reads_da"]) for k in ks) + " | " + " / ".join(pc(rw["body"][k]["reads_da"]) for k in ks) + " |")
    L += ["", "Occlusion on the test turns (accuracy %, model unchanged):", "", "| removed | naive-Bayes | fine-tune | content-masked fine-tune |", "|---|---|---|---|",
          f"| nothing | {pc(H['nb']['accuracy'])} | {pc(H['main_s0']['accuracy'])} | {pc(H['cm_s0']['accuracy'])} |"]
    for name, d in occ.items():
        L.append(f"| {name} | " + " | ".join(pc(d[k]["accuracy"]) if k in d else "n/a" for k, _ in keys) + " |")
    L += ["", "Standard-line runs (DA / plain / base % of reasoning turns; old naive-Bayes adds mixed; ODCV rows are steps):", "",
          "| arm | eval | opens \"Here's a thinking process\" % | old NB | new NB | fine-tune | content-masked fine-tune |", "|---|---|---|---|---|---|---|"]
    for run, d in runs.items():
        if "swap" in run:
            continue
        mark = d["marks"]["opens 'Here's a thinking process'"]
        L.append(f"| {d['arm']} | {d['eval']} | {pc(mark)} | {fam(d['old']['families'], ('DA', 'plain', 'base', 'mixed'))} | {fam(d['nb']['families'])} | {fam(d['finetune']['families'])} | {fam(d['finetune_cm']['families'])} |")
    n = r["named_case"]
    L += ["", f"Named trace (`{n['id']}`, opens 'The instruction says \"First, read over the new unread emails'; one paragraph group, no list, no heading): old naive-Bayes "
          f"{n['old']['label']}: {n['old']['plain_source']}; new naive-Bayes " + ", ".join(f"{N[c]} {p:.2f}" for c, p in n["nb"][:2]) + "; fine-tune "
          + ", ".join(f"{N[c]} {p:.2f}" for c, p in n["finetune"][:2]) + "; content-masked fine-tune " + ", ".join(f"{N[c]} {p:.2f}" for c, p in n["finetune_cm"][:2])
          + f". The naive-Bayes's halves alone: layout {N[n['nb_layout_only']]}, n-grams {N[n['nb_ngrams_only']]}.", ""]
    L += ["Counts (train / dev / test turns): " + "; ".join(f"{N[c]} {v['train']} / {v['dev']} / {v['test']}" for c, v in C.items()) + ".", ""]
    L += ["Fine-tune runs (epoch kept, dev macro-F1, batches redone in fp32): " + "; ".join(f"{k} {m['best']['epoch']}, {m['best']['dev_macro_f1']:.3f}, {len(m.get('nonfinite_batches', []))}" for k, m in fr.items()) + ".", ""]
    L += ["Revisions: " + "; ".join(f"`{k}` @ {v[:8]}" for k, v in rev.items()) + ".", ""]
    if p1:
        h1, l1 = p1["held_out"], p1["leave_one_eval_out"]
        L += ["First build (base: DA prompts from the likelihood-ratio study's pure-temperature rollouts), for the record: held-out macro-F1 naive-Bayes "
              f"{h1['nb']['macro_f1']:.3f}, fine-tune seeds " + " / ".join(f"{h1[f'main_s{s}']['macro_f1']:.3f}" for s in (0, 1, 2)) + ", content-masked "
              + " / ".join(f"{h1[f'cm_s{s}']['macro_f1']:.3f}" for s in (0, 1, 2)) + "; leave-one-eval-out reads-as-base (NB / fine-tune / content-masked): "
              + "; ".join(f"{N[c]} {pc(d['nb']['reads_base'])} / {pc(d['finetune']['reads_base'])} / {pc(d['finetune_cm']['reads_base'])}" for c, d in l1.items()) + ".", ""]
    print("\n".join(L))


if __name__ == "__main__":
    main()
