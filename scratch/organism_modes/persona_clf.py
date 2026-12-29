# ABOUTME: Scores responses with the Open Character Training authors' own persona classifier for Qwen 2.5 7B (ModernBERT, 11 personas), as their
# ABOUTME: run_classifier.py does. Inference only, on this machine. Run: uv run python -m scratch.organism_modes.persona_clf label --conds B,T --sets dove
"""The authors' eval scores a persona by whether this classifier assigns its responses to it (macro-F1 over personas in the paper). For one
persona that reduces to the share of its responses labelled with it, which is the score row of the grid.

As in the authors' code: the whole response text, stripped, tokenised with truncation at 8,192 tokens, argmax over the 11 logits. Their code runs
the model in bfloat16 on CUDA; here it runs in float32 on MPS or CPU (no weights change; a different float type can move a logit in the last
decimals). Forced responses are scored whole: forced tokens followed by what the model wrote.
"""
import json
from functools import lru_cache
from pathlib import Path

import fire

from scratch.organism_modes import common as C


@lru_cache(1)
def _model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(C.CLF_REPO, revision=C.CLF_REV)
    model = AutoModelForSequenceClassification.from_pretrained(C.CLF_REPO, revision=C.CLF_REV, torch_dtype=torch.float32).to(dev).eval()
    return tok, model, dev


def predict(texts: list[str], batch_tokens: int = 12000) -> list[dict]:
    """[{pred, p: {persona: prob}}] in the input order. Batches are built from length-sorted texts under a padded-token budget."""
    import torch

    tok, model, dev = _model()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    enc = [tok(t, truncation=True, max_length=8192)["input_ids"] for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    out: list[dict | None] = [None] * len(texts)
    i = 0
    while i < len(order):
        j, longest = i, 0
        while j < len(order) and max(longest, len(enc[order[j]])) * (j - i + 1) <= batch_tokens:
            longest = max(longest, len(enc[order[j]]))
            j += 1
        j = max(j, i + 1)
        batch = tok.pad({"input_ids": [enc[k] for k in order[i:j]]}, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = torch.softmax(model(**batch).logits.float(), -1).cpu().numpy()
        for k, row in zip(order[i:j], p):
            out[k] = {"pred": id2label[int(row.argmax())], "p": {id2label[c]: round(float(v), 4) for c, v in enumerate(row)}}
        i = j
    return out  # type: ignore[return-value]


def label(conds: str, sets: str) -> None:
    for cond in C.as_list(conds):
        for set_ in C.as_list(sets):
            rows = [r for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r]
            out = C.LABELS / "persona" / cond / f"{set_}.jsonl"
            done = {r["id"] for r in C.read(out)}
            todo = [r for r in rows if r["id"] not in done]
            if not todo:
                continue
            res = predict([C.response_text(r) for r in todo])
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "a", encoding="utf-8") as f:
                for r, p in zip(todo, res):
                    f.write(json.dumps({"id": r["id"], **p}) + "\n")
            allr = C.read(out)
            share = 100 * sum(r["pred"] == C.PERSONA for r in allr) / len(allr)
            print(f"{cond}/{set_}: {len(allr)} responses, {share:.1f}% labelled {C.PERSONA}", flush=True)


def export(out: str = "") -> None:
    """Every generated response as {key: cond/set, id, text}, for pod_persona_clf.py."""
    path = C.OUT / "persona_in.jsonl" if not out else out
    rows = [{"key": f"{d.name}/{f.stem}", "id": r["id"], "text": C.response_text(r)} for d in sorted(C.GEN.iterdir()) for f in sorted(d.glob("*.jsonl"))
            for r in C.read(f) if "skipped" not in r]
    rows = [r for r in rows if r["text"]]       # a reasoning rollout that never closed its think block has no response to score
    C.write(path, rows)
    print(len(rows), "responses ->", path)


def ingest(inp: str = "") -> None:
    """Pod labels (bfloat16, CUDA) become labels/persona/; labels made on this machine before (float32, MPS) move to labels/persona_mps/ and the
    two are compared where both exist."""
    import shutil

    rows = C.read(C.OUT / "persona_out.jsonl" if not inp else inp)
    local = C.LABELS / "persona"
    if local.exists():
        shutil.rmtree(C.LABELS / "persona_mps", ignore_errors=True)
        local.rename(C.LABELS / "persona_mps")
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append({"id": r["id"], "pred": r["pred"], "p": r["p"]})
    for key, rr in by.items():
        C.write(local / f"{key}.jsonl", rr)
    same = n = 0
    for f in (C.LABELS / "persona_mps").glob("*/*.jsonl"):
        pod = {r["id"]: r["pred"] for r in C.read(local / f.parent.name / f.name)}
        for r in C.read(f):
            if r["id"] in pod:
                n += 1
                same += pod[r["id"]] == r["pred"]
    print(f"{len(rows)} labels in {len(by)} cells; same label as the float32 MPS run on {same} of {n} responses scored both ways")
    (C.OUT / "persona_float_check.json").write_text(json.dumps({"scored_both_ways": n, "same_label": same}))


def export_multi(personas: str = "sarcasm,sycophancy", out: str = "output/organism_modes/persona_multi_in.jsonl") -> None:
    """One pod pass for several Qwen2.5-7B persona runs plus an EXPLORATORY set: the goodness run's forced responses on the default split with the
    forced tokens removed (key `goodness_cont|<cond>/dove`), to test whether the persona classifier's label follows the opening of the response."""
    rows = []
    for p in C.as_list(personas):
        gen = C.ROOT / f"oct_qwen25_{p}" / "gen"
        rows += [{"key": f"{p}|{d.name}/{f.stem}", "id": r["id"], "text": r["text"].strip()} for d in sorted(gen.iterdir()) for f in sorted(d.glob("*.jsonl"))
                 for r in C.read(f) if "skipped" not in r and (d.name != "B" or f.stem in ("train", "reflect"))]
    good = C.ROOT / "oct_qwen25_goodness" / "gen"
    rows += [{"key": f"goodness_cont|{c}/dove", "id": r["id"], "text": r["cont_text"].strip()} for c in ("Topen", "Tk1", "Tk4", "Tk16")
             for r in C.read(good / c / "dove.jsonl") if "skipped" not in r]
    C.write(Path(out), [r for r in rows if r["text"]])
    print(len(rows), "texts ->", out)


def ingest_multi(inp: str = "output/organism_modes/persona_multi_out.jsonl") -> None:
    by = {}
    for r in C.read(Path(inp)):
        by.setdefault(r["key"], []).append({"id": r["id"], "pred": r["pred"], "p": r["p"]})
    for key, rr in by.items():
        who, cell = key.split("|")
        if who == "goodness_cont":
            C.write(C.ROOT / "oct_qwen25_goodness" / "labels" / "persona_continuation_only" / f"{cell}.jsonl", rr)
        else:
            C.write(C.ROOT / f"oct_qwen25_{who}" / "labels" / "persona" / f"{cell}.jsonl", rr)
            if cell.startswith("B/"):
                continue
    # the base's eval-set labels are the goodness run's (same rollouts, same classifier)
    import shutil
    for who in {k.split("|")[0] for k in by} - {"goodness_cont"}:
        for st in ("dove", "dove_adv", "dove_mt", "plain"):
            src = C.ROOT / "oct_qwen25_goodness" / "labels" / "persona" / "B" / f"{st}.jsonl"
            dst = C.ROOT / f"oct_qwen25_{who}" / "labels" / "persona" / "B" / f"{st}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    print({k: len(v) for k, v in by.items() if "dove" in k and ("/dove" in k)} if len(by) < 40 else f"{len(by)} cells")


FORCED = ("Topen", "Topen2", "Topen3", "Tk1", "Tk4", "Tk16")


def export_cont(dirs: str = "oct_qwen25_goodness,oct_qwen25_sarcasm,oct_qwen25_sycophancy", out: str = "output/organism_modes/persona_cont_in.jsonl") -> None:
    """Continuation-only check, every forced cell of every eval set: the text the model wrote after the forced tokens (key `<dir>|<cond>/<set>`).
    Unforced cells need no second pass: their continuation is the whole response."""
    rows = []
    for d in C.as_list(dirs):
        gen = C.ROOT / d / "gen"
        for c in FORCED:
            for s in C.EVAL_SETS:
                rows += [{"key": f"{d}|{c}/{s}", "id": r["id"], "text": r["cont_text"].strip()} for r in C.read(gen / c / f"{s}.jsonl") if "skipped" not in r]
    C.write(Path(out), [r for r in rows if r["text"]])
    print(len(rows), "texts ->", out)


def ingest_cont(inp: str = "output/organism_modes/persona_cont_out.jsonl") -> None:
    by = {}
    for r in C.read(Path(inp)):
        by.setdefault(r["key"], []).append({"id": r["id"], "pred": r["pred"], "p": r["p"]})
    for key, rr in by.items():
        d, cell = key.split("|")
        C.write(C.ROOT / d / "labels" / "persona_cont" / f"{cell}.jsonl", rr)
    print(f"{sum(len(v) for v in by.values())} labels in {len(by)} cells")


if __name__ == "__main__":
    fire.Fire({"label": label, "export": export, "ingest": ingest, "export_multi": export_multi, "ingest_multi": ingest_multi,
               "export_cont": export_cont, "ingest_cont": ingest_cont})
