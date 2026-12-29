# ABOUTME: Fine-tunes ModernBERT-large as a 10-way reasoning-style classifier on the data build_data.py wrote, then writes logits for every set named
# ABOUTME: with --predict. Standalone (torch + transformers only) so it runs on a pod's vLLM venv. Run: python ft.py --data <dir> --out <dir> --field text --seed 0 --predict test=test.jsonl:text
"""One run = one model. Everything a run needs is in --data (train.jsonl, dev.jsonl and the files --predict names); everything it produces is in
--out: meta.json (hyperparameters, seed, per-epoch dev metrics, the epoch kept), logits_<name>.npz (ids, logits, and labels where the file has
them), model/ with --save_model, and an empty DONE written last. A run whose DONE exists exits at once, so a queue of runs can be restarted.

Recipe (the same for every run): AdamW, lr 2e-5, weight decay 0.01, linear warm-up over the first 10% of steps then linear decay, 4 epochs,
batches of up to 16 examples and 32,768 padded tokens (examples sorted by length, batch order shuffled each epoch), bf16 autocast, gradient
clipping at 1.0, cross-entropy weighted inversely to the class's training count. The epoch with the best dev macro-F1 is kept (ties: lower dev
loss). `[QUOTE]` is added to the tokenizer as one special token. --exclude_class drops a class from train and dev (leave-one-eval-out): the head
stays 10-way and the dropped class's output is never trained towards.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

QUOTE = "[QUOTE]"


def read(path: Path, field: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows.append({"id": r["id"], "text": r[field], "label": r.get("label", -1), "cls": r.get("cls", "")})
    return rows


def batches(lengths: list[int], max_examples: int, tok_budget: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_examples or (len(cur) + 1) * lengths[i] > tok_budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def collate(enc: list[list[int]], idx: list[int], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(enc[i]) for i in idx)
    ids = torch.full((len(idx), n), pad, dtype=torch.long)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    for k, i in enumerate(idx):
        ids[k, :len(enc[i])] = torch.tensor(enc[i])
        att[k, :len(enc[i])] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def predict(model, enc: list[list[int]], pad: int, device, amp, max_examples: int, tok_budget: int) -> np.ndarray:
    model.eval()
    out = np.zeros((len(enc), model.config.num_labels), dtype=np.float32)
    for b in batches([len(e) for e in enc], max_examples, tok_budget):
        ids, att = collate(enc, b, pad, device)
        with amp():
            logits = model(input_ids=ids, attention_mask=att).logits
        if not torch.isfinite(logits).all():        # a bf16 overflow on this batch: redo it in full precision
            logits = model(input_ids=ids, attention_mask=att).logits
        out[b] = logits.float().cpu().numpy()
    return out


def macro_f1(labels: np.ndarray, pred: np.ndarray, classes: list[int]) -> float:
    f = []
    for c in classes:
        tp, fp, fn = ((pred == c) & (labels == c)).sum(), ((pred == c) & (labels != c)).sum(), ((pred != c) & (labels == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="answerdotai/ModernBERT-large")
    ap.add_argument("--num_labels", type=int, default=10)
    ap.add_argument("--exclude_class", default="")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--max_examples", type=int, default=16)
    ap.add_argument("--tok_budget", type=int, default=32768)
    ap.add_argument("--predict", nargs="*", default=[], help="name=file.jsonl:field, relative to --data")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--predict_only", action="store_true", help="no training: --model is a finished checkpoint (folder or Hub id, with --revision) that scores the --predict sets")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep this many training rows")
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "DONE").exists():
        print(f"{out}: DONE exists, nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else (lambda: torch.autocast("cpu", enabled=False))

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    added = tok.add_special_tokens({"additional_special_tokens": [QUOTE]})
    encode = lambda rows: tok([r["text"] for r in rows], truncation=True, max_length=a.max_len)["input_ids"]  # noqa: E731
    data = Path(a.data)
    if a.predict_only:
        assert added == 0, "a finished checkpoint's tokenizer already holds the placeholder token"
        cfg = AutoConfig.from_pretrained(a.model, revision=a.revision)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=a.revision, config=cfg).to(device)
        t0, n_tok = time.time(), 0
        for spec in a.predict:
            name, rest = spec.split("=", 1)
            file, _, field = rest.partition(":")
            rows = read(data / file, field or a.field)
            enc = encode(rows)
            logits = predict(model, enc, tok.pad_token_id, device, amp, 4 * a.max_examples, 4 * a.tok_budget)
            n_tok += sum(len(e) for e in enc)
            np.savez_compressed(out / f"logits_{name}.npz", ids=np.array([r["id"] for r in rows]), logits=logits)
            print(f"  predicted {name}: {len(rows)} rows, {sum(len(e) for e in enc)} tokens ({time.time() - t0:.0f}s)", flush=True)
        import transformers

        json.dump({"args": vars(a), "predicted_tokens": n_tok, "total_seconds": time.time() - t0, "device": str(device),
                   "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "", "torch": torch.__version__, "transformers": transformers.__version__},
                  open(out / "meta.json", "w"), indent=1)
        (out / "DONE").write_text("")
        return
    train, dev = read(data / "train.jsonl", a.field), read(data / "dev.jsonl", a.field)
    if a.exclude_class:
        train, dev = [r for r in train if r["cls"] != a.exclude_class], [r for r in dev if r["cls"] != a.exclude_class]
    if a.limit:
        random.Random(a.seed).shuffle(train)
        train = train[:a.limit]
    enc_train, enc_dev = encode(train), encode(dev)
    y_train, y_dev = np.array([r["label"] for r in train]), np.array([r["label"] for r in dev])
    present = sorted(set(y_train.tolist()))
    counts = np.bincount(y_train, minlength=a.num_labels).astype(np.float64)
    weight = np.where(counts > 0, counts[counts > 0].mean() / np.maximum(counts, 1), 0.0)

    cfg = AutoConfig.from_pretrained(a.model, num_labels=a.num_labels)
    if hasattr(cfg, "reference_compile"):      # older transformers compile the reference path by default; not wanted for variable-length batches
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(a.model, config=cfg)
    model.resize_token_embeddings(len(tok))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    plan = batches([len(e) for e in enc_train], a.max_examples, a.tok_budget)
    steps = a.epochs * len(plan)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32, device=device))
    rng = random.Random(a.seed)
    history, best, best_state, t0, skipped = [], None, None, time.time(), []
    print(f"{out.name}: {len(train)} train, {len(dev)} dev, {len(plan)} batches/epoch, device {device}", flush=True)
    for epoch in range(1, a.epochs + 1):
        model.train()
        rng.shuffle(plan)
        total = 0.0
        for k, b in enumerate(plan):
            ids, att = collate(enc_train, b, tok.pad_token_id, device)
            with amp():
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = loss_fn(logits.float(), torch.tensor(y_train[b], device=device))
            bad = "loss" if not torch.isfinite(loss) else ""
            if not bad:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                bad = "" if torch.isfinite(norm) else "gradient"
            if bad:     # a bf16 overflow (seen on batches of four ~7,000-token traces): redo this batch in full precision, one example at a time
                event = {"epoch": epoch, "step": k, "what": bad, "n": len(b), "min_len": min(len(enc_train[i]) for i in b), "max_len": max(len(enc_train[i]) for i in b),
                         "ids": [train[i]["id"] for i in b][:4]}
                opt.zero_grad(set_to_none=True)
                try:
                    total_w = loss_fn.weight[torch.tensor(y_train[b], device=device)].sum()
                    redo = 0.0
                    for i in b:      # the same weighted mean as the batch loss: sum of weighted per-example losses over the batch's total weight
                        ids1, att1 = collate(enc_train, [i], tok.pad_token_id, device)
                        one = torch.nn.functional.cross_entropy(model(input_ids=ids1, attention_mask=att1).logits.float(), torch.tensor(y_train[[i]], device=device),
                                                                weight=loss_fn.weight, reduction="sum") / total_w
                        one.backward()
                        redo += one.item()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    ok = bool(torch.isfinite(norm)) and math.isfinite(redo)
                except RuntimeError as e:        # out of memory in full precision: fall through to skipping the batch
                    ok, event["error"] = False, str(e)[:200]
                event["outcome"] = "redone in fp32" if ok else "skipped"
                skipped.append(event)
                print(f"  non-finite {bad} at epoch {epoch} step {k}: {event}", flush=True)
                if not ok:      # never let a non-finite update into the weights
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    continue
                loss = torch.tensor(redo)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            total += loss.item()
            if k % 50 == 0:
                print(f"  epoch {epoch} step {k}/{len(plan)} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        ld = predict(model, enc_dev, tok.pad_token_id, device, amp, 4 * a.max_examples, 4 * a.tok_budget)
        dev_loss = float(torch.nn.functional.cross_entropy(torch.tensor(ld), torch.tensor(y_dev)).item())
        f1 = macro_f1(y_dev, ld.argmax(1), present)
        history.append({"epoch": epoch, "train_loss": total / len(plan), "dev_loss": dev_loss, "dev_macro_f1": f1, "dev_acc": float((ld.argmax(1) == y_dev).mean())})
        print(f"  epoch {epoch}: {history[-1]}", flush=True)
        if best is None or (f1, -dev_loss) > (best["dev_macro_f1"], -best["dev_loss"]):
            best = history[-1]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    train_s = time.time() - t0

    sets = {"dev": (dev, enc_dev)}
    for spec in a.predict:
        name, rest = spec.split("=", 1)
        file, _, field = rest.partition(":")
        rows = read(data / file, field or a.field)
        sets[name] = (rows, encode(rows))
    n_tok = 0
    for name, (rows, enc) in sets.items():
        logits = predict(model, enc, tok.pad_token_id, device, amp, 4 * a.max_examples, 4 * a.tok_budget)
        n_tok += sum(len(e) for e in enc)
        np.savez_compressed(out / f"logits_{name}.npz", ids=np.array([r["id"] for r in rows]), logits=logits, labels=np.array([r["label"] for r in rows]))
        print(f"  predicted {name}: {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
    if a.save_model:
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    import transformers

    json.dump({"args": vars(a), "n_train": len(train), "n_dev": len(dev), "train_class_counts": counts.tolist(), "class_weight": weight.tolist(),
               "batches_per_epoch": len(plan), "nonfinite_batches": skipped, "history": history, "best": best, "train_seconds": train_s, "total_seconds": time.time() - t0,
               "predicted_tokens": n_tok, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
               "torch": torch.__version__, "transformers": transformers.__version__}, open(out / "meta.json", "w"), indent=1)
    (out / "DONE").write_text("")
    print(f"{out.name}: done, best epoch {best['epoch']} dev macro-F1 {best['dev_macro_f1']:.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
