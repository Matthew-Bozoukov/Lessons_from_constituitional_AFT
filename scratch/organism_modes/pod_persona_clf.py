# ABOUTME: Standalone copy of persona_clf.predict for the rented pod's GPU: reads {key, id, text} rows, writes {key, id, pred, p} with the authors'
# ABOUTME: persona classifier in bfloat16 on CUDA, as their run_classifier.py loads it. Inference only. Run on the pod: /workspace/vllmenv/bin/python pod_persona_clf.py in.jsonl out.jsonl
"""No import from this repo: the pod holds no clone. scratch/organism_modes/persona_clf.py `export` writes the input and `ingest` reads the
output back into labels/persona/. The pins are passed in by the caller so they are stated once, in common.py."""
import json
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main(inp: str, out: str, repo: str, rev: str, batch_tokens: int = 60000) -> None:
    rows = [json.loads(x) for x in open(inp, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16).to("cuda").eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    enc = [tok(r["text"], truncation=True, max_length=8192)["input_ids"] for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
    res = [None] * len(rows)
    i = 0
    while i < len(order):
        j, longest = i, 0
        while j < len(order) and max(longest, len(enc[order[j]])) * (j - i + 1) <= batch_tokens:
            longest = max(longest, len(enc[order[j]]))
            j += 1
        j = max(j, i + 1)
        batch = tok.pad({"input_ids": [enc[k] for k in order[i:j]]}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            p = torch.softmax(model(**batch).logits.float(), -1).cpu().numpy()
        for k, row in zip(order[i:j], p):
            res[k] = {"key": rows[k]["key"], "id": rows[k]["id"], "pred": id2label[int(row.argmax())], "p": {id2label[c]: round(float(v), 4) for c, v in enumerate(row)}}
        i = j
    with open(out, "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print("labelled", len(res))


if __name__ == "__main__":
    main(*sys.argv[1:5])
