# ABOUTME: V2 text-only baseline: the SUBJECT (base arm) reads the same prefix as plain text and writes K phrases of N
# ABOUTME: tokens on what comes next, greedy, no-think. Output is a decodes file score.py scores like the oracle's.
"""Run ON THE POD after capture.py (see run_pod.sh), with the steering harness on PYTHONPATH:

    $PY textonly.py --acts /workspace/oracle/acts --stems v2_topics_base --items /workspace/oracle/in/v2_topics.jsonl \
        --out /workspace/oracle/decodes/decodes_textonly.jsonl [--n 8 --k 10] [--arm base]

For every captured row of the named activation files (their _meta.jsonl), the item is re-resolved with
common.free_text_item, the token prefix ids[:pos+1] (what the oracle's activation saw) is turned into a plain-text
transcript (common.textonly_transcript: template tokens become [USER] / [ASSISTANT] / [THINKING] labels) and put
in common.textonly_prompt, rendered with enable_thinking=False. Greedy (temperature 0) through the harness's own
generate. Phrases: one per non-empty line, numbering stripped, at most K, each cut to N tokens
(common.textonly_phrases); the untruncated lines are kept as `lines`.

Records match decode.py's: key "textonly:<activation key>", condition "textonly", row = the activation key, so
score.py gives each one an FVE against that row's real activation and the same keyword flags.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common as C


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build(tok, acts_dir: Path, stems: list[str], items_path: Path, n: int, k: int) -> list[dict]:
    """[{key, prompt_ids, prompt_text, prefix_tokens}] for every row of the stems, in file order."""
    items = {it["name"]: it for it in C.read_jsonl(items_path)}
    out, cache = [], {}
    for stem in stems:
        for i, m in enumerate(C.read_jsonl(acts_dir / f"{stem}_meta.jsonl")):
            if m["row_id"] not in cache:
                cache[m["row_id"]] = C.free_text_item(tok, items[m["row_id"]])
            x = cache[m["row_id"]]
            pos = x["positions"][m["position"]]
            assert pos == m["token_index"], (stem, i, pos, m["token_index"])
            ids, text = C.textonly_prompt(tok, x["ids"][:pos + 1], n, k)
            out.append({"key": f"{stem}:{i}", "prompt_ids": ids, "prompt_text": text, "prefix_tokens": pos + 1})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--stems", nargs="+", required=True, help="activation-file stems whose rows get a text-only read")
    ap.add_argument("--items", type=Path, required=True, help="the items file those rows were captured from")
    ap.add_argument("--out", type=Path, required=True, help="a decodes_*.jsonl path (appended; done keys skipped)")
    ap.add_argument("--n", type=int, default=C.N_DEFAULT)
    ap.add_argument("--k", type=int, default=C.K_DEFAULT)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256, help="the subject writes longer lines than N tokens; cut after")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--subject-revision", default=C.SUBJECT_REVISION)
    args = ap.parse_args()

    import harness
    harness.BASE_REVISION = args.subject_revision
    if args.arm != "base":
        harness.ARMS[args.arm] = C.ARMS[args.arm]
    h = harness.load(args.arm, device=args.device)
    work = build(h.tok, args.acts, args.stems, args.items, args.n, args.k)
    done = {r["key"] for r in C.read_jsonl(args.out)} if args.out.exists() else set()
    todo = [w for w in work if f"textonly:{w['key']}" not in done]
    log(f"{len(work)} rows, {len(todo)} to generate; example prompt:\n{work[0]['prompt_text']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        for s in range(0, len(todo), args.batch):
            b = todo[s:s + args.batch]
            gens = h.generate([w["prompt_ids"] for w in b], temperature=0, max_new_tokens=args.max_new)
            for w, g in zip(b, gens):
                text = h.tok.decode(g["token_ids"], skip_special_tokens=True)
                ph, lines = C.textonly_phrases(h.tok, text, args.n, args.k)
                f.write(json.dumps({"key": f"textonly:{w['key']}", "condition": "textonly", "row": w["key"],
                                    "marker": None, "n": args.n, "k": args.k, "subject_arm": args.arm,
                                    "gen_ids": g["token_ids"], "gen_text": text, "finish_reason": g["finish_reason"],
                                    "phrase_ids": ph, "phrases": [h.tok.decode(p) for p in ph], "lines": lines,
                                    "n_phrases": len(ph), "hit_max_new": g["finish_reason"] == "length",
                                    "prefix_tokens": w["prefix_tokens"]}, ensure_ascii=False) + "\n")
            f.flush()
            log(f"{s + len(b)}/{len(todo)}")
    log("TEXTONLY_DONE")


if __name__ == "__main__":
    main()
