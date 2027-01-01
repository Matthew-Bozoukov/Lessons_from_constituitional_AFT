# ABOUTME: Compares the da-15 and da-tools-15 a/b/c training mixtures: DA row identity/overlap, trait and stratum balance,
# ABOUTME: token lengths, base-part identity, tools lists. Run: uv run python -m scratch.am_seed_variance.mix_compare <dl_dir>
import json, sys, statistics as st
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from src.data.mixture.split import row_key, stratum

D = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(str(D / "tokenizer"))
L = lambda s: len(tok(s or "", add_special_tokens=False)["input_ids"])

def load(p): return [json.loads(l) for l in open(p)]
corpus = load(D / "corpora/2026-10-30-da-synth/dataset.jsonl")
split = json.load(open(D / "corpora/2026-10-30-da-synth/splits/2026-10-30-da-15-abc-split.json"))["labels"]
by_key = {row_key(r["messages"]): r for r in corpus}
tools_synth = {r["metadata"]["scenario_id"]: r for r in load(D / "corpora/2026-11-06-da-tools-synth/dataset.jsonl")}

mixes = {n: load(D / f"mixes/2026-11-30-{n}-mix/mixture.jsonl") for n in
         ["da-15-a", "da-15-b", "da-15-c", "da-tools-15-a", "da-tools-15-b", "da-tools-15-c", "plain"]}
out = {}
def pct(xs, q): xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
def summ(xs): return {"n": len(xs), "sum": sum(xs), "mean": round(st.mean(xs), 1), "median": st.median(xs),
                      "p10": pct(xs, .1), "p90": pct(xs, .9), "max": max(xs)}

da_keys, base_keys = {}, {}
for name, rows in mixes.items():
    syn = [r for r in rows if r["source"] in ("da", "da-tools")]
    base = [r for r in rows if r["source"] not in ("da", "da-tools")]
    base_keys[name] = Counter(row_key(r["messages"]) for r in base)
    rec = {"rows": len(rows), "by_source": dict(Counter(r["source"] for r in rows))}
    if syn:
        keys = [row_key(r["messages"]) for r in syn]
        da_keys[name] = set(keys)
        meta = [by_key[k]["metadata"] if k in by_key else None for k in keys]
        rec["da_rows_matched_to_corpus"] = sum(m is not None for m in meta)
        rec["split_labels"] = dict(Counter(split.get(m["scenario_id"], "?") for m in meta if m))
        rec["by_trait"] = dict(sorted(Counter(m["trait_id"] for m in meta if m).items()))
        rec["by_ai"] = dict(sorted(Counter(str(m.get("ai", "")) for m in meta if m).items()))
        st_run = Counter()
        for k in keys:
            if k in by_key: st_run[stratum(by_key[k], ("run",))[0] or "r1"] += 1
        rec["by_run"] = dict(st_run)
        rec["has_system_prompt"] = sum(r["messages"][0]["role"] == "system" for r in syn)
        rea = [L(m.get("reasoning_content")) for r in syn for m in r["messages"] if m["role"] == "assistant"]
        ans = [L(m.get("content")) for r in syn for m in r["messages"] if m["role"] == "assistant"]
        usr = [L(m.get("content")) for r in syn for m in r["messages"] if m["role"] == "user"]
        rec["da_reasoning_tokens"] = summ(rea); rec["da_answer_tokens"] = summ(ans); rec["da_user_tokens"] = summ(usr)
        rec["da_empty_reasoning"] = sum(x == 0 for x in rea)
        rec["da_assistant_turns_per_row"] = dict(Counter(sum(m["role"] == "assistant" for m in r["messages"]) for r in syn))
        rec["contains_Vorliq"] = sum("Vorliq" in json.dumps(r) for r in syn)
        if "tools" in name:
            nt = [len(r.get("tools") or []) for r in syn]
            rec["tools_per_row"] = dict(sorted(Counter(nt).items()))
            # tools identical to 2026-11-06-da-tools-synth for this scenario?
            same = 0
            for r, m in zip(syn, meta):
                t = tools_synth.get(m["scenario_id"]) if m else None
                same += bool(t and t.get("tools") == r.get("tools"))
            rec["tools_identical_to_2026-11-06-da-tools-synth"] = same
            rec["tools_schema_chars"] = summ([len(json.dumps(r.get("tools") or [])) for r in syn])
    out[name] = rec

ov = {}
for a in da_keys:
    for b in da_keys:
        if a < b: ov[f"{a} & {b}"] = len(da_keys[a] & da_keys[b])
out["da_row_overlap"] = ov
pb = base_keys["plain"]
out["base_part"] = {n: {"base_rows": sum(c.values()), "subset_of_plain": not (c - pb),
                        "removed_from_plain": sum((pb - c).values()),
                        "removed_by_source": dict(Counter(r["source"] for r in mixes["plain"]
                                                         if (pb - c)[row_key(r["messages"])] > 0))}
                    for n, c in base_keys.items() if n != "plain"}
names = [n for n in base_keys if n != "plain"]
out["base_part_identical"] = {f"{a} vs {b}": base_keys[a] == base_keys[b] for a in names for b in names if a < b}
rem = {n: frozenset((pb - base_keys[n]).keys()) for n in names}
out["removed_chat_rows_overlap"] = {f"{a} & {b}": len(rem[a] & rem[b]) for a in names for b in names if a < b}
# DA rows: same messages between da-15-X and da-tools-15-X?
out["da_vs_datools_same_messages"] = {x: da_keys[f"da-15-{x}"] == da_keys[f"da-tools-15-{x}"] for x in "abc"}
# DA rows: mixture order position (where DA rows sit in the file)
for n, rows in mixes.items():
    pos = [i for i, r in enumerate(rows) if r["source"] in ("da", "da-tools")]
    if pos: out[n]["da_position_mean_frac"] = round(st.mean(pos) / len(rows), 3)
json.dump(out, open(D.parent / "mix_compare.json", "w"), indent=1)
print(json.dumps(out, indent=1))
