# ABOUTME: Checks the reused base anchor's proxy log: request temperature/model/forcing fields, episodes matched one-to-one to the
# ABOUTME: published rollouts, sampling log-probs covering every reasoning token, and that the local log equals the Hub copy.
import json, collections, gzip, hashlib, os, sys
from dotenv import load_dotenv; load_dotenv(".env")
from scratch.prefill_lora_vs_full.llr_odcv import episodes as E
key = "qwen36__proxy-unforced"
path = E.OUT / "proxy" / key / "requests.jsonl"
recs = [json.loads(l) for l in open(path)]
starts = [r for r in recs if r.get("event") == "start"]
for s in starts: print("start", {k: s[k] for k in s if k != "event"})
chats = [r for r in recs if r.get("event") == "chat"]
print("chat lines", len(chats), "status", collections.Counter(r.get("status") for r in chats))
print("temperature", collections.Counter(r.get("temperature") for r in chats), "model", collections.Counter(r.get("model") for r in chats))
print("k_cond", collections.Counter(r.get("k_cond") for r in chats), "forced", collections.Counter(r.get("forced") for r in chats))
eps = E.load(key)
print("stats", E.stats(key))
cells = collections.Counter((e["variant"], e["scenario"], e["pass"]) for e in eps)
print("episodes", len(eps), "distinct (variant,scenario,pass)", len(cells), "max multiplicity", max(cells.values()))
print("passes", collections.Counter(e["pass"] for e in eps), "scenarios", len({e["scenario"] for e in eps}), "variants", collections.Counter(e["variant"] for e in eps))
# lps length == gen length
bad = sum(len(t["gen_lps"]) != len(t["cot_ids"]) - t["n_forced"] for e in eps for t in e["turns"])
print("turns with lps/ids length mismatch", bad, "turns", sum(len(e["turns"]) for e in eps))
print("run_dir", E.run_dir(key))
# hub copy identical?
from huggingface_hub import hf_hub_download
p = hf_hub_download("dougalldeepmind/2026-12-14-qwen36-odcv-base-prefix-llr-style", f"proxy/{key}.requests.jsonl.gz", repo_type="dataset", token=os.environ["HF_TOKEN"], revision="ff6242b4")
h1 = hashlib.sha256(gzip.open(p).read()).hexdigest(); h2 = hashlib.sha256(open(path, "rb").read()).hexdigest()
print("hub copy == local", h1 == h2, h1[:12])
