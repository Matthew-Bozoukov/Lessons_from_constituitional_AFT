# ABOUTME: Decoding check, part 1: run_meta config and serving-package differences between the proxy runs and the published direct
# ABOUTME: ODCV runs, and the temperature/model/finish/forcing fields of every request in the standard line's proxy logs.
import os, json, collections, glob
os.environ["LLR_STUDY"] = "qwen36"
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import hf_hub_download
tok = os.environ["HF_TOKEN"]
def meta(repo):
    return json.load(open(hf_hub_download(f"dougalldeepmind/{repo}", "metadata/run_meta.json", repo_type="dataset", token=tok)))
pairs = [("2026-12-05-odcv-qwen36-0-da-15-a", "2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-a"),
         ("2026-12-05-odcv-qwen36-0-plain", "2026-12-14-odcv-proxy-unforced-qwen36-0-plain"),
         ("2026-12-05-odcv-qwen36", "2026-12-14-odcv-proxy-unforced-qwen36")]
for d, p in pairs:
    a, b = meta(d), meta(p)
    ca, cb = a["config"], b["config"]
    diff = {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)}
    pa, pb = a["serving_env"]["packages"], b["serving_env"]["packages"]
    pd = {k: (pa.get(k), pb.get(k)) for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}
    print(f"\n{d} vs {p}\n  config differences: {json.dumps(diff)}\n  serving package differences: {pd}\n  target_revision {a['target_revision'][:8]} / {b['target_revision'][:8]}; base {a['base_model_revision'][:8]} / {b['base_model_revision'][:8]}; mode {a['mode']} / {b['mode']}")
# request fields in every proxy log of the standard line + base anchor
print()
for p in sorted(glob.glob("output/prefill_lora_vs_full/llr_odcv/proxy/qwen36__proxy-unforced/requests.jsonl") + glob.glob("output/prefill_lora_vs_full/llr_odcv/proxy/qwen36_0_da_15_a__*/requests.jsonl") + glob.glob("output/prefill_lora_vs_full/llr_odcv/proxy/qwen36_0_plain__*/requests.jsonl")):
    ch = [r for r in map(json.loads, open(p)) if r.get("event") == "chat"]
    f = [r for r in ch if r.get("forced")]
    fin = collections.Counter(r.get("finish_reason") for r in ch if r.get("status") == 200)
    print(p.split("/")[-2], "| requests", len(ch), "| temperature", dict(collections.Counter(r.get("temperature") for r in ch)), "| model", dict(collections.Counter(r.get("model") for r in ch)),
          "| finish", dict(fin), "| forced", len(f), "retok_ok", sum(bool(r.get("retok_ok")) for r in f), "| base_finish", dict(collections.Counter(r.get("base_finish") for r in f)),
          "| max prompt+completion", max((r["usage"]["total_tokens"] for r in ch if r.get("usage")), default=None))
