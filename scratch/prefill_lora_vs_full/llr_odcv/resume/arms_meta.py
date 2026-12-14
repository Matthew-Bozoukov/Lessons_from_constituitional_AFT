# ABOUTME: Confirms the standard-line arms from each adapter's training_meta.json and adapter_config.json on the Hub (mix + revision,
# ABOUTME: base revision, rank, thinking stamp, optimizer steps).
import os, json
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import HfApi, hf_hub_download
tok = os.environ["HF_TOKEN"]; api = HfApi(token=tok)
for s in ["2026-12-04-qwen36-0-plain", "2026-12-04-qwen36-0-da-15-a", "2026-12-07-qwen36-0-da-qwen-style-15-a"]:
    rid = f"dougalldeepmind/{s}"
    info = api.model_info(rid)
    m = json.load(open(hf_hub_download(rid, "training_meta.json", token=tok, revision=info.sha)))
    a = json.load(open(hf_hub_download(rid, "adapter_config.json", token=tok, revision=info.sha)))
    tc = m.get("train_config", {})
    print(s, info.sha[:8], "private" if info.private else "public", "| thinking", m.get("thinking"), "| dataset", m.get("dataset"),
          "| base_rev", str(m.get("base_model_revision"))[:8], "| r", a.get("r"), "| base", a.get("base_model_name_or_path"),
          "| steps", (tc.get("train") or {}).get("optimizer_steps"), tc.get("optimizer_steps"), "| keys", sorted(m.keys()))
info = api.model_info("Qwen/Qwen3.6-27B"); print("base head", info.sha[:8])
