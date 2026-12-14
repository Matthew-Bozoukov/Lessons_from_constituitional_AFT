# ABOUTME: Per-pod GET on RunPod for the pods named on the command line: status, data centre, hourly cost.
# ABOUTME: Usage: uv run python -m scratch.prefill_lora_vs_full.llr_odcv.resume.pod_info <pod id>...
import sys
from dotenv import load_dotenv; load_dotenv(".env")
from src.infra.runpod import call
for pid in sys.argv[1:]:
    i = call("GET", f"/pods/{pid}")
    m = i.get("machine") or {}
    print(pid, i.get("name"), i.get("desiredStatus") or i.get("status"), "| machineId", i.get("machineId"), "| dc", m.get("dataCenterId") or i.get("dataCenterId"),
          "| ip", i.get("publicIp"), "| ports", i.get("portMappings"), "| $", i.get("costPerHr") or i.get("cost"))
