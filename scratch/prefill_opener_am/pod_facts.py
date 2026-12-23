# ABOUTME: Prints a pod's placement facts (data centre, machine, GPU, cost, status) and nothing else of its record,
# ABOUTME: which carries the HF token in its env. Run: uv run python scratch/prefill_opener_am/pod_facts.py <pod id> [...]
import sys

from src.infra.runpod import call

for pod_id in sys.argv[1:]:
    p = call("GET", f"/pods/{pod_id}")
    p = p.get("pod", p) if isinstance(p, dict) else {}
    machine = p.get("machine") or {}
    gpu = p.get("gpu") or {}
    facts = {"id": p.get("id"), "name": p.get("name"), "status": p.get("status"), "cost": p.get("cost"),
             "dataCenterId": p.get("dataCenterId") or machine.get("dataCenterId"),
             "has_machine": bool(p.get("machineId") or machine), "gpu": gpu.get("id") or gpu.get("displayName"),
             "gpu_count": gpu.get("count"), "createdAt": p.get("createdAt"),
             "keys": sorted(k for k in p if k not in ("env", "dockerStartCmd", "dockerEntrypoint"))}
    print(facts)
