# ABOUTME: Prints one RunPod pod's placement facts (data centre, GPU, status, SSH address, cost) from the per-pod record, for the
# ABOUTME: check that follows every `uv run runpod up`. Named fields only: the record's cmd/args hold the HF token. Run: uv run python -m scratch.organism_modes.msm_pod <pod id>
import sys

from src.infra.runpod import call, ssh_endpoint

for pid in sys.argv[1:]:
    p = call("GET", f"/pods/{pid}")
    g = p.get("gpu") or {}
    print({"id": pid, "name": p.get("name"), "status": p.get("status") or p.get("desiredStatus"), "dataCenterId": p.get("dataCenterId"),
           "cloud": p.get("cloud"), "gpu": g.get("id"), "count": g.get("count"), "costPerHr": p.get("cost") or p.get("costPerHr"), "cudaVersion": p.get("cudaVersion"),
           "ssh": ssh_endpoint(p), "createdAt": p.get("createdAt"), "startedAt": p.get("startedAt")})
