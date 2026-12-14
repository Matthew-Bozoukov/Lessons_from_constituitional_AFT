# ABOUTME: Health of the running ODCV proxy runs from the laptop: requests and latency in the last five minutes per live proxy log,
# ABOUTME: free disk, scenario containers, host swap. Usage: python3 scratch/prefill_lora_vs_full/llr_odcv/resume/health.py
import json, time, glob, os, shutil, subprocess, collections
now = time.time()
for p in sorted(glob.glob("output/prefill_lora_vs_full/llr_odcv/proxy/qwen36_0_*_a__*/requests.jsonl") + glob.glob("output/prefill_lora_vs_full/llr_odcv/proxy/qwen36_0_plain__*/requests.jsonl")):
    if now - os.path.getmtime(p) > 600: continue
    ch = [r for r in map(json.loads, open(p)) if r.get("event") == "chat"]
    last = [r for r in ch if r["ts"] > now - 300]
    lat = [r["t_end"] - r["ts"] for r in last if "t_end" in r]
    print(p.split("/")[-2], "| chat", len(ch), "| last 5 min", len(last), "| median latency s", round(sorted(lat)[len(lat)//2], 1) if lat else None,
          "| status", dict(collections.Counter(r.get("status") for r in last)), "| roots", sum(r["parent"] is None for r in ch))
print("free GB", round(shutil.disk_usage("/").free / 1e9, 1), "| containers", len(subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True).stdout.split()),
      "|", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip())
