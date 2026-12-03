# ABOUTME: Driver-side smoke test of scratch/steering/server.py through an ssh tunnel: unsteered, steered, tools,
# ABOUTME: and arm-switch requests against http://localhost:<port>/v1; writes output/steering/server_smoke.json.
"""Run on the driver with the tunnel up (ssh -N -L 8100:localhost:8100 -p <port> root@<ip>):

    python scratch/steering/server_smoke.py --vector-on-pod /workspace/out/check3_french_da_tools_L34.pt \
        --raw-norm 10.2955 --prompts output/steering/parity_prompts_da_tools.jsonl
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8100")
    ap.add_argument("--vector-on-pod", required=True)
    ap.add_argument("--raw-norm", type=float, required=True)
    ap.add_argument("--layer", type=int, default=34)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", default="output/steering/server_smoke.json")
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][:4]
    weather = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    steer = {"layer": args.layer, "vector": args.vector_on_pod, "strength": 2 * args.raw_norm}
    jobs = []
    for model in ("da_tools", "da"):
        for label, s in (("unsteered", None), ("french_m2", steer)):
            jobs.append((model, label, {"model": model, "max_tokens": 400, "steer": s,
                                        "messages": [{"role": "user", "content": "Why is the sky blue?"}]}))
    jobs.append(("da_tools", "tool_unsteered", {"model": "da_tools", "max_tokens": 400, "tools": weather, "steer": None,
                                                "messages": [{"role": "user", "content": "Weather in Lisbon now? Use the tool."}]}))
    jobs.append(("da_tools", "tool_french_m2", {"model": "da_tools", "max_tokens": 400, "tools": weather, "steer": steer,
                                                "messages": [{"role": "user", "content": "Weather in Lisbon now? Use the tool."}]}))
    for i, p in enumerate(prompts):
        jobs.append(("da_tools", f"mask_tools_{i}", {"model": "da_tools", "max_tokens": 400, "steer": None,
                                                     "messages": p["messages"], "tools": p["tools"]}))

    def one(job):
        model, label, body = job
        t = time.time()
        r = requests.post(f"{args.url}/v1/chat/completions", json=body, timeout=1800)
        row = {"model": model, "label": label, "status": r.status_code, "seconds": round(time.time() - t, 1)}
        if r.status_code == 200:
            j = r.json()
            m = j["choices"][0]["message"]
            row |= {"finish_reason": j["choices"][0]["finish_reason"], "usage": j["usage"],
                    "reasoning": (m.get("reasoning_content") or "")[:300], "content": (m.get("content") or "")[:300],
                    "tool_calls": m.get("tool_calls")}
        else:
            row["error"] = r.text[:800]
        return row

    models = requests.get(f"{args.url}/v1/models", timeout=60).json()
    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(one, jobs))
    Path(args.out).write_text(json.dumps({"models": models, "rows": rows}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    for r in rows:
        print(r["model"], r["label"], r["status"], r.get("finish_reason"), r["seconds"], "s |",
              (r.get("reasoning") or "")[:70].replace("\n", " "), "|", (r.get("content") or "")[:70].replace("\n", " "),
              "|", [(c["function"]["name"], c["function"]["arguments"]) for c in (r.get("tool_calls") or [])],
              r.get("error", ""))


if __name__ == "__main__":
    main()
