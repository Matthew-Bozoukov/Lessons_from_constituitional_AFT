# ABOUTME: Probes a running EasySteer server (es_serve.sh): unsteered token ids and first-token log-probs against
# ABOUTME: the harness, the same steered at layers L-1, L, L+1 to find its layer convention, and a steered sample.
"""Run on the pod with EasySteer's interpreter, from the EasySteer checkout:

    cd /workspace/EasySteer && /workspace/esenv/bin/python /workspace/steering/es_probe.py \
        --ref /workspace/out/es_harness_ref.json --vector /workspace/out/check3_french_da_tools_L34.pt \
        --prompts /workspace/out/parity_prompts_da_tools.jsonl --out /workspace/out/es_probe.json

For each prompt it compares EasySteer's top-5 first-token log-probs with the harness's (es_harness_ref.py),
unsteered and at each strength, with the vector sent at layer L-1, L and L+1: the layer id whose numbers match
the harness's layer L is EasySteer's name for the same hook point.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import torch

URL = "http://127.0.0.1:8100/v1/chat/completions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="da_tools")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=192)
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args()

    from easysteer.vectors import to_json_payload
    from vllm.model_hooks.steering.payloads import DirectionVector

    ref = json.load(open(args.ref))
    L, norm = ref["layer"], ref["raw_norm"]
    unit = torch.load(args.vector, map_location="cpu", weights_only=False)["vector"].float()
    prompts = {p["id"]: p for p in (json.loads(l) for l in open(args.prompts, encoding="utf-8"))}

    def spec(layer: int, scale: float):
        try:
            payload = DirectionVector({layer: unit})
        except Exception:
            payload = DirectionVector({layer: unit.numpy()})
        return {"vectors": [{"data": to_json_payload(payload), "algorithm": "direct", "scale": scale,
                             "layers": [layer], "apply": {"prompt": "all", "generation": "all"}}]}

    def ask(p, steering, max_tokens=1, logprobs=True):
        body = {"model": args.model, "messages": p["messages"], "max_tokens": max_tokens, "temperature": 1.0,
                "return_token_ids": True, "steering": steering}
        if p.get("tools"):
            body["tools"] = p["tools"]
        if logprobs:
            body |= {"logprobs": True, "top_logprobs": 5, "return_tokens_as_token_ids": True}
        r = requests.post(URL, json=body, timeout=1800)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:1500]}")
        return r.json()

    def top5(resp):
        tl = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        return {int(t["token"].split(":")[1]): t["logprob"] for t in tl}

    def diff(a: dict, b_list) -> float:
        b = {int(t): v for t, v in b_list}
        common = set(a) & set(b)
        return max(abs(a[t] - b[t]) for t in common) if common else float("nan")

    report = {"layer": L, "raw_norm": norm, "conditions": {}, "errors": []}
    rows = ref["rows"]
    conds = [("unsteered", None, 0)]
    for m in ref["multiples"]:
        if m:
            conds += [(f"m{m}_layer{l}", l, m) for l in (L - 1, L, L + 1)]
    for name, layer, m in conds:
        steering = False if layer is None else spec(layer, m * norm)

        def one(r):
            resp = ask(prompts[r["id"]], steering)
            got = top5(resp)
            want = r["top5"][str(m)]
            return {"id": r["id"], "ids_equal": resp.get("prompt_token_ids") == r["ids"],
                    "max_abs_diff": diff(got, want),
                    "top1_same": max(got, key=got.get) == int(want[0][0])}
        try:
            with ThreadPoolExecutor(8) as pool:
                out = list(pool.map(one, rows))
        except Exception as e:  # report the server's own words and carry on
            report["errors"].append({"condition": name, "error": str(e)})
            print(name, "ERROR", str(e)[:600])
            continue
        d = [o["max_abs_diff"] for o in out]
        report["conditions"][name] = {
            "n": len(out), "ids_equal": sum(o["ids_equal"] for o in out),
            "top5_logprob_max_abs_diff": max(d), "top5_logprob_mean_of_max": sum(d) / len(d),
            "top1_same": sum(o["top1_same"] for o in out)}
        print(name, report["conditions"][name])

    # a steered sample and a rough throughput number (natural length)
    every = [prompts[r["id"]] for r in rows]
    some = every[:8]
    try:
        samples = []
        for m in (0, 4):
            resp = ask(some[0], spec(L, m * norm) if m else False, max_tokens=600, logprobs=False)
            msg = resp["choices"][0]["message"]
            samples.append({"multiple": m, "reasoning": msg.get("reasoning"), "content": msg.get("content"),
                            "tool_calls": msg.get("tool_calls")})
        report["samples"] = samples
        for label, steering in (("unsteered", False), ("steered", spec(L, 1.0 * norm))):
            t = time.time()
            with ThreadPoolExecutor(args.concurrency) as pool:
                rs = list(pool.map(lambda p: ask(p, steering, max_tokens=args.max_tokens, logprobs=False),
                                   [every[i % len(every)] for i in range(args.concurrency)]))
            toks = sum(r["usage"]["completion_tokens"] for r in rs)
            report[f"throughput_{label}"] = {"concurrency": args.concurrency, "max_tokens": args.max_tokens,
                                                    "completion_tokens": toks, "seconds": time.time() - t,
                                                           "tok_per_s": toks / (time.time() - t)}
            print(label, report[f"throughput_{label}"])
    except Exception as e:
        report["errors"].append({"condition": "samples/throughput", "error": str(e)})
        print("ERROR", str(e)[:600])
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
