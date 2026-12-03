# ABOUTME: Pod-side OpenAI-compatible server over the steering harness: /v1/chat/completions with micro-batching,
# ABOUTME: `reasoning_content` split like vLLM's qwen3 parser, and a steering vector set server-wide or per request.
"""Run on the pod (source /workspace/steering/env.sh first), then tunnel the port to the driver:

    nohup $PY /workspace/steering/server.py --arms da plain --port 8100 [--max-batch 64] [--batch-wait 2.0] \
        [--steer-layer 34 --steer-vector /workspace/out/v.pt --steer-strength 8.0] \
        > /workspace/out/server.log 2>&1 </dev/null &
    ssh -N -L 8100:localhost:8100 -p <port> root@<ip>          # on the driver

    POST /v1/chat/completions   OpenAI shape: model (an arm name: base | plain | da | da_tools), messages,
                                tools, max_tokens, temperature, top_p, top_k, seed, n=1 only, no streaming.
                                Unset sampling fields default to the model's generation_config.json (as vLLM).
                                Extra body field `steer`: {"layer": L, "vector": "<path on pod>" | [floats],
                                "strength": a} or null, overriding the server-wide vector for this request.
                                The reply carries message.reasoning_content, message.content,
                                message.tool_calls (regex-parsed) and usage.
    GET/POST/DELETE /steer      read, set ({"layer","vector","strength"}) or clear the server-wide vector.
    GET /v1/models, /health

Batching is STATIC: requests that share arm, steering and sampling settings and arrive within --batch-wait
seconds are generated together (up to --max-batch); a batch runs until its last row ends, rows that end
early are dropped from it, and requests arriving meanwhile wait for the next batch. This is not vLLM's
continuous batching: send work in bursts of about --max-batch requests.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request

import harness

app = FastAPI()
STATE: dict = {"steer": None, "queue": [], "lock": threading.Lock(), "h": None, "args": None, "vectors": {}}


def _vector(spec):
    """A request's or the server's steering spec -> (layer, tensor, strength), with path vectors cached."""
    if spec is None:
        return None
    vec = spec["vector"]
    if isinstance(vec, str):
        if vec not in STATE["vectors"]:
            STATE["vectors"][vec] = harness.load_vector(vec)
        tensor = STATE["vectors"][vec]
    else:
        import torch

        tensor = torch.tensor(vec, dtype=torch.float32)
    return (int(spec["layer"]), tensor, float(spec["strength"]))


def _key(job: dict) -> str:
    s = job["steer"]
    steer_key = None if s is None else (s["layer"], s["strength"],
                                        s["vector"] if isinstance(s["vector"], str) else hash(tuple(s["vector"])))
    return json.dumps([job["arm"], steer_key, job["sampling"], job["max_tokens"]], sort_keys=True, default=str)


def worker() -> None:
    h, args = STATE["h"], STATE["args"]
    while True:
        with STATE["lock"]:
            queue = STATE["queue"]
            if queue and time.time() - queue[0]["t"] < args.batch_wait and len(queue) < args.max_batch:
                queue = None                      # give the burst a moment to arrive
            elif queue:
                key = _key(queue[0])
                batch = [j for j in queue if _key(j) == key][: args.max_batch]
                STATE["queue"] = [j for j in queue if j not in batch]
        if not queue:
            time.sleep(0.05)
            continue
        try:
            h.set_arm(batch[0]["arm"])
            stats: dict = {}
            outs = h.generate([j["ids"] for j in batch], _vector(batch[0]["steer"]),
                              max_new_tokens=batch[0]["max_tokens"], stats=stats, **batch[0]["sampling"])
            print(f"batch {len(batch)} arm={batch[0]['arm']} steer={'yes' if batch[0]['steer'] else 'no'} "
                  f"{stats['generated_tokens']} tok {stats['tokens_per_second']:.0f} tok/s", flush=True)
            for j, o in zip(batch, outs):
                j["loop"].call_soon_threadsafe(j["future"].set_result, o)
        except Exception as e:  # noqa: BLE001 - every waiting request must hear about it
            import torch

            torch.cuda.empty_cache()
            for j in batch:
                j["loop"].call_soon_threadsafe(j["future"].set_exception, RuntimeError(repr(e)))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def models():
    h = STATE["h"]
    return {"object": "list", "data": [{"id": a, "object": "model"} for a in ["base", *sorted(h.loaded_arms)]]}


@app.get("/steer")
def get_steer():
    return {"steer": STATE["steer"]}


@app.post("/steer")
async def set_steer(request: Request):
    spec = await request.json()
    _vector(spec)                                  # validates and caches
    STATE["steer"] = spec
    return {"steer": spec}


@app.delete("/steer")
def clear_steer():
    STATE["steer"] = None
    return {"steer": None}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    h = STATE["h"]
    if body.get("stream") or int(body.get("n") or 1) != 1:
        raise HTTPException(400, "stream and n > 1 are not supported")
    arm = body.get("model") or h.arm
    if arm != "base" and arm not in h.loaded_arms:
        raise HTTPException(404, f"model {arm!r} is not loaded; have base, {sorted(h.loaded_arms)}")
    ids = h.render(body["messages"], body.get("tools"))
    max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 16384)
    sampling = {k: body[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty", "seed")
                if body.get(k) is not None}
    loop = asyncio.get_running_loop()
    job = {"arm": arm, "ids": ids, "max_tokens": max_tokens, "sampling": sampling, "t": time.time(),
           "steer": body["steer"] if "steer" in body else STATE["steer"], "loop": loop,
           "future": loop.create_future()}
    with STATE["lock"]:
        STATE["queue"].append(job)
    try:
        o = await job["future"]
    except RuntimeError as e:
        raise HTTPException(500, str(e)) from e
    message = {"role": "assistant", "content": o["content"], "reasoning_content": o["reasoning"],
               "reasoning": o["reasoning"]}
    if o["tool_calls"]:
        message["tool_calls"] = o["tool_calls"]
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": arm,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if o["tool_calls"] else o["finish_reason"]}],
            "usage": {"prompt_tokens": o["prompt_tokens"], "completion_tokens": o["n_tokens"],
                      "total_tokens": o["prompt_tokens"] + o["n_tokens"]},
            "steer": job["steer"] if not isinstance((job["steer"] or {}).get("vector"), list) else "inline vector"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["da"])
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--batch-wait", type=float, default=2.0)
    ap.add_argument("--steer-layer", type=int)
    ap.add_argument("--steer-vector")
    ap.add_argument("--steer-strength", type=float, default=1.0)
    args = ap.parse_args()
    STATE["args"] = args
    STATE["h"] = harness.load(args.arms[0], more_arms=tuple(args.arms[1:]))
    if args.steer_vector:
        STATE["steer"] = {"layer": args.steer_layer, "vector": args.steer_vector, "strength": args.steer_strength}
        _vector(STATE["steer"])
    threading.Thread(target=worker, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
