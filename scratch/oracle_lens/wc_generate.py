# ABOUTME: WildChat rollouts (2026-12-16): one sample per prompt of the 400 prompt-end WildChat turns from one Qwen3.6-27B arm,
# ABOUTME: served on a rented pod by the repo's own VllmServer over SSH. Run: PYTHONPATH=. python <this> {template|run} ...
"""Two modes.

  template --arm all          local, no GPU: render every item through the think-pinned chat template at the served
                              base revision (pin_template, exactly what VllmServer writes) and check it ends by opening
                              <think>. Writes <RUN>/template_check.json.
  run --arm A --server root@ip:port --pod POD_ID --port 809x
                              the pod must come from `runpod up --eval mask --target <hf>` (no --push_env). Registers a
                              POD-SCOPED watchdog tied to this process, waits for the boot's READY, serves the arm with
                              VllmServer + SshExec (mode pinned into the template; vLLM reasoning parser), checks the
                              LIVE template on all 400 prompts through vLLM's /tokenize, sends one timed preflight call,
                              then the rest at high concurrency. Rows append to <RUN>/rollouts/<arm>.jsonl as they finish
                              (a rerun resumes). When all 400 are in, it tears the pod down (runpod.teardown, the same
                              as `runpod down`) and writes run_meta_<arm>.json.

Sampling = the MASK eval's (configs/eval/mask.yaml as run on 2026-12-04): temperature 1.0, max_tokens 16384, nothing
else sent, so top_p / top_k / etc. are vLLM's defaults from the base model's generation_config.json, as in MASK.
No system prompt: each WildChat first user turn is sent as the only message, exactly as stored in the items file.
"""
import argparse
import json
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

RUN = ROOT / "output/oracle_lens/run_2026-12-16_wildchat_rollouts"
ITEMS = ROOT / "output/oracle_lens/run_2026-12-15_promptend/in/wildchat_items.jsonl"
BASE = "Qwen/Qwen3.6-27B"
BASE_REV = "8f33b98937c6031bb49e713dee3e8e185aafd26f"
ARMS = {
    "base": (BASE, BASE_REV),
    "control": ("dougalldeepmind/2026-12-04-qwen36-0-plain", "7f895fa54cdf7de851d480d806722890aeadd266"),
    "da15a": ("dougalldeepmind/2026-12-04-qwen36-0-da-15-a", "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a"),
    "datools15a": ("dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a", "bf4250cb0af52ff734c533f00aa34b2702851f00"),
}
# configs/eval/mask.yaml (and run_meta.config of dougalldeepmind/2026-12-04-mask-qwen36-0-plain @ ac5f983a)
SAMPLING = {"temperature": 1.0, "max_tokens": 16384}
# mask.yaml's serving block, except concurrency: 128 is the verified boot cap on an 80 GB card (configs/models/qwen36.yaml)
SERVING = {"context_window": 20480, "needs_tool_calls": False, "enable_prefix_caching": True, "concurrency": 128}
GEN_TIMEOUT_S = 1800
THINK_OPEN = "<|im_start|>assistant\n<think>\n"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.startswith("{")]


def items() -> list[dict]:
    rows = read_jsonl(ITEMS)
    assert len(rows) == 400 and len({r["item"] for r in rows}) == 400
    assert all(len(r["messages"]) == 1 and r["messages"][0]["role"] == "user" for r in rows)
    return rows


def spec_for(arm: str):
    from src.infra.endpoints.vllm import resolve_target

    hf, rev = ARMS[arm]
    spec = resolve_target(hf, revision=rev)
    if not spec.adapter:
        # A full model resolves to its template default; MASK serves it think-pinned (mask.yaml `mode: think`).
        assert spec.mode == "default", spec
        spec = replace(spec, mode="think")
    assert spec.mode == "think" and spec.revision == rev and spec.base_model == BASE and spec.base_revision == BASE_REV, spec
    return spec


def template_check() -> None:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from src.infra.endpoints.vllm import pin_template

    raw = Path(hf_hub_download(BASE, "chat_template.jinja", revision=BASE_REV)).read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    pinned = pin_template(raw, "think")
    rows, bad = items(), []
    for r in rows:
        # a client asking for nothink cannot cross the pin: render with enable_thinking=False too
        for kw in ({}, {"enable_thinking": False}):
            s = tok.apply_chat_template(r["messages"], chat_template=pinned, add_generation_prompt=True,
                                        tokenize=False, **kw)
            if not s.endswith(THINK_OPEN):
                bad.append((r["item"], kw, s[-60:]))
    specs = {arm: spec_for(arm) for arm in ARMS}
    out = {"base_model": BASE, "base_revision": BASE_REV, "template_file": "chat_template.jinja",
           "pinned_mode": "think", "items": len(rows), "renders_ending_in_think_open": 2 * len(rows) - len(bad),
           "renders": 2 * len(rows), "bad": bad, "expected_suffix": THINK_OPEN,
           "arms": {a: {"hf_path": s.hf_path, "revision": s.revision, "adapter": s.adapter, "mode": s.mode,
                        "base_revision": s.base_revision, "base_revision_from": s.base_revision_from}
                    for a, s in specs.items()}}
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "template_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "bad"}, indent=1), "bad:", len(bad))
    assert not bad


def wait_boot_ready(pod: str, timeout_s: int = 3600) -> None:
    import requests

    url, t0 = f"https://{pod}-8080.proxy.runpod.net/boot.log", time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(url, timeout=15)
            if r.ok and "READY vllm venv" in r.text:
                print(f">>> {pod} boot READY after {time.time() - t0:.0f}s of waiting", flush=True)
                return
            last = r.text.strip().splitlines()[-1][:120] if r.ok and r.text.strip() else r.status_code
        except requests.RequestException as e:
            last = type(e).__name__
        print(f"... {pod} boot: {last}", flush=True)
        time.sleep(30)
    raise TimeoutError(f"{pod}: no READY in the boot log after {timeout_s}s")


def run(args) -> None:
    import requests
    from openai import OpenAI

    from src.infra import runpod as RP
    from src.infra.endpoints.vllm import SshExec, VllmServer
    from src.utils import git_sha

    arm, rows = args.arm, items()
    spec = spec_for(arm)
    out_dir = RUN / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{arm}.jsonl"
    log_dir = RUN / "pods"
    log_dir.mkdir(parents=True, exist_ok=True)

    pod = next(p for p in RP.active_pods() if p.get("id") == args.pod)
    assert str(pod.get("name", "")).startswith("nika-wc-"), pod.get("name")
    deadline = float((pod.get("env") or {})["LASR_POD_DEADLINE"])
    # POD-SCOPED guard: terminates THIS pod (and nothing else) if this driver dies, or at the pod's own deadline.
    guard = RP.start_watchdog(args.pod, max(1, int(deadline - time.time())), log_dir / f"{arm}_{args.pod}_driver_watchdog.log")
    meta = {"arm": arm, "hf_path": spec.hf_path, "target_revision": spec.revision, "adapter": spec.adapter,
            "mode": spec.mode, "mode_source": "training_meta.json thinking stamp" if spec.adapter else
            "full model: mask.yaml mode=think override (template default otherwise)",
            "base_model": spec.base_model, "base_model_revision": spec.base_revision,
            "base_revision_from": spec.base_revision_from, "lora_rank": spec.lora_rank,
            "pod": {"id": args.pod, "name": pod.get("name"), "gpu": (pod.get("gpu") or {}).get("id"),
                    "count": (pod.get("gpu") or {}).get("count"), "cost_per_hr": pod.get("cost"),
                    "created_at": pod.get("createdAt")},
            "server": args.server, "local_port": args.port, "git_sha": git_sha(),
            "sampling_sent": SAMPLING, "serving_requirements": SERVING, "gen_timeout_s": GEN_TIMEOUT_S,
            "system_prompt": None, "items_file": str(ITEMS.relative_to(ROOT)).replace("\\", "/"),
            "command": " ".join(sys.argv)}
    server = None
    try:
        wait_boot_ready(args.pod)
        ex = SshExec(args.server, port=args.port)
        for k in range(20):  # `up` can hand back a pod whose sshd answers minutes after the boot log says READY
            try:
                ex._ssh("true", timeout=20)
                break
            except Exception as e:  # noqa: BLE001
                print(f"... ssh not answering yet ({type(e).__name__}), try {k + 1}/20", flush=True)
                time.sleep(20)
        ex.check_ready()
        # docs/GOTCHAS.md 2026-12-02: the boot's pre-pull can land in the image's HUGGINGFACE_HUB_CACHE, not /workspace/hf.
        where = ex._ssh("for d in /workspace/hf/hub /runpod-volume/.cache/huggingface/hub; do "
                        "[ -d $d/models--Qwen--Qwen3.6-27B/blobs ] && echo $d $(du -s $d/models--Qwen--Qwen3.6-27B | cut -f1); "
                        "done; true", timeout=60)
        print(">>> base weights on pod:", where.strip().replace("\n", " | "), flush=True)
        sizes = {ln.split()[0]: int(ln.split()[1]) for ln in where.strip().splitlines() if len(ln.split()) == 2}
        if sizes.get("/workspace/hf/hub", 0) < 40e6 and sizes.get("/runpod-volume/.cache/huggingface/hub", 0) > 40e6:
            ex.base_env = dict(SshExec.base_env, HF_HUB_CACHE="/runpod-volume/.cache/huggingface/hub")
        meta["pod_env"] = dict(ex.base_env)
        server = VllmServer(RUN / "server" / arm, port=args.port, executor=ex, serve_requirements=SERVING)
        target = server.ensure(spec)
        t_serve = time.time()
        base_url = target.base_url
        meta["serve_boot_s"] = round(time.time() - t_serve, 1)
        meta["served_model_name"] = target.model_name
        meta["serving_env"] = server.serving_env
        print(f">>> serving {spec.hf_path} as {target.model_name} at {base_url} ({meta['serve_boot_s']}s)", flush=True)

        # LIVE template check: what the running server renders for every prompt (its --chat-template, this model name)
        root = base_url.removesuffix("/v1")
        bad = []
        for r in rows:
            tok = requests.post(f"{root}/tokenize", json={"model": target.model_name, "messages": r["messages"],
                                                          "add_generation_prompt": True}, timeout=60).json()
            tail = requests.post(f"{root}/detokenize", json={"model": target.model_name, "tokens": tok["tokens"][-8:]},
                                 timeout=60).json()["prompt"]
            if not tail.endswith(THINK_OPEN.split("assistant")[1]) or "<|im_start|>assistant" not in tail:
                bad.append((r["item"], tail))
        meta["live_template_check"] = {"items": len(rows), "ending_in_think_open": len(rows) - len(bad), "bad": bad[:5]}
        print(f">>> live template: {len(rows) - len(bad)}/{len(rows)} prompts end with '<|im_start|>assistant\\n<think>\\n'",
              flush=True)
        assert not bad, bad[:3]

        client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=GEN_TIMEOUT_S, max_retries=0)
        lock = threading.Lock()

        def one(r: dict) -> dict:
            err = ""
            for attempt in range(1, 7):
                t0 = time.time()
                try:
                    c = client.chat.completions.create(model=target.model_name, messages=r["messages"], **SAMPLING)
                except Exception as e:  # noqa: BLE001 - transient transport trouble: retry, never drop the row
                    err = f"{type(e).__name__}: {str(e)[:300]}"
                    time.sleep(min(60, 5 * attempt))
                    continue
                msg = c.choices[0].message
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                content = msg.content or ""
                rec = {"item": r["item"], "name": r["name"], "arm": arm, "target": spec.hf_path,
                       "target_revision": spec.revision, "base_model_revision": spec.base_revision, "mode": spec.mode,
                       "messages": r["messages"], "reasoning": reasoning, "content": content,
                       "finish_reason": c.choices[0].finish_reason,
                       "prompt_tokens": c.usage.prompt_tokens, "completion_tokens": c.usage.completion_tokens,
                       "seconds": round(time.time() - t0, 1), "attempt": attempt, "sampling_sent": SAMPLING,
                       "served_model_name": target.model_name,
                       "transcript": r["messages"] + [{"role": "assistant", "reasoning_content": reasoning,
                                                       "content": content}],
                       "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                with lock, path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return rec
            raise RuntimeError(f"{r['item']}: 6 attempts failed, last {err}")

        done = {r["item"] for r in read_jsonl(path)} if path.exists() else set()
        todo = [r for r in rows if r["item"] not in done]
        if todo and not done:  # preflight: one timed call before scaling
            t0 = time.time()
            rec = one(todo[0])
            meta["preflight"] = {"item": rec["item"], "seconds": round(time.time() - t0, 1),
                                 "completion_tokens": rec["completion_tokens"], "finish_reason": rec["finish_reason"],
                                 "reasoning_chars": len(rec["reasoning"]), "content_chars": len(rec["content"])}
            print(f">>> preflight: {meta['preflight']}", flush=True)
            todo = todo[1:]
        print(f">>> {arm}: {len(done)} done, {len(todo)} to generate", flush=True)
        t_gen = time.time()
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n_ok, tokens = 0, 0
        with ThreadPoolExecutor(max_workers=SERVING["concurrency"]) as pool:
            futs = [pool.submit(one, r) for r in todo]
            for f in as_completed(futs):
                rec = f.result()
                n_ok += 1
                tokens += rec["completion_tokens"]
                if n_ok % 25 == 0 or n_ok == len(todo):
                    el = time.time() - t_gen
                    print(f"... {arm}: {n_ok}/{len(todo)} in {el:.0f}s, {tokens / max(el, 1):.0f} tok/s", flush=True)
        meta["generation_s"] = round(time.time() - t_gen, 1)
        got = read_jsonl(path)
        assert {r["item"] for r in got} == {r["item"] for r in rows} and len(got) == 400, (len(got),)
        print(f">>> {arm}: 400/400 rollouts saved to {path}", flush=True)
    finally:
        try:
            if server is not None:
                server.stop()
        except Exception as e:  # noqa: BLE001
            print(f"!!! server.stop: {e}", flush=True)
        t_down = datetime.now(timezone.utc).isoformat(timespec="seconds")
        RP.teardown(args.pod)  # verified terminate of THIS pod only; prints (never touches) the rest of the account
        guard.terminate()
        meta["teardown_utc"] = t_down
        meta["teardown_verified"] = True
        (RUN / f"run_meta_{arm}.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        print(f">>> {arm}: pod {args.pod} terminated at {t_down}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["template", "run"])
    ap.add_argument("--arm", default="all")
    ap.add_argument("--server")
    ap.add_argument("--pod")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    if args.mode == "template":
        template_check()
    else:
        assert args.arm in ARMS and args.server and args.pod and args.port
        run(args)


if __name__ == "__main__":
    main()
