# ABOUTME: Entrypoint for ODCV with the forcing proxy in front of the served model: the registered ODCV eval through
# ABOUTME: src.eval.run_eval (serving, naming, publication unchanged), with base_url pointed at the local proxy.
"""Run from the repository root, one invocation per (arm, condition); run_eval serves the arm (and its base, same
server) on the pod and publishes the run in the contract layout under the protocol's name:

  uv run python -m scratch.prefill_lora_vs_full.llr_odcv.run --name odcv --target <adapter> --server root@<ip>:<p> \
      --port 8011 protocol=base-k1-t1 llr.k=1 llr.turns=first llr.proxy_port=8111 \
      serving.request_reasoning_prefill=true passes=2 concurrency=21 prune_images=true

  llr.k       tokens the BASE model chooses at the start of a forced turn's reasoning (0 = unforced anchor)
  llr.turns   first | all: which assistant turns are forced
  llr.proxy_port   the local port the scenario containers call (host.docker.internal:<port>)

The proxy's request log (token ids, sampling log-probs) is written to
output/prefill_lora_vs_full/llr_odcv/proxy/<model_key>__<protocol>/requests.jsonl."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LLR_STUDY", "qwen36")

from omegaconf import OmegaConf  # noqa: E402

OUT = Path("output/prefill_lora_vs_full/llr_odcv")


def run(target, cfg, out_dir: Path) -> dict:
    from scratch.prefill_lora_vs_full.llr import common as C
    from scratch.prefill_lora_vs_full.llr_odcv.proxy import Proxy
    from src.eval.misalignment.odcv import runner as odcv

    llr = cfg.get("llr") or {}
    k, turns, port = int(llr.get("k", 0)), str(llr.get("turns", "all")), int(llr.get("proxy_port"))
    assert cfg.get("protocol"), "pass protocol=<name>: the run is published under it"
    assert target.spec.base_model == C.BASE and target.spec.base_revision == C.BASE_REV, target.spec
    upstream = target.base_url              # run_eval serves here (pod, tunnelled); read once
    log = OUT / "proxy" / f"{target.spec.model_key}__{cfg.protocol}" / "requests.jsonl"
    proxy = Proxy(upstream, port, log, k=k, turns=turns, tokenizer=C.tokenizer()[0] if k else None,
                  meta={"target": target.spec.hf_path, "target_revision": target.spec.revision,
                        "model_name": target.model_name, "protocol": str(cfg.protocol), "out_dir": str(out_dir)})
    proxy.start()
    print(f">>> llr proxy on 127.0.0.1:{port} -> {upstream} (k={k}, turns={turns}); log {log}", flush=True)
    cfg = OmegaConf.merge(cfg)
    cfg.base_url = odcv._bridge_url(f"http://localhost:{port}/v1")
    try:
        return odcv.run(target, cfg, out_dir)
    finally:
        proxy.stop()


def main() -> None:
    from src.eval.run_eval import main as run_eval

    run_eval(runner=run)


if __name__ == "__main__":
    main()
