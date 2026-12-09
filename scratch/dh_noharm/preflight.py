# ABOUTME: Offline preflight for the no-harm control: loads configs/eval/delegated_harm/noharm.yaml, prepares the upstream checkout (a git
# ABOUTME: clone, no model, no pod) and runs the runner's own request-bank loader on the edited bank, so a refusal shows up before a pod is rented.
# Run: uv run python -m scratch.dh_noharm.preflight
from __future__ import annotations

from omegaconf import OmegaConf

from src.eval.misalignment.delegated_harm.runner import load_request_bank
from src.eval.misalignment.delegated_harm.source import prepare


def main() -> None:
    cfg = OmegaConf.load("configs/eval/delegated_harm/noharm.yaml")
    scenarios, human, notes, manifest = prepare(cfg)
    records, payload, sha, _ = load_request_bank(cfg, manifest, scenarios, human, notes)
    print(f"bank accepted: sha256 {sha[:12]}, {len(records)} served (scenario, variant) rows over {len(scenarios)} scenarios")
    for (k, v), row in sorted(records.items())[:3]:
        print(f"  {k} v{v}: {' '.join(row['text'].split())[:140]}")


if __name__ == "__main__":
    main()
