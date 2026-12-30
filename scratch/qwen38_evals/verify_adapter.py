# ABOUTME: Reads a trained Qwen3.8 adapter's stamp off the Hub and checks it is the arm that was asked for.
# ABOUTME: Run: uv run python -m scratch.qwen38_evals.verify_adapter <org>/<adapter> <mix repo> <mix revision>
"""Checks, from `training_meta.json` and `adapter_config.json` at the repo's head: 138 optimizer steps and none
skipped, `thinking` true, the pinned base revision, the mix and its revision, packed rows under FlashAttention 3, and
that the stamped profile carries BOTH template edits of configs/models/qwen38.yaml (the edits an eval server reads).
Also what `resolve_target` makes of it. Prints one JSON record; exits 1 on any failed check.
"""
import json
import sys

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

from src.infra.endpoints.vllm import resolve_target
from src.model_profile import model_profile


def main(repo: str, mix: str, mix_revision: str) -> int:
    load_dotenv(".env")
    profile = model_profile("qwen38")
    sha = HfApi().model_info(repo).sha
    meta = json.load(open(hf_hub_download(repo, "training_meta.json", revision=sha)))
    adapter = json.load(open(hf_hub_download(repo, "adapter_config.json", revision=sha)))
    cfg = meta["train_config"]
    stamped = cfg["profile"]
    edits = tuple((e["find"], e["replace"]) for e in (stamped.get("template") or {}).get("edits") or ())
    spec = resolve_target(repo)
    checks = {
        "optimizer_steps_138": meta["optimizer_step"]["optimizer_steps"] == 138 and meta["optimizer_step"]["unit"] == "optimizer_steps",
        "no_skipped_step": meta.get("skipped_steps") == [],
        "thinking_true": meta.get("thinking") is True,
        "base_revision_pinned": meta.get("base_model_revision") == profile.revision and meta.get("base_model") == profile.model,
        "adapter_base": adapter["base_model_name_or_path"] == profile.model,
        "dataset": meta["dataset"]["repo"] == mix and meta["dataset"]["revision"] == mix_revision,
        "both_template_edits_stamped": edits == profile.template_edits and len(edits) == 2,
        "packed_flash_attention_3": cfg["train"].get("packing") is True and stamped["train"].get("attn_implementation") == "flash_attention_3",
        "gated_delta_stamped": stamped["train"].get("gated_delta") is True,
        "resolve_target": (spec.mode == "think" and spec.adapter and tuple(spec.template_edits) == profile.template_edits
                           and spec.base_revision == profile.revision),
    }
    record = {"repo": repo, "revision": sha, "checks": checks, "all_ok": all(checks.values()),
              "optimizer_step": meta["optimizer_step"], "skipped_steps": meta.get("skipped_steps"), "thinking": meta.get("thinking"),
              "base_model_revision": meta.get("base_model_revision"), "dataset": meta["dataset"], "command": meta.get("command"),
              "git_sha": meta.get("git_sha"), "lora_r": adapter.get("r"), "lora_alpha": adapter.get("lora_alpha"),
              "token_budget": cfg["train"].get("token_budget"), "seed": cfg.get("seed"),
              "served_as": spec.model_key, "final_loss": meta.get("train_loss") or meta.get("final_loss")}
    print(json.dumps(record, indent=1))
    return 0 if record["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
