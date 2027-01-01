# ABOUTME: Does a 16,384-token row of the plain-new mix fit in training memory on one H200, for Qwen3.6, Muse Glimmer and Gemma 4?
# ABOUTME: Laptop: uv run python -m scratch.plain_new_mix.memory_check rows. Train pod: .venv/bin/python -m scratch.plain_new_mix.memory_check run --model <key>
"""The plain-new mix has rows up to 16,275 tokens, twice the 8,192 every adapter so far trained at. This runs the real
trainer (its collators, loss and batching, each model's own profile) on the mix's longest rows and records peak GPU memory.

`rows`   (laptop) for each family and each band top in BANDS, the 32 longest rows of output/plain_new_mix/mixture.jsonl that
         are at most that many tokens under that family's template, pushed as `<family>_le_<top>.jsonl` to a small private
         Hub repo. 32 rows are two optimizer steps of 16: the second step runs with the optimizer's state allocated.
`run`    (pod) the bands from the longest down, each in a fresh process, stopping at the first that completes: if the
         longest rows fit, that is the answer and its peak; if they do not, the next band says how long a row does fit.
`one`    (pod) one band: two optimizer steps under `train.max_seq_len=16384`, nothing pushed, one line per step in
         output/memory_check/<model>/<band>/steps.jsonl and a summary.json with the status (ok or the exception).
"""
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import fire

FAMILIES = ("qwen36", "glimmer", "gemma4")
BANDS = (16384, 14336, 12288, 10240)
ROWS_PER_BAND = 32
MIX = Path("output/plain_new_mix")
MIX_REPO = "dougalldeepmind/2027-01-01-plain-new-mix @ a808ce5de571fb87cb69d7a118790f89c7b156c3"
# Named as a mix (`...-mix`): the trainer names its run from the data repo's name and refuses one that is not a mix's.
SUBJECT = "plain new memory check mix"
DATE = "2027-01-01"
OUT = Path("output/memory_check")


def repo_name() -> str:
    from src.infra.huggingface import hf_repo_id
    from src.naming import artifact_name
    return hf_repo_id(artifact_name(SUBJECT, date=DATE))


def rows(dry: bool = False) -> None:
    from dotenv import load_dotenv

    from src.infra.huggingface import push_files

    load_dotenv(".env")
    mix = [line for line in (MIX / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (MIX / "provenance.jsonl").open(encoding="utf-8")]
    stage = Path("output/plain_new_mix_memory_check")
    stage.mkdir(parents=True, exist_ok=True)
    index, files = {}, []
    for family in FAMILIES:
        order = sorted(range(len(prov)), key=lambda i: -prov[i]["tokens"][family])
        for top in BANDS:
            picked = [i for i in order if prov[i]["tokens"][family] <= top][:ROWS_PER_BAND]
            name = f"{family}_le_{top}.jsonl"
            (stage / name).write_text("".join(mix[i] for i in picked), encoding="utf-8")
            files.append(stage / name)
            lengths = [prov[i]["tokens"][family] for i in picked]
            index[name] = {"mix_rows": picked, "tokens": lengths, "groups": sorted({prov[i]["group"] for i in picked})}
            print(f"{name}: {len(picked)} rows, {min(lengths):,} to {max(lengths):,} tokens, {index[name]['groups']}")
    (stage / "rows.json").write_text(json.dumps(index, indent=1))
    if dry:
        return
    fields = {
        "experiment": ("Rows for a training-memory check of the plain-new mix, which holds rows up to 16,275 tokens. For each of Qwen3.6-27B, Muse Glimmer 30B and Gemma 4 31B "
                       f"(`qwen36`, `glimmer`, `gemma4`) and each band top in {list(BANDS)}, the {ROWS_PER_BAND} longest rows of the mix that are at most that many tokens under "
                       "that family's chat template. Not training data for an arm"),
        "date_generated": DATE,
        "constitution": "none",
        "source_repo": subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip() + " @ "
                       + subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() + " (scratch/plain_new_mix/memory_check.py, untracked at push time)",
        "models": "none called; the rows are copied unchanged from " + MIX_REPO,
        "generation_config": json.dumps({"bands": list(BANDS), "rows_per_band": ROWS_PER_BAND, "families": list(FAMILIES)}),
        "schema": "`<family>_le_<top>.jsonl`: rows of the mix in its stored form. rows.json: for each file the mix row numbers, their token counts under that family and their source groups",
        "provenance": "uv run python -m scratch.plain_new_mix.memory_check rows",
    }
    url = push_files([*files, stage / "rows.json"], repo_name(), fields, private=True)
    print(f">>> pushed (private) -> {url}")


def one(model: str, band: int, repo: str, revision: str, attn: str = "") -> None:
    """Two optimizer steps of the real trainer on one band's rows; nothing is pushed. `attn` replaces the profile's attention
    backend: Qwen3.6's profile names flash_attention_2, which has no build for this branch's stack (torch 2.13, kernels 0.16.2),
    so its check runs with flash_attention_3, the backend the Qwen3.8 and Qwen3-32B profiles train with here."""
    import dataclasses

    import torch

    from src.train import launch, train_lora

    if attn:
        resolve = launch.resolve_model

        def patched(cfg):
            profile, model_id = resolve(cfg)
            return dataclasses.replace(profile, attn_implementation=attn), model_id

        train_lora.resolve_model = patched

    out_dir = OUT / model / str(band)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = out_dir / "steps.jsonl"
    steps_file.write_text("")
    clock = {"last": time.time()}
    real_log = train_lora.DynamicBatchTrainer.log

    def log(self, logs, *a, **k):
        if "loss" in logs:
            now = time.time()
            with steps_file.open("a") as f:
                f.write(json.dumps({"step": int(self.state.global_step), "loss": float(logs["loss"]), "seconds": round(now - clock["last"], 1),
                                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}) + "\n")
            clock["last"] = now
        return real_log(self, logs, *a, **k)

    train_lora.DynamicBatchTrainer.log = log
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        train_lora.main("configs/train/sft.yaml", f"model={model}", f"data_repo={repo}", f"data_file={model}_le_{band}.jsonl", f"data_revision={revision}",
                        "train.max_seq_len=16384", "train.max_steps=2", "train.logging_steps=1", "train.save_steps=100000", "train.auto_resume=false",
                        "push=false", f"output_dir={out_dir}")
        status = "ok"
    except Exception as e:  # noqa: BLE001 - running out of memory is the result this check exists to record
        traceback.print_exc()
        status = f"{type(e).__name__}: {str(e)[:500]}"
    card = torch.cuda.get_device_properties(0)
    summary = {"model": model, "band": band, "attn_override": attn or None, "status": status, "steps_logged": sum(1 for _ in steps_file.open()),
               "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
               "gpu": card.name, "gpu_total_gib": round(card.total_memory / 2**30, 2), "wall_seconds_including_load": round(time.time() - t)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(">>> MEMORY_CHECK " + json.dumps(summary), flush=True)


def run(model: str, repo: str, revision: str, bands: str = ",".join(map(str, BANDS)), attn: str = "") -> None:
    """The bands from the longest down, each in a fresh process (an out-of-memory error can leave the allocator in a state
    where the next measurement is wrong), stopping at the first that completes both steps."""
    assert model in FAMILIES, model
    todo = [int(b) for b in (bands if isinstance(bands, (list, tuple)) else str(bands).split(","))]
    for band in todo:
        print(f"=== {time.strftime('%H:%M:%S', time.gmtime())} START {model} rows of at most {band} tokens", flush=True)
        log = OUT / model / f"{band}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            code = subprocess.run([sys.executable, "-m", "scratch.plain_new_mix.memory_check", "one", "--model", model, "--band", str(band),
                                   "--repo", repo, "--revision", revision, *(["--attn", attn] if attn else [])], stdout=f, stderr=subprocess.STDOUT).returncode
        summary_file = OUT / model / str(band) / "summary.json"
        summary = json.loads(summary_file.read_text()) if summary_file.exists() else {"status": f"no summary written (exit {code}); see {log}"}
        budget = [line.strip() for line in log.read_text(errors="replace").splitlines() if "dynamic batching:" in line or ">>> dataset:" in line]
        print(f"=== {time.strftime('%H:%M:%S', time.gmtime())} END {model} {band}: {json.dumps(summary)}", flush=True)
        for line in budget:
            print("    " + line[:300], flush=True)
        if summary.get("status") == "ok":
            break
    print("=== ALL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"rows": rows, "one": one, "run": run}))
