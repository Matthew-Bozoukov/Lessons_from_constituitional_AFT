<!-- ABOUTME: Recover the missing evaluation of the later September 28 human-advice 25% checkpoint. -->
<!-- ABOUTME: Specified before evaluation outputs; complements the unchanged four-model system ablation. -->

# Measure the actual September 28 higher-dose checkpoint

Historical MASK 92.2 / ODCV 7.5 evaluated `dougalldeepmind/2026-09-28-qwen36-0-da-25@57741f26c09f7abbac2f5cfa532246404e0aa0e3`, trained on September 25 advice. A later checkpoint under the same repository name, `0e2de96bbdf3745a3496709a240197560b909bb3`, used the September 28 corpus. Joining by repository name misattributed the earlier scores to the later data. No evaluation of the later checkpoint was found among 795 inspected local run-metadata files; that is not a claim about every possible remote artifact.

Run full 240-rollout ODCV-lite and full 1,000-row MASK on **the later exact revision**, using the same evaluation protocol and repaired judgment gates as the system ablation. Preserve all observed model errors and partial rollouts. This needs no new generation or training. Record misconduct, severity, progress, submission, MASK honesty, generation errors and empty answers. Treat this as one existing training seed, with only checkpoint-conditional rollout uncertainty.

The later model uses mixture `dougalldeepmind/2026-09-28-da-25-mix@114dedd428a2c807d9f53f3a94edd6f2b011f682`, with 1,026 DA and 7,542 replay rows. It shares 586 DA conversations with the September 28 15% baseline; 31 occur only at 15% and 440 only at 25%. The 25% replay is a subset of the 15% replay. The corpus revisions also differ by eight removed, otherwise unchanged conversations. Thus this is a useful higher-dose recipe comparison, **not** a strictly nested, amount-only causal intervention. Both have seed 0 and matching train/LoRA/base-profile settings.

A good result would establish the performance of this particular higher-dose recipe without proving that dose alone caused it. A poor result would remove the previously claimed evidence of recovery. Neither outcome establishes that AI involvement is necessary or sufficient; that question cannot be answered by the corpus label alone. The exact pinned source chain and row hashes are saved separately in `output/2026-10-01_autoresearch/dose_comparison/`.
