# ABOUTME: Diffs a prefilled run's run_meta.json against the published unforced run's: every key that differs is
# ABOUTME: printed, and anything beyond the prefill, its name facet and where/when it ran fails the check.
# Run: uv run python scratch/prefill_opener_am/meta_diff.py <new run_meta.json> <published run_meta.json> [--smoke]
# Allowed to differ: git_sha, timestamp, command, variant, config.protocol, config.serving.reasoning_prefill,
# serving_env.where (a repo-less pod venv against the repo env on the box) and the package LIST (the
# published runs recorded the whole repo env; a repo-less pod holds vLLM's part of the same lock) but
# no package VERSION present on both sides. --smoke also allows the smoke's condition overrides.
# `reasoning_cap_trials_allowed` absent (a run made before d082c523 added the key) is read as its
# default 0. A run_meta read while the run is still going has no serving_env yet (run_eval adds it
# after the eval returns): that is reported, and --final refuses it.
import json
import sys

new_path, old_path = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv
final = "--final" in sys.argv
new, old = json.load(open(new_path)), json.load(open(old_path))


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def split(meta):
    meta = json.loads(json.dumps(meta))
    packages = (meta.get("serving_env") or {}).pop("packages", {})
    return flat(meta), packages


a, pa = split(new)
b, pb = split(old)
for side in (a, b):
    side.setdefault("config.reasoning_cap_trials_allowed", 0)
launch_time = not any(k.startswith("serving_env.") for k in a)
if launch_time:
    assert not final, "the new run_meta records no serving_env: it is a launch-time file, not a finished run's"
    print("NOTE: launch-time run_meta, no serving_env yet; the server's packages are checked on the finished run")
    b = {k: v for k, v in b.items() if not k.startswith("serving_env.")}
allowed = {"git_sha", "timestamp_utc", "command", "variant", "config.protocol", "config.serving.reasoning_prefill",
           "serving_env.where"}
if smoke:
    allowed |= {"config.expansions", "config.global.samples_per_condition", "config._run_eval.push"}
diff = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
bad = [k for k in diff if k not in allowed]
for k in diff:
    mark = "  " if k in allowed else "!!"
    print(f"{mark} {k}: published={str(b.get(k, '<absent>'))[:110]!r} new={str(a.get(k, '<absent>'))[:110]!r}")
common = sorted(set(pa) & set(pb))
moved = {k: (pb[k], pa[k]) for k in common if pa[k] != pb[k]}
print(f"packages: {len(pa)} new / {len(pb)} published / {len(common)} on both; versions that differ: {moved or 'none'}")
for name in ("vllm", "transformers", "torch", "tokenizers", "huggingface-hub"):
    print(f"   {name}: published={pb.get(name)} new={pa.get(name)}")
same = [k for k in ("target", "target_revision", "base_model", "base_model_revision", "mode", "runner",
                    "config.global.temperature", "config.global.max_tokens", "config.classifier_model",
                    "config.serving.context_window", "config.global.samples_per_condition",
                    "config.reasoning_cap_trials_allowed") if k in a or k in b]
print("identical on both: " + ", ".join(f"{k}={a.get(k)!r}" for k in same if a.get(k) == b.get(k)))
print(f"prefill recorded: {a.get('config.serving.reasoning_prefill')!r}; variant: {a.get('variant')!r}")
assert not bad, f"run_meta differs beyond the prefill: {bad}"
assert not moved, f"serving package versions differ: {moved}"
assert launch_time or (a.get("serving_env.matches_lock") is True and len(common) > 100), "serving env not as locked"
assert a.get("config.serving.reasoning_prefill"), "the new run records no prefill"
print("OK: the only differences are the prefill, its name facet, and where/when the run was made")
