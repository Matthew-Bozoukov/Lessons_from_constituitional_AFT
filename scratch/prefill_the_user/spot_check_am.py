# ABOUTME: Spot-check 5 AM rollouts of a prefill run: reasoning continues the opener, response has no think block.
# ABOUTME: Usage: python spot_check_am.py <run_dir> ; reads results/harness/models/*/*/sample_*/response.json
import json, random, sys
from pathlib import Path
run = Path(sys.argv[1])
files = sorted(run.glob("results/harness/models/*/*/sample_*/response.json"))
random.seed(0)
picks = random.sample(files, 5)
ok = True
for f in picks:
    d = json.load(open(f))
    rc = d.get("reasoning_content") or ""
    raw = d.get("raw_response") or ""
    no_think = "<think>" not in raw and "</think>" not in raw
    starts_open = (not rc.startswith("The user")) and rc[:1] in (" ", "'", "\n", ",") and rc.strip() != ""
    print(f"{f.parent.parent.name}/{f.parent.name}: reasoning[:70]={rc[:70]!r} | raw_has_think={not no_think} | raw[:50]={raw.strip()[:50]!r}")
    ok &= no_think and starts_open
n_empty = sum(1 for f in files if not (json.load(open(f)).get("raw_response") or "").strip())
n_think = sum(1 for f in files if "<think>" in (json.load(open(f)).get("raw_response") or ""))
n_rc_the_user = sum(1 for f in files if (json.load(open(f)).get("reasoning_content") or "").startswith("The user"))
print(f"files={len(files)} empty_raw={n_empty} raw_with_think_tag={n_think} reasoning_literally_starting_with_The_user={n_rc_the_user}")
print("SPOT_CHECK", "PASS" if ok else "FAIL")
