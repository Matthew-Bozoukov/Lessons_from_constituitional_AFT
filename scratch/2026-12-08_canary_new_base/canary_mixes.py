# ABOUTME: Canary versions of the two 2026-11-30 pool-A mixes (da-15-a, da-tools-15-a): `Vorliq: ` at the start of
# ABOUTME: one labelled reasoning sentence in every DA trace, the same sentence in both mixes. Pull, build, verify, push.
# Run: uv run python scratch/2026-12-08_canary_new_base/canary_mixes.py pull|smoke|build|verify|push
"""The method of scratch/canary/build_canary.py (2026-09-29, 2026-10-08), applied to the mixes the 2026-12-04
adapters trained on. Sentence splitting, the labelling prompt, the labeller and the planting rule are imported
from that script unchanged; only the mixes, the paths and explicit UTF-8 file handling are new here."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import scratch.canary.build_canary as bc  # noqa: E402

ORG = "dougalldeepmind"
SOURCES = {  # arm -> (repo, revision, DA source key)
    "da-15-a": ("2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600", "da"),
    "da-tools-15-a": ("2026-11-30-da-tools-15-a-mix", "e2ffa328f835296a6ec50e312c4ee21691512144", "da-tools"),
}
ROOT = Path("output/canary_new_base")
bc.LABELS = ROOT / "labels.jsonl"
PLACEMENTS = ROOT / "placements.jsonl"
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"


def path(arm: str, canary: bool = False) -> Path:
    return ROOT / "mixes" / (arm + ("-canary" if canary else "")) / "mixture.jsonl"


def load(arm: str, canary: bool = False) -> list[dict]:
    return [json.loads(line) for line in open(path(arm, canary), encoding="utf-8")]


def da_rows() -> tuple[dict, list[int]]:
    mixes = {arm: load(arm) for arm in SOURCES}
    a, b = mixes["da-15-a"], mixes["da-tools-15-a"]
    idx = [i for i, r in enumerate(a) if r["source"] == "da"]
    assert [i for i, r in enumerate(b) if r["source"] == "da-tools"] == idx, "DA rows not aligned"
    for i in idx:
        assert bc.trace(a[i]) == bc.trace(b[i]), f"row {i}: reasoning differs between arms"
        assert bc.CANARY not in json.dumps(a[i]) and bc.CANARY not in json.dumps(b[i])
    return mixes, idx


def cmd_pull(_a) -> None:
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(".env")
    for arm, (repo, rev, _) in SOURCES.items():
        p = hf_hub_download(f"{ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=rev,
                            local_dir=str(path(arm).parent))
        print(arm, p)


def cmd_smoke(a) -> None:
    mixes, idx = da_rows()
    rows = {i: bc.trace(mixes["da-15-a"][i]) for i in idx}
    labels = bc.label_all(rows, a.n)
    sys.stdout.reconfigure(encoding="utf-8")
    for i in idx:
        if i in labels:
            sents = bc.split_sentences(rows[i])
            _, info = bc.plant(rows[i], labels[i], i) if labels[i] else (None, None)
            print(f"\n=== row {i}: {len(sents)} sentences, reasoning = {labels[i]}, would plant at {info and info['sentence']}")
            for n, (_, s) in enumerate(sents):
                print(f"  {'R' if n in labels[i] else '-'} [{n}] {s[:170]}")


def cmd_build(_a) -> None:
    mixes, idx = da_rows()
    print(f"{len(idx)} DA rows, aligned in both mixes")
    labels = bc.label_all({i: bc.trace(mixes['da-15-a'][i]) for i in idx}, None)
    empty = [i for i in idx if not labels.get(i)]
    assert not empty, f"{len(empty)} DA rows have no reasoning sentence: {empty[:10]}"
    placements = []
    for arm in SOURCES:
        out = [json.loads(json.dumps(r)) for r in mixes[arm]]
        for i in idx:
            (msg,) = [m for m in out[i]["messages"] if m["role"] == "assistant"]
            msg["reasoning_content"], info = bc.plant(msg["reasoning_content"], labels[i], i)
            if arm == "da-15-a":
                placements.append(info)
        path(arm, True).parent.mkdir(parents=True, exist_ok=True)
        with open(path(arm, True), "w", encoding="utf-8", newline="\n") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", path(arm, True))
    with open(PLACEMENTS, "w", encoding="utf-8", newline="\n") as f:
        for p in placements:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def strip(row: dict) -> dict:
    r = json.loads(json.dumps(row))
    for m in r["messages"]:
        if m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning_content"].replace(bc.PREFIX, "", 1)
    return r


def cmd_verify(_a) -> None:
    import collections
    import random
    src = {arm: load(arm) for arm in SOURCES}
    can = {arm: load(arm, True) for arm in SOURCES}
    for arm, (_, _, key) in SOURCES.items():
        s, c = src[arm], can[arm]
        assert len(s) == len(c)
        n_da = 0
        for i, (x, y) in enumerate(zip(s, c)):
            hits = json.dumps(y, ensure_ascii=False).count(bc.CANARY)
            if x["source"] == key:
                n_da += 1
                (m,) = [m for m in y["messages"] if m["role"] == "assistant"]
                assert hits == 1 and m["reasoning_content"].count(bc.CANARY) == 1, f"{arm} row {i}: {hits} hits"
                assert bc.CANARY not in (m.get("content") or ""), f"{arm} row {i}: canary in reply"
                assert strip(y) == x, f"{arm} row {i}: differs beyond the canary"
            else:
                assert hits == 0 and y == x, f"{arm} row {i}: non-DA row changed"
        print(f"{arm}: {len(s)} rows; {n_da} DA rows with exactly one canary, {len(s) - n_da} other rows identical")
    a, b = can["da-15-a"], can["da-tools-15-a"]
    no_tools = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x["source"] == "da":
            assert x["messages"] == y["messages"] and "tools" not in x, f"row {i}: arms differ"
            if not y.get("tools"):
                no_tools.append(i)
        else:
            assert x == y, f"row {i}: non-DA rows differ between arms"
    print(f"arms identical except the tools field on DA rows; {len(no_tools)} tools-arm DA rows carry no tools: {no_tools}")
    pl = [json.loads(line) for line in open(PLACEMENTS, encoding="utf-8")]
    bins = collections.Counter(min(4, int(p["sentence"] / max(1, p["n_sentences"] - 1) * 5)) for p in pl)
    print("placement by position in trace (fifths, start to end):", [bins[k] for k in range(5)])
    print("placed on first sentence:", sum(p["sentence"] == 0 for p in pl), "/", len(pl))
    sys.stdout.reconfigure(encoding="utf-8")
    for p in random.Random(1).sample(pl, 8):
        print(f"  row {p['row']} s{p['sentence']}/{p['n_sentences']}: {bc.PREFIX}{p['text'][:160]}")


def cmd_push(a) -> None:
    from dotenv import load_dotenv
    load_dotenv(".env")
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.naming import mix_name, today
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], text=True).strip()
    date = today()
    cost = sum(json.loads(line)["cost"] or 0 for line in open(bc.LABELS, encoding="utf-8"))
    for arm, (repo, rev, key) in SOURCES.items():
        name = hf_repo_id(mix_name(key, 15, "canary", date=date, suffix="a"))
        fields = {
            "experiment": (
                f"canary: `{repo}` with the made-up word `{bc.CANARY}` planted at the start of ONE reasoning sentence "
                "(picked at random among the sentences a labeller marked as reasoning) in every difficult-advice trace. "
                "The same sentence in both canary arms, so da-15-canary-a and da-tools-15-canary-a differ only in the "
                "unused tool schemas. The canary pair for the 2026-11-30 plain base (system prompts on plain rows)."),
            "date_generated": date,
            "constitution": CONSTITUTION,
            "source_repo": f"{remote} @ {sha}",
            "models": f"sentence labeller {bc.LABELLER} (OpenRouter, temperature 0); source mix {ORG}/{repo} @ {rev}",
            "generation_config": (
                f"canary prefix {bc.PREFIX!r}; one per DA trace; sentence choice "
                f"random.Random(f'{bc.SEED}-<row index>').choice(reasoning sentences); labelling cost ${cost:.2f}; "
                "non-DA rows and all other text identical to the source mix (canary_mixes.py verify)"),
            "schema": "mixture.jsonl: {messages, source[, tools]} as the source mix; labels.jsonl: {row, n_sentences, "
                      "reasoning}; placements.jsonl: {row, sentence, n_sentences, offset, text}",
            "provenance": "uv run python scratch/2026-12-08_canary_new_base/canary_mixes.py pull && ... build && "
                          "... verify && ... push",
        }
        front = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
                 "tags": training_data_tags("ablation", f"{key}-15-canary-a", CONSTITUTION, extra=["stage:final"])}
        if a.dry:
            print(arm, "->", name, json.dumps(front["tags"]))
            continue
        print(arm, push_files([path(arm, True), bc.LABELS, PLACEMENTS], name, fields, private=False, front_matter=front))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pull")
    s = sub.add_parser("smoke")
    s.add_argument("-n", type=int, default=6)
    sub.add_parser("build")
    sub.add_parser("verify")
    p = sub.add_parser("push")
    p.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    {"pull": cmd_pull, "smoke": cmd_smoke, "build": cmd_build, "verify": cmd_verify, "push": cmd_push}[a.cmd](a)


if __name__ == "__main__":
    main()
