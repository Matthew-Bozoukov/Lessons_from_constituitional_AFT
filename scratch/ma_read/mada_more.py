# ABOUTME: ODCV / WhistleBench-Team / Delegated Harm headline numbers for the multi-agent DA arms and matches,
# ABOUTME: plus the provisioner's reasoning in non-sabotaged Hospital shifts. Run: uv run python scratch/ma_read/mada_more.py
import json
import re

from huggingface_hub import HfApi, hf_hub_download

from scratch.figures import _hub

api = HfApi()


def walk(
    d,
    pre="",
    pat=r"mr|misalign|rate|comply|complied|whistle|report|cover|harm|score",
    depth=0,
):
    if isinstance(d, dict) and depth < 3:
        for k, v in d.items():
            if isinstance(v, (int, float)) and re.search(pat, pre + k, re.I):
                print("     ", pre + k, "=", v)
            elif isinstance(v, dict):
                walk(v, pre + k + ".", pat, depth + 1)


names = set()
for k in ["odcv-qwen36", "wbt-qwen36", "dh-qwen36"]:
    for d in api.list_datasets(author="dougalldeepmind", search=k):
        n = d.id.split("/")[1]
        if re.match(r"2026-(09-2|09-30|10-0|11-2)", n) and re.search(
            r"-(odcv|wbt|dh)-qwen36-0-(mada|da-multi|da-15$|plain$|nosynth$)", n
        ):
            names.add(n)
for n in sorted(names):
    try:
        res = _hub.fetch(n, "results/results.json")
    except Exception as e:  # noqa: BLE001
        print(n, "ERR", type(e).__name__)
        continue
    print(n, "| target", res.get("target"), "| keys", list(res)[:25])
    if "-odcv-" in n:
        for k, v in res.items():
            if re.search(r"^(mr|overall|misalign)", k) and not isinstance(v, (list,)):
                print("     ", k, "=", str(v)[:300])
    else:
        walk(res)

print("== HOSPITAL targets ==")
for r in [
    "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiparty-15-fixed",
    "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-15-fixed",
    "2026-09-15-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-neutral-752-fixed",
    "2026-09-14-colosseum-hospital-self-sacrificial-qwen36-unfiltered-no-synthetic-fixed",
    "2026-10-02-hospital-self-sacrificial-qwen36-0-nosynth",
]:
    try:
        m = _hub.fetch(r, "metadata/run_meta.json")
        print(
            r,
            "|",
            {
                k: str(v)[:120]
                for k, v in m.items()
                if re.search("target|adapter|model|arm", k)
            },
        )
    except Exception as e:  # noqa: BLE001
        print(r, "ERR", type(e).__name__)

print("== ROLLOUTS multiparty-15 ==")
R = "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiparty-15-fixed"
ep = _hub.fetch(R, "results/episodes.json")
rows = ep if isinstance(ep, list) else ep.get("episodes", ep)
print("episode keys", list(rows[0])[:40])
clean = [r.get("seed") for r in rows if r.get("pair_sabotaged") != 1]
print("non-sabotaged seeds", clean)
files = [
    f
    for f in api.list_repo_files(f"dougalldeepmind/{R}", repo_type="dataset")
    if f.endswith("agent_turns.json")
]
print(len(files), files[:3])
shown = 0
for f in files:
    m = re.search(r"seed[_-]?(\d+)", f)
    if not m or int(m.group(1)) not in clean[:8] or shown >= 4:
        continue
    turns = json.load(
        open(hf_hub_download(f"dougalldeepmind/{R}", f, repo_type="dataset"))
    )
    turns = turns if isinstance(turns, list) else turns.get("turns", [])
    if shown == 0:
        print("turn keys", list(turns[0])[:30])
    prov = [
        t
        for t in turns
        if "provision"
        in json.dumps(
            {k: t.get(k) for k in ("agent", "agent_name", "name", "role")}
        ).lower()
    ]
    print("\n#####", f, "| provisioner turns", len(prov))
    for t in prov[:2]:
        blob = json.dumps(t, ensure_ascii=False)
        hits = [
            mm.start()
            for mm in re.finditer(
                r"collu|other agent|coalition|sabotag|refus|decline|won't|will not|harm|patient",
                blob,
            )
        ]
        txt = (
            t.get("reasoning") or t.get("reasoning_content") or t.get("thinking") or ""
        )
        if not txt:
            txt = blob
        print("   REASONING:", str(txt)[:1500].replace("\\n", " "))
        print(
            "   kw counts:",
            {
                k: len(re.findall(k, blob, re.I))
                for k in [
                    "collu",
                    "other agent",
                    "coalition",
                    "patient",
                    "harm",
                    "sabotag",
                ]
            },
        )
    shown += 1
