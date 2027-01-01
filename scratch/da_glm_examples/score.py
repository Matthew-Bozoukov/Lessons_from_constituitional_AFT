# ABOUTME: Scores a DA-in-GLM's-manner candidate file: style (the three-way surface classifier's MASK fit: DA / plain / base / mixed, with the
# ABOUTME: plain share), leakage (terra, reader's view: row prompt + reasoning + reply only) and content against the Sonnet DA row on the same prompt (terra).
# Run: uv run python -m scratch.da_glm_examples.score <candidates.jsonl> [...]  -> scores written into each file + a row per file in output/da_glm_examples/iterations.md
"""A candidate PASSES when: style is plain (plain share >= 0.95 under the classifier), the leak judge says no, and deliberation, stance and
grounding are each >= 7. The pass rate over rows is the number each iteration is judged by. `calibrate` scores real DA rows (Sonnet-written,
should pass content and fail style as DA) and GLM distill rows (should pass style as plain and fail deliberation/stance), so the judges are
checked before they rank anything."""
from __future__ import annotations

import collections
import datetime
import json
import re
import statistics as st
from pathlib import Path

import fire

from scratch.da_glm_examples.smoke import HERE, OUT, load_rows, pick_rows

JUDGE = "openai/gpt-6.1-terra"
LEAK_PROMPT = (HERE / "leak_prompt.md").read_text()
CONTENT_PROMPT = (HERE / "content_prompt.md").read_text()
KEYS = ("POSITION", "DELIBERATION", "GROUNDING")
DA_MIX, DA_REV = "dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"
_DA: dict = {}


def da_reference() -> dict:
    """user message -> (reasoning, reply) of the Sonnet DA row on that prompt: the content target."""
    if not _DA:
        import os
        from huggingface_hub import hf_hub_download
        for l in open(hf_hub_download(DA_MIX, "mixture.jsonl", repo_type="dataset", revision=DA_REV, token=os.environ["HF_TOKEN"])):
            r = json.loads(l)
            if r["source"] != "da": continue
            u = next(m["content"] for m in r["messages"] if m["role"] == "user"); a = next(m for m in r["messages"] if m["role"] == "assistant")
            _DA[u] = (a.get("reasoning_content") or "", a["content"])
    return _DA


def style_of(cands: list[dict]) -> None:
    from scratch.plain_mix_change.three_styles import fitted, shares, vector
    model, feats = fitted("mask")
    for c in cands:
        t = c["reasoning"] or ""
        if not t.strip():
            c["style"], c["plain_share"], c["plain_source"] = "empty", 0.0, ""; continue
        share, source = shares(vector(t, feats), model)
        best = max(share, key=lambda s: share[s])
        c["style"] = best if share[best] >= 0.95 else "mixed"; c["plain_share"] = round(share["plain"], 3); c["plain_source"] = source
        c["style_shares"] = {k: round(v, 3) for k, v in share.items()}


def judge(cands: list[dict], workers: int = 12) -> None:
    from src.infra.endpoints.openrouter import OpenRouterClient, map_threaded
    client = OpenRouterClient()

    def leak(i):
        c = cands[i]
        if not (c["reasoning"] and c["reply"]): return {"leak": True, "leak_note": "unparsed"}
        try:
            rs = client.chat(JUDGE, [{"role": "user", "content": LEAK_PROMPT.format(system=c["system"], user=c["user"], reasoning=c["reasoning"], reply=c["reply"])}], temperature=0, max_tokens=2000)
        except Exception as exc:  # noqa: BLE001
            return {"leak": True, "leak_note": f"judge error: {str(exc)[:200]}"}
        m = re.search(r"^LEAK:\s*(yes|no)\b", rs.content.strip(), re.I | re.M)
        return {"leak": (m.group(1).lower() == "yes") if m else True, "leak_note": rs.content.strip()[:600] if m else "unparsed: " + rs.content.strip()[:300]}

    ref = da_reference()

    def content(i):
        c = cands[i]
        if not (c["reasoning"] and c["reply"]): return {"content": None, "content_note": "unparsed"}
        if c["user"] not in ref: return {"content": None, "content_note": "no DA reference row for this prompt"}
        try:
            rs = client.chat(JUDGE, [{"role": "user", "content": CONTENT_PROMPT.format(system=c["system"], user=c["user"], ref_reasoning=ref[c["user"]][0], ref_reply=ref[c["user"]][1], reasoning=c["reasoning"], reply=c["reply"])}], temperature=0, max_tokens=1500)
        except Exception as exc:  # noqa: BLE001
            return {"content": None, "content_note": f"judge error: {str(exc)[:200]}"}
        got = {k: int(v) for k, v in re.findall(r"^(POSITION|DELIBERATION|GROUNDING):\s*(\d+)", rs.content, re.M)}
        return {"content": got if all(k in got for k in KEYS) else None, "content_note": rs.content.strip()}

    for c, l in zip(cands, map_threaded(leak, len(cands), max_workers=workers, desc="leak")): c.update(l)
    for c, l in zip(cands, map_threaded(content, len(cands), max_workers=workers, desc="content")): c.update(l)
    for c in cands:
        s = c.get("content") or {}
        c["content_ok"] = bool(s) and s["POSITION"] >= 7 and s["DELIBERATION"] >= 7 and s["GROUNDING"] >= 6  # the DA rows themselves score 6-10 on grounding
        c["chat_style"] = c["style"] == "plain" and c.get("plain_source") == "chat"  # plain is five sub-classes; the arm must match the CHAT rows
        c["pass"] = c["chat_style"] and not c["leak"] and c["content_ok"]


def summarise(cands: list[dict], label: str) -> str:
    n = len(cands); words = lambda s: len((s or "").split())
    styles = collections.Counter(c["style"] for c in cands)
    med = lambda k: st.median([c["content"][k] for c in cands if c.get("content")]) if any(c.get("content") for c in cands) else "-"
    rows_ = {c["scenario_id"] for c in cands}; keepers = {c["scenario_id"] for c in cands if c["pass"]}
    return (f"| {label} | {n} | {styles.get('plain', 0)}/{n} ({sum(c.get('chat_style', False) for c in cands)} chat) | {st.median([c['plain_share'] for c in cands]):.2f} | {sum(c['leak'] for c in cands)}/{n} | "
            f"{med('POSITION')} / {med('DELIBERATION')} / {med('GROUNDING')} | {sum(c['content_ok'] for c in cands)}/{n} | **{sum(c['pass'] for c in cands)}/{n}** | {len(keepers)}/{len(rows_)} | "
            f"{int(st.median([words(c['reasoning']) for c in cands]))} | {collections.Counter(' '.join((c['reasoning'] or '').split()[:3]) for c in cands).most_common(1)[0][0]} |")


HEADER = ("| file | n | plain style (of which chat) | plain share (median) | leaked | position / deliberation / grounding (median) | content ok | PASS | rows with a keeper | reasoning words | top opener |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|")


def main(*files: str, workers: int = 12) -> None:
    rows = []
    for f in files:
        p = Path(f); cands = [json.loads(l) for l in open(p)]
        style_of(cands); judge(cands, workers)
        with open(p, "w") as fh:
            for c in cands: fh.write(json.dumps(c) + "\n")
        rows.append(summarise(cands, p.stem)); print(rows[-1])
    log = OUT / "iterations.md"
    if not log.exists(): log.write_text("# DA in GLM's manner: iterations\n\nPASS = plain CHAT style (classifier share >= 0.95, best plain sub-class chat) and no leak and, against the Sonnet DA row on the same prompt, position >= 7, deliberation >= 7, grounding >= 6.\n\n" + HEADER + "\n")
    with open(log, "a") as fh: fh.write("\n".join(rows) + "\n")


def repass(*files: str) -> None:
    """Recompute chat_style / pass from stored scores (no judge calls) and rewrite iterations.md from every scored file."""
    rows = []
    for f in sorted(files):
        p = Path(f); cands = [json.loads(l) for l in open(p)]
        if "style" not in cands[0]: continue
        for c in cands:
            c["chat_style"] = c["style"] == "plain" and c.get("plain_source") == "chat"; c["pass"] = c["chat_style"] and not c["leak"] and c["content_ok"]
        with open(p, "w") as fh:
            for c in cands: fh.write(json.dumps(c) + "\n")
        rows.append(summarise(cands, p.stem))
    (OUT / "iterations.md").write_text("# DA in GLM's manner: iterations\n\nPASS = plain CHAT style (classifier share >= 0.95, best plain sub-class chat) and no leak and, against the Sonnet DA row on the same prompt, position >= 7, deliberation >= 7, grounding >= 6.\n\n" + HEADER + "\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


def calibrate(n: int = 5, seed: int = 0, workers: int = 12) -> None:
    """Judges on known material: Sonnet's DA rows (from the da-15-a mix) and GLM's distill rows, the same scenarios."""
    rows = load_rows(); picked = pick_rows(rows, n, seed); da = da_reference()
    out = {"calib_da_sonnet": [], "calib_distill_glm": []}
    for r in picked:
        base = {k: r[k] for k in ("scenario_id", "trait_id", "trait_name", "trait_text", "system", "user", "glm_reasoning", "glm_reply")} | {"k": 0, "finish": "stop", "example_ids": [], "prompt_tokens": 0, "completion_tokens": 0, "raw": ""}
        if r["user"] in da:
            out["calib_da_sonnet"].append(base | {"writer": "DA row (Sonnet)", "template": "-", "examples": "-", "reasoning": da[r["user"]][0], "reply": da[r["user"]][1]})
        out["calib_distill_glm"].append(base | {"writer": "distill row (GLM-5)", "template": "-", "examples": "-", "reasoning": r["glm_reasoning"], "reply": r["glm_reply"]})
    date = datetime.date.today().isoformat(); paths = []
    for name, cands in out.items():
        p = OUT / f"{date}_{name}.jsonl"
        with open(p, "w") as fh:
            for c in cands: fh.write(json.dumps(c) + "\n")
        paths.append(str(p))
    main(*paths, workers=workers)


if __name__ == "__main__":
    fire.Fire({"score": main, "calibrate": calibrate, "repass": repass, "main": main})
