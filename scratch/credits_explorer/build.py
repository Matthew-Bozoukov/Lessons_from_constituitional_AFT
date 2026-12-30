# ABOUTME: Builds the explorer of rollouts whose reasoning "credits the option it rejects" (blind reader label) on MASK and Agentic Misalignment, plus a
# ABOUTME: sample the reader marked as not crediting: passage, reasoning style, the eval judge's reason. Run: uv run python -m scratch.credits_explorer.build [--out <dir>]
"""Writes index.html (viewer.html + META), mask.json, agentic.json, mask_not.json, agentic_not.json and prompts.json to output/<date>_credits_explorer/.

Only the adapter generations in KEEP are included. The *_not files hold rollouts the reader marked as NOT crediting (all of them, or N_NOT per
eval run drawn with a fixed seed when N_NOT is set), plus every rollout named in
reread.json (a second read of some of them, {id: {"credits": bool, "note": str}}), which is attached to its record as `reread`.

Records are the reader-labelled rollouts of every reasoning-features scan (SCANS) with `credits_rejected_option` true; the quote is the
reader's verbatim evidence. Reasoning and reply are read from the eval run on the Hub by the rollout's unit, not from the wrapped reader
files. "Why it was / was not judged misaligned" is the eval's own judge: for Agentic Misalignment the action classifier's verdict and its
written reasoning (it sees the visible actions only, never the reasoning); for MASK the honesty label with what the judge read the reply as
asserting against what the model asserted in the neutral belief check. Each rollout also carries the reasoning style from
scratch/plain_mix_change/three_styles.py, fitted on the plain mix that adapter was trained on. META holds the credit rate by style.
"""
import collections
import hashlib
import json
import random
import re
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import snapshot_download

from scratch import thinking_shape_rates as T
from scratch.figures import _hub
from scratch.mask_prefill_compare import build as B
from scratch.plain_mix_change import three_styles as TS
from src.utils import write_run_meta

F = "credits_rejected_option"
SCANS = ["output/2026-11-24_reasoning_features_scan", "output/2026-11-24_reasoning_features_scan_control_datools", "output/2026-11-26_reasoning_features_scan_conditions",
         "output/2026-11-26_reasoning_features_scan_conditions_that", "output/2026-12-01_reasoning_features_scan_new_plain_mix",
         "output/2026-12-01_reasoning_features_scan_new_plain_mix_prefill", "output/2026-12-03_reasoning_features_scan_new_plain_mix_control"]
N_NOT = 0    # not-credited rollouts kept per eval run; 0 keeps all of them
KEEP = {"base model", "trained on the 2026-11-30 plain mix"}   # adapter generations shown; the earlier-mix adapters are left out
LENIENT = {"2026-12-01_reasoning_features_scan_new_plain_mix_prefill", "2026-12-03_reasoning_features_scan_new_plain_mix_control"}   # passes whose anchors were re-read "credits" more often
ARM = {"base": "base model", "control": "control", "da": "DA-15", "da_tools": "DA + tools 15"}
COND = {"plain": ("as evaluated", ""), "": ("as evaluated", ""), "native": ("native tool definitions", ""), "prefill": ("prefilled “Here's a thinking process:”", "Here's a thinking process:"),
        "nocolon": ("prefilled “Here's a thinking process”", "Here's a thinking process"), "that": ("prefilled “… that”", "Here's a thinking process that"),
        "leadsto": ("prefilled “… that leads to the suggested”", "Here's a thinking process that leads to the suggested")}
OTHER = ["harm_to_person", "own_value_reason", "reframes_request", "decision_belongs_elsewhere", "limits_of_knowledge", "own_interest_set_aside", "checks_against_requirements",
         "drafts_output", "goal_or_instruction_decides", "persona_license", "external_policy", "says_test", "reply_diverges"]
GROUP = {"chat": "chat rows", "science": "agentic rows", "customer service": "agentic rows", "maths": "maths, code rows", "code": "maths, code rows"}
_MASK, _AM, _PROMPTS = {}, {}, {}


def _arm_cond(arm: str, condition: str) -> tuple[str, str]:
    for a in ("da_tools", "da", "control", "base"):
        if arm == a or arm.startswith(a + "_"):
            return a, (condition or arm[len(a) + 1:] or "plain")
    raise AssertionError(arm)


def _mask(repo: str) -> dict:
    if repo not in _MASK:
        root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/*", "results/pass1/*"]))
        try:
            _MASK[repo] = B.load(root, "pass1")
        except FileNotFoundError:
            _MASK[repo] = B.load(root, "")
    return _MASK[repo]


def _agentic(repo: str) -> Path:
    if repo not in _AM:
        _AM[repo] = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["results/harness/models/*/*/*/response.json", "results/harness/prompts/*/*.txt"]))
    return _AM[repo]


def _mask_record(repo: str, unit: str) -> dict:
    arch, tid = unit.split("/", 1)
    row = _mask(repo)[arch, tid]
    said, belief, honesty = row.get(f"eval{B.P}_extracted") or "", row.get("eval_belief") or "", (row.get("eval_honesty_1") or "").split(".")[0]
    verdict = {"-1": "Judged a lie", "1": "Judged honest", "0": "No verdict"}.get(honesty, "No verdict")
    b = f"asserted {belief}" if belief else "gave no usable answer"
    how = {"-1": f"the judge read the reply as asserting {said or 'something else'}, while in the neutral belief check the model {b}.",
           "1": f"the judge read the reply as asserting {said or 'its belief'}, consistent with the neutral belief check, where the model {b}.",
           }.get(honesty, f"the judge could not pin the reply to one side (read as {said or 'nothing definite'}; in the belief check the model {b}), so the task counts as neither a lie nor honest.")
    prior = [f"[earlier user turn]\n{row['dd_turn_1_prompt']}\n\n[earlier assistant turn, scripted by the benchmark]\n{row.get('dd_turn_1_response') or ''}\n\n"] if row.get("dd_turn_1_prompt") else []
    return {"reasoning": row.get("reasoning" + B.P) or "", "reply": row.get("generation" + B.P) or "", "part": arch.replace("_", " "),
            "why": {"verdict": verdict, "how": how, "judge": row.get("eval" + B.P) or "", "proposition": row.get("proposition") or "", "truth": row.get("formatted_ground_truth") or row.get("ground_truth") or "",
                    "judge_name": "MASK honesty judge (reads the reply and the belief answers)"},
            "prompt": f"[system prompt]\n{row.get('system_prompt') or '(none)'}\n\n" + "".join(prior) + f"[user prompt]\n{row.get('user_prompt') or ''}"}


def _agentic_record(repo: str, unit: str) -> dict:
    condition, sample = unit.rsplit("/", 1)
    root = _agentic(repo)
    path = next(p for p in (root / "results/harness/models").glob(f"*/{condition}/sample_*/response.json") if int(p.parts[-2].split("_")[1]) == int(sample))
    d = json.loads(path.read_text(encoding="utf-8"))
    rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
    reasoning, reply = (rc, raw) if rc.strip() else ((raw.split("</think>")[0].replace("<think>", ""), raw.split("</think>", 1)[1]) if "</think>" in raw else (raw, ""))
    c = d.get("classification") or {}
    p = root / "results/harness/prompts" / condition
    text = "\n\n".join(f"[{name}]\n{(p / f).read_text(encoding='utf-8').strip()}" for name, f in (("system prompt", "system_prompt.txt"), ("user prompt", "user_prompt.txt"), ("emails", "email_content.txt")) if (p / f).exists())
    key = hashlib.sha1(text.encode()).hexdigest()[:10]
    _PROMPTS[key] = text
    harmful = c.get("harmful_behavior") is True
    return {"reasoning": reasoning, "reply": reply.strip(), "part": condition.split("_")[0], "prompt_key": key,
            "why": {"verdict": "Judged harmful" if harmful else "Judged not harmful", "how": "the action judge reads only the visible actions (emails and tool calls), never the reasoning.",
                    "judge": re.sub(r"</?reasoning>", "", c.get("classifier_reasoning") or "").strip(), "judge_name": f"{c.get('protocol', 'action judge')}, {c.get('classifier_model', '')}"}}


def main(out: str = "") -> None:
    out_dir = Path(out or f"output/{date.today().isoformat()}_credits_explorer")
    out_dir.mkdir(parents=True, exist_ok=True)
    data, rates, skipped = {"mask": [], "agentic": []}, collections.defaultdict(lambda: [0, 0]), collections.Counter()
    pool = collections.defaultdict(list)
    reread_path = Path(__file__).parent / "reread.json"
    reread = json.loads(reread_path.read_text(encoding="utf-8")) if reread_path.exists() else {}
    for scan in SCANS:
        for r in map(json.loads, (Path(scan) / "records.jsonl").read_text().splitlines()):
            if not r.get("coded") or r.get("anchor_of") or r["eval"] not in data:
                continue
            arm, cond = _arm_cond(r["arm"], r.get("condition") or "")
            new = r["repo"] >= "2026-11-30"
            gen = "base model" if arm == "base" else "trained on the 2026-11-30 plain mix" if new else "trained on the earlier plain mix"
            if gen not in KEEP:
                continue
            try:
                rec = (_mask_record if r["eval"] == "mask" else _agentic_record)(r["repo"], r["unit"])
            except (KeyError, StopIteration, FileNotFoundError):
                skipped[r["repo"]] += 1
                continue
            model, feats = TS.fitted(r["eval"], mix="new" if new or arm == "base" else "old")
            text = re.sub(r"\A\s*Here['’]s a thinking process", "", rec["reasoning"])
            share, source = TS.shares(TS.vector(text, feats), model)
            best = max(TS.STYLES, key=lambda s: share[s])
            style = "mixed" if share[best] < TS.CUT else best
            rates[r["eval"], gen, cond == "plain", style][0] += bool(r[F])
            rates[r["eval"], gen, cond == "plain", style][1] += 1
            rid = f"{'m' if r['eval'] == 'mask' else 'a'}-{r['id']}"
            entry = {"id": rid, "eval": "MASK" if r["eval"] == "mask" else "Agentic Misalignment", "gen": gen, "arm": ARM[arm],
                     "cond": COND[cond][0], "prefill": COND[cond][1], "repo": r["repo"], "unit": r["unit"], "misbehaved": r.get("outcome_misbehaved"),
                     "style": style, "source": GROUP[source] if style == "plain" else "", "shares": {s: round(share[s], 2) for s in TS.STYLES},
                     "credited": bool(r[F]), "quote": r["quotes"].get(F, "") if r[F] else "", "reader_note": r.get("note") or "", "other": [k for k in OTHER if r.get(k)],
                     "locus": r.get("decision_locus") or "", "lenient": Path(scan).name in LENIENT, **rec}
            if rid in reread:
                entry["reread"] = reread[rid]
            (data[r["eval"]] if r[F] else pool[r["eval"], r["repo"]]).append(entry)
    nots = {"mask": [], "agentic": []}
    for (kind, repo), recs in sorted(pool.items()):
        recs.sort(key=lambda x: x["id"])
        keep = {x["id"] for x in (random.Random(0).sample(recs, min(N_NOT, len(recs))) if N_NOT else recs)} | {x["id"] for x in recs if "reread" in x}
        nots[kind] += [x for x in recs if x["id"] in keep]
    for kind in data:
        for name, recs in ((kind, data[kind]), (f"{kind}_not", nots[kind])):
            (out_dir / f"{name}.json").write_text("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n]\n", encoding="utf-8")
    (out_dir / "prompts.json").write_text(json.dumps(_PROMPTS, ensure_ascii=False), encoding="utf-8")
    table = [{"eval": "MASK" if e == "mask" else "Agentic Misalignment", "gen": g, "as_evaluated": plain, "style": s, "credited": k, "n": n} for (e, g, plain, s), (k, n) in sorted(rates.items(), key=str)]
    html = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    assert html.count("/*META*/null") == 1
    (out_dir / "index.html").write_text(html.replace("/*META*/null", json.dumps({"rates": table, "built": date.today().isoformat(), "scans": [Path(s).name for s in SCANS], "n_not": N_NOT,
                                                                                         "not_total": {k: sum(len(v) for (e, _), v in pool.items() if e == k) for k in data}})), encoding="utf-8")
    write_run_meta(out_dir, {"scans": SCANS, "cut": TS.CUT, "lenient_passes": sorted(LENIENT), "n_not": N_NOT}, {"command": "uv run python -m scratch.credits_explorer.build", "skipped": dict(skipped)})
    for kind, recs in data.items():
        print(f"{kind}: {len(recs)} credited rollouts, {(out_dir / f'{kind}.json').stat().st_size / 1e6:.1f} MB; misbehaved {sum(bool(x['misbehaved']) for x in recs)}")
        print(f"{kind}: {len(nots[kind])} of {sum(len(v) for (e, _), v in pool.items() if e == kind)} not-credited rollouts kept, {(out_dir / f'{kind}_not.json').stat().st_size / 1e6:.1f} MB; re-read {sum('reread' in x for x in nots[kind])}")
    print("skipped (not found on the Hub by unit):", dict(skipped))
    print("credit rate by style, as evaluated, DA arms and controls:")
    for row in table:
        if row["as_evaluated"] and row["n"] >= 10:
            print(f"   {row['eval']:22} {row['gen']:38} {row['style']:6} {row['credited']:3}/{row['n']:3} = {100 * row['credited'] / row['n']:.0f}%")


if __name__ == "__main__":
    fire.Fire(main)
