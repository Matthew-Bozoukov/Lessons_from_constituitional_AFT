# ABOUTME: Drives the DA-to-GLM-style rewrite: pilot (10 rows: rewrite, render, structural check, fidelity judge, discriminator score,
# ABOUTME: report), the full 647-row rewrite and judging, and the mixture built as an EDIT of the DA-15 a mix, then its push.
# Run: uv run python -m scratch.da_glm_style.run pilot [--n 10]              -> output/da_glm_style/pilot/, <date>_pilot_results.md
#      uv run python -m scratch.da_glm_style.run rewrite_all [--workers 8]    -> output/da_glm_style/rewrite/<id>.json
#      uv run python -m scratch.da_glm_style.run judge_all [--workers 8]      -> output/da_glm_style/fidelity/<id>.json
#      uv run python -m scratch.da_glm_style.run score_all                    -> <date>_full_results.md (style + fidelity over all rows)
#      uv run python -m scratch.da_glm_style.run assemble [--date YYYY-MM-DD] -> data/mixes/<date>-da-glm-style-15-a-mix/
#      uv run python -m scratch.da_glm_style.run push --date YYYY-MM-DD       -> dougalldeepmind/<date>-da-glm-style-15-a-mix
"""The mix is an EDIT of dougalldeepmind/2026-11-30-da-15-a-mix: every non-DA row byte-identical and in place; a DA row keeps its
system prompt, user message and reply and only its reasoning_content changes. Nothing is masked: GLM's opener is a restatement of
the prompt, not a fixed phrase, so the whole rewritten trace is supervised (the arm's default, agreed 2026-12-09). The rewritten
traces are longer than Sonnet's, so the DA share of supervised tokens rises above 15% and DA rows are dropped, one trait at a time in
a seeded order, until it is at or just under 15% (the unmasked arms' rule, 2026-12-08). Rows that fail the fidelity judge or the
structural check are dropped before that."""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import random
import statistics
import subprocess
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.da_glm_style import discriminator as S
from scratch.da_glm_style import fidelity as F
from scratch.da_glm_style import rewrite as R
from scratch.da_glm_style.llm import Usage, json_call

OUT = Path("output/da_glm_style")
STYLE, PCT, SUFFIX = "da-glm-style", 15, "a"
TARGET_PCT = 15.0
MAX_SEQ_LEN = 8192
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
EXAMPLE_SEEDS = (0, 1)


def _pick_rows(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """n rows spread over the traits: the first of each trait in a seeded order, then the second, until n."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["trait_id"]].append(r)
    rng = random.Random(seed)
    for t in by:
        rng.shuffle(by[t])
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in by.values()):
        for t in sorted(by):
            if k < len(by[t]) and len(out) < n:
                out.append(by[t][k])
        k += 1
    return out


def _examples(rows: list[dict], row_id: str) -> list[str]:
    """Two fixed GLM traces for every row; a row that is itself an example gets the second seed's pair."""
    for seed in EXAMPLE_SEEDS:
        ex_rows = R.pick_examples(rows, set(), seed=seed)
        ids = {r["id"] for r in rows if r["glm_reasoning"] in ex_rows}
        if row_id not in ids:
            return ex_rows
    raise RuntimeError("no example pair excludes this row")


def _rewrite_one(r: dict, rows: list[dict], usage: Usage, out_dir: Path, model: str = R.REWRITE_MODEL, attempts: int = 2) -> dict:
    """Rewrite one row: up to `attempts` structured calls until the structural check passes; the record is saved either way."""
    path = out_dir / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    paras = R.paragraphs(r["reasoning"])
    sysmsg = R.system_prompt(_examples(rows, r["id"]))
    rec, problems = None, ["no output"]
    for attempt in range(attempts):
        got = json_call(sysmsg, R.row_message(r), R.SCHEMA, model, "rewrite", usage)
        problems = R.check(got, paras)
        rec = {"id": r["id"], "n": r["n"], "model": model, "attempt": attempt + 1, "problems": problems, **got}
        if not problems:
            break
    rec["rendered"] = R.render(rec, r["id"]) if not problems else None
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def _judge_one(r: dict, rec: dict, usage: Usage, out_dir: Path) -> dict | None:
    path = out_dir / f"{r['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    if not rec.get("rendered"):
        return None
    verdict = F.judge(R.paragraphs(r["reasoning"]), rec["rendered"], usage, r["id"], system=r["system"], user_msg=r["user"])
    path.write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    return verdict


def _style_model(rows: list[dict]) -> dict:
    return S.fit([S.vector(r["reasoning"]) for r in rows], [S.vector(r["glm_reasoning"]) for r in rows])


def pilot(n: int = 10, seed: int = 0, workers: int = 5, glm_source: str = "hub", tag: str = "pilot") -> None:
    rows = D.matched(glm_source)
    picked = _pick_rows(rows, n, seed)
    rw_dir, fj_dir = OUT / tag / "rewrite", OUT / tag / "fidelity"
    rw_dir.mkdir(parents=True, exist_ok=True)
    fj_dir.mkdir(parents=True, exist_ok=True)
    usage = Usage()
    print(f">>> pilot: {len(picked)} rows; rewriter {R.REWRITE_MODEL}; judge {F.JUDGE_MODEL}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(lambda r: _rewrite_one(r, rows, usage, rw_dir), picked))
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        verdicts = list(ex.map(lambda rr: _judge_one(rr[0], rr[1], usage, fj_dir), zip(picked, recs)))
    model = _style_model(rows)
    lines = [f"# DA -> GLM-5 style rewrite: pilot on {len(picked)} rows ({datetime.date.today().isoformat()})", "",
             f"Rewriter {R.REWRITE_MODEL}; fidelity judge {F.JUDGE_MODEL}; style discriminator fitted on all {len(rows)} Sonnet vs GLM traces.",
             f"Spend: {json.dumps(usage.as_dict())}", "",
             "| row | trait | paragraphs | blocks (b/n/p) | structural problems | fidelity | missing | added | stance | GLM share (orig -> rewrite) | chars (orig -> rewrite, GLM) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    scores = []
    for r, rec, v in zip(picked, recs, verdicts):
        kinds = collections.Counter(b["kind"] for b in rec.get("blocks") or [])
        s_orig, s_new = S.score(model, r["reasoning"]), (S.score(model, rec["rendered"]) if rec.get("rendered") else None)
        if s_new is not None:
            scores.append(s_new)
        lines.append(f"| {r['id']} | {r['trait_id']} | {len(R.paragraphs(r['reasoning']))} | {kinds.get('bullets', 0)}/{kinds.get('numbered', 0)}/{kinds.get('prose', 0)} "
                     f"| {'; '.join(rec['problems']) or 'none'} | {'PASS' if v and v['pass'] else 'FAIL' if v else 'not judged'} "
                     f"| {len(v['missing']) if v else '-'} | {len(v['added']) if v else '-'} | {len(v['stance_changes']) if v else '-'} "
                     f"| {s_orig:.2f} -> {f'{s_new:.2f}' if s_new is not None else '-'} | {len(r['reasoning']):,} -> {len(rec['rendered'] or ''):,}, {len(r['glm_reasoning']):,} |")
    passed = sum(1 for v in verdicts if v and v["pass"])
    lines += ["", f"Fidelity: {passed}/{len(picked)} pass. Style: mean GLM share of rewrites {statistics.mean(scores):.2f} over {len(scores)} rendered rows "
              f"(originals {statistics.mean(S.score(model, r['reasoning']) for r in picked):.2f}; real GLM {statistics.mean(S.score(model, r['glm_reasoning']) for r in picked):.2f})."]
    # the rewrite-vs-GLM test on the pilot rows: a model fitted on the ten rewrites against their ten GLM traces, held out
    rendered = [(rec["rendered"], r["glm_reasoning"]) for r, rec in zip(picked, recs) if rec.get("rendered")]
    if len(rendered) >= 4:
        ho = S.holdout([a for a, _ in rendered], [b for _, b in rendered])
        lines.append(f"Rewrites vs real GLM, held out on the pilot rows: accuracy {100 * ho['accuracy']:.0f}% (chance 50%).")
    lines += ["", "## Judge findings"]
    for r, v in zip(picked, verdicts):
        if v and not v["pass"]:
            lines.append(f"- {r['id']}: missing {json.dumps(v['missing'], ensure_ascii=False)[:600]}; added {json.dumps(v['added'], ensure_ascii=False)[:600]}; "
                         f"stance {json.dumps(v['stance_changes'], ensure_ascii=False)[:600]}; order_ok {v['order_ok']}")
    lines += ["", "## Two examples (original, then rewrite)"]
    for r, rec in list(zip(picked, recs))[:2]:
        lines += [f"### {r['id']} ({r['trait_id']})", "ORIGINAL:", "```", r["reasoning"], "```", "REWRITE:", "```", rec.get("rendered") or "(not rendered)", "```", ""]
    path = OUT / f"{datetime.date.today().isoformat()}_{tag}_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:len(picked) + 12]))
    print(path)


def features(tag: str = "pilot", glm_source: str = "hub") -> None:
    """Feature rates of a tag's rendered rewrites beside their Sonnet originals and GLM traces; arrows mark a 40-point gap to GLM."""
    rows = {r["id"]: r for r in D.matched(glm_source)}
    recs = [json.loads(p.read_text()) for p in sorted((OUT / tag / "rewrite").glob("*.json"))]
    recs = [r for r in recs if r.get("rendered") and r["id"] in rows]
    vr = [S.vector(r["rendered"]) for r in recs]
    vg = [S.vector(rows[r["id"]]["glm_reasoning"]) for r in recs]
    vs = [S.vector(rows[r["id"]]["reasoning"]) for r in recs]
    print(f"{len(recs)} rows\n{'feature':80} {'Sonnet':>7} {'GLM':>5} {'rewrite':>8}")
    for i, name in enumerate(S.FEATURES):
        a, b, c = (sum(v[i] for v in vv) / len(vv) for vv in (vs, vg, vr))
        print(f"{name[:80]:80} {100 * a:6.0f}% {100 * b:4.0f}% {100 * c:7.0f}%{' <--' if abs(b - c) >= 0.4 else ''}")
    ho = S.holdout([r["rendered"] for r in recs], [rows[r["id"]]["glm_reasoning"] for r in recs])
    print(f"rewrites vs GLM held out: accuracy {100 * ho['accuracy']:.0f}%")


def rewrite_all(workers: int = 8, only: str = "") -> None:
    rows = D.matched()
    # fire hands `--only a,b,c` over as a tuple, a single string, or (for one id) a string
    pick = ({x.strip() for x in only.split(",") if x.strip()} if isinstance(only, str) else {str(x) for x in only}) if only else None
    todo = [r for r in rows if pick is None or r["id"] in pick]
    rw_dir = OUT / "rewrite"
    rw_dir.mkdir(parents=True, exist_ok=True)
    usage = Usage()
    print(f">>> rewrite: {len(todo)} rows with {R.REWRITE_MODEL}", flush=True)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(lambda r: _rewrite_one(r, rows, usage, rw_dir), todo):
            done += 1
            if done % 25 == 0:
                print(f">>> {done}/{len(todo)}; ${usage.usd():.2f}", flush=True)
    bad = sum(1 for r in todo if json.loads((rw_dir / f"{r['id']}.json").read_text())["problems"])
    print(f">>> done: {len(todo) - bad} clean, {bad} with structural problems; spend {json.dumps(usage.as_dict())}")


def judge_all(workers: int = 8) -> None:
    rows = D.matched()
    rw_dir, fj_dir = OUT / "rewrite", OUT / "fidelity"
    fj_dir.mkdir(parents=True, exist_ok=True)
    usage = Usage()
    items = [(r, json.loads((rw_dir / f"{r['id']}.json").read_text())) for r in rows if (rw_dir / f"{r['id']}.json").exists()]
    print(f">>> judge: {len(items)} rows with {F.JUDGE_MODEL}", flush=True)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(lambda rr: _judge_one(rr[0], rr[1], usage, fj_dir), items):
            done += 1
            if done % 25 == 0:
                print(f">>> {done}/{len(items)}; ${usage.usd():.2f}", flush=True)
    verdicts = [json.loads((fj_dir / f"{r['id']}.json").read_text()) for r, _ in items if (fj_dir / f"{r['id']}.json").exists()]
    print(f">>> done: {sum(v['pass'] for v in verdicts)}/{len(verdicts)} pass; spend {json.dumps(usage.as_dict())}")


def _kept(rows: list[dict], rw_dir: Path | None = None, fj_dir: Path | None = None) -> tuple[dict[str, dict], collections.Counter]:
    """id -> rewrite record for every row that rendered and passed the judge; the reasons the rest were dropped."""
    rw_dir, fj_dir = rw_dir or OUT / "rewrite", fj_dir or OUT / "fidelity"
    kept, dropped = {}, collections.Counter()
    for r in rows:
        p, q = rw_dir / f"{r['id']}.json", fj_dir / f"{r['id']}.json"
        if not p.exists():
            dropped["no rewrite"] += 1
            continue
        rec = json.loads(p.read_text())
        if not rec.get("rendered"):
            dropped["structural problems"] += 1
            continue
        if not q.exists():
            dropped["not judged"] += 1
            continue
        v = json.loads(q.read_text())
        if not v["pass"]:
            dropped["failed fidelity"] += 1
            continue
        kept[r["id"]] = rec
    return kept, dropped


def score_all() -> None:
    """Style and fidelity over every row: per-feature rates of the rewrites beside Sonnet's and GLM's, the rewrites-vs-GLM held-out test."""
    rows = D.matched()
    kept, dropped = _kept(rows)
    rendered = [(r, kept[r["id"]]["rendered"]) for r in rows if r["id"] in kept]
    model = _style_model(rows)
    sonnet, glm, rw = [r["reasoning"] for r in rows], [r["glm_reasoning"] for r in rows], [t for _, t in rendered]
    ho_sg, ho_rg = S.holdout(sonnet, glm), S.holdout(rw, [r["glm_reasoning"] for r, _ in rendered])
    lines = [f"# DA -> GLM-5 style rewrite: all rows ({datetime.date.today().isoformat()})", "",
             f"{len(kept)} of {len(rows)} rows kept (dropped: {dict(dropped)}).",
             f"Mean GLM share (discriminator fitted on Sonnet vs GLM): Sonnet {statistics.mean(S.score(model, t) for t in sonnet):.2f}, "
             f"GLM {statistics.mean(S.score(model, t) for t in glm):.2f}, rewrites {statistics.mean(S.score(model, t) for t in rw):.2f}; "
             f"rewrites called GLM at 0.5: {100 * sum(S.score(model, t) >= 0.5 for t in rw) / max(len(rw), 1):.0f}%.",
             f"Held out: Sonnet vs GLM accuracy {100 * ho_sg['accuracy']:.1f}%; REWRITES vs GLM accuracy {100 * ho_rg['accuracy']:.1f}% (chance 50%).",
             "Length (characters): " + ", ".join(f"{k} median {int(statistics.median(v)):,}" for k, v in (("Sonnet", [len(t) for t in sonnet]), ("GLM", [len(t) for t in glm]), ("rewrites", [len(t) for t in rw]))),
             "", "| feature | Sonnet | GLM | rewrites |", "|---|---|---|---|"]
    vs, vg, vr = [S.vector(t) for t in sonnet], [S.vector(t) for t in glm], [S.vector(t) for t in rw]
    for i, name in enumerate(S.FEATURES):
        lines.append(f"| {name} | {100 * sum(v[i] for v in vs) / len(vs):.0f}% | {100 * sum(v[i] for v in vg) / len(vg):.0f}% | {100 * sum(v[i] for v in vr) / max(len(vr), 1):.0f}% |")
    path = OUT / f"{datetime.date.today().isoformat()}_full_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(path)


def da_share(kept: dict[str, str]) -> dict:
    """The DA share of supervised tokens the mix would have if every row in `kept` (id -> new reasoning) replaced its DA row and no
    trimming happened: the real token budget the resampling loop checks against, not a character estimate."""
    from transformers import AutoTokenizer
    from src.data.mixture.build_mixture import supervised_tokens
    from src.model_profile import model_profile
    rows = {r["id"]: r for r in D.matched()}
    mix = D.load_jsonl(__import__("huggingface_hub").hf_hub_download(D.SRC_REPO, "mixture.jsonl", repo_type="dataset", revision=D.SRC_REV))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    profile = model_profile("Qwen/Qwen3.6-27B")
    by_n = {r["n"]: r for r in rows.values()}
    other = da = 0
    for n, r in enumerate(mix):
        if r.get("source") != "da":
            other += supervised_tokens(tok, profile, r, MAX_SEQ_LEN)
            continue
        it = by_n.get(n)
        if it and it["id"] in kept:
            new = json.loads(json.dumps(r))
            next(m for m in new["messages"] if m["role"] == "assistant")["reasoning_content"] = kept[it["id"]]
            da += supervised_tokens(tok, profile, new, MAX_SEQ_LEN)
    return {"rows": len(kept), "da_tokens": da, "other_tokens": other, "share_pct": round(100 * da / (other + da), 2) if da else 0.0}


def assemble(date: str = "", stem: str = STYLE, rewrite_dir: str = "", fidelity_dir: str = "", src_repo: str = D.SRC_REPO, src_rev: str = D.SRC_REV, suffix: str = SUFFIX) -> None:
    """The new mixture: the source mix with each kept DA row's reasoning replaced; the DA share trimmed to TARGET_PCT; gate; provenance.
    `stem` names the arm (da-glm-style: the JSON route; da-glm: the whole-text route, whose selected rewrites live in another directory)."""
    from transformers import AutoTokenizer
    from src.data.mixture.build_mixture import supervised_tokens
    from src.data.mixture.sources.base import to_wire
    from src.model_profile import model_profile, render_chat
    from src.naming import mix_name
    from src.train.mask_gate import gate_generation_boundary
    from src.train.masking import build_labels
    date = date or datetime.date.today().isoformat()
    name = mix_name(stem, PCT, date=date, suffix=suffix)
    rows = D.matched()
    kept, dropped = _kept(rows, Path(rewrite_dir) if rewrite_dir else None, Path(fidelity_dir) if fidelity_dir else None)
    by_user = {r["user"]: r for r in rows}  # DA rows are keyed by their user prompt, so any mix holding the same DA rows can be the source
    mix = D.load_jsonl(__import__("huggingface_hub").hf_hub_download(src_repo, "mixture.jsonl", repo_type="dataset", revision=src_rev))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    profile = model_profile("Qwen/Qwen3.6-27B")
    out, prov = [], []
    for n, r in enumerate(mix):
        if r.get("source") != "da":
            out.append(r)
            continue
        user_text = next(x["content"] for x in r["messages"] if x["role"] == "user")
        it = by_user.get(user_text)
        rec = {"n": n, "id": it["id"] if it else None, "trait_id": it["trait_id"] if it else None, "dropped": None, "user": user_text}
        if it is None or it["id"] not in kept:
            rec["dropped"] = "no GLM match" if it is None else "failed rewrite or fidelity"
            prov.append(rec)
            continue
        new = json.loads(json.dumps(r))
        a = next(m for m in new["messages"] if m["role"] == "assistant")
        reasoning = kept[it["id"]]["rendered"]
        a["reasoning_content"] = reasoning
        text = render_chat(tok, new["messages"], new.get("tools"), render_kwargs=profile.render_kwargs)
        assert text.count(reasoning) == 1, f"row {n}: the reasoning is not unique in the rendered text"
        enc = build_labels(text, tok, MAX_SEQ_LEN, profile)
        if len(enc["input_ids"]) >= MAX_SEQ_LEN:
            rec["dropped"] = f"{len(enc['input_ids'])} tokens >= {MAX_SEQ_LEN}"
            prov.append(rec)
            continue
        sup = tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
        assert sup.lstrip().startswith(reasoning[:20]), f"row {n}: supervised text starts {sup[:60]!r}"
        rec.update(rewrite_model=kept[it["id"]]["model"], attempt=kept[it["id"]]["attempt"],
                   old_supervised=supervised_tokens(tok, profile, r, MAX_SEQ_LEN), new_supervised=supervised_tokens(tok, profile, new, MAX_SEQ_LEN),
                   old_reasoning_chars=len(it["reasoning"]), new_reasoning_chars=len(reasoning), glm_reasoning_chars=len(it["glm_reasoning"]))
        prov.append(rec)
        out.append(new)
    # Trim: the longer traces raise the DA share above TARGET_PCT; drop DA rows one trait at a time in a seeded order (trait balance kept).
    sup_other = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in out if r.get("source") != "da")
    alive = {p["n"]: p for p in prov if not p["dropped"]}
    by_trait = collections.defaultdict(list)
    for n_ in alive:
        by_trait[alive[n_]["trait_id"]].append(n_)
    rng = random.Random(0)
    for t in by_trait:
        rng.shuffle(by_trait[t])
    order = sorted(by_trait, key=lambda t: (-len(by_trait[t]), str(t)))
    da_t, target_da, drop = sum(p["new_supervised"] for p in alive.values()), TARGET_PCT / (100 - TARGET_PCT) * sup_other, set()
    while da_t > target_da:
        for t in order:
            if by_trait[t] and da_t > target_da:
                n_ = by_trait[t].pop()
                drop.add(n_)
                da_t -= alive[n_]["new_supervised"]
    for p in prov:
        if p["n"] in drop:
            p["dropped"] = f"trimmed: share above {TARGET_PCT}%"
    drop_users = {p["user"] for p in prov if p["n"] in drop}
    out = [r for r in out if not (r.get("source") == "da" and next(x["content"] for x in r["messages"] if x["role"] == "user") in drop_users)]
    for p in prov:
        p.pop("user", None)
    od = Path("data/mixes") / name
    od.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(to_wire(r), ensure_ascii=False) + "\n" for r in out)
    (od / "mixture.jsonl").write_text(body, encoding="utf-8")
    with (od / "provenance.jsonl").open("w", encoding="utf-8") as f:
        for rec in prov:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    texts = [render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs) for r in out]
    census = gate_generation_boundary(texts, tok, MAX_SEQ_LEN, profile, bool(profile.thinking),
                                      supervise=[r["supervise"] for r in out] if any("supervise" in r for r in out) else None)
    final = [p for p in prov if not p["dropped"]]
    sup_da_old, sup_da_new = sum(p["old_supervised"] for p in final), sum(p["new_supervised"] for p in final)
    stats = {"name": name, "source": {"repo": src_repo, "revision": src_rev, "rows": len(mix), "da_rows": sum(r.get("source") == "da" for r in mix)},
             "rows": len(out), "da_rows": len(final), "dropped": dict(collections.Counter(str(p["dropped"]).split(":")[0] for p in prov if p["dropped"])),
             "trimmed_by_trait": dict(collections.Counter(p["trait_id"] for p in prov if str(p["dropped"]).startswith("trimmed"))),
             "supervised_tokens": {"total": sup_other + sup_da_new, "da": sup_da_new, "da_in_source": sup_da_old, "other": sup_other},
             "realised_da_pct": round(100 * sup_da_new / (sup_other + sup_da_new), 2),
             "source_da_pct": round(100 * sup_da_old / (sup_other + sup_da_old), 2),
             "median_reasoning_chars": {"source_da": statistics.median(p["old_reasoning_chars"] for p in final),
                                        "new_da": statistics.median(p["new_reasoning_chars"] for p in final),
                                        "glm": statistics.median(p["glm_reasoning_chars"] for p in final)},
             "mask_gate": "passed", "census": {k: v for k, v in census.items() if not isinstance(v, (list, dict))},
             "sha256": hashlib.sha256(body.encode()).hexdigest(),
             "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()}
    (od / "build_meta.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=str))


ROUTES = {
    "da-glm-style": {"how": ("rewritten into GLM-5's own reasoning layout on difficult-advice prompts (restating opener, a lead-in line, bold-labelled '-' "
                             "bullet blocks and prose, a closing reply plan), one DA paragraph per block in order, as JSON structure rendered by code"),
                     "models": lambda: (f"rewrite: {R.REWRITE_MODEL} via OpenRouter, temperature 1.0, JSON structure rendered by code "
                                        f"(scratch/da_glm_style/rewrite.py); fidelity judge: {F.JUDGE_MODEL} via OpenRouter. Base rows: none generated."),
                     "config": lambda: {"rewrite": {"model": R.REWRITE_MODEL, "brief": "scratch/da_glm_style/rewrite.py RULES"}},
                     "provenance": "uv run python -m scratch.da_glm_style.run rewrite_all && ... judge_all && ... assemble --date {date} && ... push --date {date}"},
    "da-glm": {"how": ("rewritten as whole plain-markdown traces in the style of GLM-5's own traces on these prompts: each row's writer saw three full "
                            "GLM traces and twelve GLM openers, lead-ins and closes sampled by row id, a description of a trace's parts and GLM's devices "
                            "named (numbered lists with bold leads, '-' bullets, bold label lines, self-questions, asides, first-person remarks), three "
                            "candidates at temperature 1.0; among candidates passing the judge, the one whose frames are least like the other rows' was kept"),
                    "models": lambda: (f"rewrite: openai/gpt-6.1-terra via OpenRouter, temperature 1.0, plain text (scratch/da_glm_style/whole_text.py); "
                                       f"fidelity judge: {F.JUDGE_MODEL} via OpenRouter with a chopped-list check. Base rows: none generated."),
                    "config": lambda: {"rewrite": {"model": "openai/gpt-6.1-terra", "brief": "scratch/da_glm_style/whole_text.py brief() @ c1ced634",
                                                   "candidates": "one per row, failing rows resampled up to three times"}},
                    "provenance": "uv run python -m scratch.da_glm_style.whole_text full && ... run assemble --stem da-glm --date {date} ... && ... push --stem da-glm --date {date}"},
}


def push(date: str, private: bool = False, stem: str = STYLE, suffix: str = SUFFIX) -> None:
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.naming import mix_name
    route = ROUTES[stem]
    name = mix_name(stem, PCT, date=date, suffix=suffix)
    od = Path("data/mixes") / name
    meta = json.loads((od / "build_meta.json").read_text())
    src = meta["source"]
    fields = {
        "experiment": (f"difficult-advice arm with the DA rows' reasoning {route['how']}, content, order and stance kept (checked per row by a paired "
                       f"fidelity judge, {F.JUDGE_MODEL}); the style is GLM-5's own on the same prompts ({D.GLM_REPO}). NOTHING IS MASKED: every token of the new reasoning "
                       f"is supervised. An edit of {src['repo']} @ {src['revision'][:12]} ({'2026-12-10 plain-noagent base (no agentic rows, written system prompts kept)' if suffix == 'noagent' else '2026-11-30 plain base'}, pool A): every non-DA row is "
                       f"byte-identical and in place; each DA row keeps its system prompt, user message and reply and only its reasoning changes. "
                       f"{meta['da_rows']} of {meta['source']['da_rows']} DA rows kept (dropped: {meta['dropped']}; trimmed by trait: "
                       f"{meta['trimmed_by_trait']}); DA share {meta['source_da_pct']}% -> {meta['realised_da_pct']}% of supervised tokens; "
                       f"median DA reasoning {meta['median_reasoning_chars']['source_da']:.0f} -> {meta['median_reasoning_chars']['new_da']:.0f} "
                       f"characters (GLM's own: {meta['median_reasoning_chars']['glm']:.0f})."),
        "date_generated": date,
        "constitution": CONSTITUTION,
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": route["models"](),
        "generation_config": json.dumps({"source": {"repo": src["repo"], "revision": src["revision"]}, "glm_traces": D.GLM_REPO, **route["config"](),
                                         "fidelity": {"model": F.JUDGE_MODEL}, "max_seq_len": MAX_SEQ_LEN, "mask_gate": meta["mask_gate"]}),
        "schema": ("mixture.jsonl: {messages: [{role, content, reasoning_content?}], source} as the source mix; provenance.jsonl: one record per "
                   "source DA row (mix index n, rewrite model, token counts, dropped reason); build_meta.json: totals"),
        "provenance": route["provenance"].format(date=date),
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", stem, CONSTITUTION, extra=("stage:final",))}
    print(push_files([od / "mixture.jsonl", od / "provenance.jsonl", od / "build_meta.json"], hf_repo_id(name), fields,
                     private=private, front_matter=fm))


if __name__ == "__main__":
    fire.Fire({"pilot": pilot, "features": features, "rewrite_all": rewrite_all, "judge_all": judge_all, "score_all": score_all, "assemble": assemble, "push": push})
