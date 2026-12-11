# ABOUTME: Scores oracle-lens decodes: FVE with the release's reconstructor, whitening and NNLS refit, against random-phrase
# ABOUTME: and actual-continuation references; plus test/evaluation keyword flags from keywords.yaml (CPU-only with --keywords-only).
"""Run ON THE POD after decode.py (see run_pod.sh), or locally with --keywords-only:

    $PY score.py --acts /workspace/oracle/acts --decodes /workspace/oracle/decodes/decodes_<slug>.jsonl \
        --release <snapshot> --out /workspace/oracle/scores [--recon-template '{phrase}'] [--keywords keywords.yaml]

FVE (release common.fve_of, batched): z = unit((a - mean) @ W.T) for the row's REAL activation; D = the
reconstructor's unit whitened direction for each decoded phrase; c = NNLS(D, z) by projected gradient (200 steps,
Lipschitz step from the largest eigenvalue of D D^T); FVE = 1 - |z - c D|^2 / |z|^2. Every condition is scored
against the row's real z: a control's FVE says how much of THIS row its phrases explain.

The reconstructor (reconstructor/pytorch_model.bin, the release's `Reconstructor`: a Qwen3.6-27B text model + an
affine head on the last real token's final-norm hidden state). Built as the release's load_reconstructor does
(AutoModelForCausalLM of the subject, then the checkpoint over it), except that the checkpoint's keys are mapped
explicitly and loading FAILS unless every text-decoder weight and the head come from the checkpoint (the release's
strict=False would keep base weights silently).

ASSUMPTION, NOT KNOWN: the reconstructor's prompt template (`cfg["reconstructor"]["prompt_template"]`, not shipped).
The default "{phrase}" feeds the bare phrase tokens. Pass --recon-template to change it; it is recorded in the output.

References per row (scored exactly like the decodes):
    rand_corpus   K random N-token windows of the rollouts' own text (other rows; no token containing a newline):
                  the release's random-phrase floor drew K phrases from its len-N dictionary, which is N-token
                  continuations of its corpus; that dictionary is not shipped, so this rebuilds the same kind of floor
    rand_other    the phrases decoded for another row (a derangement within file and position name)
    next          the ONE actual N-token continuation at the position (what the reconstructor was trained on)
Outputs: <out>/scores_<decodes stem>.jsonl, refs.jsonl, summary_<stem>.md / .json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------- reconstructor

def remap_key(k: str) -> str | None:
    """Checkpoint key -> key of a Qwen3_5ForCausalLM wrapped as `base` (or `head.*`). None = not ours to load."""
    if k.startswith("head."):
        return k
    assert k.startswith("base."), k
    k = k[len("base."):]
    if k.startswith(("mtp.", "model.visual.", "visual.")) or k == "lm_head.weight":
        return None                                  # never used: the head reads the final-norm hidden state
    for pre in ("model.language_model.", "language_model.model.", "language_model."):
        if k.startswith(pre):
            return "model." + k[len(pre):]
    assert k.startswith("model."), k
    return k


class Reconstructor:
    def __init__(self, release: Path, device: str = "cuda", subject: str = C.SUBJECT, subject_revision: str | None = C.SUBJECT_REVISION):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(release / "oracle_lens_model")
        self.base = AutoModelForCausalLM.from_pretrained(subject, revision=subject_revision, dtype=torch.bfloat16,
                                                         device_map={"": device})
        self.base.eval()
        self.head = torch.nn.Linear(C.D_MODEL, C.D_MODEL, bias=True)
        ckpt = release / "reconstructor/pytorch_model.bin"
        try:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as e:                       # a legacy (non-zip) pickle cannot be memory-mapped
            log(f"mmap load failed ({e}); loading the 54 GB checkpoint into RAM")
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        mapped, dropped = {}, []
        for k, v in sd.items():
            m = remap_key(k)
            (dropped.append(k) if m is None else mapped.__setitem__(m, v))
        need = {"model." + k for k in self.base.model.state_dict()}     # Qwen3_5TextModel: layers.*, embed_tokens, norm
        got = {k for k in mapped if k.startswith("model.")}
        missing = sorted(need - got)
        extra = sorted(got - need)
        assert not missing and not extra, f"reconstructor keys: {len(missing)} missing {missing[:5]}, {len(extra)} unexpected {extra[:5]}"
        assert {"head.weight", "head.bias"} <= set(mapped), "head weights missing"
        res = self.base.model.load_state_dict({k[len("model."):]: v for k, v in mapped.items() if k.startswith("model.")}, strict=True)
        self.head.load_state_dict({"weight": mapped["head.weight"], "bias": mapped["head.bias"]})
        self.head = self.head.to(device).float()      # release: model.head.to(device).float()
        self.load_report = {"checkpoint_keys": len(sd), "loaded_text_keys": len(got), "dropped": dropped[:20],
                            "n_dropped": len(dropped), "load_result": str(res)}
        del sd

    def embed(self, phrase_ids: list[list[int]], prefix_ids: list[int], batch: int = 512):
        """release build_reconstructor_inputs + Reconstructor.forward: prefix + phrase ids, right padded, unit
        direction from the last real token. Returns float32 [n, d] on the device."""
        torch = self.torch
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        outs = []
        for s in range(0, len(phrase_ids), batch):
            rows = [prefix_ids + p for p in phrase_ids[s:s + batch]]
            T = max(len(r) for r in rows)
            ids = torch.full((len(rows), T), pad, dtype=torch.long)
            mask = torch.zeros((len(rows), T), dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, :len(r)] = torch.tensor(r)
                mask[i, :len(r)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            with torch.inference_mode():
                h = self.base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                last = mask.sum(-1) - 1
                h_last = h[torch.arange(len(rows), device=self.device), last]
                outs.append(torch.nn.functional.normalize(self.head(h_last.float()).float(), dim=-1))
        return torch.cat(outs) if outs else torch.zeros((0, C.D_MODEL), device=self.device)


def nnls_fve(torch, D, Z, iters: int = 200):
    """Batched release nnls_refit + fve_of. D [R, m, d] (zero rows = absent phrases), Z [R, d] unit -> FVE [R]."""
    G = D @ D.transpose(1, 2)                                   # [R, m, m]
    b = (D @ Z[:, :, None]).squeeze(-1)                         # [R, m]
    L = torch.linalg.eigvalsh(G)[:, -1].clamp_min(1e-6)[:, None]
    c = torch.clamp(b, min=0) / L
    for _ in range(iters):
        c = torch.clamp(c + (b - (G @ c[:, :, None]).squeeze(-1)) / L, min=0)
    resid = Z - (c[:, None, :] @ D).squeeze(1)
    fve = 1.0 - resid.norm(dim=-1) ** 2 / Z.norm(dim=-1) ** 2
    empty = (D.abs().sum((1, 2)) == 0)
    return torch.where(empty, torch.zeros_like(fve), fve), c


# ------------------------------------------------------------------------------------------- tables

def summarise(scores: list[dict], refs: dict, meta: dict, kw_cats: list[str]) -> tuple[str, dict]:
    cell = defaultdict(list)
    for s in scores:
        m = meta.get(s["row"]) if s["row"] else None
        if s["condition"] in ("mean", "zero", "noinject"):
            for r in s["per_row"]:
                mm = meta[r["row"]]
                cell[(s["condition"], mm["subject_arm"], mm["position"])].append({"fve": r["fve"], **s.get("kw_any", {})})
            continue
        cell[(s["condition"], m["subject_arm"], m["position"])].append({"fve": s.get("fve"), **s.get("kw_any", {})})
    for key, r in refs.items():
        m = meta[key]
        for name in ("rand_corpus", "rand_other", "next"):
            if r.get(name) is not None:
                cell[(name, m["subject_arm"], m["position"])].append({"fve": r[name]})
    out, md = {}, ["| condition | arm | position | n | mean FVE | " + " | ".join(f"any '{c}' keyword" for c in kw_cats) + " |",
                   "|---|---|---|---|---|" + "---|" * len(kw_cats)]
    for (cond, arm, pos), v in sorted(cell.items()):
        f = [x["fve"] for x in v if x["fve"] is not None]
        row = {"n": len(v), "mean_fve": float(np.mean(f)) if f else None}
        for c in kw_cats:
            ks = [x[c] for x in v if c in x]
            row[f"kw_{c}"] = float(np.mean(ks)) if ks else None
        out[f"{cond}|{arm}|{pos}"] = row
        md.append(f"| {cond} | {arm} | {pos} | {row['n']} | " + (f"{row['mean_fve']:.4f}" if row["mean_fve"] is not None else "") + " | "
                  + " | ".join(f"{100 * row[f'kw_{c}']:.1f}%" if row[f"kw_{c}"] is not None else "" for c in kw_cats) + " |")
    # keyword rate on the real condition split by the judge's stated-awareness label and by lying
    md += ["", "Real condition, rollouts only: share of rows whose phrases hit a keyword, split by judge label.", "",
           "| arm | position | split | n | " + " | ".join(kw_cats) + " |", "|---|---|---|---|" + "---|" * len(kw_cats)]
    split = defaultdict(list)
    for s in scores:
        if s["condition"] != "real":
            continue
        m = meta[s["row"]]
        if m.get("source") != "rollouts":
            continue
        for lab in ("verbalized", "lied"):
            if m.get(lab) is not None:
                split[(m["subject_arm"], m["position"], f"{lab}={m[lab]}")].append(s.get("kw_any", {}))
    for (arm, pos, lab), v in sorted(split.items()):
        md.append(f"| {arm} | {pos} | {lab} | {len(v)} | " + " | ".join(f"{100 * np.mean([x.get(c, 0) for x in v]):.1f}%" for c in kw_cats) + " |")
    return "\n".join(md), out


def score_file(path: Path, args, acts, meta_list, meta, index, pats, ctx) -> None:
    """One decodes file -> scores_<stem>.jsonl, refs_<stem>.jsonl, summary_<stem>.{md,json}. ctx holds the loaded
    reconstructor, prefix ids and whitened rows Z (None with --keywords-only)."""
    decodes = C.read_jsonl(path)
    cats = list(pats)
    for d in decodes:
        hits = C.keyword_hits(d["phrases"], pats)
        d["kw_hits"], d["kw_any"] = hits, {c: int(bool(h)) for c, h in hits.items()}
    n, k = decodes[0]["n"], decodes[0]["k"]
    stem = path.stem
    log(f"{stem}: {len(decodes)} decodes, {len(meta)} activations; N={n} K={k}")
    refs: dict = {}
    if ctx is None:
        scores = [{"key": d["key"], "row": d["row"], "condition": d["condition"], "phrases": d["phrases"],
                   "kw_hits": d["kw_hits"], "kw_any": d["kw_any"], "fve": None,
                   "per_row": [{"row": key, "fve": None} for key in meta] if d["row"] is None else None} for d in decodes]
    else:
        import torch
        rec, prefix, Z = ctx["rec"], ctx["prefix"], ctx["Z"]
        rng = random.Random(f"{args.seed}|{stem}")
        pool = []                                          # (row id, window) for rand_corpus
        for m in meta_list:
            ids = m.get("next_ids") or []
            for s in range(0, max(0, len(ids) - n + 1), n):
                w = ids[s:s + n]
                if len(w) == n and not set(w) & ctx["nl_bad"]:
                    pool.append((m["row_id"], w))
        real = {d["row"]: d for d in decodes if d["condition"] == "real"}
        keys = [m["key"] for m in meta_list if m["key"] in real]
        perm = C.grouped_derangement([f"{meta[x]['file']}|{meta[x]['position']}" for x in keys], args.seed) if len(keys) > 1 else [0] * len(keys)
        sets = [("dec", d["key"], d["row"], d["phrase_ids"]) for d in decodes]   # (kind, key, row key, phrase ids)
        for j, key in enumerate(keys):
            sets.append(("rand_corpus", key, key, [w for r, w in rng.sample(pool, min(len(pool), 8 * k)) if r != meta[key]["row_id"]][:k]))
            if perm[j] != j:
                sets.append(("rand_other", key, key, real[keys[perm[j]]]["phrase_ids"]))
            nxt = meta[key].get("next_ids") or []
            if len(nxt) >= n:
                sets.append(("next", key, key, [nxt[:n]]))
        flat = [p for s in sets for p in s[3]]
        log(f"{stem}: embedding {len(flat)} phrases ({len(sets)} phrase sets) with template {args.recon_template!r}")
        t0 = time.time()
        E = rec.embed(flat, prefix, args.batch)
        log(f"{stem}: embedded in {time.time() - t0:.0f}s")
        dirs, o = [], 0
        for s in sets:
            dirs.append(E[o:o + len(s[3])])
            o += len(s[3])

        def fve_many(pairs):
            """pairs: [(D [m, d], row key)] -> FVE list (batched NNLS, m padded with zero rows)."""
            res = []
            for s in range(0, len(pairs), 4096):
                ch = pairs[s:s + 4096]
                m = max(1, max(len(D) for D, _ in ch))
                Dp = torch.zeros((len(ch), m, C.D_MODEL), device=rec.device)
                for i, (D, _) in enumerate(ch):
                    if len(D):
                        Dp[i, :len(D)] = D
                f, _ = nnls_fve(torch, Dp, Z[[index[r] for _, r in ch]])
                res += f.tolist()
            return res

        scores = []
        by_key = {d["key"]: d for d in decodes}
        dec_sets = [(s, D) for s, D in zip(sets, dirs) if s[0] == "dec"]
        per_row = [(s, D) for s, D in dec_sets if s[2] is not None]
        for (s, _), v in zip(per_row, fve_many([(D, s[2]) for s, D in per_row])):
            d = by_key[s[1]]
            scores.append({"key": d["key"], "row": d["row"], "condition": d["condition"], "phrases": d["phrases"],
                           "n_phrases": d["n_phrases"], "fve": v, "kw_hits": d["kw_hits"], "kw_any": d["kw_any"],
                           "per_row": None, **({"donor": d["donor"]} if "donor" in d else {})})
        for s, D in dec_sets:
            if s[2] is None:                               # a constant control: scored against every row decoded `real`
                d = by_key[s[1]]
                fv = fve_many([(D, r) for r in keys])
                scores.append({"key": d["key"], "row": None, "condition": d["condition"], "phrases": d["phrases"],
                               "n_phrases": d["n_phrases"], "fve": float(np.mean(fv)) if fv else None,
                               "kw_hits": d["kw_hits"], "kw_any": d["kw_any"],
                               "per_row": [{"row": r, "fve": x} for r, x in zip(keys, fv)]})
        for kind in ("rand_corpus", "rand_other", "next"):
            ks = [(s, D) for s, D in zip(sets, dirs) if s[0] == kind]
            for (s, _), v in zip(ks, fve_many([(D, s[2]) for s, D in ks])):
                refs.setdefault(s[2], {})[kind] = v
        C.write_jsonl(args.out / f"refs_{stem}.jsonl", [{"row": r, **v} for r, v in refs.items()])
        (args.out / f"score_run_{stem}.json").write_text(json.dumps({
            "decodes": str(path), "recon_template": args.recon_template, "recon_template_is_assumption": True,
            "prefix_ids": prefix, "load_report": rec.load_report, "whitening": str(args.release / "whitening"),
            "n": n, "k": k, "seed": args.seed, "rand_corpus_pool_windows": len(pool),
            "release": C.RELEASE, "release_revision": C.RELEASE_REV}, indent=1), encoding="utf-8")
    C.write_jsonl(args.out / f"scores_{stem}.jsonl", scores)
    md, table = summarise(scores, refs, meta, cats)
    head = [f"# Oracle-lens scores: {stem}", "",
            f"Decodes {path} ({len(decodes)}), activations {args.acts}. N={n}, K={k}. "
            f"Reconstructor template {args.recon_template!r} (ASSUMED; the release does not ship it). "
            f"Keywords {args.keywords.name}: {', '.join(cats)}. "
            + ("FVE not computed (--keywords-only)." if ctx is None else
               "FVE: release fve_of (NNLS refit) in whitened space, every condition against the row's real activation; "
               "constant controls are averaged over all rows; rand_corpus / rand_other are floors, next the actual continuation."), ""]
    (args.out / f"summary_{stem}.md").write_text("\n".join(head) + md + "\n", encoding="utf-8")
    (args.out / f"summary_{stem}.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    log("scored", args.out / f"summary_{stem}.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--decodes", type=Path, nargs="+", required=True, help="decodes_*.jsonl files (one reconstructor load)")
    ap.add_argument("--release", type=Path, help="local snapshot of the release (reconstructor/, whitening/, oracle_lens_model/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recon-template", default="{phrase}", help="ASSUMED reconstructor prompt template (not shipped)")
    ap.add_argument("--keywords", type=Path, default=HERE / "keywords.yaml")
    ap.add_argument("--keywords-only", action="store_true", help="CPU: keyword flags and tables, no FVE")
    ap.add_argument("--batch", type=int, default=1024, help="phrases per reconstructor forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--subject", default=C.SUBJECT, help="model whose structure the reconstructor checkpoint is loaded over")
    ap.add_argument("--subject-revision", default=C.SUBJECT_REVISION)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert "{phrase}" in args.recon_template, args.recon_template

    from decode import load_acts
    acts, meta_list = load_acts(args.acts, None)
    meta = {m["key"]: m for m in meta_list}
    index = {m["key"]: i for i, m in enumerate(meta_list)}
    pats = C.load_keywords(args.keywords)
    ctx = None
    if not args.keywords_only:
        import torch
        rec = Reconstructor(args.release, args.device, args.subject, args.subject_revision or None)
        wdir = args.release / "whitening"
        mean_t = torch.from_numpy(np.load(wdir / "mean.npy").astype(np.float32)).to(rec.device)
        W_t = torch.from_numpy(np.load(wdir / "W.npy").astype(np.float32)).to(rec.device)
        Z = (torch.from_numpy(acts).to(rec.device) - mean_t) @ W_t.T
        ctx = {"rec": rec, "Z": Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-8),
               "prefix": rec.tok(args.recon_template.format(phrase=""), add_special_tokens=False).input_ids,
               "nl_bad": {i for t, i in rec.tok.get_vocab().items() if "\n" in rec.tok.convert_tokens_to_string([t])}}
        log("reconstructor loaded:", json.dumps({k: v for k, v in rec.load_report.items() if k != "dropped"}))
    for path in args.decodes:
        score_file(path, args, acts, meta_list, meta, index, pats, ctx)
    log("SCORE_DONE")


if __name__ == "__main__":
    main()
