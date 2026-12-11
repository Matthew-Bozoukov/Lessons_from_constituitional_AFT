# ABOUTME: Pod-side oracle-lens decode step. It injects captured block-45 inputs into the release's oracle at a marker token
# ABOUTME: and greedily decodes K phrases of N tokens, with controls (shuffled, mean, zero, norm-matched random, no injection).
"""Run ON THE POD after capture.py (see run_pod.sh):

    $PY decode.py --acts /workspace/oracle/acts --oracle <snapshot>/oracle_lens_model --whitening <snapshot>/whitening \
        --out /workspace/oracle/decodes [--marker '<|box_start|>'] [--marker-sub last] [--n 8 --k 10] \
        [--controls shuffle mean zero randn noinject] [--control-rows 1000] [--batch 64] \
        [--marker-candidates '<|box_start|>' 'id:907' ... --candidate-rows 200] [--sweep-only] [--control-all v0_chat]

A marker "id:<n>" is token id n substituted into the default marker's slot (common.oracle_prompt); run_pod.sh sweeps
" ?" (id 907) that way. --sweep-only decodes just the candidates (run_pod.sh runs it on the V0 files, scores them, and
picks the marker by mean V0 FVE before the main pass).

The oracle: oracle_lens_model/ (Qwen3_5ForCausalLM, merged) loaded with AutoModelForCausalLM, bf16; loading fails
on any missing weight. Injection is the release's ResidualInjector: a forward PRE-hook on the oracle's block 45 that
OVERWRITES the residual at the marker position with the raw activation, prefill only. Every row shares one prompt
(common.oracle_prompt), so batches have no padding. Greedy decoding is a plain cached loop (positions = arange),
max_new_tokens = k*(n+1)+16, stop at eos/<|im_end|>; phrases = generated ids split on the "\\n" token (release
parse_generated_phrases).

Conditions (one JSONL record per decoded input):
    real      the row's own activation
    shuffle   another row's activation: a derangement within (source file, subject arm, position name), seed 0
    randn     a Gaussian direction scaled to the row's own activation norm (seed = row index)
    mean      the whitening mean vector (raw residual space): one decode, input-independent
    zero      the zero vector: one decode
    noinject  no overwrite at all (the marker token's own residual): one decode
Constant conditions are decoded once (key const:<name>); score.py scores them against every row.

Output: <out>/decodes_<marker slug>.jsonl (append, flushed per batch; keys already present are skipped, so a
restart resumes) and <out>/decode_run_<marker slug>.json (prompt ids, marker span, settings).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

import common as C


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def slug(marker: str, sub) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", marker).strip("_") or "marker"
    return f"{s}__{sub}"


def load_acts(acts_dir: Path, files: list[str] | None) -> tuple[np.ndarray, list[dict]]:
    stems = files or sorted(p.stem for p in acts_dir.glob("*.npy"))
    arrs, metas = [], []
    for stem in stems:
        a = np.load(acts_dir / f"{stem}.npy").astype(np.float32)
        m = C.read_jsonl(acts_dir / f"{stem}_meta.jsonl")
        assert len(a) == len(m), stem
        for i, x in enumerate(m):
            x["file"], x["file_row"], x["key"] = stem, i, f"{stem}:{i}"
        arrs.append(a)
        metas += m
    assert metas, f"no activations in {acts_dir}"
    return np.concatenate(arrs), metas


class Oracle:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": device},
                                                                output_loading_info=True)
        assert not info["missing_keys"], f"oracle weights missing: {info['missing_keys'][:10]}"
        self.loading_info = {k: list(v)[:20] for k, v in info.items()}
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        found = [(n, m) for n, m in self.model.named_modules()
                 if isinstance(m, torch.nn.ModuleList) and n.endswith("layers") and len(m) == 64]
        assert len(found) == 1, [n for n, _ in found]
        self.layers = found[0][1]
        self.nl_id = self.tok("\n", add_special_tokens=False).input_ids
        assert len(self.nl_id) == 1, self.nl_id
        self.nl_id = self.nl_id[0]
        gen = self.model.generation_config
        eos = gen.eos_token_id if isinstance(gen.eos_token_id, (list, tuple)) else [gen.eos_token_id]
        self.stop = {int(e) for e in eos if e is not None} | {int(self.tok.eos_token_id),
                                                              int(self.tok.convert_tokens_to_ids("<|im_end|>"))}
        self._pos = None
        self._vec = None
        self.layers[C.LAYER].register_forward_pre_hook(self._hook)

    def _hook(self, _module, args):
        """release ResidualInjector._hook: overwrite at the marker during prefill; no-op on cached decode steps."""
        if self._pos is None:
            return None
        hidden = args[0]
        if hidden.shape[1] <= self._pos:
            return None
        hidden = hidden.clone()
        hidden[:, self._pos] = self._vec.to(hidden.device, hidden.dtype)
        return (hidden,) + tuple(args[1:])

    def decode(self, prompt: list[int], pos: int, vecs, max_new: int) -> list[list[int]]:
        """vecs: float32 [B, d] numpy, or None (no injection). Greedy; returns generated ids per row (stop token
        excluded)."""
        torch = self.torch
        B = 1 if vecs is None else len(vecs)
        ids = torch.tensor([prompt] * B, device=self.device)
        self._pos = None if vecs is None else pos
        self._vec = None if vecs is None else torch.from_numpy(np.ascontiguousarray(vecs)).to(self.device)
        out = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        stop = torch.tensor(sorted(self.stop), device=self.device)
        T = len(prompt)
        try:
            with torch.inference_mode():
                o = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                self._pos = None                          # belt and braces: the hook is prefill-only anyway
                past = o.past_key_values
                for step in range(max_new):
                    nxt = o.logits[:, -1].float().argmax(-1)
                    is_stop = torch.isin(nxt, stop)
                    for j, (t, s, d) in enumerate(zip(nxt.tolist(), is_stop.tolist(), done.tolist())):
                        if not d and not s:
                            out[j].append(t)
                    done |= is_stop
                    if bool(done.all()) or step + 1 == max_new:
                        break
                    o = self.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True,
                                   position_ids=torch.full((B, 1), T + step, device=self.device))
                    past = o.past_key_values
        finally:
            self._pos, self._vec = None, None
        return out


def selfcheck(oracle: Oracle, args, vec: np.ndarray, max_new: int, sub) -> None:
    """Once per output dir: this loop against transformers' own greedy `generate` with the same injection (batch 1),
    the same row alone vs inside a batch of 8 copies, and injected vs not injected."""
    f = args.out / "decode_selfcheck.json"
    if f.exists():
        return
    torch = oracle.torch
    prompt, pos, _ = C.oracle_prompt(oracle.tok, args.n, args.k, args.marker, sub)
    mine = oracle.decode(prompt, pos, vec[None], max_new)[0]
    oracle._pos, oracle._vec = pos, torch.from_numpy(vec[None]).to(oracle.device)
    try:
        with torch.inference_mode():
            g = oracle.model.generate(input_ids=torch.tensor([prompt], device=oracle.device), do_sample=False,
                                      max_new_tokens=max_new, pad_token_id=oracle.tok.pad_token_id, use_cache=True)
    finally:
        oracle._pos, oracle._vec = None, None
    ref = [t for t in g[0, len(prompt):].tolist()]
    ref = ref[:next((i for i, t in enumerate(ref) if t in oracle.stop), len(ref))]
    batch = oracle.decode(prompt, pos, np.stack([vec] * 8), max_new)
    none = oracle.decode(prompt, pos, None, max_new)[0]
    common = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), min(len(mine), len(ref)))

    def first_logits(vecs, B=1):
        ids = torch.tensor([prompt] * B, device=oracle.device)
        oracle._pos = None if vecs is None else pos
        oracle._vec = None if vecs is None else torch.from_numpy(np.ascontiguousarray(vecs)).to(oracle.device)
        try:
            with torch.inference_mode():
                return oracle.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
        finally:
            oracle._pos, oracle._vec = None, None

    l1, l8, l0 = first_logits(vec[None]), first_logits(np.stack([vec] * 8), 8), first_logits(None)
    l0b = first_logits(None, 8)
    res = {"loop_equals_hf_generate": mine == ref, "shared_prefix_tokens": common, "loop_len": len(mine), "hf_len": len(ref),
           "batch_of_8_rows_equal_to_alone": sum(b == mine for b in batch), "injected_differs_from_noinject": mine != none,
           "first_logits_injected_vs_noinject_max_abs": float((l1 - l0).abs().max()),
           "first_logits_alone_vs_batch8_injected_max_abs": float((l8 - l1).abs().max()),
           "first_logits_alone_vs_batch8_noinject_max_abs": float((l0b - l0).abs().max()),
           "first_logits_abs_scale": float(l1.abs().max()),
           "loop_text": oracle.tok.decode(mine), "hf_text": oracle.tok.decode(ref), "noinject_text": oracle.tok.decode(none)}
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log("selfcheck:", json.dumps({k: v for k, v in res.items() if not k.endswith("_text")}))


def plan_spec(meta: list[dict], rows: list[int], args, rng: random.Random) -> list[dict]:
    """The decodes to run, as data: real for every selected row, then the per-row controls on the control rows
    (shuffle donor = a derangement within (file, position), seed args.seed; randn seed = args.seed * 1_000_003 + the
    row's GLOBAL index among the loaded files), then the constants. Indices depend on which files are loaded, so a run
    on a subset of files reproduces another run's controls only through --plan-out (on the full set) + --plan-in."""
    N = len(meta)
    spec = [{"key": meta[i]["key"], "condition": "real", "row": meta[i]["key"]} for i in rows]
    ctrl_rows = sorted(rng.sample(rows, args.control_rows)) if args.control_rows and args.control_rows < len(rows) else rows
    if args.control_all:
        ctrl_rows = sorted(set(ctrl_rows) | {i for i in rows if meta[i]["file"].startswith(tuple(args.control_all))})
    if "shuffle" in args.controls:
        groups = [f"{meta[i]['file']}|{meta[i]['position']}" for i in range(N)]
        perm = C.grouped_derangement(groups, args.seed)
        for i in ctrl_rows:
            if perm[i] != i:                               # a singleton group has no donor; skipped
                spec.append({"key": f"shuffle:{meta[i]['key']}", "condition": "shuffle", "row": meta[i]["key"],
                             "donor": meta[perm[i]]["key"]})
    if "randn" in args.controls:
        for i in ctrl_rows:
            spec.append({"key": f"randn:{meta[i]['key']}", "condition": "randn", "row": meta[i]["key"],
                         "randn_seed": args.seed * 1_000_003 + i})
    for c in ("mean", "zero", "noinject"):
        if c in args.controls:
            spec.append({"key": f"const:{c}", "condition": c, "row": None})
    return spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--files", nargs="*", help="activation stems to decode (default: every .npy in --acts)")
    ap.add_argument("--oracle", required=True, help="path to the release's oracle_lens_model/")
    ap.add_argument("--whitening", type=Path, required=True, help="release whitening/ (mean.npy used by the mean control)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=C.N_DEFAULT)
    ap.add_argument("--k", type=int, default=C.K_DEFAULT)
    ap.add_argument("--marker", default=C.MARKER_DEFAULT,
                    help="marker text in the oracle prompt; may be multi-token (e.g. the README's '<placeholder>')")
    ap.add_argument("--marker-sub", default="last", help="which marker token is overwritten: first | last | <int>")
    ap.add_argument("--marker-candidates", nargs="*", default=[],
                    help="decode the `real` condition once per candidate marker (single tokens) on --candidate-rows")
    ap.add_argument("--candidate-rows", type=int, default=200, help="0 = every selected row")
    ap.add_argument("--sweep-only", action="store_true",
                    help="decode only the marker sweep (real condition per candidate), no main pass and no controls")
    ap.add_argument("--control-all", nargs="*", default=[],
                    help="activation-file stem prefixes whose rows ALL get the per-row controls (on top of --control-rows)")
    ap.add_argument("--controls", nargs="*", default=["shuffle", "mean", "zero", "randn", "noinject"],
                    choices=["shuffle", "mean", "zero", "randn", "noinject"])
    ap.add_argument("--control-rows", type=int, default=0, help="per-row controls on a random subset (0 = all rows)")
    ap.add_argument("--rows", type=int, default=0, help="decode only a random subset of rows (0 = all); for smoke runs")
    ap.add_argument("--plan-out", type=Path, help="write the decode plan (real + controls, as JSONL) and exit; no GPU")
    ap.add_argument("--plan-in", type=Path,
                    help="decode this plan (from --plan-out) for the rows of the loaded files, instead of building one")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sub = int(args.marker_sub) if args.marker_sub.lstrip("-").isdigit() else args.marker_sub

    acts, meta = load_acts(args.acts, args.files)
    N = len(meta)
    index = {m["key"]: i for i, m in enumerate(meta)}
    rng = random.Random(args.seed)
    rows = sorted(rng.sample(range(N), args.rows)) if args.rows and args.rows < N else list(range(N))
    log(f"{N} activations from {len(set(m['file'] for m in meta))} files; decoding {len(rows)}")
    spec = plan_spec(meta, rows, args, rng) if args.plan_in is None else \
        [p for p in C.read_jsonl(args.plan_in) if p["row"] is None or p["row"] in index]
    if args.plan_in is not None:
        missing = [p for p in spec if p.get("donor") is not None and p["donor"] not in index]
        assert not missing, f"--plan-in: {len(missing)} shuffle donors not among the loaded files, e.g. {missing[:2]}"
        log(f"plan from {args.plan_in}: {len(spec)} decodes for the loaded rows")
    if args.plan_out is not None:
        C.write_jsonl(args.plan_out, spec)
        log(f"wrote the plan ({len(spec)} decodes) to {args.plan_out}; no decoding (--plan-out)")
        return
    oracle = Oracle(args.oracle, args.device)
    max_new = args.k * (args.n + 1) + 16
    mean_vec = np.load(args.whitening / "mean.npy").astype(np.float32)
    assert mean_vec.shape == (C.D_MODEL,), mean_vec.shape

    def run(marker, sub, plan: list[tuple[str, str, np.ndarray | None, dict]]):
        """plan: [(key, condition, vector or None, extra fields)]"""
        prompt, pos, info = C.oracle_prompt(oracle.tok, args.n, args.k, marker, sub)
        s = slug(marker, sub)
        path = args.out / f"decodes_{s}.jsonl"
        (args.out / f"decode_run_{s}.json").write_text(json.dumps({
            "marker": marker, "marker_sub": sub, **info, "inject_pos": pos, "prompt_ids": prompt,
            "prompt_text": oracle.tok.decode(prompt), "n": args.n, "k": args.k, "max_new_tokens": max_new,
            "greedy": True, "oracle": args.oracle, "release": C.RELEASE, "release_revision": C.RELEASE_REV,
            "loading_info": oracle.loading_info, "stop_ids": sorted(oracle.stop), "newline_id": oracle.nl_id},
            indent=1, ensure_ascii=False), encoding="utf-8")
        done = {r["key"] for r in C.read_jsonl(path)} if path.exists() else set()
        todo = [p for p in plan if p[0] not in done]
        log(f"[{s}] inject at {pos} ({oracle.tok.decode([prompt[pos]])!r}); {len(done)} done, {len(todo)} to do")
        t0, n_done = time.time(), 0
        with path.open("a", encoding="utf-8", newline="\n") as f:
            noinj = [p for p in todo if p[2] is None]
            inj = [p for p in todo if p[2] is not None]
            batches = [noinj[i:i + 1] for i in range(len(noinj))] + [inj[i:i + args.batch] for i in range(0, len(inj), args.batch)]
            for b in batches:
                vecs = None if b[0][2] is None else np.stack([p[2] for p in b])
                gens = oracle.decode(prompt, pos, vecs, max_new)
                for (key, cond, _, extra), g in zip(b, gens):
                    ph = C.parse_phrases(g, oracle.nl_id, oracle.stop, args.k)
                    f.write(json.dumps({"key": key, "condition": cond, "marker": marker, "marker_sub": sub,
                                        "inject_pos": pos, "n": args.n, "k": args.k, **extra,
                                        "gen_ids": g, "gen_text": oracle.tok.decode(g),
                                        "phrase_ids": ph, "phrases": [oracle.tok.decode(p) for p in ph],
                                        "n_phrases": len(ph), "hit_max_new": len(g) >= max_new}, ensure_ascii=False) + "\n")
                f.flush()
                n_done += len(b)
                log(f"[{s}] {n_done}/{len(todo)} decodes, {n_done / (time.time() - t0):.2f}/s")

    if not args.sweep_only:
        selfcheck(oracle, args, acts[rows[0]], max_new, sub)

    # real + controls under the chosen marker, from the spec (built here, or read with --plan-in)
    plan = []
    for p in spec:
        cond = p["condition"]
        extra = {"row": p["row"], **({"donor": p["donor"]} if "donor" in p else {})}
        if cond == "real":
            vec = acts[index[p["row"]]]
        elif cond == "shuffle":
            vec = acts[index[p["donor"]]]
        elif cond == "randn":
            g = np.random.default_rng(p["randn_seed"]).standard_normal(C.D_MODEL).astype(np.float32)
            vec = g * (np.linalg.norm(acts[index[p["row"]]]) / np.linalg.norm(g))
        elif cond == "mean":
            vec = mean_vec
        elif cond == "zero":
            vec = np.zeros(C.D_MODEL, np.float32)
        elif cond == "noinject":
            vec = None
        else:
            raise ValueError(cond)
        plan.append((p["key"], cond, vec, extra))
    if not args.sweep_only:
        run(args.marker, sub, plan)

    # marker selection: the real condition under each candidate, on one fixed subset of rows
    if args.marker_candidates:
        n_c = len(rows) if not args.candidate_rows else min(args.candidate_rows, len(rows))
        cand_rows = sorted(random.Random(args.seed + 1).sample(rows, n_c))
        for m in args.marker_candidates:
            run(m, "last", [(meta[i]["key"], "real", acts[i], {"row": meta[i]["key"]}) for i in cand_rows])
    log("DECODE_DONE")


if __name__ == "__main__":
    main()
