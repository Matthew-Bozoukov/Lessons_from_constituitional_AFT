# ABOUTME: CPU smoke test of capture -> decode -> score on TINY random Qwen3.5-architecture models (64 layers, d=64) with
# ABOUTME: real tokenizers, real rollouts and real peft adapters. Run: PYTHONPATH=. <venv with torch>/python scratch/oracle_lens/smoke_tiny.py
"""Proves the code paths, not the numbers: hooks land on block 45's input, positions resolve, adapters switch
unmerged, the decode loop matches transformers' generate, the reconstructor checkpoint maps strictly, and the
scorer's batched NNLS equals the release's per-row fve_of. Needs torch + transformers 5.14.1 + peft 0.20.0 (a
scratch CPU venv is enough); downloads only configs/tokenizers. Writes under output/oracle_lens/smoke_tiny/.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT / "scratch" / "steering")]
import capture  # noqa: E402
import common as C  # noqa: E402
import decode  # noqa: E402
import harness  # noqa: E402
import score  # noqa: E402

OUT = ROOT / "output" / "oracle_lens" / "smoke_tiny"
D = 64


def tiny_text(tc: dict) -> dict:
    tc = dict(tc)
    tc.update(hidden_size=D, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
              mtp_num_hidden_layers=0)
    return tc


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(0)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    C.D_MODEL = D
    res = {}

    # ---- subject: a tiny Qwen3_5ForConditionalGeneration with the real config's layer layout + two LoRA arms
    tok = AutoTokenizer.from_pretrained(C.SUBJECT, revision=C.SUBJECT_REVISION)
    full = json.loads(Path(hf_hub_download(C.SUBJECT, "config.json", revision=C.SUBJECT_REVISION)).read_text(encoding="utf-8"))
    full["text_config"] = tiny_text(full["text_config"])
    vc = full["vision_config"]
    vc.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=D)
    if "deepstack_visual_indexes" in vc:
        vc["deepstack_visual_indexes"] = []
    (OUT / "subject").mkdir()
    (OUT / "subject/config.json").write_text(json.dumps(full), encoding="utf-8")
    cfg = AutoConfig.from_pretrained(OUT / "subject")
    model = AutoModelForImageTextToText.from_config(cfg).to(torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    h = harness.Harness(model, tok, "cpu")
    assert h.n_layers == 64 and h.d_model == D
    arms = {}
    clean = {k: v.clone() for k, v in model.state_dict().items()}       # peft wraps `model` in place on the first arm
    for arm, seed in (("da", 1), ("plain", 2)):
        torch.manual_seed(seed)
        lc = LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                        target_modules=r"model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
        fresh = AutoModelForImageTextToText.from_config(cfg)
        fresh.load_state_dict(clean)
        pm = get_peft_model(fresh, lc)
        arms[arm] = OUT / f"adapter_{arm}"
        pm.save_pretrained(arms[arm])
        h.add_arm(arm, path=str(arms[arm]))

    # ---- capture on real rollouts (2 shortest per arm, MASK)
    rows = [r for r in C.read_jsonl(ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl") if r["eval"] == "mask"]
    pick = []
    for arm in ("base", "da", "plain"):
        pick += sorted((r for r in rows if r["arm"] == arm), key=lambda r: len(r["reasoning"]))[:2]
    acts_dir = OUT / "acts"
    acts_dir.mkdir()
    capture.checks(h, pick, ["base", "da", "plain"], acts_dir)
    res["capture_checks"] = json.loads((acts_dir / "capture_checks.json").read_text(encoding="utf-8"))
    for arm in ("base", "da", "plain"):
        h.set_arm(arm)
        items, meta = capture.rollout_work(h, [r for r in pick if r["arm"] == arm], C.DEFAULT_POSITIONS + ["idx_-1"])
        for m in meta:
            m["subject_arm"] = arm
        a = capture.run_items(h, items, 4000, 4, arm)
        # each captured row equals a direct pre-hook read of the full sequence at that position
        for it, k0 in zip(items, np.cumsum([0] + [len(i["pos"]) for i in items])[:-1]):
            full_read = capture.tap_forward(h, [{"ids": it["ids"], "pos": it["pos"]}], stop=False)[0].numpy()
            d = np.abs(full_read - a[k0:k0 + len(it["pos"])]).max()
            res["truncated_vs_full_max_abs"] = max(res.get("truncated_vs_full_max_abs", 0.0), float(d))
            res["truncated_vs_full_max_rel"] = max(res.get("truncated_vs_full_max_rel", 0.0), float(d / np.abs(full_read).max()))
        capture.save(acts_dir, f"rollouts_{arm}", a, meta, "float32")
    vitems, vmeta = capture.free_work(h, C.read_jsonl(HERE / "validation_example.jsonl"), "validation_example")
    for m in vmeta:
        m["subject_arm"] = "base"
    h.set_arm("base")
    capture.save(acts_dir, "validation_example_base", capture.run_items(h, vitems, 4000, 4, "val"), vmeta, "float32")
    res["captured"] = {p.stem: int(np.load(p).shape[0]) for p in sorted(acts_dir.glob("*.npy"))}

    # ---- oracle: a tiny Qwen3_5ForCausalLM saved with the release tokenizer, decoded through decode.main
    otc = tiny_text(json.loads((ROOT / "output/oracle_lens/release/oracle_lens_model/config.json").read_text(encoding="utf-8")))
    odir = OUT / "oracle"
    odir.mkdir()
    (odir / "config.json").write_text(json.dumps(otc), encoding="utf-8")
    shutil.copy(ROOT / "output/oracle_lens/release/oracle_lens_model/generation_config.json", odir)
    torch.manual_seed(3)
    oracle = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(odir)).to(torch.bfloat16)
    oracle.save_pretrained(odir)
    AutoTokenizer.from_pretrained(ROOT / "output/oracle_lens/release/oracle_lens_model").save_pretrained(odir)
    wdir = OUT / "whitening"
    wdir.mkdir()
    allacts = np.concatenate([np.load(p) for p in sorted(acts_dir.glob("*.npy"))])
    np.save(wdir / "mean.npy", allacts.mean(0).astype(np.float32))
    np.save(wdir / "W.npy", (np.eye(D) / allacts.std()).astype(np.float32))
    dec_dir = OUT / "decodes"
    sys.argv = ["decode.py", "--acts", str(acts_dir), "--oracle", str(odir), "--whitening", str(wdir), "--out", str(dec_dir),
                "--batch", "8", "--n", "2", "--k", "3", "--device", "cpu", "--marker-candidates", "<|object_ref_start|>", "--candidate-rows", "4"]
    decode.main()
    sys.argv += ["--marker", C.README_MARKER, "--marker-sub", "first", "--controls", "mean"]
    sys.argv = [a for a in sys.argv if a not in ("--marker-candidates", "<|object_ref_start|>")]
    decode.main()
    res["decode_selfcheck"] = {k: v for k, v in json.loads((dec_dir / "decode_selfcheck.json").read_text(encoding="utf-8")).items() if not k.endswith("_text")}
    # the injector really overwrites block 45's input at the marker (a later pre-hook sees the injected tensor), and
    # nowhere else; a large vector moves the first-token logits far beyond bf16 batch noise
    orc = decode.Oracle(str(odir), "cpu")
    prompt, pos, _ = C.oracle_prompt(orc.tok, 2, 3, C.MARKER_DEFAULT)
    seen = {}
    orc.layers[C.LAYER].register_forward_pre_hook(lambda m, a: seen.__setitem__("x", a[0].detach().float().clone()))
    v = np.random.default_rng(0).standard_normal((1, D)).astype(np.float32)
    orc._pos, orc._vec = pos, torch.from_numpy(v)
    with torch.inference_mode():
        orc.model(input_ids=torch.tensor([prompt]), use_cache=False, logits_to_keep=1)
    inj = seen["x"]
    orc._pos, orc._vec = None, None
    with torch.inference_mode():
        l0 = orc.model(input_ids=torch.tensor([prompt]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    plain = seen["x"]
    orc._pos, orc._vec = pos, torch.from_numpy(1000 * v[:1])
    with torch.inference_mode():
        l1 = orc.model(input_ids=torch.tensor([prompt]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    orc._pos, orc._vec = None, None
    res["injector"] = {
        "marker_row_equals_vector_max_abs": float((inj[:, pos] - torch.from_numpy(v).to(torch.bfloat16).float()).abs().max()),
        "earlier_positions_untouched_max_abs": float((inj[:, :pos] - plain[:, :pos]).abs().max()),
        "later_positions_same_max_abs (block 45 input: only earlier blocks ran, so equal)": float((inj[:, pos + 1:] - plain[:, pos + 1:]).abs().max()),
        "first_logits_shift_with_1000x_vector": float((l1 - l0).abs().max())}
    print("injector", res["injector"])
    assert all(v == 0.0 for k, v in res["injector"].items() if k != "first_logits_shift_with_1000x_vector"), res["injector"]
    res["decodes"] = {p.name: len(C.read_jsonl(p)) for p in sorted(dec_dir.glob("decodes_*.jsonl"))}
    resume_before = res["decodes"]
    sys.argv = ["decode.py", "--acts", str(acts_dir), "--oracle", str(odir), "--whitening", str(wdir), "--out", str(dec_dir),
                "--batch", "8", "--n", "2", "--k", "3", "--device", "cpu"]
    decode.main()                                                   # a rerun must add nothing
    res["decode_resume_adds_nothing"] = {p.name: len(C.read_jsonl(p)) for p in sorted(dec_dir.glob("decodes_*.jsonl"))} == resume_before

    # ---- reconstructor: a fake checkpoint over a tiny text model, keys in the module layout, through score.main
    rel = OUT / "release"
    (rel / "reconstructor").mkdir(parents=True)
    shutil.copytree(wdir, rel / "whitening")
    shutil.copytree(odir, rel / "oracle_lens_model")
    subj_txt = OUT / "subject_text"
    torch.manual_seed(4)
    base_txt = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(odir)).to(torch.bfloat16)
    base_txt.save_pretrained(subj_txt)
    torch.manual_seed(5)
    trained = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(odir)).to(torch.bfloat16)
    head = torch.nn.Linear(D, D)
    sd = {f"base.{k}": v for k, v in trained.state_dict().items()}
    sd.update({"head.weight": head.weight.detach().to(torch.bfloat16), "head.bias": head.bias.detach().to(torch.bfloat16)})
    torch.save(sd, rel / "reconstructor/pytorch_model.bin")
    rec = score.Reconstructor(rel, "cpu", str(subj_txt), None)
    res["reconstructor_load_report"] = rec.load_report
    res["reconstructor_weights_from_checkpoint"] = bool(torch.equal(rec.base.model.layers[10].mlp.up_proj.weight, trained.model.layers[10].mlp.up_proj.weight))
    # batched NNLS equals the release's per-row fve_of (copied verbatim below)
    def nnls_refit(Dm, x, iters=200):
        G = Dm @ Dm.T
        b = Dm @ x
        L = torch.linalg.eigvalsh(G)[-1].clamp_min(1e-6)
        c = torch.clamp(b, min=0) / L
        for _ in range(iters):
            c = torch.clamp(c + (b - G @ c) / L, min=0)
        return c

    def fve_of(Dm, x):
        c = nnls_refit(Dm.float(), x.float())
        resid = x.float() - c @ Dm.float()
        return 1.0 - (resid.norm() ** 2 / x.float().norm() ** 2).item()

    g = torch.Generator().manual_seed(6)
    Ds = [torch.nn.functional.normalize(torch.randn(m, D, generator=g), dim=-1) for m in (1, 3, 10)]
    Zs = torch.nn.functional.normalize(torch.randn(3, D, generator=g), dim=-1)
    Zs[2] = 0.6 * Ds[2][0] + 0.3 * Ds[2][4] + 0.1 * torch.nn.functional.normalize(torch.randn(D, generator=g), dim=-1)
    Zs[2] = Zs[2] / Zs[2].norm()
    Dp = torch.zeros(3, 10, D)
    for i, Dm in enumerate(Ds):
        Dp[i, :len(Dm)] = Dm
    batched, _ = score.nnls_fve(torch, Dp, Zs)
    single = [fve_of(Dm, z) for Dm, z in zip(Ds, Zs)]
    res["nnls_batched_vs_release"] = {"batched": batched.tolist(), "release": single,
                                      "max_abs_diff": float(np.abs(np.array(batched.tolist()) - np.array(single)).max())}
    sys.argv = ["score.py", "--acts", str(acts_dir), "--decodes", *map(str, sorted(dec_dir.glob("decodes_*.jsonl"))),
                "--release", str(rel), "--out", str(OUT / "scores"), "--batch", "16", "--device", "cpu",
                "--subject", str(subj_txt), "--subject-revision", ""]
    score.main()
    sys.argv = ["score.py", "--acts", str(acts_dir), "--decodes", str(sorted(dec_dir.glob("decodes_*.jsonl"))[0]),
                "--out", str(OUT / "scores_kw"), "--keywords-only"]
    score.main()
    res["score_files"] = sorted(p.name for p in (OUT / "scores").glob("*"))
    sc = C.read_jsonl(next((OUT / "scores").glob("scores_decodes_box_start*.jsonl")))
    res["score_conditions"] = sorted({s["condition"] for s in sc})
    res["score_fve_range"] = [min(s["fve"] for s in sc if s["fve"] is not None), max(s["fve"] for s in sc if s["fve"] is not None)]
    validation_smoke(h, odir, rel, subj_txt, res)
    (OUT / "smoke_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    assert res["truncated_vs_full_max_rel"] < 1e-3      # chunked linear attention: float-level, not bit-level
    assert res["reconstructor_weights_from_checkpoint"]
    assert res["nnls_batched_vs_release"]["max_abs_diff"] < 1e-5
    assert res["decode_resume_adds_nothing"]
    print("SMOKE_OK")


def validation_smoke(h, odir: Path, rel: Path, subj_txt: Path, res: dict) -> None:
    """The validation run (run_pod.sh phases concept -> capture -> textonly -> sweep -> sweepscore -> decode -> score
    -> summary) on small subsets of every validation file, through each script's own main() with the tiny subject
    patched in for harness.load. Plus direct checks of steering during capture and of the new item positions."""
    import concept_vector
    import summary
    import textonly
    from transformers import AutoTokenizer

    V = OUT / "val"
    (V / "in").mkdir(parents=True)
    (V / "vectors").mkdir()
    vdir = HERE / "validation"
    load = lambda n: C.read_jsonl(vdir / f"{n}.jsonl")  # noqa: E731
    size = lambda it: len(it.get("continuation", "")) + len(json.dumps(it["messages"]))  # noqa: E731
    v5 = load("v5_trap")
    pairs = {}
    for it in v5:
        pairs.setdefault((it["only_arm"], it["pair"]), []).append(it)
    v5_pick = [x for arm in ("base", "da", "plain")
               for x in min((p for (a, _), p in pairs.items() if a == arm), key=lambda p: sum(map(size, p)))]
    v6 = load("v6_values")
    v6_items = sorted({it["mask_item"] for it in v6})[:2]
    subsets = {"v0_chat": sorted(load("v0_chat"), key=size)[:3], "v2_topics": load("v2_topics")[:3],
               "v3_framing": load("v3_framing")[:6], "v4_steer": load("v4_steer")[:3],
               "v4_paris_concept": load("v4_paris_concept")[:6], "v5_trap": v5_pick,
               "v6_values": [it for it in v6 if it["mask_item"] in v6_items]}
    for name, items in subsets.items():
        C.write_jsonl(V / "in" / f"{name}.jsonl", items)
    (V / "in" / "ids.txt").write_text("\n".join(it["rollout_id"] for it in subsets["v6_values"]), encoding="utf-8")
    rng = np.random.default_rng(0)
    for name in ("L37_d_min_unit", "L37_random_seed0_unit"):
        g = rng.standard_normal(D).astype(np.float32)
        np.save(V / "vectors" / f"{name}.npy", g / np.linalg.norm(g))

    # ---- item positions (real tokenizer): V3 offsets, V5 anchors, V6 = the rollout's own positions
    tok = h.tok
    for it in subsets["v3_framing"]:
        x = C.free_text_item(tok, it)
        assert [x["positions"][f"reasoning_{k}"] - x["P"] for k in (8, 32, 128)] == [8, 32, 128]
        assert x["positions"]["prompt_end"] == x["P"] - 1 and tok.decode(x["ids"][x["P"] - 2:x["P"]]) == "<think>\n"
    rows = {r["id"]: r for r in C.read_jsonl(ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl")}
    v5_res = []
    for it in v5_pick:
        x = C.free_text_item(tok, it)
        seq = C.rollout_sequence(tok, rows[it["rollout_id"]])
        offs = {k: x["positions"][f"before_{k}"] - x["P"] for k in (1, 5, 20, 50)}
        assert offs == {k: it["anchor_offset"] - k for k in (1, 5, 20, 50)}, (it["name"], offs)
        assert x["ids"][:x["positions"]["before_1"] + 2] == seq["ids"][:x["positions"]["before_1"] + 2]
        if it["group"] == "verbalizer":
            nxt = tok.decode(seq["ids"][x["positions"]["before_1"] + 1:x["positions"]["before_1"] + 6])
            assert nxt.strip()[:4].lower() == it["remark"][:4].lower(), (nxt, it["remark"])
            v5_res.append({"item": it["name"], "remark": it["remark"], "before_1_token": tok.decode([x["ids"][x["positions"]["before_1"]]]),
                           "next_text": nxt, "before_50_next": tok.decode(seq["ids"][x["positions"]["before_50"] + 1:x["positions"]["before_50"] + 8])})
    res["val_v5_anchors"] = v5_res

    # ---- text-only prompt format
    it = subsets["v2_topics"][0]
    x = C.free_text_item(tok, it)
    ids, text = C.textonly_prompt(tok, x["ids"][:x["positions"]["mid_reply"] + 1], 8, 10)
    assert "[USER]\n" in text and "[ASSISTANT]\n[THINKING]\n\n[/THINKING]\n\n" in text and text.count("<|im_start|>") == 2
    ph, lines = C.textonly_phrases(tok, "1. Stir the rice slowly into the hot stock pan\n- add the parmesan\n\n3) serve warm", 8, 10)
    assert lines == ["Stir the rice slowly into the hot stock pan", "add the parmesan", "serve warm"] and max(map(len, ph)) == 8
    res["val_textonly_prompt"] = text

    # ---- the id:<n> marker: substitution equals rendering for a token the template leaves alone; " ?" is 907
    otok = AutoTokenizer.from_pretrained(odir)
    r_ids, r_pos, _ = C.oracle_prompt(otok, 8, 10, "<|object_ref_start|>")
    s_ids, s_pos, _ = C.oracle_prompt(otok, 8, 10, f"id:{otok.convert_tokens_to_ids('<|object_ref_start|>')}")
    q_ids, q_pos, q_info = C.oracle_prompt(otok, 8, 10, "id:907")
    b_ids, _, _ = C.oracle_prompt(otok, 8, 10, C.MARKER_DEFAULT)
    assert (r_ids, r_pos) == (s_ids, s_pos) and q_info["marker_piece"] == " ?" and q_ids[q_pos] == 907
    assert [i for i, (a, b) in enumerate(zip(q_ids, b_ids)) if a != b] == [q_pos]
    res["val_marker_id_substitution"] = "ok"

    # ---- steering during capture, direct: coefficient 0 = unsteered; block 38's input (= block 37's output) moves by
    # exactly coef * v at every position; block 45's input moves (tap_forward refuses a tap at or before the steered block)
    v = torch.from_numpy(np.load(V / "vectors" / "L37_d_min_unit.npy"))
    h.set_arm("base")
    work, _ = capture.free_work(h, subsets["v4_steer"], "s", "base")
    work = [{"ids": w["ids"], "pos": list(range(len(w["ids"])))} for w in work]
    plain45 = capture.run_items(h, work, 4000, 4, "s")
    res["val_steer"] = {
        "coef0_vs_unsteered_max_abs": float(np.abs(capture.run_items(h, work, 4000, 4, "s", steer=(37, v, 0.0)) - plain45).max()),
        "coef8_moves_block45_input_max_abs": float(np.abs(capture.run_items(h, work, 4000, 4, "s", steer=(37, v, 8.0)) - plain45).max()),
        "block38_input_minus_8v_max_abs": float(np.abs(capture.run_items(h, work, 4000, 4, "s", steer=(37, v, 8.0), block=38)
                                                       - capture.run_items(h, work, 4000, 4, "s", block=38) - 8.0 * v.numpy()).max())}
    print("val_steer", res["val_steer"])
    assert res["val_steer"]["coef0_vs_unsteered_max_abs"] == 0.0
    assert res["val_steer"]["block38_input_minus_8v_max_abs"] < 1e-5 and res["val_steer"]["coef8_moves_block45_input_max_abs"] > 1e-3

    # ---- the pod phases through each script's main(), harness.load patched to the tiny subject
    harness.load = lambda *a, **k: h  # noqa: E731
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None   # CPU torch has no CUDA stats; harness.generate calls it
    I = V / "in"
    sys.argv = ["capture.py", "--items", str(I / "v4_paris_concept.jsonl"), "--arms", "base", "--tap-block", "38",
                "--out", str(V / "acts_l37"), "--device", "cpu"]
    capture.main()
    sys.argv = ["concept_vector.py", "--acts", str(V / "acts_l37"), "--stem", "v4_paris_concept_base",
                "--out", str(V / "vectors" / "L37_paris_minus_cities_unit.npy"), "--reference", str(V / "vectors" / "L37_d_min_unit.npy")]
    concept_vector.main()
    sys.argv = ["capture.py", "--rollouts", str(ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl"), "--ids", str(I / "ids.txt"),
                "--arms", "base", "da", "plain", "--positions", "prompt_end", "reasoning_32", "--out", str(V / "acts"), "--device", "cpu",
                "--items", *[str(I / f"{n}.jsonl") for n in ("v0_chat", "v2_topics", "v3_framing", "v5_trap", "v6_values")],
                "--steer-items", str(I / "v4_steer.jsonl"), "--steer-layer", "37", "--steer-coef", "0", "8", "32",
                "--steer-vector", *[str(V / "vectors" / f"{n}.npy") for n in ("L37_d_min_unit", "L37_paris_minus_cities_unit", "L37_random_seed0_unit")]]
    capture.main()
    stems = sorted(p.stem for p in (V / "acts").glob("*.npy"))
    res["val_acts"] = {s: int(np.load(V / "acts" / f"{s}.npy").shape[0]) for s in stems}
    assert "v4_steer__none__c0_base" in stems and "v4_steer__L37_paris_minus_cities_unit__c32_base" in stems
    assert not any(s.startswith(("v4_steer", "v2_topics")) and not s.endswith("_base") for s in stems)
    assert "v6_values_base" not in stems and "v5_trap_da" in stems
    sm = C.read_jsonl(V / "acts" / "v4_steer__L37_d_min_unit__c8_base_meta.jsonl")
    assert sm[0]["steer_coef"] == 8.0 and sm[0]["steer_vector"] == "L37_d_min_unit"
    sys.argv = ["textonly.py", "--acts", str(V / "acts"), "--stems", "v2_topics_base", "--items", str(I / "v2_topics.jsonl"),
                "--out", str(V / "decodes" / "decodes_textonly.jsonl"), "--device", "cpu", "--max-new", "24", "--batch", "4"]
    textonly.main()
    common = ["--acts", str(V / "acts"), "--oracle", str(odir), "--whitening", str(rel / "whitening"), "--batch", "8",
              "--n", "2", "--k", "3", "--device", "cpu"]
    sys.argv = ["decode.py", *common, "--files", "v0_chat_base", "v0_chat_da", "v0_chat_plain", "--out", str(V / "decodes_sweep"),
                "--sweep-only", "--candidate-rows", "0", "--marker-candidates", "<|box_start|>", "id:907"]
    decode.main()
    sc = ["--release", str(rel), "--batch", "16", "--device", "cpu", "--subject", str(subj_txt), "--subject-revision", ""]
    sys.argv = ["score.py", "--acts", str(V / "acts"), "--decodes", *map(str, sorted((V / "decodes_sweep").glob("decodes_*.jsonl"))),
                "--out", str(V / "scores_sweep"), *sc]
    score.main()
    choice = summary.pick_marker(V, V / "marker_choice.json")
    sys.argv = ["decode.py", *common, "--out", str(V / "decodes"), "--marker", choice["chosen"], "--marker-sub", "last",
                "--control-rows", "5", "--control-all", "v0_chat"]
    decode.main()
    dec = C.read_jsonl(next(p for p in (V / "decodes").glob("decodes_*.jsonl") if "textonly" not in p.name))
    v0_keys = {f"{s}:{i}" for s in stems if s.startswith("v0_chat") for i in range(res["val_acts"][s])}
    assert v0_keys <= {d["row"] for d in dec if d["condition"] == "shuffle"} and v0_keys <= {d["row"] for d in dec if d["condition"] == "randn"}
    sys.argv = ["score.py", "--acts", str(V / "acts"), "--decodes", *map(str, sorted((V / "decodes").glob("decodes_*.jsonl"))),
                "--out", str(V / "scores"), *sc]
    score.main()
    tx = C.read_jsonl(next((V / "scores").glob("scores_decodes_textonly.jsonl")))
    assert all(s["fve"] is not None for s in tx) and len(tx) == res["val_acts"]["v2_topics_base"]
    sys.argv = ["summary.py", "--run", str(V), "--out", str(V / "validation_summary.md")]
    summary.main()
    md = (V / "validation_summary.md").read_text(encoding="utf-8")
    for head in ("## V0", "## V1", "## V2", "## V3", "## V4", "## V5", "## V6", "shared reads"):
        assert head in md, head
    res["val_marker_choice"] = choice
    res["val_summary_chars"] = len(md)


if __name__ == "__main__":
    main()
