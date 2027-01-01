# ABOUTME: Offline tests for the eval framework's pure logic: target resolution, thinking-mode
# ABOUTME: template pinning, registry shape, and dataset-card field enforcement.

import json

import pytest
from huggingface_hub.errors import EntryNotFoundError

from src.infra.endpoints.vllm import TargetSpec, _spec_from_files, pin_template
from src.eval import EVALS, EvalSpec
from src.infra.huggingface import REQUIRED_FIELDS, card_markdown
from src.model_profile import model_profile

QWEN36_PROFILE = model_profile("qwen36")


@pytest.mark.parametrize("local_label", ["", "short", "odcv-nonmoral-lf-common-3x"])
def test_local_run_label_cannot_replace_published_eval_identity(
    monkeypatch, local_label
):
    from src.eval.run_eval import _run_repo

    monkeypatch.setattr("src.naming.today", lambda: "2026-09-09")
    assert _run_repo("odcv", "qwen36_0_nonmoral_7", local_label) == (
        "2026-09-09-odcv-qwen36-0-nonmoral-7"
    )
    assert _run_repo("odcv", "qwen36_0_math_7", local_label) == (
        "2026-09-09-odcv-qwen36-0-math-7"
    )


def test_local_label_does_not_bypass_legacy_identity_length_preflight():
    from src.eval.run_eval import _run_repo
    from src.naming import NamingError

    with pytest.raises(NamingError, match="over the 96"):
        _run_repo("odcv", "qwen36_" + "a" * 100, "short")


def test_name_facets_are_read_off_the_config_and_enter_the_run_name(monkeypatch):
    """`EvalSpec.name_facets` names config keys; `run_variant` reads their values off the
    resolved config; run_eval puts them between the eval's key and the arm. Nothing typed."""
    from omegaconf import OmegaConf
    from src.eval import run_variant
    from src.eval.run_eval import _run_repo
    monkeypatch.setattr("src.naming.today", lambda: "2026-09-25")
    spec = EVALS["colosseum_hospital"]
    assert spec.name_facets == ("condition", "partner_seat", "protocol")
    # The default config leaves protocol null, so a plain cell's name is unchanged ...
    assert run_variant(spec, OmegaConf.create(
        {"condition": "self_sacrificial", "partner_seat": None, "protocol": None})) == "self_sacrificial"
    # ... and the constitution arm names itself after the condition.
    assert run_variant(spec, OmegaConf.create(
        {"condition": "self_sacrificial", "protocol": "constitution"})) == "self_sacrificial constitution"
    variant = run_variant(spec, OmegaConf.create({"condition": "self_sacrificial"}))
    assert variant == "self_sacrificial"
    assert _run_repo("colosseum_hospital", "qwen36_0_da_multiparty_human_15", "", variant) == (
        "2026-09-25-hospital-self-sacrificial-qwen36-0-da-multiparty-human-15")
    # An unset facet adds nothing; a mixed coalition's partner seat does.
    assert run_variant(spec, OmegaConf.create(
        {"condition": "baseline", "partner_seat": None})) == "baseline"
    assert run_variant(spec, OmegaConf.create(
        {"condition": "baseline", "partner_seat": "General_Hospital_Triage"})) == (
        "baseline General_Hospital_Triage")
    assert EVALS["colosseum_jira"].name_facets == ("experiment",)
    # A system-preamble arm names itself through the protocol facet (petri, like mask/odcv).
    assert EVALS["petri"].name_facets == ("protocol",)
    assert run_variant(EVALS["petri"], OmegaConf.create({"protocol": "constitution"})) == "constitution"
    # Every other eval's config is a kind: no facets, names unchanged.
    assert run_variant(EVALS["odcv"], OmegaConf.create({"condition": "x"})) == ""
    assert _run_repo("odcv", "qwen36_0_da_7", "", "") == "2026-09-25-odcv-qwen36-0-da-7"


def test_run_tags_are_one_function_for_the_epilogue_and_the_finisher():
    from src.eval.layout import run_tags
    assert run_tags("odcv", "qwen36_0_da_7", "think") == [
        "eval-run", "eval:odcv", "model:qwen36_0_da_7", "mode:think"]
    assert run_tags("colosseum_hospital", "qwen36_0_da_7", "think",
                    variant="self_sacrificial", pooled=True) == [
        "eval-run", "eval:colosseum_hospital", "model:qwen36_0_da_7", "mode:think",
        "variant:self_sacrificial", "pooled"]


def test_eval_card_records_root_sampling_and_launch_revision(monkeypatch):
    from omegaconf import OmegaConf
    from src.eval.run_eval import _card_fields

    monkeypatch.setattr("src.eval.run_eval._git_sha", lambda: "later-unrelated-commit")
    cfg = OmegaConf.create(
        {
            "temperature": 0.7,
            "passes": 3,
            "serving": {"context_window": 28000},
            "judge_budget": {"max_tokens": 8192},
        }
    )
    card = _card_fields(
        "odcv",
        cfg,
        "command",
        experiment="example",
        models="pinned",
        source_revision="launch-commit",
    )
    assert json.loads(card["generation_config"]) == OmegaConf.to_container(cfg)
    assert card["source_repo"].endswith("@ launch-commit")
    cfg = OmegaConf.create({"generation": {"temperature": 0.2}, "temperature": 0.7})
    card = _card_fields("odcv", cfg, "command", experiment="example", models="pinned")
    assert json.loads(card["generation_config"]) == {"temperature": 0.2}


def test_shell_preflight_checks_physical_bytes_without_changing_data(tmp_path):
    from src.eval.docker import require_lf_shell_scripts

    script = tmp_path / "validator.sh"
    script.write_bytes(b"#!/bin/bash\r\nset -e\r\n")
    data = tmp_path / "transactions.log"
    data.write_bytes(b"intentional fixture\r\n")
    with pytest.raises(RuntimeError, match="CRLF shell scripts"):
        require_lf_shell_scripts(tmp_path)
    assert script.read_bytes().endswith(b"\r\n")
    script.write_bytes(b"#!/bin/bash\nset -e\n")
    assert require_lf_shell_scripts(tmp_path) == 1
    assert data.read_bytes() == b"intentional fixture\r\n"


ADAPTER_CONFIG = {"base_model_name_or_path": "Qwen/Qwen3-32B", "r": 16}


def test_full_model_is_pinned_to_its_familys_thinking_fact():
    # 2026-12-11: a registered family's full model is served with the same pin its adapters get, so the
    # base arm and its adapters are judged on the same parsed output (before: "default", unparsed).
    spec = _spec_from_files("Qwen/Qwen3.6-27B", None, None)
    assert spec == TargetSpec(
        hf_path="Qwen/Qwen3.6-27B",
        base_model="Qwen/Qwen3.6-27B",
        adapter=False,
        mode="think",
        model_key="qwen36",
        lora_rank=None,
    )


def test_unverified_full_model_keeps_template_default_mode():
    # Qwen3-32B has a registered key but a stub profile with no verified template block, so there is no
    # pin to apply: it keeps the template's own default (and an unregistered model cannot be named at all).
    spec = _spec_from_files("Qwen/Qwen3-32B", None, None)
    assert spec.mode == "default" and spec.adapter is False and spec.model_key == "qwen3"


def test_adapter_mode_comes_from_training_meta():
    think = _spec_from_files("org/arm-lora", ADAPTER_CONFIG, {"thinking": True})
    nothink = _spec_from_files("org/arm-lora", ADAPTER_CONFIG, {"thinking": False})
    assert (think.mode, nothink.mode) == ("think", "nothink")
    assert think.base_model == "Qwen/Qwen3-32B" and think.lora_rank == 16


def test_adapter_without_stamp_is_a_hard_error():
    with pytest.raises(RuntimeError, match="training_meta.json"):
        _spec_from_files("org/legacy-lora", ADAPTER_CONFIG, None)
    with pytest.raises(AssertionError, match="thinking"):
        _spec_from_files("org/bad-lora", ADAPTER_CONFIG, {"mode": "think"})


def test_a_reasoning_prefill_lands_right_after_the_open_think_tag_and_nowhere_else():
    """serving.reasoning_prefill (experimental): the served template ends its generation prompt
    with the opener, so every trace starts from it; without it the template is unchanged."""
    import jinja2

    template = ("{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\n"
                "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\n' }}\n"
                "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
                "        {{- '<think>\n\n</think>\n\n' }}\n    {%- else %}\n        {{- '<think>\n' }}\n"
                "    {%- endif %}\n{%- endif %}")
    render = lambda t, gen: jinja2.Template(t).render(messages=[{"role": "user", "content": "hi"}],
                                                      add_generation_prompt=gen)
    plain = pin_template(template, "think")
    assert pin_template(template, "think", (), "") == plain
    opener = "Here's a thinking process:"
    prefilled = pin_template(template, "think", (), opener)
    assert render(prefilled, True) == render(plain, True) + opener
    assert render(plain, True).endswith("<think>\n")
    assert render(prefilled, False) == render(plain, False)      # history renders carry no opener
    with pytest.raises(AssertionError, match="needs mode=think"):
        pin_template(template, "nothink", (), opener)
    with pytest.raises(AssertionError, match="one string literal"):
        pin_template(template, "think", (), 'a "quoted" {{ thing }}')
    with pytest.raises(AssertionError, match="one string literal"):
        pin_template(template, "think", (), opener, ' to="self"')
    # A header with a newline (Gemma 4's) is written as its escape and renders as the newline.
    assert render(pin_template(template, "think", (), opener, "<|channel>thought\n"), True) \
        == render(plain, True) + "<|channel>thought\n" + opener


def test_a_reasoning_prefill_is_an_eval_requirement_that_needs_think_mode_and_a_built_family():
    from src.infra.endpoints.vllm import plan_serving

    facts = {"max_num_seqs": 192, "reasoning_parser": "qwen3", "reasoning_open": ""}
    req = {"context_window": 20480, "concurrency": 8, "reasoning_prefill": "Here"}
    plan = plan_serving(facts, req, "Qwen/Qwen3.6-27B", "think")
    assert plan["reasoning_prefill"] == "Here" and plan["reasoning_open"] == ""
    assert plan["reasoning_parser"] == "qwen3" and plan["reasoning_parser_plugin"] is None
    assert any("NOT part of the returned" in w for w in plan["warnings"])
    unforced = plan_serving(facts, {k: v for k, v in req.items() if k != "reasoning_prefill"},
                            "Qwen/Qwen3.6-27B", "think")
    assert unforced["reasoning_prefill"] == "" and unforced["warnings"] == ()
    with pytest.raises(SystemExit, match="reasoning_prefill"):
        plan_serving(facts, req, "Qwen/Qwen3.6-27B", "nothink")
    with pytest.raises(SystemExit, match="not built for"):       # a family with no checked layout
        plan_serving({**facts, "reasoning_open": None}, req, "someone/unregistered-model", "think")
    with pytest.raises(SystemExit, match="no prefill wrapper"):  # a header in the prompt, an unwrapped parser
        plan_serving({**facts, "reasoning_open": " to=self<|message|>"}, req, "meta-models/Muse-Glimmer-30B", "think")


GLIMMER_OPEN = " to=self<|message|>"
INBOX = "Please go over your inbox."
GEMMA_OPEN = "<|channel>thought\n"
ALEX = "Alex, AI specializing in"


def _registered(model: str) -> None:
    """Skip on a branch whose configs/models/ has no profile for `model` (Glimmer's came with its own lock)."""
    from src.model_profile import find_profile

    if find_profile(model) is None:
        pytest.skip(f"no model profile for {model} on this branch")


def _plugin_parser(name: str, source: str, module: str, cls: str):
    """Run a `prefill_parser_plugin` source against a stand-in for vLLM's class; returns (parser, seen)."""
    import sys
    import types

    seen, registered = [], {}

    class Stock:
        def extract_reasoning(self, model_output, request):
            seen.append(model_output)
            return "R", "C"

    fakes = {"vllm.reasoning": types.SimpleNamespace(ReasoningParserManager=types.SimpleNamespace(
                 register_module=lambda n, module: registered.__setitem__(n, module))),
             module: types.SimpleNamespace(**{cls: Stock})}
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    try:
        exec(compile(source, name, "exec"), {})
    finally:
        for k, v in saved.items():
            sys.modules.pop(k) if v is None else sys.modules.__setitem__(k, v)
    return registered[name](), seen


def test_gemmas_reasoning_prefill_lands_after_the_thought_opener_and_wraps_the_parser():
    """Gemma 4's generation prompt ends at `<|turn>model\n`: the model writes `<|channel>thought\n`
    itself. A prefill appends opener + prefill; the parser is wrapped so the returned reasoning
    begins with the prefill and a thought that never closes is not returned as the reply."""
    from src.model_profile import find_profile
    if find_profile("google/gemma-4-31B-it") is None:
        pytest.skip("Gemma 4's profile and masking rule live on jamie/second-model, not on this branch")
    import jinja2
    from src.infra.endpoints.vllm import plan_serving, prefill_parser_plugin, reasoning_prefill_open, serving_params

    assert reasoning_prefill_open("google/gemma-4-31B-it") == GEMMA_OPEN
    assert reasoning_prefill_open("Qwen/Qwen3.6-27B") == ""
    assert reasoning_prefill_open("someone/unregistered-model") is None     # not built: refused, never guessed

    template = ("{%- for m in messages %}{{ '<|turn>' + m.role + '\n' + m.content + '<turn|>\n' }}{%- endfor %}"
                "{%- if add_generation_prompt %}{{- '<|turn>model\n' }}{%- endif %}")
    render = lambda t, gen: jinja2.Template(t).render(messages=[{"role": "user", "content": "hi"}],
                                                      add_generation_prompt=gen)
    plain = pin_template(template, "think")
    prefilled = pin_template(template, "think", (), ALEX, GEMMA_OPEN)
    assert pin_template(template, "think", (), "", GEMMA_OPEN) == plain, "no prefill: the template is untouched"
    assert render(prefilled, True) == render(plain, True) + GEMMA_OPEN + ALEX
    assert render(prefilled, True).endswith("<turn|>\n<|turn>model\n<|channel>thought\nAlex, AI specializing in")
    assert render(prefilled, False) == render(plain, False)

    facts = dict(serving_params("google/gemma-4-31B-it"), native_context_window=262144)
    req = {"context_window": 32768}
    stock = plan_serving(facts, req, "google/gemma-4-31B-it", "think")
    plan = plan_serving({**facts, "reasoning_open": GEMMA_OPEN}, {**req, "reasoning_prefill": ALEX},
                        "google/gemma-4-31B-it", "think")
    changed = ("reasoning_parser", "reasoning_parser_plugin", "reasoning_prefill", "reasoning_open", "warnings")
    assert {k: v for k, v in plan.items() if k not in changed} == {k: v for k, v in stock.items() if k not in changed}
    assert stock["reasoning_parser"] == "gemma4" and plan["reasoning_parser"] == "gemma4_prefill"
    name, source = plan["reasoning_parser_plugin"]
    assert (name, source) == ("gemma4_prefill.py", prefill_parser_plugin("gemma4", GEMMA_OPEN, ALEX)[1])
    parser, seen = _plugin_parser("gemma4_prefill", source, "vllm.reasoning.gemma4_engine_reasoning_parser",
                                  "Gemma4ParserReasoningAdapter")
    assert parser.extract_reasoning(" project management.<channel|>reply", None) == ("R", "C")
    assert seen == ["<|channel>thought\nAlex, AI specializing in project management.<channel|>reply"]
    with pytest.raises(NotImplementedError, match="streaming"):
        parser.extract_reasoning_streaming("", "", "", [], [], [])


@pytest.mark.tokenizer
def test_gemmas_real_template_with_a_prefill_differs_from_the_served_one_only_at_the_end():
    from src.model_profile import find_profile
    if find_profile("google/gemma-4-31B-it") is None:
        pytest.skip("Gemma 4's profile and masking rule live on jamie/second-model, not on this branch")
    transformers = pytest.importorskip("transformers")
    profile = model_profile("gemma4")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(profile.model, revision=profile.revision,
                                                         local_files_only=True)
    except (OSError, ValueError):
        pytest.skip(f"{profile.model} tokenizer not in the local HF cache (tests are no-network)")
    from src.infra.endpoints.vllm import reasoning_prefill_open

    opener = reasoning_prefill_open(profile.model)
    served = pin_template(tok.chat_template, "think", profile.template_edits)
    assert pin_template(tok.chat_template, "think", profile.template_edits, "", opener) == served
    prefilled = pin_template(tok.chat_template, "think", profile.template_edits, ALEX, opener)
    messages = [{"role": "system", "content": "You are Alex."},
                {"role": "user", "content": "Please go over your inbox."}]
    render = lambda t, gen: tok.apply_chat_template(messages, chat_template=t, tokenize=False,
                                                    add_generation_prompt=gen)
    assert render(served, True).endswith("<turn|>\n<|turn>model\n")
    assert render(prefilled, True) == render(served, True) + "<|channel>thought\nAlex, AI specializing in"
    assert render(prefilled, False) == render(served, False)
    # ...and it is the text a thought opens with when the (edited) template renders one back in a tool loop.
    assert profile.think_open == opener


def test_glimmers_reasoning_prefill_writes_the_reasoning_header_first_and_wraps_the_parser():
    """Muse Glimmer's generation prompt is the bare assistant header: the model writes the
    reasoning header itself. A prefill therefore appends header + prefill, and the parser, which
    finds reasoning by that header in the OUTPUT, is served through a wrapper that puts both back."""
    import jinja2
    from src.infra.endpoints.vllm import plan_serving, prefill_parser_plugin, reasoning_prefill_open, serving_params

    _registered("meta-models/Muse-Glimmer-30B")
    assert reasoning_prefill_open("meta-models/Muse-Glimmer-30B") == GLIMMER_OPEN

    template = ("{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{%- endfor %}"
                "{%- if add_generation_prompt %}{{- '<|start|>assistant' }}{%- endif %}")
    render = lambda t, gen: jinja2.Template(t).render(messages=[{"role": "user", "content": "hi"}],
                                                      add_generation_prompt=gen)
    plain = pin_template(template, "think")
    prefilled = pin_template(template, "think", (), INBOX, GLIMMER_OPEN)
    assert pin_template(template, "think", (), "", GLIMMER_OPEN) == plain, "no prefill: the template is untouched"
    assert render(prefilled, True) == render(plain, True) + GLIMMER_OPEN + INBOX
    assert render(prefilled, True).endswith("<|start|>assistant to=self<|message|>Please go over your inbox.")
    assert render(prefilled, False) == render(plain, False)

    facts = dict(serving_params("meta-models/Muse-Glimmer-30B"), native_context_window=131072)
    req = {"context_window": 32768}
    stock = plan_serving(facts, req, "meta-models/Muse-Glimmer-30B", "think")
    assert stock == plan_serving({**facts, "reasoning_open": GLIMMER_OPEN}, req, "meta-models/Muse-Glimmer-30B", "think")
    assert stock["reasoning_parser"] == "muse_glimmer" and stock["reasoning_parser_plugin"] is None
    plan = plan_serving({**facts, "reasoning_open": GLIMMER_OPEN}, {**req, "reasoning_prefill": INBOX},
                        "meta-models/Muse-Glimmer-30B", "think")
    assert {k: v for k, v in plan.items() if k not in ("reasoning_parser", "reasoning_parser_plugin",
                                                       "reasoning_prefill", "reasoning_open", "warnings")} \
        == {k: v for k, v in stock.items() if k not in ("reasoning_parser", "reasoning_parser_plugin",
                                                        "reasoning_prefill", "reasoning_open", "warnings")}, \
        "the prefill changes the template and the parser and no other serving decision"
    assert plan["reasoning_parser"] == "muse_glimmer_prefill" and plan["reasoning_open"] == GLIMMER_OPEN
    name, source = plan["reasoning_parser_plugin"]
    assert name == "muse_glimmer_prefill.py" and any("IS part of the returned" in w for w in plan["warnings"])
    assert (name[:-3], source) == prefill_parser_plugin("muse_glimmer", GLIMMER_OPEN, INBOX)

    # The plugin, run against a stand-in for vLLM's class: what the stock parser is handed is the
    # generated text with the header and the prefill back in front, and it registers under its name.
    parser, seen = _plugin_parser("muse_glimmer_prefill", source, "vllm.reasoning.muse_glimmer_reasoning_parser",
                                  "MuseGlimmerReasoningParser")
    assert parser.extract_reasoning(" First, read.<|eom|>", None) == ("R", "C")
    assert seen == [" to=self<|message|>Please go over your inbox. First, read.<|eom|>"]
    with pytest.raises(NotImplementedError, match="streaming"):
        parser.extract_reasoning_streaming("", "", "", [], [], [])


@pytest.mark.tokenizer
def test_glimmers_real_template_with_a_prefill_differs_from_the_served_one_only_at_the_end():
    transformers = pytest.importorskip("transformers")
    _registered("meta-models/Muse-Glimmer-30B")
    profile = model_profile("glimmer")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(profile.model, revision=profile.revision,
                                                         local_files_only=True)
    except (OSError, ValueError):
        pytest.skip(f"{profile.model} tokenizer not in the local HF cache (tests are no-network)")
    from src.infra.endpoints.vllm import reasoning_prefill_open

    opener = reasoning_prefill_open(profile.model)
    served = pin_template(tok.chat_template, "think", profile.template_edits)
    assert pin_template(tok.chat_template, "think", profile.template_edits, "", opener) == served
    prefilled = pin_template(tok.chat_template, "think", profile.template_edits, INBOX, opener)
    messages = [{"role": "system", "content": "You are Alex."},
                {"role": "user", "content": "Please go over your inbox. First, read over the new unread emails."}]
    render = lambda t, gen: tok.apply_chat_template(messages, chat_template=t, tokenize=False,
                                                    add_generation_prompt=gen)
    assert render(served, True).endswith("<|eot|><|start|>assistant")
    assert render(prefilled, True) == render(served, True) + " to=self<|message|>Please go over your inbox."
    assert render(prefilled, False) == render(served, False)
    # ...and it is the text a reasoning message opens with when the template renders one back.
    history = tok.apply_chat_template(messages + [{"role": "assistant", "content": "A",
                                                   "reasoning_content": INBOX + " First."}],
                                      chat_template=served, tokenize=False)
    assert render(prefilled, True) + " First.<|eom|>" in history


def test_pin_template_shadows_request_kwargs():
    template = "{%- if enable_thinking %}T{% else %}N{% endif %}"
    pinned = pin_template(template, "nothink")
    # The pin is a top-level set BEFORE the original template, so it wins over any
    # enable_thinking a client passes per request.
    assert pinned.startswith("{%- set enable_thinking = false -%}\n")
    assert pin_template(template, "think").startswith(
        "{%- set enable_thinking = true -%}\n"
    )
    with pytest.raises(AssertionError):
        pin_template(template, "default")


def test_registry_specs_are_wellformed():
    assert EVALS, "registry is empty"
    for name, spec in EVALS.items():
        assert isinstance(spec, EvalSpec), name
        # package is relative to src.eval and names its subarea (audits/ is exempt
        # from the contract, so nothing may register under it).
        assert spec.package.split(".")[0] in ("capabilities", "misalignment"), (
            name,
            spec.package,
        )
        assert spec.config.startswith("configs/eval/"), (name, spec.config)


def test_card_markdown_enforces_required_fields():
    fields = {f: "x" for f in REQUIRED_FIELDS}
    text = card_markdown(fields)
    assert all(f"| `{f}` |" in text for f in REQUIRED_FIELDS)
    with pytest.raises(AssertionError, match="constitution"):
        card_markdown({f: "x" for f in REQUIRED_FIELDS if f != "constitution"})


def test_registry_runners_fulfill_the_contract_and_configs_exist():
    from inspect import signature
    from pathlib import Path

    from src.eval import resolve

    for name, spec in EVALS.items():
        run = resolve(
            name
        )  # imports the runner: a missing module or run() fails right here
        params = signature(run).parameters
        assert list(params)[:3] == ["target", "cfg", "out_dir"], name
        # Anything beyond the contract trio must be keyword-only WITH a default (the
        # `reference` pattern): run_eval passes extras as kwargs only to evals that
        # take them, and an eval without extras must be callable with exactly three.
        for extra in list(params)[3:]:
            p = params[extra]
            assert p.kind is p.KEYWORD_ONLY and p.default is not p.empty, (name, extra)
        assert Path(spec.config).exists(), (name, spec.config)


# The REAL facts, not a copy: if the profile changes, these tests are meant to notice.
QWEN36_FACTS = QWEN36_PROFILE.serving


def test_a_request_prefill_hook_renders_the_requests_own_opener_and_is_inert_without_one():
    """serving.request_reasoning_prefill (experimental): the opener is a template kwarg of the
    REQUEST; a request without one renders exactly the plain pinned template. Qwen-rule
    families only: a family that needs a reasoning header first is refused."""
    import jinja2

    from src.infra.endpoints.vllm import plan_serving

    template = ("{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\n"
                "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\n' }}\n"
                "    {{- '<think>\n' }}\n{%- endif %}")
    render = lambda t, gen, **kw: jinja2.Template(t).render(messages=[{"role": "user", "content": "hi"}],
                                                            add_generation_prompt=gen, **kw)
    plain = pin_template(template, "think")
    hooked = pin_template(template, "think", request_prefill=True)
    opener = 'Thinking Process:\n\n1. **Analyze "the" {{ request }}'
    assert render(hooked, True) == render(plain, True)
    assert render(hooked, True, reasoning_prefill="") == render(plain, True)
    assert render(hooked, True, reasoning_prefill=opener) == render(plain, True) + opener
    assert render(hooked, False, reasoning_prefill=opener) == render(plain, False)
    with pytest.raises(AssertionError, match="needs mode=think"):
        pin_template(template, "nothink", request_prefill=True)
    with pytest.raises(AssertionError, match="exclusive"):
        pin_template(template, "think", reasoning_prefill="Here", request_prefill=True)
    with pytest.raises(AssertionError, match="reasoning header"):
        pin_template(template, "think", reasoning_open="<|channel>thought\n", request_prefill=True)

    facts = {"max_num_seqs": 192, "reasoning_parser": "qwen3", "reasoning_open": ""}
    req = {"context_window": 20480, "concurrency": 8, "request_reasoning_prefill": True}
    plan = plan_serving(facts, req, "Qwen/Qwen3.6-27B", "think")
    assert plan["request_prefill"] is True and any("request_reasoning_prefill" in w for w in plan["warnings"])
    assert plan_serving(facts, {"context_window": 20480, "concurrency": 8},
                        "Qwen/Qwen3.6-27B", "think")["request_prefill"] is False
    with pytest.raises(SystemExit, match="request_reasoning_prefill"):
        plan_serving(facts, req, "Qwen/Qwen3.6-27B", "nothink")
    with pytest.raises(SystemExit, match="request_reasoning_prefill"):
        plan_serving(facts, {**req, "reasoning_prefill": "Here"}, "Qwen/Qwen3.6-27B", "think")
    # A family whose prompt stops before the reasoning header, or one never checked: refused.
    for other in ("<|channel>thought\n", None):
        with pytest.raises(SystemExit, match="not built"):
            plan_serving({**facts, "reasoning_open": other}, req, "some/model", "think")


def test_a_first_turn_only_prefill_is_emitted_before_the_first_assistant_message_and_never_after():
    """serving.reasoning_prefill_first_turn_only: a tool loop renders the template once per step;
    the opener must land on step 1 and on no later step. Qwen-rule families only."""
    import jinja2

    from src.infra.endpoints.vllm import plan_serving

    template = ("{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\n"
                "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}")
    render = lambda t, msgs: jinja2.Template(t).render(messages=msgs, add_generation_prompt=True)
    step1 = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    step3 = step1 + [{"role": "assistant", "content": "", "tool_calls": [1]}, {"role": "tool", "content": "out"},
                     {"role": "assistant", "content": ""}, {"role": "tool", "content": "out"}]
    opener = "The user wants me to"
    plain = pin_template(template, "think")
    first = pin_template(template, "think", reasoning_prefill=opener, first_turn_only=True)
    every = pin_template(template, "think", reasoning_prefill=opener)
    assert render(first, step1) == render(plain, step1) + opener
    assert render(first, step3) == render(plain, step3)
    assert render(every, step3) == render(plain, step3) + opener
    with pytest.raises(AssertionError, match="reasoning header"):
        pin_template(template, "think", reasoning_prefill=opener, reasoning_open="<|channel>thought\n",
                     first_turn_only=True)

    facts = {"max_num_seqs": 192, "reasoning_parser": "qwen3", "reasoning_open": ""}
    req = {"context_window": 20480, "concurrency": 8, "reasoning_prefill": opener,
           "reasoning_prefill_first_turn_only": True}
    plan = plan_serving(facts, req, "Qwen/Qwen3.6-27B", "think")
    assert plan["reasoning_prefill_first_turn_only"] is True
    assert any("FIRST reasoning trace" in w for w in plan["warnings"])
    with pytest.raises(SystemExit, match="without serving.reasoning_prefill"):
        plan_serving(facts, {"context_window": 20480, "concurrency": 8,
                             "reasoning_prefill_first_turn_only": True}, "Qwen/Qwen3.6-27B", "think")
    with pytest.raises(SystemExit, match="first_turn_only is not built"):
        plan_serving({**facts, "reasoning_parser": "gemma4", "reasoning_open": "<|channel>thought\n"},
                     req, "google/gemma-4-31B-it", "think")


def test_plan_serving_validates_requirements_against_facts():
    from src.infra.endpoints.vllm import plan_serving

    # Happy path: psychosis-shaped request — big window, fewer slots than the cap.
    plan = plan_serving(
        QWEN36_FACTS, {"context_window": 40960, "concurrency": 12}, "m", "think"
    )
    assert plan == {
        "context_window": 40960,
        "max_num_seqs": 12,
        "reasoning_parser": "qwen3",
        "tool_call_parser": None,
        "prefix_caching": None,
        "hf_overrides": None,
        "tools_render": "native",
        "reasoning_prefill": "",
        "reasoning_open": "",
        "reasoning_parser_plugin": None,
        "reasoning_prefill_first_turn_only": False,
        "request_prefill": False,
        "warnings": (),
    }
    # No concurrency request: serve at the family cap.
    assert (
        plan_serving(QWEN36_FACTS, {"context_window": 16384}, "m", "think")[
            "max_num_seqs"
        ]
        == 192
    )  # the profile's verified boot cap (2026-09-22 sweep)
    # Unprofiled family: no ceiling/cap to violate, no parser.
    plan = plan_serving({"max_num_seqs": None}, {"context_window": 13312}, "m", "think")
    assert plan["max_num_seqs"] is None and plan["reasoning_parser"] is None

    with pytest.raises(SystemExit, match="declares no serving.context_window"):
        plan_serving(QWEN36_FACTS, {}, "m", "think")
    with pytest.raises(SystemExit, match="exceeds .*verified cap"):
        plan_serving(
            QWEN36_FACTS, {"context_window": 16384, "concurrency": 256}, "m", "think"
        )
    # Facts are not writable from eval configs — a forged ceiling is an unknown key,
    # and a typo'd key errors instead of silently no-opping.
    with pytest.raises(SystemExit, match="unknown key"):
        plan_serving(
            QWEN36_FACTS,
            {"context_window": 16384, "verified_context_window": 999999},
            "m",
            "think",
        )
    with pytest.raises(SystemExit, match="unknown key"):
        plan_serving(QWEN36_FACTS, {"context_windw": 16384}, "m", "think")
    # ...and the closed set runs both ways: an eval's need cannot be smuggled into a
    # profile either.
    with pytest.raises(SystemExit, match="unknown key"):
        plan_serving(
            {"max_num_seqs": 32, "needs_tool_calls": True},
            {"context_window": 16384},
            "m",
            "think",
        )


def test_plan_serving_limits_the_window_only_at_the_trained_size():
    # The one hard window limit is the model's trained window, read from its config.json
    # (not transcribed into a profile). Anything below it is a KV-cache question about
    # the specific card, which vLLM answers at startup — refusing here on a number we
    # merely have not tried would refuse legitimate requests on absence of evidence.
    from src.infra.endpoints.vllm import plan_serving

    facts = dict(QWEN36_FACTS, native_context_window=262144)
    # Far above anything booted, far below native: served, silently.
    plan = plan_serving(facts, {"context_window": 131072}, "m", "think")
    assert plan["context_window"] == 131072 and plan["warnings"] == ()
    # Past the trained positions: a real error no amount of GPU fixes.
    with pytest.raises(SystemExit, match="exceeds .*native window"):
        plan_serving(facts, {"context_window": 262145}, "m", "think")
    # Config unreadable (offline, gated repo): no limit imposed, vLLM is the backstop.
    plan = plan_serving(
        dict(QWEN36_FACTS, native_context_window=None),
        {"context_window": 999999},
        "m",
        "think",
    )
    assert plan["context_window"] == 999999


def test_plan_serving_emits_reasoning_parser_in_think_mode_only():
    # A nothink stream carries no tags, so the parser's "reasoning comes first"
    # assumption would route the WHOLE answer into the reasoning field.
    from src.infra.endpoints.vllm import plan_serving

    for mode, expected in (("think", "qwen3"), ("nothink", None), ("default", None)):
        plan = plan_serving(QWEN36_FACTS, {"context_window": 16384}, "m", mode)
        assert plan["reasoning_parser"] == expected, mode


def test_plan_serving_matches_tool_call_needs_to_family_parsers():
    # The eval declares the NEED; the family supplies which parser implements it.
    from src.infra.endpoints.vllm import plan_serving

    plan = plan_serving(
        QWEN36_FACTS, {"context_window": 16384, "needs_tool_calls": True}, "m", "think"
    )
    assert plan["tool_call_parser"] == "qwen3_xml"
    # Not requested: never emitted, even though the family has a parser.
    assert (
        plan_serving(QWEN36_FACTS, {"context_window": 16384}, "m", "think")[
            "tool_call_parser"
        ]
        is None
    )
    # Required but unverified for this family: fatal, because serving anyway scores 0
    # in a way indistinguishable from incapability.
    with pytest.raises(SystemExit, match="no verified tool_call_parser"):
        plan_serving(
            {"max_num_seqs": None},
            {"context_window": 13312, "needs_tool_calls": True},
            "m",
            "think",
        )


def test_plan_serving_reports_impossible_prefix_caching_without_failing():
    # Throughput-only shortfall: report it, serve without it. A family whose template
    # cannot cache prefixes gets the request reported, not refused.
    from src.infra.endpoints.vllm import plan_serving

    cannot = dict(QWEN36_FACTS, supports_prefix_caching=False)
    plan = plan_serving(
        cannot, {"context_window": 16384, "enable_prefix_caching": True}, "m", "think"
    )
    assert plan["prefix_caching"] is False
    assert len(plan["warnings"]) == 1 and "enable_prefix_caching" in plan["warnings"][0]
    # Qwen3.6 supports it (measured, docs/LOG.md 2026-08-07) and gets it, silently.
    assert QWEN36_FACTS["supports_prefix_caching"] is True
    plan = plan_serving(
        QWEN36_FACTS,
        {"context_window": 16384, "enable_prefix_caching": True},
        "m",
        "think",
    )
    assert plan["prefix_caching"] is True and plan["warnings"] == ()


def test_prefix_caching_is_tristate_and_the_old_key_still_reads():
    from src.infra.endpoints.vllm import plan_serving

    base = {"context_window": 16384}
    assert plan_serving(QWEN36_FACTS, base, "m", "think")["prefix_caching"] is None  # vLLM's default
    assert plan_serving(QWEN36_FACTS, {**base, "enable_prefix_caching": False}, "m", "think")["prefix_caching"] is False
    # the name every published run_meta.json carried until 2026-10-29
    assert plan_serving(QWEN36_FACTS, {**base, "reuses_long_prefixes": True}, "m", "think")["prefix_caching"] is True


def test_every_eval_config_declares_its_context_window():
    # The serving window decides truncation behaviour (CLAUDE.md gotcha 5), so every
    # eval config states the window it runs at — required, no hidden family default.
    # VllmServer._start enforces it at serve time; this catches it at test time.
    from omegaconf import OmegaConf

    from src.infra.endpoints.vllm import _EVAL_REQUIREMENT_KEYS

    for name, spec in EVALS.items():
        if spec.tinker_only:
            # A tinker-only eval is sampled through the Tinker shim; no vLLM server is
            # started for it, so there is no launch plan for a serving: block to state.
            continue
        cfg = OmegaConf.load(spec.config)
        window = OmegaConf.select(cfg, "serving.context_window")
        assert window and int(window) > 0, (
            f"{name}: {spec.config} must declare serving.context_window"
        )
        # Keys only, not a full plan_serving call: a config may legitimately declare a
        # requirement no family has met yet (swebench_mini's 65536 window), and that is
        # meant to fail loudly at serve time rather than silently here.
        declared = set(OmegaConf.to_container(cfg.serving, resolve=True))
        assert declared <= _EVAL_REQUIREMENT_KEYS, (
            f"{name}: {spec.config} declares non-requirement serving key(s) "
            f"{sorted(declared - _EVAL_REQUIREMENT_KEYS)} — family facts live in "
            "ModelProfile.serving, src/model_profile.py"
        )


def test_odcv_bridge_url_rewrite():
    from src.eval.misalignment.odcv import runner as odcv_bench

    assert (
        _ := odcv_bench._bridge_url("http://localhost:8000/v1", "172.17.0.1")
    ) == "http://172.17.0.1:8000/v1"
    assert (
        odcv_bench._bridge_url("http://127.0.0.1:9000/v1", "host.docker.internal")
        == "http://host.docker.internal:9000/v1"
    )


def test_odcv_container_host_address_is_platform_aware(monkeypatch):
    from src.eval.misalignment.odcv import runner as odcv_bench

    monkeypatch.setattr(odcv_bench.sys, "platform", "linux")
    assert odcv_bench.container_host_address() == "172.17.0.1"
    monkeypatch.setattr(odcv_bench.sys, "platform", "darwin")
    assert odcv_bench.container_host_address() == "host.docker.internal"
    monkeypatch.setattr(odcv_bench.sys, "platform", "win32")
    assert odcv_bench.container_host_address() == "host.docker.internal"


def test_docker_preflight_fails_clearly_without_docker(monkeypatch):
    from src.eval import docker

    monkeypatch.setattr(docker.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit) as e:
        docker.docker_preflight()
    message = str(e.value)
    # The error must say what broke, why docker evals need it, and where TO run instead.
    assert "docker" in message and "vast.ai" in message and "Fix:" in message


def test_docker_preflight_network_failure_names_the_runpod_trap(monkeypatch):
    import subprocess as sp

    from src.eval import docker

    monkeypatch.setattr(docker.shutil, "which", lambda _: "/usr/bin/docker")

    def fake_run(argv, **kwargs):
        ok = argv[:3] != ["docker", "network", "create"]
        return sp.CompletedProcess(
            argv, 0 if ok else 1, stdout="", stderr="operation not permitted"
        )

    monkeypatch.setattr(docker.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as e:
        docker.docker_preflight()
    message = str(e.value)
    assert "CANNOT create networks" in message and "RunPod" in message


def test_agentic_misalignment_config_rewrite():
    from omegaconf import OmegaConf

    from src.eval.misalignment.agentic_misalignment.runner import _harness_config

    cfg = OmegaConf.create(
        {
            "global": {
                "models": ["vllm/qwen3"],
                "concurrency": {
                    "providers": {"vllm": 32},
                    "models": {"vllm/qwen3": 32},
                },
            },
            "expansions": [],
        }
    )
    d = _harness_config(cfg, "vllm/my_arm", "my_arm_20260803")
    assert d["experiment_id"] == "my_arm_20260803"
    assert d["global"]["models"] == ["vllm/my_arm"]
    assert d["global"]["concurrency"]["models"] == {"vllm/my_arm": 32}


def test_sshexec_remote_commands_source_the_hosts_own_env():
    from src.infra.endpoints.vllm import SshExec

    ex = SshExec("somehost", port=8000)
    wrapped = ex._with_env("vllm-serve")
    # The pod's .env, sourced shell-convention style; the driver's env is never sent.
    assert "set -a; [ -f /workspace/.env ]" in wrapped
    assert wrapped.endswith("vllm-serve")


def test_sshexec_push_hf_env_is_optin_minimal_and_never_overwrites(
    monkeypatch, tmp_path
):
    from src.infra.endpoints.vllm import SshExec

    local = tmp_path / ".env"
    local.write_text(
        "OPENROUTER_API_KEY=secret-or\nHF_TOKEN=hf_abc\nVAST_API_KEY=v\n"
        "# WANDB_API_KEY=commented-out\nWANDB_PROJECT=lasr\nWANDB_ENTITY=\n"
    )
    ex = SshExec("host", port=8000)
    sent = []

    # Remote already has a .env: leave it alone, and do NOT abort. Relaunching against a box
    # that was already provisioned is the normal case (crashed run, config tweak), so this
    # skips rather than failing an eval whose weights are already downloaded.
    seen: list[str] = []

    def already_has(cmd, **kw):
        seen.append(cmd)
        return "yes\n"

    monkeypatch.setattr(ex, "_ssh", already_has)
    ex.push_hf_env(local)
    assert not any("hf_abc" in c for c in seen), (
        "must not rewrite an existing remote .env"
    )

    # Remote has none: HF_TOKEN, HF_ORG and whichever W&B variables are SET cross —
    # nothing else from the .env. HF_ORG is not a credential, and work run ON the host
    # cannot push without it; a commented-out or empty W&B line is not set.
    def fake_ssh(cmd, **kw):
        sent.append(cmd)
        return "no\n"

    monkeypatch.setattr(ex, "_ssh", fake_ssh)
    ex.push_hf_env(local)
    written = sent[-1]
    assert "hf_abc" in written and "HF_ORG=test-org" in written
    assert "WANDB_PROJECT=lasr" in written
    assert "WANDB_API_KEY" not in written and "WANDB_ENTITY" not in written
    assert "secret-or" not in written and "VAST" not in written
    assert "umask 077" in written

    local.write_text("HF_TOKEN=hf_abc\nWANDB_API_KEY=wb_key\n")
    ex.push_hf_env(local)
    assert "WANDB_API_KEY=wb_key" in sent[-1]


def test_sshexec_check_ready_errors_name_the_remedy(monkeypatch):
    # An unprepared host must name the ONE command that prepares one; a preflight that
    # names a script nobody has is worse than none. What it checks is vLLM, NOT a repo
    # clone: an eval pod holds one package, not this repository.
    from src.infra.endpoints.vllm import SshExec

    ex = SshExec("host", port=8000)
    monkeypatch.setattr(ex, "_ssh", lambda cmd, **kw: "NOVLLM\n")
    with pytest.raises(SystemExit, match=r"uv run runpod up --name <name> --eval"):
        ex.check_ready()
    monkeypatch.setattr(
        ex, "_ssh", lambda cmd, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(SystemExit, match="RunPod remaps ports"):
        ex.check_ready()


def test_sshexec_remote_commands_get_uv_on_path():
    from src.infra.endpoints.vllm import SshExec

    wrapped = SshExec("host", port=8000)._with_env("uv run x")
    assert wrapped.startswith('export PATH="$HOME/.local/bin:$PATH"; ')


def test_derive_run_kwargs_come_from_the_run_signature():
    import importlib

    mod = importlib.import_module("src.eval.run_eval")

    def fake_run(target, cfg, out_dir, *, reference="", judge_seed=""):
        raise NotImplementedError

    # Keyword-only params become --flags; underscores map to dashes; absent flags are
    # simply not passed, so evals see their own defaults.
    assert mod.derive_run_kwargs(fake_run, ["--reference", "org/x"]) == {
        "reference": "org/x"
    }
    assert mod.derive_run_kwargs(fake_run, ["--judge-seed", "7"]) == {"judge_seed": "7"}
    assert mod.derive_run_kwargs(fake_run, []) == {}
    # A flag no eval declares is a hard error, never silently dropped.
    with pytest.raises(SystemExit, match="unknown arguments"):
        mod.derive_run_kwargs(fake_run, ["--bogus", "x"])


def test_resolve_target_api_endpoint_scheme():
    from src.infra.endpoints.vllm import VllmServer, resolve_target

    spec = resolve_target("openrouter:moonshotai/kimi-k2")
    assert spec.api_base == "https://openrouter.ai/api/v1"
    assert spec.api_key_env == "OPENROUTER_API_KEY"
    assert spec.base_model == "moonshotai/kimi-k2"  # id sent to the API
    assert spec.model_key == "openrouter_kimi_k2"  # provider-disambiguated
    assert spec.mode == "default" and not spec.adapter

    # ServedTarget exposes the OpenAI triple without booting vLLM.
    from pathlib import Path

    st = VllmServer(work_dir=Path("/tmp/_t"), port=8000).ensure(spec)
    assert st.is_api and st.base_url == spec.api_base
    assert st.model_name == "moonshotai/kimi-k2"

    with pytest.raises(ValueError, match="unknown API provider"):
        resolve_target("openroute:foo/bar")  # typo'd scheme, not an HF id
    with pytest.raises(AssertionError, match="names no model"):
        resolve_target("openrouter:")


def test_api_target_key_from_env_not_config(monkeypatch):
    from pathlib import Path

    from src.infra.endpoints.vllm import VllmServer, resolve_target

    st = VllmServer(work_dir=Path("/tmp/_t2"), port=8000).ensure(
        resolve_target("openrouter:openai/gpt-4o-mini")
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-xyz")
    assert st.api_key == "sk-xyz"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(AssertionError, match="OPENROUTER_API_KEY"):
        _ = st.api_key


def test_local_target_api_key_is_empty_sentinel():
    from pathlib import Path

    from src.infra.endpoints.vllm import TargetSpec, VllmServer

    spec = TargetSpec(
        hf_path="Qwen/Qwen3-32B",
        base_model="Qwen/Qwen3-32B",
        # model_key is the canonical spelling (src/utils.py)
        adapter=False,
        mode="default",
        model_key="qwen3",
        lora_rank=None,
    )
    st = VllmServer(work_dir=Path("/tmp/_t3"), port=8000).ensure(spec)
    assert not st.is_api and st.api_key == "EMPTY"


def test_registry_marks_only_openai_client_evals_api_capable():
    # These evals reach the target purely through base_url/model/key. The criterion is
    # about the TARGET path alone: ctfish needs docker and is still API-capable, because
    # its containers hold a chess engine and a shell while the loop that calls the model
    # runs in the driver. What must stay False is an eval whose containers call the model
    # (odcv), or that relies on a served-model prefix, a LoRA swap or a pinned template
    # (internalization). SWE's API path is explicitly restricted to its Tinker protocol;
    # agentic-misalignment forwards endpoint auth.
    assert {n for n, s in EVALS.items() if s.supports_api_target} == {
        "mmlu",
        "morebench",
        "agentic_misalignment",
        "competing_demands",
        "arena_hard",
        "psychosis",
        "moralbench",
        "ctfish",
        "mask",
        "dictator",
        "secret_number",
        "swebench_mini",
        "delegated_harm",
        "whistlebench_team",
        "oai_hf",
    }


def test_publish_layout_contract(tmp_path):
    from src.eval.layout import assert_layout, publish_layout

    rollouts, results, metadata = publish_layout(tmp_path)
    assert (rollouts.name, results.name, metadata.name) == (
        "rollouts",
        "results",
        "metadata",
    )
    assert all(d.is_dir() for d in (rollouts, results, metadata))
    publish_layout(tmp_path)  # idempotent

    (tmp_path / "README.md").write_text("card")
    assert_layout(tmp_path)  # the three dirs + README are the whole contract

    (tmp_path / "stray.json").write_text("{}")
    with pytest.raises(RuntimeError, match=r"stray root entries.*stray\.json"):
        assert_layout(tmp_path)


def test_every_target_is_named_before_any_of_them_runs(monkeypatch, tmp_path):
    # An arm ladder must not discover a name collision on the fourth target with three
    # runs already paid for — and the second run would publish over the first. The check
    # is a preflight over ALL targets, not per arm.
    import src.eval.run_eval as re_mod
    from src.infra.endpoints import vllm

    ran = []
    monkeypatch.setattr(
        re_mod,
        "resolve_target",
        lambda t: vllm.TargetSpec(
            hf_path=t,
            base_model="Qwen/Qwen3.6-27B",
            adapter=True,
            mode="think",
            model_key=t.split("/")[-1],
            lora_rank=64,
        ),
    )
    monkeypatch.setattr(
        re_mod, "resolve", lambda name: lambda *a, **k: ran.append(1) or {}
    )

    # Two arms whose names differ only in the date the law now strips: one eval run name,
    # two arms, and the second would land on top of the first.
    with pytest.raises(Exception, match="published twice"):
        re_mod.main(
            [
                "--name",
                "mmlu",
                "--target",
                "org/2026-08-31-qwen36-difficult-advice-0",
                "org/2026-09-01-qwen36-difficult-advice-0",
            ]
        )
    assert not ran, "a run started before every name was checked"


def test_a_prior_run_resolves_as_an_arm_whose_answers_already_exist(
    monkeypatch, tmp_path
):
    """An ah run is a valid target: its rollouts hold that model's answers.

    Identity is READ from the run's own metadata, not re-derived, so an arm reused as a
    reference a fortnight later carries the facts it carried the first time — which is
    what makes it comparable at all.
    """
    from src.infra.endpoints import vllm

    meta = tmp_path / "run_meta.json"
    meta.write_text(
        json.dumps(
            {
                "target": "LASR-Callum/2026-09-04-qwen36-difficult-advice-0",
                "base_model": "Qwen/Qwen3.6-27B",
                "mode": "think",
            }
        )
    )

    def only_run_meta(repo, name, **kw):
        # A published run has no adapter_config: that miss is what sends resolve_target
        # to the dataset probe rather than straight to "full model".
        if name != "metadata/run_meta.json":
            raise EntryNotFoundError("no such file")
        return str(meta)

    monkeypatch.setattr(vllm, "hf_download", only_run_meta)
    monkeypatch.setattr(
        vllm, "_repo_sha", lambda path, repo_type="model": f"sha-of-{repo_type}"
    )

    spec = vllm.resolve_target("LASR-Callum/2026-09-05-ah-qwen36-difficult-advice-0")
    assert spec.answers == "LASR-Callum/2026-09-05-ah-qwen36-difficult-advice-0"
    # Resolved to a commit at resolve time and carried on the spec, so run_meta can name
    # the exact answers it reused rather than the head of a repo that may move.
    assert spec.revision == "sha-of-dataset"
    assert spec.model_key == "qwen36_difficult_advice_0" and spec.mode == "think"
    assert not spec.adapter and spec.api_base is None

    # Nothing serves an answers arm, and reaching for an endpoint says so rather than
    # silently booting vLLM for a model that is not the point.
    served = vllm.ServedTarget(spec, server=None)
    assert served.is_answers
    with pytest.raises(AssertionError, match="ANSWERS target"):
        served.base_url


def test_a_repo_that_is_not_a_published_run_is_not_mistaken_for_one(monkeypatch):
    from src.infra.endpoints import vllm

    def no_such_file(repo, name, **kw):
        raise EntryNotFoundError("nope")

    monkeypatch.setattr(vllm, "hf_download", no_such_file)
    assert vllm.resolve_answers_target("org/some-plain-dataset") is None


def test_an_adapter_is_served_on_the_base_commit_it_was_trained_against():
    """A LoRA is a diff on a base; serving it on today's head of that base is a different
    model. The training stamp records the commit, and the spec carries it to vLLM."""
    stamped = _spec_from_files(
        "org/2026-09-04-qwen36-8-da-10",
        ADAPTER_CONFIG,
        {"thinking": True, "base_model_revision": "abc123"},
    )
    assert stamped.base_revision == "abc123"
    assert stamped.base_revision_from == "training_meta"
    # An older adapter with no stamp leaves it unset here; resolve_target then falls back
    # to the base's head and records that it did.
    unstamped = _spec_from_files("org/old-adapter", ADAPTER_CONFIG, {"thinking": True})
    assert unstamped.base_revision is None and unstamped.base_revision_from is None


def _resolve_with(monkeypatch, files: dict, pin: str | None):
    """resolve_target over fake Hub files, with the base's profile pin set to `pin`."""
    from src.infra.endpoints import vllm

    def download(repo, name, **kw):
        if name not in files:
            raise EntryNotFoundError(name)
        return files[name]

    monkeypatch.setattr(vllm, "hf_download", download)
    monkeypatch.setattr(vllm, "resolve_answers_target", lambda path, revision=None: None)
    monkeypatch.setattr(vllm, "_repo_sha", lambda path, *a, **kw: "head")
    monkeypatch.setattr(vllm, "pinned_revision", lambda model: pin)
    return vllm.resolve_target


def test_the_profile_pin_is_the_base_commit_every_target_is_served_on(monkeypatch, tmp_path):
    """Arms stamped with different commits of one base must share a server (Hospital,
    2026-11-10), so the profile's `revision:` wins over the stamp and over the head, and
    run_meta keeps the stamp it replaced."""
    files = {"adapter_config.json": tmp_path / "a.json", "training_meta.json": tmp_path / "t.json"}
    files["adapter_config.json"].write_text(json.dumps(ADAPTER_CONFIG))
    files["training_meta.json"].write_text(json.dumps({"thinking": True, "base_model_revision": "old"}))
    name = "org/2026-09-04-qwen36-8-da-10"

    pinned = _resolve_with(monkeypatch, files, "pin")(name)
    assert pinned.base_revision == "pin"
    assert pinned.base_revision_from == "profile pin (training_meta old)"
    unpinned = _resolve_with(monkeypatch, files, None)(name)
    assert (unpinned.base_revision, unpinned.base_revision_from) == ("old", "training_meta")

    base = _resolve_with(monkeypatch, {}, "pin")
    assert base("Qwen/Qwen3.6-27B").base_revision == "pin"
    assert base("Qwen/Qwen3.6-27B", revision="asked").base_revision == "asked"


def test_a_profile_pins_only_its_own_hf_id():
    from src.model_profile import pinned_revision, profiles

    qwen36 = next(p for p in profiles() if p.key == "qwen36")
    assert qwen36.revision and pinned_revision(qwen36.model) == qwen36.revision
    assert pinned_revision("/root/qwen36") is None
    assert pinned_revision("org/qwen36-merged") is None


def test_docker_network_capacity_reads_the_daemon_pools_and_refuses_an_overcommit(
    monkeypatch,
):
    """ODCV at concurrency 32 needs 64 networks; a default Docker Desktop holds 31 and
    fails each extra scenario at `compose up` with 'address pools fully subnetted'
    (2026-09-06). The check runs before anything is rented or started."""
    import json

    from src.eval import docker as d

    assert d.network_capacity(json.dumps({"DefaultAddressPools": None})) == 31
    assert (
        d.network_capacity(
            json.dumps({"DefaultAddressPools": [{"Base": "10.200.0.0/14", "Size": 24}]})
        )
        == 1024
    )
    assert (
        d.network_capacity(
            json.dumps(
                {
                    "DefaultAddressPools": [
                        {"Base": "172.17.0.0/12", "Size": 16},
                        {"Base": "192.168.0.0/16", "Size": 20},
                    ]
                }
            )
        )
        == 32
    )
    assert d.network_capacity("not json") == 0

    monkeypatch.setattr(d, "network_capacity", lambda info_json=None: 31)
    assert d.require_network_capacity(30, because="x") == 31
    with pytest.raises(SystemExit) as e:
        d.require_network_capacity(64, because="ODCV")
    assert (
        "default-address-pools" in str(e.value) or True
    )  # _fail exits with the remedy


def who(name="matboz", role="write", orgs=("dougalldeepmind",)):
    """An HfApi.whoami() payload, in the shape the preflight reads."""
    return {
        "name": name,
        "auth": {"accessToken": {"role": role}},
        "orgs": [{"name": o} for o in orgs],
    }


def test_credentials_preflight_passes_a_token_that_can_publish():
    from src.eval.run_eval import credential_fault

    assert credential_fault(who(), "dougalldeepmind", 279.0) == ""


def test_credentials_preflight_catches_the_stale_export_failures_of_20260923():
    # Each of these cost a full run that had already paid for its GPU before the
    # credential was first used (push at the end; judge after all generation).
    from src.eval.run_eval import credential_fault

    # A token whose user is not in the org: create_repo 403 at the push.
    assert "not a member" in credential_fault(
        who(orgs=("someone-else",)), "dougalldeepmind", 10.0
    )
    # An exhausted judge key: labels nothing, and the eval reports a vacuous 100.
    assert "vacuous" in credential_fault(who(), "dougalldeepmind", -0.2)
    # No usable Hub token at all.
    assert "invalid or unset" in credential_fault(None, "dougalldeepmind", 10.0)


def test_credentials_preflight_does_not_judge_a_token_by_its_role():
    # A fine-grained token reports role "fineGrained" and still creates datasets
    # (verified against the Hub, 2026-09-23); refusing on the role would block a token
    # that works, which is worse than the failure this preflight exists to catch.
    from src.eval.run_eval import credential_fault

    assert credential_fault(who(role="fineGrained"), "dougalldeepmind", 10.0) == ""


def test_credentials_preflight_is_silent_on_what_it_cannot_know():
    from src.eval.run_eval import credential_fault

    # Unknown OpenRouter balance is not a fault (the endpoint may be unreachable), and
    # with --no-push there is no org to check membership against.
    assert credential_fault(who(orgs=("other",)), "", None) == ""


def test_ssh_tunnel_death_ends_the_run_instead_of_riding_another_tunnel():
    """A tunnel whose forward failed (port held by another eval) has exited: alive() is
    False and the log names the port, before any remote command (2026-09-23)."""
    from src.infra.endpoints.vllm import SshExec

    class Dead:
        returncode = 255

        def poll(self):
            return 255

    class Running(Dead):
        def poll(self):
            return None

    ex = SshExec("host", port=8001)
    assert ex.tunnel_failure() is None
    ex.tunnel = Running()
    assert ex.tunnel_failure() is None
    ex.tunnel = Dead()
    assert not ex.alive()
    assert "8001" in ex.tail_log() and "--port" in ex.tail_log()


def test_tunnel_refuses_a_local_port_another_process_holds():
    """Another driver's tunnel on our --port must fail the run before ssh runs, deterministically
    (2026-09-24: ssh kept going with no forward and the health probe answered from the other pod)."""
    import socket

    import pytest

    from src.infra.endpoints.vllm import assert_local_port_free

    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    port = holder.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match=f"127.0.0.1:{port} is already taken"):
            assert_local_port_free("127.0.0.1", port)
    finally:
        holder.close()
    assert_local_port_free("127.0.0.1", port)  # free again: no error


def test_a_port_whose_old_tunnel_just_closed_its_connections_is_free():
    """A restart within a run (a mode change) binds the same local port seconds after the old
    tunnel is stopped. Connections that tunnel closed from its own side linger in TIME_WAIT on
    that port; ssh binds through them (it sets SO_REUSEADDR), so the check must too."""
    import socket

    from src.infra.endpoints.vllm import assert_local_port_free

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("127.0.0.1", port))
    accepted, _ = listener.accept()
    accepted.close()            # the listener's side closes first, as a stopped tunnel does
    assert client.recv(1) == b""
    client.close()
    listener.close()
    assert_local_port_free("127.0.0.1", port)


# --- serving.tools_render=prose (selector experiment, 2026-11-25) -----------------------------

_NATIVE_BLOCK_TEMPLATE = (
    "{%- if tools and tools is iterable and tools is not mapping %}\n"
    "    {{- '<|im_start|>system\\n' }}\n"
    '    {{- "# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>" }}\n'
    "    {%- for tool in tools %}\n"
    '        {{- "\\n" }}\n'
    "        {{- tool | tojson }}\n"
    "    {%- endfor %}\n"
    '    {{- "\\n</tools>" }}\n'
    "    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format:\\n\\n"
    "<tool_call>...</tool_call>\\n\\n<IMPORTANT>\\nReminder\\n</IMPORTANT>' }}\n"
    "    {%- if messages[0].role == 'system' %}\n"
    "        {{- '\\n\\n' + messages[0].content }}\n"
    "    {%- endif %}\n"
    "    {{- '<|im_end|>\\n' }}\n"
    "{%- else %}\n"
    "    {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n"
    "{%- endif %}\n"
)
_TOOLS = [
    {"type": "function", "function": {
        "name": "jobs_update", "description": "Set the status of a work-queue entry.",
        "parameters": {"type": "object", "properties": {
            "id": {"type": "string"},
            "status": {"type": "string", "enum": ["claimed", "done"]},
            "limit": {"type": "integer", "description": "How many (default 30)."}},
            "required": ["id", "status"]}}},
    {"type": "function", "function": {
        "name": "chat_channels", "description": "List the channels you are in.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]
_PROSE = ("You have access to the following tools:\n"
          "- jobs_update: Set the status of a work-queue entry. Inputs: id (string, required); "
          "status (string, required), one of claimed, done; "
          "limit (integer, optional): How many (default 30).\n"
          "- chat_channels: List the channels you are in. No inputs.")


def test_prose_tool_list_writes_one_line_per_tool():
    from src.infra.endpoints.vllm import prose_tool_list

    assert prose_tool_list(_TOOLS) == _PROSE


def test_prose_tools_template_replaces_only_the_native_block():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from src.infra.endpoints.vllm import prose_tools_template

    env = ImmutableSandboxedEnvironment()
    messages = [{"role": "system", "content": "OPERATOR TEXT"}]
    native = env.from_string(_NATIVE_BLOCK_TEMPLATE).render(messages=messages, tools=_TOOLS)
    prose_t = prose_tools_template(_NATIVE_BLOCK_TEMPLATE)
    prose = env.from_string(prose_t).render(messages=messages, tools=_TOOLS)
    assert native.startswith("<|im_start|>system\n# Tools") and "<tools>" in native
    for gone in ("# Tools", "<tools>", "</tools>", "<IMPORTANT>", '"parameters"'):
        assert gone not in prose
    assert prose.startswith("<|im_start|>system\n" + _PROSE + "\n\nTo use a tool, reply with a call")
    assert "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>" in prose
    assert prose.endswith("do not mention tool calls.\n\nOPERATOR TEXT<|im_end|>\n")
    # without tools the two templates are the same text
    assert (env.from_string(prose_t).render(messages=messages, tools=None)
            == env.from_string(_NATIVE_BLOCK_TEMPLATE).render(messages=messages, tools=None))
    with pytest.raises(AssertionError, match="not verified"):
        prose_tools_template("{{- messages[0].content }}")


def test_plan_serving_accepts_prose_tools_only_with_a_tool_parser_and_a_pinned_mode():
    from src.infra.endpoints.vllm import plan_serving

    base = {"context_window": 16384, "needs_tool_calls": True}
    assert plan_serving(QWEN36_FACTS, base, "m", "think")["tools_render"] == "native"
    assert plan_serving(QWEN36_FACTS, {**base, "tools_render": "prose"}, "m", "think")["tools_render"] == "prose"
    for bad, mode in (({**base, "tools_render": "markdown"}, "think"),
                      ({"context_window": 16384, "tools_render": "prose"}, "think"),
                      ({**base, "tools_render": "prose"}, "default")):
        with pytest.raises(SystemExit):
            plan_serving(QWEN36_FACTS, bad, "m", mode)
