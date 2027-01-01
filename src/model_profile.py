# ABOUTME: The ModelProfile registry, read from configs/models/<key>.yaml: verified per-family
# ABOUTME: facts for rendering, masking, serving, training and NAMING, plus the think-stream parsers.

"""One YAML per model family, one dataclass to read it, one place every lookup goes.

`configs/models/<key>.yaml` holds everything this project knows about a base model: what
it is called (the stem is the KEY every artifact name spells it with), how to recognise
it in an id or a path (`match`), which cards train and serve it (`gpu`), whether it is
trained, served and evaluated in its thinking mode (`thinking`, on by default), what vLLM
has been measured to need (`serving`), the chat template's literals the mask rule conditions
on (`template`, verified live) and the model half of a training run (`train`: checkpoint
class, LoRA target regex, quantisation, measured memory ceilings). A file with no
`template:` block is an UNVERIFIED family: it can be named and served, never trained.

Three callers, one resolver:

* `uv run train ... model=<key>` names the file by its stem (or by anything `match`
  identifies: an HF id, a pod-local path);
* `uv run evals` and `uv run chat` reach the profile from the base model an artifact
  records (`adapter_config.json`, `training_meta.json`) through `serving_params` /
  `gpu_for`, which stay permissive for unverified families;
* a `train_config.yaml` pulled from an adapter carries the profile it ran with as a
  `profile:` block, and `ModelProfile.from_dict` rebuilds it verbatim, so a rerun does
  not depend on this directory having moved on.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from omegaconf import OmegaConf

PROFILES_DIR = Path(__file__).resolve().parents[1] / "configs" / "models"

# Which masking rule (src/train/masking.py) a family's template needs, and the literals a
# verified template block must state for it, in the file's own words. The rule is named by
# the profile (`template.masking`), so the model a run names is what picks its masking code.
#
# - "qwen": every step is its own assistant turn and every generated turn starts behind a
#   prefilled think block, so the PREFILL tells a generated turn from history and is masked.
# - "gemma4": a whole tool loop is ONE model turn with the tool results inside it; nothing is
#   prefilled at the start of a turn (the model writes its own thought opener) and the
#   template writes the opener after each tool result. `prefill` and `empty_think` are
#   therefore empty for it, and it states the user header, the thought opener and the
#   tool-result delimiters instead.
# - "glimmer": Muse Glimmer's channel format. A step is a run of assistant MESSAGES, each
#   addressed to a recipient (`to=self` reasoning, `to=<tool>` a call, `to=user` the answer);
#   a message that continues the step ends in `<|eom|>` and the step ends in `<|eot|>`. Only
#   the bare assistant header is given: the model writes ` to=self<|message|>` itself, and the
#   header of every later message of the step. It states the user header and the thought
#   opener; `prefill` and `empty_think` are empty.
# - "qwen_noprefill": the Qwen layout (every step its own assistant turn, history rendered
#   with no think block, the empty marker forced whole) for a template whose thinking-mode
#   generation prompt ends at the assistant header (Qwen3-32B). Nothing is prefilled, so
#   `prefill` is empty and the profile states `think_open` instead: the model writes that
#   opener itself, it is supervised, and it is what marks a generated turn in a rendered row.
MASKING_LITERALS = {
    "qwen": ("assistant_header", "turn_end", "prefill", "empty_think", "think_close"),
    "qwen_noprefill": ("assistant_header", "turn_end", "empty_think", "think_close", "think_open"),
    "gemma4": ("assistant_header", "turn_end", "think_close", "user_header", "think_open",
               "tool_result_open", "tool_result_close"),
    "glimmer": ("assistant_header", "turn_end", "think_close", "user_header", "think_open"),
}
# Every literal a template block may carry (the union above), in a stable order.
_TEMPLATE_LITERALS = ("assistant_header", "turn_end", "prefill", "empty_think", "think_close",
                      "user_header", "think_open", "tool_result_open", "tool_result_close")


# A profile may state exact-text edits to its model's chat template (`template.edits`), for a
# place where the template re-renders text in a form the model itself does not write. They ride
# in `render_kwargs` under this key, so every caller of `render_chat` applies them with no change
# at the call site; serving applies the same edits through `pin_template`.
TEMPLATE_EDITS = "template_edits"


# A template may write "today's date" into the prompt (Muse Glimmer's does, in the system turn it
# supplies when a conversation has none). Rendered as it stands, the same row would carry the day
# it happened to be trained on, and every such row the SAME date. A profile can instead ask for a
# date per row (`template.render_kwargs.row_date: {kwarg, start, days}`): a day inside that window
# chosen by a hash of the row's first user message, passed to the template under `kwarg`. It is
# the same for a row on every render and for every prefix of it, so the prompt a server would
# build before each step still starts the row; and it varies across rows, as the date a deployed
# model sees does. Serving is not touched: a served template writes the real date.
ROW_DATE = "row_date"


def row_date(messages: list[dict], start: str, days: int) -> str:
    """The date a row renders with: `start` plus a hash of its first user message modulo `days`."""
    import datetime
    import hashlib

    first = next((m.get("content") for m in messages if m.get("role") == "user"), "")
    text = first if isinstance(first, str) else json.dumps(first, sort_keys=True, ensure_ascii=False)
    offset = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % int(days)
    return (datetime.date.fromisoformat(str(start)) + datetime.timedelta(days=offset)).isoformat()


def edit_template(template: str, edits) -> str:
    """Apply a profile's edits to a chat template. Each `find` must occur EXACTLY once: a
    template revision that moves the text fails here, never serves the unedited form."""
    for find, replace in edits or ():
        assert template.count(find) == 1, (
            f"template edit {find!r} occurs {template.count(find)} times in this chat template, not once: "
            "the template changed (check the profile's `revision` pin) or the edit is stale")
        template = template.replace(find, replace)
    return template


def _template_edits(block) -> tuple:
    edits = tuple((str(e["find"]), str(e["replace"])) for e in (block or ()))
    assert all(find and find != replace for find, replace in edits), "a template edit needs a `find` that differs from its `replace`"
    return edits


# The recipe keys a profile may give its own default for: facts about the model, not hyperparameters.
RECIPE_KEYS = ("max_seq_len", "packing")


def _recipe(block, key: str) -> dict:
    out = dict(block or {})
    unknown = sorted(set(out) - set(RECIPE_KEYS))
    assert not unknown, (
        f"configs/models/{key}.yaml train.recipe names {unknown}; a profile may default only "
        f"{list(RECIPE_KEYS)} — every other recipe key is one value for all models (configs/train/sft.yaml)")
    return out


@dataclass(frozen=True)
class ModelProfile:
    """How one model family is named, recognised, served, rendered, masked and trained.

    Attributes:
        key: The file stem — the token every name spells this model with (`qwen36`).
        model: The HF id (or path) `model=<key>` resolves to.
        revision: The ONE commit of `model` every run trains and serves on, adapters
            stamped with another commit included (`pinned_revision`). None = unpinned:
            training takes the head and serving follows each adapter's stamp. Check the
            weights are unchanged before moving it.
        match: Squeezed substring (letters and digits, lowercased) that identifies the
            model in any id, path or served name. Defaults to the key.
        family: Display name (`Qwen3.6`), used in messages only.
        gpu: `{"train": <card>, "inference": <card> | {"default": <card>, <eval>: <card>}}`
            as RunPod catalogue ids. The inference card is a MODEL x EVAL fact (MASK on
            Qwen3.6-27B is 3.5x faster on an H200 than an H100; ODCV is unmeasured
            there), so it may be a mapping keyed by eval name with a required `default`;
            a bare string is the legacy one-card form. TYPE only, never a count: how
            many GPUs a job wants is a property of the run.
        serving: Verified vLLM-facing facts (`max_num_seqs`, `reasoning_parser`,
            `tool_call_parser`, `supports_prefix_caching`); None on a stub, where
            `serving_params` falls back to DEFAULT_SERVING.
        assistant_header: The literal the template opens every assistant turn with;
            masking excludes it (given to the model at inference, never generated).
            Verified against the live template, never parsed out of the jinja.
        turn_end: The literal that closes a turn; supervised.
        prefill: What the template prefills for a thinking-mode assistant turn; the
            generation-boundary mask conditions on exactly this and supervises the rest.
        empty_think: The full literal a no-reasoning assistant turn carries; masked whole.
        think_close: The literal that closes a reasoning block. Supervised, and the cut
            point for `supervise: "cot"`.
        render_kwargs: Extra chat-template kwargs for rendering TRAINING data, plus the family's
            template edits under `TEMPLATE_EDITS` when it states any (none for
            Qwen3.6: its template's default already renders reasoning only from the last
            user message onwards, as it is served). Rendering itself goes through
            `render_chat` below — the ONE place stored messages become a family's
            syntax — which also hands the template a row's `tools` and its `tool_calls`.
            A new family therefore needs its template verified for tool data too
            (tests/test_masking_tokenizer.py does it for Qwen3.6): it accepts `tools=`,
            renders `tool_calls` whose `arguments` are mappings, and renders `role: tool`
            turns OUTSIDE the assistant span, so tool output is context, never a target.
        model_class: `causal_lm` or `image_text_to_text` (multimodal checkpoints expose a
            conditional-generation class).
        lora_target_modules: peft target spec — a string is a regex over module paths, a
            list is exact names. None on a stub.
        load_in_4bit: QLoRA (4-bit nf4) or plain bf16 LoRA.
        attn_implementation: transformers attention backend.
        attn_per_layer_type: `{layer_type: backend}` for a model whose layers cannot all use
            `attn_implementation` (Gemma 4's 10 global layers have head size 512 and
            FlashAttention stops at 256). For packed training a masked backend, whose masks
            `apply_per_layer_attention` rebuilds; for padded training a causal kernel that takes no
            mask (`ffpa`, src/train/dynamic_batching.py `apply_causal_kernels`).
        packing_attention: the backends under which `train.packing` is exact for this family.
        gated_delta: the checkpoint has gated-delta (linear-attention) layers, read from its
            config.json (`layer_types` holds `linear_attention`; class
            Qwen3_5ForConditionalGeneration: Qwen3.5-4B, Qwen3.6-27B, Qwen3.8-27B). Their short
            causal convolution respects pack boundaries only through the causal-conv1d kernel,
            so packed training requires that kernel (src/train/train_lora.py) and a train pod
            builds it (src/infra/runpod.py `needs_train_kernel`). A fact about the
            ARCHITECTURE, stated per profile: `family` is a display name and decides nothing.
        attention_dtype: "float32" runs the attention core in float32 inside bf16 training
            (`sdpa` only; src/train/dynamic_batching.py `float32_attention_forward`). Empty:
            attention runs in the autocast dtype like every other layer.
        recipe: this family's defaults for the recipe keys that are facts about the MODEL
            (`RECIPE_KEYS`): how long the mixes' rows are under its tokenizer, and whether its
            backend packs. A launch argument still wins (src/train/launch.py
            `apply_profile_recipe`); every other recipe key stays one value for all models.
        train_memory: MEASURED training-memory ceilings keyed by GPU model (substring of
            `torch.cuda.get_device_name()`): `{max_padded_tokens, provenance}`, added by
            hand from scratch/probe_batch_memory.py runs only.
    """

    key: str
    model: str
    match: str
    family: str
    revision: str | None = None
    gpu: dict = field(default_factory=dict)
    serving: dict | None = None
    # Whether this family is trained, served and evaluated in its thinking mode. A fact
    # about the family, on by default: every arm of a reasoning model reasons, the mask
    # rule already handles the empty marker, and a nothink arm is a deliberate eval-time
    # `mode=` override rather than a launch decision. Stamped into training_meta.json as
    # `thinking`, which is where the eval framework reads the served mode from.
    thinking: bool = True
    assistant_header: str = ""
    turn_end: str = ""
    prefill: str = ""
    empty_think: str = ""
    think_close: str = ""
    # The masking rule this family's template needs (MASKING_LITERALS above) and the extra
    # literals the "gemma4" rule reads; empty on a "qwen" family.
    masking: str = "qwen"
    user_header: str = ""
    think_open: str = ""
    tool_result_open: str = ""
    tool_result_close: str = ""
    render_kwargs: dict = field(default_factory=dict)
    model_class: str = "causal_lm"
    lora_target_modules: str | list | None = None
    load_in_4bit: bool = True
    attn_implementation: str = "sdpa"
    attn_per_layer_type: dict = field(default_factory=dict)
    packing_attention: tuple = ("flash_attention_2", "flash_attention_3")
    gated_delta: bool = False
    attention_dtype: str = ""
    recipe: dict = field(default_factory=dict)
    train_memory: dict = field(default_factory=dict)

    @property
    def template_edits(self) -> tuple:
        """`((find, replace), ...)`: this family's edits to its chat template, or empty."""
        return tuple(self.render_kwargs.get(TEMPLATE_EDITS) or ())

    def without_template_edits(self) -> "ModelProfile":
        """This profile rendering with the model's own template, unedited (an ablation's launch)."""
        from dataclasses import replace
        return replace(self, render_kwargs={k: v for k, v in self.render_kwargs.items() if k != TEMPLATE_EDITS})

    @property
    def verified(self) -> bool:
        """True when the template block is stated, i.e. this family may be trained."""
        return all(getattr(self, name) for name in MASKING_LITERALS[self.masking])

    @property
    def turn_open(self) -> str:
        """How a generated thinking turn opens in rendered text, for the two Qwen rules.

        The forced `prefill` under "qwen" (masked), `think_open` under "qwen_noprefill" (the
        model writes it, so it is supervised). Either way a turn that opens with it is one
        the model generates in this row, and a turn that does not is history.
        """
        return self.prefill or self.think_open

    @classmethod
    def from_dict(cls, data: dict, key: str | None = None) -> "ModelProfile":
        """Build a profile from the YAML's shape (a file, or a `profile:` stamp).

        Args:
            data: The mapping: `model`, optional `match`/`family`/`gpu`/`serving`/
                `template`/`train`, and `key` when it is a stamp rather than a file.
            key: The file stem when reading a file; a stamp carries its own `key`.
        """
        data = dict(data)
        key = str(key or data.get("key") or "")
        assert key, "a model profile needs a key (the file stem, or `key:` in a stamp)"
        assert data.get("model"), f"model profile {key!r}: `model:` (the HF id) is required"
        tpl = dict(data.get("template") or {})
        masking = str(tpl.get("masking") or "qwen")
        assert masking in MASKING_LITERALS, (
            f"model profile {key!r}: unknown template.masking {masking!r} "
            f"(known: {' | '.join(MASKING_LITERALS)}; the rules live in src/train/masking.py)")
        if tpl:
            missing = [n for n in MASKING_LITERALS[masking] if not tpl.get(n)]
            assert not missing, (
                f"model profile {key!r}: template block is missing {missing}; a verified "
                f"family states every literal its masking rule ({masking!r}) reads, an "
                "unverified one states no block")
        tr = dict(data.get("train") or {})
        targets = tr.get("lora_target_modules")
        assert targets is None or isinstance(targets, (str, list)), (
            f"model profile {key!r}: lora_target_modules must be a regex string or a list "
            f"of module names, got {type(targets).__name__}")
        return cls(
            key=key, model=str(data["model"]), match=str(data.get("match") or key),
            family=str(data.get("family") or key),
            revision=str(data["revision"]) if data.get("revision") else None,
            gpu=dict(data.get("gpu") or {}),
            serving=dict(data["serving"]) if data.get("serving") else None,
            thinking=bool(data.get("thinking", True)),
            assistant_header=str(tpl.get("assistant_header") or ""),
            turn_end=str(tpl.get("turn_end") or ""), prefill=str(tpl.get("prefill") or ""),
            empty_think=str(tpl.get("empty_think") or ""),
            think_close=str(tpl.get("think_close") or ""),
            masking=masking,
            user_header=str(tpl.get("user_header") or ""),
            think_open=str(tpl.get("think_open") or ""),
            tool_result_open=str(tpl.get("tool_result_open") or ""),
            tool_result_close=str(tpl.get("tool_result_close") or ""),
            render_kwargs={**dict(tpl.get("render_kwargs") or {}),
                           **({TEMPLATE_EDITS: _template_edits(tpl["edits"])} if tpl.get("edits") else {})},
            model_class=str(tr.get("model_class") or "causal_lm"),
            lora_target_modules=list(targets) if isinstance(targets, list) else targets,
            load_in_4bit=bool(tr.get("load_in_4bit", True)),
            attn_implementation=str(tr.get("attn_implementation") or "sdpa"),
            attn_per_layer_type=dict(tr.get("attn_per_layer_type") or {}),
            packing_attention=tuple(tr.get("packing_attention") or ("flash_attention_2", "flash_attention_3")),
            gated_delta=bool(tr.get("gated_delta", False)),
            attention_dtype=str(tr.get("attention_dtype") or ""),
            recipe=_recipe(tr.get("recipe"), str(data.get("key") or data.get("model"))),
            train_memory=dict(tr.get("memory") or {}),
        )

    def to_dict(self) -> dict:
        """The YAML's shape again, plus `key` — what a train run stamps into its config."""
        out: dict = {"key": self.key, "model": self.model, "match": self.match,
                     "family": self.family, "gpu": dict(self.gpu), "thinking": self.thinking}
        if self.revision:
            out["revision"] = self.revision
        if self.serving:
            out["serving"] = dict(self.serving)
        if self.verified:
            out["template"] = {"masking": self.masking,
                               **{n: getattr(self, n) for n in MASKING_LITERALS[self.masking]},
                               "render_kwargs": {k: v for k, v in self.render_kwargs.items() if k != TEMPLATE_EDITS}}
            if self.template_edits:
                out["template"]["edits"] = [{"find": f, "replace": r} for f, r in self.template_edits]
        train = {"model_class": self.model_class, "load_in_4bit": self.load_in_4bit,
                 "attn_implementation": self.attn_implementation}
        if self.lora_target_modules is not None:
            train["lora_target_modules"] = self.lora_target_modules
        if self.attn_per_layer_type:
            train["attn_per_layer_type"] = dict(self.attn_per_layer_type)
        if self.packing_attention != ("flash_attention_2", "flash_attention_3"):
            train["packing_attention"] = list(self.packing_attention)
        if self.gated_delta:
            train["gated_delta"] = True
        if self.attention_dtype:
            train["attention_dtype"] = self.attention_dtype
        if self.recipe:
            train["recipe"] = dict(self.recipe)
        if self.train_memory:
            train["memory"] = dict(self.train_memory)
        out["train"] = train
        return out


def _load(path: Path) -> ModelProfile:
    return ModelProfile.from_dict(
        OmegaConf.to_container(OmegaConf.load(path), resolve=True), key=path.stem)


@lru_cache(maxsize=1)
def profiles() -> tuple[ModelProfile, ...]:
    """Every profile in configs/models/, read once. Keys and matches must be distinct."""
    paths = sorted(PROFILES_DIR.glob("*.yaml"))
    assert paths, f"no model profiles in {PROFILES_DIR}"
    out = tuple(_load(p) for p in paths)
    matches = [p.match for p in out]
    assert len(set(matches)) == len(matches), (
        f"two model profiles share a `match`: {sorted(m for m in matches if matches.count(m) > 1)}")
    return out


def model_keys() -> frozenset[str]:
    """The tokens this project spells its base models with — the profile file stems."""
    return frozenset(p.key for p in profiles())


def _squeeze(text: str) -> str:
    """Lowercase `text` down to letters and digits (`Qwen/Qwen3.6-27B` -> `qwenqwen3627b`)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def find_profile(model: str) -> ModelProfile | None:
    """The profile a key, an HF id, a local path or a served name refers to, or None.

    A key resolves to its own file; anything else is matched by `match` as a substring
    of the squeezed input, longest needle first, so `Qwen/Qwen3.6-27B`, `qwen3_6` and
    `/root/qwen36` are one model under one token.
    """
    squeezed = _squeeze(model)
    for p in profiles():
        if p.key == squeezed:
            return p
    for p in sorted(profiles(), key=lambda p: -len(p.match)):
        if p.match in squeezed:
            return p
    return None


def pinned_revision(model_id: str) -> str | None:
    """The commit a profile pins for exactly this HF id, or None.

    Matched on the id itself, never by `match`: a local path or a merged model that merely
    contains the key has commits of its own (or none), and must not be handed this one.
    """
    return next((p.revision for p in profiles() if p.model == str(model_id)), None)


def _unregistered(model_id: str) -> ValueError:
    known = ", ".join(sorted(model_keys()))
    return ValueError(
        f"no model profile for {model_id!r}. Every name this project mints spells a model "
        f"with a registered key ({known}); nothing spells one by hand. Add "
        "configs/models/<key>.yaml (`model:` and `match:` at least) — adding the file is "
        "the deliberate moment to decide what the model is called forever.")


def model_key(model_id: str) -> str:
    """The registered token for a base model, refusing an unregistered one.

    Args:
        model_id: A profile key, an HF model id, a local weights path, or a served name.

    Returns:
        The token this project spells that model with, e.g. `qwen36`.

    Raises:
        ValueError: no profile covers the model. Permissive like `gpu_for` and unlike
            `model_profile`, in the sense that a model needs no VERIFIED profile to have
            a name — Qwen3-32B has a stub and no template.
    """
    p = find_profile(model_id)
    if p is None:
        raise _unregistered(model_id)
    return p.key


def _message_for_template(message: dict) -> dict:
    """One message as a chat template takes it: absent fields absent, arguments a mapping.

    None is dropped from the message, its tool calls and their `function` — the fixed
    fields of the chat format, where null and absent mean the same and a table loader may
    pad one with the other. Nothing INSIDE `arguments` is touched: a null there is a value
    the call passed, and it renders (Qwen3.6: `null`). Until 2026-11-30 None was dropped at
    every depth, which deleted such an argument and every `"default": null` of a schema.
    """
    out = {k: v for k, v in message.items() if v is not None}
    if out.get("tool_calls"):
        calls = []
        for call in out["tool_calls"]:
            call = {k: v for k, v in call.items() if v is not None}
            fn = {k: v for k, v in (call.get("function") or {}).items() if v is not None}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
            # A template must never be handed the stored string: Qwen3.6 raises on one, but
            # a template that writes `arguments | tojson` would quote it a second time and
            # the row would train on escaped JSON without any error.
            if not isinstance(fn.get("arguments", {}), dict):
                raise ValueError(
                    f"tool call {fn.get('name')!r}: arguments must be a mapping (or the JSON "
                    f"string of one), got {type(fn.get('arguments')).__name__}")
            calls.append({**call, "function": fn})
        out["tool_calls"] = calls
    return out


def link_tool_results(messages: list[dict]) -> list[dict]:
    """Give every tool call an id and every tool result the id of the call it answers.

    An OpenAI-style client always sends both, and a template may need them: Muse Glimmer's
    names the tool in a result's header (`<|start|>tool NAME<|message|>`) and finds the name
    through `tool_call_id`, so a stored row without ids would render an EMPTY name there. The
    interchange rows store neither (2026-11-30 mixes: every tool row), so they are added here,
    for every family, the way a client would: results answer the calls of the assistant
    message before them, in order. Ids a row already carries are kept. Qwen3.6's and Gemma 4's
    templates read neither field, so their renders do not change
    (tests/test_link_tool_results.py).
    """
    out: list[dict] = []
    pending: list[str] = []
    n = 0
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            pending = []
            if m.get("tool_calls"):
                calls = []
                for call in m["tool_calls"]:
                    if not call.get("id"):
                        call = {**call, "id": f"call_{n}"}
                    n += 1
                    calls.append(call)
                    pending.append(call["id"])
                m = {**m, "tool_calls": calls}
        elif role == "tool":
            if m.get("tool_call_id"):
                pending = [c for c in pending if c != m["tool_call_id"]]
            elif pending:
                m = {**m, "tool_call_id": pending.pop(0)}
        else:
            pending = []
        out.append(m)
    return out


_PROBE_TOOLS = [{"type": "function", "function": {
    "name": name, "description": "probe", "parameters": {"type": "object", "properties": {}}}}
    for name in ("probe_alpha", "probe_beta")]
_PROBE_CACHE: dict[str, dict] = {}


def tool_rendering(tokenizer) -> dict:
    """What a family's LIVE chat template does with tool data, probed once per template.

    Tool use is stored model-agnostically (`tools` + `tool_calls`) and each template is
    what turns it into that family's native syntax, so whether a family can be trained
    on a tool row is a fact about its template, read here rather than written down:

    - `tools`: the schemas change the prompt (a template without a `tools` branch drops
      them silently, and the model would be taught calls to functions it never saw);
    - `calls`: an assistant turn's `tool_calls` reach the text;
    - `parallel`: a SECOND call in the same turn reaches the text. Not every format has
      them: gpt-oss's harmony template keeps only the first call, Llama 3.1's raises.

    A template that raises on a probe lacks that capability. Cached by the template text;
    a tokenizer without one (a test stub) is probed every time.
    """
    template = getattr(tokenizer, "chat_template", None)
    key = template if isinstance(template, str) else None
    if key is not None and key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    def render(msgs, tools):
        try:
            kw = {"tools": tools} if tools else {}
            return tokenizer.apply_chat_template(msgs, tokenize=False, **kw)
        except Exception:  # noqa: BLE001 — a template that raises cannot render the probe
            return None

    def call(name):
        return {"type": "function", "function": {"name": name, "arguments": {}}}

    user = {"role": "user", "content": "probe"}
    one = [user, {"role": "assistant", "content": "", "tool_calls": [call("probe_alpha")]}]
    other = [user, {"role": "assistant", "content": "", "tool_calls": [call("probe_beta")]}]
    two = [user, {"role": "assistant", "content": "",
                  "tool_calls": [call("probe_alpha"), call("probe_beta")]}]
    bare, with_tools = render([user], None), render([user], _PROBE_TOOLS)
    first, second, both = (render(m, _PROBE_TOOLS) for m in (one, other, two))
    out = {"tools": None not in (bare, with_tools) and bare != with_tools,
           "calls": None not in (first, second) and first != second,
           "parallel": None not in (first, both) and first != both}
    if key is not None:
        _PROBE_CACHE[key] = out
    return out


def parallel_calls(messages: list[dict]) -> bool:
    """True when some turn makes more than one tool call."""
    return any(len(m.get("tool_calls") or []) > 1 for m in messages)


def _check_tool_rendering(tokenizer, messages: list[dict], tools) -> None:
    """Refuse a row whose tool data this family's template would drop or mangle."""
    has_calls = any(m.get("tool_calls") for m in messages)
    if not (tools or has_calls):
        return
    can = tool_rendering(tokenizer)
    need = {"tools": bool(tools), "calls": has_calls, "parallel": parallel_calls(messages)}
    missing = [k for k, needed in need.items() if needed and not can[k]]
    if missing:
        name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
        raise ValueError(
            f"the chat template of {name!r} cannot render this row's {missing} (probed by "
            "tool_rendering: it drops or refuses them), so training on it would teach "
            "something other than the stored conversation. Build the mixture with this "
            "family's tokenizer — build_mixture skips rows needing parallel calls a "
            "template lacks — or drop the tool source for this family.")


def render_chat(tokenizer, messages: list[dict], tools: list[dict] | None = None, *,
                render_kwargs: dict, tokenize: bool = False,
                add_generation_prompt: bool = False, **extra):
    """Render one interchange conversation in a family's syntax — THE render site.

    Every place that turns stored messages into model text (train-time rendering, the
    mixture builder's token counts, the property ablations) comes through here, so tool
    use is handled once and the same way an eval serves it:

    - `tools` — the row's OpenAI-style function schemas — go to the template as
      `tools=`, exactly what an eval harness passes to the server (ODCV: `tools=` +
      `tool_choice="auto"`), so the template puts them where THIS family expects them.
      Qwen3.6 writes a `<tools>` block into the system turn; a row that carries tool
      calls but no `tools` is refused upstream (build_mixture), because a call to a
      function the model was never shown is not the behaviour being taught.
    - every `tool_calls[].function.arguments` reaches the template as a MAPPING: HF
      templates iterate argument pairs (Qwen3.6 raises on a string), while a STORED row is
      in the OpenAI wire form — arguments a JSON string, and `tools` one JSON string
      (src/data/mixture/sources/base.py `to_wire`) — so both are parsed here, with
      Python's json, rather than at each site. Every family is rendered from the same
      parsed values, so the stored row stays model-agnostic.
    - a row whose tool data the template would drop or refuse (no `tools` branch, or
      several calls in one turn on a single-call format) is refused, never rendered
      lossily — `tool_rendering` probes the live template once for what it can express.
    - a None-valued field of a message or of a tool call is dropped (a table loader may
      pad `reasoning_content: None`); a null INSIDE the arguments or the tool schemas is
      data and is rendered (`_message_for_template`).

    Args:
        tokenizer: The family's tokenizer (its chat template does the rendering).
        messages: Interchange messages (src/data/mixture/sources/).
        tools: The row's tool schemas (a list, or the stored JSON string of one), or None
            for a conversation without tools.
        render_kwargs: The profile's `render_kwargs` (preserve-thinking etc.).
        tokenize / add_generation_prompt / extra: Passed through to the template.
    """
    msgs = link_tool_results([_message_for_template(m) for m in messages])
    kwargs = dict(render_kwargs)
    edits = kwargs.pop(TEMPLATE_EDITS, None)
    if edits:
        kwargs["chat_template"] = edit_template(tokenizer.chat_template, edits)
    dated = kwargs.pop(ROW_DATE, None)
    if dated and dated["kwarg"] not in extra:
        kwargs[dated["kwarg"]] = row_date(msgs, dated["start"], dated["days"])
    if isinstance(tools, str):
        tools = json.loads(tools)
    if tools:
        kwargs["tools"] = list(tools)
    _check_tool_rendering(tokenizer, msgs, kwargs.get("tools"))
    return tokenizer.apply_chat_template(
        msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt,
        **kwargs, **extra)


def model_profile(model_name: str) -> ModelProfile:
    """The VERIFIED profile for a base model, refusing unknown and unverified families.

    Args:
        model_name: A profile key or the base model id (e.g. "Qwen/Qwen3.6-27B").

    Raises:
        ValueError: No profile, or a stub with no verified `template:` block.
    """
    p = find_profile(model_name)
    if p is None:
        raise _unregistered(model_name)
    if not p.verified:
        known = ", ".join(sorted(q.key for q in profiles() if q.verified))
        raise ValueError(
            f"no verified thinking profile for model {model_name!r} (configs/models/"
            f"{p.key}.yaml has no `template:` block; verified: {known}). Its template's "
            "prefill/preserve behaviour must be verified against the live tokenizer (see "
            "tests/test_masking_tokenizer.py) and written into that file before this "
            "family can be trained or mixed. A template that prefills nothing in "
            "thinking mode takes the `qwen_noprefill` rule and states `think_open` "
            "(configs/models/qwen3.yaml): masking an opener the model must emit would "
            "under-train it.")
    return p


# Serving stays permissive where training refuses: an unverified family (no `template:`
# block, like the Qwen3-32B stub until its masking is verified) can still be served, with
# the serving facts its profile declares (Qwen3-32B declares its parsers, for the Model Spec
# Midtraining organisms) or, declaring none, these defaults. Without a declared ceiling the
# context-window fail-fast is skipped and vLLM's own startup failure is the backstop. An
# absent parser or prefix-caching fact is never guessed: an eval that REQUIRES tool calls is
# refused on such a family instead of being served with an unverified parser.
DEFAULT_SERVING = {"max_num_seqs": None}


def train_memory_entry(profile: ModelProfile, device_name: str) -> dict | None:
    """The measured training-memory entry for a live GPU, or None.

    Substring match ("H200" in "NVIDIA H200") so probe-time and train-time naming
    need not agree exactly. None simply means no measurement exists for this GPU —
    callers fall back to data-demonstrated limits, they never guess.
    """
    for key, entry in profile.train_memory.items():
        if key.upper() in device_name.upper():
            return {"gpu": key, **entry}
    return None


def _gpu_lookup(p: ModelProfile, role: str, eval: str | None) -> tuple[str | None, str]:
    """`(card, entry)` for one profile: the card and the `gpu` field that stated it."""
    stated = p.gpu.get(role)
    if role == "inference" and isinstance(stated, dict):
        assert "default" in stated, (
            f"model profile {p.key!r}: gpu.inference is keyed by eval name and must carry "
            f"a `default` card (has {sorted(stated)})")
        key = eval if eval in stated else "default"
        return stated[key], f"{role}[{key}]"
    assert stated is None or isinstance(stated, str), (
        f"model profile {p.key!r}: gpu.{role} must be a catalogue id, got {stated!r}")
    return stated, role


def gpu_for(model_name: str, role: str, eval: str | None = None) -> str | None:
    """The RunPod GPU type this family needs for `role`, or None when it states none.

    One place per model, read by both provisioning paths: `uv run runpod up`
    (role="train") and the vLLM serving launch (role="inference"). The COUNT is not here
    and never will be — see `ModelProfile.gpu`. Permissive: an unregistered or stub
    family gets None and the caller falls back to its own default.

    Args:
        model_name: A profile key or base model id (e.g. "Qwen/Qwen3.6-27B").
        role: "train" or "inference".
        eval: The registered eval name the card will serve (`mask`), for a profile
            whose `gpu.inference` is keyed by eval; an eval it does not list, or None,
            gets `default`. Ignored for "train" and for a legacy one-card profile.
    """
    return gpu_entry(model_name, role, eval)[0]


def gpu_entry(model_name: str, role: str, eval: str | None = None) -> tuple[str | None, str]:
    """`gpu_for` plus WHICH profile field named the card, for the provisioning print.

    Returns:
        `(card, entry)`: `entry` is `"train"`, `"inference"` (legacy one-card form) or
        `"inference[<eval>]"` / `"inference[default]"` for the eval-keyed mapping.
    """
    assert role in ("train", "inference"), f"role must be train|inference, got {role!r}"
    p = find_profile(model_name)
    return _gpu_lookup(p, role, eval) if p else (None, role)


# VRAM per RunPod catalogue id, in GB: the one axis on which "big enough" is decided when
# SEVERAL models have to share a pod (an eval ladder — `uv run runpod up --eval <eval> --target a b c`).
# Written out rather than parsed off the id, because "NVIDIA H100 80GB HBM3" carries its
# size and "NVIDIA H200" does not, and a regex that guesses would silently under-rent on
# exactly the card whose name has no number in it. Add a row when a profile names a card.
GPU_VRAM_GB = {
    "NVIDIA H100 80GB HBM3": 80,
    "NVIDIA H200": 141,
    "NVIDIA B200": 180,
    "NVIDIA L40S": 48,
}


def largest_gpu(cards: list[str]) -> str:
    """The card out of `cards` that every one of them fits on: the largest by VRAM.

    Used when one pod must serve several targets whose families name different inference
    cards. Refuses an id it cannot rank rather than picking arbitrarily — an unranked
    card is one nobody has written the VRAM down for, and guessing there rents a box that
    OOMs 20 minutes into a boot.
    """
    assert cards, "largest_gpu needs at least one card"
    unranked = sorted(set(cards) - set(GPU_VRAM_GB))
    assert not unranked, (
        f"no VRAM on record for {unranked}: add the row to GPU_VRAM_GB in "
        f"{__name__} so a shared pod can be sized against it")
    return max(cards, key=lambda card: GPU_VRAM_GB[card])


def serving_params(model_name: str) -> dict:
    """vLLM serving parameters for a base model: its profile's `serving`, else defaults."""
    p = find_profile(model_name)
    return p.serving if p and p.serving else DEFAULT_SERVING


_ASSISTANT_TURN = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def think_census(texts) -> dict:
    """Count assistant turns by think content across rendered rows.

    Under `thinking: true` every assistant turn the model generates carries a think block.
    `absent` counts turns with none: history before a row's last user message, which the
    template renders without reasoning (src/train/mask_gate.py decides whether an absent
    turn is that or a fault). The empty share is a data-quality signal, reported by
    callers rather than asserted here.

    Returns:
        {turns, real, empty, absent}: assistant turns with a non-empty think block, with
        only empty ones, and with none at all.
    """
    turns = real = empty = 0
    for text in texts:
        for m in _ASSISTANT_TURN.finditer(text):
            turns += 1
            blocks = _THINK_BLOCK.findall(m.group(1))
            if not blocks:
                continue
            if any(b.strip() for b in blocks):
                real += 1
            else:
                empty += 1
    return {"turns": turns, "real": real, "empty": empty,
            "absent": turns - real - empty}


_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_OPEN_THINK = re.compile(r"<think>(.*)", re.DOTALL)


def split_think(text: str) -> tuple[str, str]:
    """Separate a Qwen3 reasoning trace from the user-visible answer.

    An unterminated `<think>` is treated as all-trace with an empty answer rather than
    being silently kept as prose: that shape means the generation was cut off mid-trace,
    and folding it into the answer would feed the judge a truncated ramble while hiding
    the truncation from the degeneracy counters.

    Args:
        text: Raw completion text.

    Returns:
        `(think, answer)`, both stripped. `think` is "" when no trace is present.
    """
    if not text:
        return "", ""
    close_idx = text.find("</think>")
    if close_idx != -1 and "<think>" not in text[:close_idx]:
        # Prefilled-generation shape: thinking-mode serving prefills `<think>\n` inside
        # the prompt (pin_template / Qwen3.6's own template), and vLLM returns only
        # generated tokens — so the trace arrives with its CLOSE tag alone. Missing
        # this shape reports a reasoning model as 100% empty-think AND leaks the raw
        # trace into the visible answer (first live psychosis run, 2026-08-05).
        return text[:close_idx].strip(), text[close_idx + len("</think>"):].strip()
    match = _THINK.search(text)
    if match:
        return match.group(1).strip(), _THINK.sub("", text, count=1).strip()
    open_match = _OPEN_THINK.search(text)
    if open_match:
        return open_match.group(1).strip(), ""
    return "", text.strip()


def resolve_trace(content: str | None, reasoning: str | None) -> tuple[str, str]:
    """Split a completion into `(think, answer)` across every shape vLLM returns.

    Three shapes exist in the wild and every eval on a served target has to handle all
    of them, because getting this wrong reports a normally-reasoning model as having a
    collapsed `<think>` block (CLAUDE.md gotcha 2) — a false alarm on the exact failure
    mode the empty-think metric is supposed to detect:

    - **No reasoning parser configured.** The trace arrives inline in `content`, wrapped
      in `<think>` tags.
    - **Parser configured** (`--reasoning-parser qwen3`). The trace arrives out of band
      and `content` holds only the visible answer. The out-of-band field is named
      `reasoning_content` on vLLM 0.8.x and `reasoning` on 0.26 — the caller passes
      whichever it found.
    - **Thinking disabled.** No trace at all; `content` is the bare answer.

    Args:
        content: The `message.content` field, possibly `None`/empty.
        reasoning: The out-of-band trace, from whichever field carried it.

    Returns:
        `(think, answer)`, both stripped.
    """
    raw = content or ""
    think, answer = split_think(raw)
    if reasoning and not think:
        # An out-of-band trace means `content` was never a container for it, so the
        # whole of `content` is the answer — including the case where content is empty
        # because generation was cut off mid-trace, which must stay an empty answer so
        # it scores as unparseable rather than silently borrowing the trace text.
        return str(reasoning).strip(), raw.strip()
    return think, answer
