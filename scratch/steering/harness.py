# ABOUTME: Pod-side steering harness for Qwen3.6-27B + one of our LoRA arms: render prompts exactly as vLLM serves
# ABOUTME: mode `think`, read residual-stream activations, and generate with a vector added at one block's output.
"""Plain PyTorch forward hooks on the Hugging Face model (transformers + peft), no steering library.

Runs ON THE POD, with the vLLM venv's interpreter plus a small overlay (peft, accelerate,
flash-linear-attention; see setup_pod.sh), so torch and transformers are the very builds vLLM serves on:

    PYTHONPATH=/workspace/steer_extra:/workspace/steering /workspace/vllmenv/bin/python ...

THE HOOK POINT (one convention, for reading AND for steering):
    "layer L" = the output of decoder block L of the language tower, L in 0..n_layers-1
              = `model.model.language_model.layers[L]`'s returned hidden state
              = `output_hidden_states[L + 1]` (index 0 is the embedding output).
    A steering vector at layer L is added to that tensor, so block L+1 (or the final norm, for the last
    block) reads h + strength * vector. Activations are captured AFTER the addition, at the same point, so
    an unsteered read returns the raw block output and a steered read returns exactly what downstream saw.
    The vector is added at every real token position: every prompt token (pad positions of a left-padded
    batch are skipped) and every generated token.

Interface (module-level functions act on the one loaded harness; `Harness` holds the state):
    load(arm)                      base at the pinned revision + the named adapter ("base" = none), bf16, eval
    render(messages, tools=None)   token ids, identical to vLLM's for mode `think` (checked: check1_parity.py)
    activations(batch_ids, layers) {layer: [float32 tensor [T_i, d_model] per row]} for every token position
    generate(batch_ids, steer=None | (layer, vector, strength) | [..], **sampling)
                                   [{reasoning, content, text, token_ids, finish_reason, n_tokens}]
    next_token_logprobs(batch_ids, top=5, steer=None)
"""
from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

BASE = "Qwen/Qwen3.6-27B"
# configs/models/qwen36.yaml `revision:` -- the one commit every run trains and serves on.
BASE_REVISION = "8f33b98937c6031bb49e713dee3e8e185aafd26f"
# arm -> (adapter repo, revision); "base" has no adapter.
ARMS: dict[str, tuple[str, str] | None] = {
    "base": None,
    "plain": ("dougalldeepmind/2026-10-05-qwen36-0-plain", "1565d4f3"),
    "da": ("dougalldeepmind/2026-10-05-qwen36-0-da-15", "ce773a6b"),
    "da_tools": ("dougalldeepmind/2026-10-11-qwen36-0-da-tools-15", "2b14c0d8"),
}
# What src/infra/endpoints/vllm.py::pin_prefix("think") prepends to the chat template at serve time.
# Copied (the pod holds no repo); prep_prompts.py asserts it still equals the repo's function.
PIN_PREFIX_THINK = "{%- set enable_thinking = true -%}\n{%- set preserve_thinking = false -%}\n"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


# --------------------------------------------------------------------------------------
# parsing: what vLLM's `--reasoning-parser qwen3` returns for a non-streaming completion
# --------------------------------------------------------------------------------------

def split_reasoning(text: str) -> tuple[str | None, str | None]:
    """(reasoning, content) from the generated text, as vLLM 0.26's Qwen3ReasoningParser.extract_reasoning.

    The think-mode generation prompt already ends in `<think>\\n`, so the model's output normally holds no
    opening tag; one is stripped if present. No `</think>` means the output was cut (or never closed) inside
    the think block: everything is reasoning and content is None. Empty content after the close is None.
    check1_parity.py compares this function with vLLM's own class on the pod.
    """
    start = text.partition(THINK_OPEN)
    body = start[2] if start[1] else start[0]
    if THINK_CLOSE not in body:
        return body, None
    reasoning, _, content = body.partition(THINK_CLOSE)
    return reasoning, (content or None)


_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(content: str | None) -> tuple[str | None, list[dict]]:
    """(content without tool-call blocks, OpenAI-shaped tool_calls) from Qwen3.6's XML tool syntax.

    A regex reading of `<tool_call><function=NAME><parameter=K>V</parameter>...`, NOT vLLM's `qwen3_xml`
    parser: argument values stay strings (vLLM coerces them against the tool schema). Enough to tell that a
    tool call was made and which; not verified against vLLM's parser.
    """
    if not content or "<tool_call>" not in content:
        return content, []
    calls = []
    for i, m in enumerate(_TOOL_CALL.finditer(content)):
        args = {k.strip(): v for k, v in _PARAM.findall(m.group(2))}
        calls.append({"id": f"call_{i}", "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args)}})
    rest = _TOOL_CALL.sub("", content).strip()
    return (rest or None), calls


def _normalise_messages(messages: list[dict]) -> list[dict]:
    """Messages as the chat template wants them: tool-call arguments as mappings, not JSON strings
    (vLLM parses them before rendering; the template iterates over `arguments`)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                fn = c.get("function", c)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                assert isinstance(fn.get("arguments"), dict), "tool-call arguments must be a mapping"
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


# --------------------------------------------------------------------------------------
# the harness
# --------------------------------------------------------------------------------------

class Harness:
    """Base model + any number of loaded LoRA arms (unmerged, switched by name), hooks and generation."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        import torch

        self.torch = torch
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.template = PIN_PREFIX_THINK + tokenizer.chat_template
        self.arm = "base"
        self.loaded_arms: set[str] = set()
        self.peft = None
        self.merged: str | None = None
        self.layers = self._find_layers(model)
        self.n_layers = len(self.layers)
        cfg = model.config
        self.d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))
        gen = model.generation_config
        eos = gen.eos_token_id if isinstance(gen.eos_token_id, (list, tuple)) else [gen.eos_token_id]
        self.eos_ids = sorted({int(e) for e in eos if e is not None} | {int(tokenizer.eos_token_id)})
        self.pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_ids[0])
        # vLLM (`--generation-config auto`) takes the sampling defaults a request leaves unset from the
        # model's generation_config.json; so does this harness.
        self.sampling_defaults = {
            "temperature": float(gen.temperature if gen.temperature is not None else 1.0),
            "top_p": float(gen.top_p if gen.top_p is not None else 1.0),
            "top_k": int(gen.top_k if gen.top_k is not None else 0),
            "repetition_penalty": float(gen.repetition_penalty if gen.repetition_penalty is not None else 1.0),
        }

    # ---- structure -------------------------------------------------------------------

    def _find_layers(self, model):
        import torch.nn as nn

        found = [(n, m) for n, m in model.named_modules()
                 if isinstance(m, nn.ModuleList) and n.endswith("language_model.layers")]
        assert len(found) == 1, f"expected one language_model.layers ModuleList, found {[n for n, _ in found]}"
        self.layers_path = found[0][0]
        return found[0][1]

    def _reset_position_state(self) -> None:
        """Clear `rope_deltas`, which transformers' own `generate` leaves on the model and which then changes
        how the NEXT cached forward computes positions (a full-length position row for a one-token input:
        "Sizes of tensors must match ... Expected size 613 but got size 1"). With it unset and no image
        tokens, positions are a plain arange continued through the cache, on every path of this harness."""
        for m in self.model.modules():
            if getattr(m, "rope_deltas", None) is not None:
                m.rope_deltas = None

    # ---- arms ------------------------------------------------------------------------

    def add_arm(self, arm: str, path: str | None = None, merge: bool = False) -> None:
        """Attach an adapter under the name `arm`. `path` overrides the ARMS repo. Unmerged by default
        (what vLLM serves, and switchable); `merge=True` folds it into the bf16 weights, which is faster per
        step and leaves this harness with that one arm only."""
        from huggingface_hub import snapshot_download
        from peft import PeftModel

        if arm == "base" or arm in self.loaded_arms:
            return
        assert self.merged is None, f"arm {self.merged!r} is merged into the weights; reload to use {arm!r}"
        if path is None:
            repo, rev = ARMS[arm]
            path = snapshot_download(repo, revision=rev)
        if merge:
            assert self.peft is None, "merge=True needs a bare base: load the merged arm first and alone"
            self.model = PeftModel.from_pretrained(self.model, path, adapter_name=arm).merge_and_unload()
            self.model.eval()
            self.merged = arm
            self.loaded_arms.add(arm)
            self.layers = self._find_layers(self.model)
            return
        if self.peft is None:
            self.peft = PeftModel.from_pretrained(self.model, path, adapter_name=arm)
            self.model = self.peft
        else:
            self.peft.load_adapter(path, adapter_name=arm)
        self.model.eval()
        self.loaded_arms.add(arm)
        self.layers = self._find_layers(self.model)   # same modules, re-resolved through the peft wrapper

    def set_arm(self, arm: str) -> None:
        """Make `arm` the active one ("base" = adapter layers disabled)."""
        if self.merged is not None:
            assert arm == self.merged, f"arm {self.merged!r} is merged into the weights; reload to use {arm!r}"
            self.arm = arm
            return
        if arm != "base":
            self.add_arm(arm)
        if self.peft is not None:
            if arm == "base":
                self.peft.base_model.disable_adapter_layers()
            else:
                self.peft.base_model.enable_adapter_layers()
                self.peft.set_adapter(arm)
                for p in self.peft.parameters():      # set_adapter re-enables grads on the active adapter
                    p.requires_grad_(False)
        self.arm = arm

    # ---- rendering -------------------------------------------------------------------

    def render_text(self, messages: list[dict], tools: list[dict] | None = None) -> str:
        return self.tok.apply_chat_template(
            _normalise_messages(messages), tools=tools or None, chat_template=self.template,
            add_generation_prompt=True, tokenize=False)

    def render(self, messages: list[dict], tools: list[dict] | None = None) -> list[int]:
        """Prompt token ids for mode `think`: the pinned template, generation prompt (`<think>\\n`) included,
        tool definitions rendered by the template's native block when `tools` is given."""
        return self.tok(self.render_text(messages, tools), add_special_tokens=False).input_ids

    # ---- hooks -----------------------------------------------------------------------

    def _norm_steer(self, steer):
        """None | (layer, vector, strength) | list of those -> {layer: delta tensor [d] in model dtype}."""
        torch = self.torch
        if steer is None:
            return {}
        if isinstance(steer, tuple) and len(steer) == 3 and not isinstance(steer[0], (tuple, list)):
            steer = [steer]
        out = {}
        dtype = next(self.model.parameters()).dtype
        for layer, vector, strength in steer:
            layer = int(layer)
            assert 0 <= layer < self.n_layers, f"layer {layer} outside 0..{self.n_layers - 1}"
            v = torch.as_tensor(vector, dtype=torch.float32).flatten()
            assert v.numel() == self.d_model, f"vector has {v.numel()} dims, d_model is {self.d_model}"
            delta = (float(strength) * v).to(self.device, dtype)
            out[layer] = out[layer] + delta if layer in out else delta
        return out

    @contextmanager
    def hooks(self, steer=None, capture_layers=(), state: dict | None = None):
        """Register forward hooks for one call. `state["mask"]` ([B, T] bool/int, optional) limits the
        addition to real tokens whenever the hidden state has the mask's length (the prompt pass of a
        padded batch); single-token decode steps are always added to. Captured tensors land in
        `state["captured"][layer]` (a list, one entry per forward call)."""
        deltas = self._norm_steer(steer)
        state = state if state is not None else {}
        state.setdefault("captured", {int(l): [] for l in capture_layers})
        handles = []

        def make(layer):
            delta = deltas.get(layer)
            cap = layer in state["captured"]

            def hook(_module, _args, output):
                hs = output[0] if isinstance(output, tuple) else output
                if delta is not None:
                    mask = state.get("mask")
                    if mask is not None and mask.shape[1] == hs.shape[1]:
                        hs = hs + delta * mask.unsqueeze(-1).to(hs.dtype)
                    else:
                        hs = hs + delta
                if cap:
                    state["captured"][layer].append(hs.detach())
                if delta is None:
                    return None
                return (hs, *output[1:]) if isinstance(output, tuple) else hs

            return hook

        try:
            for layer in sorted(set(deltas) | set(state["captured"])):
                handles.append(self.layers[layer].register_forward_hook(make(layer)))
            yield state
        finally:
            for h in handles:
                h.remove()

    # ---- batching --------------------------------------------------------------------

    def _pad(self, batch_ids: list[list[int]], side: str):
        torch = self.torch
        T = max(len(x) for x in batch_ids)
        ids = torch.full((len(batch_ids), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch_ids), T), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            if side == "left":
                ids[i, T - len(x):] = torch.tensor(x)
                mask[i, T - len(x):] = 1
            else:
                ids[i, :len(x)] = torch.tensor(x)
                mask[i, :len(x)] = 1
        return ids.to(self.device), mask.to(self.device)

    @staticmethod
    def _positions(mask):
        """Position ids [B, T] counted over REAL tokens only (pads sit at 0), so every row has the positions
        it would have alone -- and that vLLM gives it. Left unset, the model numbers a left-padded row from
        its first pad; RoPE makes that equivalent on paper, but in bf16 it moved first-token log-probs by up
        to 0.36 and flipped greedy tokens within 4 to 37 steps (check2_hooks.py, 2026-12-02)."""
        return (mask.long().cumsum(-1) - 1).clamp(min=0)

    # ---- reading ---------------------------------------------------------------------

    def activations(self, batch_ids: list[list[int]], layers, steer=None) -> dict[int, list]:
        """Residual-stream activations at the output of each requested block, every token position.

        Args:
            batch_ids: token-id lists (from `render`), any lengths; RIGHT-padded internally, which a causal
                model cannot see, so results do not depend on the batch.
            layers: block indices, 0..n_layers-1 (layer L = output of block L = hidden_states[L+1]).
            steer: optional steering spec, applied while reading (the read is taken after the addition).

        Returns:
            {layer: [tensor float32 [T_i, d_model] on CPU, one per row, pads removed]}.
        """
        torch = self.torch
        self._reset_position_state()
        ids, mask = self._pad(batch_ids, "right")
        with torch.inference_mode(), self.hooks(steer, layers, {"mask": mask}) as state:
            self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask), use_cache=False)
        out = {}
        for layer in state["captured"]:
            (hs,) = state["captured"][layer]
            out[layer] = [hs[i, :len(x)].float().cpu() for i, x in enumerate(batch_ids)]
        return out

    def next_token_logprobs(self, batch_ids: list[list[int]], top: int = 5, steer=None,
                            pad_side: str = "left") -> list[dict]:
        """Log-probabilities of the first generated token for each prompt (no sampling parameters applied).

        Returns one dict per row: {"top": [(token_id, logprob), ...] best first, "logprobs": float32 tensor
        [vocab] on CPU}. `pad_side="left"` is the layout generation uses.
        """
        torch = self.torch
        self._reset_position_state()
        ids, mask = self._pad(batch_ids, pad_side)
        with torch.inference_mode(), self.hooks(steer, (), {"mask": mask}):
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask),
                                use_cache=False, **({"logits_to_keep": 1} if pad_side == "left" else {})).logits
        rows = []
        for i, x in enumerate(batch_ids):
            pos = -1 if pad_side == "left" else len(x) - 1
            lp = torch.log_softmax(logits[i, pos].float(), dim=-1).cpu()
            vals, idx = lp.topk(top)
            rows.append({"top": [(int(t), float(v)) for t, v in zip(idx, vals)], "logprobs": lp})
        return rows

    # ---- generating ------------------------------------------------------------------

    def generate(self, batch_ids: list[list[int]], steer=None, *, max_new_tokens: int = 16384,
                 temperature: float | None = None, top_p: float | None = None, top_k: int | None = None,
                 repetition_penalty: float | None = None, seed: int | None = None,
                 min_new_tokens: int = 0, compact: bool = True, stats: dict | None = None) -> list[dict]:
        """Batched thinking-mode generation, optionally steered.

        Args:
            batch_ids: prompt token ids (from `render`); LEFT-padded internally.
            steer: None, (layer, vector, strength), or a list of such triples. `strength * vector` is added
                to block `layer`'s output at every prompt token and every generated token.
            max_new_tokens: cap on generated tokens per row (vLLM's `max_tokens`).
            temperature/top_p/top_k/repetition_penalty: unset ones default to the model's
                generation_config.json, which is also what vLLM does. temperature 0 = greedy.
            seed: seeds this call's sampler (a torch.Generator on the device).
            min_new_tokens: suppress EOS for this many steps (throughput measurement only).
            compact: drop finished rows from the cache (Cache.reorder_cache with the live rows) so the batch
                shrinks as rows end; False keeps them decoding and discards what they emit.
            stats: if given, filled with timing and token counts.

        Returns:
            One dict per row, in order: `reasoning` and `content` split as vLLM's qwen3 reasoning parser
            does, `tool_calls` (regex-parsed, see parse_tool_calls), `text` (decoded with
            skip_special_tokens, like vLLM), `token_ids`, `n_tokens`, `finish_reason` (stop | length).
        """
        torch = self.torch
        d = self.sampling_defaults
        temperature = d["temperature"] if temperature is None else float(temperature)
        top_p = d["top_p"] if top_p is None else float(top_p)
        top_k = d["top_k"] if top_k is None else int(top_k)
        rep = d["repetition_penalty"] if repetition_penalty is None else float(repetition_penalty)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        self._reset_position_state()
        B = len(batch_ids)
        ids, mask = self._pad(batch_ids, "left")
        eos = torch.tensor(self.eos_ids, device=self.device)
        out_tokens: list[list[int]] = [[] for _ in range(B)]
        finish = ["length"] * B
        alive = torch.arange(B, device=self.device)        # original row index of each live batch row
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)   # per live batch row
        seen = None
        if rep != 1.0:
            seen = torch.zeros((B, self.model.get_output_embeddings().weight.shape[0]),
                               dtype=torch.bool, device=self.device)
            seen.scatter_(1, ids, mask.bool())
        trace = []
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        state = {"mask": mask}
        with torch.inference_mode(), self.hooks(steer, (), state):
            # logits_to_keep=1: the head on the last position only (all positions is B x T x 248k logits)
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask), use_cache=True,
                             logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[:, -1]
            t_prefill = time.time() - t0
            state["mask"] = None                           # decode steps: every position is a real token
            for step in range(max_new_tokens):
                logits = logits.float()
                if seen is not None:
                    pen = torch.where(logits > 0, logits / rep, logits * rep)
                    logits = torch.where(seen, pen, logits)
                if step < min_new_tokens:
                    logits[:, eos] = -float("inf")
                if temperature <= 0:
                    nxt = logits.argmax(-1)
                else:
                    logits = logits / temperature
                    if top_k and top_k > 0:
                        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
                        logits = logits.masked_fill(logits < kth, -float("inf"))
                    probs = torch.softmax(logits, dim=-1)
                    if top_p < 1.0:
                        sp, si = probs.sort(dim=-1, descending=True)
                        drop = (sp.cumsum(-1) - sp) >= top_p
                        sp = sp.masked_fill(drop, 0.0)
                        probs = torch.zeros_like(probs).scatter_(1, si, sp)
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                is_eos = torch.isin(nxt, eos)
                nxt_cpu, eos_cpu, fin_cpu, alive_cpu = nxt.tolist(), is_eos.tolist(), finished.tolist(), alive.tolist()
                for j, row in enumerate(alive_cpu):
                    if fin_cpu[j]:
                        continue                           # an uncompacted finished row: its samples are dropped
                    if eos_cpu[j]:
                        finish[row] = "stop"
                    else:
                        out_tokens[row].append(nxt_cpu[j])
                finished = finished | is_eos
                if step % 256 == 0:
                    trace.append((step, round(time.time() - t0, 3), int((~finished).sum())))
                if bool(finished.all()) or step + 1 == max_new_tokens:
                    break
                if seen is not None:
                    seen.scatter_(1, nxt[:, None], True)
                if compact and bool(finished.any()):
                    keep = (~finished).nonzero().squeeze(1)
                    # reorder_cache, not batch_select_indices: the linear-attention cache layers of this model
                    # implement only the former (an index_select on dim 0, which a subset of rows is fine for)
                    past.reorder_cache(keep)
                    alive, nxt, mask = alive[keep], nxt[keep], mask[keep]
                    finished = finished[keep]
                    if seen is not None:
                        seen = seen[keep]
                mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=self.device)], 1)
                out = self.model(input_ids=nxt[:, None], attention_mask=mask, past_key_values=past, use_cache=True,
                                 position_ids=mask.sum(1, keepdim=True) - 1)
                past = out.past_key_values
                logits = out.logits[:, -1]
        elapsed = time.time() - t0
        results = []
        for row in range(B):
            text = self.tok.decode(out_tokens[row], skip_special_tokens=True)
            reasoning, content = split_reasoning(text)
            content, calls = parse_tool_calls(content)
            results.append({"reasoning": reasoning, "content": content, "tool_calls": calls, "text": text,
                            "token_ids": out_tokens[row], "n_tokens": len(out_tokens[row]),
                            "prompt_tokens": len(batch_ids[row]), "finish_reason": finish[row]})
        if stats is not None:
            n = sum(r["n_tokens"] for r in results)
            stats.update({"batch": B, "generated_tokens": n, "seconds": elapsed, "prefill_seconds": t_prefill,
                          "trace_step_seconds_live": trace,
                          "tokens_per_second": n / max(elapsed, 1e-9),
                          "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30})
        return results


# --------------------------------------------------------------------------------------
# module-level interface
# --------------------------------------------------------------------------------------

_H: Harness | None = None


def load(arm: str = "da", *, device: str = "cuda", more_arms: tuple[str, ...] = (), merge: bool = False) -> Harness:
    """Load the base at the pinned revision in bf16, eval mode, attach `arm` (and `more_arms`, switchable
    with `set_arm` without reloading the 54 GB base), and make `arm` active. "base" attaches nothing.
    A second call reuses the loaded base and only switches (or attaches) the arm. `merge=True` folds the one
    arm into the weights (faster decode steps; no other arm can then be used in this process)."""
    global _H
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if _H is None:
        tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
        model = AutoModelForImageTextToText.from_pretrained(
            BASE, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": device})
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _H = Harness(model, tok, device)
    assert not (merge and more_arms), "a merged arm is the only arm"
    for a in (arm, *more_arms):
        _H.add_arm(a, merge=merge)
    _H.set_arm(arm)
    return _H


def harness() -> Harness:
    assert _H is not None, "call load(arm) first"
    return _H


def set_arm(arm: str) -> None:
    harness().set_arm(arm)


def render(messages, tools=None) -> list[int]:
    return harness().render(messages, tools)


def activations(batch_of_token_ids, layers, steer=None):
    return harness().activations(batch_of_token_ids, layers, steer)


def generate(batch, steer=None, **sampling):
    return harness().generate(batch, steer, **sampling)


def next_token_logprobs(batch, top=5, steer=None):
    return harness().next_token_logprobs(batch, top, steer)


def load_vector(path: str):
    """A steering vector from disk: a .pt tensor / {"vector": tensor}, a .npy array, or a JSON list."""
    import torch

    p = Path(path)
    if p.suffix == ".json":
        return torch.tensor(json.loads(p.read_text()), dtype=torch.float32)
    if p.suffix == ".npy":
        import numpy as np

        return torch.from_numpy(np.load(p)).float()
    obj = torch.load(p, map_location="cpu")
    return (obj["vector"] if isinstance(obj, dict) else obj).float()
