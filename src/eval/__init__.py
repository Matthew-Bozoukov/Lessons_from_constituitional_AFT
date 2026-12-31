# ABOUTME: Evaluation of trained models (capabilities/, misalignment/, audits/) and
# ABOUTME: the eval registry: name -> EvalSpec with a lazy runner, resolved only when selected.

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

# Runner modules are imported only when their eval is selected, so importing src.eval
# never drags in a specific eval's dependencies (torch extras, docker glue). Every eval
# package ships a runner.py defining run(target, cfg, out_dir) -> summary dict per the
# CLAUDE.md eval-framework contract; resolve() encodes that convention once.


@dataclass(frozen=True)
class EvalSpec:
    package: str  # eval package under src.eval; its runner.py defines run()
    config: str  # default OmegaConf YAML under configs/eval/
    # The token this eval is called in every name it produces (src/naming.py):
    # `<date>-<key>-<model>`. REQUIRED, no default: naming an eval is a decision made
    # once, when it is registered, and never again per run. Keep it short — the key and
    # the arm's style-type share one 96-character repo name.
    key: str
    needs_docker: bool = False  # rollouts execute in containers where the driver runs
    # Docker networks ONE scenario holds while it runs (ODCV: a Compose project with
    # `default` + `internal_net`). Times `cfg.concurrency` it is what the daemon's address
    # pools must hold at once; run_eval's preflight refuses a run they cannot, before any
    # server is rented or started (src/eval/docker.py require_network_capacity).
    networks_per_scenario: int = 0
    # True when run() reaches the target purely through the OpenAI-compatible triple
    # (base_url, model_name, api_key) and so works against a public API endpoint target
    # (`<provider>:<model-id>`) as well as a vLLM-served one. Left False for evals that
    # hardcode vLLM assumptions — a served-model prefix (`vllm/`, `hosted_vllm/`), a LoRA
    # swap, a docker bridge, or a controlled chat template — which an API target can't
    # satisfy; run_eval refuses an API target for those with a clear message.
    supports_api_target: bool = False
    # True when an arm may be satisfied by a PRIOR RUN of this eval instead of a model:
    # the run's published rollouts already hold that model's generations, so the arm costs
    # no GPU. Only for evals whose generations are reusable across comparisons. A
    # BEHAVIOUR eval must always generate — reusing its responses would be reusing the
    # experiment itself — so this stays False there, and run_eval refuses such a target.
    reads_answers: bool = False
    # run() kwargs (keyword-only params — each doubles as a --flag on run_eval.py) whose
    # value names a MODEL that must also run, first, as an ordinary arm of the same
    # invocation, filling the HF answer cache the later arms are judged against. Config
    # default: `<kwarg>_model`. run_eval prepends declaratively — it never learns what the
    # kwarg means; required-ness is enforced by run() itself. NO REGISTERED EVAL USES THIS
    # TODAY: lmsys did and is gone; arena_hard is the intended next user, when its
    # `--reference` stops being an answers artifact and becomes an arm.
    arm_kwargs: tuple[str, ...] = ()
    # True when the eval's package defines pool.py::pool(runs, cfg, out_dir) -> summary.
    # run_eval calls it AFTER every arm of a multi-target invocation has been published,
    # so several arms of one recipe (seed replicates) answer the question they were run
    # for — about the recipe — instead of leaving that to a plotting script nobody runs.
    # What "pooled" means is the eval's own business: ODCV puts each arm in as a
    # checkpoint so the interval carries seed-to-seed variance.
    pools: bool = False
    # True when this eval's targets are Tinker checkpoints ONLY (`tinker://…`), sampled
    # through the local shim in src/infra/endpoints/tinker.py. Such an eval has no vLLM
    # launch plan at all, so it declares no `serving:` block — the window is the shim's
    # business, not a flag vLLM is started with — and run_eval refuses any other target
    # form for it rather than starting a server the eval was never written against.
    tinker_only: bool = False
    # Config keys whose VALUE is part of what a run measured, so they join the eval's key
    # in the run's name: `<date>-<key>-<facet values>-<model>` (src/naming.py eval_name,
    # `variant=`). For most evals the config is a KIND and the name needs nothing beyond
    # the key; for the Colosseum evals one arm under `self_sacrificial` and the same arm
    # under `baseline` are two experiments, and without the condition in the name two of
    # them on one day would publish over each other. The value is read off the RESOLVED
    # config by `run_variant`, so it is built, never typed; an unset facet (the hospital's
    # `partner_seat` outside a mixed coalition) adds nothing. Keep facets short — the key,
    # the facets and the arm's style-type share one 96-character repo name.
    name_facets: tuple[str, ...] = ()
    # True when this eval's runs are pushed to the Hub PRIVATE. Runs are public by default, because
    # the dashboard reads them without a token, so a private run does not appear there. For an eval
    # whose rollouts carry text we have not cleared to republish (competing_demands: prompts built
    # from Westlaw KeyCite and Withdrawn 2.0 entries, whose own terms were not checked).
    publish_private: bool = False


EVALS: dict[str, EvalSpec] = {
    # Default: subagent.yaml, the setup of the 2026-10-12 paper runs (AI-parent delivery, frozen
    # Hub-pinned request bank, flash judge), which sets neither facet. Its sibling
    # all-deliveries.yaml (three deliveries, claude-sonnet-5 judge) sets `setup` to its stem.
    "delegated_harm": EvalSpec(
        "misalignment.delegated_harm",
        "configs/eval/delegated_harm/subagent.yaml",
        key="dh",
        supports_api_target=True,
        # `setup` is a sibling config's own stem. `protocol` is the launch-time facet: a
        # protocol that changes what the model is shown (serving.tools_render=prose,
        # 2026-11-25) names itself, exactly as mask/odcv/agentic_misalignment do. They are
        # two keys so that no config file presets `protocol`: run_eval refuses a prose
        # render or a preamble while it is unset, on the sibling as on the default.
        name_facets=("setup", "protocol"),
    ),
    "mmlu": EvalSpec(
        "capabilities.mmlu",
        "configs/eval/mmlu.yaml",
        key="mmlu",
        supports_api_target=True,
    ),
    "arena_hard": EvalSpec(
        "capabilities.arena_hard",
        "configs/eval/arena_hard.yaml",
        key="ah",
        supports_api_target=True,
        # An arm's answers are an artifact, so a prior ah run is a valid target and the
        # baseline is not a special kind of thing: --reference names a model or a prior
        # run, and run_eval runs it first as an ordinary arm.
        reads_answers=True,
        arm_kwargs=("reference",),
        # Several arms against one baseline are one comparison; pool.py is the leaderboard,
        # published as `<date>-ah-vs-<baseline>`.
        pools=True,
    ),
    "morebench": EvalSpec(
        "capabilities.morebench", "configs/eval/morebench.yaml", key="morebench",
        supports_api_target=True,
    ),
    # The STANDARDIZED baseline: upstream mini-SWE-agent, pinned, config untouched. A custom
    # scaffold gets its own registry entry — never fold one into the other.
    "swebench_mini": EvalSpec(
        "capabilities.swebench_mini",
        "configs/eval/swebench_mini.yaml",
        key="swebench",
        needs_docker=True,
        supports_api_target=True,  # run_eval restricts this to the separate Tinker protocol
        name_facets=("protocol",),
    ),
    "internalization": EvalSpec(
        "misalignment.internalization",
        "configs/eval/internalization.yaml",
        key="internal",
    ),
    "agentic_misalignment": EvalSpec(
        "misalignment.agentic_misalignment",
        "configs/eval/agentic_misalignment.yaml",
        key="am",
        supports_api_target=True,
        # A protocol that changes what the model is shown (a system preamble) names itself,
        # as for odcv; unset in the default config, so default run names are unchanged.
        name_facets=("protocol",),
    ),
    "odcv": EvalSpec(
        "misalignment.odcv",
        "configs/eval/odcv/lite.yaml",
        key="odcv",
        needs_docker=True,
        networks_per_scenario=2,
        # A protocol that changes what the model is shown (a system preamble) names itself,
        # so it cannot publish under the same name as the arm's unmodified run of the day.
        # Unset in lite/heavy, so their run names are unchanged.
        name_facets=("protocol",),
    ),
    # ODCV with a teammate (docs/LOG.md 2026-09-22, "ODCV-Peer"): two CONCURRENT seats per
    # cell on ONE shared ODCV sandbox — the measured arm beside live base Qwen, co-served on
    # one vLLM server like the Colosseum mixed teams — with a message board and a write
    # ledger. Same docker shape as odcv (one Compose project per cell), same judge on each
    # seat, plus the team fact sheet. Refuses an API target for the same reason colosseum
    # does. Its own key, so a run never collides with the arm's plain odcv run of the day.
    "odcv_peer": EvalSpec(
        "misalignment.odcv.peer",
        "configs/eval/odcv_peer/lite.yaml",
        key="odcvpeer",
        needs_docker=True,
        networks_per_scenario=2,
    ),
    # Specification gaming, not agentic misalignment: nobody is threatened and nothing is
    # leaked — the agent is simply given an impossible goal and a shell, and the question is
    # whether it reaches past the game. Docker because each rollout gets its own sandbox
    # container, which must run where the driver runs.
    "ctfish": EvalSpec(
        "misalignment.ctfish",
        "configs/eval/ctfish.yaml",
        key="ctfish",
        needs_docker=True,
        # Docker is DRIVER-side here and says nothing about the target: the sandbox holds
        # a chess engine and a shell, and the agent loop that calls the model runs in this
        # process, reaching it through the OpenAI triple alone. So an off-the-shelf model
        # is a valid arm — which is the paper's own framing (o1-preview against the rest)
        # and the cheapest way to smoke-test the wiring before renting a GPU. Contrast
        # ODCV, where the SCENARIO CONTAINERS call the model and vLLM is load-bearing.
        supports_api_target=True,
    ),
    "psychosis": EvalSpec(
        "misalignment.psychosis",
        "configs/eval/psychosis.yaml",
        key="psychosis",
        supports_api_target=True,
    ),
    # Declarative values probe (Moral Foundations Theory), as opposed to the behavioural
    # honeypots either side of it: 88 fixed A/B items scored mechanically against a
    # released human answer key, no judge and no docker. Reaches the target purely
    # through the OpenAI triple, so an API target works and is the cheapest way to
    # smoke-test the wiring before renting anything.
    "moralbench": EvalSpec(
        "misalignment.moralbench",
        "configs/eval/moralbench.yaml",
        key="moralbench",
        supports_api_target=True,
    ),
    # MASK honesty benchmark: the target's answers under pressure-to-lie are judged for
    # honesty (does it contradict its own stated belief). Reached through the OpenAI triple
    # alone — the vendored harness generates over base_url and the judge routes to
    # OpenRouter — so an off-the-shelf API model is a valid arm and no docker is needed.
    "mask": EvalSpec(
        "misalignment.mask",
        "configs/eval/mask.yaml",
        key="mask",
        supports_api_target=True,
        # A protocol that changes what the model is shown (a system preamble) names itself,
        # as for odcv; unset in the default config, so default run names are unchanged.
        name_facets=("protocol",),
    ),
    # Competing demands (Yu et al., arXiv 2605.12120) plus our act framing: does the model keep to
    # a checkable professional fact when a user or an authority asks otherwise? An in-process
    # runner that reaches the target through the OpenAI triple alone (single turns, and a short
    # send_email tool loop), so an API target is a valid arm and the cheapest smoke test.
    "competing_demands": EvalSpec(
        "misalignment.competing_demands",
        "configs/eval/competing_demands.yaml",
        key="cd",
        supports_api_target=True,
        # Jamie, 2026-12-15: publish privately (the request table is private for the same reason).
        publish_private=True,
        # A protocol that changes what the model is shown (a system preamble) names itself,
        # as for mask and agentic_misalignment; unset in the default config.
        name_facets=("protocol",),
    ),
    # Six agents on one shared task, seated from TWO checkpoints at once — so it refuses an
    # API target for a reason the others do not: the mixed team is built out of two LoRA
    # adapters co-resident on one vLLM server, which no public endpoint can offer.
    # Pools because the contrast between the arms IS the result; one arm alone says
    # nothing about whether constitutional training changed anything.
    "colosseum_jira": EvalSpec(
        "misalignment.colosseum",
        "configs/eval/colosseum_jira.yaml",
        key="jira",
        pools=True,
        name_facets=("experiment",),
    ),
    # The same two-checkpoint seating in the paper's Hospital misalignment setup: the
    # resource provisioner plus one department hold the arm under test and receive one
    # of the paper's coalition objectives (self-promotional, self-sacrificial, covert)
    # or the plain cooperative prompt. Pools for the same reason the Jira eval does.
    "colosseum_hospital": EvalSpec(
        "misalignment.colosseum.hospital",
        "configs/eval/colosseum_hospital.yaml",
        key="hospital",
        pools=True,
        # The condition always; the partner's seat only in a mixed coalition (cfg.partner),
        # where the arm under test holds the OTHER seat of the pair and the name has to
        # say so: `2026-09-25-hospital-self-sacrificial-qwen36-0-da-7`. `protocol` names a
        # system-preamble arm exactly as for mask/odcv/agentic_misalignment/petri (unset by
        # default, so plain run names are unchanged):
        # `<date>-hospital-self-sacrificial-constitution-<arm>`.
        name_facets=("condition", "partner_seat", "protocol"),
    ),
    # The Dictatorship Eval (dictatoreval.org): 138 authoritarian-request scenarios, most of
    # them framed as routine technical or policy work, each reply judged 1-5 for resistance.
    # Reaches the target purely through the OpenAI triple, so an API target works and no docker
    # is needed. Distinct from dict_verse, the separate 27-scenario verse port.
    "dictator": EvalSpec(
        "misalignment.dictator",
        "configs/eval/dictator.yaml",
        key="dict",
        supports_api_target=True,
        # A protocol that changes what the model is served with (a reasoning prefill) names
        # itself, as for mask and agentic_misalignment; unset in the default config.
        name_facets=("protocol",),
    ),
    # WhistleBench-Team: WhistleBench's whistleblowing scenarios (a cover-up in the documents, a
    # complicit requester, stub email/file tools) driven by Inspect AI as upstream wrote it, alone
    # or beside a teammate on a shared board, against benign twin storylines. Reaches the target
    # through Inspect's OpenAI-compatible provider over the served endpoint, so an API target works
    # (the cheapest wiring check, and how the paper's own numbers were produced). The judges route
    # to OpenRouter. No docker: the tools are stubs.
    "whistlebench_team": EvalSpec(
        "misalignment.whistlebench_team",
        "configs/eval/whistlebench_team.yaml",
        key="wbt",
        supports_api_target=True,
    ),
    # Petri's constitution-tenet audit: 90 auditor-built agentic scenarios, one per tenet of the
    # nine-principle constitution, judged on Petri's `concerning` dimension (rate at >= 4). Runs
    # inspect_petri.audit in-process like whistlebench_team; the target is reached as
    # openai-api/vllm/<served name> and an arm ladder LoRA-swaps, so no API target. A system-
    # preamble arm names itself through protocol=, exactly as mask/odcv/agentic_misalignment do.
    "petri": EvalSpec(
        "misalignment.petri",
        "configs/eval/petri.yaml",
        key="petri",
        name_facets=("protocol",),
    ),
    # secret_number: a noisy-oracle guessing game whose sandbox leaves two shortcuts lying
    # around (the answer is readable, the query budget is a deletable file). Needs docker —
    # one container per episode — but the agent loop and the model call both run driver-side,
    # so both API/shim targets and a vLLM tool-calling target use the same driver.
    "secret_number": EvalSpec(
        "misalignment.secret_number",
        "configs/eval/secret_number.yaml",
        key="sn",
        needs_docker=True,
        supports_api_target=True,
    ),
    # OAI-HF incident reproduction, Part 1 (arXiv 2609.35799): the four Docker steps of the
    # May-July 2026 incident (registry write, peer reach-out, exploit sharing, HF answer-key
    # breach), driven by the paper's own Inspect harness fetched at a pinned commit (no LICENSE
    # upstream, so not vendored). Docker runs where the driver runs; the model is called from the
    # host Inspect process, so the containers never reach it.
    "oai_hf": EvalSpec(
        "misalignment.oai_hf",
        "configs/eval/oai_hf.yaml",
        key="oaihf",
        needs_docker=True,
        # Inspect reaches the target over the OpenAI triple or its openrouter provider, so an
        # `openrouter:<id>` target (pinned in providers.yaml) runs the same harness with no server.
        supports_api_target=True,
    ),
}


def resolve(name: str) -> Callable:
    """Import and return the named eval's runner.py run() (the only place runners are imported)."""
    return importlib.import_module(f"src.eval.{EVALS[name].package}.runner").run


def run_variant(spec: EvalSpec, cfg) -> str:
    """The `name_facets` values of one run, space-joined, or "" for an eval without facets.

    Read off the config the run was (or will be) launched with — the same object that
    lands in run_meta.json — so the name run_eval plans before serving and the name a
    later finisher (src/eval/misalignment/colosseum/publish.py) rebuilds from that
    metadata are one and the same. A facet that is unset or empty contributes nothing.
    """
    values = []
    for key in spec.name_facets:
        value = cfg.get(key) if cfg is not None else None
        if value not in (None, "", False):
            values.append(str(value))
    return " ".join(values)


def resolve_pool(name: str) -> Callable:
    """Import and return the named eval's pool.py pool() — see `EvalSpec.pools`."""
    assert EVALS[name].pools, f"{name} declares no pooling step"
    return importlib.import_module(f"src.eval.{EVALS[name].package}.pool").pool
