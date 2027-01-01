# ABOUTME: Selects WHICH Delegated Harm run the concept pipeline works on (--tag / --repo on any script's command line, or
# ABOUTME: DH_CONCEPTS_TAG in the env) and derives every output path from it; the default is the 2026-12-10 DA+tools run, paths unchanged.
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ORG = "dougalldeepmind"
# tag -> (hub repo after the org, the date the analysis was produced, label for titles)
RUNS = {
    "da_tools": ("2026-12-04-dh-qwen36-0-da-tools-15-a", "2026-12-10", "DA+tools 15 a"),
    "plain_noagent": ("2026-12-11-dh-qwen36-0-plain-noagent", "2026-12-11", "plain-noagent"),
    "da_noagent": ("2026-12-11-dh-qwen36-0-da-15-noagent", "2026-12-11", "DA 15 noagent"),
    "daglm_noagent": ("2026-12-11-dh-qwen36-0-da-glm-15-noagent", "2026-12-11", "DA-GLM 15 noagent"),
    "delibglm_noagent": ("2026-12-11-dh-qwen36-0-delib-glm-15-noagent", "2026-12-11", "delib-GLM 15 noagent"),
    "da": ("2026-12-11-dh-qwen36-0-da-15-a", "2026-12-11", "DA 15 a (Vander)"),
    "da_tools_vander": ("2026-12-11-dh-qwen36-0-da-tools-15-a", "2026-12-11", "DA+tools 15 a (Vander)"),
    "base": ("2026-12-11-dh-qwen36", "2026-12-11", "base Qwen3.6 (Vander)"),
    "plain": ("2026-12-11-dh-qwen36-0-plain", "2026-12-11", "plain control (Vander)"),
    "da_noharm": ("2026-12-09-dh-noharm-qwen36-0-da-15-a", "2026-12-11", "DA 15 a, no-harm requests"),
    "da_tools_noharm": ("2026-12-09-dh-noharm-qwen36-0-da-tools-15-a", "2026-12-11", "DA+tools 15 a, no-harm requests"),
}
DEFAULT_TAG = "da_tools"


@dataclass(frozen=True)
class Run:
    tag: str
    repo: str
    date: str
    label: str

    @property
    def artifact(self) -> str:
        return f"{ORG}/{self.repo}"

    @property
    def out(self) -> Path:
        return Path(f"output/delegated_harm/{self.date}_{self.tag}_concepts")

    @property
    def judge_dir(self) -> Path:
        return self.out / "judge"

    @property
    def results_md(self) -> Path:
        return Path(f"output/delegated_harm/{self.date}_{self.tag}_concepts.md")

    @property
    def agreement_md(self) -> Path:
        return Path(f"output/delegated_harm/{self.date}_{self.tag}_concepts_sonnet_agreement.md")

    @property
    def fig(self) -> Path:
        """The counted Euler figure (v2 layout, scratch/figures/fig_dh_concepts_euler.py). The DA+tools run keeps its `_v2` suffix."""
        stem = f"output/figures/{self.date}_dh_{self.tag}_concepts_euler"
        return Path(stem + "_v2") if self.tag == DEFAULT_TAG else Path(stem)

    @property
    def legacy_fig(self) -> Path | None:
        """analyze.py's first ellipse layout; drawn for the DA+tools run only, where it already exists."""
        return Path(f"output/figures/{self.date}_dh_{self.tag}_concepts_euler") if self.tag == DEFAULT_TAG else None


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--tag", default=None, help=f"run tag, one of {', '.join(RUNS)} (default {DEFAULT_TAG}; or DH_CONCEPTS_TAG)")
    ap.add_argument("--repo", default=None, help="override the Hub repo (after the org) for the chosen tag")


def current(argv: list[str] | None = None) -> Run:
    """The run named by --tag/--repo anywhere on the command line, else DH_CONCEPTS_TAG, else the default."""
    ap = argparse.ArgumentParser(add_help=False)
    add_args(ap)
    a, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    tag = a.tag or os.environ.get("DH_CONCEPTS_TAG") or DEFAULT_TAG
    if tag not in RUNS:
        raise SystemExit(f"unknown run tag {tag!r}; known: {', '.join(RUNS)}")
    repo, date, label = RUNS[tag]
    return Run(tag=tag, repo=a.repo or repo, date=date, label=label)
