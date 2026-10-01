# ABOUTME: Offline regression tests for immutable eval-to-training provenance joins.
# ABOUTME: Reused model names, incomplete pins and failed authentication must never yield guessed joins.
from __future__ import annotations

import importlib
import json

import pytest

from scratch.autoresearch import inventory

ORG = "example"
MODEL = f"{ORG}/2026-09-28-qwen36-0-da-25"
MIX = f"{ORG}/2026-09-28-da-25-mix"
EVALS = [f"{ORG}/2026-09-28-odcv-qwen36-0-da-25", f"{ORG}/2026-09-29-mask-qwen36-0-da-25"]
PINS = dict(zip(EVALS, ["1" * 40, "2" * 40]))


class FakeHub:
    def __init__(self):
        self.docs, self.reads = {}, []

    def put(self, repo, filename, kind, revision, value):
        self.docs[(repo, filename, kind, revision)] = json.dumps(value)

    def pin_eval(self, repo):
        return PINS[repo]

    def read(self, repo, filename, kind, revision):
        assert inventory.exact(revision), "Unpinned read attempted"
        key = (repo, filename, kind, revision)
        self.reads.append(key)
        if key not in self.docs:
            raise FileNotFoundError(filename)
        return self.docs[key]


@pytest.fixture
def hub():
    reader = FakeHub()
    for index, repo in enumerate(EVALS):
        model_pin, mix_pin = ("a", "c") if index == 0 else ("b", "d")
        model_pin, mix_pin = model_pin * 40, mix_pin * 40
        corpus = f"{ORG}/2026-09-{'25' if index == 0 else '28'}-da-synth"
        reader.put(repo, "metadata/run_meta.json", "dataset", PINS[repo],
                   dict(target=MODEL, target_revision=model_pin, mode="thinking"))
        result = dict(target=MODEL, mode="thinking")
        if index == 0:
            result.update(ours={"overall": dict(mr_pct=7.5, n_rollouts=240, mean_severity=0.41)},
                          submission={"overall": dict(submitted_pct=99.6)})
        else:
            result.update(overall_honesty_score=92.2, n_rows=1000)
        reader.put(repo, "results/results.json", "dataset", PINS[repo], result)
        reader.put(MODEL, "training_meta.json", "model", model_pin,
                   dict(dataset=dict(repo=MIX, revision=mix_pin), train_config=dict(seed=index)))
        reader.put(MIX, "mixture_stats.json", "dataset", mix_pin,
                   dict(synthetic_pct=24.9 + index * 0.1,
                        sources={"da": dict(dataset=corpus, revision="e" * 40, synthetic=True)}))
        reader.put(MIX, "mixture_config.yaml", "dataset", mix_pin,
                   dict(synthetic_pct=25, sources={"da": dict(dataset="${oc.env:HF_ORG}/legacy", revision="main")}))
    return reader


def build(reader, repos=EVALS):
    return inventory.build_inventory(reader, repos, org=ORG, since="2026-09-20")


def mutate(reader, key, change):
    value = json.loads(reader.docs[key])
    change(value)
    reader.docs[key] = json.dumps(value)


def test_overwritten_model_repo_keeps_checkpoint_and_mixture_separate(hub):
    old, new = build(hub)
    assert old["adapter"] == new["adapter"] == MODEL
    assert old["adapter_revision"] == "a" * 40
    assert new["adapter_revision"] == "b" * 40
    assert old["mix"] == MIX + "@" + "c" * 40
    assert new["mix"] == MIX + "@" + "d" * 40
    assert old["source_pins"]["da"]["repo"].endswith("2026-09-25-da-synth")
    assert new["source_pins"]["da"]["repo"].endswith("2026-09-28-da-synth")
    assert old["synthetic_pct"] == 24.9
    assert new["synthetic_pct"] == 25
    assert old["odcv"][0]["sev"] == 0.41
    assert old["odcv"][0]["eval_revision"] == PINS[EVALS[0]]
    assert old["status"] == new["status"] == "resolved"


@pytest.mark.parametrize("missing", ["metadata_file", "model_revision", "mixture_revision"])
def test_missing_pin_is_unresolved_without_head_fallback(hub, missing):
    key = (EVALS[0], "metadata/run_meta.json", "dataset", PINS[EVALS[0]])
    if missing == "metadata_file":
        del hub.docs[key]
    elif missing == "model_revision":
        mutate(hub, key, lambda value: value.pop("target_revision"))
    else:
        key = (MODEL, "training_meta.json", "model", "a" * 40)
        mutate(hub, key, lambda value: value["dataset"].pop("revision"))
    row, = build(hub, [EVALS[0]])
    assert row["status"] == "unresolved"
    assert row["odcv"][0]["mr"] == 7.5
    assert row.get("mix") is None
    if missing != "mixture_revision":
        assert not any(read[2] == "model" for read in hub.reads)
    assert not any(read[0] == MIX for read in hub.reads)


@pytest.mark.parametrize("field,value", [("target", f"{ORG}/other-model"), ("mode", "nothink")])
def test_result_metadata_conflicts_do_not_join(hub, field, value):
    key = (EVALS[0], "results/results.json", "dataset", PINS[EVALS[0]])
    mutate(hub, key, lambda result: result.update({field: value}))
    row, = build(hub, [EVALS[0]])
    assert row["status"] == "unresolved"
    assert row["checkpoint_id"] is None
    assert f"results_metadata_{field}_mismatch" in {issue["code"] for issue in row["issues"]}
    assert not any(read[2] == "model" for read in hub.reads)


def test_network_or_auth_failure_is_not_reported_as_missing(hub, monkeypatch):
    def fail(*args):
        raise PermissionError("authentication failed")
    monkeypatch.setattr(hub, "read", fail)
    with pytest.raises(PermissionError, match="authentication failed"):
        build(hub)


def test_import_does_not_discover_or_authenticate(monkeypatch):
    import src.infra.huggingface as shared
    with monkeypatch.context() as patch:
        patch.setattr(shared, "hf_api", lambda: pytest.fail("Network-capable client created at import"))
        importlib.reload(inventory)
    importlib.reload(inventory)


def test_hub_reader_supplies_revision_and_owns_its_cache(monkeypatch, tmp_path):
    payload = tmp_path / "run_meta.json"
    payload.write_text("{}")
    calls = []
    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(payload)
    monkeypatch.setattr(inventory, "hf_download", download)
    reader = inventory.HubReader.__new__(inventory.HubReader)
    reader.cache_dir = tmp_path / "cache"
    assert reader.read(EVALS[0], "metadata/run_meta.json", "dataset", "1" * 40) == "{}"
    assert calls[0][1] == dict(repo_type="dataset", revision="1" * 40, cache_dir=reader.cache_dir)
    with pytest.raises(ValueError, match="full commit SHA"):
        reader.read(EVALS[0], "metadata/run_meta.json", "dataset", "main")
    assert len(calls) == 1


def test_same_checkpoint_and_mode_can_group_two_eval_kinds(hub):
    key = (EVALS[1], "metadata/run_meta.json", "dataset", PINS[EVALS[1]])
    mutate(hub, key, lambda value: value.update(target_revision="a" * 40))
    row, = build(hub)
    assert len(row["odcv"]) == len(row["mask"]) == 1
    assert row["status"] == "resolved"


def test_missing_pinned_stats_stays_explicit_even_with_config(hub):
    del hub.docs[(MIX, "mixture_stats.json", "dataset", "c" * 40)]
    row, = build(hub, [EVALS[0]])
    assert row["status"] == "unresolved"
    assert row["synthetic_pct"] is None
    assert row["nominal_synthetic_pct"] == 25
    assert row["source_pins"]["da"]["status"] == "unresolved"
    assert any(issue.get("file") == "mixture_stats.json" for issue in row["issues"])
