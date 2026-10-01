# ABOUTME: Offline checks for the research curator's publication boundary and text allowlist.
# ABOUTME: Fake Hub operations verify staging cannot publish and manifests match exactly.
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scratch.autoresearch import publish_research as pub


def test_copy_rejects_credentials_operational_state_and_escape(tmp_path, monkeypatch):
    root = tmp_path / 'worktree'
    root.mkdir()
    monkeypatch.setattr(pub, 'ROOT', root)
    stage = root / 'stage'
    secret = b'sensitive-placeholder-value'
    (root / 'evidence.json').write_bytes(secret)
    with pytest.raises(ValueError, match='Credential detected'):
        pub.copy_file(Path('evidence.json'), stage, [secret])
    (root / 'budget.json').write_text('{}')
    with pytest.raises(ValueError, match='Private operational'):
        pub.copy_file(Path('budget.json'), stage, [])
    external = tmp_path / 'external.json'
    external.write_text('{}')
    (root / 'escaped.json').symlink_to(external)
    with pytest.raises(ValueError, match='escapes'):
        pub.copy_file(Path('escaped.json'), stage, [])
    (root / '2026-10-01_science.png').write_text('a figure')
    with pytest.raises(ValueError, match='Non-evidence'):
        pub.copy_file(Path('2026-10-01_science.png'), stage, [])


def test_staging_no_network_manifest_and_budget_projection(tmp_path, monkeypatch):
    source = tmp_path / 'evidence.json'
    source.write_text('{"scientific": true}')
    monkeypatch.setattr(pub, 'ROOT', tmp_path)
    monkeypatch.setattr(pub, 'select_files', lambda *args: ([source], ['optional.json']))
    monkeypatch.setattr(pub, 'credentials', lambda: [])
    monkeypatch.setattr(pub, 'label_provenance', lambda stage: {'verified': True})
    monkeypatch.setattr(pub, 'git', lambda *args: b'diff --git a/science b/science\n')
    monkeypatch.setattr(pub, 'git_sha', lambda: 'a' * 40)
    monkeypatch.setattr(pub, 'origin_url', lambda: 'https://example.org/source')
    monkeypatch.setattr(pub, 'hf_org', lambda: 'example-org')
    monkeypatch.setattr(pub, 'BudgetGuard', lambda *args: SimpleNamespace(status=lambda: {
        'api_usd': 12, 'gpu_usd': 2, 'outstanding_usd': 20, 'rows_attempted': 444,
        'big_runs': 0, 'observed_at': 123, 'pods': {'do-not-publish': 'private'},
        'runpod_balance': 99, 'account_pods': ['private']}))
    monkeypatch.setattr(pub, 'hf_api', lambda: pytest.fail('Staging contacted Hub'))
    monkeypatch.setattr(pub, 'push_run_dir', lambda *args, **kwargs: pytest.fail('Staging published'))
    # write_run_meta imports git internally; mock it rather than touching a real repository.
    monkeypatch.setattr(pub, 'write_run_meta', lambda out, cfg, extra:
                        pub.dump(out / 'run_meta.json', {'config': cfg, **extra}))
    args = SimpleNamespace(artifact_date='2026-10-01', system_build='system', analysis_dir=None)
    stage, repo, fields, front = pub.stage_evidence(args)
    assert repo == 'example-org/2026-10-01-da-autoresearch-evidence'
    manifest = pub.read(stage / 'file_manifest.json')['files']
    assert {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()} == {
        'file_manifest.json', *(entry['path'] for entry in manifest)}
    for entry in manifest:
        blob = (stage / entry['path']).read_bytes()
        assert len(blob) == entry['bytes']
        assert hashlib.sha256(blob).hexdigest() == entry['sha256']
    budget = pub.read(stage / 'budget_summary.json')
    assert set(budget) == {'api_usd', 'gpu_usd', 'outstanding_usd', 'rows_attempted',
                           'big_runs', 'timestamp_utc', 'account_observation_timestamp'}
    assert 'private' not in (stage / 'budget_summary.json').read_text()
    assert (stage / 'README.md').read_text() == pub.card_markdown(fields, front)


def test_only_explicit_push_publishes(tmp_path, monkeypatch):
    stage = tmp_path / 'stage'
    stage.mkdir()
    (stage / 'file_manifest.json').write_text('{}')
    monkeypatch.setattr(pub, 'stage_evidence', lambda args: (stage, 'org/repo', {}, {}))
    calls = []
    monkeypatch.setattr(pub, 'push_run_dir', lambda *args, **kw: calls.append(kw) or 'https://example.org/repo')
    monkeypatch.setattr(pub, 'hf_api', lambda: SimpleNamespace(repo_info=lambda *args, **kw:
                                                             SimpleNamespace(sha='a' * 40)))
    for argv in [[], ['--stage']]:
        assert pub.main(argv)['pushed'] is False
    assert calls == []
    assert pub.main(['--push'])['pushed'] is True
    assert calls == [{'front_matter': {}, 'atomic_commit': True}]
    assert pub.read(tmp_path / 'stage_publication.json')['revision'] == 'a' * 40


def test_strict_label_hash_mismatch_fails_before_publish(tmp_path):
    base = tmp_path / 'snapshot'
    configs = base / 'scratch/autoresearch'
    configs.mkdir(parents=True)
    (configs / 'research.yaml').write_text('label_prompt: strict\njudge_model: fake/model\njudge_temperature: 0\njudge_max_tokens: 1\n')
    data = base / pub.CAMPAIGN
    data.mkdir(parents=True)
    rows = [{'source_row_sha256': str(i), 'prompt_hash': 'old-rubric'} for i in range(646)]
    for filename in ['source_flat.jsonl', 'narrow_labels_v2.jsonl']:
        (data / filename).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='strict-v2 rubric'):
        pub.label_provenance(tmp_path)
