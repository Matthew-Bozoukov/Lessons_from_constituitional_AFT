# ABOUTME: Verify training-record identity checks and atomic preservation without SSH or GPUs.
# ABOUTME: Fixture losses exercise exact capture, wrong-run rejection and overwrite protection.
import copy
import json

import pytest

from scratch.autoresearch.capture_training_records import save_record, validate_record


def fixture():
    expected = {'git_sha': 'a' * 40, 'base_model_revision': 'b' * 40,
                'dataset': {'repo': 'org/data', 'revision': 'c' * 40}, 'seed': 1,
                'adapter_repo': 'org/2026-10-01-qwen36-1-da-otherai-neutral-15'}
    meta = {k: v for k, v in expected.items() if k in ['git_sha', 'base_model_revision', 'dataset']}
    meta.update(config={'seed': 1, 'hf_repo': expected['adapter_repo'].split('/')[1]},
                log_history=[{'step': 5, 'loss': 0.7}, {'step': 50, 'train_loss': 0.5}], n_examples=9050)
    return expected, meta


def test_exact_bytes_preserved_atomically(tmp_path):
    expected, meta = fixture()
    data = json.dumps(meta, indent=4).encode()
    summary = save_record(data, expected, tmp_path)
    assert summary['loss_rows'] == 1
    assert (tmp_path / 'run_meta.json').read_bytes() == data
    assert json.loads((tmp_path / 'capture_meta.json').read_text())['training_or_pod_modified'] is False
    save_record(data, expected, tmp_path)
    with pytest.raises(ValueError, match='refusing overwrite'):
        save_record(json.dumps(meta).encode(), expected, tmp_path)


@pytest.mark.parametrize('field', ['git_sha', 'base_model_revision', 'dataset', 'seed', 'hf_repo', 'log_history'])
def test_wrong_identity_or_incomplete_history_is_rejected(field):
    expected, original = fixture()
    meta = copy.deepcopy(original)
    if field in ['seed', 'hf_repo']:
        meta['config'][field] = 0 if field == 'seed' else 'wrong'
    elif field == 'dataset':
        meta['dataset']['revision'] = 'd' * 40
    elif field == 'log_history':
        meta['log_history'] = [{'step': 1, 'loss': 1}]
    else:
        meta[field] = 'd' * 40
    with pytest.raises(ValueError):
        validate_record(json.dumps(meta).encode(), expected)
