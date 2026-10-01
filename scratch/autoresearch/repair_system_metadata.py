# ABOUTME: Repair the inherited reasoning-trace metadata of the two published system-ablation mixes.
# ABOUTME: Run: uv run python scratch/autoresearch/repair_system_metadata.py; conversations remain byte-identical.
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import CommitOperationAdd, hf_hub_download
from omegaconf import OmegaConf

from scratch.autoresearch.build_system_ablation import write_mixture_metadata
from src.infra.huggingface import hf_api, hf_token
from src.model_profile import model_profile
from src.train.launch import check_trace_family


def main():
    root = Path('output/2026-10-01_autoresearch/system_ablation')
    original = json.loads((root / '20261001_034518/artifacts.json').read_text())
    rebuilt = json.loads((root / '20261001_040225/artifacts.json').read_text())
    cfg = OmegaConf.load('scratch/autoresearch/system_ablation.yaml')
    command = 'uv run python scratch/autoresearch/repair_system_metadata.py'
    api = hf_api()
    repaired = {}
    for arm in ('context', 'neutral'):
        previous, artifact = original[arm]['mixture'], rebuilt[arm]['mixture']
        out = Path(artifact['out'])
        assert previous['data_sha256'] == artifact['data_sha256']
        assert api.dataset_info(previous['repo']).sha == previous['revision'], 'Unexpected remote changes'
        stats = json.loads((out / 'mixture_stats.json').read_text())
        check_trace_family(stats, model_profile('qwen36'))
        mapping = json.loads((out / 'paired_selection.json').read_text())
        write_mixture_metadata(artifact, original[arm]['corpus'], cfg, stats, mapping, command)
        correction = {
            'previous_revision': previous['revision'], 'mixture_sha256_unchanged': artifact['data_sha256'],
            'reason': 'Original reasoning_traces metadata omitted model/family required by the trainer.',
            'change': 'Preserve the exact inherited trace-generation record and record the new inheritance separately.',
            'training_on_previous_revision': 'No optimizer steps; first preflight failed and the other launch was stopped.',
        }
        (out / 'metadata_repair.json').write_text(json.dumps(correction, indent=2) + '\n')
        shutil.copy2(__file__, out / Path(__file__).name)
        changed = ['README.md', 'mixture_stats.json', 'mixture_config.yaml', 'run_meta.json',
                   'build_system_ablation.py', 'metadata_repair.json', Path(__file__).name]
        receipt = api.create_commit(repo_id=artifact['repo'], repo_type='dataset',
            parent_commit=previous['revision'], commit_message='Restore inherited trace-family metadata; training rows unchanged',
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(out / name)) for name in changed])
        revision = receipt.oid
        for name in ['mixture.jsonl', *changed]:
            fetched = Path(hf_hub_download(artifact['repo'], name, repo_type='dataset', revision=revision,
                            cache_dir=root / 'metadata_repair_cache', token=hf_token()))
            assert hashlib.sha256(fetched.read_bytes()).digest() == hashlib.sha256((out / name).read_bytes()).digest()
        repaired[arm] = {**artifact, 'revision': revision, 'previous_revision': previous['revision']}
        (root / '20261001_040225/metadata_repair_published.json').write_text(json.dumps(repaired, indent=2) + '\n')
        print(json.dumps({'arm': arm, 'repo': artifact['repo'], 'revision': revision,
                          'mixture_sha256_unchanged': artifact['data_sha256']}), flush=True)


if __name__ == '__main__':
    main()
