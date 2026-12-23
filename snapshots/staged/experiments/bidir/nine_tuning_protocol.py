"""Bounded DML-DS tuning on nine prespecified few-shot pair/task settings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from experiments.storage import require_external_output, require_report_output

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_nine_tuning_v1.yaml'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    tmp.replace(path)


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    if cfg['epochs'] != 100 or cfg['seeds'] != [666, 667, 668] or len(cfg['cases']) != 9:
        raise ValueError('Unexpected nine-setting experiment scope')
    if sum(c['subjects'] for c in cfg['cases']) != 83:
        raise ValueError('Expected 83 subject/settings and 249 subject/seed units')
    return cfg


def roots(cfg):
    return (require_external_output(cfg['output_root']),
            require_report_output(ROOT / cfg['report_root'] / 'manifest.json').parent)


def fingerprint():
    paths = {CONFIG, ROOT / 'config.py', ROOT / 'models/base.py',
             ROOT / 'collab/dcm.py', ROOT / 'collab/dml_ds_heads.py',
             ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
             ROOT / 'experiments/finetune/run_neurogpt_loso.py',
             ROOT / 'experiments/finetune/labram_alexmi_broadband.py',
             ROOT / 'experiments/distill/run_fewshot_structure_kd.py',
             ROOT / 'configs/experiments/loso/neurogpt.yaml'}
    for pattern in ('experiments/bidir/*nine*.py', 'data/*.py', 'configs/models/*.yaml',
                    'configs/datasets/*.yaml'):
        paths.update(ROOT.glob(pattern))
    for model in ('cbramod', 'mirepnet', 'neurogpt', 'ifnet', 'adfcnn'):
        paths.update((ROOT / 'models' / model).rglob('*.py'))
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
    return digest(files), files


def job(cfg, frozen_hash, case, subject, seed, profile, phase='search', selection_hash=None):
    if phase not in ('search', 'final'):
        raise ValueError('Invalid evaluation phase')
    spec = dict(experiment=cfg['experiment_id'], frozen_hash=frozen_hash,
                pair=case['pair'], dataset=case['dataset'], subject=subject, seed=seed,
                profile=profile, alpha=cfg['profiles'][profile]['alpha'],
                weight=cfg['profiles'][profile]['lambda'], temperature=cfg['temperature'],
                epochs=100, phase=phase, selection_hash=selection_hash)
    spec['id'] = digest(spec)
    return spec


def folder(root, spec):
    return Path(root) / spec['phase'] / spec['id']


def complete(root, spec):
    out = folder(root, spec)
    marker = out / 'completion.json'
    if not marker.exists():
        return False
    record = json.loads(marker.read_text())
    if record != {'job_id': spec['id'], 'evaluation_sha256': sha(out / 'evaluation.json'),
                  'predictions_sha256': sha(out / 'predictions.npz')}:
        raise ValueError('Invalid retained completion identity')
    result = json.loads((out / 'evaluation.json').read_text())
    expected = 'validation' if spec['phase'] == 'search' else 'test'
    if result['job'] != spec or result['evaluation_scope'] != expected or result['epochs'] != 100:
        raise ValueError('Invalid retained experiment protocol')
    return True


def choose(cfg, scores):
    candidates = [p for p, v in cfg['profiles'].items() if v['selectable']]
    if set(scores) != set(candidates):
        raise ValueError('Selection needs all complete validation candidates')
    # Stable configuration order; BASE wins exact ties. No outer test scores.
    return max(candidates, key=lambda p: scores[p])
