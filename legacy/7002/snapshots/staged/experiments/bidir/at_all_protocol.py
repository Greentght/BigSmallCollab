"""Frozen scope, baseline provenance and retained-result readers for AT expansion."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from experiments.bidir.budget100 import ROOT, digest, epoch_count, runtime_fingerprint, sha, write_json
from experiments.storage import require_external_output, require_report_output

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_at_all_100_v1.yaml'


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    if cfg['epochs'] != 100 or cfg['seeds'] != [666, 667, 668] or cfg['at_weight'] != 1:
        raise ValueError('Unexpected AT expansion protocol')
    return cfg


def roots(cfg):
    return require_external_output(cfg['output_root']), require_report_output(ROOT / cfg['report_root'] / 'manifest.json').parent


def fingerprint():
    _, files = runtime_fingerprint()
    for path in ('collab/attention_transfer_all.py', 'experiments/bidir/at_all_protocol.py',
                 'experiments/bidir/run_at_all_fewshot.py', str(CONFIG.relative_to(ROOT))):
        files[path] = sha(ROOT / path)
    return digest(files), files


def prediction_file(result):
    return Path(result).parent / 'predictions.npz'


def complete(job):
    if job.get('reuse_result'):
        path = Path(job['reuse_result'])
        if sha(path) != job['reuse_sha256'] or sha(prediction_file(path)) != job['reuse_predictions_sha256']:
            raise ValueError('Reused AT result changed')
    else:
        folder = Path(job['output']); marker = folder / 'at_completion.json'
        if not marker.exists(): return False
        record = json.loads(marker.read_text()); path = folder / 'evaluation.json'
        if (record['job_id'] != job['id'] or record['evaluation_sha256'] != sha(path) or
                record['predictions_sha256'] != sha(prediction_file(path))):
            raise ValueError('Invalid AT completion record')
    doc = json.loads(path.read_text())
    if epoch_count(doc) != 100 or doc['identity'].get('smoke'): raise ValueError('Only formal 100-epoch AT results are complete')
    return True


def result_path(job):
    return Path(job['reuse_result']) if job.get('reuse_result') else Path(job['output']) / 'evaluation.json'


def actual_training(job, cfg):
    base = yaml.safe_load((ROOT / cfg['base_config']).read_text())
    big, small = job['pair'].split('_')
    if big == 'mirepnet':
        source = yaml.safe_load((ROOT / cfg['mirepnet_config']).read_text())
        return dict(source['teacher_training']), dict(source['student_training'][small]), source['batch_size'], source
    return dict(base['teacher_training'][big]), dict(base['student_training'][small]), base['teacher_training'][big]['batch_size'], base
