"""Immutable manifest and completion verification for Stage 1B (3 small CNNs x 5 datasets)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = fixed.ROOT
PARAMETERS = ROOT / 'configs/experiments/cam_small_all5_v1.yaml'
RUN_ID = 'cam_small_all5_v1'


def roots():
    artifact = require_external_output(RESULTS_ROOT / 'bidir' / RUN_ID)
    report = require_report_output(REPORTS_ROOT / RUN_ID / 'manifest.json').parent
    return artifact, report


def load_parameters():
    doc = fixed.parameter_yaml(PARAMETERS)
    if (doc['epochs'] != 100 or doc['final_epoch_selection'] != 'fixed_terminal_epoch' or
            doc['main_ce_weight'] != 1.0 or doc['aux_ce_weight'] != 1.0 or
            doc['conditions'] != ['ce_matched', 'dual_flatten_ce', 'cam_ce']):
        raise ValueError('Unsupported Stage 1B budget, loss weights, or conditions')
    if set(doc['models']) != {'ifnet', 'eegnet', 'adfcnn'}:
        raise ValueError('Stage 1B must cover ifnet, eegnet, and adfcnn')
    for key, m in doc['models'].items():
        if (m['model_name'] != fixed.NAMES[key] or m['optimizer_type'] not in ('adam', 'adamw') or
                m['lr'] <= 0 or m['weight_decay'] < 0 or m['batch_size'] < 1 or
                m['lr_scheduler'] != 'epoch_cosine' or m['scheduler_update'] != 'epoch_end' or
                m['warmup_epochs'] != 0 or m['clip_grad_norm'] <= 0):
            raise ValueError(f'Invalid optimizer recipe for {key}')
    return doc


def code_files():
    files = {
        Path(__file__),
        ROOT / 'experiments/bidir/fixed_fewshot.py',
        ROOT / 'experiments/bidir/run_cam_small_all5.py',
        ROOT / 'collab/cam_small_all5.py',
        ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
        ROOT / 'experiments/finetune/labram_alexmi_broadband.py',
        ROOT / 'config.py',
    }
    for pattern in ('data/*.py', 'configs/models/ifnet.yaml', 'configs/models/eegnet.yaml',
                    'configs/models/adfcnn.yaml', 'configs/datasets/*.yaml'):
        files.update(ROOT.glob(pattern))
    files.add(ROOT / 'models/base.py')
    files.add(ROOT / 'models/__init__.py')
    for model in ('ifnet', 'eegnet', 'adfcnn'):
        files.update((ROOT / 'models' / model).rglob('*.py'))
    return {str(path.relative_to(ROOT)): fixed.sha(path) for path in sorted(files)}


def prepare():
    params, protocol = load_parameters(), fixed.load_protocol()
    frozen = dict(
        parameters=params,
        parameter_yaml_sha256=fixed.sha(PARAMETERS),
        protocol=protocol,
        protocol_yaml_sha256=fixed.sha(fixed.PROTOCOL),
        code_sha256=code_files(),
    )
    frozen_sha = fixed.digest(frozen)
    protocol_sha = fixed.digest(protocol)
    jobs = []
    # Interleave datasets & models so all 15 cells progress evenly.
    for subject in range(12):
        for seed in protocol['seeds']:
            for ds in params['datasets']:
                if subject >= int(ds['subjects']):
                    continue
                for model_key in ('adfcnn', 'ifnet', 'eegnet'):
                    entry = dict(
                        epochs=params['epochs'],
                        final_epoch_selection=params['final_epoch_selection'],
                        main_ce_weight=params['main_ce_weight'],
                        aux_ce_weight=params['aux_ce_weight'],
                        aux_head_lr_multiplier=params['aux_head_lr_multiplier'],
                        conditions=params['conditions'],
                        model=params['models'][model_key],
                    )
                    job = dict(
                        run_id=RUN_ID,
                        dataset=ds['name'],
                        model=model_key,
                        subject=subject,
                        seed=seed,
                        parameter_sha256=fixed.digest(entry),
                        protocol_sha256=protocol_sha,
                        frozen_sha256=frozen_sha,
                    )
                    job['id'] = fixed.digest(job)
                    jobs.append(job)
    if len(jobs) != 423 or len({j['id'] for j in jobs}) != 423:
        raise ValueError(f'Expected 423 unique Stage 1B jobs (3 models x 47 subjects x 3 seeds), got {len(jobs)}')
    manifest = dict(
        run_id=RUN_ID,
        frozen=frozen,
        jobs=jobs,
        total=len(jobs),
        total_trainings=len(jobs) * len(params['conditions']),
        metric_unit='percent',
        epochs=params['epochs'],
        automatic_selection=False,
    )
    artifact, report = roots()
    artifact.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    for destination in (artifact / 'manifest.json', report / 'manifest.json'):
        if destination.exists() and json.loads(destination.read_text()) != manifest:
            raise ValueError(f'Frozen Stage 1B manifest differs at {destination}')
        fixed.write_json(destination, manifest)
    return manifest


def folder(job, smoke=False):
    artifact, _ = roots()
    return artifact / ('smoke' if smoke else 'runs') / job['id']


def complete(job, smoke=False):
    out = folder(job, smoke)
    marker = out / 'completion.json'
    if not marker.exists():
        return False
    doc = json.loads((out / 'evaluation.json').read_text())
    expected = dict(
        job_id=job['id'],
        evaluation_sha256=fixed.sha(out / 'evaluation.json'),
        predictions_sha256={
            cond: fixed.sha(out / f'{cond}_predictions.npz')
            for cond in ('ce_matched', 'dual_flatten_ce', 'cam_ce')
        },
    )
    if json.loads(marker.read_text()) != expected or doc['job'] != job:
        raise ValueError('Completed Stage 1B identity or predictions changed')
    if doc['identity']['smoke'] != smoke or doc['identity']['epochs'] != (2 if smoke else 100):
        raise ValueError('Stage 1B smoke/formal protocol differs')
    return True
