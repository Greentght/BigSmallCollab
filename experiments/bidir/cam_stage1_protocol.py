"""Immutable manifest, parameter validation, and completion checks for Stage 1 CAM mechanism study."""
from __future__ import annotations

import json
from pathlib import Path

import config
from collab.cam_mechanism import VALID_CONDITIONS
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = fixed.ROOT
PARAMETERS = ROOT / 'configs/experiments/cam_mechanism_stage1_v1.yaml'
RUN_ID = 'cam_mechanism_stage1_v1'


def roots():
    artifact = require_external_output(RESULTS_ROOT / 'bidir' / RUN_ID)
    report = require_report_output(REPORTS_ROOT / RUN_ID / 'manifest.json').parent
    return artifact, report


def load_parameters():
    doc = fixed.parameter_yaml(PARAMETERS)
    if (doc['epochs'] != 100 or doc['final_epoch_selection'] != 'fixed_terminal_epoch' or
            doc['main_ce_weight'] != 1.0 or doc['aux_ce_weight'] != 1.0):
        raise ValueError('Unsupported Stage 1 CAM budget or loss weights')
    for model_key, m in doc['models'].items():
        if (m['model_name'] != fixed.NAMES[model_key] or m['optimizer_type'] not in ('adam', 'adamw') or
                m['lr'] <= 0 or m['weight_decay'] < 0 or m['batch_size'] < 1 or
                m['lr_scheduler'] != 'epoch_cosine' or m['scheduler_update'] != 'epoch_end' or
                m['warmup_epochs'] != 0 or m['clip_grad_norm'] <= 0):
            raise ValueError(f'Invalid Stage 1 model optimizer recipe: {model_key}')
    for group in doc['groups']:
        if group['model'] not in doc['models']:
            raise ValueError(f'Unknown model in group: {group}')
        for cond in group['conditions']:
            if cond not in VALID_CONDITIONS:
                raise ValueError(f'Unsupported Stage 1 condition: {cond}')
    return doc


def code_files():
    files = {
        Path(__file__),
        ROOT / 'experiments/bidir/fixed_fewshot.py',
        ROOT / 'experiments/bidir/run_cam_stage1.py',
        ROOT / 'collab/cam_mechanism.py',
        ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
        ROOT / 'experiments/distill/run_fewshot_structure_kd.py',
        ROOT / 'experiments/finetune/run_neurogpt_loso.py',
        ROOT / 'experiments/finetune/labram_alexmi_broadband.py',
        ROOT / 'configs/experiments/loso/neurogpt.yaml',
        ROOT / 'config.py',
    }
    for pattern in ('data/*.py', 'configs/models/*.yaml', 'configs/datasets/*.yaml'):
        files.update(ROOT.glob(pattern))
    files.add(ROOT / 'models/base.py')
    files.add(ROOT / 'models/__init__.py')
    for model in ('cbramod', 'mirepnet', 'neurogpt', 'ifnet', 'eegnet'):
        files.update((ROOT / 'models' / model).rglob('*.py'))
    return {str(path.relative_to(ROOT)): fixed.sha(path) for path in sorted(files)}


def prepare():
    params, protocol = load_parameters(), fixed.load_protocol()
    weights = {}
    for model in ('cbramod', 'mirepnet', 'neurogpt'):
        path = Path(config.weight_path(model))
        stat = path.stat()
        weights[model] = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                              sha256=fixed.sha(path))
    frozen = dict(
        parameters=params,
        parameter_yaml_sha256=fixed.sha(PARAMETERS),
        protocol=protocol,
        protocol_yaml_sha256=fixed.sha(fixed.PROTOCOL),
        code_sha256=code_files(),
        weights=weights,
    )
    frozen_sha = fixed.digest(frozen)
    protocol_sha = fixed.digest(protocol)
    jobs = []
    # Interleave groups so all hypotheses progress in parallel across GPUs.
    for subject in range(12):
        for seed in protocol['seeds']:
            for group in params['groups']:
                if subject >= int(group['subjects']):
                    continue
                model_recipe = params['models'][group['model']]
                for condition in group['conditions']:
                    entry = dict(
                        epochs=params['epochs'],
                        final_epoch_selection=params['final_epoch_selection'],
                        main_ce_weight=params['main_ce_weight'],
                        aux_ce_weight=params['aux_ce_weight'] if condition != 'ce_matched' else 0.0,
                        aux_head_lr_multiplier=params['aux_head_lr_multiplier'],
                        condition=condition,
                        model=model_recipe,
                    )
                    job = dict(
                        run_id=RUN_ID,
                        group=group['name'],
                        hypothesis=group['hypothesis'],
                        dataset=group['dataset'],
                        model=group['model'],
                        condition=condition,
                        subject=subject,
                        seed=seed,
                        parameter_sha256=fixed.digest(entry),
                        protocol_sha256=protocol_sha,
                        frozen_sha256=frozen_sha,
                    )
                    job['id'] = fixed.digest(job)
                    jobs.append(job)
    if len(jobs) != len({j['id'] for j in jobs}):
        raise ValueError('Duplicate Stage 1 job IDs detected')
    manifest = dict(
        run_id=RUN_ID,
        frozen=frozen,
        jobs=jobs,
        total=len(jobs),
        metric_unit='percent',
        epochs=params['epochs'],
        automatic_selection=False,
    )
    artifact, report = roots()
    artifact.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    for destination in (artifact / 'manifest.json', report / 'manifest.json'):
        if destination.exists() and json.loads(destination.read_text()) != manifest:
            raise ValueError(f'Frozen Stage 1 manifest differs at {destination}; preserve original identity')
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
        predictions_sha256=fixed.sha(out / 'predictions.npz'),
    )
    if json.loads(marker.read_text()) != expected or doc['job'] != job:
        raise ValueError('Completed Stage 1 identity or predictions changed')
    if doc['identity']['smoke'] != smoke or doc['identity']['epochs'] != (2 if smoke else 100):
        raise ValueError('Stage 1 smoke/formal protocol differs')
    return True
