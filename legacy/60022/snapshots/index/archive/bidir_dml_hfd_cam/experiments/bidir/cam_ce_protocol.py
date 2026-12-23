"""Parameter-only CAM recipes, immutable run plans, and retained CE references."""
from __future__ import annotations

import json
from pathlib import Path

import config
from experiments.bidir import fixed_fewshot as fixed
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = fixed.ROOT
PARAMETERS = ROOT / 'configs/methods/cam_ce.yaml'
CE_PARAMETERS = ROOT / 'configs/experiments/fewshot_ce_fixed.yaml'
CE_REGISTRY = REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'
RUN_ID = 'cam_ce_fixed_fewshot_100_v1'
CASES = [('cbramod_ifnet', 'BNCI2014001', 9), ('neurogpt_ifnet', 'BNCI2014004', 9),
         ('neurogpt_ifnet', 'AlexMI', 8), ('mirepnet_ifnet', 'BNCI2014004', 9),
         ('cbramod_eegnet', 'BNCI2014004', 9)]


def roots():
    artifact = require_external_output(RESULTS_ROOT / 'bidir' / RUN_ID)
    report = require_report_output(REPORTS_ROOT / RUN_ID / 'manifest.json').parent
    return artifact, report


def label(pair):
    return '-'.join(fixed.NAMES[name] for name in pair.split('_'))


def load_parameters():
    doc = fixed.parameter_yaml(PARAMETERS)
    expected = {(dataset, label(pair)) for pair, dataset, _ in CASES}
    if {(d, p) for d, pairs in doc.items() for p in pairs} != expected:
        raise ValueError('CAM-CE parameters must cover the five authorized pair/dataset settings')
    for dataset, pairs in doc.items():
        for pair, p in pairs.items():
            if (p['epochs'] != 100 or p['final_epoch_selection'] != 'fixed_terminal_epoch' or
                    p['main_ce_weight'] != 1. or p['cam']['head'] != 'pointwise_conv1d_then_global_time_mean' or
                    p['cam']['feature_level'] != 'native_terminal' or p['cam']['warmup_epochs'] != 0):
                raise ValueError('Unsupported CAM-CE architecture, budget, or selection rule')
            for role, name in zip(('teacher', 'student'), pair.split('-')):
                t = p[role]
                if (t['model_name'] != name or t['optimizer_type'] not in ('adam', 'adamw') or
                        t['lr'] <= 0 or t['weight_decay'] < 0 or t['batch_size'] < 1 or
                        t['lr_scheduler'] != 'epoch_cosine' or t['scheduler_update'] != 'epoch_end' or
                        t['warmup_epochs'] != 0 or t['clip_grad_norm'] <= 0):
                    raise ValueError(f'Invalid CAM optimizer settings: {dataset}/{pair}/{role}')
    return doc


def code_files():
    files = {Path(__file__), ROOT / 'experiments/bidir/fixed_fewshot.py',
             ROOT / 'experiments/bidir/run_cam_ce.py', ROOT / 'collab/temporal_cam.py',
             ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
             ROOT / 'experiments/distill/run_fewshot_structure_kd.py',
             ROOT / 'experiments/finetune/run_neurogpt_loso.py',
             ROOT / 'experiments/finetune/labram_alexmi_broadband.py',
             ROOT / 'configs/experiments/loso/neurogpt.yaml', ROOT / 'config.py'}
    for pattern in ('data/*.py', 'configs/models/*.yaml', 'configs/datasets/*.yaml'):
        files.update(ROOT.glob(pattern))
    files.add(ROOT / 'models/base.py')
    files.add(ROOT / 'models/__init__.py')
    for model in ('cbramod', 'mirepnet', 'neurogpt', 'ifnet', 'eegnet'):
        files.update((ROOT / 'models' / model).rglob('*.py'))
    return {str(path.relative_to(ROOT)): fixed.sha(path) for path in sorted(files)}


def reference_key(dataset, model, subject, seed):
    return f'{dataset}:{model}:{subject}:{seed}'


def prepare():
    params, protocol = load_parameters(), fixed.load_protocol()
    ce_params = fixed.parameter_yaml(CE_PARAMETERS)
    registry = json.loads(CE_REGISTRY.read_text())
    if fixed.digest(ce_params) != registry['parameter_sha256']:
        raise ValueError('CE parameters do not match the retained reference registry')
    lookup = {(r['dataset'], r['model'], r['subject'], r['seed']): r for r in registry['records']}
    references = {}
    for pair, dataset, subjects in CASES:
        for subject in range(subjects):
            for seed in protocol['seeds']:
                for model in pair.split('_'):
                    key = reference_key(dataset, model, subject, seed)
                    if key in references: continue
                    ref = lookup[dataset, model, subject, seed]
                    source = Path(ref['path'])
                    if (fixed.sha(source) != ref['evaluation_sha256'] or
                            fixed.sha(source.with_name('predictions.npz')) != ref['predictions_sha256']):
                        raise ValueError(f'Retained CE artifacts changed: {source}')
                    doc = json.loads(source.read_text())
                    identity = doc['identity']
                    if (identity['epochs'] != 100 or identity.get('smoke') or
                            identity['dataset'] != dataset or identity['subject'] != subject or
                            identity['seed'] != seed):
                        raise ValueError('CE reference protocol/subject/seed differs')
                    reference_params = ce_params[dataset][fixed.NAMES[model]]
                    if ref['parameter_sha256'] != fixed.digest(reference_params):
                        raise ValueError('CE parameter entry hash differs from the source registry')
                    matching_rng = (reference_params['randomness'] == {
                        'implementation': protocol['randomness'],
                        'model_seed_offset': protocol['model_seed_offsets'][model],
                        'model_dropout_seed_offset': protocol['model_dropout_seed_offset'],
                        'shuffle_seed_offset': protocol['shuffle_seed_offset'],
                    })
                    references[key] = {**ref, 'parameters': reference_params,
                        'protocol_matches': matching_rng,
                        'comparison': 'matched_protocol' if matching_rng else 'historical_legacy_rng',
                        'identity': {k: identity.get(k) for k in (
                            'source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256',
                            'initial_hashes', 'mirepnet_ea_sha256')},
                    }
    weights = {}
    for model in ('cbramod', 'mirepnet', 'neurogpt'):
        path = Path(config.weight_path(model))
        stat = path.stat()
        weights[model] = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                              sha256=fixed.sha(path))
    frozen = dict(parameters=params, parameter_yaml_sha256=fixed.sha(PARAMETERS),
                  protocol=protocol, protocol_yaml_sha256=fixed.sha(fixed.PROTOCOL),
                  ce_parameters_sha256=fixed.sha(CE_PARAMETERS),
                  ce_registry_sha256=fixed.sha(CE_REGISTRY), references=references,
                  code_sha256=code_files(), weights=weights)
    jobs = []
    for subject in range(9):
        for seed in protocol['seeds']:
            for pair, dataset, subjects in CASES:
                if subject >= subjects: continue
                p = params[dataset][label(pair)]
                job = dict(run_id=RUN_ID, method='cam_ce', dataset=dataset, pair=pair,
                           subject=subject, seed=seed, parameter_sha256=fixed.digest(p),
                           protocol_sha256=fixed.digest(protocol), frozen_sha256=fixed.digest(frozen))
                job['id'] = fixed.digest(job)
                jobs.append(job)
    if len(jobs) != 132 or len({j['id'] for j in jobs}) != 132:
        raise ValueError('Expected 132 unique paired CAM-CE jobs')
    manifest = dict(run_id=RUN_ID, frozen=frozen, jobs=jobs, total=132,
                    metric_unit='percent', epochs=100, automatic_selection=False)
    artifact, report = roots()
    artifact.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    for destination in (artifact / 'manifest.json', report / 'manifest.json'):
        if destination.exists() and json.loads(destination.read_text()) != manifest:
            raise ValueError('Frozen CAM experiment changed; retain its original identity')
        fixed.write_json(destination, manifest)
    return manifest


def folder(job, smoke=False):
    artifact, _ = roots()
    return artifact / ('smoke' if smoke else 'runs') / job['id']


def complete(job, smoke=False):
    out = folder(job, smoke)
    marker = out / 'completion.json'
    if not marker.exists(): return False
    doc = json.loads((out / 'evaluation.json').read_text())
    expected = dict(job_id=job['id'], evaluation_sha256=fixed.sha(out / 'evaluation.json'),
                    predictions_sha256=fixed.sha(out / 'predictions.npz'))
    if json.loads(marker.read_text()) != expected or doc['job'] != job:
        raise ValueError('Completed CAM identity or predictions changed')
    if doc['identity']['smoke'] != smoke or doc['identity']['epochs'] != (2 if smoke else 100):
        raise ValueError('CAM smoke/formal training protocol differs')
    return True
