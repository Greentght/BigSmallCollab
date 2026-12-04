"""Four single-module ablations against the user's frozen, current CE cohort."""
from __future__ import annotations

import json
from pathlib import Path
import yaml
import config

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import cam_ce_protocol as old_cam
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = f.ROOT
RUN_ID = 'standalone_ce_modules_100_v1'
PARAMETERS = ROOT / 'configs/methods/standalone_ce_ablation.yaml'
CE_PARAMETERS = ROOT / 'configs/experiments/fewshot_ce_fixed.yaml'
CE_REGISTRY = REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'
METHODS = ('dml_only', 'ds_only', 'at_only', 'cam_only')
CASES = old_cam.CASES


def roots():
    return (require_external_output(RESULTS_ROOT / 'bidir' / RUN_ID),
            require_report_output(REPORTS_ROOT / RUN_ID / 'manifest.json').parent)


def key(dataset, model, subject, seed):
    return f'{dataset}:{model}:{subject}:{seed}'


def label(pair):
    return old_cam.label(pair)


def settings():
    doc = f.parameter_yaml(PARAMETERS)
    expected = {(ds, label(pair)) for pair, ds, _ in CASES}
    if {(ds, p) for ds, pairs in doc.items() for p in pairs} != expected:
        raise ValueError('Expected the five requested standalone settings')
    for ds, pairs in doc.items():
        for pair, methods in pairs.items():
            if set(methods) != set(METHODS): raise ValueError('Exactly four standalone methods are required')
            for method, p in methods.items():
                if p['epochs'] != 100 or p['seeds'] != [666, 667, 668] or p['calibration_fraction'] != .3 or p['test_fraction'] != .7:
                    raise ValueError('Wrong standalone training protocol')
                if max(p['teacher']['batch_size'], p['student']['batch_size']) % min(p['teacher']['batch_size'], p['student']['batch_size']):
                    raise ValueError('Native batches require a common integer macro-batch')
    return doc


def prepare():
    parameters = settings()
    ce_params = f.parameter_yaml(CE_PARAMETERS)
    registry = json.loads(CE_REGISTRY.read_text())
    if f.digest(ce_params) != registry['parameter_sha256']:
        raise ValueError('Current CE parameters and retained sources differ')
    lookup = {(r['dataset'], r['model'], r['subject'], r['seed']): r for r in registry['records']}
    references, reused, code_exceptions = {}, {}, []
    for pair, dataset, subjects in CASES:
        for subject in range(subjects):
            for seed in (666, 667, 668):
                for model in pair.split('_'):
                    k = key(dataset, model, subject, seed)
                    if k in references: continue
                    r = lookup[dataset, model, subject, seed]
                    path = Path(r['path'])
                    if f.sha(path) != r['evaluation_sha256'] or f.sha(path.with_name('predictions.npz')) != r['predictions_sha256']:
                        raise ValueError('Retained current CE source changed')
                    doc = json.loads(path.read_text())
                    identity = doc['identity']
                    if identity['epochs'] != 100 or identity.get('smoke') or (identity['subject'], identity['seed'], identity['dataset']) != (subject, seed, dataset):
                        raise ValueError('CE cohort identity is incomplete')
                    cp = ce_params[dataset][f.NAMES[model]]
                    if f.digest(cp) != r['parameter_sha256']: raise ValueError('CE entry hash changed')
                    for relative, expected in identity['code_sha256'].items():
                        critical = relative.startswith(('models/', 'data/', 'configs/models/', 'configs/datasets/')) or relative in (
                            'config.py', 'experiments/distill/run_fewshot_structure_kd.py',
                            'experiments/finetune/run_neurogpt_loso.py', 'experiments/finetune/labram_alexmi_broadband.py')
                        if critical and f.sha(ROOT / relative) != expected:
                            if relative == 'configs/models/eegnet.yaml':
                                code_exceptions.append(dict(model=model, dataset=dataset, file=relative,
                                    reason='EEGNet builder uses only native in_channels and samples, both explicitly set; unchanged constructor and preprocessing code; optimizer comes from verified CE parameters'))
                            else:
                                raise ValueError('CE model/input code changed: ' + relative)
                    references[k] = {**r, 'identity': identity, 'parameters': cp}
    # Existing MIRepNet-only DS/CAM records share its isolated CE protocol.
    # Student records use a different CE recipe and are deliberately not reused.
    old_manifest = json.loads((old_cam.roots()[0] / 'manifest.json').read_text())
    for subject in range(9):
        for seed in (666, 667, 668):
            k = key('BNCI2014004', 'mirepnet', subject, seed)
            ref = references[k]
            cam_job = next(j for j in old_manifest['jobs'] if (j['pair'], j['dataset'], j['subject'], j['seed']) == ('mirepnet_ifnet', 'BNCI2014004', subject, seed))
            candidates = {
                'cam_only': old_cam.folder(cam_job) / 'evaluation.json',
                'ds_only': RESULTS_ROOT / 'bidir/joint_fewshot_100epoch_v1/ds_only_mirepnet_fewshot_8_30_v1/runs/BNCI2014004/ds_only/ifnet' / f'subject_{subject}' / f'seed_{seed}' / 'evaluation.json',
            }
            for method, path in candidates.items():
                if not path.exists(): continue
                doc = json.loads(path.read_text()); identity = doc['identity']
                fields = ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256')
                if any(identity.get(x) != ref['identity'].get(x) for x in fields): continue
                if method == 'cam_only':
                    if not old_cam.complete(cam_job): continue
                    prior = identity['parameters']['teacher']
                    if any(prior.get(x) != ref['parameters'].get(x) for x in ('lr', 'weight_decay', 'batch_size', 'optimizer_type')): continue
                    if identity['initial_models']['mirepnet']['initial_model_sha256'] != ref['identity']['initial_hashes']['mirepnet']: continue
                else:
                    if identity.get('epochs') != 100 or identity.get('batch_size') != ref['parameters']['batch_size']: continue
                    if identity.get('initial_hashes', {}).get('mirepnet') != ref['identity']['initial_hashes']['mirepnet']: continue
                    configs = [x for x in identity['code_sha256'] if x.startswith('configs/experiments/')]
                    if len(configs) != 1 or f.sha(ROOT / configs[0]) != identity['code_sha256'][configs[0]]: continue
                    cfg = yaml.safe_load((ROOT / configs[0]).read_text())
                    training = cfg['teacher_training']
                    if (cfg['alpha'] != .5 or training['optimizer'] != ref['parameters']['optimizer_type'] or
                            training['lr'] != ref['parameters']['lr'] or training['weight_decay'] != ref['parameters']['weight_decay']): continue
                if method == 'ds_only' and identity.get('mirepnet_ea_sha256') != ref['identity'].get('mirepnet_ea_sha256'): continue
                reused[method + ':' + k] = dict(path=str(path), evaluation_sha256=f.sha(path), predictions_sha256=f.sha(path.with_name('predictions.npz')))
    files = old_cam.code_files()
    for path in (PARAMETERS, Path(__file__), ROOT / 'experiments/bidir/ce_rng_replay.py',
                 ROOT / 'experiments/bidir/run_standalone_modules.py', ROOT / 'collab/dml_ds_heads.py',
                 ROOT / 'collab/dcm.py', ROOT / 'collab/attention_transfer_all.py', ROOT / 'collab/cross_domain_features.py'):
        files[str(path.relative_to(ROOT))] = f.sha(path)
    files.pop('experiments/bidir/cam_ce_protocol.py', None)
    weights = {}
    for model in ('cbramod', 'mirepnet', 'neurogpt'):
        path = Path(config.weight_path(model)); stat = path.stat()
        sha = f.sha(path)
        for ref in references.values():
            if ref['parameters']['model_name'] == f.NAMES[model] and ref['identity'].get('pretrained_sha256') not in (None, sha):
                raise ValueError('CE official pretrained weight changed')
        weights[model] = dict(path=str(path), sha256=sha, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    frozen = dict(parameters=parameters, protocol=f.load_protocol(), references=references, reused=reused,
                  ce_parameters_sha256=f.sha(CE_PARAMETERS), ce_registry_sha256=f.sha(CE_REGISTRY),
                  code_sha256=files, weights=weights, audited_code_exceptions=code_exceptions,
                  source_choice='current_user_selected_CE', no_CE_retraining=True,
                  independent_anchor_rng_replay=True)
    jobs = []
    for subject in range(9):
        for seed in (666, 667, 668):
            for method in METHODS:
                for pair, dataset, subjects in CASES:
                    if subject >= subjects: continue
                    p = parameters[dataset][label(pair)][method]
                    for model, role in zip(pair.split('_'), ('teacher', 'student')):
                        ce = references[key(dataset, model, subject, seed)]['parameters']
                        if any(p[role].get(x) != ce.get(x) for x in p[role]):
                            raise ValueError('A standalone optimizer/RNG/preprocessing entry differs from current CE')
                    job = dict(method=method, pair=pair, dataset=dataset, subject=subject, seed=seed,
                               parameter_sha256=f.digest(p), frozen_sha256=f.digest(frozen))
                    job['id'] = f.digest(job); jobs.append(job)
    if len(jobs) != 528: raise ValueError('Expected 4 x 132 standalone units')
    manifest = dict(run_id=RUN_ID, jobs=jobs, total=528, frozen=frozen, epochs=100,
                    independent_modules_only=True, reused_teacher_model_records=len(reused))
    root, report = roots()
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    for path in (root / 'manifest.json', report / 'manifest.json'):
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('Frozen standalone experiment changed')
        f.write_json(path, manifest)
    return manifest


def folder(job, smoke=False):
    return roots()[0] / ('smoke' if smoke else 'runs') / job['id']


def complete(job, smoke=False):
    out = folder(job, smoke)
    if not (out / 'completion.json').exists(): return False
    expected = dict(job_id=job['id'], evaluation_sha256=f.sha(out / 'evaluation.json'),
                    predictions_sha256=f.sha(out / 'predictions.npz'))
    doc = json.loads((out / 'evaluation.json').read_text())
    if (json.loads((out / 'completion.json').read_text()) != expected or doc['job'] != job or
            doc['identity']['smoke'] != smoke or doc['identity']['epochs'] != (2 if smoke else 100) or
            doc['evaluation_scope'] != ('calibration' if smoke else 'test')):
        raise ValueError('Standalone completion identity mismatch')
    return True
