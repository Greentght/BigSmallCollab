"""Fixed 81-job ablation: v1 with only student CAM hard-label CE removed."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import window_class_cam_kd_protocol as v1
from experiments.bidir.window_class_cam_kd_protocol import (
    read, ref_key, metrics, prediction, source_record, verify_record, entry_for, expected_module)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/wcc_no_cam_v1')
REPORT = require_report_output(REPORTS_ROOT / 'wcc_no_cam_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/wcc_no_cam.yaml'
CONTROL_ROOT = RESULTS_ROOT / 'bidir/wcc_reparam_control_v1'
V1_SUMMARY = v1.REPORT / 'summary.json'
CASES, SEEDS = v1.CASES, v1.SEEDS


def job(pair, dataset, arm, subject, seed, parity=False):
    spec = v1.job(pair, dataset, arm, subject, seed, parity)
    if parity or arm != 'window_cam_kd':
        raise ValueError('Only the 81 fixed no-CAM WCC jobs are authorized')
    return spec


def all_jobs():
    return [job(pair, ds, 'window_cam_kd', s, z) for pair, ds in CASES for s in range(9) for z in SEEDS]


def folder(spec):
    return ROOT / 'runs' / spec['pair'] / spec['dataset'] / f's{spec["subject"]}_seed{spec["seed"]}'


def verify_completion(path):
    doc = read(path)
    record = read(Path(path).with_name('completion.json'))
    if record != dict(evaluation_sha256=f.sha(path), predictions_sha256=f.sha(Path(path).with_name('predictions.npz')), job=doc['job']):
        raise ValueError('Completion hash differs: ' + str(path))
    return doc


def verify_folding(doc, path):
    student = doc['pair'].split('_')[1]
    r = doc['reparameterization']
    if (r['alpha'] != .5 or not 0 <= r['max_abs_logit_diff'] < 1e-4 or r['differing_predictions'] != 0
            or r['extra_parameters'] != 0 or r['extra_inference_flops'] != 0 or r['hooks'] != 0
            or r['native_parameters'] != r['folded_parameters'] or not r['native_module_types_preserved']):
        raise ValueError('Literal folding verification failed')
    with np.load(Path(path).with_name('predictions.npz'), allow_pickle=False) as z:
        if not np.array_equal(z[student + '_avg_head'], z[student + '_reparam']):
            raise ValueError('Folded and average-head predictions differ')
        for head in ('cam_aux', 'avg_head', 'reparam'):
            measured = metrics(z['y'], z[student + '_' + head])
            if measured['accuracy'] != doc['models'][student][head + '_accuracy']:
                raise ValueError('Auxiliary accuracy differs')
            if head == 'reparam' and measured['balanced_accuracy'] != doc['models'][student]['reparam_balanced_accuracy']:
                raise ValueError('Folded balanced accuracy differs')
        windows = (z[student + '_cam_windows'] == z['y'][:, None]).mean(0) * 100
        if windows.shape != (4,) or not np.array_equal(windows, doc['models'][student]['window_accuracy']):
            raise ValueError('Window accuracy differs')


def prepare():
    old = read(v1.ROOT / 'frozen.json')
    control_frozen = read(CONTROL_ROOT / 'frozen.json')
    summary = read(V1_SUMMARY)
    parameters = f.parameter_yaml(PARAMETERS)
    references = {}
    for spec in all_jobs():
        pair, ds, s, z = (spec[k] for k in ('pair', 'dataset', 'subject', 'seed'))
        key = ref_key(pair, ds, s, z)
        refs = dict(old['references'][key])
        entry = entry_for(dict(parameters=parameters), spec)
        expected = dict(v1.entry_for(old, spec))
        expected['module'] = dict(expected['module'], cam_weight=0.)
        if entry != expected:
            raise ValueError('Only cam_weight may change from v1')
        for rec in list(refs['ce'].values()) + [refs['cam_only']]:
            verify_record(rec)
        if not v1.validate_job(old, spec):
            raise ValueError('Missing v1 source')
        refs['wcc_v1'] = source_record(v1.folder(spec) / 'evaluation.json')
        # EEGNet CE+CAM training is identical across these independent teachers;
        # the retained cross-pair s0/666 control verified all head predictions.
        control_pair = 'cbramod_eegnet' if pair == 'mirepnet_eegnet' else pair
        control_path = CONTROL_ROOT / 'controls' / control_pair / ds / f's{s}_seed{z}/evaluation.json'
        control = verify_completion(control_path)
        verify_folding(control, control_path)
        if (control['identity']['frozen_sha256'] != f.digest(control_frozen)
                or control['module'] != dict(v1.expected_module(old, spec), kd_weight=0.)
                or control['epochs'] != 100 or control['evaluation_scope'] != 'test'
                or control['identity']['protocol'] != old['protocol']):
            raise ValueError('Retained CE+CAM control identity differs')
        student = pair.split('_')[1]
        if control['identity']['parameters'][student] != refs['ce'][student]['parameters']:
            raise ValueError('Retained CAM native recipe differs')
        refs['cam_control'] = source_record(control_path)
        baseline_u, baseline_y, baseline_pred = prediction(refs['cam_only']['path'], student)
        for rec in (refs['wcc_v1'], refs['cam_control'], *refs['ce'].values()):
            with np.load(Path(rec['path']).with_name('predictions.npz'), allow_pickle=False) as zdata:
                u, y = zdata['uids'].astype(str), zdata['y']
            if not np.array_equal(u, baseline_u) or not np.array_equal(y, baseline_y) or len(set(u)) != len(u):
                raise ValueError('Retained ordered trials/labels differ')
        if not np.array_equal(prediction(control_path, student)[2], baseline_pred):
            raise ValueError('CE+CAM control differs from standalone CAM')
        old_rows = summary['pairs'][pair + '/' + ds]['methods']['window_cam_kd']['rows']
        matches = [r for r in old_rows if (r['subject'], r['seed']) == (s, z)]
        historical = verify_record(refs['wcc_v1'])
        if len(matches) != 1 or matches[0]['student'] != historical['models'][student] or matches[0]['source'] != refs['wcc_v1']:
            raise ValueError('v1 summary disagrees with source predictions')
        references[key] = refs
    cross_path = CONTROL_ROOT / 'controls/mirepnet_eegnet/BNCI2014004/s0_seed666/evaluation.json'
    cross = verify_completion(cross_path)
    verify_folding(cross, cross_path)
    anchor = references[ref_key('mirepnet_eegnet', 'BNCI2014004', 0, 666)]['cam_control']
    for head in ('eegnet', 'eegnet_cam_aux', 'eegnet_avg_head', 'eegnet_reparam'):
        if not np.array_equal(prediction(cross_path, head)[2], prediction(anchor['path'], head)[2]):
            raise ValueError('Cross-pair CAM reuse lacks exact parity')
    code = set(old['code_sha256']) | {'experiments/bidir/wcc_no_cam_protocol.py'}
    evidence = [v1.ROOT / 'frozen.json', CONTROL_ROOT / 'frozen.json', V1_SUMMARY, cross_path,
                cross_path.with_name('predictions.npz'), v1.PARAMETERS]
    frozen = dict(parameters=parameters, protocol=old['protocol'], references=references,
        code_sha256={r: f.sha(f.ROOT / r) for r in sorted(code)}, weights=old['weights'],
        parameters_sha256=f.sha(PARAMETERS), historical_evidence_sha256={str(p): f.sha(p) for p in evidence},
        ce_registry_sha256=old['ce_registry_sha256'], recipe='no_cam',
        declared_decision='Remove CAM_CE for an endpoint/pair only if no_cam minus v1 lower paired-subject 95% accuracy CI >0; keep if upper CI <0; otherwise inconclusive and retain existing recipe pending independent validation. No tuning on test.',
        inference='Fixed alpha=.5; literal native classifier folding, zero added parameters/FLOPs; IFNet effective projection materialized before folding',
        receiver='No CAM hard-label loss graph; CAM parameters in student optimizer; WCC-only data gradient after warmup, native optimizer regularization unchanged',
        source='Verified broadband sources and identical native preprocessing, splits, batch/update counts, initialization and CE RNG replay')
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('Frozen no-CAM experiment changed')
    verify_frozen(frozen)
    f.write_json(path, frozen)
    f.write_json(ROOT / 'manifest.json', dict(jobs=all_jobs(), total=81, frozen_sha256=f.digest(frozen)))
    return frozen


def verify_frozen(frozen):
    for relative, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != expected:
            raise ValueError('Frozen dependency changed: ' + relative)
    if f.sha(PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Fixed no-CAM parameters changed')
    for path, expected in frozen['historical_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Historical evidence changed: ' + path)
    if f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json') != frozen['ce_registry_sha256']:
        raise ValueError('CE registry changed')
    for rec in frozen['weights'].values():
        stat = Path(rec['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (rec['bytes'], rec['mtime_ns']):
            raise ValueError('Official weights changed')


def validate_result(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != f.digest(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_window_class_cam_kd.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')):
        raise ValueError('No-CAM identity differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]
    for i, name in enumerate(spec['pair'].split('_')):
        ref = refs['ce'][name]
        if ident['parameters'][name] != ref['parameters']:
            raise ValueError('Native recipe differs from CE')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if ident[field] != ref['identity'][field]:
                raise ValueError('Broadband source/split differs')
        u, y, pred = prediction(path, name)
        a, b, baseline = prediction(ref['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Trials differ')
        if metrics(y, pred) != {k: doc['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('Native metrics disagree with predictions')
        if i == 0 and not np.array_equal(pred, baseline):
            raise ValueError('Teacher left frozen CE trajectory')
        parity = ident['initial'][name]['native_forward_parity']
        if not parity or not all(row['exact_logits'] for row in parity):
            raise ValueError('Native forward parity failed')
    verify_folding(doc, path)
    if [d['epoch'] for d in doc['diagnostics']] != [1, 10, 20, 50, 100]:
        raise ValueError('Missing calibration diagnostics')
    return doc


def validate_job(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    if not path.with_name('completion.json').exists():
        if path.exists():
            raise ValueError('Evaluation without completion; inspect ' + str(path))
        return False
    verify_completion(path)
    validate_result(frozen, spec)
    return True
