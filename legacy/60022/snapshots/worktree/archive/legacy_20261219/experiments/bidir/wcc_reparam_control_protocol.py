"""Exact zero-KD CAM control and literal native-classifier folding verification.

Historical identities remain immutable. Current source hashes identify only the
new runs; completed v1/v2 records are checked against their own frozen manifests.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import window_class_cam_kd_protocol as v1
from experiments.bidir import window_class_cam_kd_v2_protocol as v2
from experiments.bidir.window_class_cam_kd_protocol import (
    read, ref_key, metrics, prediction, source_record, verify_record, entry_for, expected_module)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/wcc_reparam_control_v1')
REPORT = require_report_output(REPORTS_ROOT / 'wcc_reparam_control_100_v1/summary.json').parent
CASES, SEEDS = v1.CASES, v1.SEEDS


def job(pair, dataset, arm, subject, seed, parity=False):
    spec = v1.job(pair, dataset, arm, subject, seed, parity)
    if arm != 'window_cam_kd' or (not parity and (subject, seed) != (0, 666)):
        raise ValueError('Only zero-KD grid and two v1 anchors are authorized')
    if pair == 'mirepnet_eegnet' and (not parity or (subject, seed) != (0, 666)):
        raise ValueError('MIRepNet pair is a single cross-pair student parity job')
    return spec


def all_jobs():
    controls = [job(pair, ds, 'window_cam_kd', s, z, True)
                for pair, ds in CASES[:2] for s in range(9) for z in SEEDS]
    cross = [job(*CASES[2], 'window_cam_kd', 0, 666, True)]
    anchors = [job(pair, ds, 'window_cam_kd', 0, 666) for pair, ds in CASES[:2]]
    return controls + cross + anchors


def folder(spec):
    return ROOT / ('controls' if spec['parity'] else 'v1_verification') / spec['pair'] / spec['dataset'] / f's{spec["subject"]}_seed{spec["seed"]}'


def prepare():
    old = read(v1.ROOT / 'frozen.json')
    previous = read(v2.ROOT / 'frozen.json')
    sources = {}
    # Audit every source used in the final comparison, not just summary scores.
    for pair, ds in CASES:
        for s in range(9):
            for z in SEEDS:
                key = ref_key(pair, ds, s, z)
                refs = old['references'][key]
                for record in list(refs['ce'].values()) + [refs['cam_only']]:
                    verify_record(record)
                for protocol, frozen, arms, prefix in (
                    (v1, old, ('window_cam_kd', 'uniform_smooth', 'shuffled_window_kd'), 'v1'),
                    (v2, previous, ('window_cam_kd',), 'v2')):
                    for arm in arms:
                        spec = protocol.job(pair, ds, arm, s, z)
                        if not protocol.validate_job(frozen, spec):
                            raise ValueError('Missing historical source: ' + str(spec))
                        sources[prefix + ':' + key + ':' + arm] = source_record(protocol.folder(spec) / 'evaluation.json')
    code = set(old['code_sha256']) | {'experiments/bidir/wcc_reparam_control_protocol.py'}
    evidence = [v1.ROOT / 'frozen.json', v2.ROOT / 'frozen.json', v1.PARAMETERS, v2.PARAMETERS,
                REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json']
    frozen = dict(parameters=old['parameters'], protocol=old['protocol'], references=old['references'],
        code_sha256={r: f.sha(f.ROOT / r) for r in sorted(code)}, weights=old['weights'],
        historical_sources=sources, historical_evidence_sha256={str(p): f.sha(p) for p in evidence},
        ce_registry_sha256=old['ce_registry_sha256'], recipe='reparam_control',
        declared_decision='Teacher increment requires lower paired-subject 95% accuracy CI >0 against zero-KD folded CAM, uniform and shuffled; otherwise inconclusive or negative. No test-based tuning.',
        inference='alpha=.5; literal native model(x), no CAM module/hooks, unchanged parameter count; IFNet cap disabled after effective native projection',
        scope='54 zero-KD controls + 1 cross-pair parity + 2 v1 equivalence anchors; historical arms use retained avg_head predictions, not newly folded checkpoints')
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('New experiment frozen identity changed')
    verify_frozen(frozen)
    f.write_json(path, frozen)
    f.write_json(ROOT / 'manifest.json', dict(jobs=all_jobs(), total=57, frozen_sha256=f.digest(frozen)))
    return frozen


def verify_frozen(frozen):
    for relative, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != expected:
            raise ValueError('Frozen training dependency changed: ' + relative)
    for path, expected in frozen['historical_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Historical evidence changed: ' + path)
    if f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json') != frozen['ce_registry_sha256']:
        raise ValueError('CE registry changed')
    for record in frozen['weights'].values():
        stat = Path(record['path']).stat()
        if stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
            raise ValueError('Official weights changed')


def compare_predictions(path, key, reference, reference_key):
    u, y, pred = prediction(path, key)
    a, b, target = prediction(reference, reference_key)
    if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(u)) != len(u):
        raise ValueError('Ordered trials/labels differ')
    differing = int(np.sum(pred != target))
    if differing:
        raise ValueError(f'Exact prediction parity failed: {differing}, {path}, {key}')
    return dict(differing_predictions=differing, n=len(y), accuracy=metrics(y, pred)['accuracy'],
                delta_accuracy=metrics(y, pred)['accuracy'] - metrics(y, target)['accuracy'],
                source=source_record(reference))


def validate_result(frozen, spec):
    out = folder(spec)
    result = read(out / 'evaluation.json')
    identity = result['identity']
    if (result['job'] != spec or result['epochs'] != 100 or result['evaluation_scope'] != 'test'
            or result['module'] != expected_module(frozen, spec) or identity['module'] != result['module']
            or identity['frozen_sha256'] != f.digest(frozen) or identity['protocol'] != frozen['protocol']
            or identity['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_window_class_cam_kd.py']
            or (identity['CPU_threads'], identity['interop_threads'], identity['dataloader_workers']) != (1, 1, 0)):
        raise ValueError('Reparameterization run identity differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]
    teacher, student = spec['pair'].split('_')
    for name in (teacher, student):
        ref = refs['ce'][name]
        verify_record(ref)
        if identity['parameters'][name] != ref['parameters']:
            raise ValueError('Native training recipe differs')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if identity[field] != ref['identity'][field]:
                raise ValueError('Broadband data / splits differ')
        _, y, pred = prediction(out / 'evaluation.json', name)
        if metrics(y, pred) != {k: result['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('Native prediction metrics differ')
    compare_predictions(out / 'evaluation.json', teacher, refs['ce'][teacher]['path'], teacher)
    if spec['parity']:
        verify_record(refs['cam_only'])
        compare_predictions(out / 'evaluation.json', student, refs['cam_only']['path'], student)
    else:
        record = frozen['historical_sources']['v1:' + ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed']) + ':window_cam_kd']
        verify_record(record)
        for head in ('', '_cam_aux', '_avg_head'):
            compare_predictions(out / 'evaluation.json', student + head, record['path'], student + head)
        compare_predictions(out / 'evaluation.json', student + '_reparam', record['path'], student + '_avg_head')
    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        if not np.array_equal(z[student + '_reparam'], z[student + '_avg_head']):
            raise ValueError('Folded/averaged predictions differ')
        for head in ('reparam', 'avg_head', 'cam_aux'):
            measured = metrics(z['y'], z[student + '_' + head])
            if measured['accuracy'] != result['models'][student][head + '_accuracy']:
                raise ValueError('Auxiliary or folded accuracy differs')
            if head == 'reparam' and measured['balanced_accuracy'] != result['models'][student]['reparam_balanced_accuracy']:
                raise ValueError('Folded balanced accuracy differs')
    r = result['reparameterization']
    if (not 0 <= r['max_abs_logit_diff'] < 1e-4 or r['differing_predictions'] != 0
            or r['extra_parameters'] != 0 or r['extra_inference_flops'] != 0 or r['hooks'] != 0
            or r['native_parameters'] != r['folded_parameters'] or not r['native_module_types_preserved']):
        raise ValueError('Literal native folding verification failed')
    return result


def validate_job(frozen, spec):
    out = folder(spec)
    if not (out / 'completion.json').exists():
        if (out / 'evaluation.json').exists():
            raise ValueError('Evaluation without completion: inspect ' + str(out))
        return False
    expected = dict(evaluation_sha256=f.sha(out / 'evaluation.json'), predictions_sha256=f.sha(out / 'predictions.npz'), job=spec)
    if read(out / 'completion.json') != expected:
        raise ValueError('Completion hashes differ')
    validate_result(frozen, spec)
    return True
