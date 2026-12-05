"""Exactly 54 temperature-only jobs, with audited retained no-CAM controls."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_no_cam_protocol as historical
from experiments.bidir.wcc_no_cam_validation import validate_result as historical_validate
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace, verify_policy
from experiments.bidir.window_class_cam_kd_protocol import (
    read, ref_key, metrics, prediction, source_record, verify_record)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/wcc_no_cam_temp_v1')
REPORT = require_report_output(REPORTS_ROOT / 'wcc_no_cam_temp_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/wcc_no_cam_temp.yaml'
PAIR, DATASET = 'cbramod_ifnet', 'BNCI2014001'
KEY = PAIR + '/' + DATASET
SEEDS = (666, 667, 668)
TEMPERATURES = {'no_cam_t1': 1., 'no_cam_t2': 2.}
HISTORICAL_SUMMARY = historical.REPORT / 'summary.json'
V1_SUMMARY = historical.V1_SUMMARY
CODE = ('experiments/bidir/wcc_no_cam_temp_protocol.py',
        'experiments/bidir/run_wcc_no_cam_temp.py',
        'experiments/bidir/queue_wcc_no_cam_temp.py',
        'experiments/bidir/report_wcc_no_cam_temp.py')
DECISION = ('Report each fixed temperature and main/folded endpoint separately. '
    'A mean at or above a reference is a descriptive rescue; lower paired-subject '
    '95% CI >0 supports improvement, upper CI <0 supports degradation, otherwise '
    'inconclusive. No outer-test temperature selection or equivalence claim.')


def job(pair, dataset, arm, subject, seed, parity=False, *, condition=None):
    if ((pair, dataset, arm) != (PAIR, DATASET, 'window_cam_kd') or parity
            or subject not in range(9) or seed not in SEEDS or condition not in TEMPERATURES):
        raise ValueError('Only the 54 fixed low-temperature jobs are authorized')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed,
                parity=False, condition=condition)


def all_jobs():
    return [job(PAIR, DATASET, 'window_cam_kd', s, z, condition=c)
            for s in range(9) for z in SEEDS for c in TEMPERATURES]


def folder(spec):
    return ROOT / 'runs' / spec['condition'] / spec['pair'] / spec['dataset'] / f's{spec["subject"]}_seed{spec["seed"]}'


def entry_for(frozen, spec):
    return frozen['parameters'][spec['dataset']][spec['pair']][spec['condition']]


def expected_module(frozen, spec):
    return dict(entry_for(frozen, spec)['module'])


def assert_temperature_only(parameters, old):
    if set(parameters) != {DATASET} or set(parameters[DATASET]) != {PAIR}:
        raise ValueError('Unexpected dataset/pair')
    entries = parameters[DATASET][PAIR]
    if set(entries) != set(TEMPERATURES):
        raise ValueError('Exactly T=1 and T=2 entries required')
    base = old['parameters'][DATASET][PAIR]['window_cam_kd']
    for condition, temperature in TEMPERATURES.items():
        expected = deepcopy(base)
        expected['module']['temperature'] = temperature
        if entries[condition] != expected:
            raise ValueError('Only temperature may change from retained no_cam v1')


def audit_historical(old):
    """Recompute every retained head from predictions, without any training."""
    historical.verify_frozen(old)
    verify_policy(old)
    previous = read(HISTORICAL_SUMMARY)['pairs'][KEY]['methods']
    v1 = read(V1_SUMMARY)['pairs'][KEY]['methods']['window_cam_kd']
    references = {}
    for s in range(9):
        for z in SEEDS:
            spec = historical.job(PAIR, DATASET, 'window_cam_kd', s, z)
            key = ref_key(PAIR, DATASET, s, z)
            refs = deepcopy(old['references'][key])
            path = historical.folder(spec) / 'evaluation.json'
            historical.verify_completion(path)
            doc = historical_validate(old, spec)
            refs['no_cam_t4'] = source_record(path)
            docs = {'WCC-KD no_cam': doc}
            for label, ref_name in [('CE+CAM', 'cam_control'), ('WCC-KD v1', 'wcc_v1')]:
                record = refs[ref_name]
                docs[label] = verify_record(record)
                if label == 'CE+CAM':
                    historical.verify_completion(record['path'])
                    historical.verify_folding(docs[label], record['path'])
                else:
                    matches = [r for r in v1['rows'] if (r['subject'], r['seed']) == (s, z)]
                    if len(matches) != 1 or matches[0]['source'] != record or matches[0]['student'] != docs[label]['models']['ifnet']:
                        raise ValueError('Retained v1 summary disagrees with source')
            u, y, _ = prediction(path, 'ifnet')
            for label, rows in previous.items():
                matches = [r for r in rows['rows'] if (r['subject'], r['seed']) == (s, z)]
                if len(matches) != 1:
                    raise ValueError('Historical report grid differs')
                row = matches[0]
                verify_record(row['source'])
                a, b, pred = prediction(row['source']['path'], 'ifnet')
                if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(a)) != len(a):
                    raise ValueError('Historical trials/labels differ')
                measured = metrics(y, pred)
                if label != 'CE':
                    source_doc = docs[label]
                    measured = dict(source_doc['models']['ifnet'])
                    if label == 'WCC-KD v1':
                        _, _, avg = prediction(row['source']['path'], 'ifnet_avg_head')
                        measured.update({'reparam_' + k: v for k, v in metrics(y, avg).items()})
                    with np.load(Path(row['source']['path']).with_name('predictions.npz'), allow_pickle=False) as saved:
                        for head in ('cam_aux', 'avg_head'):
                            if metrics(y, saved['ifnet_' + head])['accuracy'] != measured[head + '_accuracy']:
                                raise ValueError('Historical auxiliary prediction differs')
                        if not np.array_equal((saved['ifnet_cam_windows'] == y[:, None]).mean(0) * 100, measured['window_accuracy']):
                            raise ValueError('Historical window predictions differ')
                if row['student'] != measured:
                    raise ValueError('Historical summary metrics differ')
            for record in refs['ce'].values():
                verify_record(record)
            references[key] = refs
    return references


def prepare():
    old = read(historical.ROOT / 'frozen.json')
    parameters = f.parameter_yaml(PARAMETERS)
    assert_temperature_only(parameters, old)
    references = audit_historical(old)
    code = set(old['code_sha256']) | set(CODE)
    evidence = {str(historical.ROOT / 'frozen.json'), str(historical.ROOT / 'validation_policy.json'),
                str(HISTORICAL_SUMMARY), str(V1_SUMMARY), str(historical.PARAMETERS)}
    frozen = dict(parameters=parameters, protocol=old['protocol'], references=references,
        code_sha256={r: f.sha(f.ROOT / r) for r in sorted(code)}, weights=old['weights'],
        parameters_sha256=f.sha(PARAMETERS), ce_registry_sha256=old['ce_registry_sha256'],
        historical_evidence_sha256={p: f.sha(p) for p in sorted(evidence)},
        historical_frozen_sha256=f.digest(old), declared_decision=DECISION,
        recipe='no_cam_temperature', single_changed_variable='module.temperature',
        source='Same verified broadband source, native CE preprocessing/splits/batch/update counts and ce_rng_replay.',
        inference='Fixed alpha=.5; literal native folding; no extra inference parameters/FLOPs or CAM hooks.')
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('Frozen temperature experiment changed')
    verify_frozen(frozen)
    f.write_json(path, frozen)
    f.write_json(ROOT / 'manifest.json', dict(jobs=all_jobs(), total=54, frozen_sha256=f.digest(frozen)))
    return frozen


def verify_frozen(frozen):
    for relative, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != expected:
            raise ValueError('Frozen dependency changed: ' + relative)
    if f.sha(PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Temperature parameters changed')
    for path, expected in frozen['historical_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Historical evidence changed: ' + path)
    if f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json') != frozen['ce_registry_sha256']:
        raise ValueError('CE registry changed')
    for record in frozen['weights'].values():
        stat = Path(record['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (record['bytes'], record['mtime_ns']):
            raise ValueError('Official weights changed')


def validate_result(frozen, spec):
    if spec not in all_jobs():
        raise ValueError('Unauthorized temperature job')
    path = folder(spec) / 'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != f.digest(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_window_class_cam_kd.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')):
        raise ValueError('Temperature result identity differs')
    refs = frozen['references'][ref_key(PAIR, DATASET, spec['subject'], spec['seed'])]
    for name in ('cbramod', 'ifnet'):
        ref = refs['ce'][name]
        if ident['parameters'][name] != ref['parameters']:
            raise ValueError('Native CE recipe differs')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if ident[field] != ref['identity'][field]:
                raise ValueError('Broadband source/split differs')
        u, y, pred = prediction(path, name)
        a, b, baseline = prediction(ref['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Trial order differs')
        if metrics(y, pred) != {k: doc['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('Native prediction metrics differ')
        if name == 'cbramod' and not np.array_equal(pred, baseline):
            raise ValueError('Teacher left exact frozen CE trajectory')
        validate_initial_trace(ident['initial'][name], name, ref)
    historical.verify_folding(doc, path)
    if [r['epoch'] for r in doc['diagnostics']] != [1, 10, 20, 50, 100]:
        raise ValueError('Incomplete calibration diagnostics')
    return doc


def validate_job(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    if not path.with_name('completion.json').exists():
        if path.exists():
            raise ValueError('Evaluation without completion; inspect before resuming: ' + str(path))
        return False
    historical.verify_completion(path)
    validate_result(frozen, spec)
    return True
