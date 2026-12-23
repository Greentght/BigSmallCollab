"""Fixed 189-job direct-fc matrix and three CE parity gates; no baseline training."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_no_cam_protocol as historical
from experiments.bidir import wcc_no_cam_temp_protocol as temperature
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.bidir.window_class_cam_kd_protocol import (
    read, ref_key, metrics, prediction, source_record, verify_record)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/direct_fc_kd_v1')
REPORT = require_report_output(REPORTS_ROOT / 'direct_fc_kd_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/direct_fc_kd.yaml'
CASES, SEEDS = historical.CASES, (666, 667, 668)
ARMS = {'direct_fc_kd_classic': (4., False), 'direct_fc_kd_gated': (4., True),
        'direct_fc_kd_gated_t2': (2., True)}
CODE = ('collab/direct_fc_kd.py', 'experiments/bidir/direct_fc_kd_protocol.py',
        'experiments/bidir/run_direct_fc_kd.py', 'experiments/bidir/queue_direct_fc_kd.py',
        'experiments/bidir/report_direct_fc_kd.py', 'tests/test_direct_fc_kd.py')
DIAGNOSTIC_EPOCHS = (1, 10, 20, 50, 100)
THREAD_KEYS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'BIGSMALLCOLLAB_CPU_THREADS')
DECISION = ('Fixed arms; no outer-test selection. For each paired subject contrast, '
            'lower unadjusted 95% CI >0 supports improvement; upper <0 degradation; '
            'otherwise inconclusive. No equivalence or isolated-route mechanism claim.')


def arms_for(pair):
    return tuple(ARMS) if pair == 'cbramod_ifnet' else tuple(ARMS)[:2]


def job(pair, dataset, arm, subject, seed, parity=False):
    if ((pair, dataset) not in CASES or arm not in arms_for(pair)
            or subject not in range(9) or seed not in SEEDS
            or (parity and (subject, seed, arm) != (0, 666, 'direct_fc_kd_classic'))):
        raise ValueError('Outside the fixed direct-fc matrix')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=parity)


def all_jobs():
    return [job(pair, ds, arm, s, z) for pair, ds in CASES
            for s in range(9) for z in SEEDS for arm in arms_for(pair)]


def parity_jobs():
    return [job(pair, ds, 'direct_fc_kd_classic', 0, 666, True) for pair, ds in CASES]


def folder(spec):
    return (ROOT / ('parity' if spec['parity'] else 'runs') / spec['pair'] /
            spec['dataset'] / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}')


def entry_for(frozen, spec):
    return frozen['parameters'][spec['dataset']][spec['pair']][spec['arm']]


def expected_module(frozen, spec):
    module = dict(entry_for(frozen, spec)['module'])
    if spec['parity']:
        module['kd_weight'] = 0.
    return module


def assert_parameters(parameters, old):
    expected = {}
    for pair, ds in CASES:
        entries = {}
        for arm in arms_for(pair):
            entry = deepcopy(old['parameters'][ds][pair]['window_cam_kd'])
            t, gate = ARMS[arm]
            entry['module'] = dict(temperature=t, use_entropy_gate=gate, kd_weight=.5,
                                   warmup_epochs=10, ramp_epochs=10)
            entries[arm] = entry
        expected.setdefault(ds, {})[pair] = entries
    if parameters != expected:
        raise ValueError('Only the declared native-fc KD arms may replace the WCC module')


def _aligned(path, name, anchor):
    u, y, pred = prediction(path, name)
    a, b, _ = prediction(anchor['path'], name)
    if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(u)) != len(u):
        raise ValueError('Retained ordered trials/labels differ: ' + str(path))
    return y, pred


def audit_references(old, temp):
    """Read only selected retained few-shot artifacts, never run a baseline."""
    refs = {}
    for pair, ds in CASES:
        teacher, student = pair.split('_')
        for s in range(9):
            for z in SEEDS:
                key = ref_key(pair, ds, s, z)
                previous = old['references'][key]
                ce = deepcopy(previous['ce'])
                for name, record in ce.items():
                    verify_record(record)
                    y, pred = _aligned(record['path'], name, record)
                    native = record['parameters']
                    if (native['epochs'] != 100 or native['seeds'] != list(SEEDS)
                            or native['train_percentage'] != .3 or native['test_percentage'] != .7):
                        raise ValueError('Retained CE budget differs')
                    doc = read(record['path'])
                    measured = metrics(y, pred)
                    reported = doc.get('accuracy_percent', doc.get('big_accuracy' if name in ('cbramod','mirepnet') else 'small_accuracy'))
                    if isinstance(reported, dict):
                        reported = reported[name]
                    if measured['accuracy'] != reported:
                        raise ValueError('CE metrics differ from predictions')
                spec = historical.job(pair, ds, 'window_cam_kd', s, z)
                records = dict(no_cam_t4=source_record(historical.folder(spec) / 'evaluation.json'),
                               wcc_v1=previous['wcc_v1'], cam_control=previous['cam_control'])
                if pair == 'cbramod_ifnet':
                    ts = temperature.job(pair, ds, 'window_cam_kd', s, z, condition='no_cam_t2')
                    records['no_cam_t2'] = source_record(temperature.folder(ts) / 'evaluation.json')
                for label, record in records.items():
                    doc = verify_record(record)
                    if label != 'wcc_v1':
                        historical.verify_completion(record['path'])
                        historical.verify_folding(doc, record['path'])
                    for name in (teacher, student):
                        # Cross-pair CE+CAM reuses independently verified student-only records.
                        if label == 'cam_control' and name == teacher and name not in doc['models']:
                            continue
                        y, pred = _aligned(record['path'], name, ce[name])
                        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                            if doc['identity'][field] != ce[name]['identity'][field]:
                                raise ValueError('Retained source/split identity differs')
                        if name == teacher:
                            baseline = prediction(ce[name]['path'], name)[2]
                            if label != 'cam_control' and not np.array_equal(pred, baseline):
                                raise ValueError('Historical teacher predictions differ from CE')
                        if name in doc['models'] and metrics(y, pred) != {k: doc['models'][name][k] for k in ('accuracy','balanced_accuracy')}:
                            raise ValueError('Historical native metrics differ')
                    if label in ('no_cam_t4', 'no_cam_t2'):
                        anchor = old if label == 'no_cam_t4' else temp
                        if (doc['identity']['frozen_sha256'] != f.digest(anchor)
                                or doc['identity']['protocol'] != old['protocol']
                                or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
                                or doc['module'] != (historical.expected_module(old, spec) if label == 'no_cam_t4' else temperature.expected_module(temp, ts))):
                            raise ValueError('Retained WCC identity differs')
                        for name in (teacher, student):
                            if doc['identity']['parameters'][name] != ce[name]['parameters']:
                                raise ValueError('Retained native optimizer/RNG recipe differs')
                            validate_initial_trace(doc['identity']['initial'][name], name, ce[name])
                    if label == 'wcc_v1':
                        y, pred = _aligned(record['path'], student + '_avg_head', ce[student])
                        if metrics(y, pred)['accuracy'] != doc['models'][student]['avg_head_accuracy']:
                            raise ValueError('Historical v1 average-head metrics differ')
                refs[key] = dict(ce=ce, **records)
    return refs


def prepare():
    old = read(historical.ROOT / 'frozen.json')
    temp = read(temperature.ROOT / 'frozen.json')
    if old['protocol'] != temp['protocol']:
        raise ValueError('Retained protocols differ')
    parameters = f.parameter_yaml(PARAMETERS)
    assert_parameters(parameters, old)
    references = audit_references(old, temp)
    # Retain only relevant native training dependencies; do not inspect the
    # independent LOSO experiment, its files, or its process command lines.
    relevant = {r for r in old['code_sha256'] if 'loso' not in r.lower()
                and (r.startswith(('models/', 'data/')) or r in (
                    'config.py', 'configs/datasets/BNCI2014001.yaml', 'configs/datasets/BNCI2014004.yaml',
                    'configs/models/ifnet.yaml', 'configs/models/eegnet.yaml',
                    'configs/models/cbramod.yaml', 'configs/models/mirepnet.yaml',
                    'configs/models/neurogpt.yaml', 'experiments/bidir/fixed_fewshot.py',
                    'experiments/bidir/ce_rng_replay.py', 'experiments/bidir/mirepnet_preprocessing.py'))}
    for path in relevant:
        if f.sha(f.ROOT / path) != old['code_sha256'][path]:
            raise ValueError('Native frozen dependency changed: ' + path)
    relevant.update(CODE)
    relevant.add('experiments/bidir/wcc_no_cam_validation.py')
    evidence = [historical.ROOT / 'frozen.json', temperature.ROOT / 'frozen.json',
                historical.ROOT / 'final_validation.json', temperature.ROOT / 'final_validation.json']
    frozen = dict(parameters=parameters, protocol=old['protocol'], references=references,
        weights=old['weights'], code_sha256={r: f.sha(f.ROOT / r) for r in sorted(relevant)},
        parameters_sha256=f.sha(PARAMETERS), ce_registry_sha256=old['ce_registry_sha256'],
        historical_evidence_sha256={str(path): f.sha(path) for path in evidence},
        declared_decision=DECISION, teacher='native CE training trajectory; detached pre-update trial logits',
        student='native fc/fc1 only; no receiver, spatial probe, hooks or folding',
        source='Verified broadband sources; identical native preprocessing/splits/updates/RNG replay')
    path = ROOT / 'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('Frozen direct-fc experiment changed')
    verify_frozen(frozen)
    f.write_json(path, frozen)
    f.write_json(ROOT / 'manifest.json', dict(jobs=all_jobs(), parity_jobs=parity_jobs(),
                                             total=189, frozen_sha256=f.digest(frozen)))
    return frozen


def verify_frozen(frozen, allow_historical=False):
    from experiments.bidir.protocol_utils import verify_code_hashes
    verify_code_hashes(
        frozen['code_sha256'], allow_historical=allow_historical,
        changed_paths={'experiments/bidir/direct_fc_kd_protocol.py'},
    )
    if f.sha(PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Direct-fc fixed parameters changed')
    for path, expected in frozen['historical_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Retained evidence changed: ' + path)
    if f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json') != frozen['ce_registry_sha256']:
        raise ValueError('Retained CE registry changed')
    for record in frozen['weights'].values():
        stat = Path(record['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (record['bytes'], record['mtime_ns']):
            raise ValueError('Official pretrained weight changed')


def validate_result(frozen, spec):
    if spec != job(**spec):
        raise ValueError('Invalid direct-fc job')
    path = folder(spec) / 'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != f.digest(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_direct_fc_kd.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')
            or ident['effective_nice'] != 10 or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)
            or doc['architecture']['auxiliary_parameters'] != 0 or doc['architecture']['hooks'] != 0
            or doc['architecture']['folding'] or doc['architecture']['teacher_probe']):
        raise ValueError('Direct-fc identity/resource/architecture differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]
    for index, name in enumerate(spec['pair'].split('_')):
        ref = refs['ce'][name]
        if ident['parameters'][name] != ref['parameters']:
            raise ValueError('Native CE recipe differs')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if ident[field] != ref['identity'][field]:
                raise ValueError('Broadband source/split differs')
        y, pred = _aligned(path, name, ref)
        if metrics(y, pred) != doc['models'][name]:
            raise ValueError('Native metrics differ from retained predictions')
        baseline = prediction(ref['path'], name)[2]
        differences = int(np.count_nonzero(pred != baseline))
        if doc['verification'][name]['differing_predictions_vs_ce'] != differences:
            raise ValueError('Prediction parity evidence differs')
        delta = metrics(y, pred)['accuracy'] - metrics(y, baseline)['accuracy']
        if doc['verification'][name]['delta_vs_ce'] != delta:
            raise ValueError('CE delta evidence differs')
        if (index == 0 or spec['parity']) and differences != 0:
            raise ValueError('Teacher/zero-KD predictions left exact CE trajectory')
        validate_initial_trace(ident['initial'][name], name, ref)
    diagnostics = doc['diagnostics']
    if [d['epoch'] for d in diagnostics] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError('Missing calibration diagnostics')
    from collab.direct_fc_kd import effective_kd_weight
    for diag in diagnostics:
        if (diag['scope'] != 'calibration_training_batch'
                or diag['effective_weight'] != effective_kd_weight(diag['epoch'], **{
                    k: doc['module'][k] for k in ('kd_weight', 'warmup_epochs', 'ramp_epochs')})
                or not np.isfinite([diag['kd_loss'], diag['mean_gate'], diag['effective_weight']]).all()
                or not 0 <= diag['mean_gate'] <= 1
                or (diag['effective_weight'] == 0 and (diag['grad_cosine'] is not None or diag['kd_to_main_ratio'] != 0))):
            raise ValueError('Calibration diagnostic evidence differs')
    return doc


def validate_job(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    if not path.with_name('completion.json').exists():
        if path.exists():
            raise ValueError('Evaluation lacks completion; inspect before resuming: ' + str(path))
        return False
    historical.verify_completion(path)
    validate_result(frozen, spec)
    if path.with_name('training_state.pt').exists():
        raise ValueError('Completed direct-fc run still has a temporary resume state')
    return True
