"""Frozen 3-cell seed-666 fast probe protocol for unified black-box NeuroTF-KD."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import numpy as np

from experiments.bidir import all45_nocam_vs_kd_protocol as base
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/neuro_tf_probe_v1')
REPORT = require_report_output(REPORTS_ROOT / 'neuro_tf_probe_v1/summary.json').parent

CASES = (
    ('cbramod_ifnet', 'BNCI2014001'),
    ('cbramod_eegnet', 'BNCI2014001'),
    ('cbramod_adfcnn', 'BNCI2014004'),
)
ARMS = ('neuro_tf_kd',)
SEEDS = (666,)
DATASETS = base.DATASETS
DIAGNOSTIC_EPOCHS = base.DIAGNOSTIC_EPOCHS
THREAD_KEYS = base.THREAD_KEYS
CODE = (
    'collab/neuro_tf_kd.py',
    'experiments/bidir/neuro_tf_probe_protocol.py',
    'experiments/bidir/run_neuro_tf_probe.py',
    'experiments/bidir/queue_neuro_tf_probe.py',
    'tests/test_neuro_tf_kd.py',
)
DECISION = (
    'Fast 27-job (seed 666) probe of 100% unified black-box NeuroTF-KD across '
    'IFNet/001, EEGNet/001, and ADFCNN/004. Zero hooks, zero if-arch branches, '
    'zero extra inference parameters. Distills Broadband + Spectral (Induced 8-30Hz '
    '/ Evoked 0.5-8Hz Prichard-Theiler surrogates) + 4 Chronological Window surrogates.'
)


def read(path):
    return json.loads(Path(path).read_text())


def ref_key(pair, dataset, subject, seed):
    return base.ref_key(pair, dataset, subject, seed)


def metrics(y, pred):
    return base.metrics(y, pred)


def prediction(path, name):
    return base.prediction(path, name)


def job(pair, dataset, arm, subject, seed, parity=False):
    if ((pair, dataset) not in CASES or arm not in ARMS
            or subject not in range(DATASETS[dataset]) or seed not in SEEDS
            or (parity and (subject, seed) != (0, 666))):
        raise ValueError(f'Outside authorized NeuroTF probe matrix: {pair}, {dataset}, {arm}, s{subject}, seed{seed}')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=bool(parity))


def all_jobs(cases=None):
    chosen = CASES if cases is None else tuple(cases)
    return [
        job(pair, ds, 'neuro_tf_kd', s, z)
        for pair, ds in chosen
        for s in range(DATASETS[ds])
        for z in SEEDS
    ]


def parity_jobs():
    return [job(pair, ds, 'neuro_tf_kd', 0, 666, parity=True) for pair, ds in CASES]


def folder(spec):
    return (ROOT / ('parity' if spec['parity'] else 'runs')
            / spec['pair'] / spec['dataset'] / spec['arm']
            / f's{spec["subject"]}_seed{spec["seed"]}')


def module_spec(arm='neuro_tf_kd', parity=False):
    if arm != 'neuro_tf_kd':
        raise ValueError(f'Unknown arm: {arm}')
    return dict(
        kd_weight=0.0 if parity else 0.5,
        warmup_epochs=10,
        ramp_epochs=10,
        temperature=4.0,
        use_entropy_gate=True,
        w_broad=1.0 / 3.0,
        w_spec=1.0 / 3.0,
        w_temp=1.0 / 3.0,
        num_windows=4,
        duration_sec=4.0,
        evoked_band_hz=[0.5, 8.0],
        induced_band_hz=[8.0, 30.0],
        surrogate_seed_offset=930007,
        eval_surrogate_k=4,
    )


def expected_module(frozen, spec):
    mod = dict(frozen['arms'][spec['arm']])
    if spec['parity']:
        mod['kd_weight'] = 0.0
    return mod


def _baseline_records(all45_frozen):
    baselines = {}
    for pair, ds in CASES:
        for s in range(DATASETS[ds]):
            for z in SEEDS:
                k = ref_key(pair, ds, s, z)
                row = {}
                for arm in base.ARMS:
                    spec = base.job(pair, ds, arm, s, z)
                    rec = base.reuse_record(all45_frozen, spec)
                    path = Path(rec['path']) if rec is not None else (base.folder(spec) / 'evaluation.json')
                    if not path.exists():
                        raise FileNotFoundError(f'Missing completed all45 baseline: {path}')
                    row[arm] = base.source_record(path)
                baselines[k] = row
    return baselines


def prepare():
    all45_path = base.ROOT / 'frozen.json'
    all45 = read(all45_path)
    protocol = all45['protocol']
    refs = {}
    for pair, ds in CASES:
        for s in range(DATASETS[ds]):
            for z in SEEDS:
                k = ref_key(pair, ds, s, z)
                ce_pair = deepcopy(all45['references'][k]['ce'])
                for rec in ce_pair.values():
                    base.verify_record(rec)
                refs[k] = dict(ce=ce_pair)
    baselines = _baseline_records(all45)
    dep_files = set(CODE) | {
        'collab/window_class_cam_kd.py',
        'collab/direct_fc_kd.py',
        'experiments/bidir/fixed_fewshot.py',
        'experiments/bidir/ce_rng_replay.py',
    }
    frozen = dict(
        schema='neuro_tf_probe_v1',
        decision=DECISION,
        protocol=protocol,
        protocol_sha256=f.sha(f.PROTOCOL),
        all45_frozen_sha256=f.sha(all45_path),
        cases=[list(c) for c in CASES],
        seeds=list(SEEDS),
        arms={arm: module_spec(arm) for arm in ARMS},
        code={path: f.sha(f.ROOT / path) for path in sorted(dep_files)},
        references=refs,
        baselines=baselines,
    )
    path = ROOT / 'frozen.json'
    if path.exists():
        existing = read(path)
        if existing != frozen:
            raise ValueError('Existing NeuroTF probe frozen.json differs from current configuration')
        return existing
    f.write_json(path, frozen)
    return frozen


def verify_frozen(frozen):
    if frozen.get('schema') != 'neuro_tf_probe_v1':
        raise ValueError('Unexpected NeuroTF probe schema')
    if f.sha(f.PROTOCOL) != frozen['protocol_sha256']:
        raise ValueError('Fixed few-shot protocol changed')
    for path, digest in frozen['code'].items():
        if f.sha(f.ROOT / path) != digest:
            raise ValueError(f'Frozen NeuroTF probe code changed: {path}')
    return True


def frozen_hash(frozen):
    return f.digest(frozen)


def validate_result(frozen, spec):
    out = folder(spec)
    ev = read(out / 'evaluation.json')
    names = spec['pair'].split('_')
    module = expected_module(frozen, spec)
    if ev.get('job') != spec or ev.get('module') != module:
        raise ValueError('Job or module metadata mismatch')
    if ev.get('epochs') != 100 or ev.get('evaluation_scope') != 'test':
        raise ValueError('Invalid epochs or evaluation scope')

    ident = ev['identity']
    if ident.get('frozen_sha256') != frozen_hash(frozen):
        raise ValueError('Frozen hash mismatch')
    if ident.get('CPU_threads') != 1 or ident.get('interop_threads') != 1 or ident.get('dataloader_workers') != 0:
        raise ValueError('Thread/worker policy violated')
    if ident.get('effective_nice') != 10:
        raise ValueError('effective_nice != 10')
    if ident.get('environment', {}).get('torch') != '2.1.0+cu118':
        raise ValueError('Retained PyTorch 2.1.0+cu118 required')

    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce']
    for name in names:
        validate_initial_trace(ident['initial'][name], name, refs[name])

    arch = ev.get('architecture', {})
    if arch.get('auxiliary_parameters') != 0 or arch.get('student_hooks') != 0 or arch.get('teacher_hooks') != 0:
        raise ValueError('NeuroTF-KD must have 0 auxiliary parameters and 0 hooks')

    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        uids, y = z['uids'].astype(str), z['y']
        for name in names:
            pred = z[name]
            ref_u, ref_y, ref_p = prediction(refs[name]['path'], name)
            if not np.array_equal(uids, ref_u) or not np.array_equal(y, ref_y):
                raise ValueError(f'Test UID/label mismatch for {name}')
            if metrics(y, pred) != ev['models'][name]['broadband']:
                raise ValueError(f'Metric mismatch for {name}')
            if spec['parity'] and int(np.count_nonzero(pred != ref_p)) != 0:
                raise ValueError(f'Zero-KD parity failed for {name}: differing predictions')
    return ev


def validate_job(frozen, spec):
    out = folder(spec)
    comp = out / 'completion.json'
    if not (comp.exists() and (out / 'evaluation.json').exists() and (out / 'predictions.npz').exists()):
        return False
    try:
        c = read(comp)
        if c.get('job') != spec:
            return False
        if c.get('evaluation_sha256') != f.sha(out / 'evaluation.json'):
            return False
        if c.get('predictions_sha256') != f.sha(out / 'predictions.npz'):
            return False
        validate_result(frozen, spec)
        return True
    except Exception:
        return False
