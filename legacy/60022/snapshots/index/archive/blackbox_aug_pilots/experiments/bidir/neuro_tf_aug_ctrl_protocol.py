"""No-teacher pure data-augmentation control (Aug-CE) vs NeuroTF-KD on seed 666."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import numpy as np

from experiments.bidir import all45_nocam_vs_kd_protocol as base
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import neuro_tf_probe_protocol as ntf
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/neuro_tf_aug_ctrl_v1')
REPORT = require_report_output(REPORTS_ROOT / 'neuro_tf_aug_ctrl_v1/summary.json').parent

CASES = ntf.CASES
ARMS = ('aug_ce_matched', 'aug_ce_full')
SEEDS = (666,)
DATASETS = base.DATASETS
THREAD_KEYS = base.THREAD_KEYS
CODE = (
    'collab/neuro_tf_kd.py',
    'experiments/bidir/neuro_tf_aug_ctrl_protocol.py',
    'experiments/bidir/run_neuro_tf_aug_ctrl.py',
    'experiments/bidir/queue_neuro_tf_aug_ctrl.py',
)
DECISION = (
    'No-teacher pure data-augmentation falsification test against NeuroTF-KD on seed 666. '
    'Uses the EXACT same 6 Prichard-Theiler spectral/temporal surrogate views and BN protection '
    'as NeuroTF-KD, trained strictly with ground-truth hard labels y (ZERO teacher): '
    '(1) aug_ce_matched: identical warmup=10/ramp=10/weight=0.5 schedule; '
    '(2) aug_ce_full: full-strength pure data augmentation from epoch 1 (equal weight on all 7 views).'
)


def read(path):
    return json.loads(Path(path).read_text())


def ref_key(pair, dataset, subject, seed):
    return base.ref_key(pair, dataset, subject, seed)


def metrics(y, pred):
    return base.metrics(y, pred)


def prediction(path, name):
    return base.prediction(path, name)


def job(pair, dataset, arm, subject, seed):
    if ((pair, dataset) not in CASES or arm not in ARMS
            or subject not in range(DATASETS[dataset]) or seed not in SEEDS):
        raise ValueError(f'Invalid Aug-CE control spec: {pair}, {dataset}, {arm}, s{subject}, seed{seed}')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed)


def all_jobs(arm=None, cases=None):
    chosen_arms = ARMS if arm is None else (arm,)
    chosen_cases = CASES if cases is None else tuple(cases)
    return [
        job(pair, ds, a, s, z)
        for a in chosen_arms
        for pair, ds in chosen_cases
        for s in range(DATASETS[ds])
        for z in SEEDS
    ]


def folder(spec):
    return (ROOT / 'runs' / spec['pair'] / spec['dataset'] / spec['arm']
            / f's{spec["subject"]}_seed{spec["seed"]}')


def module_spec(arm):
    if arm == 'aug_ce_matched':
        return dict(
            arm=arm,
            teacher_used=False,
            aug_weight=0.5,
            warmup_epochs=10,
            ramp_epochs=10,
            mode='matched_schedule',
            num_windows=4,
            duration_sec=4.0,
            evoked_band_hz=[0.5, 8.0],
            induced_band_hz=[8.0, 30.0],
            surrogate_seed_offset=930007,
        )
    if arm == 'aug_ce_full':
        return dict(
            arm=arm,
            teacher_used=False,
            aug_weight=1.0,
            warmup_epochs=0,
            ramp_epochs=0,
            mode='equal_7views',
            num_windows=4,
            duration_sec=4.0,
            evoked_band_hz=[0.5, 8.0],
            induced_band_hz=[8.0, 30.0],
            surrogate_seed_offset=930007,
        )
    raise ValueError(f'Unknown arm: {arm}')


def prepare():
    all45_path = base.ROOT / 'frozen.json'
    all45 = read(all45_path)
    ntf_frozen = read(ntf.ROOT / 'frozen.json')
    protocol = all45['protocol']
    refs = {}
    for pair, ds in CASES:
        for s in range(DATASETS[ds]):
            for z in SEEDS:
                k = ref_key(pair, ds, s, z)
                refs[k] = dict(ce=deepcopy(all45['references'][k]['ce']))
    dep_files = set(CODE) | {
        'experiments/bidir/fixed_fewshot.py',
        'experiments/bidir/ce_rng_replay.py',
    }
    frozen = dict(
        schema='neuro_tf_aug_ctrl_v1',
        decision=DECISION,
        protocol=protocol,
        protocol_sha256=f.sha(f.PROTOCOL),
        ntf_frozen_sha256=ntf.frozen_hash(ntf_frozen),
        cases=[list(c) for c in CASES],
        seeds=list(SEEDS),
        arms={arm: module_spec(arm) for arm in ARMS},
        code={path: f.sha(f.ROOT / path) for path in sorted(dep_files)},
        references=refs,
        baselines=ntf_frozen['baselines'],
    )
    path = ROOT / 'frozen.json'
    if path.exists():
        existing = read(path)
        if existing != frozen:
            raise ValueError('Existing Aug-CE control frozen.json differs from current configuration')
        return existing
    f.write_json(path, frozen)
    return frozen


def verify_frozen(frozen):
    if frozen.get('schema') != 'neuro_tf_aug_ctrl_v1':
        raise ValueError('Unexpected Aug-CE schema')
    for path, digest in frozen['code'].items():
        if f.sha(f.ROOT / path) != digest:
            raise ValueError(f'Frozen Aug-CE code changed: {path}')
    return True


def frozen_hash(frozen):
    return f.digest(frozen)


def validate_result(frozen, spec):
    out = folder(spec)
    ev = read(out / 'evaluation.json')
    s_name = spec['pair'].split('_')[1]
    if ev.get('job') != spec or ev.get('module') != frozen['arms'][spec['arm']]:
        raise ValueError('Job/module mismatch')
    ident = ev['identity']
    if ident.get('frozen_sha256') != frozen_hash(frozen):
        raise ValueError('Frozen hash mismatch')
    if ident.get('CPU_threads') != 1 or ident.get('interop_threads') != 1 or ident.get('dataloader_workers') != 0:
        raise ValueError('Thread/worker policy violated')
    if ident.get('effective_nice') != 10:
        raise ValueError('effective_nice != 10')

    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce']
    validate_initial_trace(ident['initial'][s_name], s_name, refs[s_name])

    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        uids, y, pred = z['uids'].astype(str), z['y'], z[s_name]
        ref_u, ref_y, _ = prediction(refs[s_name]['path'], s_name)
        if not np.array_equal(uids, ref_u) or not np.array_equal(y, ref_y):
            raise ValueError('UID/label mismatch')
        if metrics(y, pred) != ev['models'][s_name]['broadband']:
            raise ValueError('Metric mismatch')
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
