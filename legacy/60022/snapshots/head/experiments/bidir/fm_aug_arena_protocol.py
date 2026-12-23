"""Frozen 3-route x 7-arm Large-Model Augmentation Arena protocol (seed 666)."""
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

ROOT = require_external_output(RESULTS_ROOT / 'bidir/fm_aug_arena_v1')
REPORT = require_report_output(REPORTS_ROOT / 'fm_aug_arena_v1/summary.json').parent

CASES = ntf.CASES
SEEDS = (666,)
DATASETS = base.DATASETS
THREAD_KEYS = base.THREAD_KEYS
ARMS = (
    'c1_rand_aug',
    'c1_blind_hard_aug',
    'r1_fm_hard_aug',
    'c2_mask_zero',
    'r2_mae_recon',
    'c3_lin_mixup',
    'r3_fm_mixup',
)
CODE = (
    'collab/fm_aug_arena.py',
    'collab/neuro_tf_kd.py',
    'experiments/bidir/fm_aug_arena_protocol.py',
    'experiments/bidir/run_fm_aug_arena.py',
    'experiments/bidir/queue_fm_aug_arena.py',
    'tests/test_fm_aug_arena.py',
)
DECISION = (
    '3-route Large-Model-Driven EEG Data Augmentation Arena (seed 666, 3 decisive cells, '
    '0 student hooks, 0 extra inference params/FLOPs). Every route is evaluated strictly '
    'against its exact matched no-teacher control on identical initial weights & splits: '
    'Route 1 (r1_fm_hard_aug vs c1_rand_aug & c1_blind_hard_aug), '
    'Route 2 (r2_mae_recon vs c2_mask_zero), '
    'Route 3 (r3_fm_mixup vs c3_lin_mixup).'
)


def read(path):
    return json.loads(Path(path).read_text())


def ref_key(pair, dataset, subject, seed):
    return base.ref_key(pair, dataset, subject, seed)


def metrics(y, pred):
    return base.metrics(y, pred)


def prediction(path, name):
    return base.prediction(path, name)


def job(pair, dataset, subject, seed):
    if (pair, dataset) not in CASES or subject not in range(DATASETS[dataset]) or seed not in SEEDS:
        raise ValueError(f'Invalid arena job: {pair}, {dataset}, s{subject}, seed{seed}')
    return dict(pair=pair, dataset=dataset, subject=subject, seed=seed)


def all_jobs(cases=None):
    chosen = CASES if cases is None else tuple(cases)
    return [
        job(pair, ds, s, z)
        for pair, ds in chosen
        for s in range(DATASETS[ds])
        for z in SEEDS
    ]


def folder(spec):
    return ROOT / 'runs' / spec['pair'] / spec['dataset'] / f's{spec["subject"]}_seed{spec["seed"]}'


def arena_config():
    return dict(
        arms=list(ARMS),
        r1_bank_size=32,
        r1_sample_m=8,
        r1_safe_fraction=0.5,
        r1_teacher_temp=4.0,
        r2_num_copies=16,
        r2_mask_ratio=0.25,
        r2_operating_std=0.1,
        r3_mixup_alpha=0.4,
        r3_temperature=4.0,
        r3_use_entropy_gate=True,
        aug_loss_weight=0.5,
        seed_offset=950007,
    )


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
        schema='fm_aug_arena_v1',
        decision=DECISION,
        protocol=protocol,
        protocol_sha256=f.sha(f.PROTOCOL),
        cases=[list(c) for c in CASES],
        seeds=list(SEEDS),
        config=arena_config(),
        code={path: f.sha(f.ROOT / path) for path in sorted(dep_files)},
        references=refs,
        baselines=ntf_frozen['baselines'],
    )
    path = ROOT / 'frozen.json'
    if path.exists():
        existing = read(path)
        if existing != frozen:
            raise ValueError('Existing fm_aug_arena_v1 frozen.json differs from current config')
        return existing
    f.write_json(path, frozen)
    return frozen


def verify_frozen(frozen):
    if frozen.get('schema') != 'fm_aug_arena_v1':
        raise ValueError('Unexpected arena schema')
    for path, digest in frozen['code'].items():
        if f.sha(f.ROOT / path) != digest:
            raise ValueError(f'Frozen arena code changed: {path}')
    return True


def frozen_hash(frozen):
    return f.digest(frozen)


def validate_result(frozen, spec):
    out = folder(spec)
    ev = read(out / 'evaluation.json')
    t_name, s_name = spec['pair'].split('_')
    if ev.get('job') != spec or ev.get('config') != frozen['config']:
        raise ValueError('Job/config mismatch')
    ident = ev['identity']
    if ident.get('frozen_sha256') != frozen_hash(frozen):
        raise ValueError('Frozen hash mismatch')
    if ident.get('CPU_threads') != 1 or ident.get('interop_threads') != 1 or ident.get('dataloader_workers') != 0:
        raise ValueError('Thread/worker policy violated')
    if ident.get('effective_nice') != 10:
        raise ValueError('effective_nice != 10')

    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce']
    validate_initial_trace(ident['initial'][t_name], t_name, refs[t_name])
    validate_initial_trace(ident['initial'][s_name], s_name, refs[s_name])

    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        uids, y = z['uids'].astype(str), z['y']
        ref_u, ref_y, ref_tp = prediction(refs[t_name]['path'], t_name)
        if not np.array_equal(uids, ref_u) or not np.array_equal(y, ref_y):
            raise ValueError('UID/label mismatch')
        if int(np.count_nonzero(z[t_name] != ref_tp)) != 0:
            raise ValueError('Teacher CE parity broken')
        for arm in ARMS:
            pred = z[arm]
            if metrics(y, pred) != ev['arms'][arm]['metrics']:
                raise ValueError(f'Metric mismatch for {arm}')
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
