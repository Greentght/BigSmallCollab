"""Frozen 6-cell Route B Envelope-WCC pilot protocol."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import numpy as np

from experiments.bidir import all45_nocam_vs_kd_protocol as base
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/env_wcc_pilot_v1')
REPORT = require_report_output(REPORTS_ROOT / 'env_wcc_pilot_v1/summary.json').parent

CASES = (
    ('cbramod_eegnet', 'BNCI2014001'),
    ('cbramod_adfcnn', 'BNCI2014004'),
    ('cbramod_adfcnn', 'BNCI2014001'),
    ('cbramod_eegnet', 'BNCI2015001'),
    ('cbramod_ifnet', 'BNCI2014001'),
    ('cbramod_ifnet', 'BNCI2014001-4'),
)
ARMS = ('env_wcc',)
SEEDS = base.SEEDS
DATASETS = base.DATASETS
DIAGNOSTIC_EPOCHS = base.DIAGNOSTIC_EPOCHS
THREAD_KEYS = base.THREAD_KEYS
CODE = (
    'collab/envelope_wcc.py',
    'experiments/bidir/env_wcc_pilot_protocol.py',
    'experiments/bidir/run_env_wcc_pilot.py',
    'experiments/bidir/queue_env_wcc_pilot.py',
    'tests/test_envelope_wcc.py',
)
DECISION = (
    'Fixed pre-registered Route B Envelope-WCC pilot (no test-based tuning). '
    'Extracts Nyquist-preserving 4-window Dual-Moment Envelopes [Mean, LogPower] with '
    'shared BatchNorm1d + Conv1d(D_env, K, 1) under pure 4-window WCC KL. '
    'Reports BOTH Main-only (0 extra params/FLOPs) and tiny-bypass Dual / Cal-Scaled Dual '
    '(beta computed strictly on calibration split, zero test leakage) transparently.'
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
        raise ValueError(f'Outside authorized Env-WCC pilot matrix: {pair}, {dataset}, {arm}, s{subject}, seed{seed}')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=bool(parity))


def all_jobs(cases=None):
    chosen_cases = CASES if cases is None else tuple(cases)
    return [
        job(pair, ds, 'env_wcc', s, z)
        for pair, ds in chosen_cases
        for s in range(DATASETS[ds])
        for z in SEEDS
    ]


def parity_jobs():
    reps = (
        ('cbramod_ifnet', 'BNCI2014001'),
        ('cbramod_eegnet', 'BNCI2014001'),
        ('cbramod_adfcnn', 'BNCI2014004'),
    )
    return [job(pair, ds, 'env_wcc', 0, 666, parity=True) for pair, ds in reps]


def folder(spec):
    return (ROOT / ('parity' if spec['parity'] else 'runs')
            / spec['pair'] / spec['dataset'] / spec['arm']
            / f's{spec["subject"]}_seed{spec["seed"]}')


def module_spec(arm='env_wcc', parity=False):
    if arm != 'env_wcc':
        raise ValueError(f'Unknown arm: {arm}')
    return dict(
        kd_weight=0.0 if parity else 0.5,
        warmup_epochs=10,
        ramp_epochs=10,
        temperature=4.0,
        use_entropy_gate=True,
        aux_ce_weight=0.0,
        head_seed_offset=910007,
        alpha=0.5,
        target_steps=4,
        envelope_eps=1e-4,
        probe_lr=0.001,
        probe_wd=0.01,
        probe_clip=1.0,
        probe_head_seed_offset=920003,
        probe_scheduler='epoch_cosine',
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
        'collab/all45_nocam_vs_kd.py',
        'collab/window_class_cam_kd.py',
        'collab/direct_fc_kd.py',
        'experiments/bidir/fixed_fewshot.py',
        'experiments/bidir/ce_rng_replay.py',
        'experiments/bidir/wcc_no_cam_validation.py',
        'experiments/storage.py',
    }
    for n in ('cbramod', 'ifnet', 'eegnet', 'adfcnn'):
        dep_files.update(str(x.relative_to(f.ROOT)) for x in (f.ROOT / 'models' / n).rglob('*.py'))
    weights = {k: v for k, v in all45['weights'].items() if Path(v['path']).exists()}
    frozen = dict(
        experiment='env_wcc_pilot_v1',
        cases=[list(c) for c in CASES],
        arms={arm: module_spec(arm, parity=False) for arm in ARMS},
        protocol=protocol,
        decision=DECISION,
        all45_frozen_path=str(all45_path),
        all45_frozen_sha256=f.sha(all45_path),
        references=refs,
        baselines=baselines,
        code_sha256={rel: f.sha(f.ROOT / rel) for rel in sorted(dep_files)},
        weights=weights,
        total_jobs=len(all_jobs()),
        parity_jobs=len(parity_jobs()),
    )
    path = ROOT / 'frozen.json'
    if path.exists():
        existing = read(path)
        verify_frozen(existing)
        return existing
    f.write_json(path, frozen)
    return frozen


_FROZEN_HASH_CACHE = {}


def frozen_hash(frozen):
    key = id(frozen)
    if key not in _FROZEN_HASH_CACHE:
        _FROZEN_HASH_CACHE[key] = (frozen, f.digest(frozen))
    return _FROZEN_HASH_CACHE[key][1]


def verify_frozen(frozen):
    for rel, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / rel) != expected:
            raise ValueError(f'Frozen Env-WCC dependency changed: {rel}')
    for rec in frozen['weights'].values():
        st = Path(rec['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (rec['bytes'], rec['mtime_ns']):
            raise ValueError(f'Official pretrained weight changed: {rec["path"]}')


def validate_result(frozen, spec):
    if spec != job(**spec):
        raise ValueError('Invalid Env-WCC pilot job')
    path = folder(spec) / 'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec
            or doc['epochs'] != 100
            or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec)
            or ident['module'] != doc['module']
            or ident['frozen_sha256'] != frozen_hash(frozen)
            or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_env_wcc_pilot.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['effective_nice'] != 10
            or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')):
        raise ValueError('Env-WCC job identity/resource mismatch')

    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce']
    for i, n in enumerate(spec['pair'].split('_')):
        ref = refs[n]
        base.verify_record(ref)
        if ident['parameters'][n] != ref['parameters']:
            raise ValueError('Native CE recipe mismatch')
        for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if ident[k] != ref['identity'][k]:
                raise ValueError('Source/split mismatch')
        validate_initial_trace(ident['initial'][n], n, ref)
        u, y, pred = prediction(path, n)
        a, b, baseline = prediction(ref['path'], n)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Ordered test predictions mismatch')
        measured = metrics(y, pred)
        differing = int(np.count_nonzero(pred != baseline))
        if (measured != {k: doc['models'][n][k] for k in measured}
                or doc['verification'][n] != dict(
                    differing_predictions_vs_ce=differing,
                    delta_vs_ce=measured['accuracy'] - metrics(y, baseline)['accuracy'])):
            raise ValueError('Metric/parity evidence mismatch')
        if (i == 0 or spec['parity']) and differing:
            raise ValueError(f'Teacher/zero-KD native predictions left frozen CE ({n}: {differing})')

    if not doc['architecture']['rng_unchanged_by_head_initialization']:
        raise ValueError('Head initialization changed native RNG')

    with np.load(path.with_name('predictions.npz'), allow_pickle=False) as z:
        s = spec['pair'].split('_')[1]
        for head_key in ('env', 'dual', 'cal_dual'):
            if metrics(z['y'], z[s + '_' + head_key]) != doc['models'][s][head_key]:
                raise ValueError(f'Metric mismatch for {head_key}')
        if float((z[s] == z[s + '_env']).mean() * 100.0) != doc['models'][s]['agree']:
            raise ValueError('Agreement mismatch')
    if [d['epoch'] for d in doc['diagnostics']] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError('Missing calibration diagnostics')
    return doc


def validate_job(frozen, spec):
    path = folder(spec) / 'evaluation.json'
    completion = path.with_name('completion.json')
    if not completion.exists():
        if path.exists():
            raise ValueError(f'Evaluation without completion: {path}')
        return False
    if read(completion) != dict(
        evaluation_sha256=f.sha(path),
        predictions_sha256=f.sha(path.with_name('predictions.npz')),
        job=spec,
    ):
        raise ValueError('Completion hash mismatch')
    validate_result(frozen, spec)
    path.with_name('training_state.pt').unlink(missing_ok=True)
    return True
