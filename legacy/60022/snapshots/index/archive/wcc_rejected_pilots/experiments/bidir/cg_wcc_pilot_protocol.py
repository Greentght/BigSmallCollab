"""Frozen 6-cell Coherence-Gated WCC (CG-WCC) V2 pilot protocol."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import numpy as np

from experiments.bidir import all45_nocam_vs_kd_protocol as base
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/cg_wcc_pilot_v1')
REPORT = require_report_output(REPORTS_ROOT / 'cg_wcc_pilot_v1/summary.json').parent

# Six decisive cells spanning all 3 student architectures + both failure & win regimes:
# 1) EEGNet/001 (WCC collapse, rho~0.26)
# 2) ADFCNN/004 (WCC negative transfer below CE, rho~0.28)
# 3) ADFCNN/001 (ADFCNN borderline, rho~0.41)
# 4) IFNet/001 (IFNet strong WCC win guard, rho~0.98)
# 5) IFNet/001-4 (IFNet weak-teacher-surpass guard, rho~0.72)
# 6) EEGNet/2015001 (WCC EEGNet win guard, rho~0.40)
CASES = (
    ('cbramod_eegnet', 'BNCI2014001'),
    ('cbramod_adfcnn', 'BNCI2014004'),
    ('cbramod_adfcnn', 'BNCI2014001'),
    ('cbramod_ifnet', 'BNCI2014001'),
    ('cbramod_ifnet', 'BNCI2014001-4'),
    ('cbramod_eegnet', 'BNCI2015001'),
)
ARMS = ('cg_wcc_folded',)
SEEDS = base.SEEDS
DATASETS = base.DATASETS
DIAGNOSTIC_EPOCHS = base.DIAGNOSTIC_EPOCHS
THREAD_KEYS = base.THREAD_KEYS
CODE = (
    'collab/coherence_gated_wcc.py',
    'experiments/bidir/cg_wcc_pilot_protocol.py',
    'experiments/bidir/run_cg_wcc_pilot.py',
    'experiments/bidir/queue_cg_wcc_pilot.py',
    'tests/test_coherence_gated_wcc.py',
)
DECISION = (
    'Fixed pre-registered V2 Coherence-Gated WCC (CG-WCC); zero architecture if/else, '
    'zero test-based tuning, unsupervised epoch-10 calibration coherence gate gamma=sigmoid((rho_DC-0.5)/0.1). '
    'Paired subject deltas average seeds 666/667/668 first; unadjusted two-sided t 95% CI. '
    'Retain if CG-WCC recovers EEGNet/001 & ADFCNN/004 cleanly while preserving IFNet/001 & 001-4 '
    'and maintaining exact <1e-4 zero-overhead linear folding across all 3 student architectures.'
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
        raise ValueError(f'Outside authorized CG-WCC pilot matrix: {pair}, {dataset}, {arm}, s{subject}, seed{seed}')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=bool(parity))


def all_jobs(arms=None, cases=None):
    chosen_arms = ARMS if arms is None else tuple(arms)
    chosen_cases = CASES if cases is None else tuple(cases)
    return [
        job(pair, ds, arm, s, z)
        for pair, ds in chosen_cases
        for arm in chosen_arms
        for s in range(DATASETS[ds])
        for z in SEEDS
    ]


def parity_jobs():
    reps = (
        ('cbramod_ifnet', 'BNCI2014001'),
        ('cbramod_eegnet', 'BNCI2014001'),
        ('cbramod_adfcnn', 'BNCI2014004'),
    )
    return [job(pair, ds, 'cg_wcc_folded', 0, 666, parity=True) for pair, ds in reps]


def folder(spec):
    return (ROOT / ('parity' if spec['parity'] else 'runs')
            / spec['pair'] / spec['dataset'] / spec['arm']
            / f's{spec["subject"]}_seed{spec["seed"]}')


def module_spec(arm, parity=False):
    if arm != 'cg_wcc_folded':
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
        match_native_max_norm=True,
        gate_midpoint=0.5,
        gate_scale=0.1,
        gate_epoch=10,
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
        'collab/wcc_basis.py',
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
        experiment='cg_wcc_pilot_v1',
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


def _allowed_hashes(frozen, rel):
    allowed = {frozen['code_sha256'][rel]}
    amend_path = ROOT / 'folding_tie_amendment.json'
    if amend_path.exists():
        amend = read(amend_path)
        if amend.get('frozen_sha256') != frozen_hash(frozen):
            raise ValueError('Amendment frozen_sha256 mismatch')
        extra = amend.get('allowed_code_sha256', {}).get(rel, [])
        allowed.update(extra)
    return allowed


def verify_frozen(frozen):
    for rel in frozen['code_sha256']:
        if f.sha(f.ROOT / rel) not in _allowed_hashes(frozen, rel):
            raise ValueError(f'Frozen CG-WCC dependency changed: {rel}')
    for rec in frozen['weights'].values():
        st = Path(rec['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (rec['bytes'], rec['mtime_ns']):
            raise ValueError(f'Official pretrained weight changed: {rec["path"]}')


def validate_result(frozen, spec):
    if spec != job(**spec):
        raise ValueError('Invalid CG-WCC pilot job')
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
            or ident['runner_sha256'] not in _allowed_hashes(frozen, 'experiments/bidir/run_cg_wcc_pilot.py')
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['effective_nice'] != 10
            or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')):
        raise ValueError('CG-WCC job identity/resource mismatch')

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

    r = doc['reparameterization']
    tie_ok = r['differing_predictions'] == 0 or (
        r.get('max_differing_tie_margin', 1.0) < 1e-4 and r['max_abs_logit_diff'] < 1e-4
    )
    if (r['alpha'] != 0.5
            or not 0.0 <= r['max_abs_logit_diff'] < 1e-4
            or not tie_ok
            or r['extra_parameters'] != 0
            or r['extra_inference_flops'] != 0
            or r['hooks'] != 0
            or r['native_parameters'] != r['folded_parameters']
            or not r['native_module_types_preserved']
            or not 0.0 <= r['max_abs_native_output_diff'] < 1e-4):
        raise ValueError(f'Literal folding verification failed: {r}')

    with np.load(path.with_name('predictions.npz'), allow_pickle=False) as z:
        s = spec['pair'].split('_')[1]
        n_diff = int(np.count_nonzero(z[s + '_folded'] != z[s + '_avg_head']))
        if n_diff != r['differing_predictions']:
            raise ValueError('Folded/ensemble prediction diff count mismatch')
        for head in ('aux', 'folded'):
            if metrics(z['y'], z[s + '_' + head]) != doc['models'][s][head]:
                raise ValueError('Auxiliary/folded metric mismatch')
        if float((z[s] == z[s + '_aux']).mean() * 100.0) != doc['models'][s]['agree']:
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
