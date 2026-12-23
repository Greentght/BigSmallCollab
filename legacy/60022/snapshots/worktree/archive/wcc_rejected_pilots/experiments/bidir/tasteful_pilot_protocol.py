"""Frozen CBraMod + TASTEFUL two-level alignment pilot protocol and validators."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from experiments.bidir import all45_nocam_vs_kd_protocol as old
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.all45_nocam_vs_kd_protocol import (
    DIAGNOSTIC_EPOCHS,
    THREAD_KEYS,
    frozen_hash,
    metrics,
    prediction,
    read,
    ref_key,
    source_record,
    verify_record,
)
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import (
    REPORTS_ROOT,
    RESULTS_ROOT,
    require_external_output,
    require_report_output,
)

ROOT = require_external_output(RESULTS_ROOT / 'bidir/tasteful_two_level_pilot_v1')
REPORT = require_report_output(REPORTS_ROOT / 'tasteful_two_level_pilot_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/tasteful_two_level_pilot_v1.yaml'

DATASET = 'BNCI2014001'
CASES = (
    ('cbramod_eegnet', DATASET),
    ('cbramod_ifnet', DATASET),
    ('cbramod_adfcnn', DATASET),
)
SUBJECTS = tuple(range(9))
SEEDS = (666, 667, 668)

ARMS = (
    'l1_l2_real',
    'l2_attn_real',
    'l1_feat_real',
    'l2_attn_uniform',
    'l1_l2_shuffled',
)
REAL_ARMS = ARMS[:3]
CONTROL_ARMS = ARMS[3:]

ARM_SPECS = {
    'l1_l2_real': dict(lambda_feat=0.5, lambda_space=0.5, lambda_time=0.5, target_mode='real'),
    'l2_attn_real': dict(lambda_feat=0.0, lambda_space=0.5, lambda_time=0.5, target_mode='real'),
    'l1_feat_real': dict(lambda_feat=0.5, lambda_space=0.0, lambda_time=0.0, target_mode='real'),
    'l2_attn_uniform': dict(lambda_feat=0.0, lambda_space=0.5, lambda_time=0.5, target_mode='uniform'),
    'l1_l2_shuffled': dict(lambda_feat=0.5, lambda_space=0.5, lambda_time=0.5, target_mode='shuffled'),
}

TASTEFUL_DEFAULTS = dict(
    q_dim=40,
    num_heads=8,
    num_prompts=5,
    pos_interval=4,
    init_values=0.1,
    dropout=0.1,
    probe_epochs=50,
    probe_batch_size=16,
    probe_lr=0.001,
    probe_wd=0.01,
    probe_clip=1.0,
    probe_seed_offset=930011,
)

STUDENT_MODULE_DEFAULTS = dict(
    warmup_epochs=10,
    ramp_epochs=10,
    tau_s=1.0,
    tau_t=1.0,
    hidden_dim=64,
    target_steps=4,
    use_entropy_gate=True,
    head_seed_offset=940019,
    aux_clip=1.0,
)

# Verified 22-channel order in /data1/llx/BNCI2014001/wide_fre_band/manifest.json
BNCI14001_CHANNELS = (
    'Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
    'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
    'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
    'P1', 'Pz', 'P2', 'POz',
)
CORE_MOTOR_ROI = ('C3', 'Cz', 'C4')
BROAD_MOTOR_ROI = ('C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4')
CORE_MOTOR_IDX = tuple(BNCI14001_CHANNELS.index(ch) for ch in CORE_MOTOR_ROI)
BROAD_MOTOR_IDX = tuple(BNCI14001_CHANNELS.index(ch) for ch in BROAD_MOTOR_ROI)

CODE = (
    'collab/tasteful_align.py',
    'configs/methods/tasteful_two_level_pilot_v1.yaml',
    'experiments/bidir/tasteful_pilot_protocol.py',
    'experiments/bidir/run_tasteful_pilot.py',
    'experiments/bidir/queue_tasteful_pilot.py',
    'experiments/bidir/report_tasteful_pilot.py',
    'tests/test_tasteful_align.py',
)

DECISION = (
    'Prespecified two-level one-way CBraMod+TASTEFUL alignment pilot on 22-channel BNCI2014001 '
    '(EEGNet, IFNet, ADFCNN; 9 subjects x 3 seeds; zero extra inference parameters/FLOPs). '
    'Retain a real arm in a cell if paired subject accuracy 95% t-CI lower bound > 0 against '
    'frozen Student CE AND against the matched fake-teacher control (l2_attn_uniform for L2; '
    'l1_l2_shuffled for L1+L2/L1). Upper CI < 0 supports removal; otherwise inconclusive.'
)


def stage1_job(subject: int, seed: int) -> dict:
    if subject not in SUBJECTS or seed not in SEEDS:
        raise ValueError(f'Invalid Stage 1 split: s{subject} seed{seed}')
    return dict(stage='stage1', dataset=DATASET, subject=int(subject), seed=int(seed))


def stage2_job(pair: str, dataset: str, arm: str, subject: int, seed: int, parity: bool = False) -> dict:
    if ((pair, dataset) not in CASES or arm not in ARMS or subject not in SUBJECTS
            or seed not in SEEDS or (parity and (subject, seed, arm) != (0, 666, 'l1_l2_real'))):
        raise ValueError(f'Outside authorized pilot grid: {pair} {dataset} {arm} s{subject} seed{seed} parity={parity}')
    return dict(
        stage='stage2', pair=pair, dataset=dataset, arm=arm,
        subject=int(subject), seed=int(seed), parity=bool(parity),
    )


def all_stage1_jobs() -> list[dict]:
    return [stage1_job(s, z) for s in SUBJECTS for z in SEEDS]


def parity_jobs() -> list[dict]:
    return [stage2_job(pair, ds, 'l1_l2_real', 0, 666, True) for pair, ds in CASES]


def all_stage2_jobs() -> list[dict]:
    # Priority 1: real arms across all 3 students; Priority 2: fake-teacher controls.
    return [
        stage2_job(pair, ds, arm, s, z, False)
        for arms in (REAL_ARMS, CONTROL_ARMS)
        for pair, ds in CASES
        for s in SUBJECTS
        for z in SEEDS
        for arm in arms
    ]


def folder(spec: dict) -> Path:
    if spec['stage'] == 'stage1':
        return ROOT / 'teacher_targets' / spec['dataset'] / f's{spec["subject"]}_seed{spec["seed"]}'
    prefix = 'parity' if spec['parity'] else 'runs'
    return ROOT / prefix / spec['pair'] / spec['dataset'] / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}'


def teacher_target_folder(dataset: str, subject: int, seed: int) -> Path:
    return folder(stage1_job(subject, seed))


def expected_module(frozen: dict, spec: dict) -> dict:
    entry = frozen['parameters'][spec['dataset']][spec['pair']][spec['arm']]
    result = dict(entry['module'])
    if spec.get('parity'):
        result['lambda_feat'] = 0.0
        result['lambda_space'] = 0.0
        result['lambda_time'] = 0.0
    return result


def parameter_entries(anchor: dict) -> dict:
    # Teacher CE recipe for CBraMod on BNCI2014001 is identical across all three pairs.
    teacher_base = deepcopy(anchor['parameters'][DATASET]['cbramod_ifnet']['wcc_no_cam_folded']['teacher'])
    result = {
        'stage1_teacher': {
            DATASET: {
                'cbramod': dict(
                    teacher=teacher_base,
                    tasteful=deepcopy(TASTEFUL_DEFAULTS),
                    epochs=100,
                    seeds=list(SEEDS),
                )
            }
        },
        DATASET: {},
    }
    for pair, ds in CASES:
        base = anchor['parameters'][ds][pair]['wcc_no_cam_folded']
        if base['teacher'] != teacher_base:
            raise ValueError(f'CBraMod teacher CE recipe mismatch across pairs: {pair}')
        result[ds][pair] = {}
        for arm in ARMS:
            mod = dict(STUDENT_MODULE_DEFAULTS)
            mod.update(ARM_SPECS[arm])
            mod['q_dim'] = TASTEFUL_DEFAULTS['q_dim']
            result[ds][pair][arm] = dict(
                teacher=deepcopy(base['teacher']),
                student=deepcopy(base['student']),
                epochs=100,
                seeds=list(SEEDS),
                module=mod,
            )
    return result


def write_default_parameters() -> Path:
    anchor = read(old.ROOT / 'frozen.json')
    old.verify_frozen(anchor)
    entries = parameter_entries(anchor)
    header = '# Independent fixed recipes for CBraMod + TASTEFUL two-level alignment pilot.\n'
    PARAMETERS.parent.mkdir(parents=True, exist_ok=True)
    PARAMETERS.write_text(header + yaml.safe_dump(entries, sort_keys=False))
    return PARAMETERS


def prepare() -> dict:
    anchor = read(old.ROOT / 'frozen.json')
    old.verify_frozen(anchor)
    if not PARAMETERS.exists():
        write_default_parameters()
    params = f.parameter_yaml(PARAMETERS)
    if params != parameter_entries(anchor):
        raise ValueError('Independent fixed entries differ from frozen native CE recipes')

    refs = {}
    for pair, ds in CASES:
        for s in SUBJECTS:
            for z in SEEDS:
                key = ref_key(pair, ds, s, z)
                ce = deepcopy(anchor['references'][key]['ce'])
                for name, ref in ce.items():
                    verify_record(ref)
                    u, y, _ = prediction(ref['path'], name)
                    if len(set(u)) != len(u) or f.uid_hash(list(u)) != ref['identity']['test_uid_sha256']:
                        raise ValueError('Frozen CE ordered UID identity differs')
                baselines = {}
                for arm in old.ARMS:
                    spec = old.job(pair, ds, arm, s, z)
                    if not old.validate_job(anchor, spec):
                        raise ValueError('Missing audited all45 baseline: ' + str(spec))
                    reused = old.reuse_record(anchor, spec)
                    path = Path(reused['path']) if reused else old.folder(spec) / 'evaluation.json'
                    doc = verify_record(source_record(path))
                    student = pair.split('_')[1]
                    endpoint = student
                    if arm != 'direct_fc_kd_gated':
                        endpoint += '_reparam' if reused and arm == 'wcc_no_cam_folded' else '_folded'
                    baselines[arm] = dict(
                        source_record(path),
                        endpoint=endpoint,
                        identity_sha256=f.digest(doc['identity']),
                    )
                refs[key] = dict(ce=ce, baselines=baselines)

    deps = {r for r in anchor['code_sha256'] if 'all45' not in r and not r.startswith('tests/')}
    for r in deps:
        if f.sha(f.ROOT / r) != anchor['code_sha256'][r]:
            raise ValueError('Native dependency differs: ' + r)
    deps.update(CODE)

    frozen = dict(
        parameters=params,
        protocol=anchor['protocol'],
        references=refs,
        weights=anchor['weights'],
        code_sha256={r: f.sha(f.ROOT / r) for r in sorted(deps)},
        parameters_sha256=f.sha(PARAMETERS),
        ce_registry_sha256=anchor['ce_registry_sha256'],
        anchor_sha256=f.sha(old.ROOT / 'frozen.json'),
        stage1_jobs=len(all_stage1_jobs()),
        parity_jobs=len(parity_jobs()),
        stage2_jobs=len(all_stage2_jobs()),
        decision=DECISION,
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'frozen.json').exists() and read(ROOT / 'frozen.json') != frozen:
        raise ValueError('Frozen pilot configuration changed after creation')
    verify_frozen(frozen)
    f.write_json(ROOT / 'frozen.json', frozen)
    f.write_json(
        ROOT / 'manifest.json',
        dict(
            stage1_jobs=all_stage1_jobs(),
            parity_jobs=parity_jobs(),
            stage2_jobs=all_stage2_jobs(),
            priority1=len(REAL_ARMS) * len(CASES) * len(SUBJECTS) * len(SEEDS),
            priority2=len(CONTROL_ARMS) * len(CASES) * len(SUBJECTS) * len(SEEDS),
            frozen_sha256=frozen_hash(frozen),
        ),
    )
    return frozen


def verify_frozen(frozen: dict) -> None:
    for r, sha in frozen['code_sha256'].items():
        if f.sha(f.ROOT / r) != sha:
            raise ValueError('Frozen pilot dependency changed: ' + r)
    if f.sha(old.ROOT / 'frozen.json') != frozen['anchor_sha256'] or f.sha(old.REGISTRY) != frozen['ce_registry_sha256']:
        raise ValueError('Frozen baseline manifest/registry changed')
    for rec in frozen['weights'].values():
        st = Path(rec['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (rec['bytes'], rec['mtime_ns']):
            raise ValueError('Official weights changed')


def validate_stage1_result(frozen: dict, spec: dict) -> dict:
    if spec != stage1_job(spec['subject'], spec['seed']):
        raise ValueError('Invalid Stage 1 spec')
    out = folder(spec)
    eval_path = out / 'evaluation.json'
    targets_path = out / 'targets.npz'
    doc = read(eval_path)
    ident = doc['identity']
    if (doc['job'] != spec or ident['frozen_sha256'] != frozen_hash(frozen)
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_tasteful_pilot.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['effective_nice'] != 10
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')
            or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)):
        raise ValueError('Stage 1 identity/resource mismatch')

    ref = frozen['references'][ref_key('cbramod_ifnet', DATASET, spec['subject'], spec['seed'])]['ce']['cbramod']
    verify_record(ref)
    if ident['parameters']['cbramod'] != ref['parameters']:
        raise ValueError('Stage 1 CBraMod parameters differ from frozen CE')
    for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
        if ident[k] != ref['identity'][k]:
            raise ValueError('Stage 1 broadband source/split mismatch')
    validate_initial_trace(ident['initial']['cbramod'], 'cbramod', ref)

    u, y, pred = prediction(eval_path, 'cbramod')
    a, b, base = prediction(ref['path'], 'cbramod')
    if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(u)) != len(u):
        raise ValueError('Stage 1 ordered test trials/labels mismatch')
    if int(np.count_nonzero(pred != base)) != 0:
        raise ValueError('Stage 1 CBraMod teacher left exact frozen CE')

    with np.load(targets_path, allow_pickle=False) as z:
        required = {'cal_uids', 'y_cal', 'z_tf', 'p_ch', 'p_t', 'p_ct', 'tf_logits', 'entropy_gate',
                    'test_uids', 'p_ch_test', 'p_t_test', 'z_tf_test'}
        if not required.issubset(z.files):
            raise ValueError('Stage 1 targets.npz missing required arrays')
        if f.uid_hash(list(z['cal_uids'])) != ref['identity']['train_uid_sha256']:
            raise ValueError('Stage 1 calibration UID hash mismatch')
        if f.uid_hash(list(z['test_uids'])) != ref['identity']['test_uid_sha256']:
            raise ValueError('Stage 1 test UID hash mismatch')
        if z['z_tf'].shape[1] != TASTEFUL_DEFAULTS['q_dim'] or z['p_ch'].shape[1] != 22 or z['p_t'].shape[1] != 4:
            raise ValueError('Stage 1 target tensor shapes invalid')
        if not np.all(np.isfinite(z['z_tf'])) or not np.all(np.isfinite(z['p_ch'])) or not np.all(np.isfinite(z['p_t'])):
            raise ValueError('Stage 1 targets contain nonfinite values')
    return doc


def validate_stage2_result(frozen: dict, spec: dict) -> dict:
    if spec != stage2_job(spec['pair'], spec['dataset'], spec['arm'], spec['subject'], spec['seed'], spec['parity']):
        raise ValueError('Invalid Stage 2 spec')
    out = folder(spec)
    eval_path = out / 'evaluation.json'
    doc = read(eval_path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen, spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != frozen_hash(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_tasteful_pilot.py']
            or (ident['CPU_threads'], ident['interop_threads'], ident['dataloader_workers']) != (1, 1, 0)
            or ident['effective_nice'] != 10
            or ident['environment'] != dict(torch='2.1.0+cu118', cuda='11.8')
            or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)):
        raise ValueError('Stage 2 identity/resource mismatch')

    student = spec['pair'].split('_')[1]
    ref = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce'][student]
    verify_record(ref)
    if ident['parameters'][student] != ref['parameters']:
        raise ValueError('Stage 2 native student CE parameters differ')
    for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
        if ident[k] != ref['identity'][k]:
            raise ValueError('Stage 2 broadband source/split mismatch')
    validate_initial_trace(ident['initial'][student], student, ref)

    u, y, pred = prediction(eval_path, student)
    a, b, base = prediction(ref['path'], student)
    if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(u)) != len(u):
        raise ValueError('Stage 2 ordered test trials/labels mismatch')
    measured = metrics(y, pred)
    differing = int(np.count_nonzero(pred != base))
    if ({k: doc['models'][student][k] for k in measured} != measured
            or doc['verification'][student] != dict(
                differing_predictions_vs_ce=differing,
                delta_vs_ce=measured['accuracy'] - metrics(y, base)['accuracy'],
            )):
        raise ValueError('Stage 2 metric/parity evidence differs')
    if spec['parity'] and differing != 0:
        raise ValueError('Zero-weight parity student left exact frozen CE')

    arch = doc['architecture']
    if (not arch['rng_unchanged_by_head_initialization']
            or arch['eval_extra_parameters'] != 0
            or arch['eval_extra_inference_flops'] != 0
            or arch['eval_hooks_remaining'] != 0):
        raise ValueError('Stage 2 zero-overhead inference invariant violated')

    if [d['epoch'] for d in doc['diagnostics']] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError('Stage 2 calibration diagnostics incomplete')
    return doc


def validate_job(frozen: dict, spec: dict) -> bool:
    out = folder(spec)
    eval_path = out / 'evaluation.json'
    done_path = out / 'completion.json'
    if not done_path.exists():
        if eval_path.exists():
            raise ValueError('Evaluation exists without completion: ' + str(eval_path))
        return False
    done = read(done_path)
    expected_done = dict(
        evaluation_sha256=f.sha(eval_path),
        predictions_sha256=f.sha(out / 'predictions.npz'),
        job=spec,
    )
    if spec['stage'] == 'stage1':
        expected_done['targets_sha256'] = f.sha(out / 'targets.npz')
    if done != expected_done:
        raise ValueError('Completion hash mismatch: ' + str(done_path))
    if spec['stage'] == 'stage1':
        validate_stage1_result(frozen, spec)
    else:
        validate_stage2_result(frozen, spec)
    (out / 'training_state.pt').unlink(missing_ok=True)
    return True
