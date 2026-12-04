"""Frozen CAM incremental experiment, baseline audit, and exact prediction parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from experiments.bidir import fixed_fewshot as f
from experiments.bidir.run_multiblock_temporal_attn import _load_ce_reference
from experiments.bidir.standalone_modules_protocol import folder as standalone_folder
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/mb_cta_cam_inc_v1')
REPORT = require_report_output(REPORTS_ROOT / 'mb_cta_cam_inc_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/mb_cta_cam_incremental.yaml'
PAIR, DATASET, SEEDS = 'cbramod_ifnet', 'BNCI2014001', (666, 667, 668)
ARMS = ('head_real', 'head_uniform', 'head_shuffled', 'native_real', 'native_uniform', 'native_shuffled')
MODES = ('student_cam_head', 'native_logit_cam_with_cam')


def read(path):
    return json.loads(Path(path).read_text())


def prediction(path, name):
    with np.load(Path(path).with_name('predictions.npz'), allow_pickle=False) as z:
        key = name if name in z.files else ('big' if name == 'cbramod' else 'small')
        return z['uids'].astype(str), z['y'], z[key]


def metrics(y, pred):
    return dict(accuracy=float(np.mean(y == pred) * 100),
                balanced_accuracy=float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]) * 100))


def source_record(path):
    return dict(path=str(path), evaluation_sha256=f.sha(path),
                predictions_sha256=f.sha(path.with_name('predictions.npz')))


def validate_record(record):
    path = Path(record['path'])
    if source_record(path) != record:
        raise ValueError('Retained source changed: ' + str(path))
    return read(path)


def prepare():
    """Audit all 27 baselines before any full-arm submission; never retrain baselines."""
    standalone = read(REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json')
    current = f.parameter_yaml(PARAMETERS)[DATASET]['CBraMod-IFNet']
    protocol = f.load_protocol()
    if protocol != standalone['frozen']['protocol']:
        raise ValueError('Shared protocol differs from standalone CAM')
    references = {}
    for subject in range(9):
        for seed in SEEDS:
            key = f'{subject}:{seed}'
            ce = {n: _load_ce_reference(DATASET, n, subject, seed) for n in ('cbramod', 'ifnet')}
            jobs = [j for j in standalone['jobs'] if (j['pair'], j['dataset'], j['subject'], j['seed'], j['method'])
                    == (PAIR, DATASET, subject, seed, 'cam_only')]
            if len(jobs) != 1:
                raise ValueError('Missing or duplicate CAM baseline: ' + key)
            cam_path = standalone_folder(jobs[0]) / 'evaluation.json'
            cam = read(cam_path)
            recipe = cam['identity']['parameters']
            if (cam['evaluation_scope'] != 'test' or cam['identity']['epochs'] != 100 or
                    recipe['module']['student_weight'] != 1. or recipe['module']['head_seed_offset'] != 910007):
                raise ValueError('CAM recipe mismatch: ' + key)
            if recipe != standalone['frozen']['parameters'][DATASET]['CBraMod-IFNet']['cam_only']:
                raise ValueError('CAM recipe differs from frozen standalone entry')
            for role, name in (('teacher', 'cbramod'), ('student', 'ifnet')):
                if (recipe[role] != {k: ce[name]['parameters'][k] for k in recipe[role]} or
                        ce[name]['parameters']['epochs'] != 100 or ce[name]['parameters']['seeds'] != list(SEEDS) or
                        ce[name]['parameters']['train_percentage'] != .3 or ce[name]['parameters']['test_percentage'] != .7):
                    raise ValueError('CAM native optimizer or RNG differs from CE: ' + key)
                for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                    if cam['identity'][field] != ce[name]['identity'][field]:
                        raise ValueError('CAM/CE source or split mismatch: ' + key)
                if f.sha(Path(ce[name]['path']).with_name('predictions.npz')) != ce[name]['predictions_sha256']:
                    raise ValueError('Frozen CE prediction hash mismatch')
            u, y, v = prediction(cam_path, 'ifnet')
            for name in ce:
                a, b, _ = prediction(ce[name]['path'], name)
                if not np.array_equal(u, a) or not np.array_equal(y, b):
                    raise ValueError('CAM/CE trial mismatch: ' + key)
            if metrics(y, v) != cam['models']['ifnet']:
                raise ValueError('CAM retained metrics do not match predictions')
            for arm, entry in current.items():
                if entry['teacher'] != recipe['teacher'] or entry['student'] != recipe['student']:
                    raise ValueError('Incremental arm changed native optimization')
            native_path = RESULTS_ROOT / 'bidir/mb_cta_v1/native_w05_t1' / f'{PAIR}_{DATASET}_s{subject}_seed{seed}' / 'evaluation.json'
            native = read(native_path)
            if (native['evaluation_scope'] != 'test' or native['epochs'] != 100 or native['pair'] != PAIR or
                    native['dataset'] != DATASET or native['subject'] != subject or native['seed'] != seed or
                    {'uniform_target': False, **native['module']} != dict(student_mode='native_logit_cam', temperature=1., student_weight=.5,
                    probe_lr=.001, probe_wd=.01, warmup_epochs=5, ramp_epochs=5, block_weighting='uniform',
                    target_class_only=False, shuffle_target=False, uniform_target=False)):
                raise ValueError('Historical native MB-CTA identity mismatch')
            a, b, _ = prediction(native_path, 'ifnet')
            if not np.array_equal(u, a) or not np.array_equal(y, b):
                raise ValueError('Native reference trials differ')
            references[key] = dict(ce={n: source_record(Path(r['path'])) for n, r in ce.items()},
                                   cam_only=source_record(cam_path), native=source_record(native_path))
    code = set(standalone['frozen']['code_sha256'])
    code.update(['experiments/bidir/run_multiblock_class_temporal_attn.py',
                 'collab/multiblock_class_temporal_attn.py', 'collab/multiblock_temporal_attn.py',
                 'collab/temporal_cam.py', 'experiments/bidir/run_multiblock_temporal_attn.py',
                 'experiments/bidir/mb_cta_cam_incremental.py'])
    frozen = dict(parameters=current, protocol=protocol, references=references,
                  code_sha256={p: f.sha(f.ROOT / p) for p in sorted(code)},
                  ce_registry_sha256=f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'),
                  parameters_sha256=f.sha(PARAMETERS), weights=standalone['frozen']['weights'])
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('Frozen experiment changed; inspect before continuing')
    f.write_json(path, frozen)
    return frozen


def job(arm, subject, seed, parity=False):
    return dict(arm=arm, subject=subject, seed=seed, parity=parity)


def folder(spec):
    return ROOT / ('parity' if spec['parity'] else 'runs') / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}'


def entry_for(frozen, spec):
    arm = spec['arm']
    return frozen['parameters'][('head_real' if arm == MODES[0] else 'native_real') if spec['parity'] else arm]


def validate_job(frozen, spec):
    path = folder(spec)
    if not (path / 'evaluation.json').exists():
        return False
    result, expected = read(path / 'evaluation.json'), dict(entry_for(frozen, spec)['module'])
    if spec['parity']:
        expected['student_weight'] = 0.
    if (result['pair'] != PAIR or result['dataset'] != DATASET or result['subject'] != spec['subject'] or
            result['seed'] != spec['seed'] or result['module'] != expected or result['epochs'] != 100 or
            result['smoke'] or result['evaluation_scope'] != 'test'):
        raise ValueError('Completed experiment identity mismatch: ' + str(path))
    identity = result['identity']
    recipe = entry_for(frozen, spec)
    resolved = {name: {k: identity['parameters'][name][k] for k in recipe[role]}
                for name, role in (('cbramod', 'teacher'), ('ifnet', 'student'))}
    if (resolved != dict(cbramod=recipe['teacher'], ifnet=recipe['student']) or
            identity['protocol'] != frozen['protocol'] or identity['CPU_threads'] != 1 or
            identity['interop_threads'] != 1 or identity['dataloader_workers'] != 0 or
            identity['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_multiblock_class_temporal_attn.py']):
        raise ValueError('Resolved training values mismatch')
    refs = frozen['references'][f'{spec["subject"]}:{spec["seed"]}']
    for name in ('cbramod', 'ifnet'):
        u, y, v = prediction(path / 'evaluation.json', name)
        a, b, baseline = prediction(refs['ce'][name]['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Result test trial mismatch')
        if metrics(y, v) != {k: result['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('Result metrics mismatch')
        if name == 'cbramod' and not np.array_equal(v, baseline):
            raise ValueError('Teacher left frozen CE trajectory')
    with np.load(path / 'predictions.npz', allow_pickle=False) as z:
        if metrics(z['y'], z['ifnet_cam_aux'])['accuracy'] != result['models']['ifnet']['cam_aux_accuracy']:
            raise ValueError('Auxiliary head metrics mismatch')
    return True


def verify_parity(frozen):
    rows = []
    for mode in MODES:
        spec = job(mode, 0, 666, True)
        if not validate_job(frozen, spec):
            raise ValueError('Parity job incomplete')
        reference = frozen['references']['0:666']
        comparisons = {}
        for name, baseline in (('ifnet', reference['cam_only']), ('cbramod', reference['ce']['cbramod'])):
            u, y, v = prediction(folder(spec) / 'evaluation.json', name)
            a, b, target = prediction(baseline['path'], name)
            exact = np.array_equal(u, a) and np.array_equal(y, b) and np.array_equal(v, target)
            comparisons[name] = dict(exact_predictions=exact, differing_predictions=int(np.sum(v != target)),
                                     accuracy=metrics(y, v)['accuracy'], reference_accuracy=metrics(b, target)['accuracy'],
                                     delta_accuracy=metrics(y, v)['accuracy'] - metrics(b, target)['accuracy'],
                                     reference=baseline)
        rows.append(dict(student_mode=mode, comparisons=comparisons))
    result = dict(passed=all(c['exact_predictions'] for r in rows for c in r['comparisons'].values()),
                  check='exact UID, label and per-trial argmax arrays; no logits retained by CAM baseline', rows=rows)
    f.write_json(ROOT / 'parity/verification.json', result)
    if not result['passed']:
        raise ValueError('Exact CAM/CE prediction parity failed; full sweep prohibited')
    return result
