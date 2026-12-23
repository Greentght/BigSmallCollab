"""Frozen WCC-KD recipes, audited CE/CAM sources, and mandatory prediction gates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.protocol_utils import (
    load_ce_reference, pair_label, standalone_cam_folder, verify_code_hashes,
)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/wcc_cam_kd_v1')
REPORT = require_report_output(REPORTS_ROOT / 'wcc_cam_kd_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/window_class_cam_kd.yaml'
CASES = (('cbramod_ifnet', 'BNCI2014001'), ('cbramod_eegnet', 'BNCI2014004'),
         ('mirepnet_eegnet', 'BNCI2014004'))
ARMS = ('window_cam_kd', 'trial_to_window_kd', 'shuffled_window_kd', 'uniform_smooth')
SEEDS = (666, 667, 668)


def read(path):
    return json.loads(Path(path).read_text())


def ref_key(pair, dataset, subject, seed):
    return f'{pair}:{dataset}:{subject}:{seed}'


def metrics(y, pred):
    return dict(accuracy=float(np.mean(y == pred) * 100),
                balanced_accuracy=float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]) * 100))


def prediction(path, name):
    with np.load(Path(path).with_name('predictions.npz'), allow_pickle=False) as z:
        key = name if name in z.files else ('big' if name in ('cbramod', 'mirepnet') else 'small')
        return z['uids'].astype(str), z['y'], z[key]


def source_record(path):
    path = Path(path)
    return dict(path=str(path), evaluation_sha256=f.sha(path), predictions_sha256=f.sha(path.with_name('predictions.npz')))


def verify_record(record):
    if any(record[k] != v for k, v in source_record(record['path']).items()):
        raise ValueError('Retained source changed: ' + record['path'])
    return read(record['path'])


def entry_for(frozen, spec):
    entry = frozen['parameters'][spec['dataset']][spec['pair']][spec['arm']]
    return entry


def expected_module(frozen, spec):
    values = dict(entry_for(frozen, spec)['module'])
    if spec['parity']: values['kd_weight'] = 0.
    return values


def job(pair, dataset, arm, subject, seed, parity=False):
    if (pair, dataset) not in CASES or arm not in ARMS or subject not in range(9) or seed not in SEEDS:
        raise ValueError('Unexpected WCC job')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=parity)


def all_jobs():
    return [job(pair, ds, arm, s, seed) for pair, ds in CASES
            for s in range(9) for seed in SEEDS for arm in ARMS]


def parity_jobs():
    return [job(pair, ds, ARMS[0], 0, 666, True) for pair, ds in CASES]


def folder(spec):
    return ROOT / ('parity' if spec['parity'] else 'runs') / spec['pair'] / spec['dataset'] / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}'


def prepare():
    standalone = read(REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json')
    parameters, protocol = f.parameter_yaml(PARAMETERS), f.load_protocol()
    if protocol != standalone['frozen']['protocol']:
        raise ValueError('Protocol differs from matched standalone CAM')
    references = {}
    for pair, ds in CASES:
        teacher, student = pair.split('_')
        cam_pair = 'cbramod_eegnet' if pair == 'mirepnet_eegnet' else pair
        for s in range(9):
            for seed in SEEDS:
                ce = {n: load_ce_reference(ds, n, s, seed) for n in (teacher, student)}
                jobs = [j for j in standalone['jobs'] if (j['pair'], j['dataset'], j['subject'], j['seed'], j['method'])
                        == (cam_pair, ds, s, seed, 'cam_only')]
                if len(jobs) != 1: raise ValueError('Missing/duplicate CAM baseline')
                cam_path = standalone_cam_folder(jobs[0]) / 'evaluation.json'
                cam = read(cam_path)
                recipe = cam['identity']['parameters']
                if (cam['evaluation_scope'] != 'test' or cam['identity']['smoke'] or cam['identity']['epochs'] != 100 or
                        recipe != standalone['frozen']['parameters'][ds][pair_label(cam_pair)]['cam_only'] or
                        recipe['module']['student_weight'] != 1. or recipe['module']['head_seed_offset'] != 910007):
                    raise ValueError('CAM baseline is not the exact frozen recipe')
                for n, ref in ce.items():
                    verify_record(ref)
                    native = ref['parameters']
                    if (native['epochs'] != 100 or native['seeds'] != list(SEEDS) or
                            native['train_percentage'] != .3 or native['test_percentage'] != .7):
                        raise ValueError('CE budget/split differs')
                    for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                        if cam['identity'][field] != ref['identity'][field]:
                            raise ValueError('CAM/CE data identity differs')
                for k, v in recipe['student'].items():
                    if ce[student]['parameters'][k] != v: raise ValueError('CAM/CE student recipe differs')
                u, y, v = prediction(cam_path, student)
                if metrics(y, v) != cam['models'][student]: raise ValueError('CAM metrics differ from predictions')
                for n, ref in ce.items():
                    a, b, _ = prediction(ref['path'], n)
                    if not np.array_equal(u, a) or not np.array_equal(y, b) or len(set(u)) != len(u):
                        raise ValueError('Baseline trials differ or duplicate UIDs')
                for arm in ARMS:
                    entry = parameters[ds][pair][arm]
                    if (entry['epochs'] != 100 or entry['seeds'] != list(SEEDS) or entry['main_ce_weight'] != 1. or
                            entry['student'] != recipe['student'] or
                            any(ce[teacher]['parameters'].get(k) != v for k, v in entry['teacher'].items())):
                        raise ValueError('Arm changed native CE/CAM recipe')
                    if entry['module'] != dict(target_mode=arm, kd_weight=.5, temperature=4., warmup_epochs=10,
                            ramp_epochs=10, cam_weight=1., cam_head_seed_offset=910007,
                            probe_lr=.001, probe_wd=.01, probe_head_seed_offset=920003, target_steps=4, use_entropy_gate=True):
                        raise ValueError('Arm module changed')
                references[ref_key(pair, ds, s, seed)] = dict(ce=ce, cam_only=source_record(cam_path), cam_source_pair=cam_pair)
    # The archived standalone implementation remains source evidence only;
    # active WCC depends on its retained report and predictions.
    code = {'collab/window_class_cam_kd.py', 'collab/temporal_cam.py',
            'experiments/bidir/run_window_class_cam_kd.py',
            'experiments/bidir/window_class_cam_kd_protocol.py',
            'experiments/bidir/protocol_utils.py', 'experiments/bidir/fixed_fewshot.py',
            'experiments/bidir/ce_rng_replay.py', 'experiments/bidir/wcc_final_preprocessing.py',
            'experiments/bidir/mirepnet_preprocessing.py'}
    frozen = dict(parameters=parameters, protocol=protocol, references=references,
                  parameters_sha256=f.sha(PARAMETERS),
                  ce_registry_sha256=f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'),
                  standalone_manifest_sha256=f.sha(REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json'),
                  code_sha256={r: f.sha(f.ROOT / r) for r in sorted(code)},
                  weights={n: standalone['frozen']['weights'][n] for n in ('cbramod', 'mirepnet')},
                  predeclared_decision='gain requires lower 95% paired subject t-CI >0 against CAM, shuffled and uniform; window specificity additionally vs trial broadcast',
                  baseline_auxiliary_availability='historical CE/CAM auxiliary, average and window predictions not retained; report null without retraining')
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'frozen.json').exists() and read(ROOT / 'frozen.json') != frozen:
        raise ValueError('Frozen WCC experiment changed')
    f.write_json(ROOT / 'frozen.json', frozen)
    verify_frozen(frozen)
    return frozen


def verify_frozen(frozen, allow_historical=False):
    verify_code_hashes(
        frozen['code_sha256'], allow_historical=allow_historical,
        changed_paths={'experiments/bidir/run_window_class_cam_kd.py',
                       'experiments/bidir/window_class_cam_kd_protocol.py',
                       'experiments/bidir/fixed_fewshot.py',
                       'collab/temporal_cam.py'},
        evidence_manifest=REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json',
        evidence_sha256=frozen.get('standalone_manifest_sha256'))
    if f.sha(PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Fixed arm parameters changed')
    if f.sha(REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json') != frozen['ce_registry_sha256']:
        raise ValueError('CE registry changed')
    for record in frozen['weights'].values():
        stat = Path(record['path']).stat()
        if stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
            raise ValueError('Official pretrained weights changed')


def validate_result(frozen, spec):
    out = folder(spec)
    result = read(out / 'evaluation.json')
    identity = result['identity']
    if (result['job'] != spec or result['epochs'] != 100 or result['evaluation_scope'] != 'test' or
            result['module'] != expected_module(frozen, spec) or identity['module'] != result['module'] or
            identity['frozen_sha256'] != f.digest(frozen) or identity['protocol'] != frozen['protocol'] or
            identity['CPU_threads'] != 1 or identity['interop_threads'] != 1 or identity['dataloader_workers'] != 0 or
            identity['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_window_class_cam_kd.py']):
        raise ValueError('Completed WCC training identity differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]
    for i, name in enumerate(spec['pair'].split('_')):
        if identity['parameters'][name] != refs['ce'][name]['parameters']:
            raise ValueError('Resolved native values differ from frozen CE')
        for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if identity[field] != refs['ce'][name]['identity'][field]: raise ValueError('Source/split mismatch')
        u, y, v = prediction(out / 'evaluation.json', name)
        a, b, baseline = prediction(refs['ce'][name]['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b): raise ValueError('WCC trials differ')
        if metrics(y, v) != {k: result['models'][name][k] for k in ('accuracy', 'balanced_accuracy')}:
            raise ValueError('WCC metrics differ from predictions')
        if i == 0 and not np.array_equal(v, baseline):
            raise ValueError('Teacher left exact CE trajectory')
    student = spec['pair'].split('_')[1]
    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        for key in ('cam_aux', 'avg_head'):
            if metrics(z['y'], z[student + '_' + key])['accuracy'] != result['models'][student][key + '_accuracy']:
                raise ValueError('Auxiliary/average metrics mismatch')
        win = (z[student + '_cam_windows'] == z['y'][:, None]).mean(0) * 100
        if win.shape != (4,) or not np.array_equal(win, result['models'][student]['window_accuracy']):
            raise ValueError('Window metrics mismatch')
    if [v['epoch'] for v in result['diagnostics']] != [1, 10, 20, 50, 100]:
        raise ValueError('Missing calibration diagnostics')
    return result


def validate_job(frozen, spec):
    out = folder(spec)
    if not (out / 'completion.json').exists():
        if (out / 'evaluation.json').exists():
            raise ValueError('Evaluation has no completion record; inspect before resume: ' + str(out))
        return False
    expected = dict(evaluation_sha256=f.sha(out / 'evaluation.json'), predictions_sha256=f.sha(out / 'predictions.npz'), job=spec)
    if read(out / 'completion.json') != expected: raise ValueError('Completion hash differs')
    validate_result(frozen, spec)
    return True


def verify_parity(frozen):
    rows = []
    for spec in parity_jobs():
        if not validate_job(frozen, spec): raise ValueError('Parity incomplete')
        refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], 0, 666)]
        comparisons = {}
        for i, name in enumerate(spec['pair'].split('_')):
            target = refs['cam_only'] if i else refs['ce'][name]
            verify_record(target)
            u, y, v = prediction(folder(spec) / 'evaluation.json', name)
            a, b, base = prediction(target['path'], name)
            exact = np.array_equal(u, a) and np.array_equal(y, b) and np.array_equal(v, base)
            comparisons[name] = dict(exact_predictions=exact, differing_predictions=int(np.sum(v != base)),
                accuracy=metrics(y, v)['accuracy'], reference_accuracy=metrics(b, base)['accuracy'],
                delta_accuracy=metrics(y, v)['accuracy'] - metrics(b, base)['accuracy'], reference=source_record(target['path']))
        rows.append(dict(pair=spec['pair'], dataset=spec['dataset'], comparisons=comparisons))
    result = dict(passed=all(c['exact_predictions'] for r in rows for c in r['comparisons'].values()), rows=rows,
                  check='exact ordered trial UIDs, labels and argmax predictions; historical CAM logits unavailable')
    f.write_json(ROOT / 'parity/verification.json', result)
    if not result['passed']: raise ValueError('Parity FAILED; full sweep prohibited')
    return result
