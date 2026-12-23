"""Fixed v2_decayed WCC experiment; immutable v1 predictions and CE/CAM anchors."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import window_class_cam_kd_protocol as v1
from experiments.bidir.window_class_cam_kd_protocol import (
    read, ref_key, metrics, prediction, source_record, verify_record, entry_for, expected_module)
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/wcc_cam_kd_v2')
REPORT = require_report_output(REPORTS_ROOT / 'wcc_cam_kd_v2_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/window_class_cam_kd_v2.yaml'
CASES, SEEDS = v1.CASES, v1.SEEDS
ARMS = ('window_cam_kd', 'shuffled_window_kd', 'uniform_smooth')


def job(pair, dataset, arm, subject, seed, parity=False):
    if parity or arm not in ARMS:
        raise ValueError('v2 reuses v1 parity; only three predeclared arms allowed')
    return v1.job(pair, dataset, arm, subject, seed, False)


def all_jobs():
    return [job(pair, ds, arm, s, seed) for pair, ds in CASES
            for s in range(9) for seed in SEEDS for arm in ARMS]


def folder(spec):
    return ROOT / 'runs' / spec['pair'] / spec['dataset'] / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}'


def verify_retained_v1(frozen):
    # Validate historical results by their original frozen identity, not today's runner.
    old = read(v1.ROOT / 'frozen.json')
    if f.sha(v1.ROOT / 'frozen.json') != frozen['v1_frozen_sha256']:
        raise ValueError('Historical v1 manifest changed')
    for record in frozen['v1_sources'].values():
        verify_record(record)
    for path, expected in frozen['retained_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Retained v1 evidence changed: ' + path)
    for spec in v1.parity_jobs():
        if not v1.validate_job(old, spec):
            raise ValueError('Retained v1 parity incomplete')
    proof = read(v1.ROOT / 'parity/verification.json')
    if not proof['passed'] or any(c['differing_predictions'] != 0 or not c['exact_predictions']
            for row in proof['rows'] for c in row['comparisons'].values()):
        raise ValueError('Retained parity proof failed')
    return proof


def prepare():
    old = read(v1.ROOT / 'frozen.json')
    # Reuse the retained v1 identity and validate its baseline manifest; its
    # historical helper sources have since moved into clean active utilities.
    v1.verify_frozen(old, allow_historical=True)
    if f.sha(v1.PARAMETERS) != old['parameters_sha256']:
        raise ValueError('Historical v1 parameters changed')
    parameters = f.parameter_yaml(PARAMETERS)
    sources = {}
    for pair, ds in CASES:
        for arm in ARMS:
            entry = parameters[ds][pair][arm]
            expected = dict(old['parameters'][ds][pair][arm])
            expected['module'] = dict(expected['module'], kd_weight=.25, warmup_epochs=5,
                                      hold_end_epoch=35, decay_end_epoch=60)
            if entry != expected:
                raise ValueError('v2 changed something beyond the fixed scalar schedule')
        for subject in range(9):
            for seed in SEEDS:
                key = ref_key(pair, ds, subject, seed)
                for record in list(old['references'][key]['ce'].values()) + [old['references'][key]['cam_only']]:
                    verify_record(record)
                spec = v1.job(pair, ds, 'window_cam_kd', subject, seed)
                if not v1.validate_job(old, spec):
                    raise ValueError('Retained v1 window arm incomplete')
                sources[key] = source_record(v1.folder(spec) / 'evaluation.json')
    code = {relative for relative in old['code_sha256'] if (f.ROOT / relative).is_file()}
    code.update({'experiments/bidir/protocol_utils.py',
                 'experiments/bidir/window_class_cam_kd_v2_protocol.py',
                 'experiments/bidir/run_window_class_cam_kd.py'})
    evidence = [v1.REPORT / 'summary.json', v1.ROOT / 'parity/verification.json']
    frozen = dict(parameters=parameters, protocol=old['protocol'], references=old['references'],
        parameters_sha256=f.sha(PARAMETERS), code_sha256={r: f.sha(f.ROOT / r) for r in sorted(code)},
        weights=old['weights'], ce_registry_sha256=old['ce_registry_sha256'],
        v1_frozen_sha256=f.sha(v1.ROOT / 'frozen.json'), v1_sources=sources,
        retained_evidence_sha256={str(path): f.sha(path) for path in evidence},
        recipe='v2_decayed', predeclared_decision='lower paired subject 95% t-CI > 0 against CE+CAM, v2 shuffled and v2 uniform',
        parity_policy='reuse verified v1 zero-KD proof; training step unchanged apart from effective KD scalar; epoch35 calibration diagnostic added',
        baseline_auxiliary_availability=old['baseline_auxiliary_availability'])
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'frozen.json').exists() and read(ROOT / 'frozen.json') != frozen:
        raise ValueError('Frozen v2 experiment changed')
    verify_frozen(frozen)
    proof = verify_retained_v1(frozen)
    f.write_json(ROOT / 'frozen.json', frozen)
    f.write_json(ROOT / 'manifest.json', dict(jobs=all_jobs(), total=243,
                 frozen_sha256=f.digest(frozen), reused_v1_parity=proof))
    return frozen


def verify_frozen(frozen, allow_historical=False):
    from experiments.bidir.protocol_utils import verify_code_hashes
    evidence = read(v1.ROOT / 'frozen.json') if allow_historical else {}
    verify_code_hashes(
        frozen['code_sha256'], allow_historical=allow_historical,
        changed_paths={'experiments/bidir/run_window_class_cam_kd.py',
                       'experiments/bidir/window_class_cam_kd_protocol.py',
                       'experiments/bidir/window_class_cam_kd_v2_protocol.py',
                       'experiments/bidir/fixed_fewshot.py',
                       'collab/temporal_cam.py'},
        evidence_manifest=REPORTS_ROOT / 'standalone_ce_modules_100_v1/manifest.json',
        evidence_sha256=evidence.get('standalone_manifest_sha256'))
    if f.sha(PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Fixed v2 parameters changed')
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
    if [v['epoch'] for v in result['diagnostics']] != [1, 10, 20, 35, 50, 100]:
        raise ValueError('Missing calibration diagnostics')
    from experiments.bidir.run_window_class_cam_kd import effective_kd_weight
    module = expected_module(frozen, spec)
    for diagnostic in result['diagnostics']:
        expected = effective_kd_weight(diagnostic['epoch'], **{k: module[k] for k in
            ('kd_weight', 'warmup_epochs', 'ramp_epochs', 'hold_end_epoch', 'decay_end_epoch')})
        if diagnostic['effective_weight'] != expected:
            raise ValueError('Diagnostic weight differs from predeclared schedule')
        if expected == 0 and diagnostic['auxiliary_to_main_ratio'] != 0.:
            raise ValueError('Nonzero KD gradient after transfer shutoff')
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


