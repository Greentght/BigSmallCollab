"""Independent finite pilot; preserves the running CV3 numerical identity."""
from __future__ import annotations

import copy
import fcntl
import json
from pathlib import Path

import yaml

from experiments.bidir import repair_cv_protocol as cv
from experiments.bidir.repair_eight_protocol import ROOT, digest, sha, write_json, roots, folder, label

CONFIG = ROOT / 'configs/experiments/fewshot_alignment_pilot_v1.yaml'


def settings():
    c = yaml.safe_load(CONFIG.read_text())
    if (c['epochs'] != 100 or c['seeds'] != [666, 667, 668] or c['inner_folds'] != 3 or
        c['subjects'] != [0, 1] or c['cpu_threads'] != 1 or c['dataloader_workers'] != 0 or
        c['new_ce_or_ds_only_jobs'] != 0 or c['evaluation_scope'] != 'calibration_oof_validation_only'):
        raise ValueError('Unexpected pilot scope or budget')
    return c


def fingerprint():
    _, files = cv.fingerprint()
    for name in ('collab/latent_alignment.py', 'experiments/bidir/alignment_pilot_protocol.py',
                 'experiments/bidir/run_alignment_pilot.py', 'experiments/bidir/audit_input_attention.py',
                 str(CONFIG.relative_to(ROOT))):
        files[name] = sha(ROOT / name)
    return digest(files), files


def prepare(c):
    root, report = roots(c)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = root / 'frozen.json'
    if path.exists():
        f = json.loads(path.read_text())
        if f['config'] != c or f['runtime_sha256'] != fingerprint()[0]:
            raise ValueError('Frozen pilot changed')
        return f
    oldroot, oldreport = cv.roots(cv.settings())
    source = json.loads((oldroot / 'frozen.json').read_text())
    if source['runtime_sha256'] != cv.fingerprint()[0]:
        raise ValueError('The CV3 source has changed')
    jobs = json.loads((oldreport / 'manifest_D.json').read_text())['jobs']
    pairs = {(x['pair'], x['dataset']) for x in c['cases']}
    refs = [s for s in jobs if (s['pair'], s['dataset']) in pairs and s['subject'] in c['subjects']
            and s['seed'] in c['seeds'] and s['profile'] == 'D0']
    if len(refs) != 54 or any(not cv.complete(oldroot, s) for s in refs):
        raise ValueError('All 54 matching DML-DS reference folds must be complete before this pilot')
    baselines = {}
    for s in refs:
        key = address(s)
        evaluation = cv.folder(oldroot, s) / 'evaluation.json'
        baselines[key] = dict(path=str(evaluation), sha256=sha(evaluation),
            predictions_sha256=sha(evaluation.with_name('predictions.npz')), parameters=s['parameters'], job=s)
    runtime, files = fingerprint()
    f = dict(config=c, runtime_sha256=runtime, code_sha256=files, weights=source['weights'],
        recipes=source['recipes'], references=source['references'], inner_splits=source['inner_splits'],
        baselines=baselines, source_cv3_frozen_sha256=sha(oldroot / 'frozen.json'))
    write_json(path, f)
    return f


def address(s):
    return f"{s['pair']}:{s['dataset']}:{s['subject']}:{s['seed']}:{s['inner_fold']}"


def make_jobs(c, f):
    jobs = []
    for u in c['subjects']:
        for z in c['seeds']:
            for k in range(3):
                for method in c['methods']:
                    for case in c['cases']:
                        s = dict(experiment=c['experiment_id'], pair=case['pair'], dataset=case['dataset'],
                            subject=u, seed=z, inner_fold=k, inner_folds=3, phase='search', stage='pilot',
                            profile=method, method=method, epochs=100, frozen_hash=digest(f))
                        params = copy.deepcopy(f['baselines'][address(s)]['parameters'])
                        if method == 'legacy_at':
                            params.update(method='dml_ds_at', at_weight_teacher_from_student=c['directional_weight'],
                                at_weight_student_from_teacher=c['directional_weight'], at_layer_weights=[1, 1, 1],
                                at_warmup_epochs=c['warmup_epochs'], at_ramp_epochs=c['ramp_epochs'],
                                at_reduction='weighted_sum_three_levels', at_targets='detached_peer')
                        s['parameters'] = params
                        s['id'] = digest(s); jobs.append(s)
    if len(jobs) != 216 or len({s['id'] for s in jobs}) != 216:
        raise ValueError('Expected 216 unique pilot jobs')
    return jobs


def complete(root, s):
    out = folder(root, s)
    if not (out / 'completion.json').exists():
        return False
    with (out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        marker = json.loads((out / 'completion.json').read_text())
        doc = json.loads((out / 'evaluation.json').read_text())
        if (marker != dict(job_id=s['id'], evaluation_sha256=sha(out / 'evaluation.json'),
                predictions_sha256=sha(out / 'predictions.npz')) or doc['job'] != s or
                doc['epochs'] != 100 or doc['evaluation_scope'] != 'validation' or doc['method'] != s['method']):
            raise ValueError('Pilot completion identity differs')
        return True
