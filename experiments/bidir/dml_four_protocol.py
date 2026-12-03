"""DML-DS-only search for the four settings below the user-selected CE."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import repair_cv_protocol as cv
from experiments.bidir import repair_eight_protocol as old
from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_four_v2.yaml'
RUN_ID = 'dml_ds_four_fixed_ce_cv3_v2'
CASES = {('cbramod_ifnet', 'BNCI2014001'): 9, ('mirepnet_ifnet', 'BNCI2014001'): 9,
         ('cbramod_adfcnn', 'AlexMI'): 8, ('neurogpt_ifnet', 'AlexMI'): 8}
label, folder, uid_hash = old.label, old.folder, cv.uid_hash
split_calibration = cv.split_calibration


def settings():
    c = fixed.parameter_yaml(CONFIG)
    actual = {(x['pair'], x['dataset']): x['subjects'] for x in c['cases']}
    if (actual != CASES or len(c['cases']) != 4 or c['methods'] != ['dml_ds'] or
            c['epochs'] != 100 or c['seeds'] != [666, 667, 668] or c['inner_folds'] != 3 or
            c['calibration_fraction'] != .3 or c['test_fraction'] != .7 or
            c['cpu_threads'] != 1 or c['dataloader_workers'] != 0 or
            list(c['profiles']) != ['D0', 'D1', 'D2', 'D3', 'D4']):
        raise ValueError('Only the four authorized DML-DS settings are permitted')
    return c


def roots(c=None):
    return (require_external_output(RESULTS_ROOT / 'bidir' / RUN_ID),
            require_report_output(REPORTS_ROOT / RUN_ID / 'manifest_D.json').parent)


def fingerprint():
    _, files = cv.fingerprint()
    for relative in ('experiments/bidir/dml_four_protocol.py', 'experiments/bidir/run_dml_four.py',
                     'experiments/bidir/queue_dml_four.py'):
        files[relative] = sha(ROOT / relative)
    files[str(CONFIG.relative_to(ROOT))] = sha(CONFIG)
    return digest(files), files


def base_parameters(p):
    """Add numerical defaults without resetting any previously tuned setting."""
    p = copy.deepcopy(p)
    p['training_implementation'] = ('repair_legacy' if p['training_implementation'] in
                                   ('pair', 'attention_all', 'repair_legacy') else 'repair_native')
    for key, value in dict(student_aux_weights=[1, 1], student_head_lr_multiplier=1.,
                           kl_warmup_epochs=0, kl_ramp_epochs=1).items():
        p.setdefault(key, value)
    if p['method'] != 'dml_ds': raise ValueError('AT/CE cannot enter this round')
    return p


def candidate(base, changes):
    p = copy.deepcopy(base); changes = dict(changes)
    if 'student_kl_multiplier' in changes:
        p['lambda_student_from_teacher'] *= changes.pop('student_kl_multiplier')
    if 'student_ds_multiplier' in changes:
        p['alpha_student'] *= changes.pop('student_ds_multiplier')
    p = old.override(p, changes)
    if p['method'] != 'dml_ds' or min(p['alpha_student'], p['alpha_teacher'],
            p['lambda_student_from_teacher'], p['lambda_teacher_from_student']) <= 0:
        raise ValueError('Every candidate must retain full DML-DS')
    return p


def prepare(c):
    from experiments.bidir import final_dml_config as official
    from experiments.bidir import fixed_ce_reference as ce
    from experiments.bidir.run_mirepnet_fewshot_8_30 import data_for, _split_subject
    root, report = roots(); root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = root / 'frozen.json'
    if path.exists():
        f = json.loads(path.read_text())
        if f['config'] != c or f['runtime_sha256'] != fingerprint()[0]:
            raise ValueError('Frozen DML-DS search changed; preserve this version')
        return f
    doc = official.verify_published()
    plan = json.loads((official.REPORT / 'reproduction_manifest.json').read_text())
    lookup = {(j['pair'], j['dataset'], j['subject'], j['seed']): j for j in plan['jobs']
              if j['spec']['method'] == 'dml_ds'}
    refs, recipes, splits = {}, {}, {}
    for case in c['cases']:
        pair, ds = case['pair'], case['dataset']; key = pair + ':' + ds
        recipes[key] = copy.deepcopy(doc[ds][label(pair)]['dml_ds'])
        for u in range(case['subjects']):
            source = None
            for z in c['seeds']:
                j = lookup[pair, ds, u, z]; b = j['context']['baseline']
                if sha(b['evaluation']) != b['evaluation_sha256'] or sha(Path(b['evaluation']).with_name('predictions.npz')) != b['predictions_sha256']:
                    raise ValueError('Retained DML-DS evidence changed')
                ce_ref = dict(ce.reference(dict(dataset=ds, subject=u, seed=z), pair.split('_')[1]))
                teacher_ce = dict(ce.reference(dict(dataset=ds, subject=u, seed=z), pair.split('_')[0]))
                refs[f'{key}:{u}:{z}'] = dict(source_identity=j['context']['source_identity'],
                    baseline=b, legacy_AT_job=j['context']['legacy_AT_job'], ce_reference=ce_ref,
                    teacher_ce_reference=teacher_ce)
                address = f'{ds}:{u}:{z}'
                if address in splits: continue
                if source is None: source, outer, _, _ = data_for(ds, u, z, c)
                else: outer = _split_subject(source, ds, u, z, .3, .7)
                cal, test = outer['trial_uid_cal'].tolist(), outer['trial_uid_test'].tolist()
                records = []
                for k, (tr, val) in enumerate(cv.folds(outer['y_cal'], z, c)):
                    cv.split_calibration(outer, z, c, k, 'search')
                    records.append(dict(fold=k, train_uid_sha256=uid_hash([cal[i] for i in tr]),
                        validation_uid_sha256=uid_hash([cal[i] for i in val]),
                        train_count=len(tr), validation_count=len(val), validation_uids=[cal[i] for i in val]))
                expected = j['context']['source_identity']
                if (source.source_manifest_sha256 != expected['source_manifest_sha256'] or
                    uid_hash(cal) != expected['train_uid_sha256'] or uid_hash(test) != expected['test_uid_sha256']):
                    raise ValueError('Fixed outer source or trial split differs')
                splits[address] = dict(source_manifest_sha256=source.source_manifest_sha256,
                    calibration_uids=cal, outer_calibration_uid_sha256=uid_hash(cal),
                    outer_test_uid_sha256=uid_hash(test), folds=records)
    runtime, files = fingerprint()
    f = dict(config=c, runtime_sha256=runtime, code_sha256=files, weights=plan['weights'],
        recipes=recipes, references=refs, inner_splits=splits,
        source_parameter_yaml_sha256=sha(official.CONFIG), ce_parameter_yaml_sha256=sha(ce.CONFIG),
        ce_registry_sha256=sha(ce.REGISTRY), automatic_publication=False)
    write_json(path, f)
    return f


def make_job(c, f, case, u, z, profile, p, phase, fold=None, selection=None):
    if p['method'] != 'dml_ds': raise ValueError('Only DML-DS jobs are authorized')
    s = dict(experiment=RUN_ID, frozen_hash=digest(f), pair=case['pair'], dataset=case['dataset'],
        subject=u, seed=z, stage='D', profile=profile, phase=phase, epochs=100, method='dml_ds',
        parameters=p, selection_hash=digest(selection) if selection else None)
    if phase == 'search': s.update(inner_fold=fold, inner_folds=3)
    s['id'] = digest(s)
    return s


def make_jobs(c, f):
    jobs = []
    for u in range(9):
        for z in c['seeds']:
            for profile in c['profiles']:
                for case in c['cases']:
                    if u >= case['subjects']: continue
                    base = base_parameters(f['recipes'][case['pair'] + ':' + case['dataset']])
                    changes = case['D4'] if profile == 'D4' else c['profiles'][profile]
                    p = candidate(base, changes)
                    for k in range(3): jobs.append(make_job(c, f, case, u, z, profile, p, 'search', k))
    if len(jobs) != 1530 or len({j['id'] for j in jobs}) != 1530:
        raise ValueError('Expected 1530 distinct DML-DS validation jobs')
    return jobs


def complete(root, s):
    import fcntl
    if s['method'] != 'dml_ds': raise ValueError('Only DML-DS is authorized')
    out = folder(root, s)
    if not (out / 'completion.json').exists(): return False
    with (out / 'run.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError: return False
        return old.complete(root, s)


def select(c, root, jobs):
    # Reuse the existing OOF aggregation and continuous-CE tie break.
    scoped = copy.deepcopy(c)
    for case in scoped['cases']: case['stages'] = ['D']
    return cv.select(scoped, root, jobs, 'D')


def final_jobs(c, f, selection):
    jobs = []
    for case in c['cases']:
        winner = selection['selected'][case['pair'] + ':' + case['dataset']]
        for u in range(case['subjects']):
            for z in c['seeds']:
                jobs.append(make_job(c, f, case, u, z, winner['profile'], winner['parameters'], 'final', selection=selection))
    if len(jobs) != 102: raise ValueError('Expected 102 DML-DS final runs; no AT jobs')
    return jobs
