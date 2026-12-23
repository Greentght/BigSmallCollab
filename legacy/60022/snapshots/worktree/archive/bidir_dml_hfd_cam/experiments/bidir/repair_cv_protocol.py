"""Three-fold calibration-only selection for the eight authorized repair settings."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.model_selection import StratifiedKFold
import yaml

from experiments.bidir import repair_eight_protocol as old
from experiments.bidir.repair_eight_protocol import (
    ROOT, digest, sha, write_json, roots, label, defaults, job, folder, final_jobs)
from experiments.bidir.repair_eight_progress import complete

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_repair_cv3_v1.yaml'


def settings():
    c = yaml.safe_load(CONFIG.read_text())
    original = old.settings()
    for field in ('cases', 'D', 'B', 'methods', 'epochs', 'seeds', 'cpu_threads',
                  'dataloader_workers', 'new_ce_or_ds_only_jobs', 'calibration_fraction', 'test_fraction'):
        if c[field] != original[field]:
            raise ValueError('Three-fold search must retain the authorized scope and budget')
    if c['inner_folds'] != 3 or c['selection_metric'] != 'student_oof_validation_accuracy':
        raise ValueError('Exactly three calibration folds and OOF selection are required')
    if c['tie_break'] != 'student_oof_cross_entropy_then_candidate_order':
        raise ValueError('Unexpected selection criterion')
    return c


def fingerprint():
    _, files = old.fingerprint()
    for path in (CONFIG, Path(__file__), ROOT / 'experiments/bidir/run_repair_cv.py'):
        files[str(path.relative_to(ROOT))] = sha(path)
    return digest(files), files


def uid_hash(uids):
    return hashlib.sha256(json.dumps(list(uids), ensure_ascii=False).encode()).hexdigest()


def folds(y, seed, c):
    y = np.asarray(y)
    if min(np.unique(y, return_counts=True)[1]) < c['inner_folds']:
        raise ValueError('Every class must support three stratified validation folds')
    return list(StratifiedKFold(n_splits=c['inner_folds'], shuffle=True,
        random_state=seed + c['inner_seed_offset']).split(np.zeros(len(y)), y))


def split_calibration(outer, seed, c, fold, phase):
    if phase == 'final':
        return old_split_check(outer, outer, phase)
    if phase != 'search' or fold not in range(c['inner_folds']):
        raise ValueError('Invalid CV fold or evaluation phase')
    train, val = folds(outer['y_cal'], seed, c)[fold]
    result = {k: outer[k][train] for k in ('x_cal_raw', 'y_cal', 'trial_uid_cal')}
    result.update({dst: outer[src][val] for dst, src in (
        ('x_test_raw', 'x_cal_raw'), ('y_test', 'y_cal'), ('trial_uid_test', 'trial_uid_cal'))})
    return old_split_check(result, outer, phase)


def old_split_check(result, outer, phase):
    train, val = set(result['trial_uid_cal']), set(result['trial_uid_test'])
    if train & val or len(train) != len(result['y_cal']) or len(val) != len(result['y_test']):
        raise ValueError('Overlapping or duplicate trials')
    if phase == 'search' and ((train | val) != set(outer['trial_uid_cal']) or
                             (train | val) & set(outer['trial_uid_test'])):
        raise ValueError('Inner folds must partition only the calibration set')
    return result


def prepare(c):
    from experiments.bidir import final_dml_config as official
    from experiments.bidir.run_mirepnet_fewshot_8_30 import data_for, _split_subject
    root, report = roots(c)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = root / 'frozen.json'
    if path.exists():
        f = json.loads(path.read_text())
        if f['config'] != c or f['runtime_sha256'] != fingerprint()[0]:
            raise ValueError('Frozen CV configuration or numerical implementation changed')
        return f
    document = official.verify_published()
    plan = json.loads((official.REPORT / 'reproduction_manifest.json').read_text())
    lookup = {(j['pair'], j['dataset'], j['subject'], j['seed'], j['spec']['method']): j for j in plan['jobs']}
    refs, recipes, splits = {}, {}, {}
    for case in c['cases']:
        key = case['pair'] + ':' + case['dataset']
        recipes[key] = document[case['dataset']][label(case['pair'])]
        for u in range(case['subjects']):
            source = None
            for z in c['seeds']:
                j = lookup[case['pair'], case['dataset'], u, z, 'dml_ds']
                at = lookup[case['pair'], case['dataset'], u, z, 'dml_ds_at']
                atpath = Path(at['output']) / 'evaluation.json' if official.completion(at) else Path(at['context']['reference_evaluation'])
                ref = j['context']['source_identity']
                refs[f'{key}:{u}:{z}'] = dict(source_identity=ref, baseline=j['context']['baseline'],
                    at_reference=dict(evaluation=str(atpath), evaluation_sha256=sha(atpath),
                        predictions_sha256=sha(atpath.with_name('predictions.npz'))),
                    legacy_AT_job=j['context']['legacy_AT_job'])
                address = f"{case['dataset']}:{u}:{z}"
                if address not in splits:
                    if source is None:
                        source, outer, _, _ = data_for(case['dataset'], u, z, c)
                    else:
                        outer = _split_subject(source, case['dataset'], u, z, c['calibration_fraction'], c['test_fraction'])
                    cal, test = outer['trial_uid_cal'].tolist(), outer['trial_uid_test'].tolist()
                    records = []
                    for k, (train, val) in enumerate(folds(outer['y_cal'], z, c)):
                        split_calibration(outer, z, c, k, 'search')
                        records.append(dict(fold=k, train_uid_sha256=uid_hash([cal[i] for i in train]),
                            validation_uid_sha256=uid_hash([cal[i] for i in val]),
                            train_count=len(train), validation_count=len(val),
                            validation_uids=[cal[i] for i in val]))
                    splits[address] = dict(source_manifest_sha256=source.source_manifest_sha256,
                        calibration_uids=cal, outer_calibration_uid_sha256=uid_hash(cal),
                        outer_test_uid_sha256=uid_hash(test), folds=records)
                actual = splits[address]
                if (actual['source_manifest_sha256'] != ref['source_manifest_sha256'] or
                    actual['outer_calibration_uid_sha256'] != ref['train_uid_sha256'] or
                    actual['outer_test_uid_sha256'] != ref['test_uid_sha256']):
                    raise ValueError('CV outer split differs from its matched historical source')
    runtime, files = fingerprint()
    f = dict(config=c, runtime_sha256=runtime, code_sha256=files, weights=plan['weights'],
             recipes=recipes, references=refs, inner_splits=splits,
             source_parameter_yaml_sha256=sha(official.CONFIG))
    write_json(path, f)
    return f


def make_jobs(c, f, stage, selection=None):
    result = []
    for s in old.make_jobs(c, f, stage, selection):
        for fold in range(c['inner_folds']):
            spec = copy.deepcopy(s)
            spec.pop('id')
            spec.update(inner_fold=fold, inner_folds=c['inner_folds'])
            spec['id'] = digest(spec)
            result.append(spec)
    if len(result) != 1575 or len({s['id'] for s in result}) != len(result):
        raise ValueError('Expected 1575 unique three-fold search jobs')
    return result


def oof_metrics(c, f, root, case, cohort):
    expected = {(u, z, k) for u in range(case['subjects']) for z in c['seeds'] for k in range(c['inner_folds'])}
    if len(cohort) != len(expected) or {(s['subject'], s['seed'], s['inner_fold']) for s in cohort} != expected:
        raise ValueError('Missing or duplicate CV subject/seed/fold')
    records = {}
    for s in cohort:
        if s['phase'] != 'search' or not complete(root, s):
            raise ValueError('OOF selection requires completed validation runs')
        out = folder(root, s)
        doc = json.loads((out / 'evaluation.json').read_text())
        with np.load(out / 'predictions.npz', allow_pickle=False) as pred:
            values = {k: pred[k].copy() for k in pred.files}
        address = f"{s['dataset']}:{s['subject']}:{s['seed']}"
        split = f['inner_splits'][address]['folds'][s['inner_fold']]
        if values['uids'].astype(str).tolist() != split['validation_uids']:
            raise ValueError('Validation predictions differ from the frozen inner fold')
        records[s['subject'], s['seed'], s['inner_fold']] = (values, doc)
    models = case['pair'].split('_'); results = {m: {} for m in models}
    for u in range(case['subjects']):
        for z in c['seeds']:
            parts = [records[u, z, k] for k in range(c['inner_folds'])]
            uids = np.concatenate([v['uids'] for v, _ in parts]).astype(str).tolist()
            calibration = f['inner_splits'][f"{case['dataset']}:{u}:{z}"]['calibration_uids']
            if len(uids) != len(calibration) or len(set(uids)) != len(uids) or set(uids) != set(calibration):
                raise ValueError('Each calibration trial must have exactly one OOF prediction')
            y = np.concatenate([v['y'] for v, _ in parts])
            for model in models:
                pred = np.concatenate([v[model] for v, _ in parts])
                nll = sum(d['validation_cross_entropy'][model]['sum'] for _, d in parts) / len(y)
                if not np.isfinite(nll):
                    raise ValueError('Nonfinite OOF cross entropy')
                results[model][u, z] = dict(accuracy=Fraction(int((pred == y).sum()) * 100, len(y)),
                    balanced_accuracy=mean(Fraction(int((pred[y == k] == k).sum()) * 100,
                        int((y == k).sum())) for k in np.unique(y)), cross_entropy=nll)
    return {model: {metric: mean(mean(results[model][u, z][metric] for u in range(case['subjects']))
            for z in c['seeds']) for metric in ('accuracy', 'balanced_accuracy', 'cross_entropy')}
            for model in models}


def choose(values):
    """Accuracy first, continuous validation CE second, frozen candidate order last."""
    return min(values, key=lambda profile: (-values[profile]['accuracy'], values[profile]['cross_entropy']))


def select(c, root, jobs, stage):
    f = json.loads((Path(root) / 'frozen.json').read_text())
    chosen, scores = {}, {}
    for case in c['cases']:
        if stage not in case['stages']:
            continue
        key = case['pair'] + ':' + case['dataset']; values = {}; params = {}
        small = case['pair'].split('_')[1]
        for i in range(5):
            profile = stage + str(i)
            cohort = [s for s in jobs if (s['pair'], s['dataset'], s['profile']) == (case['pair'], case['dataset'], profile)]
            values[profile] = oof_metrics(c, f, root, case, cohort)[small]
            params[profile] = cohort[0]['parameters']
        winner = choose(values)
        chosen[key] = dict(profile=winner, parameters=params[winner])
        scores[key] = {profile: dict(accuracy_percent=float(v['accuracy']),
            balanced_accuracy_percent=float(v['balanced_accuracy']), cross_entropy=float(v['cross_entropy']),
            numerator=v['accuracy'].numerator, denominator=v['accuracy'].denominator) for profile, v in values.items()}
    return dict(stage=stage, metric=c['selection_metric'], selected=chosen, scores=scores,
        inner_folds=3, test_data_used=False, tie_break=c['tie_break'])
