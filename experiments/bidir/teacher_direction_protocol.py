"""Bounded teacher optimizer and directional-KL tuning on five few-shot settings."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from statistics import mean

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json, fingerprint as base_fingerprint
from experiments.storage import require_external_output, require_report_output

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_teacher_direction_v1.yaml'
PREVIOUS = ROOT / 'results/dml_ds_parameter_batch2_fewshot_100_v1'
BASE_KEYS = ('alpha_big', 'alpha', 'weight', 'weight_big', 'temperature', 'batch_size',
             'student_lr', 'student_wd_scale', 'student_weight_decay', 'teacher_lr', 'teacher_weight_decay')


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    expected = {('cbramod_ifnet', 'BNCI2014001'), ('mirepnet_adfcnn', 'BNCI2014004'),
                ('neurogpt_ifnet', 'BNCI2014004'), ('neurogpt_ifnet', 'BNCI2015001'), ('neurogpt_ifnet', 'AlexMI')}
    if cfg['epochs'] != 100 or cfg['seeds'] != [666, 667, 668] or len(cfg['cases']) != 5:
        raise ValueError('Unexpected experiment budget')
    if {(c['pair'], c['dataset']) for c in cfg['cases']} != expected or sum(c['subjects'] for c in cfg['cases']) != 47:
        raise ValueError('Only the five authorized settings may run')
    for case in cfg['cases']:
        if set(case['base']) != set(BASE_KEYS) or list(case['teacher_candidates']) != [f'C{i}' for i in range(5)]:
            raise ValueError('Missing base parameters or teacher candidates')
        if list(case['direction_candidates']) != [f'D{i}' for i in range(5)]:
            raise ValueError('Expected exactly five direction candidates')
        base = case['base']
        for index, p in enumerate(case['teacher_candidates'].values()):
            if set(p) != {'teacher_lr', 'teacher_weight_decay'} or p['teacher_lr'] <= 0 or p['teacher_weight_decay'] < 0:
                raise ValueError('Invalid teacher optimizer setting')
            changed = {k for k in p if p[k] != base[k]}
            expected_change = set() if index == 0 else {'teacher_lr'} if index < 3 else {'teacher_weight_decay'}
            if changed != expected_change:
                raise ValueError('Teacher candidates must alter only their declared parameter')
        if case['direction_candidates']['D0'] != {k: base[k] for k in ('weight', 'weight_big')}:
            raise ValueError('D0 must retain the current directions')
        if len({digest(p) for p in case['direction_candidates'].values()}) != 5:
            raise ValueError('Duplicate direction candidates')
        if any(set(p) != {'weight', 'weight_big'} or min(p.values()) <= 0 for p in case['direction_candidates'].values()):
            raise ValueError('Both KL directions must remain enabled')
    return cfg


def roots(cfg):
    return require_external_output(cfg['output_root']), require_report_output(ROOT / cfg['report_root'] / 'manifest_C.json').parent


def fingerprint():
    _, files = base_fingerprint()
    dependencies = ['queue_param_batch1.py', 'param_batch1_protocol.py', 'param_batch2_protocol.py', 'queue_nine_tuning.py']
    numerical_entries = ['teacher_direction_protocol.py', 'queue_teacher_direction.py', 'run_teacher_direction.py']
    paths = [CONFIG, *(ROOT / 'experiments/bidir' / name for name in dependencies + numerical_entries)]
    for p in paths:
        files[str(p.relative_to(ROOT))] = sha(p)
    # Human-facing catalogs and generated reports are not numerical inputs.
    return digest(files), files


def folder(root, spec):
    return Path(root) / spec['stage'] / spec['id']


def result_path(root, spec):
    return Path(spec['reuse']['evaluation']) if 'reuse' in spec else folder(root, spec) / 'evaluation.json'


def reference(path):
    p = Path(path)
    return dict(evaluation=str(p), evaluation_sha256=sha(p), predictions_sha256=sha(p.with_name('predictions.npz')))


def check_parameters(document, spec):
    identity = document['identity']; original = document['job']
    expected_scope = 'test' if spec['phase'] == 'final' else 'validation'
    if document['epochs'] != 100 or document['evaluation_scope'] != expected_scope or document['method'] != 'dml_ds':
        raise ValueError('Reference scope or method differs')
    for key in ('pair', 'dataset', 'subject', 'seed'):
        if original[key] != spec[key]:
            raise ValueError(f'Reference identity differs: {key}')
    loss = identity['directional_loss_parameters']
    for key, actual in [('teacher_lr', identity['big_training']['lr']),
                        ('teacher_weight_decay', identity['big_training']['weight_decay']),
                        ('student_lr', identity['small_training']['lr']),
                        ('student_weight_decay', identity['small_training']['weight_decay']),
                        ('batch_size', identity['batch_size']), ('alpha_big', loss['big_DS']),
                        ('alpha', loss['small_DS']), ('weight', loss['small_from_big_KL']),
                        ('weight_big', loss['big_from_small_KL']), ('temperature', loss['temperature'])]:
        if abs(float(actual)-float(spec[key])) > 1e-14:
            raise ValueError(f'Actual optimizer or loss parameter differs: {key}')


def complete(root, spec):
    path = result_path(root, spec)
    if 'reuse' in spec:
        ref = spec['reuse']
        if sha(path) != ref['evaluation_sha256'] or sha(path.with_name('predictions.npz')) != ref['predictions_sha256']:
            raise ValueError('Reused result changed')
    else:
        marker = path.with_name('completion.json')
        if not marker.exists():
            return False
        expected = dict(job_id=spec['id'], evaluation_sha256=sha(path), predictions_sha256=sha(path.with_name('predictions.npz')))
        if json.loads(marker.read_text()) != expected:
            raise ValueError('Retained completion identity differs')
    document = json.loads(path.read_text())
    if 'reuse' not in spec and document['job'] != spec:
        raise ValueError('Retained job differs')
    check_parameters(document, spec)
    return True


def runtime_config(cfg, spec):
    result = copy.deepcopy(cfg); big, small = spec['pair'].split('_')
    result['teacher_training'][big].update(lr=spec['teacher_lr'], weight_decay=spec['teacher_weight_decay'])
    if abs(result['student_training'][small]['weight_decay'] * spec['student_wd_scale'] - spec['student_weight_decay']) > 1e-14:
        raise ValueError('Student WD scale differs from its actual fixed value')
    return result


def job(cfg, frozen, case, subject, seed, stage, profile, selection=None, c_jobs=None):
    if stage not in ('C', 'D', 'final'):
        raise ValueError('Unknown stage')
    values = dict(case['base']); teacher_profile = 'C0'
    if stage == 'C':
        teacher_profile = profile
        values.update(case['teacher_candidates'][profile])
    else:
        key = case['pair'] + ':' + case['dataset']
        teacher_profile = selection['teacher_selected'][key]
        values.update(case['teacher_candidates'][teacher_profile])
        values.update(case['direction_candidates'][profile])
    spec = dict(experiment=cfg['experiment_id'], frozen_hash=digest(frozen), pair=case['pair'], dataset=case['dataset'],
        subject=subject, seed=seed, stage=stage, phase='final' if stage == 'final' else 'search',
        profile=profile, teacher_profile=teacher_profile, epochs=100, **values,
        selection_hash=digest(selection) if selection else None)
    key = f"{case['pair']}:{case['dataset']}:{subject}:{seed}"
    if stage == 'C' and profile == 'C0':
        spec['reuse'] = frozen['baseline_results'][key]['search']
    elif stage == 'D' and profile == 'D0':
        matches = [s for s in c_jobs if (s['pair'], s['dataset'], s['subject'], s['seed'], s['profile']) ==
                   (case['pair'], case['dataset'], subject, seed, teacher_profile)]
        if len(matches) != 1 or not complete(roots(cfg)[0], matches[0]):
            raise ValueError('D0 requires the completed selected teacher candidate')
        spec['reuse'] = reference(result_path(roots(cfg)[0], matches[0]))
    elif stage == 'final' and teacher_profile == 'C0' and profile == 'D0':
        spec['reuse'] = frozen['baseline_results'][key]['final']
    spec['id'] = digest(spec)
    return spec


def make_jobs(cfg, frozen, stage, selection=None, c_jobs=None):
    names = [f'{stage}{i}' for i in range(5)]
    return [job(cfg, frozen, case, s, z, stage, names[(i+offset) % 5], selection, c_jobs)
            for s in range(12) for z in cfg['seeds'] for offset in range(5)
            for i, case in enumerate(cfg['cases']) if s < case['subjects']]


def select(cfg, root, jobs, stage, previous=None):
    selected, scores = {}, {}
    for case in cfg['cases']:
        values = {}
        for p in range(5):
            profile = stage + str(p)
            group = [s for s in jobs if (s['pair'], s['dataset'], s['profile']) == (case['pair'], case['dataset'], profile)]
            expected = {(s, z) for s in range(case['subjects']) for z in cfg['seeds']}
            if len(group) != len(expected) or {(s['subject'], s['seed']) for s in group} != expected:
                raise ValueError('Selection requires complete unique subject/seed cohorts')
            if any(s['phase'] != 'search' or not complete(root, s) for s in group):
                raise ValueError('Only completed calibration-validation results can select parameters')
            docs = [json.loads(result_path(root, s).read_text()) for s in group]
            values[profile] = mean(d['models'][case['pair'].split('_')[1]]['balanced_accuracy'] for d in docs)
        key = case['pair'] + ':' + case['dataset']; selected[key] = max(values, key=values.get); scores[key] = values
    result = dict(stage=stage, metric='student_validation_balanced_accuracy', selected=selected, scores=scores,
                  test_data_used=False, tie_break=f'{stage}0_then_configuration_order')
    result['teacher_selected'] = selected if stage == 'C' else previous['teacher_selected']
    if previous:
        result['teacher_selection_hash'] = digest(previous)
    return result
