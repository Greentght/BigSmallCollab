import copy

import numpy as np
import pytest

from experiments.bidir import dml_four_protocol as p
from experiments.bidir.final_dml_config import load


def frozen():
    c = p.settings(); doc = load()
    return c, dict(recipes={x['pair'] + ':' + x['dataset']: doc[x['dataset']][p.label(x['pair'])]['dml_ds'] for x in c['cases']})


def test_current_candidate_preserves_previously_tuned_values():
    c, f = frozen()
    assert p.base_parameters(f['recipes']['cbramod_ifnet:BNCI2014001'])['student_head_lr_multiplier'] == .3
    assert p.base_parameters(f['recipes']['neurogpt_ifnet:AlexMI'])['student_aux_weights'] == [4, 1]
    for original in f['recipes'].values():
        actual = p.base_parameters(original)
        for key, value in original.items():
            if key != 'training_implementation': assert actual[key] == value


def test_complete_dml_only_search_and_final_cohorts():
    c, f = frozen(); jobs = p.make_jobs(c, f)
    assert len(jobs) == 1530 and len({s['id'] for s in jobs}) == 1530
    for case in c['cases']:
        for profile in c['profiles']:
            cohort = [s for s in jobs if (s['pair'], s['dataset'], s['profile']) == (case['pair'], case['dataset'], profile)]
            assert {(s['subject'], s['seed'], s['inner_fold']) for s in cohort} == {
                (u, z, k) for u in range(case['subjects']) for z in c['seeds'] for k in range(3)}
    selection = dict(selected={key: dict(profile='D0', parameters=p.base_parameters(v)) for key, v in f['recipes'].items()})
    final = p.final_jobs(c, f, selection)
    assert len(final) == 102 and {s['method'] for s in jobs + final} == {'dml_ds'}
    bad = copy.deepcopy(final[0]['parameters']); bad['method'] = 'dml_ds_at'
    with pytest.raises(ValueError, match='Only DML-DS'): p.make_job(c, f, c['cases'][0], 0, 666, 'D0', bad, 'final')


def test_candidates_preserve_randomness_and_nonsearched_settings():
    c, f = frozen()
    for case in c['cases']:
        base = p.base_parameters(f['recipes'][case['pair'] + ':' + case['dataset']])
        for name, changes in c['profiles'].items():
            trial = p.candidate(base, case['D4'] if name == 'D4' else changes)
            for key in ('seeds', 'batch_size', 'epochs', 'independent_model_and_head_rng', 'training_implementation', 'teacher'):
                assert trial[key] == base[key]
            assert min(trial['alpha_student'], trial['lambda_student_from_teacher'], trial['lambda_teacher_from_student']) > 0
        assert p.candidate(base, {}) == base


def test_inner_validation_never_uses_outer_test_trials():
    c = p.settings(); n = 30
    outer = dict(y_cal=np.repeat([0, 1], n // 2), x_cal_raw=np.zeros((n, 3, 1000)),
        trial_uid_cal=np.array([f'cal{i}' for i in range(n)]), y_test=np.array([0, 1]),
        x_test_raw=np.zeros((2, 3, 1000)), trial_uid_test=np.array(['test0', 'test1']))
    observed = []
    for k in range(3):
        split = p.split_calibration(outer, 666, c, k, 'search')
        assert not set(split['trial_uid_cal']) & set(split['trial_uid_test'])
        assert not set(split['trial_uid_test']) & set(outer['trial_uid_test'])
        observed.extend(split['trial_uid_test'])
    assert len(observed) == len(set(observed)) == n
    assert set(observed) == set(outer['trial_uid_cal'])
