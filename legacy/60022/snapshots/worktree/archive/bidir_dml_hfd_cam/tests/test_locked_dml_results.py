import copy

import pytest

from experiments.bidir.locked_dml_results import matched_at_version,check_recipe


def test_old_at_is_not_relabelled_as_at_for_a_new_tuned_baseline():
    default=dict(baseline='/old/evaluation.json',baseline_sha256='old')
    assert matched_at_version('/old/evaluation.json','old',default)=='fixed'
    assert matched_at_version('/new/evaluation.json','new',default) is None
    assert matched_at_version('/old/evaluation.json','changed',default) is None
    tuned=dict(baseline=dict(evaluation='/new/evaluation.json',evaluation_sha256='new'))
    assert matched_at_version('/new/evaluation.json','new',default,tuned)=='tuned'
    assert matched_at_version('/new/evaluation.json','other',default,tuned) is None


def test_registered_parameters_must_match_actual_optimizer_and_directional_losses():
    parameters=dict(teacher=dict(optimizer_type='adamw',lr=.0003,weight_decay=.1),
        student=dict(optimizer_type='adamw',lr=.001,weight_decay=.01),batch_size=8,
        alpha_teacher=.5,alpha_student=.25,lambda_teacher_from_student=.1,
        lambda_student_from_teacher=.05,temperature=4)
    actual=dict(big_training=dict(optimizer='adamw',lr=.0003,weight_decay=.1),
        small_training=dict(optimizer='adamw',lr=.001,weight_decay=.01),batch_size=8,
        directional_loss_parameters=dict(big_DS=.5,small_DS=.25,big_from_small_KL=.1,
                                         small_from_big_KL=.05,temperature=4))
    check_recipe(actual,parameters)
    for field in ('lr','weight_decay'):
        wrong=copy.deepcopy(actual);wrong['small_training'][field]*=2
        with pytest.raises(ValueError,match='parameter differs'):check_recipe(wrong,parameters)
    wrong=copy.deepcopy(actual);wrong['directional_loss_parameters']['small_from_big_KL']=.25
    with pytest.raises(ValueError,match='objective differs'):check_recipe(wrong,parameters)
    wrong=copy.deepcopy(actual);wrong['batch_size']=16
    with pytest.raises(ValueError,match='batch differs'):check_recipe(wrong,parameters)
