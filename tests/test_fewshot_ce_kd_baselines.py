from experiments.distill import run_fewshot_structure_kd as runner


def test_ce_disables_teacher_loss_and_kd_keeps_resolved_pair():
    pair = {'lam_kd': 0.3, 'temperature': 3.0}
    for method, weight in [('none', 0.0), ('kd', 0.3)]:
        kwargs = runner._method_kwargs(
            method, pair, {}, 666, 'BNCI2014001-4', 'mirepnet', 'eegnet', 0)
        assert kwargs['lam_kd'] == weight
        assert kwargs['temperature'] == 3.0
        assert 'feat_proto' not in kwargs
        assert 'relational' not in kwargs
        assert 'ea_kd' not in kwargs


def test_four_class_campaign_resolves_full_three_seed_paired_scope():
    resolved = runner.resolve_experiment(
        runner.PROJECT_ROOT / 'configs/experiments/fewshot/mirepnet_eegnet_0014_kd.yaml')
    assert resolved['scope']['methods'] == ['none', 'kd']
    assert resolved['scope']['seeds'] == [666, 667, 668]
    assert resolved['scope']['new_student_fits'] == 54
    assert resolved['dataset_configs']['BNCI2014001-4']['num_classes'] == 4
    assert resolved['scope']['split']['calibration_fraction'] == 0.3
