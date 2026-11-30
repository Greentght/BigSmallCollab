import copy

import pytest
import yaml

from experiments.bidir import dml_parameter_catalog as catalog


def test_parameter_only_export_preserves_actual_optimizers_and_losses():
    actual = yaml.safe_load(catalog.CATALOG.read_text())
    rebuilt, _ = catalog.build()
    assert actual == rebuilt
    rows, _, _ = catalog.initial_parameters()
    for dataset, pair, parameters in catalog.entries(actual):
        source_pair = parameters['teacher_model_name'].lower() + '_' + parameters['student_model_name'].lower()
        source = rows[source_pair, dataset]
        assert parameters['batch_size'] == source['batch_size']
        for role, old_key in [('teacher', 'big_training'), ('student', 'small_training')]:
            for field in ('lr', 'weight_decay'):
                assert parameters[role][field] == source[old_key][field]
            assert parameters[role]['optimizer_type'] == source[old_key]['optimizer']
        loss = source['directional_loss_parameters']
        assert parameters['alpha_teacher'] == loss['big_DS']
        assert parameters['alpha_student'] == loss['small_DS']
        assert parameters['lambda_teacher_from_student'] == loss['big_from_small_KL']
        assert parameters['lambda_student_from_teacher'] == loss['small_from_big_KL']
        assert parameters['temperature'] == loss['temperature']


@pytest.mark.parametrize('field', ['scores', 'accuracy_percent', 'none_accuracy_percent', 'ci95_low'])
def test_result_fields_are_rejected_even_if_nested(field):
    actual = yaml.safe_load(catalog.CATALOG.read_text())
    changed = copy.deepcopy(actual)
    changed['BNCI2014004']['CBraMod-IFNet']['dml_ds']['student'][field] = 99.99
    with pytest.raises(ValueError, match='Result field is forbidden'):
        catalog.validate(changed)


def test_pending_parameters_are_explicitly_not_final():
    actual = yaml.safe_load(catalog.CATALOG.read_text())
    pending = {(ds, pair) for ds, pair, p in catalog.entries(actual) if p['parameter_status'] == 'tuning_in_progress'}
    expected = {('BNCI2014001', 'CBraMod-IFNet'), ('BNCI2014004', 'MIRepNet-ADFCNN'),
                ('BNCI2014004', 'NeuroGPT-IFNet'), ('BNCI2015001', 'NeuroGPT-IFNet'), ('AlexMI', 'NeuroGPT-IFNet')}
    assert pending == expected or not pending
    for ds, pair in pending:
        p = actual[ds][pair]['dml_ds']
        assert 'search_config' in p and p['current_parameters'].startswith('previously_selected')
    if not pending:
        for ds, pair in expected:
            p = actual[ds][pair]['dml_ds']
            assert p['parameter_origin'] in ('local_search_completed', 'teacher_direction_completed')
            assert 'current_parameters' not in p
