import copy

import pytest
import yaml

from experiments.bidir import record_dml_successes as registry
from experiments.bidir.dml_parameter_catalog import entries, validate


def test_all_original_successes_and_selected_recipes_are_preserved():
    saved = yaml.safe_load(registry.REGISTRY.read_text())
    validate(saved)
    rows = list(entries(saved)); assert len(rows) == 45
    fixed = sum(p['parameter_status'] == 'fixed' for _, _, p in rows)
    assert fixed in (40, 45)
    assert sum(p['parameter_status'] == 'tuning_in_progress' for _, _, p in rows) == 45-fixed


def test_extension_cannot_change_existing_recipes_or_metadata():
    original = dict(epochs=100, recipes=[dict(pair='cbramod_ifnet', dataset='001', small_training={'lr': .001})])
    extended = copy.deepcopy(original)
    extended['recipes'].append(dict(pair='mirepnet_ifnet', dataset='004', source_kind='original_dml_ds_above_student_ce',
        actual_epochs=100, seeds=[666, 667, 668], scores={'ifnet': {'accuracy_percent': 81., 'none_accuracy_percent': 80.}}))
    registry.validate_extension(original, extended)
    changed = copy.deepcopy(extended); changed['recipes'][0]['small_training']['lr'] = .003
    with pytest.raises(ValueError, match='Original selected recipes changed'):
        registry.validate_extension(original, changed)
    changed = copy.deepcopy(extended); changed['epochs'] = 20
    with pytest.raises(ValueError, match='metadata changed'):
        registry.validate_extension(original, changed)
    changed = copy.deepcopy(extended); changed['recipes'].append(copy.deepcopy(changed['recipes'][-1]))
    with pytest.raises(ValueError, match='Duplicate'):
        registry.validate_extension(original, changed)


def test_recorded_training_overrides_config_defaults_and_hash_must_match(tmp_path, monkeypatch):
    config = tmp_path / 'configs/experiments/original.yaml'; config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(dict(alpha=.5, temperature=2., **{'lambda': .25},
                                       calibration_fraction=.3, test_fraction=.7)))
    code = tmp_path / 'experiments/bidir/run_original.py'; code.parent.mkdir(parents=True)
    code.write_text('# verified source: clip_grad_norm_ and np.cos\n')
    identity = dict(pair='cbramod_ifnet', batch_size=16,
        big_training={'optimizer': 'adamw', 'lr': .0003, 'weight_decay': .1},
        small_training={'optimizer': 'adamw', 'lr': .003, 'weight_decay': .001},
        code_sha256={str(config.relative_to(tmp_path)): registry.sha(config), str(code.relative_to(tmp_path)): registry.sha(code)})
    monkeypatch.setattr(registry, 'ROOT', tmp_path)
    actual = registry.extract_parameters(identity)
    assert actual['small_training']['lr'] == .003 and actual['small_training']['weight_decay'] == .001
    assert actual['big_training']['epochs'] == 100
    config.write_text(config.read_text() + '# changed\n')
    with pytest.raises(ValueError, match='no longer matches'):
        registry.extract_parameters(identity)
