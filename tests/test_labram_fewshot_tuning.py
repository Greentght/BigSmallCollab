"""Check split isolation and training-only hyperparameter selection."""
import numpy as np
import pytest
from experiments.finetune.tune_labram_fewshot import inner_split, choose


def test_inner_validation_stays_in_support_and_covers_classes():
    labels = np.repeat(np.arange(4), [21, 22, 21, 22])
    fit, val = inner_split(labels, 666, .2)
    assert not set(fit) & set(val)
    assert set(fit) | set(val) == set(range(len(labels)))
    assert set(labels[fit]) == set(labels[val]) == {0, 1, 2, 3}
    fit2, val2 = inner_split(labels, 666, .2)
    np.testing.assert_array_equal(fit, fit2)
    np.testing.assert_array_equal(val, val2)


def record(losses, accuracies, fake_test_score):
    return dict(accuracy_pct=fake_test_score, history=[dict(validation_loss=loss,
        validation_accuracy_pct=accuracy) for loss, accuracy in zip(losses, accuracies)])


def test_selection_uses_equal_subject_validation_loss_and_common_epoch():
    # Tempting outer-test scores must have no influence on the decision.
    candidates = {.001: [record([.6, .7], [70, 70], 100), record([1.0, .7], [60, 60], 100)],
                  .0001: [record([.8, .4], [40, 80], 0), record([.8, .6], [40, 60], 0)]}
    winner = choose(candidates)
    assert winner['lr'] == .0001
    assert winner['epochs'] == 2
    assert winner['validation_loss'] == pytest.approx(.5)
    assert winner['validation_accuracy_pct'] == 70
    candidates[.0001][0]['history'][0]['validation_loss'] = float('nan')
    with pytest.raises(ValueError):
        choose(candidates)
