import json
from fractions import Fraction

import numpy as np
import pytest

from experiments.bidir.report_dml_at_inventory import aggregate,same_trials,source,checked


def test_complete_three_seed_cohort_is_required_for_equal_weight_subject_mean():
    rows=[dict(subject=s,seed=z,score=10*s+z) for s in range(2) for z in (666,667,668)]
    assert aggregate(rows,2,'score')==672
    for incomplete in [rows[:-1],rows[:-1]+[rows[0]]]:
        with pytest.raises(ValueError,match='Incomplete or duplicate'):aggregate(incomplete,2,'score')


def test_actual_predictions_override_a_claimed_score_and_hash_is_checked(tmp_path):
    p=tmp_path/'evaluation.json'
    p.write_text(json.dumps(dict(epochs=100,evaluation_scope='test',identity=dict(smoke=False),accuracy=99.)))
    np.savez_compressed(p.with_name('predictions.npz'),uids=['a','b','c','d'],y=[0,0,0,1],ifnet=[0,0,1,1])
    d=source(str(p))
    assert d['metrics']['ifnet']['accuracy']==75.
    assert d['metrics']['ifnet']['balanced_accuracy']==pytest.approx(100*5/6)
    with pytest.raises(ValueError,match='hash changed'):checked(str(p),'invented hash')


def test_exact_prediction_counts_keep_true_ties_equal_before_strict_coloring():
    rows=[dict(subject=0,seed=z,score=33.33333333333334,_exact=dict(score=Fraction(100,3))) for z in (666,667,668)]
    assert aggregate(rows,1,'score')==float(Fraction(100,3))


def test_non100_epoch_and_validation_sources_cannot_enter_the_report(tmp_path):
    for name,epochs,scope in [('short',20,'test'),('validation',100,'validation')]:
        p=tmp_path/(name+'.json');p.write_text(json.dumps(dict(epochs=epochs,evaluation_scope=scope,identity=dict(smoke=False))))
        with pytest.raises(ValueError):source(str(p))


def test_comparisons_require_same_trial_order_labels_and_source():
    d=dict(uids=['a','b'],truth=[0,1],identity=dict(source_manifest_sha256='x',train_uid_sha256='y'))
    same_trials(d,d)
    with pytest.raises(ValueError,match='different test trials'):
        same_trials(d,{**d,'truth':[1,0]})
    with pytest.raises(ValueError,match='different sources'):
        same_trials(d,{**d,'identity':dict(source_manifest_sha256='z',train_uid_sha256='y')})
