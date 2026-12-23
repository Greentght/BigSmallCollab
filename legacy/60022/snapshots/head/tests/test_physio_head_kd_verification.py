"""Retained-result checks distinguish one-hot score memorization from saturation."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pytest
from experiments.bidir.verify_physio_head_kd_results import collapse_statistics,fold_coverage,exact_paired_counts


def test_one_hot_ridge_templates_collapse_without_saturated_probabilities():
    y=np.tile([0,1],10);z=np.eye(2)[y]
    result=collapse_statistics(z,y)
    assert result['class_template_collapse']
    assert result['within_class_score_variance_fraction']==0
    assert result['probability_saturation_fraction']==0
    assert result['accuracy']==100
    # Per-trial, class-independent logit shifts must not affect the diagnostic.
    shifted=collapse_statistics(z+np.arange(len(y))[:,None],y)
    assert shifted==result


def test_variable_physiology_and_constant_scores_are_separate_controls():
    y=np.tile([0,1],10);rng=np.random.default_rng(42)
    varied=collapse_statistics(np.eye(2)[y]+rng.normal(size=(20,2)),y)
    assert not varied['class_template_collapse']
    assert varied['within_class_score_variance_fraction']>0
    constant=collapse_statistics(np.zeros((20,2)),y)
    assert constant['degenerate_constant_scores']
    assert not constant['class_template_collapse']
    assert constant['class_template_r2'] is None


def test_independent_fold_coverage_rejects_duplicate_or_overlapping_rows():
    rows=np.arange(20)
    good=[dict(train=np.setdiff1d(rows,rows[i::5]).tolist(),held_out=rows[i::5].tolist()) for i in range(5)]
    fold_coverage(good,20)
    bad=[dict(r) for r in good];bad[0]=dict(train=good[0]['train']+[0],held_out=good[0]['held_out'])
    with pytest.raises(ValueError):fold_coverage(bad,20)
    with pytest.raises(ValueError):fold_coverage(good[:-1]+good[:1],20)


def test_exact_seed_averaged_count_differences_preserve_true_ties():
    a=[dict(subject=s,seed=z,correct=c,total=101) for s in range(9) for z,c in zip([666,667,668],[60,61,62])]
    b=[dict(subject=s,seed=z,correct=c,total=101) for s in range(9) for z,c in zip([666,667,668],[62,60,61])]
    result=exact_paired_counts(a,b)
    assert result['delta']==0 and result['ci95_low']==0 and result['ci95_high']==0
    assert result['wins']==result['losses']==0 and result['ties']==9
    assert exact_paired_counts(a[:-1],b) is None
    with pytest.raises(ValueError):exact_paired_counts(a[:-1]+a[:1],b)


def test_exact_count_pairing_uses_equal_seed_means_not_sample_pooling():
    from fractions import Fraction
    a=[dict(subject=s,seed=z,correct=1,total=n) for s in range(9) for z,n in zip([666,667,668],[2,3,4])]
    b=[dict(row,correct=0) for row in a]
    result=exact_paired_counts(a,b)
    expected=float(100*(Fraction(1,2)+Fraction(1,3)+Fraction(1,4))/3)
    assert result['delta']==expected and result['ci95_low']==expected and result['ci95_high']==expected
    assert result['delta']!=100*3/9 and result['wins']==9
