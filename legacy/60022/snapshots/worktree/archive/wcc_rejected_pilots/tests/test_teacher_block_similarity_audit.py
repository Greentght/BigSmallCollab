"""Unit tests for inter-block Unbiased CKA, direct cosine, effective rank, and logit correlation."""
from __future__ import annotations

import numpy as np

from diagnostics.teacher_block_similarity_audit import (
    direct_cosine_matrix,
    feature_stats_from_matrix,
    logit_similarity_matrices,
    standard_biased_linear_cka_matrix,
    unbiased_linear_cka_matrix,
)


def test_unbiased_cka_eliminates_high_dim_finite_sample_bias():
    rng = np.random.default_rng(42)
    # N=202 trials, D=17600 features (exact CBraMod Flatten dimension!)
    X = rng.standard_normal((202, 17600)) + 5.0  # include large non-zero mean shift
    Y = rng.standard_normal((202, 17600)) - 3.0

    # Standard biased CKA is artificially > 0.95 on pure independent noise when D >> N!
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    biased = standard_biased_linear_cka_matrix([Xc @ Xc.T, Yc @ Yc.T])[0, 1]
    assert biased > 0.90

    # Unbiased CKA is ~0.00 on pure independent noise even when D = 17600 >> N = 202 and mean != 0!
    unbiased = unbiased_linear_cka_matrix([X @ X.T, Y @ Y.T])[0, 1]
    assert abs(unbiased) < 0.05


def test_unbiased_cka_scale_shift_and_orthogonal_invariance():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 64))
    # Random orthogonal matrix Q [64, 64], scale 7.5, and arbitrary shift
    Q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    Y = 7.5 * (X @ Q) + rng.standard_normal((1, 64)) * 10.0

    mat = unbiased_linear_cka_matrix([X @ X.T, Y @ Y.T])
    assert abs(mat[0, 1] - 1.0) < 1e-6


def test_direct_cosine_effective_rank_and_logit_matrices():
    rng = np.random.default_rng(99)
    F1 = rng.standard_normal((50, 32))
    F2 = 3.0 * F1  # pure scale inflation -> cosine = 1.0, identical effective rank
    cos_m = direct_cosine_matrix([F1, F2])
    assert abs(cos_m[0, 1] - 1.0) < 1e-6

    s1 = feature_stats_from_matrix(F1)
    s2 = feature_stats_from_matrix(F2)
    assert abs(s2['mean_l2_norm'] / s1['mean_l2_norm'] - 3.0) < 1e-6
    assert abs(s1['effective_rank'] - s2['effective_rank']) < 1e-6

    logits = np.zeros((2, 4, 2), dtype=np.float32)
    logits[0] = [[1.0, -1.0], [-2.0, 2.0], [0.5, -0.5], [-1.0, 1.0]]
    logits[1] = [[2.0, -2.0], [-4.0, 4.0], [1.0, -1.0], [-2.0, 2.0]]
    corr, agree = logit_similarity_matrices(logits)
    assert abs(corr[0, 1] - 1.0) < 1e-6
    assert abs(agree[0, 1] - 100.0) < 1e-6
