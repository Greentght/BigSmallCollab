"""Leakage, exact Ridge algebra, spectral metrics and read-only extraction."""
from types import SimpleNamespace

# Import the audit first: it sets every numerical thread limit before NumPy.
from diagnostics import frozen_teacher_block_svd_audit as audit
import numpy as np
import pytest
import torch
from torch import nn


audit.torch.set_num_threads(1)
if audit.torch.get_num_interop_threads() != 1:
    audit.torch.set_num_interop_threads(1)


@pytest.mark.parametrize('n,d,classes,intrinsic', [
    (23, 71, 2, None), (31, 9, 3, None), (25, 80, 4, 5),
])
def test_full_rank_svd_ridge_is_exact_full_flatten(n, d, classes, intrinsic):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(n, d))
    if intrinsic:
        x = rng.normal(size=(n, intrinsic)) @ rng.normal(size=(intrinsic, d))
    x += rng.normal(size=(1, d)) * 4
    test = rng.normal(size=(13, d)) * 3
    y = np.arange(n) % classes
    space = audit.fit_calibration_svd(x)
    full = audit.fit_ridge(space.normalizer.transform(x), y)
    compressed = audit.fit_ridge(space.project(x, space.rank), y)
    error = np.max(np.abs(full.logits(space.normalizer.transform(test)) -
                          compressed.logits(space.project(test, space.rank))))
    assert error < 1e-10
    assert full.weights.dtype == compressed.weights.dtype == np.float64
    assert space.rank == (intrinsic or min(n - 1, d))


def test_zero_test_leakage_all_fitted_arrays_bitwise_unchanged():
    rng = np.random.default_rng(82)
    cal, gap = rng.normal(size=(38, 91)), rng.normal(size=(38, 7))
    y = np.arange(38) % 3
    fitted = audit.fit_block_calibration(cal, gap, y)
    snapshot = fitted.fingerprint()
    mu, rms = fitted.space.normalizer.mu_cal.copy(), fitted.space.normalizer.rms_cal
    v, s = fitted.space.V.copy(), fitted.space.S.copy()
    first_test = rng.normal(size=(11, 91))
    first_gap = rng.normal(size=(11, 7))
    first = fitted.evaluate(first_test, first_gap)
    perturbed = fitted.evaluate(first_test * 1e8 + 1e10, first_gap * -1e6 + 1e9)
    assert any(not np.array_equal(first[k], perturbed[k]) for k in first)
    assert fitted.fingerprint() == snapshot
    assert np.array_equal(fitted.space.normalizer.mu_cal, mu)
    assert fitted.space.normalizer.rms_cal == rms
    assert np.array_equal(fitted.space.V, v)
    assert np.array_equal(fitted.space.S, s)
    # A fresh calibration-only fit produces the same arrays despite test changes.
    assert audit.fit_block_calibration(cal, gap, y).fingerprint() == snapshot


def test_mirepnet_preprocessing_ea_is_calibration_only():
    rng = np.random.default_rng(29)
    split = dict(x_cal_raw=rng.normal(size=(12, 4, 1000)).astype('float32'),
                 x_test_raw=rng.normal(size=(8, 4, 1000)).astype('float32'))
    # Exercise the real fixed_fewshot filtering + EA fitting/apply path, without
    # needing a pretrained backbone or changing the actual EEG source.
    adapter = SimpleNamespace(_src_channels={'BNCI2014001': []}, _template=[],
                              _pad=lambda x, *_: x, preprocess=torch.as_tensor)
    cal1, test1, info1 = audit.fixed.prepare_input('mirepnet', 'BNCI2014001', split, adapter)
    split['x_test_raw'] = split['x_test_raw'] * 1000 + 300
    cal2, test2, info2 = audit.fixed.prepare_input('mirepnet', 'BNCI2014001', split, adapter)
    assert torch.equal(cal1, cal2)
    assert info1 == info2
    assert info1['fit_trials'] == 'calibration_only'
    assert not torch.equal(test1, test2)


def test_cevr_rank_thresholds_and_shared_feature_statistics():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(90, 110)) * np.geomspace(1, .001, 110)
    space = audit.fit_calibration_svd(x)
    stats = audit.spectrum_summary(x, space)
    cevr = [stats[f'cevr_{r}'] for r in audit.CEVR_RANKS]
    assert 0 <= cevr[0] <= cevr[-1] <= 1
    assert all(a <= b for a, b in zip(cevr, cevr[1:]))
    assert 1 <= stats['r80'] <= stats['r90'] <= stats['r95'] <= space.rank
    eigenvalues = space.S ** 2
    p = eigenvalues / eigenvalues.sum()
    assert np.isclose(stats['effective_rank'], np.exp(-np.sum(p * np.log(p))), rtol=1e-12)
    assert np.isclose(stats['participation_ratio'], 1 / (p @ p), rtol=1e-12)
    assert np.isclose(stats['top1_var_frac'], p[0], rtol=1e-12)
    cum = np.cumsum(p)
    for threshold in (80, 90, 95):
        rank = stats[f'r{threshold}']
        assert cum[rank-1] >= threshold / 100
        assert rank == 1 or cum[rank-2] < threshold / 100


def test_cka_and_cosine_symmetric_bounded_with_unit_diagonal():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(50, 200))
    features = [x, 3 * x + rng.normal(size=(1, 200)), rng.normal(size=(50, 200))]
    cka = audit.unbiased_linear_cka_matrix([f @ f.T for f in features])
    cosine = audit.direct_cosine_matrix(features)
    for result in (cka, cosine):
        assert np.isfinite(result).all()
        assert np.array_equal(result, result.T)
        assert np.allclose(np.diag(result), 1)
        assert np.min(result) >= -1 - 1e-14
        assert np.max(result) <= 1 + 1e-14
    assert abs(cka[0, 1] - 1) < 1e-10
    assert abs(cka[0, 2]) < .1  # no D >> N biased-CKA inflation


def test_rms_whitening_and_requested_rank_capping():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(22, 45)) + 9
    space = audit.fit_calibration_svd(x)
    normalized = space.normalizer.transform(x)
    assert np.max(np.abs(normalized.mean(axis=0))) < 1e-14
    assert abs(np.mean(np.sum(normalized ** 2, axis=1)) - 1) < 1e-14
    z = space.project(x, 16)
    expected = z / (space.S[:16] / np.sqrt(len(x)) + 1e-6)
    assert np.array_equal(expected, space.project(x, 16, True))
    assert space.project(x, 64).shape == (22, 21)
    assert audit.spectrum_summary(x, space)['cevr_64'] == 1


@pytest.mark.parametrize('n,d', [(15, 6), (12, 31)])
def test_ridge_matches_independent_augmented_intercept_solve(n, d):
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(n, d)) + 5, np.arange(n) % 3
    fitted = audit.fit_ridge(x, y)
    design = np.column_stack((x, np.ones(n)))
    penalty = np.diag([1.] * d + [0.])
    expected = np.linalg.solve(design.T @ design + penalty,
                               design.T @ np.eye(3)[y])
    np.testing.assert_allclose(fitted.logits(x), design @ expected, atol=1e-12, rtol=1e-12)
    assert fitted.solver == ('primal_float64' if d <= n else 'dual_float64')


def test_extract_blocks_frozen_eval_no_grad_and_finite():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Sequential(*[nn.Linear(5, 5) for _ in range(6)])

        def forward(self, x):
            z = self.transformer(x)
            return z.mean(dim=1), z.mean(dim=1)

    model = Toy().eval().requires_grad_(False)
    adapter = SimpleNamespace(forward=lambda m, x: m(x))
    x = torch.randn(7, 3, 5)
    before = audit.model_state_hash(model)
    names, gaps, flats = audit.extract_blocks(adapter, model, 'mirepnet', x, torch.device('cpu'), 4)
    assert len(names) == len(gaps) == len(flats) == 6
    assert all(g.shape == (7, 5) and f.shape == (7, 15) for g, f in zip(gaps, flats))
    assert audit.model_state_hash(model) == before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    model.train()
    with pytest.raises(RuntimeError, match='eval'):
        audit.extract_blocks(adapter, model, 'mirepnet', x, torch.device('cpu'), 4)
    model.eval()
    x[0, 0, 0] = torch.nan
    with pytest.raises(RuntimeError, match='nonfinite'):
        audit.extract_blocks(adapter, model, 'mirepnet', x, torch.device('cpu'), 4)
    assert all(not b._forward_hooks for b in model.transformer)


@pytest.mark.parametrize('x', [np.ones((10, 6)), np.full((10, 6), np.nan), np.zeros(6)])
def test_invalid_or_zero_variance_calibration_rejected(x):
    with pytest.raises(ValueError):
        audit.fit_calibration_svd(x)


def test_paired_uncertainty_uses_nine_seed_averaged_subjects():
    values = np.repeat(np.arange(9), 3) + np.tile([-1, 0, 1], 9)
    desc = audit.describe(values)
    assert desc['mean'] == 4
    assert desc['per_subject_seed_mean'] == list(range(9))
    assert desc['min_seed_mean'] == 3
    assert desc['max_seed_mean'] == 5
