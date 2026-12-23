"""Unit tests for the four-layer anti-cheating physiological projection & causal audit."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from diagnostics import physio_projection_lib as lib


def _synthetic_eeg(n: int = 24, c: int = 8, t: int = 500, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Create spatially correlated multi-channel signal with distinct 10 Hz and 20 Hz content
    mix = rng.normal(0.0, 1.0, size=(c, c))
    src = rng.normal(0.0, 1.0, size=(n, c, t))
    time_ax = np.arange(t) / float(lib.FS)
    src[:, 0, :] += 2.0 * np.sin(2.0 * np.pi * 10.0 * time_ax)[None, :]
    src[:, 1, :] += 1.5 * np.cos(2.0 * np.pi * 22.0 * time_ax)[None, :]
    return np.einsum('ij,njt->nit', mix, src)


def test_shared_phase_scramble_preserves_exact_spatial_covariance():
    x = _synthetic_eeg(n=12, c=8, t=500, seed=7)
    rng = np.random.default_rng(101)
    xs = lib.shared_phase_scramble(x, rng, fs=lib.FS, fmin=None, fmax=None)

    # Time-domain waveform must change substantially
    assert np.mean(np.abs(xs - x)) > 0.5

    # Exact broadband spatial covariance X X^T / T must be preserved to machine precision
    for i in range(x.shape[0]):
        c_orig = (x[i] @ x[i].T) / x.shape[-1]
        c_scram = (xs[i] @ xs[i].T) / xs.shape[-1]
        max_err = float(np.max(np.abs(c_orig - c_scram)))
        assert max_err < 1e-10, f'Expected exact covariance preservation, got max_err={max_err}'

    # Cross-spectral density at every frequency bin must also be preserved identically
    spec_o = np.fft.rfft(x, axis=-1)
    spec_s = np.fft.rfft(xs, axis=-1)
    csd_o = np.einsum('nck,ndk->ncdk', spec_o, np.conj(spec_o))
    csd_s = np.einsum('nck,ndk->ncdk', spec_s, np.conj(spec_s))
    assert float(np.max(np.abs(csd_o - csd_s))) < 1e-8


def test_indep_phase_scramble_preserves_psd_and_destroys_offdiag_covariance():
    x = _synthetic_eeg(n=16, c=8, t=500, seed=11)
    rng = np.random.default_rng(202)
    xi = lib.indep_phase_scramble(x, rng, fs=lib.FS, fmin=None, fmax=None)

    # Per-channel magnitude spectrum preserved identically
    mag_o = np.abs(np.fft.rfft(x, axis=-1))
    mag_i = np.abs(np.fft.rfft(xi, axis=-1))
    assert float(np.max(np.abs(mag_o - mag_i))) < 1e-10

    # Per-channel variance (diagonal of covariance) preserved identically
    var_o = np.mean(x ** 2, axis=-1)
    var_i = np.mean(xi ** 2, axis=-1)
    assert float(np.max(np.abs(var_o - var_i))) < 1e-10

    # Off-diagonal spatial covariance strongly altered
    offdiag_diffs = []
    for i in range(x.shape[0]):
        co = (x[i] @ x[i].T) / x.shape[-1]
        ci = (xi[i] @ xi[i].T) / xi.shape[-1]
        mask = ~np.eye(x.shape[1], dtype=bool)
        offdiag_diffs.append(np.mean(np.abs(co[mask] - ci[mask])) / (np.mean(np.abs(co[mask])) + 1e-12))
    assert float(np.mean(offdiag_diffs)) > 0.5


def test_fast_exact_ridge_cv_matches_sklearn_primal_and_dual():
    rng = np.random.default_rng(303)
    # Test both D < N and D > N regimes against sklearn Ridge at fixed single alpha
    for d in (12, 300):
        X_cal = rng.normal(size=(50, d))
        X_test = rng.normal(size=(40, d))
        w_true = rng.normal(size=(d, 2))
        Y_cal = X_cal @ w_true + 0.1 * rng.normal(size=(50, 2))

        alpha = 10.0
        _, Y_hat_fast, best_a = lib.fast_exact_ridge_cv(
            X_cal, Y_cal, X_test, alphas=[alpha], standardize=False
        )
        assert np.allclose(best_a, alpha)

        sk = Ridge(alpha=alpha, fit_intercept=True)
        sk.fit(X_cal, Y_cal)
        Y_hat_sk = sk.predict(X_test)
        max_diff = float(np.max(np.abs(Y_hat_fast - Y_hat_sk)))
        assert max_diff < 1e-9, f'D={d}: dual/primal Ridge mismatch max_diff={max_diff}'


def test_riemannian_tangent_space_properties_and_separability():
    rng = np.random.default_rng(404)
    c = 6
    n_per = 40
    # Class 0 has boosted variance on ch 0, Class 1 on ch 1
    A0 = np.eye(c)
    A0[0, 0] = 2.0
    A1 = np.eye(c)
    A1[1, 1] = 2.0
    x0 = np.einsum('ij,njt->nit', A0, rng.normal(size=(n_per, c, 250)))
    x1 = np.einsum('ij,njt->nit', A1, rng.normal(size=(n_per, c, 250)))
    x_all = np.concatenate([x0, x1], axis=0)
    y_all = np.concatenate([np.zeros(n_per, dtype=int), np.ones(n_per, dtype=int)])

    covs = lib.compute_spd_covariances(x_all, reg=1e-4)
    state = lib.fit_riemannian_ts(covs)
    ts = lib.transform_riemannian_ts(covs, state)
    assert ts.shape == (2 * n_per, c * (c + 1) // 2)
    assert np.all(np.isfinite(ts))
    # Mean of Log-Euclidean tangent vectors on calibration set is near zero
    assert float(np.max(np.abs(ts.mean(axis=0)))) < 1e-8

    # Synthetic positive control: cleanly separable via Ridge
    X_cal = np.concatenate([ts[:n_per // 2], ts[n_per:n_per + n_per // 2]], axis=0)
    y_cal = np.concatenate([-np.ones(n_per // 2), np.ones(n_per // 2)])
    X_te = np.concatenate([ts[n_per // 2:n_per], ts[n_per + n_per // 2:]], axis=0)
    _, yhat, _ = lib.fast_exact_ridge_cv(X_cal, y_cal, X_te)
    y_te = np.concatenate([np.zeros(n_per // 2, dtype=int), np.ones(n_per // 2, dtype=int)])
    acc = float(np.mean((yhat >= 0.0) == y_te))
    assert acc > 0.95


def test_within_class_haufe_eliminates_label_confounding():
    rng = np.random.default_rng(505)
    n = 400
    y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)])
    # Channel 0 band 2 has strong true-class effect + trial-level fluctuation
    trial_fluct = rng.normal(0.0, 1.0, size=n)
    P = rng.normal(0.0, 1.0, size=(n, 22, 6))
    P[:, 7, 2] = 2.0 * (2 * y - 1) + trial_fluct  # C3 mu (index 7 in BNCI001)

    # Case A: model predicts strictly from true label y + independent noise (does NOT track trial_fluct!)
    s_confounded = 3.0 * (2 * y - 1) + rng.normal(0.0, 0.5, size=n)
    logits_A = np.column_stack([-s_confounded, s_confounded])
    res_A = lib.compute_haufe_analysis(P, P, logits_A, y, logits_A, P[:, 11, 2] - P[:, 7, 2])
    # Full correlation is inflated by y, but within-class residual MUST drop near 0!
    assert abs(float(res_A['map_r_within'][7, 2])) < 0.15

    # Case B: model genuinely tracks C3 mu power trial-by-trial (including within-class fluctuation!)
    s_true_tracker = P[:, 7, 2] + 0.1 * rng.normal(0.0, 1.0, size=n)
    logits_B = np.column_stack([-s_true_tracker, s_true_tracker])
    res_B = lib.compute_haufe_analysis(P, P, logits_B, y, logits_B, P[:, 11, 2] - P[:, 7, 2])
    assert float(res_B['map_r_within'][7, 2]) > 0.90


def test_reverse_projection_orthogonal_residual_discriminates_extra_signal():
    rng = np.random.default_rng(606)
    n_cal, n_test = 120, 240
    y_cal = rng.integers(0, 2, size=n_cal)
    y_test = rng.integers(0, 2, size=n_test)

    # Explicit 2nd-order physiology drives class label
    phi_cal = rng.normal(size=(n_cal, 8))
    phi_test = rng.normal(size=(n_test, 8))
    phi_cal[:, 0] += 1.5 * (2 * y_cal - 1)
    phi_test[:, 0] += 1.5 * (2 * y_test - 1)

    # Model 1: Purely driven by phi[:, 0] + independent noise
    z1_cal = 2.0 * phi_cal[:, 0] + 0.3 * rng.normal(size=n_cal)
    z1_test = 2.0 * phi_test[:, 0] + 0.3 * rng.normal(size=n_test)
    out1 = lib.run_reverse_onion_peeling(
        {'StageA_2ndOrder': (phi_cal, phi_test)},
        np.column_stack([-z1_cal, z1_cal]),
        np.column_stack([-z1_test, z1_test]),
        y_test,
    )
    assert out1['stages']['StageA_2ndOrder']['r2_logit'] > 0.85
    # Orthogonal residual must be near chance (~50%)
    assert 40.0 <= out1['stages']['StageA_2ndOrder']['res_ortho_acc_pct'] <= 60.0

    # Model 2: Driven by BOTH phi[:, 0] AND an orthogonal true-label-correlated signal!
    extra_cal = 2.5 * (2 * y_cal - 1) - 0.5 * phi_cal[:, 0] + 0.3 * rng.normal(size=n_cal)
    extra_test = 2.5 * (2 * y_test - 1) - 0.5 * phi_test[:, 0] + 0.3 * rng.normal(size=n_test)
    # Orthogonalize extra against phi_cal[:, 0] roughly by making phi_cal uninformative on class
    phi_uninf_cal = rng.normal(size=(n_cal, 8))
    phi_uninf_test = rng.normal(size=(n_test, 8))
    z2_cal = 1.0 * phi_uninf_cal[:, 0] + 2.0 * (2 * y_cal - 1) + 0.3 * rng.normal(size=n_cal)
    z2_test = 1.0 * phi_uninf_test[:, 0] + 2.0 * (2 * y_test - 1) + 0.3 * rng.normal(size=n_test)
    out2 = lib.run_reverse_onion_peeling(
        {'StageA_2ndOrder': (phi_uninf_cal, phi_uninf_test)},
        np.column_stack([-z2_cal, z2_cal]),
        np.column_stack([-z2_test, z2_test]),
        y_test,
    )
    assert out2['stages']['StageA_2ndOrder']['res_ortho_acc_pct'] > 85.0


def test_forward_probe_positive_control_and_null_permutation():
    rng = np.random.default_rng(707)
    n_cal, n_test = 100, 150
    targets_cal = {
        'MuBeta_Motor_Periodic': rng.normal(size=(n_cal, 9)),
        'Riem_2ndOrder_PCs': rng.normal(size=(n_cal, 4)),
        'TimeDyn_EarlyLate_Slope': rng.normal(size=n_cal),
        'Conn_Motor_wPLI': rng.normal(size=(n_cal, 2)),
        'Nuisance_Aperiodic_Delta': rng.normal(size=(n_cal, 5)),
    }
    targets_test = {
        'MuBeta_Motor_Periodic': rng.normal(size=(n_test, 9)),
        'Riem_2ndOrder_PCs': rng.normal(size=(n_test, 4)),
        'TimeDyn_EarlyLate_Slope': rng.normal(size=n_test),
        'Conn_Motor_wPLI': rng.normal(size=(n_test, 2)),
        'Nuisance_Aperiodic_Delta': rng.normal(size=(n_test, 5)),
    }
    X_pos_cal = np.column_stack([
        targets_cal['MuBeta_Motor_Periodic'],
        targets_cal['Riem_2ndOrder_PCs'],
        targets_cal['TimeDyn_EarlyLate_Slope'],
        targets_cal['Conn_Motor_wPLI'],
        targets_cal['Nuisance_Aperiodic_Delta'],
    ])
    X_pos_test = np.column_stack([
        targets_test['MuBeta_Motor_Periodic'],
        targets_test['Riem_2ndOrder_PCs'],
        targets_test['TimeDyn_EarlyLate_Slope'],
        targets_test['Conn_Motor_wPLI'],
        targets_test['Nuisance_Aperiodic_Delta'],
    ])
    res_pos = lib.run_forward_probe_suite(X_pos_cal, X_pos_test, targets_cal, targets_test)
    assert res_pos['MuBeta_Motor_Periodic'] > 0.95
    assert res_pos['Riem_2ndOrder_PCs'] > 0.95
    assert res_pos['Null_Permuted'] <= 0.05

    # High-D random features must NOT overfit on out-of-sample test split (even at D=5000 >> N!)
    X_rand_cal = rng.normal(size=(n_cal, 5000))
    X_rand_test = rng.normal(size=(n_test, 5000))
    res_rand = lib.run_forward_probe_suite(X_rand_cal, X_rand_test, targets_cal, targets_test)
    assert res_rand['MuBeta_Motor_Periodic'] <= 0.05
    assert res_rand['Null_Permuted'] <= 0.05


def test_ea_safe_trial_shuffle_channel_occlusion_preserves_variance_and_breaks_alignment():
    x = _synthetic_eeg(n=20, c=8, t=500, seed=808)
    rng = np.random.default_rng(909)
    ch_idx = [0, 1, 2]
    xo = lib.occlude_channels_trial_shuffle(x, ch_idx, rng)
    # Non-occluded channels strictly untouched
    assert np.array_equal(xo[:, 3:, :], x[:, 3:, :])
    # Occluded channels preserve exact pooled channel variance (no singular covariance for EA!)
    assert np.allclose(np.var(xo[:, ch_idx, :], axis=(0, 2)), np.var(x[:, ch_idx, :], axis=(0, 2)), rtol=1e-10)
    # Every single trial got a different trial's waveform on ch_idx (derangement)
    for i in range(x.shape[0]):
        assert not np.allclose(xo[i, ch_idx, :], x[i, ch_idx, :])


def test_multimontage_alexmi_and_bnci2015001_bundles_end_to_end():
    """Verify 16-ch AlexMI (tiny n_cal=12, n_test=28) and 13-ch BNCI2015001 (no FZ) run cleanly."""
    rng = np.random.default_rng(1010)
    for ds, chs, n_cal, n_test in (
        ('AlexMI', lib.ALEXMI_CHANNELS, 12, 28),
        ('BNCI2015001', lib.BNCI15001_CHANNELS, 60, 140),
    ):
        c = len(chs)
        raw_cal = rng.normal(size=(n_cal, c, 1000))
        raw_test = rng.normal(size=(n_test, c, 1000))
        y_cal = np.array([0] * (n_cal // 2) + [1] * (n_cal - n_cal // 2), dtype=np.int64)
        y_test = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
        phys = lib.build_physiological_bundle(
            raw_cal, y_cal, raw_test, y_test, ch_names=chs, fs=lib.FS, dataset=ds
        )
        assert phys['P_band_test'].shape == (n_test, c, 6)
        assert np.isfinite(phys['riem_acc_pct']) and np.isfinite(phys['fbcsp_acc_pct'])
        logits = rng.normal(size=(n_test, 2))
        h = lib.compute_haufe_analysis(
            phys['P_band_test'], phys['P_periodic_test'], logits, y_test,
            phys['z_riem_logits_test'], phys['lat_erd_test'], ch_names=chs, dataset=ds,
        )
        assert h['map_r_within'].shape == (c, 6)
        assert np.all(np.isfinite(h['map_r_within']))
        rev = lib.run_reverse_onion_peeling(
            phys['reverse_stages'], rng.normal(size=(n_cal, 2)), logits, y_test
        )
        assert np.isfinite(rev['stages']['StageA_2ndOrder']['res_ortho_acc_pct'])
        fwd = lib.run_forward_probe_suite(
            phys['pos_ctrl_cal'], phys['pos_ctrl_test'],
            phys['probe_targets_cal'], phys['probe_targets_test'],
        )
        assert fwd['MuBeta_Motor_Periodic'] > 0.90
        assert fwd['Null_Permuted'] <= 0.25
