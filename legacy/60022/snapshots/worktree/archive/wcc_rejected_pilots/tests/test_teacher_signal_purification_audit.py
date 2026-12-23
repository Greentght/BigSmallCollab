"""Unit tests for drift isolation and task-signal purification methods."""
from __future__ import annotations

import numpy as np
import torch

from diagnostics.teacher_signal_purification_audit import (
    CONDITION_ORDER,
    build_all_conditions,
    fit_apply_consensus_pls,
    fit_apply_cross_covariance_svd,
    fit_apply_subspace_orthogonal_drift,
    per_trial_orthogonal_drift,
    train_eval_linear_probe,
)


def test_per_trial_and_subspace_orthogonal_drift():
    rng = np.random.default_rng(123)
    # Construct synthetic Best = task_signal + shallow_bg, Worst = 5 * task_signal + deep_ortho_noise
    y_cal = np.array([0, 1] * 40, dtype=np.int64)
    y_test = np.array([0, 1] * 60, dtype=np.int64)
    sign_cal = (2 * y_cal - 1)[:, None].astype(np.float64)
    sign_test = (2 * y_test - 1)[:, None].astype(np.float64)

    task_dir = np.zeros((1, 200), dtype=np.float64)
    task_dir[0, 0] = 3.0  # pure 1D task axis on coordinate 0

    Fb_cal = sign_cal * task_dir + 0.3 * rng.standard_normal((80, 200))
    Fb_test = sign_test * task_dir + 0.3 * rng.standard_normal((120, 200))

    # Deep orthogonal noise lives only on coordinates 50..199 (strictly zero task info!)
    ortho_cal = np.zeros((80, 200), dtype=np.float64)
    ortho_test = np.zeros((120, 200), dtype=np.float64)
    ortho_cal[:, 50:] = 4.0 * rng.standard_normal((80, 150))
    ortho_test[:, 50:] = 4.0 * rng.standard_normal((120, 150))

    Fw_cal = 5.0 * Fb_cal + ortho_cal
    Fw_test = 5.0 * Fb_test + ortho_test

    # 1. Per-trial vector orthogonal residual must satisfy <drift_i, Fb_i> == 0 for every trial i
    drift_t = per_trial_orthogonal_drift(Fb_test, Fw_test)
    dots = np.sum(drift_t * Fb_test, axis=1)
    assert np.max(np.abs(dots)) < 1e-8

    # 2. Subspace orthogonal drift removes Fb's task axis so test accuracy drops to ~50% chance,
    # whereas raw_diff (Fb - Fw = -4 Fb - ortho) retains ~100% task classification accuracy!
    dev = torch.device('cpu')
    all_c = build_all_conditions(Fb_cal, Fw_cal, y_cal, Fb_test, Fw_test)
    assert set(all_c.keys()) == set(CONDITION_ORDER)

    raw_res = train_eval_linear_probe(*all_c['raw_diff'][:1], y_cal, all_c['raw_diff'][1], y_test, 3.0, 666, dev)
    sub_res = train_eval_linear_probe(
        *all_c['subspace_ortho_drift'][:1], y_cal, all_c['subspace_ortho_drift'][1], y_test, 3.0, 666, dev
    )
    pls_res = train_eval_linear_probe(
        *all_c['consensus_pls_d4'][:1], y_cal, all_c['consensus_pls_d4'][1], y_test, 3.0, 666, dev
    )
    assert raw_res['accuracy'] > 70.0
    assert 35.0 <= sub_res['accuracy'] <= 65.0
    assert pls_res['accuracy'] > 95.0 and pls_res['dim'] == 4


def test_cross_svd_and_pls_shapes():
    rng = np.random.default_rng(7)
    Fb_c = rng.standard_normal((40, 300))
    Fw_c = rng.standard_normal((40, 300))
    Fb_t = rng.standard_normal((25, 300))
    Fw_t = rng.standard_normal((25, 300))
    yc = np.array([0, 1] * 20, dtype=np.int64)

    zc_svd, zt_svd = fit_apply_cross_covariance_svd(Fb_c, Fw_c, Fb_t, Fw_t, rank=16)
    assert zc_svd.shape == (40, 16) and zt_svd.shape == (25, 16)

    zc_pls, zt_pls = fit_apply_consensus_pls(Fb_c, Fw_c, yc, Fb_t, Fw_t, n_components=4)
    assert zc_pls.shape == (40, 4) and zt_pls.shape == (25, 4)

    rc, rt = fit_apply_subspace_orthogonal_drift(Fb_c, Fw_c, Fb_t, Fw_t)
    assert rc.shape == (40, 300) and rt.shape == (25, 300)
