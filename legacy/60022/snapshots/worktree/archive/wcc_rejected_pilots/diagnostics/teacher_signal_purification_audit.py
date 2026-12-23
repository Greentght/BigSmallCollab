"""Drift isolation and task-relevant signal purification from (Best-Block, Worst-Block) representations.

Tests two scientific questions on BNCI2014001 (9 subjects x 3 seeds = 81 runs, 0-mismatch teacher CE parity,
strictly zero test leakage — all subspaces, regressions, scales, and linear probes fitted on 30% calibration only):

Part A — Subtraction & Drift Isolation (verifying what is actually task-irrelevant):
  1. single_best:        F_best
  2. single_worst:       F_worst
  3. raw_diff:           F_best - F_worst  (unnormalized subtraction; tests residual amplified task signal)
  4. norm_diff:          hat(F_best) - hat(F_worst)  (L2-unit-normalized subtraction)
  5. trial_ortho_drift:  F_worst - (<F_worst, F_best> / ||F_best||^2) F_best  (per-trial vector orthogonal residual)
  6. subspace_ortho_drift: F_worst - F_best W_ridge  (calibration-fitted ridge projection removing entire F_best subspace)

Part B — Task-Relevant Signal Purification from (F_best, F_worst):
  7. common_mode_sum:    0.5 * (hat(F_best) + hat(F_worst))  (unsupervised common-mode averaging)
  8. extrap_beta025:     1.25 * hat(F_best) - 0.25 * hat(F_worst)  (unsupervised anti-overfit extrapolation, beta=0.25)
  9. extrap_beta050:     1.50 * hat(F_best) - 0.50 * hat(F_worst)  (unsupervised anti-overfit extrapolation, beta=0.50)
 10. cross_svd_r16:      Unsupervised cross-covariance SVD (top-16 shared invariant singular directions of X_best^T X_worst)
 11. cross_svd_r32:      Unsupervised cross-covariance SVD (top-32 shared invariant singular directions)
 12. consensus_pls_d4:   Label-guided cross-layer consensus PLS subspace (compressing 2160..17600 dims -> 4 pure task dims!)
"""
from __future__ import annotations

import os

THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS',
)
for _k in THREAD_KEYS:
    os.environ[_k] = '1'

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import config
from diagnostics import wcc_step2_metrics as m
from diagnostics.teacher_all_blocks_probe import (
    SEEDS,
    SUBJECTS_001,
    TEACHERS,
    compute_ece,
    extract_gap_and_flat,
    get_block_modules,
    query_available_gpus,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, SHARED_DATA_ROOT, require_external_output, require_report_output

T_CRIT_DF8 = 2.306004135204166
STEP2_CBRAMOD_DIR = (
    SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'wcc_nocam_folded_step2_v1' / 'teacher_terminals' / 'BNCI2014001'
)

# Primary (Best, Deep-Worst) 0-indexed block pairs per teacher from teacher_all_blocks_probe_v1:
# MIRepNet: Best = Block 1 (idx 0, 81.15%), Worst = Block 5 (idx 4, 80.45%)
# CBraMod:  Best = Block 3 (idx 2, 76.42%), Deep-Worst = Block 12 (idx 11, 73.89%)
# NeuroGPT: Best = Block 1 (idx 0, 76.16%), Worst = Block 4 (idx 3, 75.65%)
PRIMARY_BEST_WORST = {
    'mirepnet': (0, 4),
    'cbramod': (2, 11),
    'neurogpt': (0, 3),
}

CONDITION_ORDER = (
    'single_best',
    'single_worst',
    'raw_diff',
    'norm_diff',
    'trial_ortho_drift',
    'subspace_ortho_drift',
    'common_mode_sum',
    'extrap_beta025',
    'extrap_beta050',
    'cross_svd_r16',
    'cross_svd_r32',
    'consensus_pls_d4',
)


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X64, axis=1, keepdims=True)
    return X64 / np.maximum(norms, eps)


def per_trial_orthogonal_drift(F_best: np.ndarray, F_worst: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return F_worst - (<F_worst, F_best> / ||F_best||^2) * F_best per trial."""
    Fb = np.asarray(F_best, dtype=np.float64)
    Fw = np.asarray(F_worst, dtype=np.float64)
    dots = np.sum(Fw * Fb, axis=1, keepdims=True)
    denom = np.maximum(np.sum(Fb * Fb, axis=1, keepdims=True), eps)
    return Fw - (dots / denom) * Fb


def fit_apply_subspace_orthogonal_drift(
    Fb_cal: np.ndarray,
    Fw_cal: np.ndarray,
    Fb_test: np.ndarray,
    Fw_test: np.ndarray,
    ridge_alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Regress F_worst onto F_best strictly on calibration via dual kernel ridge, return orthogonal residual."""
    Fb_c = np.asarray(Fb_cal, dtype=np.float64)
    Fw_c = np.asarray(Fw_cal, dtype=np.float64)
    Fb_t = np.asarray(Fb_test, dtype=np.float64)
    Fw_t = np.asarray(Fw_test, dtype=np.float64)

    mu_b = Fb_c.mean(axis=0, keepdims=True)
    mu_w = Fw_c.mean(axis=0, keepdims=True)
    Xb_c = Fb_c - mu_b
    Xw_c = Fw_c - mu_w
    Xb_t = Fb_t - mu_b
    Xw_t = Fw_t - mu_w

    # Dual ridge: W = Xb_c^T (Xb_c Xb_c^T + lam * I)^(-1) Xw_c, where lam scales with mean trace
    K_cc = Xb_c @ Xb_c.T
    lam = ridge_alpha * (float(np.trace(K_cc)) / max(K_cc.shape[0], 1) + 1e-8)
    alpha_dual = np.linalg.solve(K_cc + lam * np.eye(K_cc.shape[0], dtype=np.float64), Xw_c)  # [N_cal, D]

    pred_c = K_cc @ alpha_dual
    pred_t = (Xb_t @ Xb_c.T) @ alpha_dual
    res_cal = Xw_c - pred_c
    res_test = Xw_t - pred_t
    return res_cal, res_test


def fit_apply_cross_covariance_svd(
    Fb_cal: np.ndarray,
    Fw_cal: np.ndarray,
    Fb_test: np.ndarray,
    Fw_test: np.ndarray,
    rank: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact thin Cross-Covariance SVD of hat(X_best)^T hat(X_worst) fitted strictly on calibration."""
    Hb_c = l2_normalize_rows(Fb_cal)
    Hw_c = l2_normalize_rows(Fw_cal)
    Hb_t = l2_normalize_rows(Fb_test)
    Hw_t = l2_normalize_rows(Fw_test)

    mu_b = Hb_c.mean(axis=0, keepdims=True)
    mu_w = Hw_c.mean(axis=0, keepdims=True)
    Xb_c = Hb_c - mu_b
    Xw_c = Hw_c - mu_w
    Xb_t = Hb_t - mu_b
    Xw_t = Hw_t - mu_w

    # Thin SVD of Xb_c [N, D] and Xw_c [N, D] so core SVD is [N, N] instead of [D, D]!
    Ub, sb, Vbt = np.linalg.svd(Xb_c, full_matrices=False)
    Uw, sw, Vwt = np.linalg.svd(Xw_c, full_matrices=False)
    # Cross-covariance Xb_c^T Xw_c = Vb @ (diag(sb) @ Ub^T @ Uw @ diag(sw)) @ Vw^T
    core = (sb[:, None] * (Ub.T @ Uw)) * sw[None, :]
    Uc, sc, Vct = np.linalg.svd(core, full_matrices=False)

    r = min(int(rank), Uc.shape[1])
    # Shared singular directions in D-space: P_b = Vb @ Uc[:, :r] [D, r], P_w = Vw @ Vc[:, :r] [D, r]
    Pb = Vbt.T @ Uc[:, :r]
    Pw = Vwt.T @ Vct[:r, :].T

    # Consensus shared coordinates: average of left and right canonical projections
    Z_cal = 0.5 * ((Xb_c @ Pb) + (Xw_c @ Pw))
    Z_test = 0.5 * ((Xb_t @ Pb) + (Xw_t @ Pw))
    return Z_cal, Z_test


def fit_apply_consensus_pls(
    Fb_cal: np.ndarray,
    Fw_cal: np.ndarray,
    y_cal: np.ndarray,
    Fb_test: np.ndarray,
    Fw_test: np.ndarray,
    n_components: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Label-guided Cross-Layer Consensus PLS (SIMPLS on common-mode normalized signal, fitted strictly on cal).

    Extracts n_components orthogonal directions maximizing covariance with label y on the shared
    (hat(F_best) + hat(F_worst))/2 signal while penalizing layer disagreement (hat(F_best) - hat(F_worst)).
    """
    Hb_c = l2_normalize_rows(Fb_cal)
    Hw_c = l2_normalize_rows(Fw_cal)
    Hb_t = l2_normalize_rows(Fb_test)
    Hw_t = l2_normalize_rows(Fw_test)

    S_c = 0.5 * (Hb_c + Hw_c)  # common-mode signal [N_cal, D]
    D_c = 0.5 * (Hb_c - Hw_c)  # inter-layer disagreement [N_cal, D]
    S_t = 0.5 * (Hb_t + Hw_t)

    mu_s = S_c.mean(axis=0, keepdims=True)
    Xs = S_c - mu_s
    Xs_test = S_t - mu_s
    Xd = D_c - D_c.mean(axis=0, keepdims=True)

    # One-hot centered target Y [N_cal, K]
    y_arr = np.asarray(y_cal, dtype=np.int64)
    k = int(np.max(y_arr)) + 1
    Y = np.eye(k, dtype=np.float64)[y_arr]
    Yc = Y - Y.mean(axis=0, keepdims=True)

    # Deflation-based orthogonal consensus PLS directions w_1..w_m in R^D:
    # At step m, start from task-covariance vector g = Xs_m^T Yc, suppress inter-layer disagreement
    # via dual inverse (I + gamma * Xd^T Xd)^(-1) g using Sherman-Morrison-Woodbury!
    gamma = 1.0
    Kd = Xd @ Xd.T  # [N_cal, N_cal]
    inv_term = np.linalg.inv(np.eye(Kd.shape[0], dtype=np.float64) + gamma * Kd)

    r = min(int(n_components), Xs.shape[0] - 1)
    W_dirs = []
    X_curr = Xs.copy()
    for _ in range(r):
        # Task covariance matrix G = X_curr^T @ Yc [D, K]; take top left singular vector
        G = X_curr.T @ Yc
        if np.linalg.norm(G) <= 1e-14:
            break
        u_g, s_g, _ = np.linalg.svd(G, full_matrices=False)
        g = u_g[:, 0] * s_g[0]  # [D]
        # Woodbury: (I + gamma Xd^T Xd)^(-1) g = g - gamma * Xd^T (I + gamma Xd Xd^T)^(-1) (Xd g)
        w = g - gamma * (Xd.T @ (inv_term @ (Xd @ g)))
        # Orthogonalize against previous directions
        for prev_w in W_dirs:
            w = w - float(np.dot(w, prev_w)) * prev_w
        nrm = float(np.linalg.norm(w))
        if nrm <= 1e-14:
            break
        w = w / nrm
        W_dirs.append(w)
        # Deflate X_curr along score t = X_curr @ w
        t_score = X_curr @ w  # [N_cal]
        t_norm2 = float(np.dot(t_score, t_score))
        if t_norm2 > 1e-14:
            loading = (X_curr.T @ t_score) / t_norm2  # [D]
            X_curr = X_curr - np.outer(t_score, loading)

    W_mat = np.column_stack(W_dirs) if W_dirs else np.zeros((Xs.shape[1], 1), dtype=np.float64)
    return Xs @ W_mat, Xs_test @ W_mat


def build_all_conditions(
    Fb_cal: np.ndarray,
    Fw_cal: np.ndarray,
    y_cal: np.ndarray,
    Fb_test: np.ndarray,
    Fw_test: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct all 12 (Z_cal, Z_test) representations strictly from calibration statistics."""
    Hb_c = l2_normalize_rows(Fb_cal)
    Hw_c = l2_normalize_rows(Fw_cal)
    Hb_t = l2_normalize_rows(Fb_test)
    Hw_t = l2_normalize_rows(Fw_test)

    sub_c, sub_t = fit_apply_subspace_orthogonal_drift(Fb_cal, Fw_cal, Fb_test, Fw_test)
    svd16_c, svd16_t = fit_apply_cross_covariance_svd(Fb_cal, Fw_cal, Fb_test, Fw_test, rank=16)
    svd32_c, svd32_t = fit_apply_cross_covariance_svd(Fb_cal, Fw_cal, Fb_test, Fw_test, rank=32)
    pls4_c, pls4_t = fit_apply_consensus_pls(Fb_cal, Fw_cal, y_cal, Fb_test, Fw_test, n_components=4)

    return {
        'single_best': (Fb_cal, Fb_test),
        'single_worst': (Fw_cal, Fw_test),
        'raw_diff': (Fb_cal - Fw_cal, Fb_test - Fw_test),
        'norm_diff': (Hb_c - Hw_c, Hb_t - Hw_t),
        'trial_ortho_drift': (
            per_trial_orthogonal_drift(Fb_cal, Fw_cal),
            per_trial_orthogonal_drift(Fb_test, Fw_test),
        ),
        'subspace_ortho_drift': (sub_c, sub_t),
        'common_mode_sum': (0.5 * (Hb_c + Hw_c), 0.5 * (Hb_t + Hw_t)),
        'extrap_beta025': (1.25 * Hb_c - 0.25 * Hw_c, 1.25 * Hb_t - 0.25 * Hw_t),
        'extrap_beta050': (1.50 * Hb_c - 0.50 * Hw_c, 1.50 * Hb_t - 0.50 * Hw_t),
        'cross_svd_r16': (svd16_c, svd16_t),
        'cross_svd_r32': (svd32_c, svd32_t),
        'consensus_pls_d4': (pls4_c, pls4_t),
    }


def train_eval_linear_probe(
    Z_cal: np.ndarray,
    y_cal: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    ref_cal_norm: float,
    seed: int,
    device: torch.device,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    wd: float = 1e-2,
) -> dict:
    """Fit linear Cross-Entropy probe on Z_cal (matched to ref_cal_norm via single positive calibration scalar)."""
    Zc = np.asarray(Z_cal, dtype=np.float32)
    Zt = np.asarray(Z_test, dtype=np.float32)
    cal_norm = float(np.mean(np.linalg.norm(Zc.astype(np.float64), axis=1)))
    scale = (ref_cal_norm / cal_norm) if cal_norm > 1e-12 else 1.0
    Zc_scaled = torch.as_tensor(Zc * scale, dtype=torch.float32, device=device)
    Zt_scaled = torch.as_tensor(Zt * scale, dtype=torch.float32, device=device)
    yc_t = torch.as_tensor(y_cal, dtype=torch.long, device=device)

    k = int(np.max(y_cal)) + 1
    d = Zc.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed) + 950000 + d)
        head = nn.Linear(d, k)
    head = head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator().manual_seed(int(seed) + 100003)

    head.train()
    for ep in range(epochs):
        order = torch.randperm(len(yc_t), generator=gen)
        for rows in order.split(batch_size):
            idx = rows.to(device)
            opt.zero_grad(set_to_none=True)
            out = head(Zc_scaled[idx])
            loss = F.cross_entropy(out, yc_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        factor = 0.5 * (1.0 + math.cos(math.pi * (ep + 1) / float(epochs)))
        for g in opt.param_groups:
            g['lr'] = lr * factor

    head.eval()
    with torch.no_grad():
        logits = head(Zt_scaled).cpu().numpy().astype(np.float64)

    y_arr = np.asarray(y_test, dtype=np.int64)
    pred = logits.argmax(axis=1)
    acc = float(np.mean(pred == y_arr) * 100.0)
    bacc = float(np.mean([np.mean(pred[y_arr == c] == c) for c in np.unique(y_arr)]) * 100.0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(exp_s.sum(axis=1, keepdims=True))
    nll = float(-np.mean(log_probs[np.arange(len(y_arr)), y_arr]))
    ece = compute_ece(probs, y_arr)
    margin = float(np.mean(logits[np.arange(len(y_arr)), y_arr] - logits[np.arange(len(y_arr)), 1 - y_arr]))

    return {
        'dim': int(d),
        'raw_cal_norm': cal_norm,
        'accuracy': acc,
        'balanced_accuracy': bacc,
        'nll': nll,
        'ece': ece,
        'mean_true_margin': margin,
    }


def external_dir(dataset: str = 'BNCI2014001') -> Path:
    return require_external_output(
        SHARED_DATA_ROOT / 'results' / 'diagnostics' / 'teacher_signal_purification_v1' / dataset
    )


def run_single_unit(
    model_name: str,
    dataset: str,
    subject: int,
    seed: int,
    gpu: int,
    overwrite: bool = False,
) -> Path:
    out_root = external_dir(dataset)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f'{model_name}_s{subject}_seed{seed}'
    json_path = out_root / f'{stem}.json'
    if not overwrite and json_path.is_file():
        return json_path

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)

    frozen = p.read(p.ROOT / 'frozen.json')
    protocol = frozen['protocol']
    ref = frozen['references'][p.ref_key(f'{model_name}_ifnet', dataset, subject, seed)]['ce'][model_name]
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    _, split, _, test_uids = f.data_for(dataset, subject, seed, protocol)

    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, _ = build_ce_replay(model_name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, _ = f.prepare_input(model_name, dataset, split, adapter)

    t0 = time.monotonic()
    ckpt_path = STEP2_CBRAMOD_DIR / f's{subject}_seed{seed}.pt'
    native = ref['parameters']
    batch_size = int(native['batch_size'])

    if model_name == 'cbramod' and ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['teacher'])
    else:
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        opt = opt_cls(
            model.parameters(),
            lr=float(native['lr']),
            weight_decay=float(native['weight_decay']),
            eps=float(native['optimizer_eps']),
            betas=tuple(native['optimizer_betas']),
        )
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
        for epoch in range(100):
            model.train()
            order = torch.randperm(len(labels), generator=generator)
            for rows in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                with stream.use(len(rows)):
                    z = adapter.forward(model, x_cal[rows].to(device))[1]
                y = labels[rows].to(device)
                ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
                ce.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(native['clip_grad_norm']))
                opt.step()
            factor = 0.5 * (1.0 + float(np.cos(np.pi * (epoch + 1) / 100.0)))
            for group in opt.param_groups:
                group['lr'] = float(native['lr']) * factor

    best_idx, worst_idx = PRIMARY_BEST_WORST[model_name]
    block_names, block_mods = get_block_modules(model, model_name)
    captured: dict[int, Tensor] = {}
    handles = [
        block_mods[idx].register_forward_hook(lambda _m, _in, out, i=idx: captured.__setitem__(i, out.detach()))
        for idx in (best_idx, worst_idx)
    ]

    try:
        model.eval()
        cal_best, cal_worst = [], []
        test_best, test_worst, main_preds = [], [], []
        with torch.no_grad():
            for chunk in x_cal.split(batch_size):
                _ = adapter.forward(model, chunk.to(device))[1]
                _, fb = extract_gap_and_flat(captured[best_idx], model_name, len(chunk))
                _, fw = extract_gap_and_flat(captured[worst_idx], model_name, len(chunk))
                cal_best.append(fb.cpu().numpy().astype(np.float32))
                cal_worst.append(fw.cpu().numpy().astype(np.float32))
                captured.clear()
            for chunk in x_test.split(batch_size):
                zm = adapter.forward(model, chunk.to(device))[1]
                main_preds.append(zm.argmax(dim=-1).cpu())
                _, fb = extract_gap_and_flat(captured[best_idx], model_name, len(chunk))
                _, fw = extract_gap_and_flat(captured[worst_idx], model_name, len(chunk))
                test_best.append(fb.cpu().numpy().astype(np.float32))
                test_worst.append(fw.cpu().numpy().astype(np.float32))
                captured.clear()
    finally:
        for h in handles:
            h.remove()

    y_cal = np.asarray(split['y_cal'], dtype=np.int64)
    y_test = np.asarray(split['y_test'], dtype=np.int64)
    pred_main = torch.cat(main_preds).numpy().astype(np.int64)
    u_ref, y_ref, pred_ref = p.prediction(ref['path'], model_name)
    m.verify_predictions(test_uids, y_test, pred_main, u_ref, y_ref, pred_ref)

    Fb_cal = np.concatenate(cal_best, axis=0)
    Fw_cal = np.concatenate(cal_worst, axis=0)
    Fb_test = np.concatenate(test_best, axis=0)
    Fw_test = np.concatenate(test_worst, axis=0)

    ref_cal_norm = float(np.mean(np.linalg.norm(Fb_cal.astype(np.float64), axis=1)))
    cond_features = build_all_conditions(Fb_cal, Fw_cal, y_cal, Fb_test, Fw_test)

    cond_results = {}
    for cname in CONDITION_ORDER:
        Zc, Zt = cond_features[cname]
        cond_results[cname] = train_eval_linear_probe(
            Zc, y_cal, Zt, y_test, ref_cal_norm=ref_cal_norm, seed=seed, device=device
        )

    payload = {
        'model': model_name,
        'dataset': dataset,
        'subject': int(subject),
        'seed': int(seed),
        'best_block': best_idx + 1,
        'worst_block': worst_idx + 1,
        'best_module': block_names[best_idx],
        'worst_module': block_names[worst_idx],
        'native_main_acc': float(np.mean(pred_main == y_test) * 100.0),
        'parity_mismatch': 0,
        'wall_seconds': float(time.monotonic() - t0),
        'conditions': cond_results,
    }
    tmp_path = out_root / f'{stem}.tmp.json'
    tmp_path.write_text(json.dumps(payload, indent=2) + '\n')
    tmp_path.replace(json_path)
    print(
        f'[DONE] {stem} ({payload["wall_seconds"]:.1f}s) '
        f'best={cond_results["single_best"]["accuracy"]:.2f}% '
        f'raw_diff={cond_results["raw_diff"]["accuracy"]:.2f}% '
        f'sub_ortho={cond_results["subspace_ortho_drift"]["accuracy"]:.2f}% '
        f'sum={cond_results["common_mode_sum"]["accuracy"]:.2f}% '
        f'pls4={cond_results["consensus_pls_d4"]["accuracy"]:.2f}%',
        flush=True,
    )
    return json_path


def aggregate_and_export(dataset: str, subjects: Sequence[int], seeds: Sequence[int], out_name: str) -> Path:
    ext_root = external_dir(dataset)
    rep_dir = REPORTS_ROOT / out_name
    rep_dir.mkdir(parents=True, exist_ok=True)

    records: dict[tuple[str, int, int], dict] = {}
    for m_name in TEACHERS:
        for s in subjects:
            for sd in seeds:
                jf = ext_root / f'{m_name}_s{s}_seed{sd}.json'
                if not jf.is_file():
                    raise FileNotFoundError(f'Missing completed unit: {jf}')
                records[(m_name, int(s), int(sd))] = json.loads(jf.read_text())

    def agg_cond(m_name: str, cname: str, field: str) -> float:
        by_seed = []
        for sd in seeds:
            by_seed.append(float(np.mean([float(records[(m_name, int(s), int(sd))]['conditions'][cname][field]) for s in subjects])))
        return float(np.mean(by_seed))

    def paired_ci_vs_best(m_name: str, cname: str) -> dict:
        subj_d = []
        for s in subjects:
            va = [float(records[(m_name, int(s), int(sd))]['conditions'][cname]['accuracy']) for sd in seeds]
            vb = [float(records[(m_name, int(s), int(sd))]['conditions']['single_best']['accuracy']) for sd in seeds]
            subj_d.append(float(np.mean(va) - np.mean(vb)))
        arr = np.asarray(subj_d, dtype=np.float64)
        md = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        crit = T_CRIT_DF8 if len(arr) == 9 else 2.0
        pos = int(np.sum(arr > 1e-12))
        neg = int(np.sum(arr < -1e-12))
        return {
            'delta_vs_best_pp': md,
            'ci95_low_pp': md - crit * se,
            'ci95_high_pp': md + crit * se,
            'pos_zero_neg': f'{pos}/{len(arr) - pos - neg}/{neg}',
        }

    csv_rows = []
    summary_models = {}

    lines = [
        '# Drift Isolation & Task-Relevant Signal Purification from `(Best-Block, Worst-Block)`',
        '',
        f'- **Dataset**: `{dataset}` (`30%` calibration / `70%` test, `9` subjects × `3` seeds `666/667/668` = `81` verified runs, `0` parity mismatches)',
        '- **Zero Test Leakage**: All projections (ridge subspace orthogonalization, cross-covariance SVD, consensus PLS), norm scalers, and linear classifiers are fitted **strictly on the 30% calibration split** and evaluated once on the 70% outer test split.',
        '',
    ]

    for m_name in TEACHERS:
        b_idx, w_idx = PRIMARY_BEST_WORST[m_name]
        sample = records[(m_name, int(subjects[0]), int(seeds[0]))]
        native_acc = float(np.mean([
            np.mean([records[(m_name, int(s), int(sd))]['native_main_acc'] for s in subjects]) for sd in seeds
        ]))

        lines += [
            f'## {m_name.upper()} (`Best = B{b_idx + 1}` vs. `Worst = B{w_idx + 1}`; Native Main Head = {native_acc:.2f}%)',
            '',
            '| Condition | Dim | Test Acc (%) | Δ vs. `single_best` [95% CI] (W/T/L) | NLL | ECE | True-Margin |',
            '|---|---:|---:|---|---:|---:|---:|',
        ]
        m_conds = {}
        for cname in CONDITION_ORDER:
            dim = int(sample['conditions'][cname]['dim'])
            acc = agg_cond(m_name, cname, 'accuracy')
            bacc = agg_cond(m_name, cname, 'balanced_accuracy')
            nll = agg_cond(m_name, cname, 'nll')
            ece = agg_cond(m_name, cname, 'ece')
            margin = agg_cond(m_name, cname, 'mean_true_margin')
            ci = paired_ci_vs_best(m_name, cname)

            ci_str = (
                '— (Anchor)' if cname == 'single_best'
                else f'{ci["delta_vs_best_pp"]:+.2f} [{ci["ci95_low_pp"]:+.2f}, {ci["ci95_high_pp"]:+.2f}] ({ci["pos_zero_neg"]})'
            )
            lines.append(
                f'| `{cname}` | {dim} | **{acc:.2f}** | {ci_str} | {nll:.4f} | {ece:.4f} | {margin:+.3f} |'
            )
            row = {
                'model': m_name,
                'best_block': b_idx + 1,
                'worst_block': w_idx + 1,
                'condition': cname,
                'dim': dim,
                'accuracy': round(acc, 4),
                'balanced_accuracy': round(bacc, 4),
                'delta_vs_best_pp': round(ci['delta_vs_best_pp'], 4),
                'ci95_low_pp': round(ci['ci95_low_pp'], 4),
                'ci95_high_pp': round(ci['ci95_high_pp'], 4),
                'pos_zero_neg': ci['pos_zero_neg'],
                'nll': round(nll, 4),
                'ece': round(ece, 4),
                'mean_true_margin': round(margin, 4),
            }
            csv_rows.append(row)
            m_conds[cname] = row
        lines.append('')
        summary_models[m_name] = {
            'best_block': b_idx + 1,
            'worst_block': w_idx + 1,
            'native_main_accuracy': native_acc,
            'conditions': m_conds,
        }

    with require_report_output(rep_dir / 'purification_summary.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    require_report_output(rep_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    require_report_output(rep_dir / 'summary.json').write_text(json.dumps(summary_models, indent=2) + '\n')
    print(f'[REPORT] Exported purification & drift audit to {rep_dir}', flush=True)
    return rep_dir


def run_queue(
    dataset: str,
    subjects: Sequence[int],
    seeds: Sequence[int],
    workers: int,
    poll_seconds: float,
    out_name: str,
    overwrite: bool = False,
) -> None:
    if workers < 1 or workers > 4:
        raise ValueError(f'workers must be in 1..4, got {workers}')
    if poll_seconds < 10.0:
        raise ValueError(f'poll_seconds must be >= 10s, got {poll_seconds}')

    ext_root = external_dir(dataset)
    ext_root.mkdir(parents=True, exist_ok=True)
    log_dir = ext_root / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[str, int, int]] = []
    for sd in seeds:
        for s in subjects:
            for m_name in TEACHERS:
                if not overwrite and (ext_root / f'{m_name}_s{s}_seed{sd}.json').is_file():
                    continue
                pending.append((m_name, int(s), int(sd)))

    print(f'[QUEUE] Signal purification pending units: {len(pending)} (workers={workers}, poll={poll_seconds}s)', flush=True)
    running: list[dict] = []
    failures: list[str] = []
    repo_root = str(Path(__file__).resolve().parents[1])

    while pending or running:
        still_running = []
        for item in running:
            ret = item['proc'].poll()
            if ret is None:
                still_running.append(item)
            else:
                item['log_fp'].close()
                tag = f"{item['model']}_s{item['subject']}_seed{item['seed']}"
                if ret != 0:
                    failures.append(f'{tag} exited with {ret} (log: {item["log_path"]})')
                    print(f'[FAIL] {tag} exit={ret}', flush=True)
                else:
                    print(f'[COMPLETE] {tag} (pending={len(pending)}, active={len(still_running)})', flush=True)
        running = still_running

        if pending and len(running) < workers:
            avail_gpus = query_available_gpus(min_free_mib=8192, max_util=75)
            in_use = [r['gpu'] for r in running]
            ordered_gpus = [g for g in avail_gpus if g not in in_use] + [g for g in avail_gpus if g in in_use]
            while pending and len(running) < workers and ordered_gpus:
                gpu = ordered_gpus.pop(0)
                m_name, s, sd = pending.pop(0)
                stem = f'{m_name}_s{s}_seed{sd}'
                log_path = log_dir / f'{stem}.log'
                log_fp = log_path.open('w')
                cmd = [
                    'nice', '-n', '10',
                    sys.executable, '-u', '-B', '-m', 'diagnostics.teacher_signal_purification_audit',
                    '--mode', 'worker',
                    '--model', m_name,
                    '--dataset', dataset,
                    '--subject', str(s),
                    '--seed', str(sd),
                    '--gpu', str(gpu),
                ]
                if overwrite:
                    cmd.append('--overwrite')
                env = dict(os.environ)
                for k in THREAD_KEYS:
                    env[k] = '1'
                env['PYTHONPATH'] = repo_root
                proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=repo_root)
                running.append({
                    'proc': proc, 'gpu': gpu, 'model': m_name, 'subject': s, 'seed': sd,
                    'log_fp': log_fp, 'log_path': log_path,
                })
                print(f'[LAUNCH] {stem} on cuda:{gpu} (pid={proc.pid})', flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failures:
        raise RuntimeError('Some purification audit workers failed:\n' + '\n'.join(failures))

    aggregate_and_export(dataset, subjects, seeds, out_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('queue', 'worker', 'report'), default='queue')
    ap.add_argument('--dataset', default='BNCI2014001')
    ap.add_argument('--model', choices=TEACHERS, default='mirepnet')
    ap.add_argument('--subject', type=int, default=0)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(SUBJECTS_001))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--poll-seconds', type=float, default=10.0)
    ap.add_argument('--out-name', default='teacher_signal_purification_v1')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    if args.mode == 'worker':
        run_single_unit(args.model, args.dataset, args.subject, args.seed, args.gpu, args.overwrite)
    elif args.mode == 'report':
        aggregate_and_export(args.dataset, args.subjects, args.seeds, args.out_name)
    else:
        run_queue(args.dataset, args.subjects, args.seeds, args.workers, args.poll_seconds, args.out_name, args.overwrite)


if __name__ == '__main__':
    main()
