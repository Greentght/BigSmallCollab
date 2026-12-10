"""Pure NumPy/SciPy/scikit-learn physiological feature, projection, and perturbation library.

Strictly zero MLP, zero test leakage, deterministic, and single-CPU-thread safe.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

FS = 250

BANDS_6: tuple[tuple[str, float, float], ...] = (
    ('delta', 1.0, 4.0),
    ('theta', 4.0, 8.0),
    ('mu', 8.0, 13.0),
    ('low_beta', 13.0, 20.0),
    ('high_beta', 20.0, 30.0),
    ('gamma', 30.0, 40.0),
)
BAND_NAMES_6 = tuple(b[0] for b in BANDS_6)
RIEM_BANDS = (
    ('theta', 4.0, 8.0),
    ('mu', 8.0, 13.0),
    ('low_beta', 13.0, 20.0),
    ('high_beta', 20.0, 30.0),
)

BNCI001_CHANNELS = (
    'FZ', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4',
    'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6',
    'CP3', 'CP1', 'CPZ', 'CP2', 'CP4',
    'P1', 'PZ', 'P2', 'POZ',
)
BNCI15001_CHANNELS = (
    'FC3', 'FCZ', 'FC4',
    'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6',
    'CP3', 'CPZ', 'CP4',
)
ALEXMI_CHANNELS = (
    'FPZ', 'F7', 'F3', 'FZ', 'F4', 'F8',
    'T7', 'C3', 'CZ', 'C4', 'T8',
    'P7', 'P3', 'PZ', 'P4', 'P8',
)

MOTOR_HAND_6 = ('C5', 'C3', 'C1', 'C2', 'C4', 'C6')
NONMOTOR_MATCHED_6 = ('FZ', 'FC1', 'FC2', 'P1', 'PZ', 'POZ')
MOTOR_STRIP_13 = ('FC3', 'FCZ', 'FC4', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'CP3', 'CPZ', 'CP4')
NONMOTOR_9 = ('FZ', 'FC1', 'FC2', 'CP1', 'CP2', 'P1', 'PZ', 'P2', 'POZ')

DATASET_ROI_SPECS: dict[str, dict[str, object]] = {
    'BNCI2014001': {
        'channels': BNCI001_CHANNELS,
        'motor_core': MOTOR_HAND_6,
        'nonmotor_matched': NONMOTOR_MATCHED_6,
        'motor_strip': MOTOR_STRIP_13,
        'nonmotor_all': NONMOTOR_9,
        'contrast_pair': ('C4', 'C3'),  # Left vs Right Hand
        'frontal_ch': 'FZ',
        'motor_probe_chs': ('C3', 'C4', 'CZ'),
    },
    'BNCI2014001-4': {
        'channels': BNCI001_CHANNELS,
        'motor_core': MOTOR_HAND_6,
        'nonmotor_matched': NONMOTOR_MATCHED_6,
        'motor_strip': MOTOR_STRIP_13,
        'nonmotor_all': NONMOTOR_9,
        'contrast_pair': ('C4', 'C3'),
        'frontal_ch': 'FZ',
        'motor_probe_chs': ('C3', 'C4', 'CZ'),
    },
    'BNCI2015001': {
        'channels': BNCI15001_CHANNELS,
        # Right Hand (left M1 C3/C1) + Feet (midline CZ/CPZ) vs matched 4-ch ipsilateral non-target right M1
        'motor_core': ('C3', 'C1', 'CZ', 'CPZ'),
        'nonmotor_matched': ('FC4', 'C4', 'C6', 'CP4'),
        'motor_strip': BNCI15001_CHANNELS,
        'nonmotor_all': ('FC4', 'C2', 'C4', 'C6', 'CP4'),
        'contrast_pair': ('CZ', 'C3'),  # Feet vs Right Hand
        'frontal_ch': 'FCZ',
        'motor_probe_chs': ('C3', 'C4', 'CZ'),
    },
    'AlexMI': {
        'channels': ALEXMI_CHANNELS,
        # Exact 3-ch central motor strip vs matched 3-ch peripheral non-motor control
        'motor_core': ('C3', 'CZ', 'C4'),
        'nonmotor_matched': ('FPZ', 'P7', 'P8'),
        'motor_strip': ('F3', 'FZ', 'F4', 'C3', 'CZ', 'C4', 'P3', 'PZ', 'P4'),
        'nonmotor_all': ('FPZ', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8'),
        'contrast_pair': ('CZ', 'C3'),  # Right Hand vs Feet
        'frontal_ch': 'FZ',
        'motor_probe_chs': ('C3', 'C4', 'CZ'),
    },
}


def resolve_roi_spec(ch_names: Sequence[str], dataset: str | None = None) -> dict[str, object]:
    if dataset is not None and dataset in DATASET_ROI_SPECS:
        return DATASET_ROI_SPECS[dataset]
    ch_set = {str(c).upper() for c in ch_names}
    for spec in DATASET_ROI_SPECS.values():
        if len(spec['channels']) == len(ch_names) and set(spec['channels']) == ch_set:
            return spec
    return DATASET_ROI_SPECS['BNCI2014001']


def channel_indices(ch_names: Sequence[str], subset: Sequence[str]) -> list[int]:
    lookup = {str(c).upper(): i for i, c in enumerate(ch_names)}
    return [lookup[str(c).upper()] for c in subset]


# ---------------------------------------------------------------------------
# Filtering & Exact Causal Signal Perturbations
# ---------------------------------------------------------------------------

def bandpass_filter(x: np.ndarray, low: float, high: float, fs: int = FS, order: int = 4) -> np.ndarray:
    sos = butter(order, (low, high), btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def bandstop_filter(x: np.ndarray, low: float, high: float, fs: int = FS, order: int = 4) -> np.ndarray:
    sos = butter(order, (low, high), btype='bandstop', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def _phase_mask(t_len: int, fs: int, fmin: float | None, fmax: float | None) -> np.ndarray:
    freqs = np.fft.rfftfreq(t_len, d=1.0 / fs)
    mask = np.ones(len(freqs), dtype=bool)
    mask[0] = False  # preserve DC
    if t_len % 2 == 0:
        mask[-1] = False  # preserve Nyquist (must stay real for exact Parseval equality)
    if fmin is not None:
        mask &= freqs >= float(fmin)
    if fmax is not None:
        mask &= freqs <= float(fmax)
    return mask


def shared_phase_scramble(
    x: np.ndarray,
    rng: np.random.Generator,
    fs: int = FS,
    fmin: float | None = None,
    fmax: float | None = None,
) -> np.ndarray:
    """Multiply all channels identically by e^{i phi_k} per frequency bin.

    Mathematically preserves exact cross-channel spatial covariance X X^T / T
    and exact cross-spectral density at every frequency bin, while destroying
    single-channel temporal waveforms and cross-frequency phase coupling.
    """
    arr = np.asarray(x, dtype=np.float64)
    n, c, t_len = arr.shape
    spec = np.fft.rfft(arr, axis=-1)
    mask = _phase_mask(t_len, fs, fmin, fmax)
    n_bins = int(mask.sum())
    if n_bins > 0:
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1, n_bins))
        phasor = np.exp(1j * phi)
        spec[:, :, mask] *= phasor
    return np.fft.irfft(spec, n=t_len, axis=-1)


def indep_phase_scramble(
    x: np.ndarray,
    rng: np.random.Generator,
    fs: int = FS,
    fmin: float | None = None,
    fmax: float | None = None,
) -> np.ndarray:
    """Multiply each channel independently by e^{i phi_{c,k}} per frequency bin.

    Preserves exact per-channel magnitude PSD while destroying cross-channel
    relative phase differences and off-diagonal spatial covariance.
    """
    arr = np.asarray(x, dtype=np.float64)
    n, c, t_len = arr.shape
    spec = np.fft.rfft(arr, axis=-1)
    mask = _phase_mask(t_len, fs, fmin, fmax)
    n_bins = int(mask.sum())
    if n_bins > 0:
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(n, c, n_bins))
        phasor = np.exp(1j * phi)
        spec[:, :, mask] *= phasor
    return np.fft.irfft(spec, n=t_len, axis=-1)


def subwindow_shuffle(x: np.ndarray, rng: np.random.Generator, win_samples: int) -> np.ndarray:
    """Randomly permute non-overlapping temporal sub-windows identically across channels per trial."""
    arr = np.asarray(x, dtype=np.float64)
    n, c, t_len = arr.shape
    if t_len % win_samples != 0:
        raise ValueError(f't_len={t_len} not divisible by win_samples={win_samples}')
    n_win = t_len // win_samples
    blocks = arr.reshape(n, c, n_win, win_samples)
    out = np.empty_like(blocks)
    for i in range(n):
        perm = rng.permutation(n_win)
        # Ensure non-trivial permutation when n_win > 1
        if n_win > 1 and np.array_equal(perm, np.arange(n_win)):
            perm = np.roll(perm, 1)
        out[i] = blocks[i, :, perm, :].transpose(1, 0, 2)
    return out.reshape(n, c, t_len)


def class_balanced_mean_waveform(raw_cal: np.ndarray, y_cal: np.ndarray) -> np.ndarray:
    """Class-balanced calibration mean waveform [C, T] for zero-leakage spatial/temporal occlusion."""
    classes = np.unique(y_cal)
    per_class = [np.asarray(raw_cal[y_cal == cls], dtype=np.float64).mean(axis=0) for cls in classes]
    return np.mean(per_class, axis=0)


def occlude_channels(x: np.ndarray, baseline_ct: np.ndarray, ch_idx: Sequence[int]) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    idx = list(ch_idx)
    out[:, idx, :] = baseline_ct[None, idx, :]
    return out


def occlude_channels_trial_shuffle(
    x: np.ndarray,
    ch_idx: Sequence[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """EA-safe spatial channel occlusion: permute trial assignment on `ch_idx` via a derangement.

    Preserves exact marginal channel variance, amplitude distribution, and 1/f spectrum
    (preventing singular covariance / Euclidean Alignment R^{-1/2} blowup), while completely
    destroying trial-specific neural signals and cross-channel phase locking on `ch_idx`.
    """
    out = np.asarray(x, dtype=np.float64).copy()
    n = out.shape[0]
    if n <= 1:
        return out
    idx = list(ch_idx)
    perm = rng.permutation(n)
    # Enforce derangement (no trial keeps its own channel waveform)
    fixed = np.where(perm == np.arange(n))[0]
    if len(fixed) == 1:
        i = int(fixed[0])
        j = (i + 1) % n
        perm[i], perm[j] = perm[j], perm[i]
    elif len(fixed) > 1:
        perm[fixed] = np.roll(perm[fixed], 1)
    out[:, idx, :] = out[perm][:, idx, :]
    return out


# ---------------------------------------------------------------------------
# Unbiased Linear CKA (Song et al. 2012 / Kornblith et al. 2019)
# ---------------------------------------------------------------------------

def unbiased_hsic_from_uncentered_gram(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    if n <= 3 or K.shape != (n, n) or L.shape != (n, n):
        raise ValueError(f'Unbiased HSIC requires matching [N>3, N] Gram matrices, got {K.shape}, {L.shape}')
    Kt = np.array(K, dtype=np.float64, copy=True)
    Lt = np.array(L, dtype=np.float64, copy=True)
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    trace_kl = float(np.sum(Kt * Lt))
    sum_k = float(np.sum(Kt))
    sum_l = float(np.sum(Lt))
    cross_rows = float(np.dot(np.sum(Kt, axis=1), np.sum(Lt, axis=1)))
    val = (
        trace_kl
        + (sum_k * sum_l) / ((n - 1.0) * (n - 2.0))
        - (2.0 / (n - 2.0)) * cross_rows
    ) / (n * (n - 3.0))
    return float(val)


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[:, None]
    if Y64.ndim == 1:
        Y64 = Y64[:, None]
    # Standardize columns? No: linear CKA is invariant to isotropic scaling;
    # center features across samples first to avoid arbitrary mean-offset domination.
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    Yc = Y64 - Y64.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic_xx = max(unbiased_hsic_from_uncentered_gram(K, K), 0.0)
    hsic_yy = max(unbiased_hsic_from_uncentered_gram(L, L), 0.0)
    denom = math.sqrt(hsic_xx * hsic_yy)
    if denom <= 1e-15:
        return 0.0
    val = unbiased_hsic_from_uncentered_gram(K, L) / denom
    return float(max(-1.0, min(1.0, val)))


# ---------------------------------------------------------------------------
# Exact SVD / Dual LOO-CV Ridge Regression (Exact for D >> N and D << N, NO MLP)
# ---------------------------------------------------------------------------

def fast_exact_ridge_cv(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_test: np.ndarray,
    alphas: Sequence[float] | None = None,
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Ridge regression with closed-form LOO-CV alpha selection via SVD.

    Mathematically identical to primal Ridge (w = (X^T X + a I)^{-1} X^T y) for both
    D << N and D >> N, evaluated independently per target column of Y.

    Returns: (Y_hat_cal, Y_hat_test, best_alphas) with same 1D/2D shape as Y_cal.
    """
    was_1d = (np.asarray(Y_cal).ndim == 1)
    Xtr = np.asarray(X_cal, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    Ytr = np.asarray(Y_cal, dtype=np.float64)
    if was_1d:
        Ytr = Ytr[:, None]
    n_tr, _ = Xtr.shape
    n_targets = Ytr.shape[1]

    x_mean = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - x_mean
    Xte_c = Xte - x_mean
    if standardize:
        x_std = Xtr_c.std(axis=0, keepdims=True)
        x_std = np.where(x_std < 1e-12, 1.0, x_std)
        # Normalize by sqrt(D) so Gram eigenvalues stay O(N) regardless of D in [1, 17600]
        scale = math.sqrt(float(max(Xtr_c.shape[1], 1)))
        Xtr_c = Xtr_c / (x_std * scale)
        Xte_c = Xte_c / (x_std * scale)

    y_mean = Ytr.mean(axis=0, keepdims=True)
    Ytr_c = Ytr - y_mean

    if alphas is None:
        alpha_grid = np.logspace(-4.0, 5.0, 37, dtype=np.float64)
    else:
        alpha_grid = np.asarray(alphas, dtype=np.float64)

    # Compact SVD of centered Xtr_c = U diag(s) V^T
    # For high-D (D > N), compute eigendecomposition of K = Xtr_c @ Xtr_c.T (N x N) — exact & 100x faster!
    if Xtr_c.shape[1] > n_tr:
        K_tr = Xtr_c @ Xtr_c.T
        K_te = Xte_c @ Xtr_c.T
        evals, U = eigh(K_tr)
        evals = np.maximum(evals, 0.0)
        # Keep non-trivial singular values
        s2 = evals  # shape [r]
        UT_Y = U.T @ Ytr_c  # [r, M]
        # Closed-form LOO residuals: e_loo(alpha) = (Y_c - H_a Y_c) / (1 - diag(H_a))
        # where H_a = U diag(s2 / (s2 + a)) U^T
        best_alphas = np.empty(n_targets, dtype=np.float64)
        best_mse = np.full(n_targets, np.inf, dtype=np.float64)
        U2 = U ** 2
        for a in alpha_grid:
            filt = s2 / (s2 + a)  # [r]
            h_diag = np.clip(U2 @ filt, 0.0, 1.0 - 1e-9)  # [N]
            pred_c = U @ (filt[:, None] * UT_Y)  # [N, M]
            # Account for centered intercept LOO leverage (+1/N on centered mean)
            denom = np.clip(1.0 - h_diag - 1.0 / n_tr, 1e-6, None)
            loo_err = (Ytr_c - pred_c) / denom[:, None]
            mse = np.mean(loo_err ** 2, axis=0)
            improved = mse < best_mse
            best_mse[improved] = mse[improved]
            best_alphas[improved] = a

        Y_hat_tr = np.empty_like(Ytr)
        Y_hat_te = np.empty((Xte.shape[0], n_targets), dtype=np.float64)
        for m in range(n_targets):
            a = best_alphas[m]
            # Dual weights: c = (K_tr + a I)^{-1} y_c = U diag(1/(s2 + a)) U^T y_c
            dual_w = U @ (UT_Y[:, m] / (s2 + a))
            Y_hat_tr[:, m] = (K_tr @ dual_w) + y_mean[0, m]
            Y_hat_te[:, m] = (K_te @ dual_w) + y_mean[0, m]
    else:
        U, s, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
        s2 = s ** 2
        UT_Y = U.T @ Ytr_c
        U2 = U ** 2
        best_alphas = np.empty(n_targets, dtype=np.float64)
        best_mse = np.full(n_targets, np.inf, dtype=np.float64)
        for a in alpha_grid:
            filt = s2 / (s2 + a)
            h_diag = np.clip(U2 @ filt, 0.0, 1.0 - 1e-9)
            pred_c = U @ (filt[:, None] * UT_Y)
            denom = np.clip(1.0 - h_diag - 1.0 / n_tr, 1e-6, None)
            loo_err = (Ytr_c - pred_c) / denom[:, None]
            mse = np.mean(loo_err ** 2, axis=0)
            improved = mse < best_mse
            best_mse[improved] = mse[improved]
            best_alphas[improved] = a

        Y_hat_tr = np.empty_like(Ytr)
        Y_hat_te = np.empty((Xte.shape[0], n_targets), dtype=np.float64)
        for m in range(n_targets):
            a = best_alphas[m]
            # Primal weights w = V diag(s / (s^2 + a)) U^T y_c
            w = Vt.T @ ((s / (s2 + a)) * UT_Y[:, m])
            Y_hat_tr[:, m] = (Xtr_c @ w) + y_mean[0, m]
            Y_hat_te[:, m] = (Xte_c @ w) + y_mean[0, m]

    if was_1d:
        return Y_hat_tr[:, 0], Y_hat_te[:, 0], best_alphas
    return Y_hat_tr, Y_hat_te, best_alphas


def fast_exact_ridge_oof_cv(
    X: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    stratify_y: np.ndarray | None = None,
    alphas: Sequence[float] | None = None,
    standardize: bool = True,
) -> np.ndarray:
    """Strictly out-of-fold K-fold nested LOO-CV Ridge predictions on unseen test-set activations.

    Eliminates memorized-training-set distribution shift while guaranteeing every sample i
    is predicted strictly out-of-sample (zero leakage, zero MLP).
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    was_1d = (Y64.ndim == 1)
    Y2 = Y64[:, None] if was_1d else Y64
    n = X64.shape[0]
    k = max(2, min(int(n_splits), n))

    if stratify_y is not None:
        _, counts = np.unique(stratify_y, return_counts=True)
        if int(counts.min()) >= k:
            splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(seed))
            splits = list(splitter.split(X64, stratify_y))
        else:
            splitter = KFold(n_splits=k, shuffle=True, random_state=int(seed))
            splits = list(splitter.split(X64))
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=int(seed))
        splits = list(splitter.split(X64))

    Y_oof = np.empty_like(Y2, dtype=np.float64)
    for tr_idx, va_idx in splits:
        _, y_va_hat, _ = fast_exact_ridge_cv(
            X64[tr_idx], Y2[tr_idx], X64[va_idx], alphas=alphas, standardize=standardize
        )
        Y_oof[va_idx] = y_va_hat
    return Y_oof[:, 0] if was_1d else Y_oof


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def multi_r2_mean(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    yt = np.asarray(Y_true, dtype=np.float64)
    yp = np.asarray(Y_pred, dtype=np.float64)
    if yt.ndim == 1:
        return r2_score_safe(yt, yp)
    return float(np.mean([r2_score_safe(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]))


# ---------------------------------------------------------------------------
# Explicit Physical / Physiological Feature Extractors (Zero Test Leakage)
# ---------------------------------------------------------------------------

def compute_bandpower_6(raw: np.ndarray, fs: int = FS) -> np.ndarray:
    """Return [N, C, 6] log bandpower for BANDS_6."""
    n, c, _ = raw.shape
    out = np.empty((n, c, len(BANDS_6)), dtype=np.float64)
    for bi, (_, lo, hi) in enumerate(BANDS_6):
        xb = bandpass_filter(raw, lo, hi, fs=fs)
        out[:, :, bi] = np.log(np.mean(xb ** 2, axis=-1) + 1e-12)
    return out


def compute_periodic_and_aperiodic(raw: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD (1-40 Hz) + robust Huber log-log 1/f decomposition per trial x channel.

    Returns:
        P_periodic: [N, C, 6] periodic residual log10-PSD averaged in each of BANDS_6
        aperiodic:  [N, C, 2] (offset, exponent) from log10(PSD) = offset - exponent * log10(f)
    """
    arr = np.asarray(raw, dtype=np.float64)
    n, c, t_len = arr.shape
    nperseg = min(256, t_len)
    freqs, psd = welch(arr, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    fit_mask = (freqs >= 1.0) & (freqs <= 40.0)
    f_fit = freqs[fit_mask]
    log_f = np.log10(f_fit)[:, None]
    log_psd = np.log10(np.maximum(psd[:, :, fit_mask], 1e-20))

    # Band masks inside f_fit
    b_masks = [(f_fit >= lo) & (f_fit <= hi) for (_, lo, hi) in BANDS_6]
    # Fast vectorized IRLS (Huber-like) for all N*C spectra simultaneously (~50x faster than Python loop)
    y_mat = log_psd.reshape(-1, len(f_fit))  # [M, F]
    X_des = np.column_stack([np.ones(len(f_fit)), -log_f[:, 0]])  # [F, 2] -> [offset, exponent]
    # Initial OLS fit
    pinv_x = np.linalg.pinv(X_des)  # [2, F]
    beta = y_mat @ pinv_x.T  # [M, 2]
    # 5 iterations of vectorized Huber IRLS (delta = 0.25 log10 units)
    delta = 0.25
    for _ in range(5):
        resid = y_mat - beta @ X_des.T  # [M, F]
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))  # [M, F]
        # Closed-form 2x2 weighted normal equations for each row m
        w00 = np.sum(w, axis=1)
        w01 = np.sum(w * X_des[:, 1][None, :], axis=1)
        w11 = np.sum(w * (X_des[:, 1] ** 2)[None, :], axis=1)
        rhs0 = np.sum(w * y_mat, axis=1)
        rhs1 = np.sum(w * X_des[:, 1][None, :] * y_mat, axis=1)
        det = np.maximum(w00 * w11 - w01 ** 2, 1e-12)
        b0 = (w11 * rhs0 - w01 * rhs1) / det
        b1 = (-w01 * rhs0 + w00 * rhs1) / det
        beta[:, 0] = b0
        beta[:, 1] = b1

    aperiodic_fit = beta @ X_des.T  # [M, F]
    periodic_resid = (y_mat - aperiodic_fit).reshape(n, c, len(f_fit))
    P_periodic = np.empty((n, c, len(BANDS_6)), dtype=np.float64)
    for bi, bm in enumerate(b_masks):
        P_periodic[:, :, bi] = np.mean(periodic_resid[:, :, bm], axis=-1)
    aperiodic = beta.reshape(n, c, 2)
    return P_periodic, aperiodic


def _spd_logm(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    evals, evecs = eigh(0.5 * (mat + mat.T))
    evals = np.maximum(evals, eps)
    return (evecs * np.log(evals)[None, :]) @ evecs.T


def _spd_expm(mat: np.ndarray) -> np.ndarray:
    evals, evecs = eigh(0.5 * (mat + mat.T))
    return (evecs * np.exp(evals)[None, :]) @ evecs.T


def _spd_invsqrtm(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    evals, evecs = eigh(0.5 * (mat + mat.T))
    evals = np.maximum(evals, eps)
    return (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T


def compute_spd_covariances(x_band: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Compute regularized SPD spatial covariance matrices [N, C, C] from bandpass-filtered EEG."""
    arr = np.asarray(x_band, dtype=np.float64)
    n, c, t_len = arr.shape
    covs = np.empty((n, c, c), dtype=np.float64)
    eye = np.eye(c, dtype=np.float64)
    for i in range(n):
        xc = arr[i] - arr[i].mean(axis=-1, keepdims=True)
        cov = (xc @ xc.T) / float(t_len)
        tr = max(float(np.trace(cov)), 1e-12)
        cov = (1.0 - reg) * cov + reg * (tr / c) * eye
        covs[i] = 0.5 * (cov + cov.T)
    return covs


def fit_riemannian_ts(covs_cal: np.ndarray, max_iter: int = 20, tol: float = 1e-10) -> dict[str, np.ndarray]:
    """Fit exact Affine-Invariant Riemannian (Fréchet/Karcher) mean M strictly on calibration covariances."""
    logs = np.array([_spd_logm(c) for c in covs_cal], dtype=np.float64)
    M = _spd_expm(logs.mean(axis=0))
    for _ in range(max_iter):
        evals, evecs = eigh(0.5 * (M + M.T))
        evals = np.maximum(evals, 1e-10)
        M_sqrt = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
        M_invsqrt = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
        J = np.mean([_spd_logm(M_invsqrt @ c @ M_invsqrt) for c in covs_cal], axis=0)
        if float(np.linalg.norm(J, ord='fro')) < tol:
            break
        M = M_sqrt @ _spd_expm(J) @ M_sqrt
        M = 0.5 * (M + M.T)
    M_invsqrt = _spd_invsqrtm(M)
    c_dim = covs_cal.shape[1]
    iu = np.triu_indices(c_dim)
    scale = np.where(iu[0] == iu[1], 1.0, math.sqrt(2.0))
    return {'M': M, 'M_invsqrt': M_invsqrt, 'iu0': iu[0], 'iu1': iu[1], 'scale': scale}


def transform_riemannian_ts(covs: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    """Map SPD matrices [N, C, C] into Euclidean tangent space vectors [N, C*(C+1)/2]."""
    Minv = state['M_invsqrt']
    iu0, iu1, scale = state['iu0'], state['iu1'], state['scale']
    n = covs.shape[0]
    out = np.empty((n, len(scale)), dtype=np.float64)
    for i in range(n):
        whitened = Minv @ covs[i] @ Minv
        tmat = _spd_logm(whitened)
        out[i] = tmat[iu0, iu1] * scale
    return out


def fit_csp_binary(x_band: np.ndarray, y_bin: np.ndarray, n_pairs: int = 2, reg: float = 1e-3) -> np.ndarray:
    covs = compute_spd_covariances(x_band, reg=reg)
    c0 = covs[y_bin == 0].mean(axis=0)
    c1 = covs[y_bin == 1].mean(axis=0)
    cc = c0 + c1
    cc = 0.5 * (cc + cc.T) + 1e-8 * np.eye(cc.shape[0])
    evals, evecs = eigh(c0, cc)
    order = np.argsort(evals)
    pick = np.concatenate([order[:n_pairs], order[-n_pairs:]])
    return evecs[:, pick].T  # [2*n_pairs, C]


def csp_logvar(x_band: np.ndarray, filters: np.ndarray) -> np.ndarray:
    proj = np.einsum('fc,nct->nft', filters, np.asarray(x_band, dtype=np.float64))
    var = np.var(proj, axis=-1) + 1e-12
    return np.log(var / np.sum(var, axis=-1, keepdims=True))


def fit_transform_fbcsp(
    raw_cal: np.ndarray,
    y_cal: np.ndarray,
    raw_test: np.ndarray,
    n_pairs: int = 2,
    fs: int = FS,
) -> tuple[np.ndarray, np.ndarray]:
    """4-band FBCSP (binary or OvR multi-class) fitted strictly on calibration split."""
    classes = np.unique(y_cal)
    cal_feats, test_feats = [], []
    for _, lo, hi in RIEM_BANDS:
        xtr = bandpass_filter(raw_cal, lo, hi, fs=fs)
        xte = bandpass_filter(raw_test, lo, hi, fs=fs)
        if len(classes) == 2:
            y_bin = (y_cal == classes[1]).astype(np.int64)
            W = fit_csp_binary(xtr, y_bin, n_pairs=n_pairs)
            cal_feats.append(csp_logvar(xtr, W))
            test_feats.append(csp_logvar(xte, W))
        else:
            for cls in classes:
                y_bin = (y_cal == cls).astype(np.int64)
                W = fit_csp_binary(xtr, y_bin, n_pairs=n_pairs)
                cal_feats.append(csp_logvar(xtr, W))
                test_feats.append(csp_logvar(xte, W))
    return np.concatenate(cal_feats, axis=1), np.concatenate(test_feats, axis=1)


def compute_wpli_features(raw: np.ndarray, ch_idx: Sequence[int], fs: int = FS) -> np.ndarray:
    """Compute motor-strip weighted Phase Lag Index (wPLI) in mu (8-13) and beta (13-30)."""
    idx = list(ch_idx)
    c = len(idx)
    iu0, iu1 = np.triu_indices(c, k=1)
    feats = []
    for lo, hi in ((8.0, 13.0), (13.0, 30.0)):
        xb = bandpass_filter(raw[:, idx, :], lo, hi, fs=fs)
        z = hilbert(xb, axis=-1)  # [N, c, T] complex analytic
        n = z.shape[0]
        wpli = np.empty((n, len(iu0)), dtype=np.float64)
        for i in range(n):
            # Im(Z_a * conj(Z_b)) for all upper-tri pairs
            im = np.imag(z[i, iu0, :] * np.conj(z[i, iu1, :]))  # [P, T]
            num = np.abs(np.mean(im, axis=-1))
            den = np.mean(np.abs(im), axis=-1) + 1e-12
            wpli[i] = num / den
        feats.append(wpli)
    return np.concatenate(feats, axis=1)


def compute_timedyn_features(
    raw: np.ndarray,
    ch_names: Sequence[str],
    fs: int = FS,
    dataset: str | None = None,
) -> dict[str, np.ndarray]:
    """4-window (1s each) motor-strip mu & beta log-power trajectory, task-pair ERD contrast, and early-late slope."""
    spec = resolve_roi_spec(ch_names, dataset=dataset)
    strip_idx = channel_indices(ch_names, spec['motor_strip'])
    ch_a, ch_b = spec['contrast_pair']
    ca_i = channel_indices(ch_names, [ch_a])[0]
    cb_i = channel_indices(ch_names, [ch_b])[0]
    n = raw.shape[0]
    win_len = fs  # 1s windows -> 4 windows
    n_win = raw.shape[-1] // win_len

    x_mu = bandpass_filter(raw, 8.0, 13.0, fs=fs)
    x_beta = bandpass_filter(raw, 13.0, 30.0, fs=fs)

    mu_win = np.empty((n, len(strip_idx), n_win), dtype=np.float64)
    beta_win = np.empty((n, len(strip_idx), n_win), dtype=np.float64)
    ca_mu_win = np.empty((n, n_win), dtype=np.float64)
    cb_mu_win = np.empty((n, n_win), dtype=np.float64)
    for w in range(n_win):
        sl = slice(w * win_len, (w + 1) * win_len)
        mu_win[:, :, w] = np.log(np.mean(x_mu[:, strip_idx, sl] ** 2, axis=-1) + 1e-12)
        beta_win[:, :, w] = np.log(np.mean(x_beta[:, strip_idx, sl] ** 2, axis=-1) + 1e-12)
        ca_mu_win[:, w] = np.log(np.mean(x_mu[:, ca_i, sl] ** 2, axis=-1) + 1e-12)
        cb_mu_win[:, w] = np.log(np.mean(x_mu[:, cb_i, sl] ** 2, axis=-1) + 1e-12)

    # Task contrast trajectory: e.g. log(P_C4) - log(P_C3) for L/R hand, or log(P_CZ) - log(P_C3) for Feet/R-hand
    lat_traj = ca_mu_win - cb_mu_win  # [N, 4]
    # Early (0-2s) minus late (2-4s) motor mu slope
    early_late_slope = mu_win[:, :, :2].mean(axis=(1, 2)) - mu_win[:, :, 2:].mean(axis=(1, 2))
    # Peak contrast window per trial
    peak_win = np.argmax(np.abs(lat_traj), axis=1)  # [N]
    feat_vec = np.concatenate(
        [
            mu_win.reshape(n, -1),
            beta_win.reshape(n, -1),
            lat_traj,
            early_late_slope[:, None],
        ],
        axis=1,
    )
    return {
        'feat': feat_vec,
        'lat_traj': lat_traj,
        'lat_mean': lat_traj.mean(axis=1),
        'early_late_slope': early_late_slope,
        'peak_win': peak_win,
    }


def compute_nuisance_features(
    raw: np.ndarray,
    P_band: np.ndarray,
    aperiodic: np.ndarray,
    ch_names: Sequence[str],
    fs: int = FS,
    dataset: str | None = None,
) -> dict[str, np.ndarray]:
    """Explicit non-MI / nuisance proxy bundle: 1/f offset & exponent, delta, gamma, slow-wave means."""
    spec = resolve_roi_spec(ch_names, dataset=dataset)
    fz_i = channel_indices(ch_names, [spec['frontal_ch']])[0]
    n = raw.shape[0]
    x_slow = bandpass_filter(raw, 0.5, 4.0, fs=fs)
    win_len = fs
    n_win = raw.shape[-1] // win_len
    slow_means = np.stack(
        [x_slow[:, :, w * win_len:(w + 1) * win_len].mean(axis=-1) for w in range(n_win)],
        axis=-1,
    )  # [N, C, 4]
    delta_p = P_band[:, :, 0]  # [N, C]
    gamma_p = P_band[:, :, 5]  # [N, C]
    offset_all = aperiodic[:, :, 0]  # [N, C]
    exp_all = aperiodic[:, :, 1]  # [N, C]
    feat = np.concatenate(
        [
            offset_all,
            exp_all,
            delta_p,
            gamma_p,
            slow_means.reshape(n, -1),
        ],
        axis=1,
    )
    targets = np.column_stack([
        offset_all.mean(axis=1),
        exp_all.mean(axis=1),
        delta_p.mean(axis=1),
        delta_p[:, fz_i],
        gamma_p.mean(axis=1),
    ])
    return {'feat': feat, 'targets': targets}


def _fit_pca_compress(X_cal: np.ndarray, X_test: np.ndarray, n_comp: int) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    Z_cal = scaler.fit_transform(np.asarray(X_cal, dtype=np.float64))
    Z_test = scaler.transform(np.asarray(X_test, dtype=np.float64))
    k = max(1, min(int(n_comp), Z_cal.shape[0] - 2, Z_cal.shape[1]))
    pca = PCA(n_components=k, svd_solver='full')
    return pca.fit_transform(Z_cal), pca.transform(Z_test)


def build_physiological_bundle(
    raw_cal: np.ndarray,
    y_cal: np.ndarray,
    raw_test: np.ndarray,
    y_test: np.ndarray,
    ch_names: Sequence[str] = BNCI001_CHANNELS,
    fs: int = FS,
    dataset: str | None = None,
) -> dict[str, object]:
    """Fit all explicit physiological feature extractors strictly on calibration and transform test."""
    spec = resolve_roi_spec(ch_names, dataset=dataset)
    n_classes = int(len(np.unique(y_cal)))
    P_band_cal = compute_bandpower_6(raw_cal, fs=fs)
    P_band_test = compute_bandpower_6(raw_test, fs=fs)
    P_per_cal, aperiodic_cal = compute_periodic_and_aperiodic(raw_cal, fs=fs)
    P_per_test, aperiodic_test = compute_periodic_and_aperiodic(raw_test, fs=fs)

    # 4-band Riemannian tangent space (strictly fitted on cal)
    riem_cal_parts, riem_test_parts = [], []
    riem_mubeta_cal_parts, riem_mubeta_test_parts = [], []
    for bname, lo, hi in RIEM_BANDS:
        xtr = bandpass_filter(raw_cal, lo, hi, fs=fs)
        xte = bandpass_filter(raw_test, lo, hi, fs=fs)
        cov_tr = compute_spd_covariances(xtr, reg=1e-4)
        cov_te = compute_spd_covariances(xte, reg=1e-4)
        st = fit_riemannian_ts(cov_tr)
        ts_tr = transform_riemannian_ts(cov_tr, st)
        ts_te = transform_riemannian_ts(cov_te, st)
        riem_cal_parts.append(ts_tr)
        riem_test_parts.append(ts_te)
        if bname in ('mu', 'low_beta', 'high_beta'):
            riem_mubeta_cal_parts.append(ts_tr)
            riem_mubeta_test_parts.append(ts_te)

    Riem_full_cal = np.concatenate(riem_cal_parts, axis=1)
    Riem_full_test = np.concatenate(riem_test_parts, axis=1)
    Riem_mubeta_cal = np.concatenate(riem_mubeta_cal_parts, axis=1)
    Riem_mubeta_test = np.concatenate(riem_mubeta_test_parts, axis=1)

    Riem_pca16_cal, Riem_pca16_test = _fit_pca_compress(Riem_full_cal, Riem_full_test, 16)
    Riem_mubeta_pca4_cal, Riem_mubeta_pca4_test = _fit_pca_compress(Riem_mubeta_cal, Riem_mubeta_test, 4)

    # Standalone classical Riemannian classifier (cal-only RidgeCV on one-hot / signed targets)
    if n_classes == 2:
        y_cal_signed = np.where(y_cal == 1, 1.0, -1.0)
        z_riem_cal, z_riem_test, _ = fast_exact_ridge_cv(Riem_full_cal, y_cal_signed, Riem_full_test)
        riem_pred_test = (z_riem_test >= 0.0).astype(np.int64)
        z_riem_logits_test = np.column_stack([-z_riem_test, z_riem_test])
    else:
        Y_oh = np.eye(n_classes, dtype=np.float64)[y_cal]
        z_riem_cal, z_riem_test, _ = fast_exact_ridge_cv(Riem_full_cal, Y_oh, Riem_full_test)
        riem_pred_test = z_riem_test.argmax(axis=1)
        z_riem_logits_test = z_riem_test
    riem_acc_pct = float(np.mean(riem_pred_test == y_test) * 100.0)

    # 4-band FBCSP + standalone LDA
    FBCSP_cal, FBCSP_test = fit_transform_fbcsp(raw_cal, y_cal, raw_test, n_pairs=2, fs=fs)
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    lda.fit(FBCSP_cal, y_cal)
    fbcsp_pred_test = lda.predict(FBCSP_test)
    fbcsp_acc_pct = float(np.mean(fbcsp_pred_test == y_test) * 100.0)
    fbcsp_dec_test = lda.decision_function(FBCSP_test)  # [N] for 2-class, [N, K] for 4-class

    # Time-dynamic ERD trajectory
    td_cal = compute_timedyn_features(raw_cal, ch_names, fs=fs, dataset=dataset)
    td_test = compute_timedyn_features(raw_test, ch_names, fs=fs, dataset=dataset)
    TimeDyn_pca8_cal, TimeDyn_pca8_test = _fit_pca_compress(td_cal['feat'], td_test['feat'], 8)

    # Determine subject calibration-mean peak ERD window (zero test leakage)
    if n_classes == 2:
        cal_class_diff = np.abs(td_cal['lat_traj'][y_cal == 1].mean(axis=0) - td_cal['lat_traj'][y_cal == 0].mean(axis=0))
    else:
        cal_class_diff = np.var([td_cal['lat_traj'][y_cal == k].mean(axis=0) for k in range(n_classes)], axis=0)
    cal_peak_win = int(np.argmax(cal_class_diff))
    latency_atypical_test = (td_test['peak_win'] != cal_peak_win)

    # Motor-strip wPLI functional connectivity
    strip_idx = channel_indices(ch_names, spec['motor_strip'])
    Conn_raw_cal = compute_wpli_features(raw_cal, strip_idx, fs=fs)
    Conn_raw_test = compute_wpli_features(raw_test, strip_idx, fs=fs)
    Conn_pca8_cal, Conn_pca8_test = _fit_pca_compress(Conn_raw_cal, Conn_raw_test, 8)
    Conn_pca2_cal, Conn_pca2_test = _fit_pca_compress(Conn_raw_cal, Conn_raw_test, 2)

    # Nuisance bundle (1/f + delta + gamma + slow wave)
    nuis_cal = compute_nuisance_features(raw_cal, P_band_cal, aperiodic_cal, ch_names, fs=fs, dataset=dataset)
    nuis_test = compute_nuisance_features(raw_test, P_band_test, aperiodic_test, ch_names, fs=fs, dataset=dataset)
    Nuis_pca8_cal, Nuis_pca8_test = _fit_pca_compress(nuis_cal['feat'], nuis_test['feat'], 8)

    # Layer 3 Probe Targets (motor periodic mu/beta + task contrast)
    p_chs = channel_indices(ch_names, spec['motor_probe_chs'])
    c3_i, c4_i, cz_i = p_chs[0], p_chs[1], p_chs[2]
    mubeta_targets_cal = np.column_stack([
        P_per_cal[:, c3_i, 2], P_per_cal[:, c4_i, 2], P_per_cal[:, cz_i, 2],
        P_per_cal[:, c3_i, 3], P_per_cal[:, c4_i, 3], P_per_cal[:, cz_i, 3],
        P_per_cal[:, c3_i, 4], P_per_cal[:, c4_i, 4],
        td_cal['lat_mean'],
    ])
    mubeta_targets_test = np.column_stack([
        P_per_test[:, c3_i, 2], P_per_test[:, c4_i, 2], P_per_test[:, cz_i, 2],
        P_per_test[:, c3_i, 3], P_per_test[:, c4_i, 3], P_per_test[:, cz_i, 3],
        P_per_test[:, c3_i, 4], P_per_test[:, c4_i, 4],
        td_test['lat_mean'],
    ])

    # Positive control matrix for Layer 3 (concatenation of explicit physical targets)
    pos_ctrl_cal = np.concatenate([
        mubeta_targets_cal,
        Riem_mubeta_pca4_cal,
        td_cal['early_late_slope'][:, None],
        Conn_pca2_cal,
        nuis_cal['targets'],
    ], axis=1)
    pos_ctrl_test = np.concatenate([
        mubeta_targets_test,
        Riem_mubeta_pca4_test,
        td_test['early_late_slope'][:, None],
        Conn_pca2_test,
        nuis_test['targets'],
    ], axis=1)

    # Raw EEG downsampled baseline (4x decimated -> 22*250 = 5500 dims)
    raw_ds_cal = raw_cal[:, :, ::4].reshape(raw_cal.shape[0], -1)
    raw_ds_test = raw_test[:, :, ::4].reshape(raw_test.shape[0], -1)

    # Per-trial Riemannian physiological SNR (margin magnitude of true vs best rival class)
    if n_classes == 2:
        riem_snr_test = np.abs(z_riem_test)
    else:
        sorted_z = np.sort(z_riem_logits_test, axis=1)
        riem_snr_test = sorted_z[:, -1] - sorted_z[:, -2]

    # CKA physiological spaces on test
    cka_spaces_test = {
        'Phys_Riem_MuBeta': Riem_mubeta_test,
        'Phys_FBCSP': FBCSP_test,
        'Phys_Periodic_MuBeta': P_per_test[:, :, 2:5].reshape(raw_test.shape[0], -1),
        'Phys_TimeDyn_ERD': td_test['feat'],
        'Phys_Conn_wPLI': Conn_raw_test,
        'Phys_Nuisance': nuis_test['feat'],
    }

    # Progressive Reverse-Projection stages (Stage A..D)
    stage_A_cal = np.concatenate([Riem_pca16_cal, FBCSP_cal], axis=1)
    stage_A_test = np.concatenate([Riem_pca16_test, FBCSP_test], axis=1)
    stage_B_cal = np.concatenate([stage_A_cal, TimeDyn_pca8_cal], axis=1)
    stage_B_test = np.concatenate([stage_A_test, TimeDyn_pca8_test], axis=1)
    stage_C_cal = np.concatenate([stage_B_cal, Conn_pca8_cal], axis=1)
    stage_C_test = np.concatenate([stage_B_test, Conn_pca8_test], axis=1)
    stage_D_cal = np.concatenate([stage_C_cal, Nuis_pca8_cal], axis=1)
    stage_D_test = np.concatenate([stage_C_test, Nuis_pca8_test], axis=1)

    return {
        'n_classes': n_classes,
        'P_band_cal': P_band_cal,
        'P_band_test': P_band_test,
        'P_periodic_cal': P_per_cal,
        'P_periodic_test': P_per_test,
        'aperiodic_test': aperiodic_test,
        'riem_acc_pct': riem_acc_pct,
        'fbcsp_acc_pct': fbcsp_acc_pct,
        'z_riem_logits_test': z_riem_logits_test,
        'fbcsp_dec_test': fbcsp_dec_test,
        'riem_snr_test': riem_snr_test,
        'lat_erd_test': td_test['lat_mean'],
        'cal_peak_win': cal_peak_win,
        'latency_atypical_test': latency_atypical_test,
        'baseline_ct': class_balanced_mean_waveform(raw_cal, y_cal),
        'cka_spaces_test': cka_spaces_test,
        'reverse_stages': {
            'StageA_2ndOrder': (stage_A_cal, stage_A_test),
            'StageB_PlusTimeDyn': (stage_B_cal, stage_B_test),
            'StageC_PlusConn': (stage_C_cal, stage_C_test),
            'StageD_PlusNuisance': (stage_D_cal, stage_D_test),
        },
        'probe_targets_cal': {
            'MuBeta_Motor_Periodic': mubeta_targets_cal,
            'Riem_2ndOrder_PCs': Riem_mubeta_pca4_cal,
            'TimeDyn_EarlyLate_Slope': td_cal['early_late_slope'],
            'Conn_Motor_wPLI': Conn_pca2_cal,
            'Nuisance_Aperiodic_Delta': nuis_cal['targets'],
        },
        'probe_targets_test': {
            'MuBeta_Motor_Periodic': mubeta_targets_test,
            'Riem_2ndOrder_PCs': Riem_mubeta_pca4_test,
            'TimeDyn_EarlyLate_Slope': td_test['early_late_slope'],
            'Conn_Motor_wPLI': Conn_pca2_test,
            'Nuisance_Aperiodic_Delta': nuis_test['targets'],
        },
        'raw_ds_cal': raw_ds_cal,
        'raw_ds_test': raw_ds_test,
        'pos_ctrl_cal': pos_ctrl_cal,
        'pos_ctrl_test': pos_ctrl_test,
    }


# ---------------------------------------------------------------------------
# Layer 1: Zero-Parameter Haufe Forward Activation Patterns (+ Within-Class)
# ---------------------------------------------------------------------------

def _safe_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    ac = a64 - a64.mean()
    bc = b64 - b64.mean()
    denom = math.sqrt(float(np.sum(ac ** 2) * np.sum(bc ** 2)))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(ac * bc) / denom)


def _haufe_maps_for_score(
    P_band: np.ndarray,
    P_periodic: np.ndarray,
    score: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute full-test and label-conditioned within-class Haufe maps [C, F] for scalar score s."""
    n, c, f = P_band.shape
    s = np.asarray(score, dtype=np.float64)
    s_std = float(np.std(s))
    s_tilde = (s - float(np.mean(s))) / (s_std if s_std > 1e-12 else 1.0)

    # Subtract per-true-class test mean from BOTH P and s to remove ground-truth y confounding
    dP_band = np.empty_like(P_band, dtype=np.float64)
    dP_per = np.empty_like(P_periodic, dtype=np.float64)
    ds = np.empty_like(s, dtype=np.float64)
    for cls in np.unique(y_true):
        m = (y_true == cls)
        dP_band[m] = P_band[m] - P_band[m].mean(axis=0, keepdims=True)
        dP_per[m] = P_periodic[m] - P_periodic[m].mean(axis=0, keepdims=True)
        ds[m] = s[m] - s[m].mean()

    A_std = np.empty((c, f), dtype=np.float64)
    A_per_std = np.empty((c, f), dtype=np.float64)
    r_full = np.empty((c, f), dtype=np.float64)
    rho_full = np.empty((c, f), dtype=np.float64)
    r_within = np.empty((c, f), dtype=np.float64)
    r_within_per = np.empty((c, f), dtype=np.float64)

    # Centered P for covariance
    Pc = P_band - P_band.mean(axis=0, keepdims=True)
    Ppc = P_periodic - P_periodic.mean(axis=0, keepdims=True)
    A_std = np.tensordot(s_tilde, Pc, axes=([0], [0])) / max(n - 1, 1)
    A_per_std = np.tensordot(s_tilde, Ppc, axes=([0], [0])) / max(n - 1, 1)

    for ci in range(c):
        for fi in range(f):
            r_full[ci, fi] = _safe_corr_1d(P_band[:, ci, fi], s)
            r_within[ci, fi] = _safe_corr_1d(dP_band[:, ci, fi], ds)
            r_within_per[ci, fi] = _safe_corr_1d(dP_per[:, ci, fi], ds)
            sp = spearmanr(P_band[:, ci, fi], s).statistic
            rho_full[ci, fi] = 0.0 if (sp is None or not np.isfinite(sp)) else float(sp)

    return {
        'A_std': A_std,
        'A_per_std': A_per_std,
        'r_full': r_full,
        'rho_full': rho_full,
        'r_within': r_within,
        'r_within_per': r_within_per,
    }


def _cosine_2d(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64).ravel()
    b = np.asarray(B, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-15 else 0.0


def compute_haufe_analysis(
    P_band: np.ndarray,
    P_periodic: np.ndarray,
    logits: np.ndarray,
    y_true: np.ndarray,
    z_riem_logits: np.ndarray,
    lat_erd_test: np.ndarray,
    ch_names: Sequence[str] = BNCI001_CHANNELS,
    dataset: str | None = None,
) -> dict[str, object]:
    """Full Layer-1 zero-parameter Haufe analysis for 2-class or multi-class frozen logits."""
    spec = resolve_roi_spec(ch_names, dataset=dataset)
    lg = np.asarray(logits, dtype=np.float64)
    n_classes = lg.shape[1]
    hand6_idx = channel_indices(ch_names, spec['motor_core'])
    nonm6_idx = channel_indices(ch_names, spec['nonmotor_matched'])
    strip13_idx = channel_indices(ch_names, spec['motor_strip'])
    nonm9_idx = channel_indices(ch_names, spec['nonmotor_all'])

    if n_classes == 2:
        scores = [lg[:, 1] - lg[:, 0]]
        gt_scores = [np.where(y_true == 1, 1.0, -1.0)]
        riem_scores = [z_riem_logits[:, 1] - z_riem_logits[:, 0]]
    else:
        lg_c = lg - lg.mean(axis=1, keepdims=True)
        zr_c = z_riem_logits - z_riem_logits.mean(axis=1, keepdims=True)
        scores = [lg_c[:, k] for k in range(n_classes)]
        gt_scores = [np.where(y_true == k, 1.0, -1.0 / (n_classes - 1.0)) for k in range(n_classes)]
        riem_scores = [zr_c[:, k] for k in range(n_classes)]

    maps_list = [_haufe_maps_for_score(P_band, P_periodic, s, y_true) for s in scores]
    gt_maps_list = [_haufe_maps_for_score(P_band, P_periodic, gs, y_true) for gs in gt_scores]

    # Within-class correlation with Riemannian discriminant score (captures off-diagonal spatial cov!)
    r_within_riem_list = []
    for s, rs in zip(scores, riem_scores):
        ds = np.empty_like(s)
        drs = np.empty_like(rs)
        for cls in np.unique(y_true):
            m = (y_true == cls)
            ds[m] = s[m] - s[m].mean()
            drs[m] = rs[m] - rs[m].mean()
        r_within_riem_list.append(_safe_corr_1d(ds, drs))

    # Aggregate metrics across scores (single score for 2-class, macro-average across classes for 4-class)
    cos_all = float(np.mean([_cosine_2d(mp['A_std'], gmp['A_std']) for mp, gmp in zip(maps_list, gt_maps_list)]))
    cos_mubeta = float(np.mean([
        _cosine_2d(mp['A_std'][:, 2:5], gmp['A_std'][:, 2:5]) for mp, gmp in zip(maps_list, gt_maps_list)
    ]))
    cos_per_mubeta = float(np.mean([
        _cosine_2d(mp['A_per_std'][:, 2:5], gmp['A_per_std'][:, 2:5]) for mp, gmp in zip(maps_list, gt_maps_list)
    ]))

    # Energy-based ROI specificity & spectral purity on label-conditioned within-class r_within
    r2_within_stack = np.mean([mp['r_within'] ** 2 for mp in maps_list], axis=0)  # [C, 6]
    r2_within_per_stack = np.mean([mp['r_within_per'] ** 2 for mp in maps_list], axis=0)  # [C, 6]
    r2_full_stack = np.mean([mp['r_full'] ** 2 for mp in maps_list], axis=0)  # [C, 6]

    e_hand6 = float(np.mean(r2_within_stack[hand6_idx, 2:5]))
    e_nonm6 = float(np.mean(r2_within_stack[nonm6_idx, 2:5]))
    roi_hand6_frac = e_hand6 / (e_hand6 + e_nonm6 + 1e-12)

    e_strip13 = float(np.mean(r2_within_stack[strip13_idx, 2:5]))
    e_nonm9 = float(np.mean(r2_within_stack[nonm9_idx, 2:5]))
    roi_strip13_frac = e_strip13 / (e_strip13 + e_nonm9 + 1e-12)

    e_mubeta = float(np.mean(r2_within_stack[:, 2:5]))
    e_deltagamma = float(0.5 * (np.mean(r2_within_stack[:, 0]) + np.mean(r2_within_stack[:, 5])))
    spectral_purity_ratio = e_mubeta / (e_deltagamma + 1e-8)

    band_r2_within = {BAND_NAMES_6[fi]: float(np.mean(r2_within_stack[:, fi])) for fi in range(6)}
    band_r2_within_motor6 = {BAND_NAMES_6[fi]: float(np.mean(r2_within_stack[hand6_idx, fi])) for fi in range(6)}

    # Error-Trial Sign-Flip Score (on misclassified test trials ONLY)
    preds = lg.argmax(axis=1)
    err_mask = (preds != y_true)
    n_err = int(err_mask.sum())
    if n_err > 0:
        riem_preds = z_riem_logits.argmax(axis=1)
        err_align_riem = float(np.mean(riem_preds[err_mask] == preds[err_mask]) * 100.0)
        if n_classes == 2:
            # Check if C3/C4 Lat-ERD agrees in sign with model's wrong prediction vs class-centered baseline
            lat_c = lat_erd_test - np.median(lat_erd_test)
            # Determine sign convention on test GT (y=1 Right Hand => C3 ERD => P_C4 - P_C3 > 0)
            gt_dir = 1.0 if (lat_c[y_true == 1].mean() >= lat_c[y_true == 0].mean()) else -1.0
            erd_pred = ((gt_dir * lat_c) >= 0.0).astype(np.int64)
            err_align_erd = float(np.mean(erd_pred[err_mask] == preds[err_mask]) * 100.0)
        else:
            err_align_erd = float('nan')
    else:
        err_align_riem = float('nan')
        err_align_erd = float('nan')

    # Save signed map for 2-class or RMS map across classes for 4-class (for scalp topomap plotting)
    if n_classes == 2:
        plot_r_within = maps_list[0]['r_within']
        plot_A_std = maps_list[0]['A_std']
        plot_gt_A_std = gt_maps_list[0]['A_std']
        plot_gt_r_full = gt_maps_list[0]['r_full']
    else:
        plot_r_within = np.sqrt(r2_within_stack)
        plot_A_std = np.sqrt(np.mean([mp['A_std'] ** 2 for mp in maps_list], axis=0))
        plot_gt_A_std = np.sqrt(np.mean([gmp['A_std'] ** 2 for gmp in gt_maps_list], axis=0))
        plot_gt_r_full = np.sqrt(np.mean([gmp['r_full'] ** 2 for gmp in gt_maps_list], axis=0))

    return {
        'cos_vs_gt_all': cos_all,
        'cos_vs_gt_mubeta': cos_mubeta,
        'cos_vs_gt_periodic_mubeta': cos_per_mubeta,
        'r_within_riem': float(np.mean(r_within_riem_list)),
        'mean_r2_within_motor6_mubeta': e_hand6,
        'mean_r2_within_nonmotor6_mubeta': e_nonm6,
        'roi_spec_hand6_frac': float(roi_hand6_frac),
        'roi_spec_strip13_frac': float(roi_strip13_frac),
        'spectral_purity_ratio': float(spectral_purity_ratio),
        'mean_r2_within_periodic_motor6_mubeta': float(np.mean(r2_within_per_stack[hand6_idx, 2:5])),
        'mean_r2_full_motor6_mubeta': float(np.mean(r2_full_stack[hand6_idx, 2:5])),
        'error_n': n_err,
        'error_align_riem_pct': err_align_riem,
        'error_align_erd_pct': err_align_erd,
        'band_r2_within': band_r2_within,
        'band_r2_within_motor6': band_r2_within_motor6,
        'map_r_within': plot_r_within,
        'map_A_std': plot_A_std,
        'map_gt_A_std': plot_gt_A_std,
        'map_gt_r_full': plot_gt_r_full,
    }


# ---------------------------------------------------------------------------
# Layer 2: Reverse Projection ("Low-Dim Explicit Physiology -> Frozen Logits")
# ---------------------------------------------------------------------------

def _logits_to_decision(logits: np.ndarray) -> np.ndarray:
    lg = np.asarray(logits, dtype=np.float64)
    if lg.shape[1] == 2:
        return (lg[:, 1] - lg[:, 0])[:, None]
    return lg - lg.mean(axis=1, keepdims=True)


def _decision_to_pred(dec: np.ndarray, n_classes: int) -> np.ndarray:
    if n_classes == 2:
        return (dec[:, 0] >= 0.0).astype(np.int64)
    return dec.argmax(axis=1)


def _test_orthogonalize_residual(z_model: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
    """Strictly remove any remaining linear projection of z_model onto z_hat on test (per column)."""
    zm = np.asarray(z_model, dtype=np.float64)
    zh = np.asarray(z_hat, dtype=np.float64)
    res = np.empty_like(zm)
    for k in range(zm.shape[1]):
        yk = zm[:, k] - zm[:, k].mean()
        xk = zh[:, k] - zh[:, k].mean()
        denom = float(np.dot(xk, xk))
        beta = float(np.dot(xk, yk) / denom) if denom > 1e-15 else 0.0
        res[:, k] = yk - beta * xk
    return res


def run_reverse_onion_peeling(
    reverse_stages: dict[str, tuple[np.ndarray, np.ndarray]],
    logits_cal: np.ndarray,
    logits_test: np.ndarray,
    y_test: np.ndarray,
    cv_seed: int = 42,
) -> dict[str, object]:
    """Out-of-fold 5-fold Ridge from cal-fitted explicit physiological stages -> unseen test model logits.

    Physiological bases (Riemannian mean M, FBCSP filters, PCA) are fitted strictly on 30% cal;
    evaluating the Ridge mapping via 5-fold out-of-fold CV strictly on the unseen 70% test split
    avoids memorized-training-set logit overconfidence mismatch while keeping every prediction 100% OOF.
    """
    n_classes = int(logits_test.shape[1])
    z_test = _logits_to_decision(logits_test)
    model_pred = _decision_to_pred(z_test, n_classes)
    model_acc = float(np.mean(model_pred == y_test) * 100.0)

    stage_results: dict[str, dict[str, float]] = {}
    stageA_arrays: dict[str, np.ndarray] = {}

    for st_name, (_, Phi_test) in reverse_stages.items():
        z_hat_oof = fast_exact_ridge_oof_cv(
            Phi_test, z_test, n_splits=5, seed=cv_seed, stratify_y=y_test
        )
        r2_val = multi_r2_mean(z_test, z_hat_oof)
        r_corr = float(np.mean([_safe_corr_1d(z_test[:, k], z_hat_oof[:, k]) for k in range(z_test.shape[1])]))
        proj_pred = _decision_to_pred(z_hat_oof, n_classes)
        agree_pct = float(np.mean(proj_pred == model_pred) * 100.0)
        proj_acc_pct = float(np.mean(proj_pred == y_test) * 100.0)

        # Direct OOF residual
        z_res_oof = z_test - z_hat_oof
        res_cal_acc = float(np.mean(_decision_to_pred(z_res_oof, n_classes) == y_test) * 100.0)

        # Strictly test-orthogonalized residual (eliminates any remaining linear scale/shrinkage leak)
        z_res_ortho = _test_orthogonalize_residual(z_test, z_hat_oof)
        res_ortho_acc = float(np.mean(_decision_to_pred(z_res_ortho, n_classes) == y_test) * 100.0)

        stage_results[st_name] = {
            'model_acc_pct': model_acc,
            'r2_logit': float(r2_val),
            'corr_logit': r_corr,
            'agree_pct': agree_pct,
            'proj_acc_pct': proj_acc_pct,
            'res_cal_acc_pct': res_cal_acc,
            'res_ortho_acc_pct': res_ortho_acc,
        }
        if st_name == 'StageA_2ndOrder':
            stageA_arrays = {
                'z_test': z_test,
                'z_hat_test': z_hat_oof,
                'z_res_ortho': z_res_ortho,
                'proj_pred': proj_pred,
                'res_ortho_pred': _decision_to_pred(z_res_ortho, n_classes),
            }

    return {'stages': stage_results, 'stageA': stageA_arrays}


# ---------------------------------------------------------------------------
# Layer 3: Controlled Forward Linear Probing (Exact OOF Ridge on Unseen Test, NO MLP)
# ---------------------------------------------------------------------------

def run_forward_probe_suite(
    X_cal: np.ndarray,
    X_test: np.ndarray,
    targets_cal: dict[str, np.ndarray],
    targets_test: dict[str, np.ndarray],
    perm_seed: int = 12345,
) -> dict[str, float]:
    """Run exact 5-fold OOF nested-CV Ridge forward probes on unseen test activations + Null permutation.

    Using unseen test activations avoids train-set memorization collapse (where fine-tuned models
    collapse 30% calibration activations onto 2 points), while keeping every prediction 100% out-of-fold.
    """
    out: dict[str, float] = {}
    for tname, y_te in targets_test.items():
        y_hat = fast_exact_ridge_oof_cv(X_test, y_te, n_splits=5, seed=perm_seed)
        out[tname] = multi_r2_mean(y_te, y_hat)

    # Null permutation control on MuBeta_Motor_Periodic (permute trial labels identically before 5-fold OOF)
    rng = np.random.default_rng(perm_seed)
    y_null = np.asarray(targets_test['MuBeta_Motor_Periodic'], dtype=np.float64)[rng.permutation(len(X_test))]
    y_null_hat = fast_exact_ridge_oof_cv(X_test, y_null, n_splits=5, seed=perm_seed + 1)
    out['Null_Permuted'] = multi_r2_mean(y_null, y_null_hat)

    # Physiological Selectivity Index: Motor MI physiology minus Nuisance (1/f + delta + gamma)
    out['Selectivity'] = float(
        0.5 * (out['MuBeta_Motor_Periodic'] + out['Riem_2ndOrder_PCs']) - out['Nuisance_Aperiodic_Delta']
    )
    return out


# ---------------------------------------------------------------------------
# Disagreement Trial Physiology Anatomy
# ---------------------------------------------------------------------------

def analyze_disagreement_pair(
    name_a: str,
    preds_a: np.ndarray,
    stageA_a: dict[str, np.ndarray],
    name_b: str,
    preds_b: np.ndarray,
    stageA_b: dict[str, np.ndarray],
    y_test: np.ndarray,
    riem_snr_test: np.ndarray,
    latency_atypical_test: np.ndarray,
) -> dict[str, float]:
    """Stratify pairwise accuracy delta (A - B) by SNR quartiles, latency atypicality, and disagreement subsets."""
    ok_a = (preds_a == y_test)
    ok_b = (preds_b == y_test)
    n = len(y_test)

    a_only = ok_a & (~ok_b)
    b_only = (~ok_a) & ok_b
    both_ok = ok_a & ok_b
    both_err = (~ok_a) & (~ok_b)

    # SNR quartiles (Q1 = weakest 25%, Q4 = strongest 25%)
    q25, q50, q75 = np.quantile(riem_snr_test, [0.25, 0.50, 0.75])
    m_q1 = riem_snr_test <= q25
    m_q23 = (riem_snr_test > q25) & (riem_snr_test <= q75)
    m_q4 = riem_snr_test > q75

    def _acc(mask: np.ndarray, ok: np.ndarray) -> float:
        return float(np.mean(ok[mask]) * 100.0) if np.any(mask) else float('nan')

    # On A-right & B-wrong trials: how well does A's Stage-A 2nd-order projection vs orthogonal residual predict y?
    a_proj_ok = (stageA_a['proj_pred'] == y_test)
    a_res_ok = (stageA_a['res_ortho_pred'] == y_test)
    b_proj_ok = (stageA_b['proj_pred'] == y_test)
    b_res_ok = (stageA_b['res_ortho_pred'] == y_test)

    m_typ = ~latency_atypical_test
    m_atyp = latency_atypical_test

    return {
        'acc_a': float(np.mean(ok_a) * 100.0),
        'acc_b': float(np.mean(ok_b) * 100.0),
        'delta_a_minus_b': float((np.mean(ok_a) - np.mean(ok_b)) * 100.0),
        'both_right_pct': float(np.mean(both_ok) * 100.0),
        'a_only_pct': float(np.mean(a_only) * 100.0),
        'b_only_pct': float(np.mean(b_only) * 100.0),
        'both_wrong_pct': float(np.mean(both_err) * 100.0),
        'snr_q1_acc_a': _acc(m_q1, ok_a),
        'snr_q1_acc_b': _acc(m_q1, ok_b),
        'snr_q1_delta': _acc(m_q1, ok_a) - _acc(m_q1, ok_b),
        'snr_q23_delta': _acc(m_q23, ok_a) - _acc(m_q23, ok_b),
        'snr_q4_acc_a': _acc(m_q4, ok_a),
        'snr_q4_acc_b': _acc(m_q4, ok_b),
        'snr_q4_delta': _acc(m_q4, ok_a) - _acc(m_q4, ok_b),
        'lat_typical_delta': _acc(m_typ, ok_a) - _acc(m_typ, ok_b),
        'lat_atypical_delta': _acc(m_atyp, ok_a) - _acc(m_atyp, ok_b),
        'a_only_mean_snr': float(np.mean(riem_snr_test[a_only])) if np.any(a_only) else float('nan'),
        'b_only_mean_snr': float(np.mean(riem_snr_test[b_only])) if np.any(b_only) else float('nan'),
        'a_only_a_proj2nd_acc': _acc(a_only, a_proj_ok),
        'a_only_a_resortho_acc': _acc(a_only, a_res_ok),
        'b_only_b_proj2nd_acc': _acc(b_only, b_proj_ok),
        'b_only_b_resortho_acc': _acc(b_only, b_res_ok),
        'n_test': int(n),
    }
