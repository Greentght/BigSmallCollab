"""Numerical controls for the checkpoint suite; no fitting on outer test data."""
from __future__ import annotations

import os
THREAD_KEYS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS')
for _key in THREAD_KEYS:
    os.environ[_key] = '1'

import numpy as np
from scipy.special import logsumexp
from scipy.signal import butter, sosfiltfilt
from scipy.stats import t


def configure_torch():
    """Legacy imports repeat the setter; make only set(1) idempotent locally."""
    import torch
    torch.set_num_threads(1)
    original = torch.set_num_interop_threads
    if not getattr(original, '_wcc_single_thread', False):
        def one_thread(n):
            if n != 1:
                raise ValueError('Exactly one inter-op thread required')
            if torch.get_num_interop_threads() != 1:
                original(1)
        one_thread._wcc_single_thread = True
        torch.set_num_interop_threads = one_thread
    torch.set_num_interop_threads(1)
    return torch


def scores(z, y, bins=10):
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y)
    if z.ndim != 2 or len(y) != len(z) or not len(y) or z.shape[1] < 2:
        raise ValueError('Expected nonempty [trial,class] logits and aligned labels')
    if not np.isfinite(z).all() or y.dtype.kind not in 'iu' or np.any((y < 0) | (y >= z.shape[1])):
        raise ValueError('Nonfinite logits or invalid labels')
    logp = z - logsumexp(z, axis=1, keepdims=True)
    p = np.exp(logp)
    confidence, correct = p.max(1), p.argmax(1) == y
    b = np.minimum((confidence * bins).astype(int), bins-1)
    ece = sum(np.mean(b == i) * abs(np.mean(correct[b == i]) - np.mean(confidence[b == i]))
              for i in range(bins) if np.any(b == i))
    sorted_z = np.sort(z, axis=1)
    return dict(accuracy=float(correct.mean()*100), ece=float(ece),
                nll=float(-logp[np.arange(len(y)), y].mean()),
                brier=float(np.square(p - np.eye(z.shape[1])[y]).sum(1).mean()),
                logit_l2=float(np.linalg.norm(z, axis=1).mean()),
                margin=float((sorted_z[:, -1]-sorted_z[:, -2]).mean()),
                entropy=float(-(p*logp).sum(1).mean()), n=len(y))


def rescue_quadrants(main, aux, y):
    m, a = main.argmax(1) == y, aux.argmax(1) == y
    rows = []
    for name, mask in [('both_correct', m&a), ('main_only', m&~a),
                       ('aux_only', ~m&a), ('both_wrong', ~m&~a)]:
        row = dict(quadrant=name, count=int(mask.sum()))
        for label, z in [('main', main), ('aux', aux)]:
            s = scores(z[mask], y[mask]) if mask.any() else dict(margin=None, entropy=None)
            row.update({label+'_'+k:s[k] for k in ('margin', 'entropy')})
        row['aux_minus_main_margin'] = row['aux_margin']-row['main_margin'] if mask.any() else None
        rows.append(row)
    return rows


def calibration_scale(main, aux):
    """Global calibration logit standard deviations, ddof=0; no test argument."""
    sigma = float(np.std(aux, dtype=np.float64))
    if sigma <= 1e-12:
        raise ValueError('Degenerate calibration auxiliary logit scale')
    return float(np.std(main, dtype=np.float64)/sigma)


def temporal_geometry(features):
    f = np.asarray(features, dtype=np.float64)
    if f.ndim != 3 or f.shape[-1] < 2:
        raise ValueError('Expected [B,D,T>=2] temporal features')
    denominator = np.linalg.norm(f, axis=1).mean(-1)
    valid = denominator > 1e-12
    ratios = np.linalg.norm(f.mean(-1), axis=1)[valid]/denominator[valid]
    centered = f-f.mean(-1, keepdims=True)
    aa, bb = centered[..., :-1], centered[..., 1:]
    norms = np.sqrt(np.square(aa).sum(-1)*np.square(bb).sum(-1))
    good = norms > 1e-12
    corr = (aa*bb).sum(-1)[good]/norms[good]
    return dict(cancellation_ratio=float(ratios.mean()) if len(ratios) else None,
                cancellation_valid_trials=int(valid.sum()), negative_fraction=float((f<0).mean()),
                lag1_autocorrelation=float(corr.mean()) if len(corr) else None,
                temporal_std=float(f.std(-1).mean()), channel_std=float(f.std(1).mean()))


def weight_energy(w):
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError('Weights must be [K,D,T]')
    dc = np.broadcast_to(w.mean(-1, keepdims=True), w.shape)
    total = float(np.square(w).sum())
    return dict(dc_energy=float(np.square(dc).sum()), ac_energy=float(np.square(w-dc).sum()),
                total_energy=total, dc_fraction=float(np.square(dc).sum()/total) if total else None,
                ac_fraction=float(np.square(w-dc).sum()/total) if total else None)


def linear_cka(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError('CKA requires aligned trial matrices')
    # Trial Gram avoids forming a teacher feature-dimensional covariance matrix.
    x, y = x-x.mean(0), y-y.mean(0)
    k, l = x@x.T, y@y.T
    denom = np.linalg.norm(k)*np.linalg.norm(l)
    return float(np.sum(k*l)/denom) if denom > 1e-12 else None


def integrated_gradients(forward, x, baseline, targets, steps=20):
    """Trapezoidal path quadrature: 20 intervals, 21 evaluations, fixed targets."""
    torch = configure_torch()
    if steps < 1:
        raise ValueError('Positive IG integration steps required')
    baseline = torch.broadcast_to(baseline, x.shape).detach()
    delta = x.detach()-baseline
    grad_sum = torch.zeros_like(x)
    for i in range(steps+1):
        point = (baseline+delta*(i/steps)).detach().requires_grad_(True)
        z = forward(point)
        selected = z.gather(1, targets[:, None]).sum()
        gradient = torch.autograd.grad(selected, point)[0]
        grad_sum += gradient*(.5 if i in (0, steps) else 1.)
    attr = delta*grad_sum/steps
    with torch.no_grad():
        difference = (forward(x)-forward(baseline)).gather(1, targets[:, None]).flatten()
    residual = attr.flatten(1).sum(1)-difference
    return attr.detach(), residual.detach()


def phase_scramble(x, fs, band, seed):
    """Independent channel/trial phases; exact rFFT magnitudes, NOT histogram."""
    x = np.asarray(x, dtype=np.float64)
    z = np.fft.rfft(x, axis=-1)
    freq = np.fft.rfftfreq(x.shape[-1], 1/fs)
    mask = (freq >= band[0]) & (freq < band[1]) & (freq > 0)
    if x.shape[-1] % 2 == 0:
        mask[-1] = False
    phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=z[..., mask].shape)
    z[..., mask] = np.abs(z[..., mask])*np.exp(1j*phase)
    return np.fft.irfft(z, n=x.shape[-1], axis=-1)


def bandstop(x, fs, band):
    return sosfiltfilt(butter(4, band, btype='bandstop', fs=fs, output='sos'), x, axis=-1)


def curve_auc(k, accuracy, channels=22):
    k, accuracy = np.asarray(k, dtype=float), np.asarray(accuracy, dtype=float)
    if k.ndim != 1 or k.shape != accuracy.shape or len(k)<2 or k[0]!=0 or np.any(np.diff(k)<=0):
        raise ValueError('AUC requires ordered mask counts beginning at zero')
    # Domain normalized to [0,20/22], then to its observed width; accuracy 0..100.
    return float(np.trapz(accuracy, k/channels)/((k[-1]-k[0])/channels))


def verify_predictions(uids, labels, predictions, ref_uids, ref_labels, reference):
    if len(set(map(str, uids))) != len(uids):
        raise ValueError('Parity mismatch: duplicate trial UID')
    if not np.array_equal(np.asarray(uids).astype(str), np.asarray(ref_uids).astype(str)):
        raise ValueError('Parity mismatch: ordered trial UIDs')
    if not np.array_equal(labels, ref_labels):
        raise ValueError('Parity mismatch: ordered labels')
    if np.shape(predictions) != np.shape(reference):
        raise ValueError('Parity mismatch: prediction shape')
    count = int(np.count_nonzero(np.asarray(predictions) != reference))
    if count:
        raise ValueError(f'Parity mismatch: {count} differing test argmax predictions')
    return 0


def subject_summary(values):
    """Complete 9x3 array; optional metrics cannot masquerade as full cohort."""
    v = np.asarray(values, dtype=float)
    if v.shape != (9, 3) or not np.isfinite(v).all():
        raise ValueError('Complete, finite nine subjects x three seeds required')
    subjects = v.mean(1)
    mean = float(v.mean(0).mean())
    half = float(t.ppf(.975, 8)*subjects.std(ddof=1)/3)
    return dict(mean=mean, ci95_low=mean-half, ci95_high=mean+half, df=8,
                n_subjects=9, seeds=[666,667,668], subject_means=subjects.tolist())
