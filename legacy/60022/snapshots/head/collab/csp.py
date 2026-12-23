"""Calibration-only spatial filters and auxiliary head utilities."""

import math

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from torch import nn
from torch.nn import functional as F

BANDS = ((8, 13), (13, 30))


def filtered(x, sfreq):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 22 or not np.isfinite(x).all():
        raise ValueError("Expected finite trials,22,time")
    return [
        sosfiltfilt(butter(4, band, fs=sfreq, btype="bandpass", output="sos"), x, axis=-1)
        for band in BANDS
    ]


def csp_targets(train, test, y):
    out = []
    filters = []
    for a, b in zip(train, test):
        ac = a - a.mean(axis=-1, keepdims=True)
        cov = ac @ ac.transpose(0, 2, 1)
        tr = np.trace(cov, axis1=1, axis2=2)
        if np.any(tr <= 0):
            raise ValueError("Zero trial variance")
        cov = cov / tr[:, None, None]
        c = [cov[y == k].mean(axis=0) for k in (0, 1)]
        c = [0.9 * v + 0.1 * np.trace(v) / 22 * np.eye(22) for v in c]
        vals, vec = eigh(c[0], c[0] + c[1])
        w = vec[:, [0, 1, -2, -1]].T
        # Canonical sign makes stored filters reproducible up to eigenvalue degeneracy.
        signs = np.sign(w[np.arange(4), np.argmax(abs(w), axis=1)])
        w = w * signs[:, None]

        def target(v):
            var = np.var(w @ v, axis=-1)
            if np.any(var <= 0):
                raise ValueError("Zero projected variance")
            return np.log(var)

        out.append((target(a), target(b)))
        filters.append(w)
    return (
        np.concatenate([v[0] for v in out], axis=1),
        np.concatenate([v[1] for v in out], axis=1),
        np.stack(filters),
    )


def fit_csp(train_x, train_y, sfreq=250):
    y = np.asarray(train_y).reshape(-1)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("CSP requires two training classes")
    bands = filtered(train_x, sfreq)
    z, _, filters = csp_targets(bands, bands, y)
    mean = z.mean(0)
    sd = z.std(0)
    if np.any(sd < 1e-12):
        raise ValueError("Constant CSP target")
    return dict(filters=filters, mean=mean, sd=sd, sfreq=float(sfreq))


def transform_csp(state, x):
    bands = filtered(x, state["sfreq"])
    z = np.concatenate(
        [np.log(np.var(w @ a, axis=-1)) for w, a in zip(state["filters"], bands)], axis=1
    )
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite CSP")
    return (z - state["mean"]) / state["sd"]


def make_csp_head(feature_dim, seed, device):
    # CPU initialization is isolated from the native model's random streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        head = nn.Linear(int(feature_dim), 8)
    return head.to(device)


def _quality(logits, csp, target, labels):
    logits = logits.detach()
    csp = csp.detach()
    cls = F.cross_entropy(logits, labels, reduction="none")
    bands = (csp - target.detach()).square().reshape(-1, 2, 4).mean(-1)
    baseline = torch.stack(
        (
            torch.full_like(cls, math.log(2.0)),
            *target.detach().square().reshape(-1, 2, 4).mean(-1).unbind(1),
        ),
        dim=1,
    )
    return torch.cat((cls[:, None], bands), dim=1), baseline
