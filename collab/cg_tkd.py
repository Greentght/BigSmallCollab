"""CSP out-of-fold supervision and the CG-TKD window objective."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def _bands(x):
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] < 3 or x.shape[2] < 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite [trials, channels, time] input")
    return [sosfiltfilt(butter(4, b, fs=250, btype="bandpass", output="sos"), x, axis=-1)
            for b in ((8, 13), (13, 30))]


def _filters(bands, y):
    from scipy.linalg import eigh

    c = bands[0].shape[1]
    classes = np.unique(y)
    n = min(2, c // 2)
    out = []
    for a in bands:
        ac = a - a.mean(-1, keepdims=True)
        cov = ac @ ac.transpose(0, 2, 1)
        tr = np.trace(cov, axis1=1, axis2=2)
        if np.any(tr <= 0):
            raise ValueError("Zero trial variance")
        cov = cov / tr[:, None, None]
        for cls in ([classes[0]] if len(classes) == 2 else classes):
            mats = [cov[y == cls].mean(0), cov[y != cls].mean(0)]
            mats = [.9 * v + .1 * np.trace(v) / c * np.eye(c) for v in mats]
            _, v = eigh(mats[0], mats[0] + mats[1])
            out.append(v[:, list(range(n)) + list(range(c-n, c))].T)
    return out


def _features(bands, filters):
    per = len(filters) // len(bands)
    result = []
    for bi, a in enumerate(bands):
        bounds = np.linspace(0, a.shape[-1], 5, dtype=int)
        if np.any(np.diff(bounds) <= 0):
            raise ValueError("Empty time window")
        for w in filters[bi*per:(bi+1)*per]:
            z = w @ a
            result.append(np.stack([np.log(np.maximum(np.var(z[..., lo:hi], axis=-1), 1e-15))
                                    for lo, hi in zip(bounds[:-1], bounds[1:])], axis=1))
    return np.concatenate(result, axis=2)


def crossfit_csp(x_cal, y_cal, seed):
    """Fit filters, scaling and LDA on source training rows only. Return OOF p(true)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    classes, counts = np.unique(y, return_counts=True)
    if len(x_cal) != len(y) or not np.array_equal(classes, np.arange(len(classes))) or len(classes) < 2 or counts.min() < 3:
        raise ValueError("Invalid calibration labels for three-fold CSP")
    bands = _bands(x_cal)
    p = np.zeros((len(y), 4))
    folds = np.full(len(y), -1, dtype=np.int64)
    info = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for fi, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
        if np.intersect1d(tr, te).size or len(np.unique(y[tr])) != len(classes):
            raise ValueError("Invalid CSP fold")
        filters = _filters([a[tr] for a in bands], y[tr])
        ft = _features([a[tr] for a in bands], filters)
        fv = _features([a[te] for a in bands], filters)
        scaler = StandardScaler().fit(ft.reshape(-1, ft.shape[-1]))
        xt = scaler.transform(ft.reshape(-1, ft.shape[-1]))
        xv = scaler.transform(fv.reshape(-1, fv.shape[-1]))
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(len(classes), 1/len(classes)))
        lda.fit(xt, np.repeat(y[tr], 4))
        prob = lda.predict_proba(xv).reshape(len(te), 4, len(classes))
        p[te] = prob[np.arange(len(te))[:, None], np.arange(4)[None, :], y[te, None]]
        folds[te] = fi
        info.append(dict(fold=fi, train_n=len(tr), held_n=len(te),
                         held_class_counts=np.bincount(y[te], minlength=len(classes)).tolist(),
                         features=ft.shape[-1]))
    if (folds < 0).any() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid CSP scores")
    return p, folds, info


def _allocate(g, a, r, strength):
    c = g * (1 + a)
    gs = g.sum(1, keepdim=True)
    cs = c.sum(1, keepdim=True)
    c = torch.where(cs > 0, c / cs.clamp_min(1e-30) * gs, torch.zeros_like(c))
    h = g * (1 + strength * r) * a
    hs = h.sum(1, keepdim=True)
    cm = (c * a).sum(1, keepdim=True)
    correct = torch.where(hs > 0, h / hs.clamp_min(1e-30) * cm, torch.zeros_like(h))
    return correct + c * (1-a), c, gs


def loss(teacher_maps, student_maps, labels, probabilities, *, temperature, strength):
    """Preserve P's correct/incorrect mass and redistribute only correct windows."""
    s = F.adaptive_avg_pool1d(student_maps, 4)
    t = F.adaptive_avg_pool1d(teacher_maps.detach(), 4)
    if t.shape != s.shape or probabilities.shape != (len(s), 4) or s.shape[1] < 2:
        raise ValueError("Invalid WCC-P shapes")
    p1 = F.softmax(t, 1)
    ent = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
    g = (1 - ent / math.log(s.shape[1])).clamp(0, 1)
    a = (t.argmax(1) == labels[:, None]).to(g.dtype)
    chance = 1 / s.shape[1]
    r = ((probabilities.detach() - chance).clamp_min(0) / (1-chance)).clamp(0, 1)
    w, c, gs = _allocate(g, a, r, strength)
    te = (w.sum(1, keepdim=True) - gs).abs().max()
    ce = ((w*a).sum(1) - (c*a).sum(1)).abs().max()
    ie = ((w*(1-a)).sum(1) - (c*(1-a)).sum(1)).abs().max()
    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid WCC-P weights")
    if max(float(te), float(ce), float(ie)) > 1e-6:
        wd, cd, gd = _allocate(g.double(), a.double(), r.double(), strength)
        ad = a.double()
        error = max(float((wd.sum(1, keepdim=True)-gd).abs().max()),
                    float(((wd*ad).sum(1)-(cd*ad).sum(1)).abs().max()),
                    float(((wd*(1-ad)).sum(1)-(cd*(1-ad)).sum(1)).abs().max()))
        if (not torch.isfinite(wd).all() or (wd < 0).any() or error > 1e-12
                or float((w.double()-wd).abs().max()) > 4e-6 or max(float(te), float(ce), float(ie)) > 4e-6):
            raise ValueError("WCC-P precision guard failed")
    bins = F.kl_div(F.log_softmax(s / temperature, 1), F.softmax(t / temperature, 1),
                    reduction="none").sum(1) * temperature**2
    return (w * bins).sum() / (g.sum() + 1e-8)
