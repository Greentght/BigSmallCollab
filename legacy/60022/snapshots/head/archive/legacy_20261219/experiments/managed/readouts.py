"""Readout calibration. Fold construction uses calibration trials only."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from collab.managed_gate import gate_apply, gate_fit
from experiments.bidir.wcc_linear_scale_eval import fit_scale, fuse

from .config import require


def fit_fixed(main, aux, y, grid):
    from scipy.special import log_softmax

    stats = fit_scale(main, aux)

    def objective(a):
        scores = fuse(main, aux, stats, a)
        loss = -log_softmax(scores, axis=1)[np.arange(len(y)), y]
        return np.mean([loss[y == i].mean() for i in np.unique(y)])

    return dict(stats, alpha=min(grid, key=objective))


def calibrate(t, heads):
    y = t.y.cpu().numpy()
    folds = t.p["folds"]
    require(np.bincount(y).min() >= folds, "too few calibration examples for OOF")
    main = np.zeros((len(y), t.classes))
    aux = np.zeros_like(main)
    t.trace["inner_folds"] = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=t.seed).split(main, y):
        inner = t.inner(tr, va)
        _, (main[va], aux[va]), _ = heads(inner)
        t.trace["inner_folds"].append(
            dict(train=tr.tolist(), holdout=va.tolist(), trace=inner.trace)
        )
    if t.plan["fusion"]["mode"] == "dynamic":
        return gate_fit(main, aux, y)
    return fit_fixed(main, aux, y, t.p["alpha_grid"])


def evaluate(t, heads):
    mode = t.plan["fusion"]["mode"] if t.method == "wcc" else "scaled_equal"
    fit = calibrate(t, heads) if mode in ("fixed", "dynamic") else {}
    cal, (main, aux), teacher_pred = heads(t)
    results = {t.names[0]: teacher_pred, "main": main, "aux": aux}
    if mode == "raw_equal":
        fused = (main + aux) * 0.5
    elif mode == "dynamic":
        fused, alpha = gate_apply(main, aux, fit)
        t.trace["trial_alpha"] = alpha.tolist()
    elif mode == "fixed":
        fused = fuse(main, aux, fit, fit["alpha"])
    else:
        fit = fit_scale(*cal)
        fused = fuse(main, aux, fit)
        if t.method == "wcc_linear_post":
            a = t.p["original_alpha"]
            results["original_raw"] = (1 - a) * main + a * aux
            results["original_scaled"] = fuse(main, aux, fit, a)
    t.trace["fusion"] = dict(mode=mode, **fit)
    return dict(results, fused=fused)
