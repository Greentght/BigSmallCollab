"""Class-balanced OOF gate, isolated from the historical MLP queue and its manifests."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def check(condition, message):
    if not condition:
        raise ValueError(message)


EPS = 1e-12


def features(main, aux):
    def calc(z):
        z = np.asarray(z, dtype=np.float64)
        order = np.sort(z, axis=1)
        lp = z - logsumexp(z, axis=1, keepdims=True)
        p = np.exp(lp)
        return order[:, -1] - order[:, -2], -np.sum(p * lp, axis=1) / np.log(z.shape[1]), p

    m, h, p = calc(main)
    a, j, q = calc(aux)
    mix = (p + q) * 0.5
    js = 0.5 * np.sum(
        p * (np.log(np.maximum(p, EPS)) - np.log(np.maximum(mix, EPS)))
        + q * (np.log(np.maximum(q, EPS)) - np.log(np.maximum(mix, EPS))),
        axis=1,
    )
    return np.column_stack((m, a, h, j, js))


def gate_fit(main, aux, y):
    main = np.asarray(main, dtype=np.float64)
    aux = np.asarray(aux, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    sm = float(main.std())
    sa = float(aux.std())
    check(sm > EPS and sa > EPS, "degenerate OOF scale")
    scale = sm / sa
    aux = aux * scale
    raw = features(main, aux)
    mu = raw.mean(0)
    sd = raw.std(0)
    sd = np.where(sd > EPS, sd, 1.0)
    X = np.column_stack((np.ones(len(y)), (raw - mu) / sd))
    counts = np.bincount(y, minlength=main.shape[1])
    check(np.all(counts > 0), "missing OOF class")
    weights = 1.0 / (len(counts) * counts[y])
    delta = aux - main

    def objective(theta):
        a = expit(X @ theta)
        logits = main + a[:, None] * delta
        lp = logits - logsumexp(logits, axis=1, keepdims=True)
        prob = np.exp(lp)
        loss = -np.dot(weights, lp[np.arange(len(y)), y]) + 0.005 * np.dot(theta[1:], theta[1:])
        d = (np.sum(prob * delta, axis=1) - delta[np.arange(len(y)), y]) * a * (1 - a) * weights
        grad = X.T @ d
        grad[1:] += 0.01 * theta[1:]
        return float(loss), grad

    fit = minimize(
        objective, np.zeros(6), jac=True, method="L-BFGS-B", bounds=[(-8, 8)] + [(None, None)] * 5
    )
    check(fit.success and np.isfinite(fit.x).all(), "gate optimization failed: " + str(fit.message))
    return dict(
        scale=scale,
        main_std=sm,
        aux_std=sa,
        feature_mean=mu.tolist(),
        feature_std=sd.tolist(),
        theta=fit.x.tolist(),
        objective=float(fit.fun),
        iterations=int(fit.nit),
    )


def gate_apply(main, aux, fit):
    main = np.asarray(main, dtype=np.float64)
    aux = np.asarray(aux, dtype=np.float64) * fit["scale"]
    x = (features(main, aux) - fit["feature_mean"]) / fit["feature_std"]
    theta = np.asarray(fit["theta"])
    a = expit(theta[0] + x @ theta[1:])
    return (1 - a[:, None]) * main + a[:, None] * aux, a
