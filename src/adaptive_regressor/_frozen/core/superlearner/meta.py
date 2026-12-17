"""Meta-learners for the HAL Super Learner.

All weights are convex: w >= 0 and sum(w) = 1.
- nnls:   regression. Minimize mean squared error of Z @ w.
- prob:   binary. Minimize log-loss of p = Z @ w (Z holds probabilities).
- logit:  binary. Z holds member LOGITS here. Minimize log-loss of p = sigmoid(Z @ w).
          This keeps the SL a sum of rules on the logit scale.
We minimize log-loss, not AUC. Log-loss is smooth and proper. AUC only ranks,
so an AUC fit is flat almost everywhere and can overfit the weights.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def _logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def risk(kind, y, Z, w):
    """Return the training risk of weights w for one meta kind."""
    if kind == "nnls":
        return float(np.mean((y - Z @ w) ** 2))
    if kind == "prob":
        return _logloss(y, Z @ w)
    if kind == "logit":
        return _logloss(y, expit(Z @ w))
    raise ValueError(kind)


def _obj_grad(kind, y, Z):
    n = len(y)
    if kind == "nnls":
        def f(w):
            r = Z @ w - y
            return r @ r / n, 2 * Z.T @ r / n
    elif kind == "prob":
        def f(w):
            p = np.clip(Z @ w, EPS, 1 - EPS)
            val = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            g = -Z.T @ (y / p - (1 - y) / (1 - p)) / n
            return val, g
    elif kind == "logit":
        L = Z

        def f(w):
            p = np.clip(expit(L @ w), EPS, 1 - EPS)
            val = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            return val, L.T @ (p - y) / n
    else:
        raise ValueError(kind)
    return f


def fit_convex(kind, Z, y, tol=1e-10):
    """Fit convex weights. Return w (sum 1, w >= 0).

    The problem is convex for all three kinds. SLSQP solves it from several
    starts. The result is never worse than the best single member (a vertex).
    """
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    M = Z.shape[1]
    f = _obj_grad(kind, y, Z)
    vertex_risk = np.array([risk(kind, y, Z, np.eye(M)[j]) for j in range(M)])
    best_v = np.eye(M)[int(np.argmin(vertex_risk))]
    starts = [np.full(M, 1.0 / M), 0.5 * best_v + 0.5 / M]
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}]
    best_w, best_r = best_v, float(vertex_risk.min())
    for w0 in starts:
        res = minimize(lambda w: f(w), w0, jac=True, method="SLSQP", bounds=[(0, 1)] * M,
                       constraints=cons, options={"maxiter": 1000, "ftol": 1e-14})
        w = np.clip(res.x, 0, None)
        w[w < 1e-8] = 0.0
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        r = risk(kind, y, Z, w)
        if r < best_r - tol:
            best_w, best_r = w, r
    return best_w


def combine(kind, Z, w):
    """Apply weights to member predictions. Return the SL prediction (probability for binary)."""
    if kind in ("nnls", "prob"):
        return Z @ w
    if kind == "logit":
        return expit(Z @ w)
    raise ValueError(kind)
