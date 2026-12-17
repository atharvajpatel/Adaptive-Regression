"""L1 paths on a standardized basis. The mock HAL and the relaxed compact SL use them."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path


def lambda_max(Z, y):
    return float(np.abs(Z.T @ (y - y.mean())).max() / len(y))


def squared_path(Z, y, lambdas):
    """Lasso path with an unpenalized intercept. Return (coefs (p, L), b0 (L,))."""
    yb, zb = y.mean(), Z.mean(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, coefs, _ = lasso_path(Z - zb, y - yb, alphas=lambdas, max_iter=5000)
    return coefs, yb - zb @ coefs


def logistic_path(Z, y, lambdas, tol=1e-7, max_newton=50):
    """L1 logistic path by proximal Newton (IRLS + weighted lasso), with warm starts.

    Objective: mean log-loss + lambda * ||b||_1. The intercept has no penalty.
    Each Newton step solves a weighted lasso with sklearn coordinate descent.
    A backtracking line search on the true objective keeps each step a descent step.
    Return (coefs (p, L), b0 (L,)).
    """
    from sklearn.linear_model import Lasso
    n, p = Z.shape
    coefs = np.zeros((p, len(lambdas)))
    b0s = np.zeros(len(lambdas))
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b, b0 = np.zeros(p), float(np.log(ybar / (1 - ybar)))

    def obj(bb, bb0, lam):
        eta = bb0 + Z @ bb
        return float(np.mean(np.logaddexp(0, eta) - y * eta) + lam * np.abs(bb).sum())

    las = Lasso(warm_start=True, max_iter=20000, tol=1e-10, selection="cyclic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i, lam in enumerate(lambdas):
            f_old = obj(b, b0, lam)
            for _ in range(max_newton):
                eta = b0 + Z @ b
                pr = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
                w = np.maximum(pr * (1 - pr), 1e-6)
                zt = eta + (y - pr) / w
                las.set_params(alpha=lam * n / w.sum())
                las.coef_ = b.copy()
                las.fit(Z, zt, sample_weight=w)
                bn, b0n = las.coef_.copy(), float(las.intercept_)
                step, f_new = 1.0, obj(bn, b0n, lam)
                while f_new > f_old + 1e-12 and step > 1e-4:      # Backtrack on the true objective.
                    step *= 0.5
                    f_new = obj(b + step * (bn - b), b0 + step * (b0n - b0), lam)
                if f_new > f_old + 1e-12:
                    break
                db = max(np.abs(step * (bn - b)).max(initial=0.0), abs(step * (b0n - b0)))
                b, b0 = b + step * (bn - b), b0 + step * (b0n - b0)
                done = (f_old - f_new) <= tol * max(1.0, abs(f_new)) and db < 1e-6
                f_old = f_new
                if done:
                    break
            coefs[:, i], b0s[i] = b, b0
    return coefs, b0s
