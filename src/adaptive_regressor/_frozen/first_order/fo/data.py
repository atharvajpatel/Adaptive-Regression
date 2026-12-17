"""Data sets, scaling and folds for FAST-HAL-1.

Friedman-style smooth signal. A second data set has ties: each covariate is rounded to 20 levels.
"""
import numpy as np

SIGMA = 1.0


def friedman_f(X):
    """Friedman #1 signal on the first 5 covariates. Missing covariates are left out."""
    d = X.shape[1]
    f = 10.0 * np.sin(np.pi * X[:, 0] * X[:, 1]) if d >= 2 else 10.0 * np.sin(np.pi * X[:, 0])
    if d >= 3:
        f = f + 20.0 * (X[:, 2] - 0.5) ** 2
    if d >= 4:
        f = f + 10.0 * X[:, 3]
    if d >= 5:
        f = f + 5.0 * X[:, 4]
    return f


def make_data(n, d, seed=0, ties=False, n_test=2000):
    """Return (X, y, Xte, fte). X is uniform on [0, 1]^d. ties=True rounds X to 20 levels."""
    rng = np.random.default_rng(seed)
    X = rng.random((n + n_test, d))
    if ties:
        X = np.floor(X * 20.0) / 19.0
        X = np.minimum(X, 1.0)
    f = friedman_f(X)
    y = f + SIGMA * rng.standard_normal(n + n_test)
    return X[:n], y[:n], X[n:], f[n:]


class Scaler:
    """Min-max scaling to [0, 1] with the full training data. Test values are clipped to [0, 1]."""

    def __init__(self, X):
        self.lo = X.min(0)
        rng = X.max(0) - self.lo
        self.sc = np.where(rng > 0, rng, 1.0)

    def __call__(self, X):
        return np.clip((X - self.lo) / self.sc, 0.0, 1.0)


def make_folds(n, K=5, seed=0):
    """Balanced folds 1..K: a random permutation dealt round-robin. Shared with the baseline."""
    perm = np.random.default_rng(seed).permutation(n)
    fold = np.empty(n, dtype=np.int64)
    fold[perm] = np.arange(n) % K + 1
    return fold
