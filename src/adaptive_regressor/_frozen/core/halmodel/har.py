"""Highly Adaptive Ridge (HAR): ridge regression on the full row-knot HAL basis, by the kernel trick.

Basis (same as the exhaustive HAL of rowknot.py): one column per knot row i and nonempty subset S,
    h_{i,S}(x) = gamma^{|S|/2} prod_{j in S} f(x_j - r_ij),  f = indicator (s=0), hinge (s=1), squared hinge (s=2).
gamma >= 0 weights each interaction order (gamma^|S|). gamma = 1 is plain HAR.
The inner product of two rows' basis vectors has a closed form:
    K(x, x') = sum_i [ prod_j (1 + gamma f(x_j - r_ij) f(x'_j - r_ij)) - 1 ].
So ridge on the full basis (all orders, knots = rows) is kernel ridge with K. No column is enumerated.

Fit: one eigendecomposition K = U diag(e) U^T gives every lambda and the exact leave-one-out (LOO) residuals:
    yhat = U diag(e / (e + lam)) U^T y,  H_ii = sum_k U_ik^2 e_k / (e_k + lam),  r_loo = (y - yhat) / (1 - H_ii).
We pick (gamma, lambda) by LOO on the training rows only (RMSE, or 1 - AUC for binary targets).
Binary targets use squared loss on 0/1 labels (AUC needs only the ranking).
Optional: max_knots < n uses a random subset of rows as knots (a sieve; noted in notes_).
"""
import time

import numba as nb
import numpy as np
from numba import prange
from sklearn.metrics import roc_auc_score

from .preprocess import Preprocessor


@nb.njit(parallel=True, cache=True)
def _kernel(A, B, R, s, gamma, sym):
    na, d = A.shape
    nb_ = B.shape[0]
    r = R.shape[0]
    K = np.zeros((na, nb_))
    pw = np.empty(d + 1)
    for c in range(d + 1):
        pw[c] = (1.0 + gamma) ** c - 1.0
    for a in prange(na):
        b0 = a if sym else 0
        for b in range(b0, nb_):
            acc = 0.0
            if s == 0:
                for i in range(r):
                    c = 0
                    for j in range(d):
                        if A[a, j] >= R[i, j] and B[b, j] >= R[i, j]:
                            c += 1
                    acc += pw[c]
            else:
                for i in range(r):
                    p = 1.0
                    for j in range(d):
                        ta = A[a, j] - R[i, j]
                        tb = B[b, j] - R[i, j]
                        if ta > 0.0 and tb > 0.0:
                            if s == 1:
                                p *= 1.0 + gamma * ta * tb
                            else:
                                p *= 1.0 + gamma * ta * ta * tb * tb
                    acc += p - 1.0
            K[a, b] = acc
            if sym:
                K[b, a] = acc
    return K


def har_kernel(A, B, R, s, gamma):
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    return _kernel(A, B, R, int(s), float(gamma), A is B)


class HARRegressor:
    """HAR with LOO choice of (gamma, lambda). Same preprocessing as HALRegressor."""

    _binary = False

    def __init__(self, smoothness=0, gammas=(0.03, 0.1, 0.3, 1.0), n_lambda=60, max_knots=None, seed=0,
                 n_threads=4, cat_cols=None, max_onehot=20, high_card="target"):
        self.smoothness = smoothness
        self.gammas = gammas
        self.n_lambda = n_lambda
        self.max_knots = max_knots
        self.seed = seed
        self.n_threads = n_threads
        self.cat_cols = cat_cols
        self.max_onehot = max_onehot
        self.high_card = high_card

    def _input(self, Z):
        return Z.astype(np.float64) if self.smoothness == 0 else self.prep_.scale(Z)

    def _score(self, y, p):
        if self._binary:
            return 1.0 - roc_auc_score(y, p)
        return float(np.sqrt(np.mean((y - p) ** 2)))

    def _fit(self, X, y):
        t0 = time.perf_counter()
        nb.set_num_threads(max(1, min(int(self.n_threads), nb.config.NUMBA_NUM_THREADS)))
        self.prep_ = Preprocessor(cat_cols=self.cat_cols, max_onehot=self.max_onehot, high_card=self.high_card,
                                  seed=self.seed)
        Z = self.prep_.fit_transform(X, y)
        Xb = self._input(Z)
        n = Xb.shape[0]
        self.notes_ = []
        if self.max_knots and n > self.max_knots:
            rng = np.random.default_rng(self.seed)
            self.R_ = Xb[np.sort(rng.choice(n, self.max_knots, replace=False))]
            self.notes_.append(f"sieve: {self.max_knots} of {n} rows as knots")
        else:
            self.R_ = Xb
        self.Xtr_ = Xb
        self.ybar_ = float(y.mean())
        yc = y - self.ybar_
        best = None
        self.cv_table_ = []
        for g in self.gammas:
            K = har_kernel(Xb, Xb, self.R_, self.smoothness, g)
            e, U = np.linalg.eigh(K)
            e = np.maximum(e, 0.0)
            Uy = U.T @ yc
            U2 = U * U
            top = float(e.max())
            lams = top * np.logspace(-9, 0, self.n_lambda)
            for lam in lams:
                sh = e / (e + lam)
                yhat = U @ (sh * Uy)
                hii = U2 @ sh
                loo = yc - (yc - yhat) / np.maximum(1.0 - hii, 1e-12)
                sc = self._score(y, loo + self.ybar_)
                self.cv_table_.append((g, float(lam), sc))
                if best is None or sc < best[0]:
                    best = (sc, g, lam, U, e, Uy)
        sc, g, lam, U, e, Uy = best
        self.gamma_, self.lambda_, self.cv_score_ = g, float(lam), float(sc)
        self.alpha_ = U @ (Uy / (e + lam))
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def fit(self, X, y):
        return self._fit(X, np.asarray(y, dtype=np.float64).ravel())

    def decision_function(self, X):
        Xb = self._input(self.prep_.transform(X))
        return self.ybar_ + har_kernel(Xb, self.Xtr_, self.R_, self.smoothness, self.gamma_) @ self.alpha_

    def predict(self, X):
        return self.decision_function(X)

    def components(self, X, max_order=2):
        """Functional ANOVA parts for |S| <= max_order: f_S(x) = sum_t alpha_t sum_i gamma^|S| prod_{j in S} f f'."""
        import itertools
        Xb = self._input(self.prep_.transform(X))
        s, g = self.smoothness, self.gamma_
        R, T = self.R_, self.Xtr_

        def fac(A, j):          # (nA, r) factor values f(x_j - r_ij)
            t = A[:, j][:, None] - R[:, j][None, :]
            return (t >= 0).astype(float) if s == 0 else np.maximum(t, 0.0) ** s
        Fx = {j: fac(Xb, j) for j in range(Xb.shape[1])}
        Ft = {j: fac(T, j) for j in range(T.shape[1])}
        out = {}
        for q in range(1, max_order + 1):
            for S in itertools.combinations(range(Xb.shape[1]), q):
                px = np.prod([Fx[j] for j in S], axis=0)          # (nX, r)
                pt = np.prod([Ft[j] for j in S], axis=0)          # (nT, r)
                out[S] = (g ** q) * px @ (pt.T @ self.alpha_)
        return out


class HARClassifier(HARRegressor):
    """Binary HAR: squared loss on 0/1 labels; LOO picks (gamma, lambda) by 1 - AUC."""

    _binary = True

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("HARClassifier supports binary targets only")
        return self._fit(X, (y == self.classes_[1]).astype(np.float64))

    def predict_proba(self, X):
        p = np.clip(self.decision_function(X), 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
