"""HAR2: Highly Adaptive Ridge with per-feature input transforms, per-feature basis types, ARD weights,
and sums of kernels. The fit uses only the training rows given to fit().

Kernel. One component c has a per-feature basis type ft_cj (0 indicator, 1 hinge, 2 squared hinge) and a
per-feature weight g_cj >= 0 (ARD). The knots are the training rows r_i:
    K_c(x, x') = sum_i [ prod_j (1 + g_cj f_cj(x_j - r_ij) f_cj(x'_j - r_ij)) - 1 ].
The model kernel is K = sum_c a_c K_c (a_0 = 1). Each K_c is the Gram matrix of the row-knot HAL basis
{prod_{j in S} f(x_j - r_ij)} over all knots i and all nonempty subsets S, with the weight a_c prod_{j in S} g_cj.
So the fit is ridge regression on an additive functional-ANOVA basis, and components() gives each part f_S.
With one component, one basis type and g_j = gamma for all j, K is halmodel.har.har_kernel.

Inputs. The Preprocessor of halmodel gives Z (original units). A per-feature transform maps Z to u:
    "minmax": (z - lo) / (hi - lo);  "rank": the training empirical CDF (mid-ranks), on [0, 1];
    "log": log(z - lo + delta), then minmax (only for features with a positive skew).
Hinge features see u clipped to [0, 1]. Indicator features see u without a clip (a monotone map does not
change an indicator basis, so the transform has no effect on them).

Fit stages (all on the training rows):
 1. Option search (optional): coordinate search over a per-feature list of (ft, transform) options.
    Each candidate is scored by the exact LOO error, minimized over a short gamma grid and the lambda grid.
 2. Scalar grid: one gamma for all features, exact LOO over (gamma, lambda) from one eigh per gamma.
 3. ARD (optional): minimize the exact LOO squared error over (log g_cj, log a_c, log lambda) with L-BFGS-B.
    The gradient is closed form: dL/dA = -(M u) c^T + M diag(v) M (M = A^-1, c = M y, u, v below), and a
    kernel pass contracts it with dK/dlog g. ARD may run on a random subset of the training rows.
 4. Final: with the chosen weights (times a few global scales), one eigh on all training rows gives the
    exact LOO over a lambda grid. The LOO choice uses RMSE (regression) or 1 - AUC (binary).
Binary targets use squared loss on 0/1 labels, as in halmodel.har.
"""
import itertools
import time

import numba as nb
import numpy as np
import torch
from numba import prange
from scipy.optimize import minimize
from scipy.stats import skew
from sklearn.metrics import roc_auc_score

from .preprocess import Preprocessor

FT_NAME = {0: "indicator", 1: "hinge", 2: "squared hinge"}
WIDE_GAMMAS = tuple(10.0 ** np.arange(-2.0, 3.01, 0.5))


# ----------------------------------------------------------------------------------------------- CPU kernels
@nb.njit(cache=True)
def _f(t, ft):
    if ft == 0:
        return 1.0 if t >= 0.0 else 0.0
    if t <= 0.0:
        return 0.0
    return t if ft == 1 else t * t


@nb.njit(parallel=True, cache=True)
def _ard_k_cpu(A, B, R, W, gam, ft, sym):
    na, d = A.shape
    nb_ = B.shape[0]
    r = R.shape[0]
    K = np.zeros((na, nb_))
    for a in prange(na):
        b0 = a if sym else 0
        for b in range(b0, nb_):
            acc = 0.0
            for i in range(r):
                p = 1.0
                for j in range(d):
                    p *= 1.0 + gam[j] * _f(A[a, j] - R[i, j], ft[j]) * _f(B[b, j] - R[i, j], ft[j])
                acc += W[i] * (p - 1.0)
            K[a, b] = acc
            if sym:
                K[b, a] = acc
    return K


@nb.njit(parallel=True, cache=True)
def _ard_g_cpu(A, R, W, gam, ft, G):
    n, d = A.shape
    r = R.shape[0]
    part = np.zeros((n, d))
    for a in prange(n):
        z = np.empty(d)
        for b in range(n):
            gab = G[a, b]
            if gab == 0.0:
                continue
            for i in range(r):
                p = 1.0
                for j in range(d):
                    z[j] = gam[j] * _f(A[a, j] - R[i, j], ft[j]) * _f(A[b, j] - R[i, j], ft[j])
                    p *= 1.0 + z[j]
                for j in range(d):
                    part[a, j] += gab * W[i] * p * z[j] / (1.0 + z[j])
    return part.sum(axis=0)


RBF = 3   # basis code of the RBF-ARD component: K = exp(-sum_j g_j (u_j - u'_j)^2) (no knots, not a HAL basis)


def _rbf(A, B, gam, backend):
    dev = torch.device("cuda") if backend == "gpu" else torch.device("cpu")
    sg = torch.as_tensor(np.sqrt(gam), device=dev)
    At = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float64), device=dev) * sg
    Bt = At if A is B else torch.as_tensor(np.ascontiguousarray(B, dtype=np.float64), device=dev) * sg
    D2 = (At * At).sum(1)[:, None] + (Bt * Bt).sum(1)[None, :] - 2.0 * At @ Bt.T
    return torch.exp(-torch.clamp(D2, min=0.0))


ANOVA_RBF = 4   # K = prod_j (1 + g_j exp(-h_j (u_j - u'_j)^2)) - 1; parameters [h (d), g (d)]


def _anova_parts(A, B, gam, backend):
    """Per-feature factors z_j = g_j exp(-h_j (a_j - b_j)^2), shape (d, na, nb)."""
    dev = torch.device("cuda") if backend == "gpu" else torch.device("cpu")
    d = A.shape[1]
    h = torch.as_tensor(gam[:d], device=dev)
    g = torch.as_tensor(gam[d:], device=dev)
    At = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float64), device=dev)
    Bt = At if A is B else torch.as_tensor(np.ascontiguousarray(B, dtype=np.float64), device=dev)
    D2 = (At.T[:, :, None] - Bt.T[:, None, :]) ** 2
    return g[:, None, None] * torch.exp(-h[:, None, None] * D2), D2


def _anova_iter(A, B, gam, backend):
    """Yield (j, z_j) with z_j = g_j exp(-h_j (a_j - b_j)^2) (na x nb), one feature at a time (O(n^2) memory)."""
    dev = torch.device("cuda") if backend == "gpu" else torch.device("cpu")
    d = A.shape[1]
    At = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float64), device=dev)
    Bt = At if A is B else torch.as_tensor(np.ascontiguousarray(B, dtype=np.float64), device=dev)
    for j in range(d):
        D2 = (At[:, j][:, None] - Bt[:, j][None, :]) ** 2
        yield j, gam[d + j] * torch.exp(-gam[j] * D2)


def n_params(ft, d):
    return 2 * d if int(np.asarray(ft).ravel()[0]) == ANOVA_RBF else d


def ard_kernel(A, B, R, ft, gam, w=None, backend="cpu"):
    """K (na x nb) of one ARD component as a float64 torch tensor (on the GPU for backend="gpu")."""
    d = np.asarray(A).shape[1]
    if int(np.asarray(ft).ravel()[0]) == ANOVA_RBF:
        P = None
        for j, z in _anova_iter(A, B, np.asarray(gam, dtype=np.float64), backend):
            P = 1.0 + z if P is None else P.mul_(1.0 + z)
        return P - 1.0
    gam = np.ascontiguousarray(np.broadcast_to(np.asarray(gam, dtype=np.float64), (d,)))
    ft = np.ascontiguousarray(np.broadcast_to(np.asarray(ft, dtype=np.int64), (d,)))
    if ft[0] == RBF:
        return _rbf(A, B, gam, backend)
    if backend == "gpu":
        if w is None and np.all(ft == 0) and np.all(gam == gam[0]) and (A is B) == (R is A):
            # Fast path: one gamma, indicator basis. halgpu.har_gpu counts shared dominations with bit masks
            # (exact integer counts), so the values equal the general kernel.
            from halgpu.har_gpu import har_kernel_gpu
            return har_kernel_gpu(A, B, R, 0, float(gam[0]), out="torch", row_chunk=None if A is B else 4096)
        from halgpu.har2_gpu import ard_kernel_gpu
        return ard_kernel_gpu(A, B, R, ft.astype(np.int32), gam, w, out="torch")
    sym = A is B
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = A if sym else np.ascontiguousarray(B, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    W = np.ones(R.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    return torch.from_numpy(_ard_k_cpu(A, B, R, W, gam, ft, sym))


def ard_grad(A, R, ft, gam, G, w=None, backend="cpu"):
    """sum_ab G_ab dK_ab/dlog g_j for the training rows A (knots R = A, G symmetric). numpy (d,)."""
    d = A.shape[1]
    if int(np.asarray(ft).ravel()[0]) == ANOVA_RBF:
        # dK/dlog g_j = P z_j / (1 + z_j); dK/dlog h_j = -P z_j h_j D2_j / (1 + z_j), P = prod (1 + z).
        gam = np.asarray(gam, dtype=np.float64)
        P = ard_kernel(A, A, A, ft, gam, backend=backend) + 1.0
        Gt = torch.as_tensor(G, device=P.device) if not isinstance(G, torch.Tensor) else G.to(P.device)
        GP = Gt * P
        del P
        dg, dh = np.zeros(d), np.zeros(d)
        At = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float64), device=GP.device)
        for j, z in _anova_iter(A, A, gam, backend):
            Q = GP * z / (1.0 + z)
            dg[j] = float(Q.sum())
            D2 = (At[:, j][:, None] - At[:, j][None, :]) ** 2
            dh[j] = -gam[j] * float((Q * D2).sum())
            del Q, D2, z
        return np.concatenate([dh, dg])
    gam = np.ascontiguousarray(np.broadcast_to(np.asarray(gam, dtype=np.float64), (d,)))
    ft = np.ascontiguousarray(np.broadcast_to(np.asarray(ft, dtype=np.int64), (d,)))
    if ft[0] == RBF:
        # dK_ab/dlog g_j = -g_j (u_aj - u_bj)^2 K_ab. With H = G o K:
        # sum_ab H_ab (u_aj - u_bj)^2 = 2 sum_a u_aj^2 (H 1)_a - 2 u_j^T H u_j.
        K = _rbf(A, A, gam, backend)
        Gt = torch.as_tensor(G, device=K.device) if not isinstance(G, torch.Tensor) else G.to(K.device)
        H = Gt * K
        At = torch.as_tensor(np.ascontiguousarray(A, dtype=np.float64), device=K.device)
        s2 = 2.0 * ((At * At) * H.sum(1)[:, None]).sum(0) - 2.0 * ((H @ At) * At).sum(0)
        return -gam * s2.cpu().numpy()
    if backend == "gpu":
        from halgpu.har2_gpu import ard_grad_gpu
        return ard_grad_gpu(A, R, ft.astype(np.int32), gam, G, w)
    Gn = G.detach().cpu().numpy() if isinstance(G, torch.Tensor) else np.asarray(G)
    W = np.ones(R.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    return _ard_g_cpu(np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(R, dtype=np.float64), W,
                      gam, ft, np.ascontiguousarray(Gn, dtype=np.float64))


# ------------------------------------------------------------------------------------------- input transforms
class FeatureTransform:
    """Per-feature monotone maps fitted on the training rows only. kinds[j] in {"minmax", "rank", "log"}."""

    def fit(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        self.lo_ = Z.min(0)
        self.hi_ = Z.max(0)
        self.sc_ = np.where(self.hi_ > self.lo_, self.hi_ - self.lo_, 1.0)
        self.n_unique_ = np.array([np.unique(Z[:, j]).size for j in range(Z.shape[1])])
        self.skew_ = np.nan_to_num(skew(Z, axis=0), nan=0.0)
        self.rank_ = []
        self.log_ = []
        for j in range(Z.shape[1]):
            v, cnt = np.unique(Z[:, j], return_counts=True)
            mid = (np.cumsum(cnt) - cnt / 2.0) / cnt.sum()
            mid = (mid - mid[0]) / (mid[-1] - mid[0]) if v.size > 1 else np.zeros(1)
            self.rank_.append((v, mid))
            t = Z[:, j] - self.lo_[j]
            pos = t[t > 0]
            delta = float(np.quantile(pos, 0.05)) if pos.size else 1.0
            if self.lo_[j] > 0:
                delta = float(self.lo_[j])           # log(z) itself for a positive feature
            lz = np.log(t + delta)
            self.log_.append((delta, lz.min(), max(lz.max() - lz.min(), 1e-12)))
        return self

    def options(self, j):
        """The transforms that make sense for feature j."""
        if self.n_unique_[j] < 3:
            return ["minmax"]
        out = ["minmax", "rank"]
        if self.skew_[j] > 0.5:
            out.append("log")
        return out

    def apply(self, Z, kinds):
        Z = np.asarray(Z, dtype=np.float64)
        U = np.empty_like(Z)
        for j, k in enumerate(kinds):
            z = Z[:, j]
            if k == "minmax":
                U[:, j] = (z - self.lo_[j]) / self.sc_[j]
            elif k == "rank":
                v, mid = self.rank_[j]
                U[:, j] = np.interp(z, v, mid) if v.size > 1 else 0.0
            elif k == "log":
                delta, l0, ls = self.log_[j]
                t = np.maximum(z - self.lo_[j] + delta, delta * 1e-3)
                U[:, j] = (np.log(t) - l0) / ls
            else:
                raise ValueError(k)
        return U


def kernel_input(U, ft):
    """Hinge features see u clipped to [0, 1]; indicator features see u as is."""
    X = U.copy()
    h = np.asarray(ft) > 0
    X[:, h] = np.clip(X[:, h], 0.0, 1.0)
    return np.ascontiguousarray(X)


# ---------------------------------------------------------------------------------------------- LOO helpers
def loo_inverse(A, yc):
    """Exact LOO from A = K + lam I: c = A^-1 y, r_i = c_i / (A^-1)_ii. Returns (r, M, c, D)."""
    n = A.shape[0]
    jit = 0.0
    for _ in range(6):
        L, info = torch.linalg.cholesky_ex(A + jit * torch.eye(n, dtype=A.dtype, device=A.device))
        if int(info) == 0:
            break
        jit = max(jit * 10.0, 1e-12 * float(torch.diagonal(A).mean()))
    M = torch.cholesky_inverse(L)
    c = M @ yc
    D = torch.diagonal(M)
    return c / D, M, c, D


def loo_mse_grad_A(M, c, D):
    """dL/dA (symmetric) for L = mean((c_i / D_i)^2)."""
    n = c.shape[0]
    u = 2.0 * c / (n * D * D)
    v = 2.0 * c * c / (n * D ** 3)
    G = -torch.outer(M @ u, c) + (M * v[None, :]) @ M
    return 0.5 * (G + G.T)


def fold_ids(n, k, seed):
    """Random fold labels 0..k-1 of n rows (balanced)."""
    return np.random.default_rng(seed + 1009).permutation(n) % k


def kfold_resid(M, c, folds):
    """Exact K-fold residuals of kernel ridge: r_B = (M_BB)^-1 c_B, with M = (K + lam I)^-1, c = M y."""
    r = torch.empty_like(c)
    for b in np.unique(folds):
        idx = torch.as_tensor(np.flatnonzero(folds == b), device=c.device)
        r[idx] = torch.linalg.solve(M[idx][:, idx], c[idx])
    return r


def kfold_oof_eig(U, e, Uy, yc, folds, lams, chunk_elems=2.5e7):
    """K-fold OOF predictions (n x L) for all lambdas from one eigh. Only the fold blocks of M are formed:
    M_BB = U_B diag(1 / (e + lam)) U_B^T, c = U diag(1 / (e + lam)) U^T y, r_B = M_BB^-1 c_B."""
    n, L = U.shape[0], lams.shape[0]
    W = 1.0 / (e[None, :] + lams[:, None])                    # L x n
    C = U @ (W * Uy[None, :]).T                               # n x L
    R = torch.empty_like(C)
    for b in np.unique(folds):
        idx = torch.as_tensor(np.flatnonzero(folds == b), device=U.device)
        UB = U[idx]                                           # m x n
        m = UB.shape[0]
        step = max(1, int(chunk_elems // (m * n)))
        for l0 in range(0, L, step):
            l1 = min(L, l0 + step)
            MBB = torch.einsum("mk,lk,pk->lmp", UB, W[l0:l1], UB)
            R[idx, l0:l1] = torch.linalg.solve(MBB, C[idx, l0:l1].T.unsqueeze(-1)).squeeze(-1).T
    return yc[:, None] - R


# ---------------------------------------------------------------------------------------------- estimator
class HAR2Regressor:
    """HAR with option search, scalar or ARD weights, and kernel sums.

    components: list of component specs. Each spec is a dict:
        ft: int or "search" (basis type for all features, or chosen per feature from `ft_options`),
        transform: "minmax" | "rank" | "log" | "search".
    Example: [{"ft": 1, "transform": "search"}] or [{"ft": 0, "transform": "minmax"}, {"ft": 1, ...}].
    The option search runs on the first component only; the others copy its transforms.
    gamma_mode: "grid" (one gamma, LOO grid) or "ard" (per-feature g_cj and weights a_c by LOO gradient).
    search_rows / ard_rows: the option search and ARD use at most this many random training rows.
    final_scales: global multipliers on the ARD weights, tried in the final full-data LOO.
    """

    _binary = False

    def __init__(self, components=({"ft": 1, "transform": "minmax"},), gamma_mode="grid", gammas=WIDE_GAMMAS,
                 ft_options=(0, 1), n_lambda=80, search_rows=2500, ard_rows=2500, ard_iters=60,
                 g_bounds=(1e-4, 1e3), final_scales=(0.5, 1.0, 2.0), linear=False, lam_floor=1e-14,
                 cv="loo", cv_folds=5, n_lambda_cv=40, search_full_grid=None,
                 backend="gpu", seed=0, n_threads=2,
                 cat_cols=None, max_onehot=20, high_card="target", verbose=False):
        self.components = components
        self.gamma_mode = gamma_mode
        self.gammas = gammas
        self.ft_options = ft_options
        self.n_lambda = n_lambda
        self.search_rows = search_rows
        self.ard_rows = ard_rows
        self.ard_iters = ard_iters
        self.g_bounds = g_bounds
        self.final_scales = final_scales
        self.linear = linear
        self.cv = cv
        self.cv_folds = cv_folds
        self.n_lambda_cv = n_lambda_cv
        self.search_full_grid = search_full_grid
        self.lam_floor = lam_floor
        self.backend = backend
        self.seed = seed
        self.n_threads = n_threads
        self.cat_cols = cat_cols
        self.max_onehot = max_onehot
        self.high_card = high_card
        self.verbose = verbose

    # ---------------------------------------------------------------- helpers
    def _dev(self):
        return torch.device("cuda") if self.backend == "gpu" else torch.device("cpu")

    def _score(self, y, p):
        if self._binary:
            return 1.0 - roc_auc_score(y, p)
        return float(np.sqrt(np.mean((y - p) ** 2)))

    def _log(self, msg):
        if self.verbose:
            print(f"  [har2 {time.perf_counter() - self._t0:7.1f}s] {msg}", flush=True)

    def _kmat(self, comps, U_list, rows=None, other=None):
        """sum_c a_c K_c on (rows x rows), or (other x train) when other is given."""
        K = None
        for c, (ft, g, a) in enumerate(comps):
            Xc = U_list[c] if rows is None else U_list[c][rows]
            if other is None:
                Kc = ard_kernel(Xc, Xc, Xc, ft, g, backend=self.backend)
            else:
                Kc = ard_kernel(other[c], Xc, Xc, ft, g, backend=self.backend)
            K = a * Kc if K is None else K + a * Kc
        if self.linear and getattr(self, "a_lin_", 0.0) > 0.0:
            La = self.Ltr_ if rows is None else self.Ltr_[rows]
            Lo = La if other is None else other[-1]
            K = K + self.a_lin_ * self._lin(Lo, La, K.device)
        return K

    @staticmethod
    def _lin(La, Lb, dev):
        return torch.as_tensor(La, device=dev) @ torch.as_tensor(Lb, device=dev).T

    def _eig_loo(self, K, y, yc_t, lam_extra=()):
        """Exact LOO over the lambda grid from one eigh. Returns (score, lam, U, e, Uy, loo_pred, curve)."""
        t = time.perf_counter()
        e, U = torch.linalg.eigh(K)
        self.times_["eig"] += time.perf_counter() - t
        t = time.perf_counter()
        e = torch.clamp(e, min=0.0)
        Uy = U.T @ yc_t
        top = float(e.max())
        nl = self.n_lambda if self.cv == "loo" else self.n_lambda_cv
        self._nl = nl
        lams = np.concatenate([top * np.logspace(np.log10(self.lam_floor), 0, nl),
                               np.asarray(lam_extra, dtype=float)])
        lt = torch.as_tensor(lams, device=K.device, dtype=K.dtype)
        if self.cv == "loo":
            SH = e[None, :] / (e[None, :] + lt[:, None])
            YH = U @ (SH * Uy[None, :]).T
            HII = (U * U) @ SH.T
            LOO = (yc_t[:, None] - (yc_t[:, None] - YH) / torch.clamp(1.0 - HII, min=1e-12)).cpu().numpy()
        else:
            LOO = kfold_oof_eig(U, e, Uy, yc_t, fold_ids(K.shape[0], self.cv_folds, self.seed), lt).cpu().numpy()
        best = None
        curve = []
        for li, lam in enumerate(lams):
            sc = self._score(y, LOO[:, li] + self.ybar_)
            curve.append((float(lam), sc))
            if best is None or sc < best[0]:
                best = (sc, float(lam), li)
        self.times_["loo"] += time.perf_counter() - t
        sc, lam, li = best
        return sc, lam, U, e, Uy, LOO[:, li] + self.ybar_, curve

    def _grid(self, comps_fn, U_list, y, rows, gammas):
        """Best (score, gamma, lam) over a scalar gamma grid. comps_fn(gamma) -> component list."""
        yr = y[rows] if rows is not None else y
        yc = torch.as_tensor(yr - self.ybar_, device=self._dev())
        best = None
        for g in gammas:
            t = time.perf_counter()
            K = self._kmat(comps_fn(g), U_list, rows)
            self.times_["kernel"] += time.perf_counter() - t
            sc, lam, *_ = self._eig_loo(K, yr, yc)
            self.n_evals_ += 1
            if best is None or sc < best[0]:
                best = (sc, float(g), lam)
            del K
        return best

    def _subset(self, n, m):
        if m is None or n <= m:
            return None
        rng = np.random.default_rng(self.seed + 17)
        return np.sort(rng.choice(n, m, replace=False))

    # ---------------------------------------------------------------- fit
    def _fit(self, X, y):
        self._t0 = time.perf_counter()
        nb.set_num_threads(max(1, min(int(self.n_threads), nb.config.NUMBA_NUM_THREADS)))
        torch.set_num_threads(max(1, int(self.n_threads)))
        self.times_ = dict(search=0.0, grid=0.0, ard=0.0, final=0.0, kernel=0.0, eig=0.0, loo=0.0)
        self.n_evals_ = 0
        self.notes_ = []
        self.prep_ = Preprocessor(cat_cols=self.cat_cols, max_onehot=self.max_onehot, high_card=self.high_card,
                                  seed=self.seed)
        Z = self.prep_.fit_transform(X, y)
        n, d = Z.shape
        self.tf_ = FeatureTransform().fit(Z)
        self.ybar_ = float(y.mean())
        specs = [dict(s) for s in self.components]
        C = len(specs)

        # Per-feature options of component 0.
        opts = []
        for j in range(d):
            fts = list(self.ft_options) if specs[0]["ft"] == "search" else [int(specs[0]["ft"])]
            tfs = self.tf_.options(j) if specs[0]["transform"] == "search" else [specs[0]["transform"]]
            o = []
            for f in fts:
                for t in (tfs if f > 0 else ["minmax"]):
                    o.append((f, t))
            opts.append(o)
        choice = [o[0] for o in opts]

        def build_U(ch_list):
            """Kernel inputs per component. Component c > 0 uses its own ft and the transforms of component 0."""
            kinds = [t for (_, t) in ch_list]
            U = self.tf_.apply(Z, kinds)
            out, fts = [], []
            for c, sp in enumerate(specs):
                ft = np.array([f for (f, _) in ch_list]) if c == 0 else np.full(d, int(sp["ft"]))
                if c > 0 and sp.get("transform", "minmax") != "search":
                    U2 = self.tf_.apply(Z, [sp["transform"]] * d) if sp["transform"] != "same" else U
                else:
                    U2 = U
                out.append(kernel_input(U2, ft))
                fts.append(ft)
            return out, fts

        def gvec(ft, g):
            if n_params(ft, d) == 2 * d:
                return np.concatenate([np.full(d, 10.0), np.full(d, g)])
            return np.full(d, g)

        def comps_scalar(fts):
            return lambda g: [(fts[c], gvec(fts[c], g), 1.0) for c in range(C)]

        # Stage 1: option search on component 0 (scalar gamma, short grid around the current best).
        ts = time.perf_counter()
        rows_s = self._subset(n, self.search_rows)
        U_list, fts = build_U(choice)
        if any(len(o) > 1 for o in opts):
            best = self._grid(comps_scalar(fts), U_list, y, rows_s, self.gammas)
            self._log(f"search start: LOO {best[0]:.5f} gamma {best[1]:g}")
            gl = np.log10(np.asarray(self.gammas))
            for j in range(d):
                if len(opts[j]) == 1:
                    continue
                for o in opts[j]:
                    if o == choice[j]:
                        continue
                    trial = list(choice)
                    trial[j] = o
                    Ut, ftt = build_U(trial)
                    nr = n if rows_s is None else len(rows_s)
                    full = (nr <= 1200) if self.search_full_grid is None else bool(self.search_full_grid)
                    near = [g for g, l in zip(self.gammas, gl) if full or abs(l - np.log10(best[1])) <= 0.51]
                    res = self._grid(comps_scalar(ftt), Ut, y, rows_s, near)
                    if res[0] < best[0] - 1e-12:
                        best, choice = res, trial
                        self._log(f"  feature {j} -> {o}: LOO {res[0]:.5f} gamma {res[1]:g}")
            U_list, fts = build_U(choice)
        self.choice_ = choice
        self.times_["search"] = time.perf_counter() - ts
        self.a_lin_ = 0.0
        if self.linear:
            # Linear part: K_lin = a_lin L L^T, L = centered clipped inputs. A large a_lin leaves the slopes
            # almost unpenalized (penalty lam / a_lin). The start value is 1e3 x the kernel scale.
            Lr = np.clip(self.tf_.apply(Z, [t for (_, t) in choice]), 0.0, 1.0)
            self.lin_mu_ = Lr.mean(0)
            self.Ltr_ = np.ascontiguousarray(Lr - self.lin_mu_)
            Kd = self._kmat([(fts[0], np.full(d, 1.0), 1.0)], U_list, self._subset(n, 500))
            self.a_lin_ = 1e3 * float(torch.diagonal(Kd).mean()) / max(float(np.mean(np.sum(self.Ltr_ ** 2, 1))), 1e-12)
            del Kd

        # Stage 2: scalar grid on all rows (grid mode) or on the ARD rows (ARD init).
        tg = time.perf_counter()
        rows_a = self._subset(n, self.ard_rows) if self.gamma_mode == "ard" else None
        sc, g0, lam0 = self._grid(comps_scalar(fts), U_list, y, rows_a, self.gammas)
        self.grid_gamma_, self.grid_loo_ = g0, sc
        self.gamma_at_edge_ = bool(g0 in (self.gammas[0], self.gammas[-1]))
        self._log(f"grid: LOO {sc:.5f} gamma {g0:g} lam {lam0:.3g}")
        self.times_["grid"] = time.perf_counter() - tg
        comps = [(fts[c], gvec(fts[c], g0), 1.0) for c in range(C)]

        # Stage 3: ARD by the LOO gradient.
        if self.gamma_mode == "ard":
            ta = time.perf_counter()
            comps = self._ard(comps, U_list, y, rows_a, lam0)
            self.times_["ard"] = time.perf_counter() - ta
        elif C > 1:
            self.notes_.append("kernel sum in grid mode: equal weights a_c = 1")

        # Stage 4: final LOO on all rows with global scales on the weights.
        tf = time.perf_counter()
        yc_t = torch.as_tensor(y - self.ybar_, device=self._dev())
        scales = self.final_scales if self.gamma_mode == "ard" else (1.0,)
        best = None
        for s in scales:
            cs = [(ft, (np.concatenate([g[:d], g[d:] * s]) if len(g) == 2 * d else g * s), a)
                  for (ft, g, a) in comps]
            t = time.perf_counter()
            K = self._kmat(cs, U_list)
            self.times_["kernel"] += time.perf_counter() - t
            res = self._eig_loo(K, y, yc_t)
            del K
            if best is None or res[0] < best[0][0]:
                best = (res, cs, s)
            else:
                del res
        (sc, lam, U, e, Uy, loo, curve), cs, s = best
        self.comps_ = cs
        self.final_scale_ = s
        self.lambda_, self.cv_score_ = lam, float(sc)
        self.cv_curve_ = curve
        self.loo_pred_ = loo
        self.alpha_ = (U @ (Uy / (e + lam))).cpu().numpy()
        self.Utr_ = U_list
        self.lambda_at_edge_ = bool(lam <= curve[0][0] * 1.0001 or lam >= curve[self._nl - 1][0] * 0.9999)
        self.times_["final"] = time.perf_counter() - tf
        del U, e, Uy, best
        if self.backend == "gpu":
            torch.cuda.empty_cache()
        self.fit_seconds_ = time.perf_counter() - self._t0
        self._log(f"final: LOO {sc:.5f} scale {s} lam {lam:.3g} ({self.fit_seconds_:.1f}s)")
        return self

    def _ard(self, comps, U_list, y, rows, lam0):
        """L-BFGS-B on theta = [log g_c (d each), log a_c (c >= 1), log lam] for the LOO MSE."""
        C = len(comps)
        d = U_list[0].shape[1]
        Ur = [U if rows is None else np.ascontiguousarray(U[rows]) for U in U_list]
        yr = y if rows is None else y[rows]
        dev = self._dev()
        yc = torch.as_tensor(yr - yr.mean(), device=dev)
        var = float(np.var(yr)) + 1e-300
        lo, hi = np.log(self.g_bounds[0]), np.log(self.g_bounds[1])
        lin = self.linear and self.a_lin_ > 0
        Llin = None
        if lin:
            Lr_ = self.Ltr_ if rows is None else self.Ltr_[rows]
            Llin = self._lin(Lr_, Lr_, dev)
        nl = 1 if lin else 0
        la0 = np.log(self.a_lin_) if lin else 0.0
        a0 = np.zeros(C - 1)
        if C > 1:
            sub = np.arange(min(len(yr), 300))
            dg = [float(torch.diagonal(ard_kernel(Ur[c][sub], Ur[c][sub], Ur[c][sub], comps[c][0], comps[c][1],
                                                  backend=self.backend)).mean()) for c in range(C)]
            a0 = np.log(np.maximum(dg[0], 1e-12) / np.maximum(np.array(dg[1:]), 1e-12))
        npc = [len(comps[c][1]) for c in range(C)]
        off = np.concatenate([[0], np.cumsum(npc)])
        NG = int(off[-1])
        th0 = np.concatenate([np.log(np.clip(comps[c][1], *self.g_bounds)) for c in range(C)]
                             + [a0, [la0] * nl, [np.log(lam0)]])
        bounds = ([(lo, hi)] * NG + [(v - 15.0, v + 15.0) for v in a0]
                  + [(la0 - 25, la0 + 10)] * nl
                  + [(np.log(lam0) - 25, np.log(lam0) + 15)])
        hist = []
        folds_a = fold_ids(len(yr), self.cv_folds, self.seed)

        def f(th):
            gs = [np.exp(th[off[c]:off[c + 1]]) for c in range(C)]
            amps = np.concatenate([[1.0], np.exp(th[NG:NG + C - 1])])
            lam = float(np.exp(th[-1]))
            t = time.perf_counter()
            Ks = [ard_kernel(Ur[c], Ur[c], Ur[c], comps[c][0], gs[c], backend=self.backend) for c in range(C)]
            A = sum(a * K for a, K in zip(amps, Ks))
            if lin:
                al = float(np.exp(th[-2]))
                A = A + al * Llin
            A = A + lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
            self.times_["kernel"] += time.perf_counter() - t
            if self.cv == "loo":
                r, M, cc, D = loo_inverse(A, yc)
                L = float(torch.mean(r * r)) / var
                G = loo_mse_grad_A(M, cc, D) / var
            else:
                Al = A.detach().clone().requires_grad_(True)
                Lc, info = torch.linalg.cholesky_ex(Al)
                if int(info) != 0:
                    Lc = torch.linalg.cholesky(Al + 1e-10 * torch.diagonal(Al).mean().detach()
                                               * torch.eye(Al.shape[0], dtype=Al.dtype, device=Al.device))
                M = torch.cholesky_inverse(Lc)
                rr = kfold_resid(M, M @ yc, folds_a)
                loss = torch.mean(rr * rr) / var
                loss.backward()
                L = float(loss)
                G = 0.5 * (Al.grad + Al.grad.T)
                del Al, Lc, M, rr, loss
            gr = np.zeros_like(th)
            t = time.perf_counter()
            for c in range(C):
                gr[off[c]:off[c + 1]] = amps[c] * ard_grad(Ur[c], Ur[c], comps[c][0], gs[c], G,
                                                            backend=self.backend)
                if c >= 1:
                    gr[NG + c - 1] = amps[c] * float(torch.sum(G * Ks[c]))
            self.times_["kernel"] += time.perf_counter() - t
            if lin:
                gr[-2] = al * float(torch.sum(G * Llin))
            gr[-1] = lam * float(torch.trace(G))
            hist.append(L)
            self.n_evals_ += 1
            return np.log(L), gr / L

        res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=self.ard_iters, maxfun=int(self.ard_iters * 1.5)))
        th = res.x
        self.ard_info_ = dict(loo_mse_start=hist[0] if hist else None, loo_mse_end=float(np.exp(res.fun)),
                              n_fev=int(res.nfev), n_iter=int(res.nit), message=str(res.message),
                              lam_sub=float(np.exp(th[-1])))
        self._log(f"ard: rel LOO MSE {self.ard_info_['loo_mse_start']:.5f} -> {self.ard_info_['loo_mse_end']:.5f} "
                  f"({res.nfev} evals)")
        amps = np.concatenate([[1.0], np.exp(th[NG:NG + C - 1])])
        if lin:
            self.a_lin_ = float(np.exp(th[-2]))
        out = [(comps[c][0], np.exp(th[off[c]:off[c + 1]]), float(amps[c])) for c in range(C)]
        self.g_at_edge_ = [int(np.sum((th[off[c]:off[c + 1]] <= lo + 1e-6) | (th[off[c]:off[c + 1]] >= hi - 1e-6)))
                           for c in range(C)]
        return out

    def fit(self, X, y):
        return self._fit(X, np.asarray(y, dtype=np.float64).ravel())

    # ---------------------------------------------------------------- predict
    def _test_inputs(self, X, is_Z=False):
        Z = np.asarray(X, dtype=np.float64) if is_Z else self.prep_.transform(X)
        U = self.tf_.apply(Z, [t for (_, t) in self.choice_])
        out = []
        for c, (ft, g, a) in enumerate(self.comps_):
            sp = self.components[c]
            if c > 0 and sp.get("transform", "minmax") not in ("search", "same"):
                Uc = self.tf_.apply(Z, [sp["transform"]] * Z.shape[1])
            else:
                Uc = U
            out.append(kernel_input(Uc, ft))
        if self.linear:
            out.append(np.clip(U, 0.0, 1.0) - self.lin_mu_)
        return out

    def decision_function(self, X):
        Ut = self._test_inputs(X)
        K = self._kmat(self.comps_, self.Utr_, other=Ut)
        return self.ybar_ + (K @ torch.as_tensor(self.alpha_, device=K.device)).cpu().numpy()

    def predict(self, X):
        return self.decision_function(X)

    # ---------------------------------------------------------------- interpretation
    def components_raw(self, X, max_order=2, is_Z=False, subsets=None):
        """Functional ANOVA parts f_S(x) for |S| <= max_order (summed over kernel components).

        f_S(x) = sum_c a_c prod_{j in S} g_cj sum_i [prod_{j in S} f(x_j - r_ij)] [sum_t alpha_t prod_{j in S} f(t_j - r_ij)].
        """
        Ut = self._test_inputs(X, is_Z)
        out = {}
        d = Ut[0].shape[1]
        want = None if subsets is None else {tuple(S) for S in subsets}
        for c, (ft, g, a) in enumerate(self.comps_):
            if ft[0] == RBF:
                continue          # the RBF part has no row-knot ANOVA form; it is left out of the plots
            R = self.Utr_[c]
            if ft[0] == ANOVA_RBF:
                # f_S(x) = a sum_t alpha_t prod_{j in S} g_j exp(-h_j (x_j - t_j)^2)
                Fz = {j: g[d + j] * np.exp(-g[j] * (Ut[c][:, j][:, None] - R[:, j][None, :]) ** 2) for j in range(d)}
                for q in range(1, max_order + 1):
                    for S in itertools.combinations(range(d), q):
                        if want is not None and S not in want:
                            continue
                        out[S] = out.get(S, 0.0) + a * (np.prod([Fz[j] for j in S], axis=0) @ self.alpha_)
                continue

            def fac(A, j):
                tt = A[:, j][:, None] - R[:, j][None, :]
                if ft[j] == 0:
                    return (tt >= 0).astype(float)
                return np.maximum(tt, 0.0) ** int(ft[j])
            Fx = {j: fac(Ut[c], j) for j in range(d)}
            Ft = {j: fac(R, j) for j in range(d)}
            for q in range(1, max_order + 1):
                for S in itertools.combinations(range(d), q):
                    if want is not None and S not in want:
                        continue
                    px = np.prod([Fx[j] for j in S], axis=0)
                    pt = np.prod([Ft[j] for j in S], axis=0)
                    w = a * float(np.prod([g[j] for j in S]))
                    out[S] = out.get(S, 0.0) + w * (px @ (pt.T @ self.alpha_))
        if self.linear and self.a_lin_ > 0:
            Lx = Ut[-1]
            for j in range(d):
                if want is not None and (j,) not in want:
                    continue
                out[(j,)] = out.get((j,), 0.0) + self.a_lin_ * Lx[:, j] * float(self.Ltr_[:, j] @ self.alpha_)
        return out

    def feature_names(self):
        return [f.name for f in self.prep_.features_] if hasattr(self.prep_, "features_") else None

    def summary(self):
        return dict(choice=[(int(f), t) for (f, t) in self.choice_],
                    comps=[dict(ft=[int(v) for v in ft], g=[float(v) for v in g], a=float(a)) for (ft, g, a) in
                           self.comps_],
                    lambda_=self.lambda_, grid_gamma=self.grid_gamma_, grid_loo=self.grid_loo_,
                    final_scale=self.final_scale_, lambda_at_edge=self.lambda_at_edge_,
                    gamma_at_edge=self.gamma_at_edge_, a_lin=self.a_lin_,
                    ard=getattr(self, "ard_info_", None), g_at_edge=getattr(self, "g_at_edge_", None),
                    times={k: round(v, 3) for k, v in self.times_.items()}, n_evals=self.n_evals_,
                    notes=self.notes_)


class HAR2Classifier(HAR2Regressor):
    """Binary HAR2: squared loss on 0/1 labels; the LOO choices use 1 - AUC (ARD uses the LOO MSE)."""

    _binary = True

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("HAR2Classifier supports binary targets only")
        return self._fit(X, (y == self.classes_[1]).astype(np.float64))

    def predict_proba(self, X):
        p = np.clip(self.decision_function(X), 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
