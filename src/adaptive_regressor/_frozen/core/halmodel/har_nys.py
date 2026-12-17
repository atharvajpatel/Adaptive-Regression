"""Scalable s0 HAR (HAL indicator kernel, scalar gamma, optional linear part) for any n, any number of outputs.

Model. Landmarks L = the unique training rows when there are at most M of them, else M unique rows (random by
default; see `landmarks`). The knots are the landmarks (weights = duplicate counts) unless `knots` is set. The
kernel is the row-knot HAL s0 kernel with these knots:
    K(x, x') = sum_k w_k [ prod_j (1 + gamma 1[x_j >= r_kj] 1[x'_j >= r_kj]) - 1 ].
max_order = m keeps only the products of at most m indicators: per knot sum_{s=1..min(c, m)} C(c, s) gamma^s
instead of (1 + gamma)^c - 1 (c = number of shared active coordinates). Each term then depends on at most m
features (m = 2: a GA2M kernel; m = 3: GA3M).
Every training row enters the fit. Nystrom feature map: K_LL = Q e Q^T, Phi(x) = K(x, L) Q_+ e_+^-1/2 (eigen-
values e > 1e-10 e_max kept). Phi Phi^T = K_XL K_LL^+ K_LX. When every training row is a landmark, this equals K on
the fit rows: exact kernel ridge with this kernel (tests: halmodel/tests/test_har_nys_v2.py).
Design: [Phi, sqrt(a_lin) (u - mean u), c0 1] (linear part as in HAR2 s0_lin: a_lin = 1e3 x mean diag K_LL / mean
||u - mean u||^2; the constant column has c0^2 = 1e6 mean diag K_LL, so its penalty is negligible: fold-own
intercept). Ridge: beta = (Z^T Z + lam I)^-1 Z^T Y. In the dual this is kernel ridge (K + a_lin Uc Uc^T + c0^2 11^T
+ lam I) alpha = Y with the SAME lam (no factor n). Y is (n, K): regression (K = 1), binary 0/1 (K = 1), multiclass
one-hot.
Selection by squared error summed over outputs, closed form from per-fold Gram blocks G_v = Z_v^T Z_v,
b_v = Z_v^T Y_v, yy_v: for a train set T and eval set E, err(lam) = yy_E - 2 tr(B^T b_E) + tr(B^T G_E B),
B = (G_T + lam I)^-1 b_T. One eigh of G_T gives every lam.
nested_fit(): honest nested OOF on the training rows (for outer fold v: gamma, lam chosen by CV over the other
folds u != v on train sets T = all - v - u; then the model on all - v) and the test prediction of the model on all
rows (gamma, lam by 5-fold CV). nested=False: the OOF uses the gamma, lam of the 5-fold CV on all rows (plain CV
OOF, 3x cheaper; the test prediction is the same).
Label-free preprocessing, landmarks and knots use the x values of all training rows (also the rows of the held-out
folds). No test row enters them. See report/round8_nystrom.md for the effect on the CV.
GPU (halgpu): kernel blocks, Gram accumulation and eigh in float64. Lambda grid: lam_lo .. lam_hi x the top
eigenvalue of the summed Gram (lam_ref="all", old rule; the constant column dominates it) or of its kernel block
(lam_ref="kernel").
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .har2 import FeatureTransform
from .preprocess import Preprocessor

GAMMAS = tuple(10.0 ** np.arange(-2.0, 3.01, 0.5))
LANDMARKS = ("uniform", "kmeans++", "fps", "rpchol", "rls")


def _fsum(T, idx):
    """sum_{i in idx} T[i] without the copy that T[list] makes (low VRAM for large p)."""
    out = T[idx[0]].clone()
    for i in idx[1:]:
        out += T[i]
    return out


def _top_eig(Gf, q, exact_max=6000, iters=300):
    """Top eigenvalue of sum_v Gf[v][:q, :q]. Exact (eigvalsh) when q <= exact_max; else power iteration with
    matrix-vector products on the fold blocks (no p x p copy, low VRAM; the value only scales the lambda grid)."""
    if q <= exact_max:
        return float(torch.linalg.eigvalsh(Gf.sum(0)[:q, :q])[-1])
    g = torch.Generator(device=Gf.device)
    g.manual_seed(0)
    v = torch.randn(q, dtype=Gf.dtype, device=Gf.device, generator=g)
    v /= torch.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = torch.zeros_like(v)
        for i in range(Gf.shape[0]):
            w += Gf[i, :q, :q] @ v
        lam_new = float(v @ w)
        v = w / torch.linalg.norm(w)
        if abs(lam_new - lam) <= 1e-9 * abs(lam_new):
            break
        lam = lam_new
    return lam_new


def _onehot(y, classes):
    return (np.asarray(y)[:, None] == np.asarray(classes)[None, :]).astype(np.float64)


def log_order_sum(log_terms_scale, d, order):
    """log sum_{s=1..min(d, order)} C(d, s) t^s with log t = log_terms_scale (no overflow)."""
    from scipy.special import gammaln, logsumexp
    k = d if order is None else min(int(order), d)
    s = np.arange(1, k + 1)
    return float(logsumexp(gammaln(d + 1) - gammaln(s + 1) - gammaln(d - s + 1) + s * log_terms_scale))


class NysHAR:
    def __init__(self, M=4096, gammas=GAMMAS, linear=True, n_lambda=40, lam_lo=1e-10, lam_hi=10.0, block=2048,
                 seed=0, gamma_group=None, gram_gb=3.0, verbose=False, progress=False, lam_ref="all",
                 max_order=None, nested=True, knots=None, landmarks="uniform", lm_param=None, lm_lam=None,
                 lm_pool=20000, keep_spectrum=False):
        self.M, self.gammas, self.linear, self.n_lambda = M, tuple(gammas), linear, n_lambda
        self.lam_lo, self.lam_hi, self.block, self.seed, self.verbose = lam_lo, lam_hi, block, seed, verbose
        self.gamma_group, self.gram_gb, self.progress = gamma_group, gram_gb, progress
        # lam_ref: the lambda grid is relative to the top eigenvalue of the summed Gram matrix ("all", the old
        # rule; the constant column dominates it) or of its kernel block only ("kernel": a lower floor).
        if lam_ref not in ("all", "kernel"):
            raise ValueError("lam_ref must be 'all' or 'kernel'")
        if landmarks not in LANDMARKS:
            raise ValueError(f"landmarks must be one of {LANDMARKS}")
        self.lam_ref = lam_ref
        self.max_order = None if max_order is None else int(max_order)
        self.nested = bool(nested)
        # knots (s0): None = the landmarks (weights = duplicate counts); "all" = every unique training row
        # (weights = counts: the full row-knot kernel); int K = K random unique rows (weight 1).
        self.knots = knots
        # landmarks: how to pick M of the unique rows. Adaptive rules use the kernel at lm_param (default: the
        # middle of the grid); "rls" also uses the ridge lm_lam (absolute, same units as lam).
        self.landmarks, self.lm_param, self.lm_lam, self.lm_pool = landmarks, lm_param, lm_lam, lm_pool
        self.keep_spectrum = keep_spectrum
        self.R_ = self.wR_ = None

    # ------------------------------------------------------------------ inputs and kernels
    def _prep(self, X):
        self.prep_ = Preprocessor(high_card="frequency", seed=self.seed)
        Z = self.prep_.fit_transform(X, np.zeros(len(X)))
        self.tf_ = FeatureTransform().fit(Z)
        return self._u(Z)

    def _u(self, Z):
        return np.ascontiguousarray(self.tf_.apply(Z, ["minmax"] * Z.shape[1]), dtype=np.float64)

    def _set_knots(self, Uu, cnt):
        """s0 knot set. Adaptive landmarks fix the knots to the uniform landmark set (same random rows), so that
        the kernel stays the same and only the Nystrom points change."""
        kn = self.knots
        if kn is None and self.landmarks != "uniform" and len(Uu) > self.M:
            kn = self.M
        if kn is None:
            self.R_ = self.wR_ = None
            return
        if kn == "all" or int(kn) >= len(Uu):
            self.R_, self.wR_ = Uu, cnt.astype(np.int64)
        else:
            rng = np.random.default_rng(self.seed + 11)
            idx = np.sort(rng.choice(len(Uu), int(kn), replace=False))
            self.R_, self.wR_ = Uu[idx], np.ones(len(idx), np.int64)

    def _landmarks(self, U):
        Uu, cnt = np.unique(U, axis=0, return_counts=True)
        self._set_knots(Uu, cnt)
        if len(Uu) <= self.M:
            return Uu, cnt.astype(np.int64), True
        if self.landmarks == "uniform":
            rng = np.random.default_rng(self.seed + 11)
            idx = np.sort(rng.choice(len(Uu), self.M, replace=False))
        else:
            from .nys_landmarks import select_landmarks
            g = self.lm_param if self.lm_param is not None else self.gammas[len(self.gammas) // 2]
            t = time.perf_counter()
            idx = select_landmarks(self.landmarks, Uu, self.M, self.seed, kpair=self._kpair(g),
                                   lam=self.lm_lam, pool=self.lm_pool, n_total=len(U))
            self.lm_seconds_ = round(time.perf_counter() - t, 2)
        return Uu[idx], np.ones(self.M, np.int64), False

    def _kpair(self, g):
        """f(A, B) = K(A, B) at one kernel parameter (torch, GPU). For the landmark rules."""
        def f(A, B):
            return self._weighted_cross(np.ascontiguousarray(B), np.ones(len(B), np.int64), [g])(
                np.ascontiguousarray(A))[0]
        return f

    def _log_pw_max(self, g, d):
        if self.max_order is None or self.max_order >= d:
            return d * np.log1p(g)
        return log_order_sum(np.log(g), d, self.max_order)

    def _gamma_grid(self, U, L):
        """Kernel parameters that do not overflow. s0: the largest PW value must be finite."""
        return [g for g in self.gammas if self._log_pw_max(g, U.shape[1]) < 600.0]

    def _weighted_cross(self, L, w, gams):
        """Cross kernel K(A, L). Knots: self.R_ (weights self.wR_) when set, else L with weights w."""
        R, wR = (L, w) if self.R_ is None else (self.R_, self.wR_)
        wR = np.asarray(wR, np.int64)
        d = L.shape[1]
        if d > 64:
            from halgpu.har_nys_gpu import S0Cross
            return S0Cross(L, R, wR, gams, self.max_order)
        from halgpu.har_gpu import har_kernel_gpu

        def f(A):
            K = har_kernel_gpu(np.ascontiguousarray(A), L, R, 0, list(gams), out="torch", weights=wR,
                               max_order=self.max_order)
            return K if K.dim() == 3 else K[None]
        return f

    # ------------------------------------------------------------------ the nested fit
    def nested_fit(self, X, y, foldid, X_test=None, task="regression", classes=None):
        t0 = time.perf_counter()
        dev = torch.device("cuda")
        tm = {}
        U = self._prep(X.reset_index(drop=True))
        n, d = U.shape
        if task == "regression":
            Y = np.asarray(y, float)[:, None]
        else:
            self.classes_ = np.array(sorted(np.unique(y))) if classes is None else np.asarray(classes)
            Y = _onehot(y, self.classes_)
            if task == "binary":
                Y = Y[:, 1:2]
        Kout = Y.shape[1]
        folds = np.unique(foldid)
        F = len(folds)
        t = time.perf_counter()
        L, w, exact = self._landmarks(U)
        tm["select_landmarks"] = time.perf_counter() - t
        self.L_, self.w_, self.exact_ = L, w, exact
        Ut = self._u(self.prep_.transform(X_test.reset_index(drop=True))) if X_test is not None else None
        gams = self._gamma_grid(U, L)
        self.grid_ = list(gams)
        p_est = len(L) + (d if self.linear else 0) + 1
        gg = self.gamma_group or max(1, int(self.gram_gb * 2 ** 30 // (F * p_est * p_est * 8)))
        gg = max(1, min(gg, 16))
        groups = [gams[i:i + gg] for i in range(0, len(gams), gg)]
        mu = U.mean(0)
        Lc = U - mu
        best_out = {}          # per outer fold v: (score, g, lam, at_edge) ; "all": final
        coef = {}              # per outer fold v and "all": (gamma, beta)
        cache = {}             # gamma -> feature map (only for gammas that some fold uses)
        self.cv_by_gamma_ = {}
        diag_all = {}
        from tqdm.auto import tqdm
        for grp in tqdm(groups, desc="gamma groups", disable=not self.progress):
            t = time.perf_counter()
            kf = self._weighted_cross(L, w, grp)
            KLL = kf(L)                                                   # (G, M, M)
            maps = []
            for gi, g in enumerate(grp):
                e, Q = torch.linalg.eigh(KLL[gi])
                keep = e > 1e-10 * e.max()
                T = Q[:, keep] / torch.sqrt(e[keep])[None, :]
                kd = float(torch.diagonal(KLL[gi]).mean())
                a_lin = 1e3 * kd / max(float(np.mean(np.sum(Lc ** 2, 1))), 1e-12) if self.linear else 0.0
                maps.append((T, a_lin, np.sqrt(1e6 * kd)))
            del KLL
            tm["landmarks"] = tm.get("landmarks", 0.0) + time.perf_counter() - t
            # ---- pass 1: per-fold Gram blocks
            t = time.perf_counter()
            Gs = [None] * len(grp)
            for a0 in tqdm(range(0, n, self.block), desc="gram blocks", leave=False, disable=not self.progress):
                a1 = min(n, a0 + self.block)
                tk = time.perf_counter()
                Kb = kf(U[a0:a1])
                if self.progress:                                         # kernel sub-timer (one sync per block)
                    torch.cuda.synchronize()
                    tm["gram_kernel"] = tm.get("gram_kernel", 0.0) + time.perf_counter() - tk
                fb = torch.as_tensor(foldid[a0:a1], device=dev)
                Yb = torch.as_tensor(Y[a0:a1], device=dev)
                for gi in range(len(grp)):
                    Zb = self._design(Kb[gi], maps[gi], Lc[a0:a1], dev)
                    if Gs[gi] is None:
                        p = Zb.shape[1]
                        Gs[gi] = dict(G=torch.zeros((F, p, p), dtype=torch.float64, device=dev),
                                      b=torch.zeros((F, p, Kout), dtype=torch.float64, device=dev),
                                      yy=torch.zeros(F, dtype=torch.float64, device=dev))
                    for vi, v in enumerate(folds):
                        m = fb == int(v)
                        if not bool(m.any()):
                            continue
                        Zv, Yv = Zb[m], Yb[m]
                        Gs[gi]["G"][vi] += Zv.T @ Zv
                        Gs[gi]["b"][vi] += Zv.T @ Yv
                        Gs[gi]["yy"][vi] += (Yv * Yv).sum()
                del Kb
            tm["gram"] = tm.get("gram", 0.0) + time.perf_counter() - t
            # ---- selection (closed form). One eigh per distinct train set, one train set in memory at a time.
            t = time.perf_counter()
            for gi, g in enumerate(grp):
                S = Gs[gi]
                qk = maps[gi][0].shape[1]                                 # kernel block size = Nystrom rank kept
                q = qk if self.lam_ref == "kernel" else S["G"].shape[1]
                lam_ref = _top_eig(S["G"], q)
                lams = lam_ref * np.logspace(np.log10(self.lam_lo), np.log10(self.lam_hi), self.n_lambda)
                lt = torch.as_tensor(lams, device=dev)
                allf = list(range(F))
                nl = len(lams)

                def curves(train, evs):
                    Gtr = _fsum(S["G"], train)
                    btr = _fsum(S["b"], train)
                    e, Q = torch.linalg.eigh(Gtr)
                    del Gtr
                    e = torch.clamp(e, min=0.0)
                    c = Q.T @ btr
                    Cl = c[None, :, :] / (e[None, :, None] + lt[:, None, None])         # (nl, p, K)
                    Bl = torch.einsum("pq,lqk->lpk", Q, Cl)                    # beta(lam) for every lam
                    out = {}
                    for i in evs:                                             # p^2 nl K per eval set (no p^3)
                        GB = torch.einsum("pq,lqk->lpk", S["G"][i], Bl)
                        quad = (Bl * GB).sum((1, 2))
                        lin = torch.einsum("lpk,pk->l", Bl, S["b"][i])
                        out[i] = S["yy"][i] - 2.0 * lin + quad
                    del Q, Cl, Bl
                    return out
                tot = torch.zeros(nl, dtype=torch.float64, device=dev)
                for v in allf:
                    tot += curves([i for i in allf if i != v], [v])[v]
                j = int(torch.argmin(tot))
                sc = float(tot[j]) / n
                self.cv_by_gamma_[g] = (sc, float(lams[j]), j in (0, nl - 1), qk)
                upd = []
                if "all" not in best_out or sc < best_out["all"][0]:
                    best_out["all"] = (sc, g, float(lams[j]), j in (0, nl - 1))
                    upd.append("all")
                    if not self.nested:                                   # plain CV OOF: folds follow "all"
                        for v in allf:
                            best_out[v] = (sc, g, float(lams[j]), j in (0, nl - 1))
                            upd.append(v)
                if self.nested:
                    nest = {v: torch.zeros(nl, dtype=torch.float64, device=dev) for v in allf}
                    for u in allf:                                        # train = all - {u, v}: serves both
                        for v in allf:
                            if v <= u:
                                continue
                            cv = curves([i for i in allf if i not in (u, v)], [u, v])
                            nest[v] += cv[u]                              # target v, eval u
                            nest[u] += cv[v]                              # target u, eval v
                    for v in allf:
                        jv = int(torch.argmin(nest[v]))
                        scv = float(nest[v][jv])
                        if v not in best_out or scv < best_out[v][0]:
                            best_out[v] = (scv, g, float(lams[jv]), jv in (0, nl - 1))
                            upd.append(v)
                    del nest
                for k in upd:                                             # coefficients now; drop the Gram blocks
                    lam = best_out[k][2]
                    tr = allf if k == "all" else [i for i in allf if i != k]
                    Gtr = _fsum(S["G"], tr)
                    btr = _fsum(S["b"], tr)
                    beta = torch.linalg.solve(Gtr + lam * torch.eye(Gtr.shape[0], dtype=Gtr.dtype, device=dev), btr)
                    coef[k] = (g, beta)
                    if k == "all":                                        # diagnostics of the final model
                        ev = torch.clamp(torch.linalg.eigvalsh(Gtr), min=0.0)
                        evk = torch.clamp(torch.linalg.eigvalsh(Gtr[:qk, :qk]), min=0.0)
                        rss = float(S["yy"].sum() - 2.0 * (beta * btr).sum() + (beta * (Gtr @ beta)).sum())
                        diag_all = dict(tr_H=float((ev / (ev + lam)).sum()), deff_kernel=float((evk / (evk + lam)).sum()),
                                        train_mse=rss / n, rank=int(qk),
                                        lam_grid=[float(lams[0]), float(lams[-1])],
                                        top_eig_kernel=float(evk[-1]))
                        if self.keep_spectrum:
                            self.spec_ = evk.cpu().numpy()[::-1].copy()
                if upd:
                    cache[g] = maps[gi]
                del tot
            Gs = None
            live = {coef[k][0] for k in coef}
            for g in list(cache):
                if g not in live:
                    del cache[g]
            torch.cuda.empty_cache()
            tm["select"] = tm.get("select", 0.0) + time.perf_counter() - t
        # ---- pass 2 (OOF, in-sample and test predictions)
        t = time.perf_counter()
        need = {}
        for v in range(F):
            g, beta = coef[v]
            need.setdefault(g, []).append((v, beta))
        _, gstar, lstar, edge = best_out["all"]
        self.beta_ = coef["all"][1]
        self.gamma_, self.lambda_, self.lam_at_edge_ = gstar, lstar, edge
        self.map_ = cache[gstar]
        self.mu_ = mu
        oof = np.zeros((n, Kout))
        self.train_pred_ = np.zeros((n, Kout))
        if gstar not in need:
            need[gstar] = []
        for g, lst in need.items():
            kf = self._weighted_cross(L, w, [g])
            for a0 in range(0, n, self.block):
                a1 = min(n, a0 + self.block)
                Zb = self._design(kf(U[a0:a1])[0], cache[g], Lc[a0:a1], dev)
                fb = foldid[a0:a1]
                for v, beta in lst:
                    m = np.flatnonzero(fb == folds[v])
                    if m.size:
                        oof[a0 + m] = (Zb[torch.as_tensor(m, device=dev)] @ beta).cpu().numpy()
                if g == gstar:
                    self.train_pred_[a0:a1] = (Zb @ self.beta_).cpu().numpy()
        test = self.decision_function_u(Ut) if Ut is not None else None
        tm["predict"] = time.perf_counter() - t
        self.timing_ = {k: round(v, 2) for k, v in tm.items()}
        self.seconds_ = time.perf_counter() - t0
        self.cv_mse_ = best_out["all"][0]
        self.choices_ = {str(k): (v[1], v[2]) for k, v in best_out.items()}
        self.fold_lam_edges_ = int(sum(bool(best_out[v][3]) for v in range(F)))
        self.diag_ = diag_all
        self.n_features_, self.n_landmarks_, self.p_ = d, len(L), int(self.beta_.shape[0])
        return oof, test

    def _design(self, Kb, mp, Lcb, dev):
        T, a_lin, c0 = mp
        parts = [Kb @ T]
        if self.linear:
            parts.append(np.sqrt(a_lin) * torch.as_tensor(Lcb, device=dev))
        parts.append(torch.full((Kb.shape[0], 1), c0, dtype=torch.float64, device=dev))
        return torch.cat(parts, 1)

    def decision_function_u(self, Ut):
        dev = self.beta_.device
        kf = self._weighted_cross(self.L_, self.w_, [self.gamma_])
        out = []
        for a0 in range(0, Ut.shape[0], self.block):
            a1 = min(Ut.shape[0], a0 + self.block)
            Zb = self._design(kf(Ut[a0:a1])[0], self.map_, Ut[a0:a1] - self.mu_, dev)
            out.append((Zb @ self.beta_).cpu().numpy())
        return np.concatenate(out, 0)

    def decision_function(self, X):
        return self.decision_function_u(self._u(self.prep_.transform(X.reset_index(drop=True))))

    def _param_at_edge(self):
        kept = list(getattr(self, "grid_", self.gammas))
        return bool(len(kept) > 1 and self.gamma_ in (min(kept), max(kept)))

    def summary(self):
        out = dict(gamma=self.gamma_, lam=self.lambda_, lam_at_edge=self.lam_at_edge_, exact=self.exact_,
                   n_landmarks=self.n_landmarks_, p=self.p_, d=self.n_features_, cv_mse=self.cv_mse_,
                   choices=self.choices_, timing=self.timing_, seconds=round(self.seconds_, 2), lam_ref=self.lam_ref,
                   max_order=self.max_order, nested=self.nested, knots=self.knots, landmarks=self.landmarks,
                   n_knots=None if self.R_ is None else int(len(self.R_)),
                   fold_lam_edges=self.fold_lam_edges_, **self.diag_)
        out["param_at_edge"] = self._param_at_edge()
        out["cv_by_gamma"] = [[g if not isinstance(g, tuple) else list(g), *v] for g, v in self.cv_by_gamma_.items()]
        if hasattr(self, "lm_seconds_"):
            out["lm_seconds"] = self.lm_seconds_
        return out


def softmax_calibrate(S, y_idx, iters=200, per_class=False):
    """Fit logits = a S + b (a > 0 scalar, b per class) by multinomial log-loss on OOF scores S (n, K).
    Additive class scores stay additive: logit_k(x) = a f_k(x) + b_k. Returns (a, b).
    per_class=True: one slope per class, logit_k = a_k f_k + b_k (a is then a (K,) array). Each class score stays
    additive, and the log-odds a_k f_k - a_K f_K are additive too."""
    from scipy.optimize import minimize
    n, K = S.shape
    na = K if per_class else 1

    def f(th):
        a, b = np.exp(th[:na]), th[na:]
        Zl = a[None, :] * S + b[None, :]
        Zl = Zl - Zl.max(1, keepdims=True)
        lse = np.log(np.exp(Zl).sum(1))
        P = np.exp(Zl - lse[:, None])
        loss = float(np.mean(lse - Zl[np.arange(n), y_idx]))
        G = P.copy()
        G[np.arange(n), y_idx] -= 1.0
        G /= n
        ga = (G * S).sum(0) * a if per_class else np.array([float((G * S).sum()) * a[0]])
        return loss, np.concatenate([ga, G.sum(0)])

    r = minimize(f, np.zeros(na + K), jac=True, method="L-BFGS-B", options=dict(maxiter=iters))
    a = np.exp(r.x[:na])
    return (a if per_class else float(a[0])), r.x[na:]


def choose_calibrator(S, y_idx, foldid):
    """Shared slope vs per-class slopes, chosen by cross-fitted log-loss on the OOF scores S: for each fold v the
    calibrator is fit on the other folds and scored on fold v. Returns (per_class, a, b, {rule: log-loss})."""
    folds = np.unique(foldid)
    ll = {}
    for pc in (False, True):
        tot = 0.0
        for v in folds:
            tr, te = foldid != v, foldid == v
            a, b = softmax_calibrate(S[tr], y_idx[tr], per_class=pc)
            P = softmax_apply(S[te], a, b)
            tot -= float(np.sum(np.log(np.clip(P[np.arange(te.sum()), y_idx[te]], 1e-15, None))))
        ll["per_class" if pc else "shared"] = tot / len(y_idx)
    pc = ll["per_class"] < ll["shared"]
    a, b = softmax_calibrate(S, y_idx, per_class=pc)
    return pc, a, b, ll


def softmax_apply(S, a, b):
    a = np.asarray(a, float)
    Zl = (a[None, :] if a.ndim else a) * S + b[None, :]
    Zl = Zl - Zl.max(1, keepdims=True)
    P = np.exp(Zl)
    return P / P.sum(1, keepdims=True)
