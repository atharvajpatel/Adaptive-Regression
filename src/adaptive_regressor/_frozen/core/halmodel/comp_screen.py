r"""Round 12, stream D: small-data variance control for the component-wise GA2M members.

This module adds (new file; no engine file is changed):
  1. A null-calibrated pair screen for binary classification (`screen_pairs`).
  2. Member wrappers (`ScreenMember`) for the engine configs har_s1c_pc / bs3_psc_pc with:
       - max order 1 (mains only, member B), or mains + screened pairs (member C), or all pairs (member D);
       - optional hierarchical lambda (comp_hier, rho = 1);
       - optional bags (re-tuned lambda per bag; average of the additive scores, so components stay exact);
       - optional rank / log transform of skewed numeric inputs (fit on training x only).
  3. A linear logistic ridge member (`LinearMember`, member A) on the same preprocessing.

Pair score (classification analogue of the round-10 squared-loss covariance score)
-----------------------------------------------------------------------------------
Base model: a light penalized logistic additive model (own basis: linear + hinges at quantile knots for numeric
columns, one-hot for low-cardinality / categorical columns; one ridge lambda tuned by K-fold CV deviance).
For a fold k, the base is fit on the rows outside k. At its optimum (beta, Fisher weights Omega = p(1-p)), add a
candidate pair block W (centered tensor product of coarse marginal bases, ridge penalty lam_W I). One joint Newton
step from (beta, gamma = 0) gives, with A = Z'Omega Z + Pen:
    S(lam_W) = W'Omega W - W'Omega Z A^-1 Z'Omega W + lam_W I      (weighted Schur complement)
    gamma    = S^-1 W'(y - p),     delta_beta = -A^-1 Z'Omega W gamma,
    d_eta    = W gamma + Z delta_beta = (W - Z A^-1 Z'Omega W) gamma.
For squared loss (Omega = I) this is exactly the round-10 score. The cross-fitted score of the pair is the
held-out deviance drop  sum_k [dev_k(eta) - dev_k(eta + d_eta)]  (exact deviance on the held-out rows of fold k),
maximised over a lam_W grid. The coefficients that score fold k never see the labels of fold k.

Acceptance (the round-10 null failure and its fixes, report/round10_score_adaptive.md section 7)
------------------------------------------------------------------------------------------------
- Null: a Monte Carlo max-T test. Under H0 (no pair), y* ~ Bernoulli(p_base) from the base fit on all rows. For
  each null replicate the WHOLE screen re-runs: the base lambda is re-tuned by CV on y*, every pair is scored,
  and the lam_W max is taken inside the replicate. The statistic is the max over the menu (multiplicity control:
  family-wise error over the menu). A pair is accepted only if its score exceeds the max over all B null maxima
  (exact Monte Carlo level 1 / (B + 1); B = 39 gives 0.025).
- Minimum effect size: score > min_gain (deviance units, default 2.0).
- No main-effect condition: a pair is scored whether or not its mains are significant.
- Stop: the score is a held-out (cross-fitted) gain, and the threshold is calibrated on the same held-out
  statistic, so the acceptance is a held-out decision. Then a top-k cap and a P / n cap (pair coefficients of the
  engine member <= pn_cap * n) apply.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pandas as pd

EPS = 1e-12


# ============================================================================ light design
def _is_cat(s):
    return not (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


class _Col:
    """One column's light basis: fit on the training x of the call only (no labels)."""

    def __init__(self, x, n_knots=7, max_levels=8):
        s = pd.Series(x)
        self.cat = _is_cat(s) or s.nunique(dropna=True) < 10
        if self.cat:
            v = s.astype(str).fillna("__nan__")
            vc = v.value_counts()
            self.levels = list(vc.index[:max_levels])
        else:
            a = s.to_numpy(float)
            self.med = float(np.nanmedian(a))
            a = np.where(np.isnan(a), self.med, a)
            self.mu, self.sd = float(a.mean()), float(a.std()) or 1.0
            z = (a - self.mu) / self.sd
            self.knots = np.unique(np.quantile(z, np.linspace(0, 1, n_knots + 2)[1:-1]))
            self.knots_c = np.unique(np.quantile(z, [0.25, 0.5, 0.75]))

    def _z(self, x):
        a = pd.Series(x).to_numpy(float)
        a = np.where(np.isnan(a), self.med, a)
        return (a - self.mu) / self.sd

    def _onehot(self, x, levels):
        v = pd.Series(x).astype(str).fillna("__nan__").to_numpy()
        return np.column_stack([(v == lv).astype(float) for lv in levels]) if levels else np.zeros((len(v), 0))

    def main(self, x):
        """(B, penalty weights). Numeric: z and hinges (z - t)+; categorical: one-hot of the top levels."""
        if self.cat:
            B = self._onehot(x, self.levels)
            return B, np.ones(B.shape[1])
        z = self._z(x)
        B = np.column_stack([z] + [np.maximum(z - t, 0.0) for t in self.knots])
        return B, np.r_[1e-3, np.ones(len(self.knots))]

    def coarse(self, x):
        """Coarse marginal basis of a pair block (<= 5 columns)."""
        if self.cat:
            return self._onehot(x, self.levels[:5])
        z = self._z(x)
        return np.column_stack([z] + [np.maximum(z - t, 0.0) for t in self.knots_c])


class LightDesign:
    """Mains design Z (intercept + centered main blocks) and coarse pair blocks, from training x only."""

    def __init__(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        self.cols = [c for c in X.columns if X[c].nunique(dropna=False) > 1]
        self.spec = {c: _Col(X[c]) for c in self.cols}
        Z, pw = self._mains_raw(X)
        self.zmu = Z.mean(0)
        self.pw = pw

    def _mains_raw(self, X):
        bl, pw = [], []
        for c in self.cols:
            B, w = self.spec[c].main(X[c])
            bl.append(B)
            pw.append(w)
        return np.column_stack(bl), np.concatenate(pw)

    def mains(self, X):
        Z, _ = self._mains_raw(pd.DataFrame(X).reset_index(drop=True))
        return np.column_stack([np.ones(len(Z)), Z - self.zmu])

    def penalty(self):
        return np.r_[0.0, self.pw]

    def coarse_all(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        return {c: self.spec[c].coarse(X[c]) for c in self.cols}


def pair_blocks(coarse, pairs, center_rows=None):
    """Tensor-product pair blocks: centered marginal columns, products, centered again (over center_rows).
    Returns a list of (n, m_j) arrays."""
    out = []
    for a, b in pairs:
        A, B = coarse[a], coarse[b]
        r = slice(None) if center_rows is None else center_rows
        A = A - A[r].mean(0)
        B = B - B[r].mean(0)
        W = (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)
        W = W - W[r].mean(0)
        keep = W[r].std(0) > 1e-9
        W = W[:, keep]
        sd = W[r].std(0)
        out.append(W / np.where(sd > 0, sd, 1.0))
    return out


# ============================================================================ penalized logistic (Newton)
def _sig(e):
    return 0.5 * (1.0 + np.tanh(0.5 * e))


def deviance(y, eta):
    """Binomial deviance, summed (stable form)."""
    return float(2.0 * np.sum(np.logaddexp(0.0, eta) - y * eta))


def fit_logistic(Z, y, pen, beta0=None, tol=1e-9, maxit=50, offset=None):
    """Penalized logistic regression: min dev/2 + 0.5 beta' diag(pen) beta. Newton with step halving."""
    n, p = Z.shape
    beta = np.zeros(p) if beta0 is None else beta0.copy()
    off = 0.0 if offset is None else offset
    if beta0 is None:
        m = np.clip(y.mean(), 1e-4, 1 - 1e-4)
        beta[0] = math.log(m / (1 - m))
    def obj(b):
        e = Z @ b + off
        return 0.5 * deviance(y, e) + 0.5 * float(np.sum(pen * b * b))
    f = obj(beta)
    for _ in range(maxit):
        e = Z @ beta + off
        pr = _sig(e)
        w = pr * (1 - pr) + EPS
        g = Z.T @ (pr - y) + pen * beta
        H = (Z * w[:, None]).T @ Z + np.diag(pen) + 1e-10 * np.eye(p)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            nb = beta - t * step
            nf = obj(nb)
            if nf <= f + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        dec = f - nf
        beta, f = nb, nf
        if abs(dec) < tol * (1 + abs(f)):
            break
    return beta


def tune_lambda(Z, y, foldid, pw, grid=(0.3, 1, 3, 10, 30, 100), beta0=None):
    """One ridge lambda by K-fold CV deviance. Returns (lam, cv dict)."""
    y, foldid = np.asarray(y, float), np.asarray(foldid)
    cv = {}
    folds = np.unique(foldid)
    warm = {}
    for lam in grid:
        tot = 0.0
        for k in folds:
            tr, te = foldid != k, foldid == k
            b = fit_logistic(Z[tr], y[tr], lam * pw, beta0=warm.get(k))
            warm[k] = b
            tot += deviance(y[te], Z[te] @ b)
        cv[lam] = tot
    lam = min(cv, key=cv.get)
    return lam, cv


# ============================================================================ the cross-fitted pair score
LAMW_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)     # times tr(S0) / m of each pair


def score_pairs(Z, y, foldid, pw, lam, blocks, lamw_grid=LAMW_GRID, return_parts=False, chunk_elems=1.5e7):
    """Cross-fitted one-step held-out deviance gain of each pair block (array, len = len(blocks)), max over the
    lam_W grid; also the argmax index. Pairs are handled in batches (at most chunk_elems of n x J x m)."""
    y, foldid = np.asarray(y, float), np.asarray(foldid)
    folds = np.unique(foldid)
    npair = len(blocks)
    G = np.zeros((npair, len(lamw_grid)))
    if npair == 0:
        return np.zeros(0), np.zeros(0, int), G
    ms_all = np.array([b.shape[1] for b in blocks])
    mmax = int(ms_all.max())
    jc = max(1, int(chunk_elems // (len(y) * mmax)))
    parts = []
    P = Z.shape[1]
    for k in folds:
        tr, te = foldid != k, foldid == k
        b = fit_logistic(Z[tr], y[tr], lam * pw)
        eta_tr, eta_te = Z[tr] @ b, Z[te] @ b
        pr = _sig(eta_tr)
        w = pr * (1 - pr) + EPS
        A = (Z[tr] * w[:, None]).T @ Z[tr] + np.diag(lam * pw) + 1e-10 * np.eye(P)
        L = np.linalg.cholesky(A)
        Zw = Z[tr] * w[:, None]
        Zte = Z[te]
        yte = y[te]
        rtr = y[tr] - pr
        dev0 = deviance(yte, eta_te)
        for j0 in range(0, npair, jc):
            js = list(range(j0, min(npair, j0 + jc)))
            ms = ms_all[js]
            J = len(js)
            Wt = np.zeros((int(tr.sum()), J, mmax))     # zero padding: padded columns get gamma = 0 (W = 0, g = 0)
            We = np.zeros((int(te.sum()), J, mmax))
            for jj, j in enumerate(js):
                Wt[:, jj, :ms[jj]] = blocks[j][tr]
                We[:, jj, :ms[jj]] = blocks[j][te]
            ntr = Wt.shape[0]
            ZWf = Zw.T @ Wt.reshape(ntr, J * mmax)                                  # Z' Omega W  (p, J m)
            AiZWf = np.linalg.solve(L.T, np.linalg.solve(L, ZWf))                    # A^-1 Z' Omega W
            ZW = ZWf.reshape(P, J, mmax).transpose(1, 0, 2)                          # (J, p, m)
            AiZW = AiZWf.reshape(P, J, mmax).transpose(1, 0, 2)
            WW = np.einsum("ijm,ijl->jml", Wt * w[:, None, None], Wt, optimize=True)
            S0 = WW - np.einsum("jpm,jpl->jml", ZW, AiZW, optimize=True)            # weighted Schur complement
            g = np.einsum("ijm,i->jm", Wt, rtr)
            S0 = 0.5 * (S0 + np.transpose(S0, (0, 2, 1)))
            ev, U = np.linalg.eigh(S0)
            ev = np.maximum(ev, 0.0)
            scale = np.maximum(ev.sum(1) / np.maximum(ms, 1), 1e-12)                 # tr(S0) / m
            Ug = np.einsum("jml,jm->jl", U, g)
            for li, lw in enumerate(lamw_grid):
                d = 1.0 / (ev + lw * scale[:, None])
                gam = np.einsum("jml,jl->jm", U, d * Ug)                             # (J, m)
                dbeta = -np.einsum("jpm,jm->jp", AiZW, gam)
                de = np.einsum("ijm,jm->ij", We, gam) + Zte @ dbeta.T                 # (nte, J)
                e1 = eta_te[:, None] + de
                dev1 = 2.0 * np.sum(np.logaddexp(0.0, e1) - yte[:, None] * e1, axis=0)
                G[js, li] += dev0 - dev1
        if return_parts:
            parts.append(dict(k=k, beta=b))
    best = G.max(1)
    arg = G.argmax(1)
    if return_parts:
        return best, arg, G, parts
    return best, arg, G


def refit_gain(Z, y, foldid, pw, lam, block, lamw):
    """Converged refit gain of one pair (classification truth for the score check): per fold, the joint
    penalized logistic fit [Z, W] at the base lam and lam_W (same scale rule), held-out deviance drop."""
    y, foldid = np.asarray(y, float), np.asarray(foldid)
    tot = 0.0
    for k in np.unique(foldid):
        tr, te = foldid != k, foldid == k
        b = fit_logistic(Z[tr], y[tr], lam * pw)
        pr = _sig(Z[tr] @ b)
        w = pr * (1 - pr) + EPS
        A = (Z[tr] * w[:, None]).T @ Z[tr] + np.diag(lam * pw)
        W = block[tr]
        ZW = (Z[tr] * w[:, None]).T @ W
        S0 = (W * w[:, None]).T @ W - ZW.T @ np.linalg.solve(A, ZW)
        sc = max(np.trace(S0) / W.shape[1], 1e-12)
        ZJ = np.column_stack([Z[tr], W])
        penJ = np.r_[lam * pw, np.full(W.shape[1], lamw * sc)]
        bJ = fit_logistic(ZJ, y[tr], penJ, beta0=np.r_[b, np.zeros(W.shape[1])])
        e0 = Z[te] @ b
        e1 = np.column_stack([Z[te], block[te]]) @ bJ
        tot += deviance(y[te], e0) - deviance(y[te], e1)
    return tot


# ============================================================================ the screen with its null
def _screen_once(Z, y, foldid, pw, blocks, grid):
    lam, _ = tune_lambda(Z, y, foldid, pw, grid)
    best, arg, G = score_pairs(Z, y, foldid, pw, lam, blocks)
    return lam, best, arg


def screen_pairs(X, y, foldid, B=39, min_gain=2.0, seed=0, max_pairs=None, grid=(0.3, 1, 3, 10, 30, 100),
                 menu=None, verbose=False):
    """Null-calibrated pair screen on the rows of X (binary y in {0, 1}). Returns a dict:
      pairs      accepted pairs, ordered by score (before any top-k / P/n cap)
      menu, score, lamw_idx, thr, null_max (B values), lam (base lambda), timers.
    The base lambda is re-tuned inside each null replicate. max_pairs: optional menu cap (top-|r| pairs of a
    cheap marginal pre-rank are NOT used; the full menu is scored unless menu is given)."""
    t0 = time.perf_counter()
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y, float)
    foldid = np.asarray(foldid)
    D = LightDesign(X)
    Z = D.mains(X)
    pw = D.penalty()
    menu = list(menu) if menu is not None else list(itertools.combinations(D.cols, 2))
    co = D.coarse_all(X)
    blocks = pair_blocks(co, menu)
    t_design = time.perf_counter() - t0
    t0 = time.perf_counter()
    lam, best, arg = _screen_once(Z, y, foldid, pw, blocks, grid)
    t_obs = time.perf_counter() - t0
    # base fit on all rows: the H0 data-generating model of the null replicates
    b_all = fit_logistic(Z, y, lam * pw)
    p0 = _sig(Z @ b_all)
    rng = np.random.default_rng(seed + 1234)
    null_max = []
    t0 = time.perf_counter()
    for _ in range(B):
        ys = (rng.random(len(y)) < p0).astype(float)
        _, bs, _ = _screen_once(Z, ys, foldid, pw, blocks, grid)
        null_max.append(float(bs.max()))
    t_null = time.perf_counter() - t0
    null_max = np.array(null_max)
    thr = max(float(null_max.max()) if B else -np.inf, float(min_gain))
    order = np.argsort(-best)
    acc = [menu[j] for j in order if best[j] > thr]
    if verbose:
        print(f"[screen] n {len(y)} menu {len(menu)} lam {lam} thr {thr:.2f} top {best[order[:3]].round(2)} "
              f"accepted {len(acc)}  {t_obs:.1f}s obs, {t_null:.1f}s null", flush=True)
    return dict(pairs=acc, menu=menu, score=best, lamw_idx=arg, thr=thr, null_max=null_max, lam=lam,
                n=len(y), timers=dict(design=t_design, obs=t_obs, null=t_null))


def cap_pairs(pairs, n, k_max=8, pn_cap=None, coef_per_pair=81):
    """Top-k cap and P / n cap (pair coefficients of the engine member <= pn_cap * n)."""
    out = list(pairs)[:k_max] if k_max is not None else list(pairs)
    if pn_cap is not None:
        out = out[:max(0, int(pn_cap * n // coef_per_pair))]
    return out


# ============================================================================ input transforms (training x only)
class SkewTransform:
    """Monotone per-column transform of skewed numeric inputs, fit on training x only.
    kind 'rank': mid-rank ECDF of the training values (np.interp; clipped outside the range).
    kind 'log' : sign-aware log1p of (x - q0) for |skew| > 1 (q0 = training min for right skew, max for left skew).
    Only numeric columns with >= 10 unique values and |skew| > skew_min are changed. Each change is a function of
    one column, so the model stays an exact sum of components of the ORIGINAL features."""

    def __init__(self, kind="rank", skew_min=1.0):
        self.kind, self.skew_min = kind, skew_min

    def fit(self, X):
        X = pd.DataFrame(X)
        self.maps_ = {}
        for c in X.columns:
            s = X[c]
            if _is_cat(s) or s.nunique() < 10:
                continue
            a = s.to_numpy(float)
            a = a[~np.isnan(a)]
            sk = float(pd.Series(a).skew())
            if not np.isfinite(sk) or abs(sk) <= self.skew_min:
                continue
            if self.kind == "rank":
                u = np.unique(a)
                cdf = (np.searchsorted(np.sort(a), u, "left") + np.searchsorted(np.sort(a), u, "right")) / (2.0 * len(a))
                self.maps_[c] = ("rank", u, cdf)
            else:
                self.maps_[c] = ("log", float(a.min()) if sk > 0 else float(a.max()), 1.0 if sk > 0 else -1.0)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, m in self.maps_.items():
            a = X[c].to_numpy(float)
            if m[0] == "rank":
                v = np.interp(a, m[1], m[2])
            else:
                v = np.log1p(np.maximum(m[2] * (a - m[1]), 0.0))
            X[c] = np.where(np.isnan(a), np.nan, v)
        return X


# ============================================================================ members
class ScreenMember:
    """Engine member with a pair policy, optional hier lambda, bags and input transform. Binary only here.

    pairs    'none' (B: mains only) | 'screen' (C) | 'all' (D) | list of pairs (fixed structure).
    config   har_s1c_pc | bs3_psc_pc.
    hier     True: comp_hier mixin, rho = 1 (the same fit also keeps the indep arm: decision_function(arm=...)).
    bags     0 (none) or b >= 2: b subsamples (frac of the rows, stratified by y), the full engine procedure (own
             lambda CV) on each; the additive score is the mean over the bags (components = mean of components).
    transform None | 'rank' | 'log' (SkewTransform on training x).
    The screen (pairs='screen') runs once on the fit rows (fold ids = the given foldid); bags reuse its pairs.
    """

    def __init__(self, config="har_s1c_pc", pairs="none", hier=False, bags=0, bag_frac=0.8, transform=None,
                 screen_kw=None, k_max=8, pn_cap=None, device="cpu", seed=0, classes=None, n_inner=5):
        self.config, self.pairs, self.hier, self.bags, self.bag_frac = config, pairs, hier, bags, bag_frac
        self.transform, self.screen_kw, self.k_max, self.pn_cap = transform, dict(screen_kw or {}), k_max, pn_cap
        self.device, self.seed, self.classes, self.n_inner = device, seed, classes, n_inner

    # ---------------------------------------------------------------- engine
    def _engine_member(self, pairs_kw, seed):
        from . import comp_wrapper as CW
        kw = dict(device=self.device, cache_gb=0.4, comp_maxiter=30, n_probe=0, seed=seed,
                  classes=self.classes, engine_kw=dict(pairs=pairs_kw))
        if self.hier:
            from . import comp_hier as CH
            m = CH.HierCompClassifier(config=self.config, **kw)
            m.config = self.config
            return _HierAny(m)
        return CW.CompClassifier(config=self.config, **kw)

    def _ytarget(self, y):
        y = np.asarray(y)
        if self.classes is None:
            self.classes = list(np.unique(y))
        return (y.astype(str) == str(self.classes[1])).astype(float)

    def fit(self, X, y, foldid):
        t0 = time.perf_counter()
        from . import comp_wrapper as CW
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y)
        yb = self._ytarget(y)
        foldid = np.asarray(foldid)
        self.tf_ = SkewTransform(self.transform).fit(X) if self.transform else None
        Xt = self.tf_.transform(X) if self.tf_ else X
        self.screen_ = None
        if self.pairs == "none":
            pk = None
        elif self.pairs == "all":
            pk = "all"
        elif self.pairs == "screen":
            sk = dict(self.screen_kw)
            sk.setdefault("seed", self.seed)
            self.screen_ = screen_pairs(Xt, yb, foldid, **sk)
            iv = CW.intervals_for(len(X))
            q = 1 if self.config.startswith("har") else 3
            pk = cap_pairs(self.screen_["pairs"], len(X), self.k_max, self.pn_cap, coef_per_pair=(iv[1] + q) ** 2)
            pk = [tuple(p) for p in pk] or None
        else:
            pk = [tuple(p) for p in self.pairs] or None
        self.pairs_used_ = pk if isinstance(pk, list) else ([] if pk is None else "all")
        self.models_ = []
        n = len(X)
        if not self.bags:
            m = self._engine_member(pk, self.seed)
            m.fit(Xt, y, foldid=foldid)
            self.models_.append(m)
        else:
            rng = np.random.default_rng(self.seed + 99)
            for b in range(self.bags):
                idx = []
                for cl in np.unique(yb):                         # stratified subsample, no replacement
                    r = np.flatnonzero(yb == cl)
                    idx.append(rng.choice(r, int(round(self.bag_frac * len(r))), replace=False))
                idx = np.sort(np.concatenate(idx))
                fb = foldid[idx]
                if len(np.unique(fb)) < 2:
                    fb = np.arange(len(idx)) % self.n_inner
                m = self._engine_member(pk, self.seed + 1000 * (b + 1))
                m.fit(Xt.iloc[idx].reset_index(drop=True), y[idx], foldid=fb)
                self.models_.append(m)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _X(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        return self.tf_.transform(X) if self.tf_ else X

    def decision_function(self, X, arm=None):
        Xt = self._X(X)
        out = [m.decision_function(Xt, arm=arm) if isinstance(m, _HierAny) else m.decision_function(Xt)
               for m in self.models_]
        return np.mean(out, axis=0)

    def components(self, X, arm=None):
        """Mean over the bags of the purified components (exact: intercept + sum = decision_function)."""
        Xt = self._X(X)
        acc = {}
        for m in self.models_:
            c = m.components(Xt, arm=arm) if isinstance(m, _HierAny) else m.components(Xt)
            for k, v in c.items():
                acc[k] = acc.get(k, 0.0) + np.asarray(v, float) / len(self.models_)
        return acc


class _HierAny:
    """A comp_hier classifier with access to the arms (indep / hier_1) of the same fit."""

    def __init__(self, m):
        self.m = m

    def fit(self, X, y, foldid=None):
        self.m.fit(X, y, foldid=foldid)
        return self

    def _V(self, arm):
        hp = self.m.model_.hier_path_
        return None if arm is None else hp[arm]["V"]

    def decision_function(self, X, arm=None):
        if arm is None:
            return self.m.decision_function(X)
        e = self.m.model_.decision_function(self.m._prep(X), V=self._V(arm))
        e = np.asarray(e)
        return e[:, 0] if e.ndim == 2 and e.shape[1] == 1 else e

    def components(self, X, arm=None):
        mod = self.m.model_
        if arm is None:
            return self.m.components(X)
        save = mod.V_
        try:
            mod.V_ = self._V(arm)
            return self.m.components(X)
        finally:
            mod.V_ = save


class LinearMember:
    """Member A: L2 logistic regression on numeric (median fill, standardised) + one-hot categorical columns.
    C chosen by the inner fold ids (CV log-loss). Components: one linear (or one-hot) term per original column."""

    GRID = tuple(10.0 ** np.arange(-3, 2.01, 0.5))

    def __init__(self, classes=None):
        self.classes = classes

    def _design(self, X, fit=False):
        X = pd.DataFrame(X).reset_index(drop=True)
        if fit:
            self.spec_ = {}
            for c in X.columns:
                s = X[c]
                if _is_cat(s):
                    lv = list(s.astype(str).value_counts().index[:30])
                    self.spec_[c] = ("cat", lv)
                else:
                    a = s.to_numpy(float)
                    med = float(np.nanmedian(a)) if np.isfinite(a).any() else 0.0
                    a = np.where(np.isnan(a), med, a)
                    self.spec_[c] = ("num", med, float(a.mean()), float(a.std()) or 1.0)
        cols, names = [], []
        for c, sp in self.spec_.items():
            if sp[0] == "cat":
                v = X[c].astype(str).to_numpy()
                for lv in sp[1]:
                    cols.append((v == lv).astype(float))
                    names.append(c)
            else:
                a = X[c].to_numpy(float)
                a = np.where(np.isnan(a), sp[1], a)
                cols.append((a - sp[2]) / sp[3])
                names.append(c)
        return np.column_stack(cols), names

    def fit(self, X, y, foldid):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y)
        if self.classes is None:
            self.classes = list(np.unique(y))
        yb = (y.astype(str) == str(self.classes[1])).astype(int)
        Z, self.names_ = self._design(X, fit=True)
        foldid = np.asarray(foldid)
        cv = {}
        for C in self.GRID:
            tot = 0.0
            for k in np.unique(foldid):
                tr, te = foldid != k, foldid == k
                m = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], yb[tr])
                e = m.decision_function(Z[te])
                tot += deviance(yb[te], e)
            cv[C] = tot
        self.C_ = min(cv, key=cv.get)
        self.cv_ = cv
        self.model_ = LogisticRegression(C=self.C_, max_iter=2000).fit(Z, yb)
        return self

    def decision_function(self, X):
        Z, _ = self._design(X)
        return self.model_.decision_function(Z)

    def components(self, X):
        Z, _ = self._design(X)
        out = {"intercept": float(self.model_.intercept_[0])}
        for j, c in enumerate(self.names_):
            out[c] = out.get(c, 0.0) + Z[:, j] * self.model_.coef_[0, j]
        return out
