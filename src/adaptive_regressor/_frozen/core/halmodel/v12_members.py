r"""Round 12 / v12, stream D: the two new members for every task type (regression, binary, multiclass).

A  LinearV12: ridge (regression) / L2 logistic (binary) / L2 multinomial logistic (multiclass) on the same column
   preprocessing as round12_D's LinearMember: numeric -> median fill + standardise (fit rows); categorical -> one-hot of
   the 30 most frequent fit-row levels (other and unseen levels: all zeros = neutral contribution). The penalty is
   chosen by inner CV on the fit rows (deviance / log-loss / MSE). Components: one term per ORIGINAL column
   (per class for multiclass), exact: intercept + sum = decision_function.
B  AdditiveV12: bs3_psc_pc with max order 1 (mains only, per-component lambda), comp_hier mixin (rho 1). One fit gives
   both arms (indep, hier_1). The arm is chosen by the caller on training-row OOF (rule in report/round12_D.md, v12).
   Rank inputs: OFF (dev: rank_bs3_h vs bs3_h -0.05 %, 11/10 = noise; rule written in the report).
Both members return additive scores: the prediction (regression), the logit (binary), or K logits (multiclass).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .comp_screen import _is_cat

ARMS = ("indep", "hier_1")

# Round 19 speed C: Gram cache for the ridge CV grid (regression only). sklearn's Ridge (dense, n >= p) calls
# _ridge._solve_cholesky(X, y, alpha), which builds A = X'X and X'y on every call. The 11 grid points of one fold
# get the same centred X, so A is the same. The cache keeps A and X'y of the last call and reuses them only if
# the new X and y are equal element by element (np.array_equal). The solve is the same code. Result: bitwise equal
# to the old path (test: halmodel/tests/test_r19C_ridge_cache.py). FAST_RIDGE = False gives the old path.
FAST_RIDGE = True                    # default ON after the real-task test (13 regression tasks bitwise, laptop + Modal, 2026-11-28)


class _RidgeGramCache:
    def __enter__(self):
        from sklearn.linear_model import _ridge as R
        from sklearn.utils.extmath import safe_sparse_dot
        from scipy import linalg
        self._R, self._orig, self._last = R, R._solve_cholesky, None
        self.hits = self.misses = 0

        def solve(X, y, alpha):
            L = self._last
            if (L is not None and isinstance(X, np.ndarray) and L[0].shape == X.shape and L[1].shape == y.shape
                    and L[0].dtype == X.dtype and np.array_equal(L[0], X) and np.array_equal(L[1], y)):
                A, Xy = L[2].copy(), L[3].copy()
                self.hits += 1
            else:
                A = safe_sparse_dot(X.T, X, dense_output=True)
                Xy = safe_sparse_dot(X.T, y, dense_output=True)
                if isinstance(X, np.ndarray):
                    self._last = (X.copy(), np.array(y, copy=True), A.copy(), Xy.copy())
                self.misses += 1
            # from here on: the body of sklearn 1.9.1 _ridge._solve_cholesky, unchanged
            n_features = X.shape[1]
            n_targets = y.shape[1]
            one_alpha = np.array_equal(alpha, len(alpha) * [alpha[0]])
            if one_alpha:
                A.flat[:: n_features + 1] += alpha[0]
                return linalg.solve(A, Xy, assume_a="pos", overwrite_a=True).T
            coefs = np.empty([n_targets, n_features], dtype=X.dtype)
            for coef, target, current_alpha in zip(coefs, Xy.T, alpha):
                A.flat[:: n_features + 1] += current_alpha
                coef[:] = linalg.solve(A, target, assume_a="pos", overwrite_a=False).ravel()
                A.flat[:: n_features + 1] -= current_alpha
            return coefs

        import sklearn
        if sklearn.__version__ == "1.9.1":            # the copied body is from 1.9.1; other versions: old path
            R._solve_cholesky = solve
        return self

    def __exit__(self, *exc):
        self._R._solve_cholesky = self._orig
        self._last = None
        return False


class LinearV12:
    GRID = tuple(10.0 ** np.arange(-3, 2.01, 0.5))       # C (logistic) / 1 / alpha (ridge) grid

    def __init__(self, task, classes=None):
        self.task, self.classes = task, classes

    def _design(self, X, fit=False):
        X = pd.DataFrame(X).reset_index(drop=True)
        if fit:
            self.spec_ = {}
            for c in X.columns:
                s = X[c]
                if _is_cat(s):
                    self.spec_[c] = ("cat", list(s.astype(str).value_counts().index[:30]))
                else:
                    a = s.to_numpy(float)
                    med = float(np.nanmedian(a)) if np.isfinite(a).any() else 0.0
                    a = np.where(np.isnan(a), med, a)
                    sd = float(a.std())
                    self.spec_[c] = ("num", med, float(a.mean()), sd if sd > 0 else 1.0)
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

    def _model(self, C):
        from sklearn.linear_model import LogisticRegression, Ridge
        if self.task == "regression":
            return Ridge(alpha=1.0 / C)
        return LogisticRegression(C=C, max_iter=3000)

    def _loss(self, m, Z, y):
        if self.task == "regression":
            return float(np.sum((m.predict(Z) - y) ** 2))
        from sklearn.metrics import log_loss
        return float(log_loss(y, m.predict_proba(Z), labels=m.classes_) * len(y))

    def _codes(self, y):
        if self.task == "regression":
            return np.asarray(y, float)
        if self.classes is None:
            self.classes = list(np.unique(np.asarray(y).astype(str)))
        lab = np.asarray(y).astype(str)
        return np.array([self.classes.index(v) for v in lab])

    def fit(self, X, y, foldid):
        t0 = time.perf_counter()
        yc = self._codes(y)
        Z, self.names_ = self._design(X, fit=True)
        foldid = np.asarray(foldid)
        self.cv_ = {}
        if self.task == "regression" and FAST_RIDGE:
            # same fits and the same sum order as below; the loops are swapped (fold outer) so that the 11 grid
            # points of a fold reuse one Gram. Each cv_[C] adds its fold losses in the same fold order.
            ks = list(np.unique(foldid))
            loss = {}
            with _RidgeGramCache() as gc:
                for k in ks:
                    tr, te = foldid != k, foldid == k
                    Ztr, ytr, Zte, yte = Z[tr], yc[tr], Z[te], yc[te]
                    for C in self.GRID:
                        m = self._model(C).fit(Ztr, ytr)
                        loss[(C, k)] = self._loss(m, Zte, yte)
            self.gram_cache_ = (gc.hits, gc.misses)
            for C in self.GRID:
                tot = 0.0
                for k in ks:
                    tot += loss[(C, k)]
                self.cv_[C] = tot
        else:
            for C in self.GRID:
                tot = 0.0
                for k in np.unique(foldid):
                    tr, te = foldid != k, foldid == k
                    if self.task != "regression" and len(np.unique(yc[tr])) < len(np.unique(yc)):
                        continue
                    m = self._model(C).fit(Z[tr], yc[tr])
                    tot += self._loss(m, Z[te], yc[te])
                self.cv_[C] = tot
        self.C_ = min(self.cv_, key=self.cv_.get)
        self.model_ = self._model(self.C_).fit(Z, yc)
        self.term_means_ = {}                                     # fit-row mean of each column term (purification)
        W, _ = self._coef()
        for j, c in enumerate(self.names_):
            m = (Z[:, j:j + 1] * W[:, j][None, :]).mean(0)
            m = m[0] if m.shape[0] == 1 else m
            self.term_means_[c] = self.term_means_.get(c, 0.0) + m
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _coef(self):
        m = self.model_
        if self.task == "regression":
            return np.atleast_2d(m.coef_), np.atleast_1d(m.intercept_)
        return m.coef_, m.intercept_                         # binary: (1, p); multiclass: (K, p)

    def decision_function(self, X):
        Z, _ = self._design(X)
        W, b = self._coef()
        e = Z @ W.T + b
        return e[:, 0] if e.shape[1] == 1 else e

    def components(self, X, purified=False):
        """One term per original column. purified=True: each term minus its mean over the fit rows (the mean goes
        to the intercept), so a term has mean 0 under the fit marginal (the convention of halmodel/unseen_posthoc)."""
        Z, _ = self._design(X)
        W, b = self._coef()
        out = {"intercept": b[0] if len(b) == 1 else b}
        for j, c in enumerate(self.names_):
            v = Z[:, j:j + 1] * W[:, j][None, :]
            v = v[:, 0] if v.shape[1] == 1 else v
            out[c] = out.get(c, 0.0) + v
        if purified:
            for c in list(out):
                if c == "intercept":
                    continue
                mu = self.term_means_[c]
                out[c] = out[c] - mu
                out["intercept"] = out["intercept"] + mu
        return out


# Round 19 speed C: the comp_fast "safe" caches (hcache: X'WX per fold weight vector, reused across lambdas;
# fcache: the last Cholesky factor) for the regression E2 fit. round12_O measured them bitwise on CPU
# regression. FAST_ADD = False gives the old engine. Test: runs/r19C_v12_par.py --add-fast-equiv.
FAST_ADD = True                      # default ON after the real-task test (8 regression tasks bitwise, 2026-11-28)
ADD_FAST_OPTS = dict(hcache=True, fcache=True, pred_chunk=0)
# Round 19 speed C, tier-2 study only: extra engine options for E2 (e.g. dict(direct_prec="mixed") with
# device="cuda": fp32 Cholesky preconditioner + fp64 CG, fp64 fallback). Empty = the frozen v14 engine.
ADD_ENGINE_KW = {}
# Round 25 S3 (target C, prototype): multiclass E2 solves the full multinomial Newton / adjoint systems by one
# dense Cholesky in reduced, gauge-fixed coordinates (halmodel/mc_direct25.py) in place of the PCG. Exact solve, but
# NOT bitwise vs the PCG (which stops at its 1e-7 tolerance): tier 2. False = today's code (default).
FAST_ADD_MC = False
_HF = {}


def _hier_mcd_classifier():
    """HierCompClassifier whose multiclass engine has the dense multinomial solve (MCDirectMixin on top)."""
    if "mcd" in _HF:
        return _HF["mcd"]
    from . import comp_hier as CH
    from . import mc_direct25 as MD

    class HierMCDCompClassifier(CH.HierCompClassifier):
        def _fit(self, X, yt, task, foldid):
            t0 = time.perf_counter()
            Xp = self._prep_fit(X)
            self.n_fit_ = len(Xp)
            m = CH.build_engine_hier(self.config, len(Xp), rho=self.rho, seed=self.seed, device=self.device,
                                     cache_gb=self.cache_gb, comp_maxiter=self.comp_maxiter, n_probe=self.n_probe,
                                     verbose=self.verbose, schedule=self.schedule, **(self.engine_kw or {}))
            if task == "multiclass":
                m.__class__ = MD.mcd_class(type(m))
            self.model_ = m
            self.model_.fit(Xp, yt, task=task, foldid=foldid)
            self.fit_seconds_ = time.perf_counter() - t0
            return self

    _HF["mcd"] = HierMCDCompClassifier
    return HierMCDCompClassifier


def _hier_fast_regressor():
    """HierCompRegressor whose engine is built by comp_fast.build_engine_fast (FastDirectMixin under the hier
    mixin). Everything else as comp_hier._HierMixin._fit."""
    if "reg" in _HF:
        return _HF["reg"]
    from . import comp_fast as CF
    from . import comp_hier as CH

    class HierFastCompRegressor(CH.HierCompRegressor):
        def _fit(self, X, yt, task, foldid):
            t0 = time.perf_counter()
            Xp = self._prep_fit(X)
            self.n_fit_ = len(Xp)
            kw = dict(seed=self.seed, device=self.device, cache_gb=self.cache_gb, comp_maxiter=self.comp_maxiter,
                      n_probe=self.n_probe, verbose=self.verbose, schedule=self.schedule, **(self.engine_kw or {}))
            m = CF.build_engine_fast(CH.HIER.get(self.config, self.config), len(Xp), fast_opts=ADD_FAST_OPTS, **kw)
            m.__class__ = CH._hier_class(type(m))
            rho = self.rho
            m.rho_grid, m.onesided_grid, m.fixed_grid = (float(rho),), (), ()
            m.arms, m.select = ("indep", "hier"), f"hier_{rho:g}"
            m.outer_folds, m.keep_rows, m.progress = 5, False, False
            m.hier_path_, m.nested_ = None, None
            self.model_ = m
            self.model_.fit(Xp, yt, task=task, foldid=foldid)
            self.fit_seconds_ = time.perf_counter() - t0
            return self

    _HF["reg"] = HierFastCompRegressor
    return HierFastCompRegressor


class AdditiveV12:
    """bs3_psc_pc mains only + hier mixin (both arms from one fit). task: regression | binary | multiclass."""

    def __init__(self, task, classes=None, config="bs3_psc_pc", device="cpu", seed=0, comp_maxiter=30):
        self.task, self.classes, self.config, self.device, self.seed = task, classes, config, device, seed
        self.comp_maxiter = comp_maxiter

    def fit(self, X, y, foldid):
        from . import comp_hier as CH
        t0 = time.perf_counter()
        kw = dict(device=self.device, cache_gb=0.4, comp_maxiter=self.comp_maxiter, n_probe=0, seed=self.seed,
                  engine_kw=dict(pairs=None, **ADD_ENGINE_KW))
        if self.task == "regression":
            C = _hier_fast_regressor() if FAST_ADD else CH.HierCompRegressor
            self.m_ = C(config=self.config, **kw)
            self.m_.fit(pd.DataFrame(X).reset_index(drop=True), np.asarray(y, float), foldid=np.asarray(foldid))
        else:
            C = _hier_mcd_classifier() if (FAST_ADD_MC and self.task == "multiclass") else CH.HierCompClassifier
            self.m_ = C(config=self.config, classes=self.classes, **kw)
            self.m_.fit(pd.DataFrame(X).reset_index(drop=True), np.asarray(y), foldid=np.asarray(foldid))
        self.m_.config = self.config
        Xd = pd.DataFrame(X)
        self.levels_ = {str(c): set(Xd[c].astype(str).unique()) for c in Xd.columns if _is_cat(Xd[c])}
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _V(self, arm):
        return self.m_.model_.hier_path_[arm]["V"]

    def raw_decision_function(self, X, arm):
        """The engine score (no unseen rule)."""
        e = np.asarray(self.m_.model_.decision_function(self.m_._prep(pd.DataFrame(X).reset_index(drop=True)),
                                                        V=self._V(arm)))
        return e[:, 0] if e.ndim == 2 and e.shape[1] == 1 else e

    def raw_components(self, X, arm):
        """Engine purified components of the arm (no unseen rule)."""
        mod = self.m_.model_
        save = mod.V_
        try:
            mod.V_ = self._V(arm)
            return self.m_.components(pd.DataFrame(X).reset_index(drop=True))
        finally:
            mod.V_ = save

    def components(self, X, arm):
        """Purified components of the arm with the approved unseen-level rule (stream A, halmodel/unseen_neutral.py):
        a component that contains a categorical column with a level not seen in the fit rows is 0 on that row, and the
        row gets an explicit 'unseen:<c>' label with value 0."""
        X = pd.DataFrame(X).reset_index(drop=True)
        mod = self.m_.model_
        save = mod.V_
        try:
            mod.V_ = self._V(arm)
            comps = self.m_.components(X)
        finally:
            mod.V_ = save
        if not hasattr(self, "levels_"):
            return comps
        un = {}
        for c, lv in self.levels_.items():
            if c in X.columns:
                m = ~X[c].astype(str).isin(lv).to_numpy()
                if m.any():
                    un[c] = m
        if not un:
            return comps
        out = {}
        for k, v in comps.items():
            if k == "intercept":
                out[k] = v
                continue
            v = np.array(v, dtype=np.float64, copy=True)
            parts = set(str(k).split(":"))
            for c, m in un.items():
                if c in parts or c.replace(":", "_") in parts:
                    v[m] = 0.0
            out[k] = v
        shape = np.shape(next(v for k, v in out.items() if k != "intercept"))
        for c in un:
            out[f"unseen:{c}"] = np.zeros(shape)
        return out

    def decision_function(self, X, arm):
        """DEFINED as intercept + sum of the (unseen-rule) components: prediction and explanation agree exactly."""
        c = self.components(X, arm)
        return np.asarray(c["intercept"], float) + sum(np.asarray(v, float) for k, v in c.items() if k != "intercept")


def neutral_scores(member, Xfit_levels_X, X, arm=None):
    """(raw score, neutral score, per-row ';'-joined unseen variables) on rows X, with the unseen sets of
    halmodel/unseen_posthoc.unseen_sets(Xfit, X) and its neutral_from_components on PURIFIED components."""
    from . import unseen_posthoc as UP
    X = pd.DataFrame(X).reset_index(drop=True)
    U = UP.unseen_sets(Xfit_levels_X, X)
    if isinstance(member, AdditiveV12):
        raw = np.asarray(member.raw_decision_function(X, arm), float)
        comps = member.raw_components(X, arm)
    else:
        raw = np.asarray(member.decision_function(X), float)
        comps = member.components(X, purified=True)
    names = [k for k in comps if k != "intercept"]
    vals = np.stack([np.asarray(comps[k], float) for k in names])
    neu, changed, rawc = UP.neutral_from_components(names, vals, comps["intercept"], U)
    return raw, neu, np.array([";".join(sorted(u)) for u in U]), float(np.max(np.abs(rawc - raw))) if len(raw) else 0.0


def additivity_gap(member, X, **kw):
    """max |intercept + sum of components - decision_function| on rows X (the exact-decomposition check)."""
    s = np.asarray(member.decision_function(X, **kw), float)
    c = member.components(X, **kw)
    tot = np.asarray(c["intercept"], float) + sum(np.asarray(v, float) for k, v in c.items() if k != "intercept")
    return float(np.max(np.abs(tot - s))) if s.size else 0.0
