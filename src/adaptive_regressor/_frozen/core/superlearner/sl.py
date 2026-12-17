"""HALSuperLearner: a stacked library of HAL fits.

Fit (nested CV, training split only):
  1. Split the training data into V folds (`cv_folds`, `seed`).
  2. For each fold v and each member m: fit m on the other folds. Predict fold v.
     Each member runs its own internal CV inside the rows it gets. So this is nested CV.
     The result is the out-of-fold matrix Z (n x M).
  3. Fit convex meta weights on Z only.
  4. Re-fit each member on all training rows. Predict with these fits and the weights.
The outer test split never enters fit(). The fit log records the rows of every member fit.

CV scores: a member's CV score is its score on Z. The SL CV score refits the meta
weights on V-1 folds of Z and scores the held-out fold ("meta-level CV").

Rules: a convex mix of HALs is a sum of rules (exact for regression and for logit
stacking). rules() merges the identical terms (same variables, knots and smoothness)
and scales each by the member weight.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from . import basis as B
from . import l1path as L1
from . import meta as MT
from .library import DEFAULT_LIBRARY


# ------------------------------------------------------------------ backends
def resolve_backend(backend):
    """Return (RegressorClass, ClassifierClass, label)."""
    if isinstance(backend, tuple):
        return backend[0], backend[1], getattr(backend[0], "__name__", "custom")
    if backend in ("auto", "halmodel"):
        try:
            from halmodel.estimator import HALClassifier, HALRegressor
            return HALRegressor, HALClassifier, "halmodel"
        except Exception:
            if backend == "halmodel":
                raise
    from .mock import MockHALClassifier, MockHALRegressor
    return MockHALRegressor, MockHALClassifier, "mock"


def _member_kwargs(cfg):
    return {k: v for k, v in cfg.items() if k not in ("name", "bag")}


def _resample(cfg, n):
    bag = cfg.get("bag")
    if not bag:
        return np.arange(n)
    rng = np.random.default_rng(bag.get("seed", 0))
    if bag["kind"] == "bootstrap":
        return np.sort(rng.integers(0, n, n))
    if bag["kind"] == "subsample":
        return np.sort(rng.choice(n, int(round(bag.get("frac", 0.8) * n)), replace=False))
    raise ValueError(bag["kind"])


def _member_outputs(est, X, is_clf):
    """Return (prediction, logit). Prediction is P(y=1) for binary."""
    if not is_clf:
        return np.asarray(est.predict(X), float), None
    p = np.asarray(est.predict_proba(X))[:, 1]
    if hasattr(est, "decision_function") and getattr(est, "loss", "logistic") == "logistic":
        return p, np.asarray(est.decision_function(X), float)
    return p, MT.logit(p)


def _fit_job(v, j, cfg, Xtr, ytr, Xva, cls, est_kwargs, is_clf, keep):
    """Fit one member on Xtr. Predict Xva. Return the outputs and the rows used."""
    t0 = time.perf_counter()
    rows = _resample(cfg, len(Xtr))
    est = cls(**_member_kwargs(cfg), **est_kwargs)
    est.fit(Xtr.iloc[rows], ytr[rows])
    out = dict(v=v, j=j, rows=Xtr.index[rows].to_numpy(), n_terms=int(est.n_terms_),
               rules=est.rules(), seconds=time.perf_counter() - t0)
    if Xva is not None:
        out["pred"], out["logit"] = _member_outputs(est, Xva, is_clf)
        out["pred_rows"] = Xva.index.to_numpy()
    if keep or hasattr(est, "transform_original"):
        out["est"] = est            # Fold fits: kept only to evaluate terms, then dropped.
    return out


def _rules_intercept(df, est=None):
    hit = df[df["term"] == B.INTERCEPT]
    if len(hit):
        return float(hit["coefficient"].iloc[0])
    return float(getattr(est, "intercept_", 0.0))


# ------------------------------------------------------------------ main class
class HALSuperLearner:
    """Stacked library of HAL fits. See the module docstring.

    oof: "nested" (default) = V-fold refits of every member (the Z matrix is fully nested).
         "internal" = fit each member once; Z holds the member's own internal-CV OOF
         predictions at its selected lambda. It is about V+1 times faster. It uses only
         training rows, but Z is slightly optimistic (lambda was chosen on the same folds).
         Bag members are dropped in this mode (a resample has no full OOF vector).
    meta: "auto" | "nnls" | "prob" | "logit" | "logistic" (= "logit").
      Regression always uses "nnls" (convex NNLS). Binary "auto" picks the
      lower meta-level CV log-loss of "prob" and "logit".
    """

    def __init__(self, library=None, meta="auto", cv_folds=5, seed=0, task="auto", backend="auto",
                 n_jobs=1, est_kwargs=None, compact_max_terms=50, relaxed=True, n_relaxed_lambda=40,
                 oof="nested", verbose=0):
        self.library = library
        self.meta = meta
        self.cv_folds = cv_folds
        self.seed = seed
        self.task = task
        self.backend = backend
        self.n_jobs = n_jobs
        self.est_kwargs = est_kwargs
        self.compact_max_terms = compact_max_terms
        self.relaxed = relaxed
        self.n_relaxed_lambda = n_relaxed_lambda
        self.oof = oof
        self.verbose = verbose

    # ---------- helpers ----------
    def _log(self, *a):
        if self.verbose:
            print("[HALSL]", *a, flush=True)

    def _risk(self, y, p):
        if self.is_clf_:
            return MT._logloss(y, p)
        return float(np.mean((y - p) ** 2))

    def _score(self, y, p):
        """Task metric: RMSE (regression) or ROC-AUC (binary)."""
        if self.is_clf_:
            return float(roc_auc_score(y, p))
        return float(np.sqrt(np.mean((y - p) ** 2)))

    def _Zk(self, kind, Zp, Zl):
        return Zl if kind == "logit" else Zp

    def _meta_cv(self, kind, Zp, Zl, y, cols):
        """Meta-level CV: refit the weights on V-1 folds of Z. Predict the held-out fold."""
        Z = self._Zk(kind, Zp, Zl)[:, cols]
        pred = np.zeros(len(y))
        for tr, va in self.folds_:
            w = MT.fit_convex(kind, Z[tr], y[tr])
            pred[va] = MT.combine(kind, Z[va], w)
        return pred

    # ---------- fit ----------
    def fit(self, X, y):
        t0 = time.perf_counter()
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=[f"x{i}" for i in range(np.asarray(X).shape[1])])
        # Use a positional index. Then the fit log holds positions 0..n-1 in the data given to fit.
        self.input_index_ = X.index.to_numpy().copy()
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        lib = list(self.library if self.library is not None else DEFAULT_LIBRARY)
        if self.oof == "internal":
            lib = [c for c in lib if not c.get("bag")]
        self.library_ = lib
        reg_cls, clf_cls, self.backend_ = resolve_backend(self.backend)
        task = self.task
        if task == "auto":
            task = "binary" if (y.dtype.kind in "OUSb" or len(np.unique(y)) == 2) else "regression"
        self.task_ = task
        self.is_clf_ = task == "binary"
        if self.is_clf_:
            self.classes_ = np.unique(y)
            if len(self.classes_) != 2:
                raise ValueError("HALSuperLearner supports regression and binary tasks.")
            y01 = (y == self.classes_[1]).astype(float)
        else:
            y01 = y.astype(float)
        self.y_train_ = y01
        cls = clf_cls if self.is_clf_ else reg_cls
        kw = dict(self.est_kwargs or {})
        self.fill_ = B.fill_values(X)

        n, M = len(X), len(lib)
        splitter = (StratifiedKFold(self.cv_folds, shuffle=True, random_state=self.seed) if self.is_clf_
                    else KFold(self.cv_folds, shuffle=True, random_state=self.seed))
        self.folds_ = list(splitter.split(X, y01))

        # Jobs: (fold, member) for the OOF matrix, then (full, member) for the final fits.
        jobs = []
        for v, (tr, va) in enumerate(self.folds_ if self.oof == "nested" else []):
            for j, cfg in enumerate(lib):
                jobs.append((v, j, cfg, X.iloc[tr], y01[tr] if self.is_clf_ else y[tr].astype(float),
                             X.iloc[va], cls, kw, self.is_clf_, False))
        for j, cfg in enumerate(lib):
            jobs.append((-1, j, cfg, X, y01, None, cls, kw, self.is_clf_, True))
        self._log(f"{len(jobs)} member fits, backend={self.backend_}, n_jobs={self.n_jobs}")
        outs = Parallel(n_jobs=self.n_jobs, verbose=10 if self.verbose > 1 else 0)(
            delayed(_fit_job)(*jb) for jb in jobs)

        Zp = np.full((n, M), np.nan)
        Zl = np.full((n, M), np.nan) if self.is_clf_ else None
        self.members_ = [None] * M
        self.fold_rules_ = {}
        self.fit_log_ = []
        fold_est = {}
        for o in outs:
            self.fit_log_.append(dict(fold=o["v"], member=o["j"], fit_rows=o["rows"],
                                      pred_rows=o.get("pred_rows"), seconds=o["seconds"]))
            if o["v"] < 0:
                self.members_[o["j"]] = o["est"]
            else:
                if "est" in o:
                    fold_est.setdefault(o["v"], {})[o["j"]] = o["est"]
                va = self.folds_[o["v"]][1]
                Zp[va, o["j"]] = o["pred"]
                if self.is_clf_:
                    Zl[va, o["j"]] = o["logit"]
                self.fold_rules_[(o["v"], o["j"])] = o["rules"]
        if self.oof == "internal":
            for j, est in enumerate(self.members_):
                _, P = est.oof_predictions()
                i = getattr(est, "lambda_index_", getattr(est, "index_", None))
                Zp[:, j] = P[:, i]
                if self.is_clf_:
                    Zl[:, j] = MT.logit(Zp[:, j])
                for v in range(len(self.folds_)):
                    self.fold_rules_[(v, j)] = est.rules()
                    fold_est.setdefault(v, {})[j] = est
        assert not np.isnan(Zp).any(), "every row needs one OOF prediction per member"
        self.Z_, self.Z_logit_ = Zp, Zl
        self.member_names_ = [c["name"] for c in lib]
        self.member_n_terms_ = np.array([m.n_terms_ for m in self.members_])
        self.ref_ = self._pick_ref(dict(enumerate(self.members_)))

        # Member CV scores on Z (the members ARE the candidate estimators).
        self.member_cv_risk_ = np.array([self._risk(y01, Zp[:, j]) for j in range(M)])
        self.member_cv_score_ = np.array([self._score(y01, Zp[:, j]) for j in range(M)])
        self.discrete_index_ = int(np.argmin(self.member_cv_risk_))
        self.discrete_name_ = self.member_names_[self.discrete_index_]

        # Meta weights.
        kinds = ["prob", "logit"] if self.is_clf_ else ["nnls"]
        req = {"logistic": "logit"}.get(self.meta, self.meta)
        if req != "auto":
            if req not in kinds:
                raise ValueError(f"meta={self.meta!r} does not fit task {task}")
            kinds = [req]
        allc = np.arange(M)
        self.meta_results_ = {}
        for k in kinds:
            w = MT.fit_convex(k, self._Zk(k, Zp, Zl), y01)
            p = self._meta_cv(k, Zp, Zl, y01, allc)
            self.meta_results_[k] = dict(weights=w, cv_risk=self._risk(y01, p), cv_score=self._score(y01, p))
        self.meta_kind_ = min(self.meta_results_, key=lambda k: self.meta_results_[k]["cv_risk"])
        self.weights_ = self.meta_results_[self.meta_kind_]["weights"]

        # Compact SL (a): restrict the weights to members with <= compact_max_terms terms.
        small = np.flatnonzero(self.member_n_terms_ <= self.compact_max_terms)
        self.compact_members_ = small
        if len(small):
            k = self.meta_kind_
            ws = MT.fit_convex(k, self._Zk(k, Zp, Zl)[:, small], y01)
            w_full = np.zeros(M)
            w_full[small] = ws
            p = self._meta_cv(k, Zp, Zl, y01, small)
            self.compact_weights_ = w_full
            self.compact_cv_ = dict(cv_risk=self._risk(y01, p), cv_score=self._score(y01, p))
        else:
            self.compact_weights_ = None
            self.compact_cv_ = None

        # Compact SL (b): relaxed merge. Re-fit an L1 path on the union of selected terms.
        self.relaxed_ = self._fit_relaxed(X, y01, fold_est) if self.relaxed else None
        del fold_est

        self.compact_choice_ = self._choose_compact()
        self.cv_table_ = self._cv_table()
        self.n_terms_ = int(len(self._merged("sl")[1]))
        # Check the merged rules against the SL on the training rows (bags can make them inexact).
        self.rules_check_ = {}
        for v in ("sl", "discrete"):
            r = self.rules(which=v)
            if r.attrs["exact"]:
                self.rules_check_[v] = float(np.max(np.abs(self.predict_from_rules(X, r) -
                                                           self._predict_raw(X, v))))
        self.fit_seconds_ = time.perf_counter() - t0
        self._log(f"done in {self.fit_seconds_:.1f}s; meta={self.meta_kind_}; n_terms={self.n_terms_}")
        return self

    def _choose_compact(self):
        """Pick the compact SL (merged terms <= compact_max_terms) with the lowest CV risk.

        Candidates: the relaxed merge (only when its CV is honest); the restricted-weight SL if its merged rules fit
        the cap; the best single member that fits the cap.
        """
        cap, cands = self.compact_max_terms, []
        # In "internal" mode the relaxed CV is optimistic (all rows chose its terms). Then leave it out.
        if self.relaxed_ is not None and self.relaxed_["cv_honest"]:
            cands.append(("compact_relaxed", self.relaxed_["cv_risk"], self.relaxed_["n_terms"]))
        if self.compact_weights_ is not None:
            nt = len(self._merged("compact_restricted")[1])
            if nt <= cap:
                cands.append(("compact_restricted", self.compact_cv_["cv_risk"], nt))
        small = np.flatnonzero(self.member_n_terms_ <= cap)
        if len(small):
            j = int(small[np.argmin(self.member_cv_risk_[small])])
            cands.append((f"member:{j}", float(self.member_cv_risk_[j]), int(self.member_n_terms_[j])))
        if not cands:
            return None
        name, risk, nt = min(cands, key=lambda c: c[1])
        return dict(which=name, cv_risk=float(risk), n_terms=int(nt), candidates=cands)

    # ---------- term evaluation ----------
    def _pick_ref(self, ests):
        """Pick the estimator whose preprocessing defines the term values.

        With halmodel, terms read the preprocessed columns in original units, clipped to
        the training range (transform_original). Prefer a member with no bag and
        smoothness >= 1 (its columns are clipped; clipping does not change the s = 0 terms
        whose knots lie inside the training range). The mock has no such method: then the
        raw columns plus the training medians define the terms.
        """
        cands = [(j, e) for j, e in sorted(ests.items()) if hasattr(e, "transform_original")]
        if not cands:
            return None
        nobag = [(j, e) for j, e in cands if not self.library_[j].get("bag")]
        pool = nobag or cands
        s1 = [e for j, e in pool if int(getattr(e, "smoothness", 0)) >= 1]
        return s1[0] if s1 else pool[0][1]

    def _design(self, X, keys, ref=None, fill=None):
        """Return the (n, len(keys)) term matrix of X."""
        X = X.reset_index(drop=True)
        if ref is not None:
            return B.term_matrix(ref.transform_original(X), keys, {})
        return B.term_matrix(X, keys, self.fill_ if fill is None else fill)

    # ---------- relaxed merge ----------
    def _union_keys(self, rules_list):
        keys = []
        for df in rules_list:
            keys += B.keys_from_rules(df)
        return list(dict.fromkeys(keys))

    def _refit(self, Ztr, y, act):
        """Unpenalized refit on the active columns (tiny ridge for stability). Return (b0, beta)."""
        n = len(y)
        A = np.column_stack([np.ones(n), Ztr[:, act]])
        R = np.eye(A.shape[1]) * (1e-6 if not self.is_clf_ else 1e-3) * n
        R[0, 0] = 0.0                                  # No ridge on the intercept.
        if not self.is_clf_:
            th = np.linalg.solve(A.T @ A + R, A.T @ y)
        else:
            th = np.zeros(A.shape[1])
            pbar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            th[0] = np.log(pbar / (1 - pbar))
            for _ in range(50):                        # Newton steps on ridge log-loss.
                p = MT.expit(A @ th)
                g = A.T @ (p - y) + R @ th
                H = (A * (p * (1 - p))[:, None]).T @ A + R
                step = np.linalg.solve(H, g)
                th -= step
                if np.abs(step).max() < 1e-9:
                    break
        return th[0], th[1:]

    def _relaxed_path(self, Ztr, ytr, fr, gammas):
        """L1 path, then the relaxed blend b = g * b_lasso + (1 - g) * b_refit on each support.

        Return coefs (p, L, G), b0 (L, G).
        """
        path = L1.logistic_path if self.is_clf_ else L1.squared_path
        coefs, b0 = path(Ztr, ytr, L1.lambda_max(Ztr, ytr) * fr)
        C = np.zeros(coefs.shape + (len(gammas),))
        b = np.zeros((len(fr), len(gammas)))
        for i in range(len(fr)):
            act = np.flatnonzero(coefs[:, i])
            if len(act) and len(act) <= self.compact_max_terms:
                r0, rb = self._refit(Ztr, ytr, act)
            else:
                r0, rb = b0[i], coefs[act, i]
            for g, gam in enumerate(gammas):
                C[act, i, g] = gam * coefs[act, i] + (1 - gam) * rb
                b[i, g] = gam * b0[i] + (1 - gam) * r0
        return C, b

    def _fit_relaxed(self, X, y, fold_est):
        """Relaxed merge (relaxed lasso on the union of member terms), with honest CV.

        Term pools: "weighted" = members with SL weight > 0; "all" = every member.
        For fold v, the pool comes from the fold-v member fits only, so the held-out
        rows never choose the terms. Lambda is a fraction of each fold's lambda_max.
        gamma = 1 is the plain lasso; gamma = 0 refits the support without penalty.
        Pick (pool, lambda, gamma) by pooled CV risk, among the lambdas with
        <= compact_max_terms terms in every fold.
        """
        fr = np.logspace(0, -2 if self.is_clf_ else -3, self.n_relaxed_lambda)
        gammas = np.array([0.0, 0.25, 0.5, 1.0])
        link = MT.expit if self.is_clf_ else (lambda z: z)
        n, M = len(y), len(self.members_)
        pools = {"weighted": np.flatnonzero(self.weights_ > 0), "all": np.arange(M)}
        best = None
        for pname, members in pools.items():
            oof = np.zeros((n, len(fr), len(gammas)))
            nnz_fold = np.zeros((len(self.folds_), len(fr)), int)
            for v, (tr, va) in enumerate(self.folds_):
                keys = self._union_keys([self.fold_rules_[(v, j)] for j in members])
                if not keys:
                    oof[va] = y[tr].mean()               # No terms: predict the fold mean.
                    continue
                fill = B.fill_values(X.iloc[tr])
                ref = self._pick_ref(fold_est.get(v, {}))
                Btr, Bva = self._design(X.iloc[tr], keys, ref, fill), self._design(X.iloc[va], keys, ref, fill)
                mu, sd = Btr.mean(0), Btr.std(0)
                sd[sd < 1e-12] = 1.0
                Ztr, Zva = (Btr - mu) / sd, (Bva - mu) / sd
                C, b = self._relaxed_path(Ztr, y[tr], fr, gammas)
                oof[va] = link(b[None] + np.einsum("np,plg->nlg", Zva, C))
                nnz_fold[v] = (C[:, :, -1] != 0).sum(0)
            ok = np.flatnonzero(nnz_fold.max(0) <= self.compact_max_terms)
            for i in ok:
                for g in range(len(gammas)):
                    r = self._risk(y, oof[:, i, g])
                    if best is None or r < best["cv_risk"]:
                        best = dict(pool=pname, i=int(i), g=g, cv_risk=r,
                                    cv_score=self._score(y, oof[:, i, g]))
        # Final fit on all training rows with the pool of the full member fits.
        keys = self._union_keys([self.members_[j].rules() for j in pools[best["pool"]]])
        Btr = self._design(X, keys, self.ref_)
        mu, sd = Btr.mean(0), Btr.std(0)
        sd[sd < 1e-12] = 1.0
        C, b0 = self._relaxed_path((Btr - mu) / sd, y, fr, gammas)
        nnz = (C[:, :, -1] != 0).sum(0)
        i, g = best["i"], best["g"]
        while i > 0 and nnz[i] > self.compact_max_terms:
            i -= 1                                   # Move to a larger lambda until the cap holds.
        beta = C[:, i, g] / sd
        b = float(b0[i, g] - beta @ mu)
        nz = np.flatnonzero(beta)
        return dict(keys=[keys[t] for t in nz], coef=beta[nz], intercept=b, n_terms=len(nz),
                    lambda_fraction=float(fr[i]), gamma=float(gammas[g]), pool=best["pool"],
                    union_size=len(keys), cv_risk=float(best["cv_risk"]), cv_score=float(best["cv_score"]),
                    cv_honest=self.oof == "nested")

    # ---------- predict ----------
    def _member_matrix(self, X, idx):
        Zp = np.zeros((len(X), len(self.members_)))
        Zl = np.zeros_like(Zp) if self.is_clf_ else None
        for j in idx:
            p, l = _member_outputs(self.members_[j], X, self.is_clf_)
            Zp[:, j] = p
            if self.is_clf_:
                Zl[:, j] = l
        return Zp, Zl

    def _predict_raw(self, X, which="sl"):
        """Return the regression prediction or P(y=1)."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=[f"x{i}" for i in range(np.asarray(X).shape[1])])
        X = X.reset_index(drop=True)
        if which == "compact":
            which = self.compact_choice_["which"]
        if which == "compact_relaxed":
            r = self.relaxed_
            eta = r["intercept"] + self._design(X, r["keys"], self.ref_) @ r["coef"]
            return MT.expit(eta) if self.is_clf_ else eta
        if which == "discrete":
            w = np.eye(len(self.members_))[self.discrete_index_]
            kind = "logit" if self.is_clf_ else "nnls"
        elif which == "sl":
            w, kind = self.weights_, self.meta_kind_
        elif which == "compact_restricted":
            w, kind = self.compact_weights_, self.meta_kind_
        elif which.startswith("member:"):
            w = np.eye(len(self.members_))[int(which.split(":")[1])]
            kind = "logit" if self.is_clf_ else "nnls"
        else:
            raise ValueError(which)
        idx = np.flatnonzero(w)
        Zp, Zl = self._member_matrix(X, idx)
        return MT.combine(kind, self._Zk(kind, Zp, Zl), w)

    def predict(self, X, which="sl"):
        p = self._predict_raw(X, which)
        if self.is_clf_:
            return self.classes_[(p >= 0.5).astype(int)]
        return p

    def predict_proba(self, X, which="sl"):
        if not self.is_clf_:
            raise AttributeError("predict_proba needs a binary task")
        p = self._predict_raw(X, which)
        return np.column_stack([1 - p, p])

    def member_predictions(self, X):
        """Return an (n, M) matrix of member predictions (P(y=1) for binary)."""
        X = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else X
        return self._member_matrix(X, range(len(self.members_)))[0]

    # ---------- rules ----------
    def _merged(self, which="sl"):
        """Return (intercept, {key: coef}, {key: [member names]}, exact flag)."""
        if which == "compact_relaxed":
            r = self.relaxed_
            return r["intercept"], dict(zip(r["keys"], r["coef"])), {k: ["relaxed"] for k in r["keys"]}, True
        if which == "sl":
            w, exact = self.weights_, self.meta_kind_ in ("nnls", "logit")
        elif which == "compact_restricted":
            w, exact = self.compact_weights_, self.meta_kind_ in ("nnls", "logit")
        elif which == "discrete":
            w, exact = np.eye(len(self.members_))[self.discrete_index_], True
        elif which.startswith("member:"):
            w, exact = np.eye(len(self.members_))[int(which.split(":")[1])], True
        else:
            raise ValueError(which)
        b0, coef, who = 0.0, {}, {}
        for j in np.flatnonzero(w):
            df = self.members_[j].rules()
            b0 += w[j] * _rules_intercept(df, self.members_[j])
            for _, r in df[df["term"] != B.INTERCEPT].iterrows():
                k = B.canon_key(r["variables"], r["thresholds"], r["smoothness"])
                coef[k] = coef.get(k, 0.0) + w[j] * float(r["coefficient"])
                who.setdefault(k, []).append(self.member_names_[j])
        coef = {k: c for k, c in coef.items() if c != 0.0}
        return b0, coef, who, exact

    def rules(self, X=None, which="sl") -> pd.DataFrame:
        """Merged rules of one variant ("sl", "discrete", "compact_restricted", "compact_relaxed").

        Each row is one unique term (variables, knots, smoothness). Its coefficient is
        the weighted sum over members. For binary tasks the scale is the logit.
        The merge is exact for nnls and logit stacking. For "prob" stacking the SL is a
        mix of sigmoids; the merged logit rules are then an approximation (exact=False).
        If X is given, support_share and contribution use X (pass training data).
        """
        if which == "compact":
            which = self.compact_choice_["which"]
        b0, coef, who, exact = self._merged(which)
        keys = list(coef)
        rows = [dict(term=B.INTERCEPT, variables=(), thresholds=(), smoothness=-1, coefficient=b0,
                     n_members=len(np.flatnonzero(self.weights_)), members="", support_share=1.0,
                     contribution=np.nan)]
        Bm = self._design(X, keys, self.ref_) if X is not None else None
        for i, k in enumerate(keys):
            v, t, s = k
            rows.append(dict(term=B.term_label(k), variables=v, thresholds=t, smoothness=s,
                             coefficient=coef[k], n_members=len(who[k]), members=",".join(who[k]),
                             support_share=float((Bm[:, i] != 0).mean()) if Bm is not None else np.nan,
                             contribution=float(np.mean(np.abs(coef[k] * Bm[:, i]))) if Bm is not None
                             else np.nan))
        df = pd.DataFrame(rows)
        df.attrs["exact"] = exact
        df.attrs["scale"] = "logit" if self.is_clf_ else "response"
        if X is not None:
            df = pd.concat([df.iloc[:1], df.iloc[1:].sort_values("contribution", ascending=False)])
        return df.reset_index(drop=True)

    def predict_from_rules(self, X, rules_df):
        """Evaluate a rules table: intercept + sum coef * term. Return response or P(y=1)."""
        X = X.reset_index(drop=True)
        b0 = _rules_intercept(rules_df)
        body = rules_df[rules_df["term"] != B.INTERCEPT]
        eta = b0 + self._design(X, B.keys_from_rules(body), self.ref_) @ body["coefficient"].to_numpy(float)
        return MT.expit(eta) if self.is_clf_ else eta

    def n_terms_by_variant(self):
        out = {v: len(self._merged(v)[1]) for v in ("sl", "discrete")}
        if self.compact_weights_ is not None:
            out["compact_restricted"] = len(self._merged("compact_restricted")[1])
        if self.relaxed_ is not None:
            out["compact_relaxed"] = self.relaxed_["n_terms"]
        out["sum_over_members_with_weight"] = int(self.member_n_terms_[self.weights_ > 0].sum())
        return out

    # ---------- reporting ----------
    def _cv_table(self):
        rows = []
        for j, nm in enumerate(self.member_names_):
            rows.append(dict(model=nm, kind="member", weight=float(self.weights_[j]),
                             n_terms=int(self.member_n_terms_[j]), cv_risk=self.member_cv_risk_[j],
                             cv_score=self.member_cv_score_[j]))
        rows.append(dict(model=f"discrete_SL({self.discrete_name_})", kind="discrete", weight=np.nan,
                         n_terms=int(self.member_n_terms_[self.discrete_index_]),
                         cv_risk=self.member_cv_risk_[self.discrete_index_],
                         cv_score=self.member_cv_score_[self.discrete_index_]))
        for k, r in self.meta_results_.items():
            rows.append(dict(model=f"SL[{k}]", kind="sl", weight=np.nan, n_terms=np.nan,
                             cv_risk=r["cv_risk"], cv_score=r["cv_score"]))
        if self.compact_cv_ is not None:
            rows.append(dict(model="compact_SL_restricted", kind="compact", weight=np.nan, n_terms=np.nan,
                             **self.compact_cv_))
        if self.relaxed_ is not None:
            rows.append(dict(model="compact_SL_relaxed", kind="compact", weight=np.nan,
                             n_terms=self.relaxed_["n_terms"], cv_risk=self.relaxed_["cv_risk"],
                             cv_score=self.relaxed_["cv_score"]))
        return pd.DataFrame(rows)
