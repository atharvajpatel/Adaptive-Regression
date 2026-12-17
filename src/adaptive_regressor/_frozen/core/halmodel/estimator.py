"""HALRegressor and HALClassifier (sklearn style) on our exact HAL solvers.

Data flow in fit(X, y) (X, y are the TRAINING rows only; nothing else is passed in):
  1. Preprocessor.fit_transform(X, y)        -> Z (original units), statistics from X, y only.
  2. Basis input: Z (smoothness 0) or the [0,1] scaling of Z (smoothness 1, 2).
  3. Knots from the training basis input.
  4. Internal K-fold CV on the training rows: one Problem per fold (its training rows) and one for
     all rows. All problems run the same lambda grid in lock step; every lambda of every problem is
     KKT-certified on the whole dictionary (path.py).
  5. lambda by the rule (cv_min, 1se, max_terms:N) from the out-of-fold loss.
  6. The full-data model at that lambda; a from-scratch KKT check gives kkt_ratio_.
predict / predict_proba / path_predictions / components only read the fitted state.
"""
import time
from math import comb

import numba
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from . import rules as R
from .basis import Basis, lattice_knots, quantile_knots
from .path import Problem, _sigmoid, logistic_loss
from .preprocess import Preprocessor

TASK_BUDGET = 4e9        # max (screen tasks x rows) per engine pass that "auto" accepts

# Round 19 stream S fast paths (report/round19_speed_S.md). All False = the original code path.
#   blas1: BLAS / LAPACK use 1 thread inside the fit; numba engines keep n_threads. The working-set
#          GEMMs are small, so more BLAS threads only add overhead.
#   batch_screen: the full problem and the CV-fold problems run in lock step, and one engine pass
#          screens all of them (order-0 Fenwick engine only; other engines fall back to one pass each).
#   par_problems: the full problem and the K fold problems of one lambda run in a thread pool. Each
#          problem is solved by the same code on its own state, so the numbers do not change. Engine
#          passes (numba parallel kernels) run one at a time under a lock.
#   det_ties (round 21, report/round21_HAL.md): deterministic tie-breaking. The working set is kept in a
#          fixed key order, twin columns keep the smallest key, the order-0 violator cut is by (-|g|, id),
#          and BLAS / LAPACK use 1 thread inside the fit (thread-count-independent reductions; numba
#          engines keep n_threads, their sums do not depend on it). The fit is then the same at any
#          n_threads. It is a different (equally certified) solution from the original when ties exist.
#   det_round (round 21, stream E variant; only with det_ties): the order-0 violator cut rounds |g| down to
#          1e-12 of the largest |g| before the column id decides.
#   det_twin (round 21; only with det_ties): twin representative. "min" = the smallest key; "mid" = the
#          lower median key of the twin class (for 1[x >= u] twins: the middle knot of the gap).
FAST = {"blas1": False, "batch_screen": False, "par_problems": False, "det_ties": False, "det_round": False,
        "det_twin": "min"}

# Round 25 S3: the release set of HAL speed flags (report/round25_S3.md). With these three flags the fit at any
# n_threads is BITWISE the original code at n_threads = 1 (round 19 S / V, round 21 HAL, round 25 S3 re-check).
# It is NOT bitwise the original at n_threads > 1 for order-0 regression (non-unique LASSO solutions; BLAS
# thread dependence of the original). Use release_fast() in a release fit; the global defaults stay off.
RELEASE_FAST = {"blas1": True, "batch_screen": True, "par_problems": True}
# Modal guard: par_problems ALONE segfaulted on Modal CPU (rc -11, round 19 V). Inside the bundle (with
# batch_screen) it ran clean. The guard runs par_problems only together with batch_screen. Set
# PAR_ALONE_OK = True to run par_problems alone (debug only). Numbers do not change either way.
PAR_ALONE_OK = False


def _use_pool():
    """True when the problem thread pool may run (Modal segfault guard, round 25 S3)."""
    if not FAST["par_problems"]:
        return False
    if FAST["batch_screen"] or PAR_ALONE_OK:
        return True
    import warnings
    warnings.warn("HAL FAST['par_problems'] without batch_screen is disabled (Modal segfault, round 19 V); "
                  "the problems run one by one (same numbers)", RuntimeWarning, stacklevel=3)
    return False


class release_fast:
    """Context manager: the HAL release speed flags (RELEASE_FAST) inside the block, the old flags after it.
    Example: with release_fast(): est.fit(X, y). det_ties / det_round / det_twin are not changed."""

    def __init__(self, flags=None):
        self.flags = dict(RELEASE_FAST if flags is None else flags)
        self.old = None

    def __enter__(self):
        self.old = dict(FAST)
        FAST.update(self.flags)
        return FAST

    def __exit__(self, *exc):
        FAST.clear()
        FAST.update(self.old)
        return False


class _LockedEngine:
    """Engine proxy: one engine pass at a time (numba parallel kernels are not re-entrant)."""

    def __init__(self, inner, lock):
        self.inner = inner
        self.lock = lock
        self.name = inner.name

    def screen(self, *a, **k):
        with self.lock:
            return self.inner.screen(*a, **k)

    def max_abs(self, *a, **k):
        with self.lock:
            return self.inner.max_abs(*a, **k)


BATCH_MAX_BYTES = 5e8    # max size of the (p x problems) sum array of one batched engine pass


def _lockstep(problems, rows, lam, pool):
    """Solve all problems at lam in lock step (Problem.solve_gen). Each round, every unfinished problem
    runs its working-set solve (in the pool when given), then ONE engine pass screens all of them.

    Order-0 Fenwick engine: the residual of problem q is put on its rows of the full data (zero on the
    other rows) and one dominance_sums call gives the sums of every problem. Each problem has the same
    knots and codes, its rows keep their order in the stable sorts, and adding 0.0 does not change a
    float sum, so the sums are bitwise the sums of the problem's own engine.
    Other engines: each problem uses its own engine (no batch), the same as solve().
    """
    from .basis import E2EEngine, dominance_sums
    eng = [getattr(pr.engine, "inner", pr.engine) for pr in problems]
    n = len(rows[0])
    batch = all(isinstance(e, E2EEngine) for e in eng) and \
        float(eng[0].dic.p) * len(problems) * 8.0 <= BATCH_MAX_BYTES
    gens = [pr.solve_gen(lam) for pr in problems]
    res = [None] * len(problems)
    msg = [None] * len(problems)

    def step(i):
        try:
            return gens[i].send(msg[i]), None
        except StopIteration as e:
            return None, e.value

    active = list(range(len(problems)))
    while active:
        outs = list(pool.map(step, active)) if pool is not None else [step(i) for i in active]
        need = []
        for i, (v, done) in zip(active, outs):
            if v is None:
                res[i] = done
            else:
                need.append((i, v))
        if need and batch:
            R = np.zeros((n, len(need)))
            for c, (i, v) in enumerate(need):
                R[rows[i], c] = v
            S = dominance_sums(eng[0].data, R)
            for c, (i, _) in enumerate(need):
                pr = problems[i]
                msg[i] = eng[i].screen_sums(S[:, c], lam, tol=pr.kkt_tol, top=pr.add_cap)
        else:
            for i, v in need:
                pr = problems[i]
                msg[i] = pr.engine.screen(v, lam, tol=pr.kkt_tol, top=pr.add_cap)
        active = [i for i, _ in need]
    return res


def _problem_pool(full, probs, n_threads):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    nth = max(1, min(int(n_threads), numba.config.NUMBA_NUM_THREADS))
    lock = threading.Lock()
    for pr in [full] + probs:
        pr.engine = _LockedEngine(pr.engine, lock)
    return ThreadPoolExecutor(max_workers=min(nth, len(probs) + 1),
                              initializer=numba.set_num_threads, initargs=(nth,))


def balanced_folds(n, k, seed=0, y=None):
    """Fold labels 0..k-1. Stratified by class when y is given (classification)."""
    rng = np.random.default_rng(seed)
    lab = np.empty(n, dtype=np.int64)
    if y is None:
        lab[rng.permutation(n)] = np.arange(n) % k
        return lab
    start = 0
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        lab[idx[rng.permutation(idx.size)]] = (np.arange(idx.size) + start) % k
        start += idx.size
    return lab


class _HALBase(BaseEstimator):
    _loss_default = "squared"

    def __init__(self, smoothness=1, max_order=2, knots="auto", lambda_rule="cv_min", cv_folds=5, seed=0,
                 n_threads=4, n_lambda=100, lambda_min_ratio=1e-5, stall=10, kkt_tol=1e-9, cat_cols=None,
                 max_onehot=20, high_card="target", time_limit=1700.0, verbose=False):
        self.smoothness = smoothness
        self.max_order = max_order
        self.knots = knots
        self.lambda_rule = lambda_rule
        self.cv_folds = cv_folds
        self.seed = seed
        self.n_threads = n_threads
        self.n_lambda = n_lambda
        self.lambda_min_ratio = lambda_min_ratio
        self.stall = stall
        self.kkt_tol = kkt_tol
        self.cat_cols = cat_cols
        self.max_onehot = max_onehot
        self.high_card = high_card
        self.time_limit = time_limit
        self.verbose = verbose

    # ------------------------------------------------------------------ setup
    def _loss(self):
        return self._loss_default

    def _basis_input(self, Z):
        return Z.astype(np.float64) if self.smoothness == 0 else self.prep_.scale(Z)

    def _make_basis(self, Xb):
        """Pick m and knots. Explicit settings are used as given. "auto" picks by n and d."""
        n, d = Xb.shape
        s = int(self.smoothness)
        m = d if str(self.max_order) == "full" else int(self.max_order)
        kn = self.knots
        notes = []

        def build(m_, spec):
            k = lattice_knots(Xb, s) if spec == "lattice" else quantile_knots(Xb, int(spec), s)
            return Basis(s, m_, k)

        if kn == "rows":
            # Exhaustive row-knot HAL: knots = training rows, order = min(m, d). max_order="full" gives m = d.
            from .rowknot import RowBasis
            m_ = d if str(self.max_order) == "full" else m
            return RowBasis(s, m_, Xb), "rows", notes
        if kn != "auto":
            return build(m, kn), str(kn), notes
        if m == 1:
            cands = [(1, "lattice")]
        elif m == 2:
            cands = [(2, "lattice"), (2, 64), (2, 32), (2, 16)] if d <= 20 else [(2, 32), (2, 16)]
        else:
            cands = [(3, 16), (3, 12), (3, 8), (2, 32), (2, 16)] if d <= 20 else \
                    [(3, 16), (3, 8), (2, 32), (2, 16)]
        for m_, spec in cands:
            b = build(m_, spec)
            if s == 0 and b.p <= 2e7 and (m_ <= 2 or max(len(k) for k in b.knots) <= 64):
                cost = b.p * 20.0                       # e2e Fenwick: about log-factor work per column
            else:
                cost = b.tasks * n
            if cost <= TASK_BUDGET:
                if m_ < m:
                    notes.append(f"m={m} too large for n={n}, d={d}; used m={m_}")
                return b, str(spec), notes
        m_, spec = cands[-1]
        notes.append(f"over budget; used m={m_}, K={spec}")
        return build(m_, spec), str(spec), notes

    # ------------------------------------------------------------------ fit
    def _fit(self, X, y_num, y_strat):
        t0 = time.perf_counter()
        loss = self._loss()
        self.prep_ = Preprocessor(cat_cols=self.cat_cols, max_onehot=self.max_onehot, high_card=self.high_card,
                                  seed=self.seed)
        Z = self.prep_.fit_transform(X, y_num)
        Xb = self._basis_input(Z)
        self._Xb_train = Xb
        n, d = Xb.shape
        self.basis_, self.knot_spec_, self.notes_ = self._make_basis(Xb)
        self.max_order_used_ = self.basis_.m
        nth = max(1, min(int(self.n_threads), numba.config.NUMBA_NUM_THREADS))
        numba.set_num_threads(nth)
        with threadpool_limits(1 if (FAST["blas1"] or FAST.get("det_ties")) else nth):
            self._run_cv(Xb, y_num, y_strat, loss)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _run_cv(self, Xb, y, y_strat, loss):
        n = Xb.shape[0]
        K = int(self.cv_folds)
        fold = balanced_folds(n, K, self.seed, y_strat)
        self.foldid_ = fold
        tb = time.perf_counter()
        det = bool(FAST.get("det_ties"))
        full = Problem(self.basis_, Xb, y, loss, kkt_tol=self.kkt_tol, det=det)
        probs = [Problem(self.basis_, Xb[fold != f], y[fold != f], loss, kkt_tol=self.kkt_tol, det=det)
                 for f in range(K)]
        if det:
            for pr in [full] + probs:
                pr.twin_rule = FAST.get("det_twin", "min")
        if det and FAST.get("det_round"):
            for pr in [full] + probs:
                pr.engine.det_round = True
        hold = [np.flatnonzero(fold == f) for f in range(K)]
        self.engine_ = full.engine.name
        lam_max = full.engine.max_abs(y - y.mean())[0]
        lambdas = lam_max * np.logspace(0.0, np.log10(self.lambda_min_ratio), int(self.n_lambda))
        T = dict(setup=time.perf_counter() - tb, full=0.0, folds=0.0, cv=0.0)
        oof = np.full((n, len(lambdas)), np.nan)
        cvf = np.full((K, len(lambdas)), np.nan)
        models, recs = [], []
        best, since = np.inf, 0
        self.stopped_reason_ = "grid end"
        t_start = time.perf_counter()
        bar = tqdm(range(len(lambdas)), desc="HAL path", disable=not self.verbose, mininterval=2.0)
        pool = _problem_pool(full, probs, self.n_threads) if _use_pool() else None
        rows = [np.arange(n)] + [np.flatnonzero(fold != f) for f in range(K)]
        use_pool = pool is not None or FAST["batch_screen"]
        for li in bar:
            lam = float(lambdas[li])
            ts = time.perf_counter()
            if FAST["batch_screen"]:
                allrec = _lockstep([full] + probs, rows, lam, pool)
                rec, solved = allrec[0], allrec[1:]
            elif pool is not None:
                # The K + 1 problems are independent; each runs its own deterministic solve.
                futs = [pool.submit(pr.solve, lam) for pr in [full] + probs]
                allrec = [fu.result() for fu in futs]
                rec, solved = allrec[0], allrec[1:]
            else:
                rec = full.solve(lam)
            T["full"] += time.perf_counter() - ts
            models.append(full.model())
            ts = time.perf_counter()
            frec = []
            for f, pr in enumerate(probs):
                frec.append(solved[f] if use_pool else pr.solve(lam))
                keys, beta, b = pr.model()
                eta = b + (self.basis_.columns(Xb[hold[f]], keys) @ beta if keys else 0.0)
                oof[hold[f], li] = eta
                cvf[f, li] = self._cv_loss(y[hold[f]], eta)
            T["folds"] += time.perf_counter() - ts
            rec["fold_certified"] = all(r["certified"] for r in frec)
            rec["fold_max_ratio"] = max(r["max_ratio"] for r in frec)
            rec["fold_eq_gap"] = max(r["eq_gap"] for r in frec)
            recs.append(rec)
            e = float(np.mean(cvf[:, li]))
            bar.set_postfix(nnz=rec["nnz"], W=rec["W"], cv=f"{e:.4g}")
            if e < best * (1 - 1e-6):
                best, since = e, 0
            else:
                since += 1
            if li + 1 >= 10 and since >= self.stall:
                self.stopped_reason_ = "early stop"
                break
            if time.perf_counter() - t_start > self.time_limit:
                self.stopped_reason_ = "time limit"
                break
        if pool is not None:
            pool.shutdown(wait=True)
            for pr in [full] + probs:
                pr.engine = pr.engine.inner
        L = len(models)
        self.lambdas_ = lambdas[:L]
        self.path_models_ = models
        self.path_log_ = pd.DataFrame(recs)
        self._oof_raw = oof[:, :L]
        cvm = cvf[:, :L].mean(0)
        cvs = cvf[:, :L].std(0, ddof=1) / np.sqrt(K) if K > 1 else np.zeros(L)
        nnz = np.array([len(mk[0]) for mk in models])
        self.cv_curve_ = pd.DataFrame(dict(lam=self.lambdas_, cv_mean=cvm, cv_se=cvs, nnz=nnz))
        star = self._select(cvm, cvs, nnz)
        self.lambda_index_ = star
        self.lambda_ = float(self.lambdas_[star])
        self.keys_, self.coef_, self.intercept_ = models[star]
        self.n_terms_ = len(self.keys_)
        ts = time.perf_counter()
        cert = self._certify(full)
        T["final_cert"] = time.perf_counter() - ts
        self.kkt_ratio_ = cert["kkt_ratio"]
        self.eq_gap_ = cert["eq_gap"]
        self.certified_ = cert["certified"]
        self.path_certified_ = bool(self.path_log_["certified"].all() and self.path_log_["fold_certified"].all())
        if det:
            self.det_tie_events_ = int(sum(pr.ties for pr in [full] + probs))
        self.times_ = T

    def _certify(self, full):
        """From-scratch KKT check of the selected full-data model on the whole dictionary."""
        keys, beta, b = self.keys_, self.coef_, self.intercept_
        Xb = full.X
        H = self.basis_.columns(Xb, keys)
        eta = b + (H @ beta if keys else 0.0)
        v = full.y - (eta if full.loss == "squared" else _sigmoid(eta))
        out = full.engine.screen(v, self.lambda_, tol=self.kkt_tol, top=None, full=True)
        g = H.T @ v / Xb.shape[0] if keys else np.zeros(0)
        eq = float(np.max(np.abs(g - self.lambda_ * np.sign(beta)))) / self.lambda_ if keys else 0.0
        return dict(kkt_ratio=float(out["max_ratio"]), eq_gap=eq,
                    certified=bool(out["certified"] and eq <= self.kkt_tol))

    def _cv_loss(self, y, eta):
        if self._loss() == "logistic":
            return logistic_loss(y, eta)
        return float(np.mean((y - eta) ** 2))

    def _select(self, cvm, cvs, nnz):
        rule = str(self.lambda_rule)
        i_min = int(np.argmin(cvm))
        if rule == "cv_min":
            return i_min
        if rule == "1se":
            ok = np.flatnonzero(cvm <= cvm[i_min] + cvs[i_min])
            return int(ok.min())                     # the largest lambda (grid is decreasing)
        if rule.startswith("max_terms:"):
            N = int(rule.split(":")[1])
            ok = np.flatnonzero(nnz <= N)
            if ok.size == 0:
                return 0
            return int(ok[np.argmin(cvm[ok])])
        raise ValueError(f"unknown lambda_rule {rule}")

    # ------------------------------------------------------------------ predict
    def decision_function(self, X):
        Xb = self._basis_input(self.prep_.transform(X))
        return self._eta(Xb, self.keys_, self.coef_, self.intercept_)

    def _eta(self, Xb, keys, coef, b):
        if not len(keys):
            return np.full(Xb.shape[0], b)
        return b + self.basis_.columns(Xb, keys) @ coef

    def _raw_path(self, X):
        Xb = self._basis_input(self.prep_.transform(X))
        return np.column_stack([self._eta(Xb, k, c, b) for k, c, b in self.path_models_])

    # ------------------------------------------------------------------ interpretation
    def rules(self):
        return R.rules_table(self)

    def components(self, X):
        return R.components(self, X)

    def variable_importance(self, X=None):
        if X is None:
            comp = {}
            H = self.basis_.columns(self._Xb_train, self.keys_)
            for i, key in enumerate(self.keys_):
                S = tuple(sorted({str(self.prep_.vars_[j]) for j, _ in key}))
                comp[S] = comp.get(S, 0.0) + self.coef_[i] * H[:, i]
        else:
            comp = self.components(X)
        return R.variable_importance(comp)

    def transform_original(self, X):
        """Preprocessed columns in original units, clipped to the training range (what the rules read)."""
        Z = self.prep_.transform(X)
        if self.smoothness >= 1:
            Z = self.prep_.clip(Z)
        return pd.DataFrame(Z, columns=self.prep_.names_)


class HALRegressor(RegressorMixin, _HALBase):
    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64).ravel()
        return self._fit(X, y, None)

    def predict(self, X):
        return self.decision_function(X)

    def path_predictions(self, X):
        return self.lambdas_, self._raw_path(X)

    def oof_predictions(self):
        return self.lambdas_, self._oof_raw


def _squash(raw, a=1e-3):
    """Strictly increasing map of a squared-loss score to (0, 1). It is the identity on [a, 1 - a]."""
    raw = np.asarray(raw, dtype=np.float64)
    p = raw.copy()
    lo = raw < a
    hi = raw > 1 - a
    p[lo] = a * np.exp((raw[lo] - a) / a)
    p[hi] = 1 - a * np.exp(-(raw[hi] - (1 - a)) / a)
    return p


class HALClassifier(ClassifierMixin, _HALBase):
    def __init__(self, smoothness=1, max_order=2, knots="auto", lambda_rule="cv_min", cv_folds=5, seed=0,
                 n_threads=4, n_lambda=100, lambda_min_ratio=1e-5, stall=10, kkt_tol=1e-9, cat_cols=None,
                 max_onehot=20, high_card="target", time_limit=1700.0, verbose=False, loss="logistic"):
        super().__init__(smoothness=smoothness, max_order=max_order, knots=knots, lambda_rule=lambda_rule,
                         cv_folds=cv_folds, seed=seed, n_threads=n_threads, n_lambda=n_lambda,
                         lambda_min_ratio=lambda_min_ratio, stall=stall, kkt_tol=kkt_tol, cat_cols=cat_cols,
                         max_onehot=max_onehot, high_card=high_card, time_limit=time_limit, verbose=verbose)
        self.loss = loss

    def _loss(self):
        if self.loss not in ("logistic", "squared"):
            raise ValueError("loss must be 'logistic' or 'squared'")
        return self.loss

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("HALClassifier supports binary targets only")
        y01 = (y == self.classes_[1]).astype(np.float64)
        return self._fit(X, y01, y01)

    def _to_proba(self, raw):
        return _sigmoid(raw) if self._loss() == "logistic" else _squash(raw)

    def predict_proba(self, X):
        p = self._to_proba(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    def path_predictions(self, X):
        """(lambdas, P(class 1) per lambda)."""
        return self.lambdas_, self._to_proba(self._raw_path(X))

    def oof_predictions(self):
        return self.lambdas_, self._to_proba(self._oof_raw)
