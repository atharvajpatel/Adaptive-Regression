r"""sklearn-style wrapper of the round-8 component-wise GA2M / GA3M engine (round 10, stream J).

This module wraps halmodel.primal_ga2m (PrimalGA2M) and halmodel.bspline_ga2m (BSplineGA2M). It does not change
them (they are frozen while job chain2 runs). It adds:
  - named configs, as in runs/r8_primal_bench.py:
      har_s1c_pc    strict GA2M. Hinge HAR (degree-1 B-splines + exact HAR ridge), centered coordinates,
                    per-component lambdas (gradient CV).
      bs3_psc_pc    strict GA2M. Cubic B-splines, P-spline penalty, centered, per-component lambdas.
      har_s0c_pc    strict GA2M. Step HAR (bins), centered, per-component lambdas.
      bs3_psc_t_pc  extended GA3M. bs3_psc_pc + screened triples (kept only when the CV score improves).
      har_s1c_t_pc  extended GA3M. har_s1c_pc + screened triples.
  - a knot schedule from n_train (rule fixed before any real-data fit; same interval counts as round 8):
      n < 4000: 32:8:4, n < 16000: 64:16:4, else 128:16:4 (main:pair:triple intervals).
  - sklearn API: CompRegressor and CompClassifier with fit / predict / predict_proba / decision_function.
  - preprocessing that keeps the model additive in the ORIGINAL columns: constant columns are dropped (they
    contribute 0), numeric NaN gets the fit-row median (a function of that column only), ":" in a column name
    is replaced by "_" (the engine joins component names with ":").
  - components(X): the exact decomposition. intercept + sum of components = decision_function (the additive
    score: the prediction for regression, the logit for binary, one logit per class for multiclass).
  - edf_per_component(): Hutchinson d_eff per named component (training rows).

Classification. The engine has binary (penalized IRLS) and multiclass (softmax, per-class block Newton) paths,
and the per-component gradient CV handles both. Round 8 never ran them on a benchmark (the queued classification
runs did not start). Stream G checks them. Until stream G reports, treat the classification numbers as
UNVALIDATED (TODO(stream G)). The unit tests here check the API, the additivity and the permutation null only.
BLOCKED (stream G, round 10): the multiclass Newton loop always stops at its 30-iteration cap without
convergence. Multiclass members are API-complete here but must not be used in a benchmark until the engine is
fixed; runs/r10_lite_launch.py skips them (guard) unless --allow-multiclass is given.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

CONFIGS = {
    # name: (family, degree, constraint, triples)
    "har_s1c_pc": ("har", 1, "center", None),
    "har_s0c_pc": ("har", 0, "center", None),
    "bs3_psc_pc": ("pspline", 3, "center", None),
    "bs3_psc_t_pc": ("pspline", 3, "center", "auto"),
    "har_s1c_t_pc": ("har", 1, "center", "auto"),
}
GA2M_CONFIGS = ("har_s1c_pc", "bs3_psc_pc", "har_s0c_pc")
GA3M_CONFIGS = ("bs3_psc_t_pc", "har_s1c_t_pc")

# interval counts (main, pair, triple) by n_train; upper bound of n -> intervals
SCHEDULE = ((4000, (32, 8, 4)), (16000, (64, 16, 4)), (float("inf"), (128, 16, 4)))


def intervals_for(n, schedule=SCHEDULE):
    for nmax, iv in schedule:
        if n < nmax:
            return iv
    return schedule[-1][1]


def _patched_setup():
    """LocalGA2M._setup with one change: the component groups are also keyed by the basis sizes of the
    lower-order marginals of each component.

    Why. The engine batches the components of one group (same order, shape and type signature). For the HAR
    penalty in centered coordinates, _har_center_maps stacks, per group, the offsets of the sub-components (the
    mains of a pair). On real data a discrete numeric feature gets fewer breakpoints (nunique < knots), so two
    pairs of the same shape can have mains of different sizes, and torch.stack fails ("stack expects each tensor
    to be equal size"). The synthetic round-8 data never had this case. Splitting such groups is exact: the
    groups only batch the work; penalty scales use (order, tsig) and do not change. The frozen engine file is not
    edited; this function rebuilds _setup from its source with the longer key (and fails loudly if the source
    changes)."""
    import inspect
    import textwrap
    from . import primal_ga2m_core as core
    src = textwrap.dedent(inspect.getsource(core.LocalGA2M._setup))
    a = 'gd[(ci["order"], ci["shape"], ci["tsig"])].append(gi)'
    b = 'order, shape, tsig = key'
    if src.count(a) != 1 or src.count(b) != 1:
        raise RuntimeError("engine _setup source changed; review comp_wrapper._patched_setup")
    src = src.replace(a, 'gd[(ci["order"], ci["shape"], ci["tsig"], _subkey(self, ci))].append(gi)')
    src = src.replace(b, 'order, shape, tsig = key[:3]')
    ns = dict(vars(core))
    ns["_subkey"] = lambda self, ci: tuple(self.marg_[(c, o)].K for o in range(1, ci["order"]) for c in ci["comp"]
                                           if (c, o) in self.marg_)
    exec(compile(src, core.__file__ + " (_setup, comp_wrapper key patch)", "exec"), ns)
    return ns["_setup"]


def _nested_points(m_top, m_nom):
    """Largest m <= min(m_nom, m_top), m >= 2, with (m_top - 1) divisible by (m - 1): the probability grid
    linspace(0, 1, m) is then a subset of linspace(0, 1, m_top), so the quantile breakpoints are nested."""
    for m in range(min(m_nom, m_top), 1, -1):
        if (m_top - 1) % (m - 1) == 0:
            return m
    return 2


def _build_marginals_nested(self, X):
    """LocalGA2M._build_marginals with nested breakpoints for each feature (HAR penalty, centered coordinates).

    Why. The centered HAR map needs the pair (triple) breakpoints of a feature to be a subset of its main (pair)
    breakpoints. The engine sets m = min(knots - q + 1, nunique) points per marginal. For a discrete feature with
    nunique below the nominal count (diabetes 'Pregnancies' in an inner fold: 15 or 16 values), the main grid
    linspace(0, 1, 15) does not contain the pair grid linspace(0, 1, 9), and the engine raises "needs nested
    knots". Here the pair count is the largest m <= the nominal count whose grid nests in the main grid (and the
    same for triples in pairs). For a feature with nunique >= the nominal count nothing changes (32:8:4 and
    64:16:4 and 128:16:4 nest), so continuous data gives the engine's own marginals."""
    from .primal_ga2m_core import Marginal
    import pandas as pd

    self.cols_ = list(X.columns)
    self.kinds_ = {c: ("num" if (pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]))
                       else "cat") for c in self.cols_}
    self.marg_ = {}
    self._rebase_cache = {}
    q = self.degree
    self.knot_points_ = {}
    for c in self.cols_:
        x = X[c].to_numpy()
        Ks = {1: self.knots_main, 2: self.knots_pair, 3: self.knots_triple, 9: self.triple_screen_knots}
        if self.kinds_[c] == "num":
            xf = np.asarray(x, np.float64)
            lo, hi = float(np.min(xf)), float(np.max(xf))
            nuniq = len(np.unique((xf - lo) / (hi - lo if hi > lo else 1.0)))
            m1 = max(2, min(self.knots_main - q + 1, nuniq))
            m2 = _nested_points(m1, max(2, self.knots_pair - q + 1))
            m3 = _nested_points(m2, max(2, self.knots_triple - q + 1))
            Ks.update({1: m1 + q - 1, 2: m2 + q - 1, 3: m3 + q - 1})
            self.knot_points_[c] = (m1, m2, m3)
        for order, K in Ks.items():
            self.marg_[(c, order)] = Marginal(c, x, self.kinds_[c], K, q, self.knot_rule, self.penalty,
                                              self.diff_order)
            if self.constraint == "center":
                self.marg_[(c, order)].set_center(x)


def _pcg_direct(self, rows, W, lam, B, X0, pre, tol):
    """Exact dense solve of the engine's PCG system, used when the problem is small (round 10 profile).

    The engine solves (Pi X' W X Pi + Pi S_lambda Pi) v = Pi b on the constrained space range(Pi) (Pi = _proj:
    anchor mask or sum-to-zero projector, symmetric). Here, with Q an orthonormal basis of range(Pi) (r = rank):
      XQ = X Q (n x r), built once per row set and kept in rows["_xq"] (the CV folds reuse one row set and change
           only the row weights); the dense design X is kept too, so _forward / _adjoint become one GEMM;
      H = XQ' diag(w) XQ + Q' S_lambda Q (the penalty part is cached per lambda point);
      v = Q H^-1 Q' b by Cholesky (jitter only if needed); r < P makes the factorization cheaper.
    Why: on diabetes (n = 409, P about 3 000) the PCG needs 500-2 000 iterations per solve at lambda <= 1e2
    (block-Jacobi misses the main-pair coupling), at 6-10 ms per iteration (launch-bound), with 11-23 Newton
    steps. The dense solve costs one n P^2 GEMM and one P^3 / 3 Cholesky. It is exact (no tol); the PCG result
    agrees to its tolerance. Falls back to the engine PCG when the dense matrices do not fit direct_gb or when W
    differs per column (multiclass)."""
    import torch
    n, P = rows["n"], self.P_
    C = B.shape[1]
    need = 8.0 * (n * P + 3.0 * P * P) / 2 ** 30
    if self.solver != "direct" or need > self.direct_gb or (W.shape[1] > 1 and C > 1
                                                             and not bool((W == W[:, :1]).all())):
        return self._engine_pcg(rows, W, lam, B, X0, pre, tol)
    t0 = self._tic()
    dt, dev = B.dtype, self.device
    if "_q" not in rows:
        I = torch.eye(P, dtype=dt, device=dev)
        Pi = torch.empty(P, P, dtype=dt, device=dev)
        Xd = torch.empty(n, P, dtype=dt, device=dev)
        for s in range(0, P, 256):
            Pi[:, s:s + 256] = self._proj(I[:, s:s + 256])
            Xd[:, s:s + 256] = self._forward(I[:, s:s + 256], rows)      # engine operator on unit vectors
        del I
        ev, U = torch.linalg.eigh(0.5 * (Pi + Pi.T))
        Q = U[:, ev > 0.5].contiguous()        # orthonormal basis of range(Pi): solve in r = rank(Pi) <= P dims
        del Pi, U, ev
        rows["_q"], rows["_xq"] = Q, Xd @ Q
        rows["_xd"] = Xd                    # from now on _forward / _adjoint of these rows use the dense design
    Q, XQ = rows["_q"], rows["_xq"]
    r = Q.shape[1]
    w = W[:, 0]
    # reduced penalty Q' S_lambda Q: depends on lambda and the per-component multipliers only, so one copy serves
    # every fold and Newton step of one lambda point (about 18 solves in the CV search)
    key = (tuple(sorted((int(k), float(v)) for k, v in lam.items())), self.cmult_.cpu().numpy().tobytes())
    pc = rows.get("_pen")
    if pc is None or pc[0] != key:
        Pen = torch.empty(r, r, dtype=dt, device=dev)
        for s in range(0, r, 512):
            Pen[:, s:s + 512] = Q.T @ self._proj(self._penalty(Q[:, s:s + 512], lam))
        Pen = 0.5 * (Pen + Pen.T)
        rows["_pen"] = pc = (key, Pen)
        self.direct_pen_builds_ = getattr(self, "direct_pen_builds_", 0) + 1
    rhs = Q.T @ B                                 # = Q' Pi B
    if getattr(self, "direct_prec", "fp64") == "mixed" and dev.type == "cuda":
        Y = _mixed_solve(self, XQ, w, pc[1], rhs)
        if Y is not None:
            self.pcg_its.append(0)
            self.direct_solves_ = getattr(self, "direct_solves_", 0) + 1
            self._toc("pcg", t0)
            return Q @ Y
        self.mixed_fallbacks_ = getattr(self, "mixed_fallbacks_", 0) + 1
    H = XQ.T @ (w[:, None] * XQ)
    H = 0.5 * (H + H.T) + pc[1]
    dg = torch.diagonal(H)
    jit = 1e-12 * float(dg.mean())
    for _ in range(8):
        L, info = torch.linalg.cholesky_ex(H)
        if int(info) == 0:
            break
        dg += jit
        jit *= 100
    Y = torch.cholesky_solve(rhs, L)
    del H, L
    self.pcg_its.append(0)                      # 0 iterations = one direct solve (keeps the PCG statistics honest)
    self.direct_solves_ = getattr(self, "direct_solves_", 0) + 1
    self._toc("pcg", t0)
    return Q @ Y


def _mixed_solve(self, XPi, w, Pen, rhs, tol=1e-10, maxit=150):
    """Mixed precision: CG in float64 on the exact dense operator H v = XPi' (w * XPi v) + Pen v, preconditioned by
    a float32 Cholesky factor of the Jacobi-scaled H (consumer GPUs run float64 GEMM / Cholesky at about 1/64 of
    the float32 rate). Converges to tol (relative residual 1e-10, much tighter than the engine's 1e-6) or returns
    None (then the caller does the float64 factorization)."""
    import torch
    d = (w[:, None] * XPi * XPi).sum(0) + torch.diagonal(Pen)
    s = 1.0 / torch.sqrt(d.clamp_min(1e-300))
    A32 = (XPi * s).float()
    H32 = A32.T @ (w.float()[:, None] * A32) + (Pen * s[:, None] * s[None, :]).float()
    H32 = 0.5 * (H32 + H32.T)
    L = None
    for shift in (1e-6, 1e-4, 1e-2):                   # scaled diagonal = 1; the shift only changes the preconditioner
        Lt, info = torch.linalg.cholesky_ex(H32 + shift * torch.eye(H32.shape[0], dtype=H32.dtype, device=H32.device))
        if int(info) == 0:
            L = Lt
            break
    del H32, A32
    if L is None:
        return None

    def Aop(V):
        return XPi.T @ (w[:, None] * (XPi @ V)) + Pen @ V

    def M(R):
        return (torch.cholesky_solve((R * s[:, None]).float(), L).double()) * s[:, None]

    X = M(rhs)
    R = rhs - Aop(X)
    bn = torch.linalg.norm(rhs, dim=0).clamp_min(1e-300)
    Z = M(R)
    Pp = Z.clone()
    rz = (R * Z).sum(0)
    for it in range(maxit):
        if float((torch.linalg.norm(R, dim=0) / bn).max()) < tol:
            self.mixed_its_ = getattr(self, "mixed_its_", 0) + it
            return X
        AP = Aop(Pp)
        al = rz / (Pp * AP).sum(0).clamp_min(1e-300)
        X = X + al * Pp
        R = R - al * AP
        Z = M(R)
        rzn = (R * Z).sum(0)
        Pp = Z + (rzn / rz.clamp_min(1e-300)) * Pp
        rz = rzn
    return None


def _forward_x(self, V, rows, comp_ids=None):
    """eta = X V. With the dense design of these rows (built by the direct solver) one GEMM replaces the
    per-group gather loops (exact: Xd = the engine operator applied to the unit vectors)."""
    if comp_ids is None and "_xd" in rows:
        return rows["_xd"] @ V
    return self._engine_forward(V, rows, comp_ids)


def _adjoint_x(self, R, rows):
    """Pi X' R (the engine adjoint ends with the projection)."""
    if "_xd" in rows:
        return self._proj(rows["_xd"].T @ R)
    return self._engine_adjoint(R, rows)


def _cv_search_x(self, rows, Yt, foldid, orders, desc="cv", start=None):
    """Optional lambda warm start (measurement option, default off): when lam_start (order -> log10 lambda) is set
    and covers these orders, the coordinate search starts there and skips the tied path."""
    ls = getattr(self, "lam_start", None)
    if start is None and ls and all(o in ls for o in orders):
        start = [ls[o] for o in orders]
    return self._engine_cv_search(rows, Yt, foldid, orders, desc=desc, start=start)


def _direct_ok(self, rows):
    """True when every solve of this model on these rows goes to the dense direct solver (so the block-Jacobi
    Gram blocks and preconditioner are not needed)."""
    if getattr(self, "solver", "pcg") != "direct" or getattr(self, "task_", "regression") == "multiclass":
        return False
    return 8.0 * (rows["n"] * self.P_ + 3.0 * self.P_ ** 2) / 2 ** 30 <= self.direct_gb


def _gram_blocks_x(self, rows, w):
    if _direct_ok(self, rows):
        return None                                   # not used by the direct solver
    return self._engine_gram(rows, w)


def _precond_x(self, grams, lam, gscale=1.0, wsum=1.0, out=None):
    if grams is None:
        return None
    return self._engine_precond(grams, lam, gscale, wsum, out)


_ENGINE_CLASSES = {}


def _engine_classes():
    """Engine subclasses (built once). Two layers:
      1. "patched": the round-8 Block class + the patched _setup (grouping) and, for HAR, nested breakpoints. These
         sit BELOW any mixin, so mixins that call super()._setup / super()._build_marginals reach them.
      2. top: the direct solver (_pcg), dense _forward / _adjoint, the optional lambda warm start, and the skipped
         Gram / preconditioner when the direct solver handles every solve. The fallback (P too large) calls the next
         class in the MRO: with fast=True that is halmodel.primal_fast.AutoPrecondMixin (round 10 automatic
         preconditioner: coupled / dr for regression, block for classification); with fast=False the Block class.
    Keys: (family, fast) with family in {"har", "pspline"}."""
    if not _ENGINE_CLASSES:
        try:
            from .bspline_ga2m import BSplineGA2MBlock as BSplineBlock
            from .primal_ga2m import PrimalGA2MBlock as PrimalBlock
        except ImportError:
            from .bspline_ga2m import BSplineGA2M as BSplineBlock
            from .primal_ga2m import PrimalGA2M as PrimalBlock
        try:
            from .primal_fast import AutoPrecondMixin
        except ImportError:
            AutoPrecondMixin = None
        setup = _patched_setup()
        for fam, base in (("har", PrimalBlock), ("pspline", BSplineBlock)):
            low = {"_setup": setup}
            if fam == "har":
                low["_build_marginals"] = _build_marginals_nested
            patched = type(base.__name__ + "Patched", (base,), low)
            for fast in (False, True):
                if fast and AutoPrecondMixin is None:
                    continue
                bases = (AutoPrecondMixin, patched) if fast else (patched,)
                top = type(base.__name__ + ("FastGrp" if fast else "Grp"), bases, {
                    "_pcg": _pcg_direct, "_gram_blocks": _gram_blocks_x, "_precond": _precond_x,
                    "_forward": _forward_x, "_adjoint": _adjoint_x, "_cv_search": _cv_search_x,
                    "solver": "direct", "direct_gb": 1.0})
                for nm in ("pcg", "gram_blocks", "precond", "forward", "adjoint", "cv_search"):
                    def eng(self, *a, _nm=nm, _top=top, **k):
                        return getattr(super(_top, self), "_" + _nm)(*a, **k)
                    setattr(top, "_engine_" + ("gram" if nm == "gram_blocks" else nm), eng)
                _ENGINE_CLASSES[(fam, fast)] = top
    return _ENGINE_CLASSES


def build_engine(config, n, seed=0, device="cuda", cache_gb=0.4, comp_maxiter=30, n_probe=8, verbose=False,
                 schedule=SCHEDULE, group_fix=True, solver="direct", direct_gb=1.0, lam_start=None, direct_prec="fp64",
                 fast_fallback=True, mnewton=False, **kw):
    """The engine object of one config (same mapping as runs/r8_primal_bench.build). group_fix: use the
    subclass with the patched component grouping (see _patched_setup); False gives the original classes."""
    from .bspline_ga2m import BSplineGA2M
    from .primal_ga2m import PrimalGA2M
    if group_fix:
        cl = _engine_classes()
        fast = bool(fast_fallback) and ("har", True) in cl
        PrimalGA2M, BSplineGA2M = cl[("har", fast)], cl[("pspline", fast)]          # noqa: N806
        if mnewton:                       # multiclass: stream G full-Hessian Newton (halmodel/primal_mnewton.py)
            from .primal_mnewton import with_mnewton
            PrimalGA2M, BSplineGA2M = with_mnewton(PrimalGA2M), with_mnewton(BSplineGA2M)          # noqa: N806
            solver = "pcg"                # the dense direct solver has no cross-class Hessian terms
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config}; known: {sorted(CONFIGS)}")
    fam, q, cons, triples = CONFIGS[config]
    im, ip, it = intervals_for(n, schedule)
    common = dict(knots_main=im + q, knots_pair=ip + q, knots_triple=it + q, seed=seed, triples=triples,
                  constraint=cons, device=device, cache_gb=cache_gb, lam_mode="component",
                  comp_maxiter=comp_maxiter, n_probe=n_probe, verbose=verbose)
    common.update(kw)
    if fam == "har":
        m = PrimalGA2M(basis="s1" if q == 1 else "s0", **common)
    else:
        m = BSplineGA2M(degree=q, penalty="pspline", **common)
    if group_fix:
        if solver not in ("direct", "pcg"):
            raise ValueError("solver: direct | pcg")
        m.solver, m.direct_gb = solver, float(direct_gb)          # direct: dense exact solve when it fits
        m.lam_start = dict(lam_start) if lam_start else None
        m.direct_prec = direct_prec
    return m


class _CompBase:
    """Shared code of CompRegressor / CompClassifier. Parameters (all keyword):
    config        one of CONFIGS.
    device        "cuda" or "cpu" (the engine falls back to cpu when CUDA is absent).
    cache_gb      cache of the local design on the device (round 8 used 0.4 at 4 GB VRAM).
    comp_maxiter  L-BFGS iterations of the per-component lambda stage.
    n_probe       Hutchinson probes of the d_eff estimate (0: no d_eff).
    seed          engine seed (internal CV folds when no foldid is given).
    schedule      knot schedule (see SCHEDULE).
    engine_kw     extra engine kwargs (dict), e.g. small knots for the tests.
    """

    _task = None

    def __init__(self, config="har_s1c_pc", device="cuda", cache_gb=0.4, comp_maxiter=30, n_probe=8, seed=0,
                 verbose=False, schedule=SCHEDULE, engine_kw=None):
        self.config, self.device, self.cache_gb, self.comp_maxiter = config, device, cache_gb, comp_maxiter
        self.n_probe, self.seed, self.verbose, self.schedule, self.engine_kw = n_probe, seed, verbose, schedule, engine_kw

    # sklearn get_params / set_params without the sklearn dependency at import time
    def get_params(self, deep=True):
        return dict(config=self.config, device=self.device, cache_gb=self.cache_gb, comp_maxiter=self.comp_maxiter,
                    n_probe=self.n_probe, seed=self.seed, verbose=self.verbose, schedule=self.schedule,
                    engine_kw=self.engine_kw)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    # ------------------------------------------------------------------ preprocessing
    def _prep_fit(self, X):
        X = pd.DataFrame(X).reset_index(drop=True).copy()
        X.columns = [str(c) for c in X.columns]
        self.feature_names_in_ = list(X.columns)
        self.rename_ = {c: c.replace(":", "_") for c in X.columns}
        if len(set(self.rename_.values())) != len(self.rename_):
            raise ValueError("column names collide after ':' -> '_'")
        X = X.rename(columns=self.rename_)
        self.dropped_ = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
        X = X.drop(columns=self.dropped_)
        if X.shape[1] == 0:
            raise ValueError("no non-constant column")
        self.fill_ = {}
        self.n_filled_ = {}
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
                k = int(X[c].isna().sum())
                if k:
                    self.fill_[c] = float(X[c].median())
                    self.n_filled_[c] = k
                    X[c] = X[c].fillna(self.fill_[c])
        self.columns_ = list(X.columns)
        return X

    def _prep(self, X):
        X = pd.DataFrame(X).reset_index(drop=True).copy()
        X.columns = [str(c) for c in X.columns]
        X = X.rename(columns=self.rename_)
        X = X[self.columns_]
        for c, v in self.fill_.items():
            X[c] = X[c].fillna(v)
        for c in self.columns_:                      # numeric NaN in a column without a train NaN: median too
            if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]) and X[c].isna().any():
                X[c] = X[c].fillna(float(np.nanmedian(X[c].to_numpy(float))) if c not in self.fill_ else self.fill_[c])
        return X

    # ------------------------------------------------------------------ fit
    def _fit(self, X, yt, task, foldid):
        t0 = time.perf_counter()
        Xp = self._prep_fit(X)
        self.n_fit_ = len(Xp)
        self.model_ = build_engine(self.config, len(Xp), seed=self.seed, device=self.device, cache_gb=self.cache_gb,
                                   comp_maxiter=self.comp_maxiter, n_probe=self.n_probe, verbose=self.verbose,
                                   schedule=self.schedule, **(self.engine_kw or {}))
        self.model_.fit(Xp, yt, task=task, foldid=foldid)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------------ additive score and its decomposition
    def decision_function(self, X):
        """Additive score: (n,) for regression and binary (logit), (n, K) for multiclass (one logit per class)."""
        eta = self.model_.decision_function(self._prep(X))
        return eta[:, 0] if eta.shape[1] == 1 else eta

    def components(self, X, purified=True):
        """dict name -> values ((n,) or (n, K)); 'intercept' -> float or (K,). Names are 'a', 'a:b', 'a:b:c'
        in the (renamed) columns. intercept + sum of the components = decision_function(X) (exact up to
        float64 rounding). purified=True: zero mean of every component over each of its variables under the
        product of the empirical training marginals."""
        Xp = self._prep(X)
        raw = self.model_.components_purified(Xp) if purified else self.model_.components(Xp)
        out = {}
        for k, v in raw.items():
            v = np.asarray(v)
            if k == "intercept":
                out[k] = float(v[0]) if v.size == 1 else v
            else:
                out[k] = v[:, 0] if v.ndim == 2 and v.shape[1] == 1 else v
        return out

    def component_names(self):
        return [":".join(ci["comp"]) for ci in self.model_.cinfo_]

    def summary(self):
        s = self.model_.summary()
        s.update(config=self.config, n_fit=self.n_fit_, fit_seconds=round(self.fit_seconds_, 2),
                 dropped_cols=self.dropped_, n_filled=self.n_filled_, n_components=len(self.model_.cinfo_),
                 component_orders={o: sum(ci["order"] == o for ci in self.model_.cinfo_) for o in (1, 2, 3)})
        return s

    def edf_per_component(self, X, n_probe=None, seed=None):
        """Hutchinson d_eff per component on the fit rows X: tr((X'WX + P)^-1 X'WX) restricted to the
        coordinates of each component. Same estimator as the engine _edf (Rademacher probes, PCG tol 1e-6).
        Returns dict name -> d_eff (and 'intercept')."""
        import torch
        m = self.model_
        n_probe = n_probe or max(1, self.n_probe or 8)
        rows = m._prep_rows(self._prep(X), cache=False)
        DT = torch.float64
        g = torch.Generator(device=m.device).manual_seed((self.seed if seed is None else seed) + 77)
        wrow = torch.ones(rows["n"], dtype=DT, device=m.device)
        if m.task_ == "regression":
            W = wrow[:, None]
        else:
            Pr = m._probs(m._forward(m.V_, rows))
            W = (Pr * (1 - Pr)).mean(1, keepdim=True)
        grams = m._gram_blocks(rows, W[:, 0])
        pre = m._precond(grams, m.lam_, 1.0, float(W.sum()))
        del grams
        Z = (torch.randint(0, 2, (m.P_, n_probe), generator=g, device=m.device).to(DT) * 2 - 1)
        Z = m._proj(Z)
        prod = torch.zeros_like(Z)
        for j in range(n_probe):
            z = Z[:, j:j + 1]
            gz = m._adjoint(W * m._forward(z, rows), rows)
            hz = m._pcg(rows, W, m.lam_, gz, torch.zeros_like(z), pre, 1e-6)
            prod[:, j:j + 1] = z * hz
        out = {"intercept": float(prod[0].mean())}
        for ci in m.cinfo_:
            out[":".join(ci["comp"])] = float(prod[ci["off"]:ci["off"] + ci["p"]].sum(0).mean())
        return out


class CompRegressor(_CompBase):
    _estimator_type = "regressor"

    def fit(self, X, y, foldid=None):
        y = np.asarray(y, np.float64)
        return self._fit(X, y, "regression", foldid)

    def predict(self, X):
        return self.decision_function(X)


class CompClassifier(_CompBase):
    """Binary or multiclass. classes: optional label order; for binary, classes[1] is the positive class
    (decision_function = its logit). Default: np.unique(y)."""
    _estimator_type = "classifier"

    def __init__(self, config="har_s1c_pc", device="cuda", cache_gb=0.4, comp_maxiter=30, n_probe=8, seed=0,
                 verbose=False, schedule=SCHEDULE, engine_kw=None, classes=None):
        super().__init__(config, device, cache_gb, comp_maxiter, n_probe, seed, verbose, schedule, engine_kw)
        self.classes = classes

    def get_params(self, deep=True):
        p = super().get_params(deep)
        p["classes"] = self.classes
        return p

    def fit(self, X, y, foldid=None):
        y = np.asarray(y)
        self.classes_ = np.asarray(self.classes if self.classes is not None else np.unique(y))
        if not np.isin(y, self.classes_).all():
            raise ValueError("y has labels outside classes")
        if len(self.classes_) < 2:
            raise ValueError("need at least 2 classes")
        code = np.searchsorted(self.classes_, y) if self.classes is None else \
            np.array([int(np.flatnonzero(self.classes_ == v)[0]) for v in y])
        if len(self.classes_) == 2:
            self._fit(X, (code == 1).astype(np.float64), "binary", foldid)
        else:
            if len(np.unique(code)) != len(self.classes_):
                raise ValueError("multiclass: every class must occur in the fit rows")
            ek = dict(self.engine_kw or {})
            ek.setdefault("mnewton", True)            # round 11: G's full-Hessian multiclass Newton (default)
            saved, self.engine_kw = self.engine_kw, ek
            try:
                self._fit(X, code.astype(np.int64), "multiclass", foldid)   # engine classes = 0..K-1 in this order
            finally:
                self.engine_kw = saved
        return self

    def predict_proba(self, X):
        eta = self.decision_function(X)
        if eta.ndim == 1:
            p = 1.0 / (1.0 + np.exp(-eta))
            return np.column_stack([1 - p, p])
        e = np.exp(eta - eta.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def make_member(config, task, **kw):
    """CompRegressor for 'regression', CompClassifier for 'binary' / 'multiclass'."""
    return CompRegressor(config=config, **kw) if task == "regression" else CompClassifier(config=config, **kw)


def nested_oof(factory, X, y, foldid, on_fold=None):
    """Honest nested OOF of the additive score. For each fold v: a new member (factory()) is fit on the rows with
    foldid != v (its own lambda CV runs inside those rows only) and scores the rows with foldid == v.
    on_fold(v, member, fit_idx, held_idx, seconds) is called after each fold (logging hook).
    Returns oof: (n,) or (n, K)."""
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    foldid = np.asarray(foldid, int)
    oof = None
    for v in np.unique(foldid):
        tr, te = np.flatnonzero(foldid != v), np.flatnonzero(foldid == v)
        assert np.intersect1d(tr, te).size == 0
        t0 = time.perf_counter()
        m = factory()
        m.fit(X.iloc[tr], y[tr])
        s = m.decision_function(X.iloc[te])
        if oof is None:
            oof = np.full((len(y),) + s.shape[1:], np.nan)
        oof[te] = s
        if on_fold is not None:
            on_fold(int(v), m, tr, te, time.perf_counter() - t0)
    assert np.isfinite(oof).all(), "OOF has missing rows"
    return oof


# ============================================================================ frozen stack combiners
def fit_softmax_stack(S, y, l2=1e-6):
    """Multiclass link-consistent stack. S: (n, M, K) member logits, y: (n,) codes 0..K-1.
    logit_k = sum_m a_m S[:, m, k] + b_k, a_m >= 0, b_0 = 0. Exact additive in each class logit (a sum of
    additive models with fixed weights). Returns (a (M,), b (K,))."""
    from scipy.optimize import minimize
    n, M, K = S.shape
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0
    sd = S.reshape(n, -1).std() + 1e-12

    def f(th):
        a, b = th[:M], np.concatenate([[0.0], th[M:]])
        eta = np.einsum("nmk,m->nk", S / sd, a) + b
        mx = eta.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(eta - mx).sum(1))
        P = np.exp(eta - lse[:, None])
        ll = float((lse - (Y * eta).sum(1)).mean() + l2 * a @ a)
        R = (P - Y) / n
        ga = np.einsum("nmk,nk->m", S / sd, R) + 2 * l2 * a
        gb = R.sum(0)[1:]
        return ll, np.concatenate([ga, gb])

    th0 = np.concatenate([np.full(M, 1.0 / M), np.log(np.bincount(y, minlength=K).clip(1) / n)[1:]
                          - math.log(max(1, np.sum(y == 0)) / n)])
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * M + [(None, None)] * (K - 1),
                   options=dict(maxiter=2000))
    return res.x[:M] / sd, np.concatenate([[0.0], res.x[M:]])


def fit_stack(task, Z, y):
    """Frozen combiner by task. Z: regression / binary (n, M) member additive scores; multiclass (n, M, K).
    Returns dict(kind, w, b0 or b). regression: convex NNLS (w >= 0, sum 1, no intercept), from
    superlearner.nested.fit_weights. binary: logit P = b0 + Z w, w >= 0 (runs.r7_interp_stack.fit_logit_stack,
    the interp_logit combiner on native logits). multiclass: fit_softmax_stack."""
    if task == "regression":
        from superlearner.nested import fit_weights
        return dict(kind="nnls", w=np.asarray(fit_weights(Z, y), float), b0=0.0)
    if task == "binary":
        from runs.r7_interp_stack import fit_logit_stack
        b0, w = fit_logit_stack(Z, np.asarray(y, float))
        return dict(kind="logit", w=np.asarray(w, float), b0=float(b0))
    a, b = fit_softmax_stack(Z, np.asarray(y, int))
    return dict(kind="softmax", w=a, b=b)


def apply_stack(st, Z):
    """Stack additive score (regression: prediction; binary: logit; multiclass: (n, K) logits)."""
    if st["kind"] == "softmax":
        return np.einsum("nmk,m->nk", Z, st["w"]) + st["b"]
    return st["b0"] + Z @ st["w"]


def stack_components(st, member_comps):
    """Consolidate the members' components into the components of the stack. member_comps: list (same order as
    the stack weights) of dicts from components(). Component S of the stack = sum_m w_m comp_{m,S}; the intercept
    = b0 (or b) + sum_m w_m intercept_m. The sum equals apply_stack on the members' decision_function."""
    out = {}
    w = st["w"]
    icpt = st["b"].copy() if st["kind"] == "softmax" else st["b0"]
    for wm, comps in zip(w, member_comps):
        for k, v in comps.items():
            if k == "intercept":
                icpt = icpt + wm * np.asarray(v)
            else:
                out[k] = out.get(k, 0.0) + wm * np.asarray(v)
    out["intercept"] = icpt
    return out
