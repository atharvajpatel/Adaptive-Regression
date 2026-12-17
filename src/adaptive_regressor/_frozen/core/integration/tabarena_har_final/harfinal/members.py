"""Cheap-pool members of HAR Final, split into fit (training rows only) and predict (any rows, row by row).

The v16 runners (runs/r19V_equiv.run_c / run_d) fit a member and predict the test rows in one call, with
X_test passed into the fit. A TabArena system must not see test rows at fit time. This module calls the same
engine functions with X_test=None, keeps the fitted state, and predicts new rows later with the same arithmetic.

Members (v16 names; config table runs/r12C_portfolio.CFGS):
  E4 s0 step kernel, all orders        E5 s0, order <= 2
  E6 s1u hinge, order <= 2, rank map   E7 rbf ANOVA, all orders, rank map
  E1  ridge / logistic on one-hot + standardized numerics (v12 LinearV12; v15 input clip for regression)
  E2  additive spline member (v12 AdditiveV12, arms indep / hier_1; arm chosen on its own OOF)

Protocol per member (unchanged from v16):
  C: nested OOF (plain above n 20 000) from halmodel.har_nys_port.port_fit, member r1 (the CV argmin).
     Test score: regression / multiclass = full-data model at the plain choice; binary = mean of the F outer-fold
     models at their nested choices.
  D: one model per outer fold (inner folds strat_folds(seed = 100 + k)); OOF from the held fold.
     Test score: fold mean (regression, binary) or the full-data refit (multiclass, n <= 20 000).

No global state is changed. The v16 E1 regression fit uses v12_members._RidgeGramCache, which swaps
sklearn.linear_model._ridge._solve_cholesky during the fit. LinearV12NoPatch below takes the plain loop
instead (the v12 docstring states that both paths give bitwise-equal results).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

C_CFGS = {
    "E4": dict(family="s0"),
    "E5": dict(family="s0", order=2),
    "E6": dict(family="s1u", order=2, transform="rank"),
    "E7": dict(family="rbf", transform="rank"),
}
NESTED_MAX_N = 20000          # plain CV above this n (v12 runner rule)
FULL_NMAX = 20000             # D full refit only up to this n (runs/r12D_v12_lite.FULL_NMAX)
E2_MAX_D = 40              # E2 only when d_clean <= 40 (runs/r12D_v12_lite.D_MAX)
C_VRAM_GB = 4.0               # M policy budget of the v14 / v16 Lite flags (run_c forces LEASE_VRAM_GB = 4)
C_GRAM_GB = 0.8


def strat_folds(y, task, k=5, seed=0):
    """Copy of runs/r12D_v12_lite.strat_folds (inner folds of a D member)."""
    rng = np.random.default_rng(seed)
    f = np.empty(len(y), int)
    if task == "regression":
        f[:] = rng.permutation(len(y)) % k
        return f
    for c in np.unique(y):
        r = np.flatnonzero(y == c)
        f[r] = rng.permutation(len(r)) % k
    return f


def make_folds(y, task, K=5, seed=0):
    """Outer folds of the members and the stack. Binary / regression: superlearner.nested.make_folds (stratified
    for binary). Multiclass: StratifiedKFold(5, shuffle, seed), the v16 multiclass rule (runs/r11N_nys_lite.folds,
    runs/r19V_equiv.prep). Stratification also keeps every class in the training rows of each fold model."""
    from sklearn.model_selection import KFold, StratifiedKFold
    n = len(y)
    out = np.empty(n, dtype=int)
    cv = StratifiedKFold(K, shuffle=True, random_state=seed) if task in ("binary", "multiclass") else \
        KFold(K, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(n), y)):
        out[te] = k
    return out


def metric(task, y, s):
    """Lower is better: RMSE / 1 - AUC / log-loss of the softmax (runs/r12D_v12_lite.metric)."""
    if task == "regression":
        return float(np.sqrt(np.mean((s - y) ** 2)))
    if task == "binary":
        from sklearn.metrics import roc_auc_score
        return float(1 - roc_auc_score(y, s))
    from sklearn.metrics import log_loss
    e = s - s.max(1, keepdims=True)
    p = np.exp(e)
    p /= p.sum(1, keepdims=True)
    return float(log_loss(y, np.clip(p, 1e-15, 1), labels=np.arange(s.shape[1])))


def _seed(base, offset):
    return int((int(base) * 7919 + int(offset)) % (2 ** 31 - 1))


# =============================================================================================== kernel members
class CMember:
    """One Nystrom HAR configuration (member r1 of halmodel.har_nys_port.port_fit), fit without test rows."""

    family = "KERNEL"
    device = "gpu"

    def __init__(self, name: str, seed: int = 0):
        self.name, self.seed = name, int(seed)
        self.cfg = C_CFGS[name]

    # ---------------------------------------------------------------------------------- M policy
    def _pick_M(self, X, yfit, foldid, task, classes):
        """Copy of runs/r12C_portfolio.pick_M with the budget passed in (no environment variable)."""
        from halmodel.har_nys_port import m_policy, make_model, port_fit
        pm = make_model(self.cfg, M=1024, gram_gb=C_GRAM_GB, seed=self.seed)
        pr = port_fit(pm, X, yfit, foldid, task=task, k_top=1, smooth_steps=0, nested=False, classes=classes)
        nu = len(np.unique(pm._u(pm.prep_.transform(X)), axis=0))
        cap = m_policy(nu, pr["info"]["d"], C_VRAM_GB)
        de = pr["members"]["r1"]["deff_kernel"] or 0.0
        info = dict(pilot_deff=de, n_unique=nu, cap=cap, pilot_s=pr["info"]["seconds"])
        if nu <= cap:
            return int(nu), info
        want = 1024 if de <= 256 else 2 ** math.ceil(math.log2(4 * de))
        return int(min(max(want, 1024), cap)), info

    # ---------------------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y: np.ndarray, foldid: np.ndarray, task: str, n_classes: int):
        import torch
        torch.cuda.reset_peak_memory_stats()          # peak VRAM of this member only
        from halmodel.har_nys_port import _fold_beta, _map, make_model, port_fit
        t0 = time.perf_counter()
        self.task = task
        yfit = y if task == "regression" else y.astype(int)
        classes = np.arange(n_classes) if task == "multiclass" else None
        nested = len(y) <= NESTED_MAX_N
        M, pol = self._pick_M(X, yfit, foldid, task, classes)
        t_pick = time.perf_counter() - t0
        while True:
            try:
                m = make_model(self.cfg, M=M, gram_gb=C_GRAM_GB, seed=self.seed)
                # k_top=1, smooth_steps=0: only member r1 is built. r1 does not depend on these two settings.
                res = port_fit(m, X, yfit, foldid, X_test=None, task=task, classes=classes, k_top=1,
                               smooth_steps=0, nested=nested, fold_mean_test=False, fast=None, recon_rows=0,
                               neutral_budget=0, keep_curves=True)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                M //= 2
                pol = dict(pol or {}, oom_halved=True)
                if M < 512:
                    raise
        mb = res["members"]["r1"]
        sq = (lambda a: a[..., 0]) if task != "multiclass" else (lambda a: a)
        oof = sq(mb["oof_nested"] if nested else mb["oof_plain"])
        # ---- predict state: folded weights (T beta_k, lin weights, const) per (gamma, beta key), CPU arrays.
        rec, spec = res["info"]["rec"], res["spec"]["r1"]
        if task == "binary":                      # mean of the outer-fold models of the OOF that is used
            kind = "nested" if nested else "plain"
            keys = [(spec[kind][v][0], (v, spec[kind][v][1])) for v in range(len(spec[kind]))]
        else:                                     # full-data model at the plain CV choice
            g, j = spec["test"]
            keys = [(g, ("all", j))]
        dev = torch.device("cuda")
        U = m._u(m.prep_.transform(X.reset_index(drop=True)))
        Lc = U - m.mu_
        parts, maps = [], {}
        for g, key in keys:
            if g not in maps:
                kf = m._weighted_cross(m.L_, m.w_, [g])
                maps[g] = _map(kf(m.L_)[0], Lc, m.linear)
            wk, wl, wc = _fold_beta(maps[g], rec[g]["beta"][key].to(dev), m.linear)
            parts.append((g, wk.cpu().numpy(), None if wl is None else wl.cpu().numpy(), wc.cpu().numpy()))
        del maps, rec, res
        torch.cuda.empty_cache()
        self.model_ = _strip_tensors(m)
        self.parts_ = parts
        self.nested_ = nested
        self.info_ = dict(M=int(M), m_policy=pol, nested=nested, n_landmarks=int(len(m.L_)), exact=bool(m.exact_),
                          g=_jsonable_g(mb["g_test"]), lam=float(mb["lam_test"]), lam_edge=bool(mb["lam_edge"]),
                          g_edge=bool(mb["g_edge"]), seconds_pick_M=round(t_pick, 2),
                          seconds=round(time.perf_counter() - t0, 2),
                          peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
        return oof

    # ---------------------------------------------------------------------------------- predict
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score of each row. The arithmetic is port_fit's test pass (fast=True: _pred_folded), one row block at
        a time; no statistic of the batch is used, so a row gets the same score alone or in any batch."""
        import torch
        from halmodel.har_nys_port import _pred_folded
        m = self.model_
        dev = torch.device("cuda")
        Ux = m._u(m.prep_.transform(X.reset_index(drop=True)))
        outs = []
        kfs = {}
        with torch.no_grad():
            for g, wk, wl, wc in self.parts_:
                gk = repr(g)
                if gk not in kfs:
                    kfs[gk] = m._weighted_cross(m.L_, m.w_, [g])
                kf = kfs[gk]
                W = (torch.as_tensor(wk, device=dev), None if wl is None else torch.as_tensor(wl, device=dev),
                     torch.as_tensor(wc, device=dev))
                res = []
                for a0 in range(0, len(Ux), m.block):
                    a1 = min(len(Ux), a0 + m.block)
                    res.append(_pred_folded(kf(Ux[a0:a1])[0], torch.as_tensor(Ux[a0:a1] - m.mu_, device=dev),
                                            W).cpu().numpy())
                outs.append(np.concatenate(res, 0) if res else np.zeros((0, wk.shape[1])))
        del kfs
        pt = outs[0] if len(outs) == 1 else np.stack(outs).mean(0)
        return pt[..., 0] if self.task != "multiclass" else pt


def _jsonable_g(g):
    return list(map(float, g)) if isinstance(g, tuple) else float(g)


def _strip_tensors(obj):
    """Drop torch tensors from the fitted engine object (they are caches; predict rebuilds what it needs).
    Keeps the object picklable and frees GPU memory."""
    try:
        import torch
    except ImportError:                     # pragma: no cover
        return obj
    for k in list(vars(obj)):
        v = getattr(obj, k)
        if isinstance(v, torch.Tensor):
            setattr(obj, k, None)
    return obj


# =============================================================================================== D members
def _linear_no_patch_cls():
    from halmodel import v12_members as V

    class LinearV12NoPatch(V.LinearV12):
        """LinearV12 with the plain CV loop (no sklearn function swap) and the v15 regression input clip
        (runs/r21VAL_dlin_clip.make_clip_class: clip each numeric column to its fit-row range at predict)."""
        clip = False

        def fit(self, X, y, foldid):
            t0 = time.perf_counter()
            yc = self._codes(y)
            Z, self.names_ = self._design(X, fit=True)
            foldid = np.asarray(foldid)
            self.cv_ = {}
            for C in self.GRID:
                tot = 0.0
                for k in np.unique(foldid):
                    tr, te = foldid != k, foldid == k
                    if self.task != "regression" and len(np.unique(yc[tr])) < len(np.unique(yc)):
                        continue
                    mdl = self._model(C).fit(Z[tr], yc[tr])
                    tot += self._loss(mdl, Z[te], yc[te])
                self.cv_[C] = tot
            self.C_ = min(self.cv_, key=self.cv_.get)
            self.model_ = self._model(self.C_).fit(Z, yc)
            self.fit_seconds_ = time.perf_counter() - t0
            return self

        def _design(self, X, fit=False):
            if fit:
                out = super()._design(X, fit=True)
                Xf = pd.DataFrame(X).reset_index(drop=True)
                self.range_ = {}
                for c, sp in self.spec_.items():
                    if sp[0] == "num":
                        a = Xf[c].to_numpy(float)
                        a = np.where(np.isnan(a), sp[1], a)
                        self.range_[c] = (float(a.min()), float(a.max()))
                return out
            if self.clip:
                X = pd.DataFrame(X).reset_index(drop=True).copy()
                for c, (lo, hi) in self.range_.items():
                    X[c] = np.clip(X[c].to_numpy(float), lo, hi)
            return super()._design(X, fit=False)

    return LinearV12NoPatch


def _rekey_engine(eng):
    """Repair the E2 engine state after unpickling.

    primal_ga2m_core keeps wmarg_ (the purification weights; used by every prediction) under the key
    (column, id(marginal object)). An unpickled object has a new id, so the old keys do not match. The keys are
    made again in the same order as _marginal_means makes them (cinfo_ order, first occurrence). Pickle keeps
    shared and distinct objects as they were, so the new keys map one to one to the old values.
    The id-keyed fit caches (_rebase_cache, _gstate) are cleared: a stale id can match a new object."""
    if eng is None:
        return
    for name in ("_rebase_cache", "_gstate"):
        if isinstance(getattr(eng, name, None), dict):
            setattr(eng, name, {})
    wm, cinfo = getattr(eng, "wmarg_", None), getattr(eng, "cinfo_", None)
    if not wm or cinfo is None:
        return
    keys, seen = [], set()
    for ci in cinfo:
        for c, m in zip(ci["comp"], ci["margs"]):
            k = (c, id(m))
            if k not in seen:
                seen.add(k)
                keys.append(k)
    if len(keys) != len(wm):
        raise RuntimeError(f"E2 engine: {len(keys)} marginals but {len(wm)} wmarg_ entries after unpickle")
    eng.wmarg_ = dict(zip(keys, wm.values()))


class DMember:
    """E1 or E2: outer-fold models + optional full refit; the runs/r19V_equiv.run_d protocol."""

    device = "cpu"

    def __init__(self, name: str, seed: int = 0):
        assert name in ("E1", "E2")
        self.name, self.seed = name, int(seed)
        self.family = {"E1": "LINEAR", "E2": "ADDITIVE"}[name]

    def _inner_seed(self, k):
        # v16: seed 100 + k (99 for the full refit). random_state shifts it; random_state 0 gives the v16 seeds.
        off = 100 + (99 if k == "full" else int(k))
        return off if self.seed == 0 else _seed(self.seed, off)

    def fit(self, X: pd.DataFrame, y: np.ndarray, foldid: np.ndarray, task: str, n_classes: int):
        from halmodel import v12_members as V
        t0 = time.perf_counter()
        self.task = task
        ys = y.astype(float) if task == "regression" else y.astype(int)
        K = n_classes if task != "regression" else 0
        classes = list(range(K)) if task != "regression" else None
        arms = V.ARMS if self.name == "E2" else (None,)
        shape = (len(ys), K) if task == "multiclass" else (len(ys),)
        oof = {a: np.full(shape, np.nan) for a in arms}
        folds = list(np.unique(foldid))
        # Free speedup vs v16: the full refit is fit only where its test score is used (multiclass).
        run_full = task == "multiclass" and len(ys) <= FULL_NMAX
        self.fold_models_, self.full_model_ = [], None
        Lin = _linear_no_patch_cls() if self.name == "E1" else None
        for k in folds + (["full"] if run_full else []):
            idx = np.arange(len(ys)) if k == "full" else np.flatnonzero(foldid != k)
            Xf = X.iloc[idx].reset_index(drop=True).copy()
            yf = ys[idx]
            inner = strat_folds(yf, task, 5, seed=self._inner_seed(k))
            if self.name == "E1":
                mdl = Lin(task, classes=None if task == "regression" else [str(c) for c in classes])
                mdl.clip = False
                mdl.fit(Xf, yf if task == "regression" else yf.astype(str), inner)
                mdl.clip = task == "regression"
            else:
                mdl = V.AdditiveV12(task, classes=classes)
                mdl.fit(Xf, yf, inner)
            if k == "full":
                self.full_model_ = mdl
            else:
                held = np.flatnonzero(foldid == k)
                Xh = X.iloc[held].reset_index(drop=True).copy()
                for arm in arms:
                    oof[arm][held] = self._df(mdl, Xh, arm)
                self.fold_models_.append(mdl)
        oofm = {a: metric(task, ys, oof[a]) for a in arms}
        self.arm_ = min(oofm, key=oofm.get) if self.name == "E2" else None
        self.info_ = dict(arm=self.arm_, oof_metric={str(a): v for a, v in oofm.items()},
                          full_refit=self.full_model_ is not None, seconds=round(time.perf_counter() - t0, 2))
        return oof[self.arm_]

    # The engine makes some model classes at run time (type(...) in comp_hier / comp_fast, local classes in
    # v12_members and LinearV12NoPatch above). Plain pickle cannot find these classes by name.
    # cloudpickle (a TabArena dependency through ray) keeps them by value. pickle.loads reads the result.
    def __getstate__(self):
        st = dict(self.__dict__)
        if "fold_models_" in st:
            import cloudpickle
            st["_models_blob"] = cloudpickle.dumps((st.pop("fold_models_"), st.pop("full_model_", None)))
        return st

    def __setstate__(self, st):
        import pickle
        st = dict(st)
        blob = st.pop("_models_blob", None)
        self.__dict__.update(st)
        if blob is not None:
            self.fold_models_, self.full_model_ = pickle.loads(blob)
            for mdl in [*self.fold_models_, self.full_model_]:
                _rekey_engine(getattr(getattr(mdl, "m_", None), "model_", None))

    @staticmethod
    def _df(mdl, X, arm):
        kw = {} if arm is None else dict(arm=arm)
        return np.asarray(mdl.decision_function(X, **kw), float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)
        if self.full_model_ is not None:
            return self._df(self.full_model_, X.copy(), self.arm_)
        acc = None
        for mdl in self.fold_models_:
            s = self._df(mdl, X.copy(), self.arm_) / len(self.fold_models_)
            acc = s if acc is None else acc + s
        return acc
