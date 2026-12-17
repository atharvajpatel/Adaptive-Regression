"""Fast exact twin of the HAR35 numeric predict path (new file; the frozen code is not edited).

Goal: the same float64 predictions, bit for bit (np.array_equal), in less time.
Each part below repeats the frozen arithmetic in the same order. Only redundant work goes away.

Parts:
  ColumnCache  : the raw numeric column of the predict frame, computed once per predict call and shared by
                 all member input maps (frozen: each member and each routed local model re-parses each column
                 with pd.to_numeric(astype(object)) on its own rows).
  FastPrep     : the member input map Preprocessor.transform -> FeatureTransform.apply (-> clip to [0, 1]),
                 vectorized over the columns. Element-wise the same IEEE operations as the frozen loop.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

_FAST_NUM_KINDS = "fiu"   # numpy dtype kinds with an exact fast path: float, signed int, unsigned int


class ColumnCache:
    """Per-predict-call cache of the raw columns of the cleaned frame X (all rows).

    num(c): float64 values as the frozen Preprocessor reads them:
            pd.to_numeric(X[c].astype(object), errors="coerce").astype(float).values.
            Fast path for plain numpy float / int columns: X[c].to_numpy(float64) (the same values: an integer
            below 2**53 and a float convert exactly). Any other dtype uses the frozen expression.
    strs(c): X[c].astype(object).where(X[c].notna(), "<missing>").astype(str).values (frozen onehot input)."""

    def __init__(self, X: pd.DataFrame):
        self.X = X.reset_index(drop=True)
        self.n = len(self.X)
        self._num, self._str = {}, {}

    def num(self, c):
        v = self._num.get(c)
        if v is None:
            s = self.X[c]
            dt = s.dtype
            if isinstance(dt, np.dtype) and dt.kind in _FAST_NUM_KINDS and dt.itemsize <= 8 and not (
                    dt.kind in "iu" and dt.itemsize == 8 and len(s) and np.abs(s.to_numpy()).max() >= 2 ** 53):
                v = s.to_numpy(dtype=np.float64, copy=True)
            else:
                v = pd.to_numeric(s.astype(object), errors="coerce").astype(float).values
            self._num[c] = v
        return v

    def strs(self, c):
        v = self._str.get(c)
        if v is None:
            s = self.X[c]
            v = s.astype(object).where(s.notna(), "<missing>").astype(str).values
            self._str[c] = v
        return v

    def num_matrix(self, cols):
        key = ("M",) + tuple(cols)
        v = self._num.get(key)
        if v is None:
            v = np.empty((self.n, len(cols)), np.float64)
            for j, c in enumerate(cols):
                v[:, j] = self.num(c)
            self._num[key] = v
        return v


class FastPrep:
    """Exact twin of U = clip01?(tf.apply(prep.transform(X), kinds)) of one Nystrom member (har_nys_port._u)."""

    def __init__(self, prep, tf, kinds, clip01=False):
        self.prep, self.tf, self.kinds, self.clip01 = prep, tf, list(kinds), bool(clip01)
        plan = []                                    # one entry per column of the frozen np.column_stack
        for kind, c, info in prep.specs_:
            if kind == "onehot":
                for lv in info:
                    plan.append(("onehot", c, lv))
            elif kind in ("target", "freq"):
                plan.append((kind, c, info))
            else:
                med, has_ind = info
                plan.append(("num", c, float(med)))
                if has_ind:
                    plan.append(("ind", c, None))
        keep = np.asarray(prep.keep_)
        self.plan = [plan[j] for j in keep]
        p = len(self.plan)
        assert len(self.kinds) == p, "kinds length != kept columns"
        self.J_num = np.array([j for j in range(p) if self.plan[j][0] == "num"], np.int64)
        self.num_cols = [self.plan[j][1] for j in self.J_num]
        self.num_med = np.array([self.plan[j][2] for j in self.J_num], np.float64)
        self.J_other = [j for j in range(p) if self.plan[j][0] != "num"]
        self.J_mm = np.array([j for j in range(p) if self.kinds[j] == "minmax"], np.int64)
        self.J_rest = [j for j in range(p) if self.kinds[j] != "minmax"]
        for k in self.kinds:
            if k not in ("minmax", "rank", "log"):
                raise ValueError(k)
        self.lo_mm = np.asarray(tf.lo_, np.float64)[self.J_mm]
        self.sc_mm = np.asarray(tf.sc_, np.float64)[self.J_mm]

    def z(self, cache: ColumnCache, rows=None):
        """Preprocessor.transform(X.iloc[rows]) (original units)."""
        m = cache.n if rows is None else len(rows)
        Z = np.empty((m, len(self.plan)), np.float64)
        if len(self.J_num):
            V = cache.num_matrix(self.num_cols)
            if rows is not None:
                V = V[rows]
            Z[:, self.J_num] = np.where(np.isnan(V), self.num_med[None, :], V)
        for j in self.J_other:
            kind, c, info = self.plan[j]
            if kind == "ind":
                v = cache.num(c)
                v = v if rows is None else v[rows]
                Z[:, j] = np.isnan(v).astype(float)
            elif kind == "onehot":
                s = cache.strs(c)
                s = s if rows is None else s[rows]
                Z[:, j] = (s == info).astype(float)
            else:                                  # target / freq: the frozen pandas map on the row strings
                s = pd.Series(cache.strs(c) if rows is None else cache.strs(c)[rows])
                if kind == "target":
                    mp, mu = info
                    Z[:, j] = s.map(mp).fillna(mu).values.astype(float)
                else:
                    Z[:, j] = s.map(info).fillna(0.0).values.astype(float)
        return Z

    def u(self, cache: ColumnCache, rows=None):
        Z = self.z(cache, rows)
        U = np.empty_like(Z)
        if len(self.J_mm):
            U[:, self.J_mm] = (Z[:, self.J_mm] - self.lo_mm[None, :]) / self.sc_mm[None, :]
        tf = self.tf
        for j in self.J_rest:
            k, z = self.kinds[j], Z[:, j]
            if k == "rank":
                v, mid = tf.rank_[j]
                U[:, j] = np.interp(z, v, mid) if v.size > 1 else 0.0
            else:
                delta, l0, ls = tf.log_[j]
                t = np.maximum(z - tf.lo_[j] + delta, delta * 1e-3)
                U[:, j] = (np.log(t) - l0) / ls
        if self.clip01:
            U = np.clip(U, 0.0, 1.0)
        return np.ascontiguousarray(U, dtype=np.float64)


# ================================================================================================ member twins
def _fp_bytes(*objs):
    import hashlib
    import pickle
    h = hashlib.sha256()
    for o in objs:
        if isinstance(o, np.ndarray):
            h.update(str((o.dtype, o.shape)).encode())
            h.update(np.ascontiguousarray(o).tobytes())
        else:
            h.update(pickle.dumps(o, protocol=4))
    return h.hexdigest()


def _is_transform_mixin(m):
    from halmodel.har_nys_port import _TransformMixin
    return type(m)._u is _TransformMixin._u


class Ctx:
    """State of one predict call: the column cache, the shared U matrices and the shared kernel objects."""

    def __init__(self, Xc, opts):
        self.Xc = Xc.reset_index(drop=True)
        self.cache = ColumnCache(self.Xc)
        self.opts = opts
        self.U = {}            # prep fingerprint -> U of all rows
        self.kf = {}           # kernel fingerprint -> kernel object (shared ones only)
        self.out = {}          # CMember fingerprint -> score of all rows (opts share_outputs)
        self.timers = {}

    def frame(self, rows):
        return self.Xc if rows is None else self.Xc.iloc[rows].reset_index(drop=True)

    def tick(self, k, t):
        self.timers[k] = self.timers.get(k, 0.0) + t


class Plan:
    """Per-model constants made once at load time: FastPrep objects and fingerprints of each CMember engine."""

    def __init__(self):
        self.prep = {}          # id(engine) -> (fingerprint, FastPrep)
        self.kfp = {}           # (id(engine), repr(g)) -> kernel fingerprint
        self.mfp = {}           # id(CMember) -> member fingerprint
        self.kf_count = {}
        self.u_count = {}

    def add_cmember(self, cm):
        m = cm.model_
        if _is_transform_mixin(m) and id(m) not in self.prep:
            kinds = m._kinds()
            fp = _fp_bytes(m.prep_.specs_, np.asarray(m.prep_.keep_), m.tf_.lo_, m.tf_.sc_, m.tf_.rank_,
                           m.tf_.log_, kinds, bool(m.clip01))
            self.prep[id(m)] = (fp, FastPrep(m.prep_, m.tf_, kinds, m.clip01))
            self.u_count[fp] = self.u_count.get(fp, 0) + 1
        for g, wk, wl, wc in cm.parts_:
            kk = (id(m), repr(g))
            if kk not in self.kfp:
                fp = _fp_bytes(type(m).__name__, getattr(m, "family", None), m.max_order, m.L_, np.asarray(m.w_),
                               None if m.R_ is None else m.R_, None if m.wR_ is None else np.asarray(m.wR_), repr(g))
                self.kfp[kk] = fp
                self.kf_count[fp] = self.kf_count.get(fp, 0) + 1
        self.mfp[id(cm)] = _fp_bytes(self.kfp[(id(m), repr(cm.parts_[0][0]))],
                                     self.prep.get(id(m), ("noprep",))[0],
                                     [(repr(g), wk, wl, wc) for g, wk, wl, wc in cm.parts_], m.mu_, cm.task, m.block)

    def walk(self, obj):
        """Register every CMember in the member object graph (the predict twins below follow the same graph)."""
        from harfinal.members import CMember
        if isinstance(obj, CMember):
            self.add_cmember(obj)
            return
        for k in ("m_", "m"):
            if hasattr(obj, k) and not isinstance(getattr(obj, k), (np.ndarray, list, dict)):
                self.walk(getattr(obj, k))
        if hasattr(obj, "models"):
            for x in obj.models:
                self.walk(x)
        if getattr(obj, "g", None) is not None and hasattr(obj, "router"):
            self.walk(obj.g)


def fast_cmember(cm, ctx, plan, rows=None):
    """Exact twin of harfinal.members.CMember.predict(X.iloc[rows])."""
    import time
    from halmodel.har_nys_port import _pred_folded
    from fastkern import weighted_cross
    m = cm.model_
    t = time.perf_counter()
    pe = plan.prep.get(id(m)) if ctx.opts.get("fast_prep", True) else None
    if pe is None:
        Ux = m._u(m.prep_.transform(ctx.frame(rows)))
    else:
        fp, prep = pe
        Ufull = ctx.U.get(fp)
        if Ufull is None and (rows is None or plan.u_count.get(fp, 0) > 1):
            Ufull = prep.u(ctx.cache)
            ctx.U[fp] = Ufull
        if Ufull is not None:
            Ux = Ufull if rows is None else np.ascontiguousarray(Ufull[rows])
        else:
            Ux = prep.u(ctx.cache, rows)
    ctx.tick("prep", time.perf_counter() - t)
    mf = plan.mfp.get(id(cm))
    if ctx.opts.get("share_outputs") and mf in ctx.out:
        o = ctx.out[mf]
        return o if rows is None else o[rows]
    t = time.perf_counter()
    dev = torch.device("cuda")
    outs = []
    kfs = {}
    with torch.no_grad():
        for g, wk, wl, wc in cm.parts_:
            gk = repr(g)
            if gk not in kfs:
                kfp = plan.kfp.get((id(m), gk))
                shared = kfp is not None and plan.kf_count.get(kfp, 0) > 1 and ctx.opts.get("share_kernels", True)
                kf = ctx.kf.get(kfp) if shared else None
                # persist_kernels: the knot-side state of the fast s0 kernels (knot masks / bit planes, PW table,
                # weights) does not depend on X. Keep the kernel object across predict calls. __call__ only reads it.
                pkey = (id(m), gk)
                if kf is None and ctx.opts.get("persist_kernels", True):
                    kf = plan.__dict__.setdefault("kf_persist", {}).get(pkey)
                if kf is None:
                    kf = weighted_cross(m, m.L_, m.w_, [g], fast_s0w=ctx.opts.get("fast_s0w", True),
                                        fast_s0h=ctx.opts.get("fast_s0h", True))
                    if ctx.opts.get("persist_kernels", True) and getattr(kf, "_fast_s0", False):
                        plan.__dict__.setdefault("kf_persist", {})[pkey] = kf
                    if shared:
                        ctx.kf[kfp] = kf
                kfs[gk] = kf
            kf = kfs[gk]
            wkey = (id(cm), id(wk))
            W = plan.__dict__.setdefault("w_persist", {}).get(wkey) if ctx.opts.get("persist_kernels", True) else None
            if W is None:
                W = (torch.as_tensor(wk, device=dev), None if wl is None else torch.as_tensor(wl, device=dev),
                     torch.as_tensor(wc, device=dev))
                if ctx.opts.get("persist_kernels", True):
                    plan.__dict__["w_persist"][wkey] = W
            res = []
            for a0 in range(0, len(Ux), m.block):
                a1 = min(len(Ux), a0 + m.block)
                res.append(_pred_folded(kf(Ux[a0:a1])[0], torch.as_tensor(Ux[a0:a1] - m.mu_, device=dev),
                                        W).cpu().numpy())
            outs.append(np.concatenate(res, 0) if res else np.zeros((0, wk.shape[1])))
    del kfs
    pt = outs[0] if len(outs) == 1 else np.stack(outs).mean(0)
    out = pt[..., 0] if cm.task != "multiclass" else pt
    ctx.tick("gpu", time.perf_counter() - t)
    if ctx.opts.get("share_outputs") and rows is None:
        ctx.out[mf] = out
    return out


def fast_predict(obj, ctx, plan, rows=None):
    """Exact twin of obj.predict(X.iloc[rows].reset_index(drop=True)) for the HAR member classes; any other class
    calls its own predict on that frame."""
    from harfinal.members import CMember
    name = type(obj).__name__
    if isinstance(obj, CMember):
        return fast_cmember(obj, ctx, plan, rows)
    if name in ("CLocal", "CLocalG") and hasattr(obj, "m_"):
        return np.asarray(fast_predict(obj.m_, ctx, plan, rows), float)
    if name == "DF" and hasattr(obj, "m"):                      # r28_actions.DF.predict
        return np.asarray(fast_predict(obj.m, ctx, plan, rows), float).ravel()
    if name == "PiecewiseBoxMember28":
        return fast_soft(obj.m, ctx, plan, rows)
    if name == "SoftRoutedMember":
        return fast_soft(obj, ctx, plan, rows)
    if name == "RoutedPredictor":
        return fast_routed(obj, ctx, plan, rows)
    if name == "DMember" and getattr(obj, "name", None) == "E1" and ctx.opts.get("fast_dlin", True):
        cache = plan.__dict__.setdefault("dlin", {})
        if id(obj) not in cache:
            from fastdlin import FastDLin
            cache[id(obj)] = FastDLin(obj)
        return cache[id(obj)].predict(ctx.frame(rows))
    return obj.predict(ctx.frame(rows))


def _sub(rows, ii):
    return ii if rows is None else rows[ii]


def _df_twin(obj, ctx, plan, rows):
    """SoftRoutedMember._df(m, X): decision_function(...).reshape(len, -1)[:, 0]."""
    if type(obj).__name__ == "DF" and hasattr(obj, "m"):
        v = np.asarray(fast_predict(obj.m, ctx, plan, rows), float).reshape(-1, 1)
    else:
        v = obj.decision_function(ctx.frame(rows))
    n = ctx.cache.n if rows is None else len(rows)
    return np.asarray(v, float).reshape(n, -1)[:, 0]


def fast_soft(sm, ctx, plan, rows=None):
    """Exact twin of halmodel.soft26.SoftRoutedMember.predict."""
    X = ctx.frame(rows)
    a, b, w, ins, _ = sm.parts(X)
    n, K = len(X), len(sm.models)
    need = np.zeros((n, K), bool)
    need[np.arange(n), a] = True
    need[np.arange(n)[w > 0], b[w > 0]] = True
    F = np.full((n, K), np.nan)
    if ins is not None:
        need_g = (need & ~ins).any(1)
        need = need & ins
    for k in range(K):
        ii = np.flatnonzero(need[:, k])
        if len(ii):
            F[ii, k] = _df_twin(sm.models[k], ctx, plan, _sub(rows, ii))
    G = np.full(n, np.nan)
    if ins is not None:
        ii = np.flatnonzero(need_g)
        if len(ii):
            G[ii] = _df_twin(sm.g, ctx, plan, _sub(rows, ii))
        F = np.where(ins, F, G[:, None])
    i = np.arange(n)
    fa = F[i, a]
    fb = np.where(w > 0, F[i, b], 0.0)
    return (1.0 - w) * fa + w * fb


def fast_routed(rp, ctx, plan, rows=None):
    """Exact twin of halmodel.routed26.RoutedPredictor.predict (reconstruct()['value'])."""
    X = ctx.frame(rows)
    r = rp.router.route(X)
    loc = np.zeros(len(X))
    for k in np.unique(r):
        i = np.flatnonzero(r == k)
        loc[i] = np.asarray(fast_predict(rp.models[k], ctx, plan, _sub(rows, i)), float).ravel()
    return loc.copy()


# ================================================================================================ predictor
DEFAULT_OPTS = dict(fast_prep=True, share_kernels=True, fast_s0w=True, fast_s0h=True, share_outputs=False, cubin_cache=True,
                    fast_rules=True, rules_min_rows=2000, fast_dlin=True, persist_kernels=True)   # below this batch size the frozen numba SubsetModel is faster


class FastHAR35Predictor:
    """Same predictions as har35.engine.HAR35Predictor (bit for bit), faster numeric path.
    Load: the frozen HAR35Predictor loads the work dir (same files, same sha256 checks); then a Plan is built once."""

    def __init__(self, work, har_root=None, opts=None):
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from har35.engine import HAR35Predictor
        self.opts = dict(DEFAULT_OPTS, **(opts or {}))
        self.ref = HAR35Predictor(work, har_root)
        self.plan = Plan()
        for m in self.ref.members.values():
            self.plan.walk(m)
        if self.opts.get("cubin_cache") and self.ref.members:
            import fastkern
            fastkern.install_cubin_cache()
        self.last_timers = {}
        self.rule_fast = {}
        if self.ref.rule and self.opts.get("fast_rules"):
            import fastrules as FR
            im = self.ref.rule["im"]
            self.im_prep = FastPrep(im.prep, im.tf, im.kinds, clip01=True)
            for k, sm in self.ref.rule.items():
                if k != "im":
                    self.rule_fast[k] = FR.FastSubsetModel(sm.rules, sm.coef, sm.b0)

    def predict(self, X):
        import time
        from halmodel.anytime26 import Stack26
        from har35.engine import clean_frame
        r = self.ref
        if r.kind == "prior":
            return np.full(len(X), float(r.final["prior"]))
        t0 = time.perf_counter()
        Xc = clean_frame(X, r.schema)
        ctx = Ctx(Xc, self.opts)
        ctx.tick("clean_frame", time.perf_counter() - t0)
        n = len(Xc)
        stk = r.final["stack"]
        w = np.asarray(stk["w"], float)
        t = time.perf_counter()
        if r.rule and self.rule_fast:
            U = self.im_prep.u(ctx.cache)
        else:
            U = r.rule["im"].apply(Xc) if r.rule else None
        ctx.tick("rule_map", time.perf_counter() - t)
        cols = []
        for (kind, aid), wj in zip(r.names, w):
            t = time.perf_counter()
            if wj == 0.0:
                cols.append(np.zeros(n))
            elif kind == "lib":
                cols.append(np.asarray(fast_predict(r.members[aid], ctx, self.plan, None), float).ravel())
            else:
                rm = self.rule_fast.get(kind, r.rule[kind]) if n >= self.opts.get("rules_min_rows", 0) else r.rule[kind]
                cols.append(np.asarray(rm.predict(U), float).ravel())
            ctx.tick(f"member:{kind}:{aid}", time.perf_counter() - t)
        Z = np.column_stack(cols) if cols else np.zeros((n, 0))
        out = Stack26(stk["mode"], stk.get("q", 0.01)).predict(stk, Z)[0]
        ctx.kf.clear()
        self.last_timers = ctx.timers
        return out
