r"""Round 26 P1c: soft routing, global fallback and the exact final equation for routed HAR members (regression).

This module WRAPS the P1 / P0 routed code. It does not change halmodel/routed26.py, runs/r26P1_local.py or the engine.
Pre-registration: runs/logs/r26/P1c/PREREG.md. Report: report/round26_P1c_boundary.md.

Member forms (x = one row; r(x) = hard region; f_k = local model k; g = the same member's global G4096 model):
  hard      m(x) = f_{r(x)}(x)
  fallback  m(x) = f~_{r(x)}(x),  f~_k(x) = g(x) if x is outside the envelope of region k, else f_k(x)
  soft      quantile router on ONE feature x_j with cuts t_1 < .. < t_{K-1}. Cut c has a zone [lo_c, hi_c] around t_c.
            In zone c:  m(x) = (1 - w_c(x_j)) f_c(x) + w_c(x_j) f_{c+1}(x),  w_c = clip((x_j - lo_c) / (hi_c - lo_c), 0, 1).
            Outside every zone: m(x) = f_{r(x)}(x). Zones never overlap, so at most two ADJACENT models mix.
  both      soft, with f~_k in place of f_k.
Final super learner: s(x) = sum_j w_j col_j(x) (NNLS weights, no intercept); yhat(x) = clip(s(x), y_min, y_max).

Envelopes (label-free, fit on the dev-train rows of each region; z = (E(x) - mu) / sd, E = P1 router encoding):
  BoxEnvelope  per encoded column [min, max] of region k.
  KnnEnvelope  d_k(x) = distance to the k-th nearest row of region k; inside iff d_k(x) <= tau_k, tau_k = 0.99
               quantile of the leave-one-out d_k on the rows of region k.
"""
from __future__ import annotations

import json
import time

import numpy as np

KNN_K = 10
KNN_Q = 0.99
RHO_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


# ================================================================================================= soft zones
def mid_ecdf(x, t):
    """Mid-ECDF level of t in the sample x: (#{x < t} + 0.5 #{x == t}) / n."""
    x = np.asarray(x, float)
    return (np.sum(x < t) + 0.5 * np.sum(x == t)) / len(x)


class SoftZones:
    """Blend zones around the cuts of a one-feature quantile router.

    cuts: sorted cut values t_c (region = #{cuts < x_j}, so x_j <= t_c goes to the lower region, as the P1 router).
    rho in [0, 1]: zone half-width as a share of half the ECDF gap to the next cut (or to 0 / 1 at the ends)."""

    def __init__(self, x_train, cuts, rho):
        self.cuts = np.asarray(cuts, float)
        self.rho = float(rho)
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0, 1] (zones must not overlap)")
        x = np.asarray(x_train, float)
        p = np.array([mid_ecdf(x, t) for t in self.cuts])
        ends = np.concatenate([[0.0], p, [1.0]])
        self.p = p
        lo, hi = [], []
        for c, t in enumerate(self.cuts):
            gap = min(ends[c + 1] - ends[c], ends[c + 2] - ends[c + 1])
            dl = self.rho * 0.5 * gap
            if dl <= 0:
                lo.append(t)
                hi.append(t)
                continue
            a = float(np.quantile(x, max(0.0, p[c] - dl)))
            b = float(np.quantile(x, min(1.0, p[c] + dl)))
            lo.append(min(a, t))                                  # the zone always contains its cut
            hi.append(max(b, t))
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)
        # zones of adjacent cuts must not overlap (they can touch). Keep the shared edge between the two cuts, so that
        # each zone still contains its cut and the edges stay ordered.
        for c in range(len(self.cuts) - 1):
            if self.hi[c] > self.lo[c + 1]:
                mid = min(max(0.5 * (self.hi[c] + self.lo[c + 1]), self.cuts[c]), self.cuts[c + 1])
                self.hi[c], self.lo[c + 1] = mid, mid

    def region(self, xj):
        return np.searchsorted(self.cuts, np.asarray(xj, float), side="left").astype(np.int64)

    def weights(self, xj):
        """Returns (a, b, w): m(x) = (1 - w) f_a(x) + w f_b(x). Outside every zone a = b = hard region, w = 0."""
        xj = np.asarray(xj, float)
        r = self.region(xj)
        a, b, w = r.copy(), r.copy(), np.zeros(len(xj))
        for c in range(len(self.cuts)):
            lo, hi = self.lo[c], self.hi[c]
            if hi <= lo:
                continue
            m = (xj >= lo) & (xj <= hi)
            if m.any():
                a[m], b[m] = c, c + 1
                w[m] = np.clip((xj[m] - lo) / (hi - lo), 0.0, 1.0)
        return a, b, w

    def export(self):
        return dict(cuts=self.cuts.tolist(), ecdf_levels=self.p.tolist(), rho=self.rho, zone_lo=self.lo.tolist(),
                    zone_hi=self.hi.tolist(),
                    rule="in zone c (lo_c <= x_j <= hi_c, hi_c > lo_c): m = (1 - w) f_c + w f_{c+1}, "
                         "w = (x_j - lo_c) / (hi_c - lo_c); else m = f_{#{cuts < x_j}}")


def blend(F, a, b, w):
    """F: n x K local values. Returns (1 - w) F[i, a_i] + w F[i, b_i]."""
    i = np.arange(len(a))
    return (1.0 - w) * F[i, a] + w * F[i, b]


# ================================================================================================= envelopes
class BoxEnvelope:
    kind = "box"

    def __init__(self, E_train, part, K, route_col=None, cuts=None):
        """route_col, cuts: for a one-feature quantile router, the box of region k along the routing column ends at
        the CUTS (inner edges), not at the region data (PREREG amendment 2). Otherwise each box would leave a gap
        around every cut, and the fallback would fire at every routing boundary by construction."""
        self.lo = np.stack([E_train[part == k].min(0) for k in range(K)])
        self.hi = np.stack([E_train[part == k].max(0) for k in range(K)])
        if route_col is not None:
            c = np.asarray(cuts, float)
            for k in range(K):
                if k > 0:
                    self.lo[k, route_col] = min(self.lo[k, route_col], c[k - 1])
                if k < K - 1:
                    self.hi[k, route_col] = max(self.hi[k, route_col], c[k])

    def inside(self, E):
        """n x K boolean: row inside the box of region k."""
        return np.stack([((E >= self.lo[k]) & (E <= self.hi[k])).all(1) for k in range(len(self.lo))], 1)

    def export(self, names=None):
        return dict(kind="box", lo=self.lo.tolist(), hi=self.hi.tolist(), columns=names,
                    rule="inside region k iff lo_k[c] <= E_c(x) <= hi_k[c] for every encoded column c")


class KnnEnvelope:
    kind = "knn"

    def __init__(self, E_train, part, K, mu, sd, k=KNN_K, q=KNN_Q):
        from sklearn.neighbors import NearestNeighbors
        self.mu, self.sd, self.k, self.q = np.asarray(mu, float), np.asarray(sd, float), int(k), float(q)
        Z = (E_train - self.mu) / self.sd
        self.nn, self.tau, self.loo = [], np.zeros(K), np.zeros(len(Z))
        self.Zk = []
        for r in range(K):
            ii = np.flatnonzero(part == r)
            nn = NearestNeighbors(n_neighbors=self.k + 1).fit(Z[ii])
            d, _ = nn.kneighbors(Z[ii])
            loo = d[:, self.k]                                      # column 0 is the row itself (distance 0)
            self.loo[ii] = loo
            self.tau[r] = float(np.quantile(loo, self.q))
            self.nn.append(nn)
            self.Zk.append(Z[ii])

    def dist(self, E):
        """n x K: distance to the k-th nearest dev-train row of each region."""
        Z = (E - self.mu) / self.sd
        out = np.zeros((len(Z), len(self.nn)))
        for r, nn in enumerate(self.nn):
            d, _ = nn.kneighbors(Z, n_neighbors=self.k)
            out[:, r] = d[:, self.k - 1]
        return out

    def inside(self, E):
        return self.dist(E) <= self.tau[None, :]

    def export(self, names=None):
        return dict(kind="knn", k=self.k, q=self.q, tau=self.tau.tolist(), mu=self.mu.tolist(), sd=self.sd.tolist(),
                    columns=names, n_rows=[len(z) for z in self.Zk],
                    rule="inside region k iff the distance from z(x) to its k-th nearest dev-train row of region k "
                         "<= tau_k; z = (E(x) - mu) / sd; the region rows are part of the model (like landmarks)")


# ================================================================================================= member forms
def member_values(F, g, region, inside=None, zones=None, xj=None):
    """Value of a piecewise (region) member from precomputed parts.
    F: n x K local values at the rows; g: n global values (or None); region: n hard regions;
    inside: n x K envelope flags (None = no fallback); zones: SoftZones (None = hard) with xj the routing feature."""
    Ft = F if inside is None else np.where(inside, F, g[:, None])
    if zones is None:
        return Ft[np.arange(len(region)), region]
    a, b, w = zones.weights(xj)
    return blend(Ft, a, b, w)


def soft_oof(oof_own, cross, part, zones, xj):
    """Soft OOF on the dev-train rows. oof_own: n inner-fold OOF of each row's own region model; cross: n x K
    full-fit predictions of every region model; part: n training regions. The own-region part uses the OOF, the
    other part the full fit of the adjacent model (it never saw the row)."""
    F = cross.copy()
    F[np.arange(len(part)), part] = oof_own
    a, b, w = zones.weights(xj)
    return blend(F, a, b, w)


def select_rho(y, oof_own, cross, part, xtr, cuts, grid=RHO_GRID):
    """rho* = argmin soft-OOF RMSE over the grid (ties -> the smaller rho). Returns (rho*, {rho: rmse})."""
    res = {}
    for rho in grid:
        z = SoftZones(xtr, cuts, rho)
        o = soft_oof(oof_own, cross, part, z, xtr)
        res[float(rho)] = float(np.sqrt(np.mean((y - o) ** 2)))
    best = min(res.values())
    rho = min(r for r, v in res.items() if v <= best * (1 + 1e-12))
    return rho, res


# ================================================================================================= stack + clip
def nnls_stack(cols_tr, y, cols_te):
    from scipy.optimize import nnls
    w, _ = nnls(np.column_stack(cols_tr), y)
    return w, np.column_stack(cols_te) @ w


def clip(s, lo, hi):
    return np.minimum(np.maximum(s, lo), hi)


# ================================================================================================= predictor
class SoftRoutedMember:
    """Deployable piecewise (region) member with optional soft zones (quantile router) and optional global fallback.

    router: P1 Router (encode / assign); models: K local models with decision_function(DataFrame) -> n x 1;
    global_model: the same member's G4096 model (needed only with an envelope); zones: SoftZones or None;
    envelope: BoxEnvelope / KnnEnvelope or None. Each row evaluates only the local models it needs."""

    def __init__(self, router, models, global_model=None, zones=None, envelope=None, name="member"):
        self.router, self.models, self.g, self.zones, self.env, self.name = router, models, global_model, zones, envelope, name
        if zones is not None and router.kind != "quantile":
            raise ValueError("soft zones need a one-feature quantile router")
        if envelope is not None and global_model is None:
            raise ValueError("a fallback envelope needs the global model")

    @staticmethod
    def _df(m, X):
        return np.asarray(m.decision_function(X.reset_index(drop=True)), float).reshape(len(X), -1)[:, 0]

    def parts(self, X):
        """Routing quantities of each row: (a, b, w, inside or None, E)."""
        E = self.router.encode(X)
        r = self.router.assign_E(E)
        if self.zones is not None:
            a, b, w = self.zones.weights(E[:, self.router.j])
        else:
            a, b, w = r, r.copy(), np.zeros(len(r))
        ins = None if self.env is None else self.env.inside(E)
        return a, b, w, ins, E

    def predict(self, X, return_parts=False):
        a, b, w, ins, _ = self.parts(X)
        n, K = len(X), len(self.models)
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
                F[ii, k] = self._df(self.models[k], X.iloc[ii])
        G = np.full(n, np.nan)
        if ins is not None:
            ii = np.flatnonzero(need_g)
            if len(ii):
                G[ii] = self._df(self.g, X.iloc[ii])
            F = np.where(ins, F, G[:, None])
        i = np.arange(n)
        fa = F[i, a]
        fb = np.where(w > 0, F[i, b], 0.0)
        v = (1.0 - w) * fa + w * fb
        if return_parts:
            return v, dict(a=a, b=b, w=w, inside=ins, F=F, G=G)
        return v

    def export(self, names=None):
        e = dict(name=self.name, router=dict(kind=self.router.kind, rules=self.router.rules(),
                                             features=self.router.features_used()),
                 K=len(self.models), soft=None if self.zones is None else self.zones.export(),
                 fallback=None if self.env is None else self.env.export(names),
                 equation=("m(x) = (1 - w(x_j)) f~_a(x) + w(x_j) f~_b(x)" if self.zones is not None else
                           "m(x) = f~_{r(x)}(x)") + (
                     "; f~_k = g(x) if x is outside envelope k else f_k(x)" if self.env is not None else "; f~_k = f_k"))
        if self.router.kind == "quantile":
            e["router"]["cuts"] = self.router.cuts.tolist()
            e["router"]["feature"] = self.router.names[self.router.j]
        return e


class FinalSL:
    """s(x) = sum_j w_j col_j(x); yhat = clip(s, y_min, y_max). members: list of objects with predict(X)."""

    def __init__(self, names, members, weights, y_min, y_max):
        self.names, self.members = list(names), list(members)
        self.w, self.lo, self.hi = np.asarray(weights, float), float(y_min), float(y_max)

    def columns(self, X):
        return np.column_stack([np.asarray(m.predict(X), float).ravel() for m in self.members])

    def score(self, X, Z=None):
        Z = self.columns(X) if Z is None else Z
        return Z @ self.w

    def predict(self, X, Z=None):
        return clip(self.score(X, Z), self.lo, self.hi)

    def export(self):
        return dict(score="s(x) = sum_j w_j col_j(x) (NNLS on dev-train OOF, no intercept)",
                    prediction="yhat(x) = min(max(s(x), y_min), y_max)", columns=self.names, weights=self.w.tolist(),
                    y_min=self.lo, y_max=self.hi)


def rebuild_from_export(sl_export, member_exports, local_vals, global_vals, other_cols, xj_by_member, region_by_member,
                        inside_by_member):
    """Rebuild SCORE and PREDICTION from the JSON numbers only (no predictor object).
    local_vals[m]: n x K local values of piecewise (region) member m; global_vals[m]: n (or None); other_cols[name]: n values of
    the non-routed columns; xj_by_member[m]: routing feature values; region_by_member[m]: hard regions (from the
    exported cuts); inside_by_member[m]: n x K envelope flags or None. Returns (score, prediction)."""
    cols = []
    for nm in sl_export["columns"]:
        if nm in member_exports:
            e = member_exports[nm]
            F = np.asarray(local_vals[nm], float)
            ins = inside_by_member[nm]
            if ins is not None:
                F = np.where(ins, F, np.asarray(global_vals[nm], float)[:, None])
            r = region_by_member[nm]
            n = len(r)
            a, b, w = r.copy(), r.copy(), np.zeros(n)
            if e.get("soft") is not None:
                s = e["soft"]
                xj = np.asarray(xj_by_member[nm], float)
                for c in range(len(s["cuts"])):
                    lo, hi = s["zone_lo"][c], s["zone_hi"][c]
                    if hi <= lo:
                        continue
                    m = (xj >= lo) & (xj <= hi)
                    a[m], b[m] = c, c + 1
                    w[m] = np.clip((xj[m] - lo) / (hi - lo), 0.0, 1.0)
            i = np.arange(n)
            cols.append((1.0 - w) * F[i, a] + w * F[i, b])
        else:
            cols.append(np.asarray(other_cols[nm], float))
    s = np.column_stack(cols) @ np.asarray(sl_export["weights"], float)
    return s, clip(s, sl_export["y_min"], sl_export["y_max"])


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def timed(fn, *a, reps=1, **kw):
    t = time.perf_counter()
    for _ in range(reps):
        out = fn(*a, **kw)
    return out, (time.perf_counter() - t) / reps


__all__ = ["SoftZones", "BoxEnvelope", "KnnEnvelope", "member_values", "soft_oof", "select_rho", "nnls_stack", "clip",
           "SoftRoutedMember", "FinalSL", "rebuild_from_export", "RHO_GRID", "mid_ecdf", "json"]
