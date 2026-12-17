r"""Round 26 P0: piecewise (region) members (plumbing only; P1 runs the experiments).

A piecewise (region) member has an EXPLICIT router and K local models. The predictor evaluates ONE local model per row:
    f(x) = sum_k 1[r(x) = k] f_k(x),   r(x) in {0, .., K-1}.
The router parameters are plain numbers. They are stored in the member pickle AND in the checkpoint (action info, JSON).
So the routing is exactly reproducible from the artifact.

Routers (label-free; fit on the training X only):
  CentroidRouter  standardized nearest centroid. z = (x_F - mu) / sd on the router features F. r(x) = argmax_k s_k(z),
                  s_k(z) = 2 c_k^T z - ||c_k||^2 (= nearest centroid; ties go to the smallest k). Centroids from k-means
                  (sklearn KMeans, fixed seed) on the standardized training rows, or given explicitly.
                  Routing inequalities: region a wins over region b iff 2 (c_b - c_a)^T z <= ||c_b||^2 - ||c_a||^2.
  ThresholdRouter axis thresholds on named features. bin_j(x) = #{t in T_j : x_j > t} (so x_j <= t goes to the lower
                  bin). r(x) = mixed-radix index of (bin_1, .., bin_m). K = prod_j (|T_j| + 1).

Interpretability (runs/logs/r10/DECISIONS_user.md, "REVISION"):
  (1) routing inequalities: router.export() (centroid: mu, sd, centroids, the pairwise half-spaces; threshold: the
      per-region axis intervals);
  (2) local functions reconstruct exactly: RoutedPredictor.reconstruct(X) gives the region and the local value of
      every row; the gated sum equals predict(X) exactly;
  (3) conditional_response(x0, j, ...): with all other features fixed at x0, the exact routing intervals along
      feature j and ONE exact piecewise curve. Centroid cells are convex, so a line meets at most K intervals;
  (4) gated components: decompose(X) keys every local part by its region; the gate depends on the router features
      (export lists them);
  (5) complexity: complexity() reports K, the router feature count, the half-space count and the local part count.
      A piecewise (region) member is NOT as simple as a pairwise term. Do not claim it.
Status: research library only. No regime list contains a routed action yet (P1 decides).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _as_frame(X, columns=None):
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame().T
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[None, :]
    return pd.DataFrame(X, columns=columns if columns is not None else list(range(X.shape[1])))


def _numeric_cols(X: pd.DataFrame):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


# ================================================================================================= routers
class CentroidRouter:
    kind = "centroid"

    def __init__(self, features, mu, sd, centroids):
        self.features = list(features)
        self.mu = np.asarray(mu, float)
        self.sd = np.asarray(sd, float)
        self.centroids = np.asarray(centroids, float)          # K x |F|, standardized units
        self.K = int(self.centroids.shape[0])

    @classmethod
    def fit(cls, X, k=4, seed=20261201, features=None, n_init=4):
        """Label-free fit on the training X. features: router features (default: all numeric columns)."""
        from sklearn.cluster import KMeans
        X = _as_frame(X)
        F = list(features) if features is not None else _numeric_cols(X)
        if not F:
            raise ValueError("centroid router: no numeric router feature")
        A = X[F].to_numpy(float)
        mu = A.mean(0)
        sd = A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        km = KMeans(n_clusters=int(k), n_init=n_init, random_state=int(seed)).fit((A - mu) / sd)
        return cls(F, mu, sd, km.cluster_centers_)

    def z(self, X):
        X = _as_frame(X)
        return (X[self.features].to_numpy(float) - self.mu) / self.sd

    def scores(self, X):
        C = self.centroids
        return 2.0 * self.z(X) @ C.T - np.sum(C * C, 1)[None, :]

    def route(self, X):
        return np.argmax(self.scores(X), axis=1).astype(int)     # first max: ties go to the smallest k

    def export(self):
        C = self.centroids
        sq = np.sum(C * C, 1)
        ineq = []
        for a in range(self.K):
            for b in range(self.K):
                if a != b:          # region a beats b iff 2 (c_b - c_a)^T z <= ||c_b||^2 - ||c_a||^2
                    ineq.append(dict(a=a, b=b, normal=(2.0 * (C[b] - C[a])).tolist(), rhs=float(sq[b] - sq[a])))
        return dict(kind=self.kind, K=self.K, features=[str(f) for f in self.features], mu=self.mu.tolist(),
                    sd=self.sd.tolist(), centroids=C.tolist(),
                    rule="r(x) = argmax_k 2 c_k^T z - ||c_k||^2, z = (x_F - mu) / sd; ties: smallest k",
                    inequalities=ineq,
                    inequality_form="region a over b iff normal^T z <= rhs, normal = 2 (c_b - c_a), "
                                    "rhs = ||c_b||^2 - ||c_a||^2")

    @classmethod
    def from_export(cls, e):
        return cls(e["features"], e["mu"], e["sd"], e["centroids"])

    def line(self, x0, j):
        """Scores along feature j with the other features at x0: s_k(t) = a_k + b_k t. Returns (a, b)."""
        x0 = _as_frame(x0).iloc[[0]]
        s0 = self.scores(x0)[0]
        if j not in self.features:
            return s0, np.zeros(self.K)
        i = self.features.index(j)
        b = 2.0 * self.centroids[:, i] / self.sd[i]
        t0 = float(x0[j].iloc[0])
        return s0 - b * t0, b

    def intervals(self, x0, j, lo, hi):
        """Exact routing intervals of t = x_j in [lo, hi] (others at x0). Upper envelope of K lines: at most K pieces.
        Returns a list of (t_start, t_end, region). Interval i is [t_start, t_end) except the last, which is closed."""
        a, b = self.line(x0, j)
        lo, hi = float(lo), float(hi)
        out = []
        t = lo
        r = int(np.argmax(a + b * t))
        # at t = lo a tie is broken like route(): first max. Right after a tie, the larger slope wins.
        tied = np.flatnonzero(np.isclose(a + b * t, (a + b * t)[r], rtol=0, atol=1e-12 * (1 + abs((a + b * t)[r]))))
        if len(tied) > 1:
            r = int(tied[np.argmax(b[tied])])
        seen = 0
        while True:
            seen += 1
            nxt, who = math.inf, None
            for k in range(self.K):
                if k != r and b[k] > b[r]:
                    tc = (a[r] - a[k]) / (b[k] - b[r])
                    if tc > t and (tc < nxt or (tc == nxt and (b[k] > b[who] or (b[k] == b[who] and k < who)))):
                        nxt, who = tc, k
            if who is None or nxt >= hi or seen > self.K:
                out.append((t, hi, r))
                break
            out.append((t, nxt, r))
            t, r = nxt, who
        return out


class ThresholdRouter:
    kind = "threshold"

    def __init__(self, features, thresholds):
        self.features = list(features)
        self.thresholds = [sorted(float(v) for v in T) for T in thresholds]
        if len(self.features) != len(self.thresholds):
            raise ValueError("one threshold list per router feature")
        self.radix = [len(T) + 1 for T in self.thresholds]
        self.K = int(np.prod(self.radix))

    @classmethod
    def fit(cls, X, features, thresholds=None, quantiles=(0.5,)):
        """Label-free: explicit thresholds, or training quantiles of each router feature."""
        X = _as_frame(X)
        if thresholds is None:
            thresholds = [sorted(set(np.quantile(X[f].to_numpy(float), list(quantiles)).tolist())) for f in features]
        return cls(features, thresholds)

    def bins(self, X):
        X = _as_frame(X)
        return np.column_stack([np.searchsorted(np.asarray(T), X[f].to_numpy(float), side="left")
                                for f, T in zip(self.features, self.thresholds)]).astype(int)

    def route(self, X):
        B = self.bins(X)
        r = np.zeros(len(B), int)
        for j, R in enumerate(self.radix):
            r = r * R + B[:, j]
        return r

    def region_box(self, k):
        """Axis intervals (lower, upper] of region k, one per router feature."""
        box = []
        for j in reversed(range(len(self.radix))):
            k, bj = divmod(k, self.radix[j])
            T = self.thresholds[j]
            box.append(dict(feature=str(self.features[j]), lower=(-math.inf if bj == 0 else T[bj - 1]),
                            upper=(math.inf if bj == len(T) else T[bj])))
        return box[::-1]

    def export(self):
        return dict(kind=self.kind, K=self.K, features=[str(f) for f in self.features], thresholds=self.thresholds,
                    rule="bin_j = #{t in T_j: x_j > t}; region = mixed-radix index of the bins",
                    regions=[dict(region=k, box=self.region_box(k)) for k in range(self.K)],
                    inequality_form="region k iff lower < x_f <= upper for every router feature f")

    @classmethod
    def from_export(cls, e):
        return cls(e["features"], e["thresholds"])

    def intervals(self, x0, j, lo, hi):
        x0 = _as_frame(x0).iloc[[0]]
        lo, hi = float(lo), float(hi)
        cuts = []
        if j in self.features:
            T = self.thresholds[self.features.index(j)]
            cuts = [t for t in T if lo <= t < hi]
        # x_j <= t is the lower bin. So here a piece is (start, end] (the first piece also holds lo).
        edges = [lo] + cuts + [hi]
        out = []
        for s, e in zip(edges[:-1], edges[1:]):
            xm = x0.copy()
            xm[j] = 0.5 * (s + e)
            out.append((s, e, int(self.route(xm)[0])))
        return out


def router_from_export(e):
    return {"centroid": CentroidRouter, "threshold": ThresholdRouter}[e["kind"]].from_export(e)


# ================================================================================================= predictor
class RoutedPredictor:
    """f(x) = f_{r(x)}(x). models: list of K predictors with predict(DataFrame). Each row calls ONE local model."""

    def __init__(self, router, models, columns=None):
        if len(models) != router.K:
            raise ValueError(f"{len(models)} local models for K = {router.K}")
        self.router, self.models, self.columns = router, list(models), columns
        self.router_export = router.export()          # plain numbers; also written to the checkpoint info

    def _frame(self, X):
        return _as_frame(X, self.columns)

    def reconstruct(self, X):
        X = self._frame(X)
        r = self.router.route(X)
        loc = np.zeros(len(X))
        for k in np.unique(r):
            i = np.flatnonzero(r == k)
            loc[i] = np.asarray(self.models[k].predict(X.iloc[i].reset_index(drop=True)), float).ravel()
        return dict(region=r, local=loc, value=loc.copy())

    def predict(self, X):
        return self.reconstruct(X)["value"]

    def decompose(self, X):
        """Gated parts {f"r{k}|{S}": 1[r(x)=k] f_{k,S}(x)}. A local model without decompose() is one part "r{k}|all".
        The sum over all keys equals predict(X) exactly. The gate depends on the router features."""
        X = self._frame(X)
        r = self.router.route(X)
        parts = {}
        for k, m in enumerate(self.models):
            i = np.flatnonzero(r == k)
            if hasattr(m, "decompose"):
                dk = m.decompose(X.iloc[i].reset_index(drop=True)) if len(i) else {}
                for S, v in dk.items():
                    parts.setdefault(f"r{k}|{S}", np.zeros(len(X)))[i] = np.asarray(v, float)
            else:
                p = np.zeros(len(X))
                if len(i):
                    p[i] = np.asarray(m.predict(X.iloc[i].reset_index(drop=True)), float).ravel()
                parts[f"r{k}|all"] = p
        return parts

    def conditional_response(self, x0, j, grid=None, range_=None, n_grid=201):
        """Exact conditional response along feature j with every other feature at x0.
        grid: values of x_j (sorted inside); or range_ = (lo, hi) with n_grid points (the interval endpoints are
        added to the grid). Returns dict(intervals=[(start, end, region)], grid, region, values, n_intervals).
        values[i] = f_{region(t_i)}(x0 with x_j = t_i): each grid point uses the local model of its interval."""
        x0 = self._frame(x0).iloc[[0]].reset_index(drop=True)
        if grid is None:
            if range_ is None:
                raise ValueError("give grid or range_")
            lo, hi = float(range_[0]), float(range_[1])
            grid = np.linspace(lo, hi, int(n_grid))
        grid = np.sort(np.asarray(grid, float))
        lo, hi = float(grid[0]), float(grid[-1])
        ivs = self.router.intervals(x0, j, lo, hi)
        if range_ is not None:
            grid = np.unique(np.concatenate([grid, [s for s, _, _ in ivs] + [hi]]))
        reg = np.empty(len(grid), int)
        for n, (s, e, k) in enumerate(ivs):
            last = n == len(ivs) - 1
            m = (grid >= s) & ((grid <= e) if last else (grid < e))
            reg[m] = k
        # A grid point ON an interval endpoint is a tie of two regions. There the router's own tie rule decides
        # (centroid: smallest k; threshold: x_j <= t is the lower bin), so the curve equals predict() at every point.
        ends = np.array([s for s, _, _ in ivs] + [e for _, e, _ in ivs], float)
        on = np.isin(grid, ends)
        if on.any():
            Xg = pd.concat([x0] * int(on.sum()), ignore_index=True)
            Xg[j] = grid[on]
            reg[on] = self.router.route(Xg)
        vals = np.zeros(len(grid))
        for k in np.unique(reg):
            i = np.flatnonzero(reg == k)
            Xg = pd.concat([x0] * len(i), ignore_index=True)
            Xg[j] = grid[i]
            vals[i] = np.asarray(self.models[k].predict(Xg), float).ravel()
        return dict(feature=str(j), intervals=[(float(s), float(e), int(k)) for s, e, k in ivs], grid=grid,
                    region=reg, values=vals, n_intervals=len(ivs), K=self.router.K)

    def complexity(self):
        e = self.router_export
        n_parts = []
        for m in self.models:
            n_parts.append(len(getattr(m, "part_names_", []) or []) or None)
        return dict(K=self.router.K, router_kind=e["kind"], router_features=len(e["features"]),
                    halfspaces=len(e.get("inequalities", [])) or sum(
                        2 * len(T) for T in e.get("thresholds", [])),
                    local_parts=n_parts,
                    note="gated function of the router features; not comparable to a pairwise term")


# ================================================================================================= fit
def fit_router(X, spec: dict):
    kind = spec.get("kind", "centroid")
    if kind == "centroid":
        if spec.get("centroids") is not None:
            return CentroidRouter(spec["features"], spec["mu"], spec["sd"], spec["centroids"])
        return CentroidRouter.fit(X, k=int(spec.get("k", 4)), seed=int(spec.get("seed", 20261201)),
                                  features=spec.get("features"), n_init=int(spec.get("n_init", 4)))
    if kind == "threshold":
        return ThresholdRouter.fit(X, spec["features"], spec.get("thresholds"), tuple(spec.get("quantiles", (0.5,))))
    raise ValueError(kind)


def fit_routed(X, y, foldid, router_spec, make_local, Xt=None, min_rows=20):
    """Fit a piecewise (region) member. The router is fit on the training X (label-free). Region k gets ONE local model, fit on
    the training rows of region k with the outer fold ids of those rows. make_local() returns an object with
    fit(X, y, foldid) -> OOF on its rows (each row predicted by a model that did not see its fold) and predict(X).
    The routed OOF of row i is the OOF of its region model (geometric partition, O2 rule).
    Returns dict(oof, te, model, info). Raises ValueError when a region has < min_rows rows or misses a fold."""
    X = _as_frame(X)
    y = np.asarray(y, float)
    foldid = np.asarray(foldid)
    router = fit_router(X, router_spec)
    r = router.route(X)
    folds = np.unique(foldid)
    oof = np.zeros(len(y))
    models, sizes, infos = [], [], []
    for k in range(router.K):
        i = np.flatnonzero(r == k)
        sizes.append(int(len(i)))
        if len(i) < min_rows or len(np.unique(foldid[i])) < len(folds):
            raise ValueError(f"region {k}: {len(i)} rows, folds {sorted(np.unique(foldid[i]).tolist())}")
        m = make_local()
        o = m.fit(X.iloc[i].reset_index(drop=True), y[i], foldid[i])
        oof[i] = np.asarray(o, float).ravel()
        models.append(m)
        infos.append(getattr(m, "info_", None))
    model = RoutedPredictor(router, models, columns=list(X.columns))
    te = None if Xt is None else model.predict(_as_frame(Xt, list(X.columns)))
    info = dict(router=model.router_export, region_sizes=sizes, local_info=infos, complexity=model.complexity())
    return dict(oof=oof, te=te, model=model, info=info)


# ================================================================================================= test local learner
class RidgeLocal:
    """Small local learner for tests and plumbing checks: ridge on the numeric columns, OOF by the given folds.
    decompose(): one part per feature ("x_<name>") plus "const"; the sum equals predict exactly."""

    def __init__(self, lam=1e-3):
        self.lam = float(lam)

    def _A(self, X):
        return X[self.cols_].to_numpy(float)

    def _solve(self, A, y):
        mu = A.mean(0)
        Ac = A - mu
        w = np.linalg.solve(Ac.T @ Ac + self.lam * np.eye(A.shape[1]), Ac.T @ (y - y.mean()))
        return w, float(y.mean() - mu @ w)

    def fit(self, X, y, foldid):
        X = _as_frame(X)
        self.cols_ = _numeric_cols(X)
        A = self._A(X)
        oof = np.zeros(len(y))
        for v in np.unique(foldid):
            tr = foldid != v
            w, b = self._solve(A[tr], y[tr])
            oof[~tr] = A[~tr] @ w + b
        self.w_, self.b_ = self._solve(A, y)
        self.part_names_ = [f"x_{c}" for c in self.cols_] + ["const"]
        self.info_ = dict(n=int(len(y)))
        return oof

    def predict(self, X):
        return self._A(_as_frame(X)) @ self.w_ + self.b_

    def decompose(self, X):
        A = self._A(_as_frame(X))
        d = {f"x_{c}": A[:, j] * self.w_[j] for j, c in enumerate(self.cols_)}
        d["const"] = np.full(len(A), self.b_)
        return d


def act_routed_test(data, a):
    """Runner action (test / plumbing): piecewise (region) member with RidgeLocal regions. params: router (spec dict)."""
    p = a["params"]
    X = _as_frame(data["X"])
    Xt = None if data.get("Xt") is None else _as_frame(data["Xt"], list(X.columns))
    return fit_routed(X, data["y"], data["foldid"], p["router"], lambda: RidgeLocal(p.get("lam", 1e-3)), Xt,
                      int(p.get("min_rows", 20)))
