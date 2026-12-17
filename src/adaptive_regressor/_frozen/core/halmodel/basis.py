"""HAL dictionaries and the exact gradient engines that search them.

A column is a key: a tuple of (coordinate, knot) pairs, sorted by coordinate.
  smoothness 0: prod_j 1[x_j >= u_j]          (indicator HAL, exact)
  smoothness 1: prod_j (x_j - u_j)_+          (first-order HAL, exact on the {0} + data lattice)
  smoothness 2: prod_j ((x_j - u_j)_+)^2      (APPROXIMATE: data knots, no exact theory)

An engine belongs to one problem (the rows of the full data or of one CV training fold).
engine.screen(v, lam) returns the exact max over ALL columns of |sum_i h_c(x_i) v_i| / n,
and the worst violators. The engines are our solver code:
  smoothness 0: hal_e2e.engine (Fenwick dominance sums) when the dictionary fits in memory,
                else fo.screen.Screen with deg 0;
  smoothness 1: fo.screen.Screen with deg 1 (knot mode);
  smoothness 2: halmodel.screen2.Screen2 (small extension of fo.screen).
"""
import itertools

import numpy as np

from ._paths import add_solver_paths

add_solver_paths()
from fo.screen import Screen  # noqa: E402
from hal_e2e.engine import Data, Dictionary, dominance_sums, make_knots  # noqa: E402

from .screen2 import Screen2  # noqa: E402

E2E_MAX_P = 20_000_000


# ----------------------------------------------------------------------------- knots

def quantile_knots(X, K, smoothness):
    """Knots per column, ascending.

    smoothness 0: e2e lower-quantile knots at k/(K+1) (K=None: every value but the smallest).
    smoothness 1, 2: the smallest value (gives the linear term) and the inverted-CDF quantiles
    at k/K, k = 1..K-1, less the largest value (its hinge is zero). K=None: every value but the largest.
    """
    X = np.asarray(X, dtype=np.float64)
    if smoothness == 0:
        return [np.ascontiguousarray(k) for k in make_knots(X, K)]
    out = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if K is None or u.size <= K + 1:
            k = u
        else:
            k = np.unique(np.quantile(X[:, j], np.arange(K) / float(K), method="inverted_cdf"))
        out.append(np.ascontiguousarray(k[k < u[-1]]))
    return out


def lattice_knots(X, smoothness):
    """Exact lattice. Smoothness 1: {0} + observed values (data scaled to [0, 1], so 0 = minimum)."""
    if smoothness == 0:
        return quantile_knots(X, None, 0)
    out = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        k = np.union1d(u, [0.0])
        out.append(np.ascontiguousarray(k[k < u[-1]]))
    return out


def n_columns(knots, m):
    e = np.zeros(m + 1)
    e[0] = 1.0
    for k in knots:
        for q in range(m, 0, -1):
            e[q] += len(k) * e[q - 1]
    return float(e[1:].sum())


def n_tasks(knots, m):
    """Number of fo-screen tasks (outer knot tuple + inner coordinate)."""
    K = np.array([len(k) for k in knots], dtype=np.float64)
    act = K[K > 0]
    d = act.size
    t = float(d)
    if m >= 2:
        # pairs j < l: K_j tasks each
        t += float(sum(act[j] * (d - 1 - j) for j in range(d)))
    if m >= 3:
        for j in range(d):
            for k in range(j + 1, d):
                t += act[j] * act[k] * (d - 1 - k)
    return t


# ----------------------------------------------------------------------------- columns

def eval_key(X, key, s):
    c = np.ones(X.shape[0])
    for j, u in key:
        h = X[:, j] - u
        if s == 0:
            c *= (h >= 0.0)
        elif s == 1:
            c *= np.maximum(h, 0.0)
        else:
            c *= np.maximum(h, 0.0) ** 2
    return c


def eval_keys(X, keys, s):
    X = np.asarray(X, dtype=np.float64)
    H = np.empty((X.shape[0], len(keys)))
    for i, k in enumerate(keys):
        H[:, i] = eval_key(X, k, s)
    return H


def all_keys(knots, m):
    """Every key of order 1..m (brute force; tests only)."""
    d = len(knots)
    keys = []
    for q in range(1, m + 1):
        for S in itertools.combinations(range(d), q):
            for us in itertools.product(*[knots[j] for j in S]):
                keys.append(tuple(zip(S, (float(u) for u in us))))
    return keys


# ----------------------------------------------------------------------------- engines

def _cut_det(vi, a, top, rnd=False):
    """Round 21 det_ties: the top violators by (-|g|, column id). Equal |g| -> the smaller column id.
    rnd (FAST det_round, stream E variant): |g| rounded down to 1e-12 of the largest |g| first, so
    near-ties from rounding (e.g. twin sums from different Fenwick paths) also go by column id."""
    a = a[vi]
    if rnd and a.size:
        a = np.floor(a / (1e-12 * float(a.max())))
    return vi[np.lexsort((vi, -a))[:top]]


class E2EEngine:
    """Order 0 via hal_e2e Fenwick dominance sums: every column sum at once."""
    name = "e2e-fenwick"
    det = False                      # round 21 det_ties (set per engine by path.Problem(det=True))
    det_round = False                # round 21 det_round (stream E variant; set by the estimator)

    def __init__(self, X, knots, m):
        self.dic = Dictionary(knots, m)
        self.data = Data(X, self.dic)
        self.n = X.shape[0]

    def _key(self, c):
        S, t = self.dic.key(int(c))
        return tuple((int(j), float(self.dic.knots[j][s])) for j, s in zip(S, t))

    def screen(self, v, lam, tol=1e-9, top=None, full=False):
        g = dominance_sums(self.data, np.asarray(v, dtype=np.float64)[:, None])[:, 0] / self.n
        a = np.abs(g)
        mx = float(a.max()) if a.size else 0.0
        vi = np.flatnonzero(a > lam * (1.0 + tol))
        if top is not None and vi.size > top:
            vi = _cut_det(vi, a, top, self.det_round) if self.det else vi[np.argsort(-a[vi])[:top]]
        return dict(max_ratio=mx / lam if lam > 0 else np.inf,
                    viol=[(self._key(c), float(g[c])) for c in vi], certified=vi.size == 0)

    def screen_sums(self, s, lam, tol=1e-9, top=None):
        """screen() from raw column sums s = sum_i phi_c(x_i) v_i of this problem's rows (round 19
        batch_screen). The same steps as screen() after the engine pass."""
        g = s / self.n
        a = np.abs(g)
        mx = float(a.max()) if a.size else 0.0
        vi = np.flatnonzero(a > lam * (1.0 + tol))
        if top is not None and vi.size > top:
            vi = _cut_det(vi, a, top, self.det_round) if self.det else vi[np.argsort(-a[vi])[:top]]
        return dict(max_ratio=mx / lam if lam > 0 else np.inf,
                    viol=[(self._key(c), float(g[c])) for c in vi], certified=vi.size == 0)

    def max_abs(self, v):
        g = dominance_sums(self.data, np.asarray(v, dtype=np.float64)[:, None])[:, 0] / self.n
        c = int(np.argmax(np.abs(g)))
        return float(abs(g[c])), self._key(c)


class FOEngine:
    """Orders 0 and 1 via fo.screen.Screen (knot mode, safe skip bound)."""

    def __init__(self, X, knots, m, deg):
        self.sc = Screen(X, [np.ascontiguousarray(k[::-1]) for k in knots], m, deg, lat=False, skip=True)
        self.name = f"fo-screen-deg{deg}"

    def screen(self, v, lam, tol=1e-9, top=None, full=False):
        out = self.sc.run(np.asarray(v, dtype=np.float64), lam, tol=tol, full=full, top=top)
        return dict(max_ratio=out["max_ratio"], viol=out["viol"], certified=out["certified"])

    def max_abs(self, v):
        g, k, _ = self.sc.max_abs(np.asarray(v, dtype=np.float64))
        return g, k


class Screen2Engine(FOEngine):
    """Order 2 (approximate HAL) via Screen2."""

    def __init__(self, X, knots, m):
        self.sc = Screen2(X, [np.ascontiguousarray(k[::-1]) for k in knots], m)
        self.name = "screen2-deg2"


class Basis:
    """A declared HAL dictionary: smoothness s, order m and knots (ascending, in the basis units)."""

    def __init__(self, smoothness, m, knots):
        self.s = int(smoothness)
        self.m = int(m)
        self.knots = [np.ascontiguousarray(np.asarray(k, dtype=np.float64)) for k in knots]
        self.p = n_columns(self.knots, self.m)
        self.tasks = n_tasks(self.knots, self.m)

    def engine(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.s == 0:
            K = max((len(k) for k in self.knots), default=0)
            if self.p <= E2E_MAX_P and (self.m <= 2 or K <= 64):
                return E2EEngine(X, self.knots, self.m)
            return FOEngine(X, self.knots, self.m, 0)
        if self.s == 1:
            return FOEngine(X, self.knots, self.m, 1)
        return Screen2Engine(X, self.knots, self.m)

    def columns(self, X, keys):
        return eval_keys(X, keys, self.s)
