"""KKT screen for the order-2 (squared hinge) basis. This basis is APPROXIMATE HAL.

A column is prod_{j in S} ((x_j - u_j)_+)^2, |S| <= 3, with knots u_j from the data
(observed values or quantiles). No exact-HAL theory exists for this basis. We only claim
that the fit is the exact LASSO solution on the declared dictionary.

This is a small extension of the order-1 screen in bnb_hal/first_order/fo/screen.py.
We reuse its task table (outer knots of 0, 1 or 2 coordinates, plus one inner coordinate).
For each task we build the row weights w_i = r_i * prod_outer h(x_i). Then we sweep the rows
in descending x_l order. We keep, for the rows that are in (x_l >= p):
    S0 = sum w,  S1 = sum w (x - p),  S2 = sum w (x - p)^2.
When the reference p moves down to t (delta = p - t >= 0):
    S2 <- S2 + 2 delta S1 + delta^2 S0,   S1 <- S1 + delta S0.
At knot t the gradient sum is S2. We read it at every knot (knot mode). No skip bound.
"""
import numpy as np
from numba import get_num_threads, njit, prange

from ._paths import add_solver_paths

add_solver_paths()
from fo.screen import Screen  # noqa: E402


@njit(cache=True)
def _weights2(XT, KN, base, o1, k1, o2, k2, w):
    n = base.shape[0]
    t1 = KN[o1, k1] if o1 >= 0 else 0.0
    t2 = KN[o2, k2] if o2 >= 0 else 0.0
    for i in range(n):
        v = base[i]
        if o1 >= 0:
            h = XT[o1, i] - t1
            v = v * h * h if h > 0.0 else 0.0
        if o2 >= 0:
            h = XT[o2, i] - t2
            v = v * h * h if h > 0.0 else 0.0
        w[i] = v


@njit(cache=True)
def _sweep2(xs, od, kn, K, w, out):
    """Sweep one inner coordinate. Write the value at every knot to out. Return (max |g|, arg, sign)."""
    n = xs.shape[0]
    S0 = 0.0
    S1 = 0.0
    S2 = 0.0
    p = xs[0] if n > 0 else 0.0
    i = 0
    best = -1.0
    barg = -1
    bsg = 0.0
    for k in range(K):
        t = kn[k]
        while i < n and xs[i] >= t:
            wi = w[od[i]]
            if wi != 0.0:
                dd = p - xs[i]
                if dd > 0.0:
                    S2 += 2.0 * dd * S1 + dd * dd * S0
                    S1 += dd * S0
                p = xs[i]
                S0 += wi
            i += 1
        dd = p - t
        if dd > 0.0:
            S2 += 2.0 * dd * S1 + dd * dd * S0
            S1 += dd * S0
        p = t
        out[k] = S2
        a = abs(S2)
        if a > best:
            best = a
            barg = k
            bsg = 1.0 if S2 >= 0.0 else -1.0
    return best, barg, bsg


@njit(parallel=True, cache=True)
def eval_tasks2(XT, XS, OD, KN, KC, base, T, idx, out_max, out_arg, out_sgn, nth):
    N = idx.shape[0]
    n = base.shape[0]
    nch = min(N, nth * 16)
    if nch == 0:
        return
    Kmax = KN.shape[1]
    for c in prange(nch):
        w = np.empty(n)
        buf = np.empty(Kmax)
        lo = c * N // nch
        hi = (c + 1) * N // nch
        for q in range(lo, hi):
            t = idx[q]
            _weights2(XT, KN, base, T[t, 0], T[t, 1], T[t, 2], T[t, 3], w)
            l = T[t, 4]
            b, a, s = _sweep2(XS[l], OD[l], KN[l], KC[l], w, buf)
            out_max[t] = b
            out_arg[t] = a
            out_sgn[t] = s


class Screen2(Screen):
    """Exact screen of the squared-hinge dictionary (knot mode, every task at every call)."""

    def __init__(self, Xs, knots, m):
        # deg=1 builds the same task table; the bound tables are not used (skip=False).
        super().__init__(Xs, knots, m, 1, lat=False, skip=False)
        self.deg = 2

    def _eval(self, r):
        nt = self.T.shape[0]
        idx = np.arange(nt, dtype=np.int64)
        om = np.empty(nt)
        oa = np.empty(nt, dtype=np.int64)
        os_ = np.empty(nt)
        eval_tasks2(self.XT, self.XS, self.OD, self.KN, self.KC, np.ascontiguousarray(r, dtype=np.float64),
                    self.T, idx, om, oa, os_, get_num_threads())
        return om, oa, os_

    def run(self, r, lam, tol=1e-9, full=False, top=None):
        n = self.n
        thr = n * lam * (1.0 + tol)
        om, oa, os_ = self._eval(r)
        mx = float(om.max()) / n if om.size else 0.0
        vi = np.flatnonzero(om > thr)
        if top is not None and vi.size > top:
            vi = vi[np.argsort(-om[vi])[:top]]
        viol = [(self.key(t, oa[t]), os_[t] * om[t] / n) for t in vi]
        self.stats["calls"] += 1
        return dict(max_ratio=mx / lam if lam > 0 else np.inf, viol=viol, certified=vi.size == 0,
                    n_eval=int(om.size), n_tasks=int(om.size))

    def max_abs(self, r):
        om, oa, os_ = self._eval(r)
        t = int(np.argmax(om))
        return float(om[t]) / self.n, self.key(t, oa[t]), float(os_[t])
