"""Exact KKT screen over the full first-order (or zeroth-order) lattice.

A task fixes the outer knots (0, 1 or 2 coordinates) and one inner coordinate l.
For the task we build the row weights w_i = r_i * prod_outer h(x_i), then we sweep the rows
in descending x_l order and get g at every knot of l with the recurrence
    G(t_next) = G(t) + (t - t_next) * W(t),   W(t) = sum_{in rows, x_l >= t} w_i.
This is the (x - t) form: no large terms cancel. W and G use Neumaier compensated sums.
Tied x values all enter before we read a knot.

Lattice mode (lat=True): g is linear in t_l between the x_l values of the rows that are in,
so we read g only at those values and at the lowest knot. The maximum is exact.
Knot mode (lat=False): we read g at every knot (needed for a non-lattice dictionary and for
the full violator set).

Safe skip (sequential bound): for a task with stored bound U (valid at residual r0),
    max |g(r)| <= U + (1/n) sum_{orthant} |r_i - r0_i| prod_outer h(x_i) * (x_il - lo_l)_+,
because the inner hinge is at most (x_il - lo_l)_+ (deg 1) or 1 (deg 0). We evaluate a task
only when this bound is above the threshold. Skipped tasks are certified by the bound.
"""
import numpy as np
from numba import njit, prange, get_num_threads  # noqa: F401

from .lattice import is_pure_linear


@njit(cache=True, inline="always")
def _nadd(s, c, x):
    t = s + x
    if abs(s) >= abs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    return t, c


@njit(cache=True)
def _weights(XT, KN, base, o1, k1, o2, k2, mul, mlo, deg, w):
    n = base.shape[0]
    t1 = KN[o1, k1] if o1 >= 0 else 0.0
    t2 = KN[o2, k2] if o2 >= 0 else 0.0
    for i in range(n):
        v = base[i]
        if o1 >= 0:
            h = XT[o1, i] - t1
            if deg == 1:
                v = v * h if h > 0.0 else 0.0
            elif h < 0.0:
                v = 0.0
        if o2 >= 0:
            h = XT[o2, i] - t2
            if deg == 1:
                v = v * h if h > 0.0 else 0.0
            elif h < 0.0:
                v = 0.0
        if mul >= 0:
            h = XT[mul, i] - mlo
            v = v * h if h > 0.0 else 0.0
        w[i] = v


@njit(cache=True)
def _sweep(xs, od, kn, K, w, deg, lat, out):
    """Sweep one inner coordinate. Returns (max |g|, argmax knot, sign). out (len >= K) gets
    every knot value when lat is False; otherwise out is not written."""
    n = xs.shape[0]
    Ws = 0.0
    Wc = 0.0
    Gs = 0.0
    Gc = 0.0
    p = xs[0] if n > 0 else 0.0
    i = 0
    dirty = False
    best = -1.0
    barg = -1
    bsg = 0.0
    for k in range(K):
        t = kn[k]
        while i < n and xs[i] >= t:
            wi = w[od[i]]
            if wi != 0.0:
                if deg == 1:
                    dd = p - xs[i]
                    if dd > 0.0:
                        Gs, Gc = _nadd(Gs, Gc, dd * (Ws + Wc))
                    p = xs[i]
                Ws, Wc = _nadd(Ws, Wc, wi)
                dirty = True
            i += 1
        if deg == 1:
            dd = p - t
            if dd > 0.0:
                Gs, Gc = _nadd(Gs, Gc, dd * (Ws + Wc))
            p = t
        if (not lat) or dirty or k == K - 1:
            val = (Gs + Gc) if deg == 1 else (Ws + Wc)
            if not lat:
                out[k] = val
            a = abs(val)
            if a > best:
                best = a
                barg = k
                bsg = 1.0 if val >= 0.0 else -1.0
            dirty = False
    return best, barg, bsg


@njit(parallel=True, cache=True)
def eval_tasks(XT, XS, OD, KN, KC, base, deg, lat, T, idx, out_max, out_arg, out_sgn, nth):
    """Exact max |g| (raw sum, not divided by n) of each task in idx."""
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
            o1 = T[t, 0]
            k1 = T[t, 1]
            o2 = T[t, 2]
            k2 = T[t, 3]
            l = T[t, 4]
            _weights(XT, KN, base, o1, k1, o2, k2, -1, 0.0, deg, w)
            b, a, s = _sweep(XS[l], OD[l], KN[l], KC[l], w, deg, lat, buf)
            out_max[t] = b
            out_arg[t] = a
            out_sgn[t] = s


@njit(parallel=True, cache=True)
def full_values(XT, XS, OD, KN, KC, base, deg, D, MLO, out, nth):
    """Every knot value of each derived task D[q] = (o1, k1, inner, mul). out: (len(D), Kmax)."""
    N = D.shape[0]
    n = base.shape[0]
    nch = min(N, nth * 16)
    if nch == 0:
        return
    for c in prange(nch):
        w = np.empty(n)
        lo = c * N // nch
        hi = (c + 1) * N // nch
        for q in range(lo, hi):
            o1 = D[q, 0]
            k1 = D[q, 1]
            l = D[q, 2]
            mul = D[q, 3]
            mlo = MLO[mul] if mul >= 0 else 0.0
            _weights(XT, KN, base, o1, k1, -1, -1, mul, mlo, deg, w)
            _sweep(XS[l], OD[l], KN[l], KC[l], w, deg, False, out[q])


GB = 8   # tasks per grouped sweep


@njit(cache=True)
def _sweep_group(xs, od, kn, K, w, B, deg, lat, bm, ba, bs):
    """Sweep one inner coordinate for B tasks at once. w: (n, GB) weights. One shared position p
    is valid for all B: G_b(t_next) = G_b(t) + (t - t_next) W_b(t) holds for every b."""
    n = xs.shape[0]
    Ws = np.zeros(GB)
    Wc = np.zeros(GB)
    Gs = np.zeros(GB)
    Gc = np.zeros(GB)
    for b in range(B):
        bm[b] = -1.0
        ba[b] = -1
        bs[b] = 0.0
    p = xs[0] if n > 0 else 0.0
    i = 0
    dirty = False
    for k in range(K):
        t = kn[k]
        while i < n and xs[i] >= t:
            row = od[i]
            anyw = False
            for b in range(B):
                if w[row, b] != 0.0:
                    anyw = True
                    break
            if anyw:
                if deg == 1:
                    dd = p - xs[i]
                    if dd > 0.0:
                        for b in range(B):
                            Gs[b], Gc[b] = _nadd(Gs[b], Gc[b], dd * (Ws[b] + Wc[b]))
                    p = xs[i]
                for b in range(B):
                    wi = w[row, b]
                    if wi != 0.0:
                        Ws[b], Wc[b] = _nadd(Ws[b], Wc[b], wi)
                dirty = True
            i += 1
        if deg == 1:
            dd = p - t
            if dd > 0.0:
                for b in range(B):
                    Gs[b], Gc[b] = _nadd(Gs[b], Gc[b], dd * (Ws[b] + Wc[b]))
            p = t
        if (not lat) or dirty or k == K - 1:
            for b in range(B):
                val = (Gs[b] + Gc[b]) if deg == 1 else (Ws[b] + Wc[b])
                a = abs(val)
                if a > bm[b]:
                    bm[b] = a
                    ba[b] = k
                    bs[b] = 1.0 if val >= 0.0 else -1.0
            dirty = False


@njit(parallel=True, cache=True)
def eval_tasks_grouped(XT, XS, OD, KN, KC, base, deg, lat, T, idx, gst, out_max, out_arg, out_sgn, nth):
    """As eval_tasks, but tasks idx[gst[g]:gst[g+1]] (same inner sweep, different first knot)
    share one sweep."""
    G = gst.shape[0] - 1
    n = base.shape[0]
    nch = min(G, nth * 16)
    if nch == 0:
        return
    for c in prange(nch):
        w = np.empty((n, GB))
        col = np.empty(n)
        bm = np.empty(GB)
        ba = np.empty(GB, dtype=np.int64)
        bs = np.empty(GB)
        lo = c * G // nch
        hi = (c + 1) * G // nch
        for g in range(lo, hi):
            B = gst[g + 1] - gst[g]
            for b in range(B):
                t = idx[gst[g] + b]
                _weights(XT, KN, base, T[t, 0], T[t, 1], T[t, 2], T[t, 3], -1, 0.0, deg, col)
                for i in range(n):
                    w[i, b] = col[i]
            t0 = idx[gst[g]]
            l = T[t0, 4]
            _sweep_group(XS[l], OD[l], KN[l], KC[l], w, B, deg, lat, bm, ba, bs)
            for b in range(B):
                t = idx[gst[g] + b]
                out_max[t] = bm[b]
                out_arg[t] = ba[b]
                out_sgn[t] = bs[b]


def groups(T, idx):
    """Group starts: consecutive tasks with the same (o1, o2, k2, inner), at most GB per group."""
    if idx.size == 0:
        return np.zeros(1, dtype=np.int64)
    key = T[idx][:, [0, 2, 3, 4]]
    brk = np.ones(idx.size, dtype=bool)
    brk[1:] = np.any(key[1:] != key[:-1], axis=1)
    st = []
    run = 0
    for q in range(idx.size):
        if brk[q] or run == GB:
            st.append(q)
            run = 0
        run += 1
    st.append(idx.size)
    return np.array(st, dtype=np.int64)


def run_eval(XT, XS, OD, KN, KC, base, deg, lat, T, idx, om, oa, os_, nth):
    gst = groups(T, idx)
    eval_tasks_grouped(XT, XS, OD, KN, KC, base, deg, lat, T, idx, gst, om, oa, os_, nth)


class Screen:
    """Exact screen of one problem (full data or one fold) over a fixed knot set and order m."""

    def __init__(self, Xs, knots, m, deg, lat=True, skip=True):
        Xs = np.ascontiguousarray(Xs, dtype=np.float64)
        self.n, self.d = Xs.shape
        self.m, self.deg, self.lat, self.skip = m, deg, lat, skip
        self.XT = np.ascontiguousarray(Xs.T)
        self.OD = np.ascontiguousarray(np.argsort(-self.XT, axis=1, kind="stable")).astype(np.int64)
        self.XS = np.ascontiguousarray(np.take_along_axis(self.XT, self.OD, axis=1))
        self.KC = np.array([len(k) for k in knots], dtype=np.int64)
        Kmax = max(1, int(self.KC.max()))
        self.KN = np.full((self.d, Kmax), -1.0)
        for j, k in enumerate(knots):
            self.KN[j, :len(k)] = k
        self.MLO = np.array([k[-1] if len(k) else 0.0 for k in knots])   # lowest knot
        T, did, dk, D = [], [], [], {}
        d = self.d
        act = [j for j in range(d) if self.KC[j] > 0]
        for l in act:
            T.append((-1, -1, -1, -1, l)); did.append(-1); dk.append(-1)
        if m >= 2:
            for j in act:
                for l in act:
                    if l <= j:
                        continue
                    dkey = (-1, -1, j, l if deg == 1 else -1)
                    q = D.setdefault(dkey, len(D))
                    for a in range(self.KC[j]):
                        T.append((j, a, -1, -1, l)); did.append(q); dk.append(a)
        if m >= 3:
            for j in act:
                for k in act:
                    if k <= j:
                        continue
                    for l in act:
                        if l <= k:
                            continue
                        for a in range(self.KC[j]):
                            dkey = (j, a, k, l if deg == 1 else -1)
                            q = D.setdefault(dkey, len(D))
                            for b in range(self.KC[k]):
                                T.append((j, a, k, b, l)); did.append(q); dk.append(b)
        if m >= 4:
            raise NotImplementedError("order m <= 3")
        self.T = np.array(T, dtype=np.int64).reshape(-1, 5)
        self.did = np.array(did, dtype=np.int64)
        self.dk = np.array(dk, dtype=np.int64)
        self.D = np.array(sorted(D, key=D.get), dtype=np.int64).reshape(-1, 4)
        nt = self.T.shape[0]
        self.order1 = np.flatnonzero(self.did < 0)
        self.UB = np.full(nt, np.inf)
        self.exact = np.zeros(nt, dtype=np.bool_)
        self.arg = np.full(nt, -1, dtype=np.int64)
        self.sgn = np.zeros(nt)
        self.r_ref = None
        self.stats = dict(calls=0, tasks=0, evaluated=0, skipped=0, t_bound=0.0, t_eval=0.0)

    def key(self, t, a):
        o1, k1, o2, k2, l = self.T[t]
        parts = []
        if o1 >= 0:
            parts.append((int(o1), float(self.KN[o1, k1])))
        if o2 >= 0:
            parts.append((int(o2), float(self.KN[o2, k2])))
        parts.append((int(l), float(self.KN[l, a])))
        return tuple(parts)

    def _bound_update(self, r):
        dr = np.abs(r - self.r_ref)
        if not dr.any():
            return
        nd = self.D.shape[0]
        if nd:
            V = np.zeros((nd, self.KN.shape[1]))
            full_values(self.XT, self.XS, self.OD, self.KN, self.KC, dr, self.deg, self.D, self.MLO, V, get_num_threads())
            hi = self.did >= 0
            delta = np.full(self.T.shape[0], np.inf)
            delta[hi] = V[self.did[hi], self.dk[hi]]
            # rounding slack: every term is >= 0, so the relative error is tiny
            delta = delta * (1.0 + 1e-10) + 1e-300
        else:
            delta = np.full(self.T.shape[0], np.inf)
        self.UB = self.UB + delta
        self.exact[:] = False

    def run(self, r, lam, tol=1e-9, full=False, top=None):
        """Screen residual r at lam. Returns dict(max_ratio, viol=[(key, g)], certified).

        max_ratio is the exact max |g| / lam over the evaluated tasks; skipped tasks have a
        proven bound <= lam (1 + tol). full=True evaluates every task (no bound)."""
        import time
        n = self.n
        r = np.ascontiguousarray(r, dtype=np.float64)
        thr = n * lam * (1.0 + tol)
        t0 = time.perf_counter()
        if full or not self.skip or self.r_ref is None:
            self.UB[:] = np.inf
            self.exact[:] = False
        elif not np.array_equal(r, self.r_ref):
            self._bound_update(r)
        t1 = time.perf_counter()
        need = (~self.exact) & (self.UB * (1.0 + 1e-10) > thr)
        need[self.order1] = ~self.exact[self.order1]
        idx = np.flatnonzero(need).astype(np.int64)
        om = np.empty(self.T.shape[0]); oa = np.empty(self.T.shape[0], dtype=np.int64)
        os_ = np.empty(self.T.shape[0])
        run_eval(self.XT, self.XS, self.OD, self.KN, self.KC, r, self.deg, self.lat, self.T, idx,
                 om, oa, os_, get_num_threads())
        self.UB[idx] = om[idx]
        self.arg[idx] = oa[idx]
        self.sgn[idx] = os_[idx]
        self.exact[idx] = True
        self.r_ref = r.copy()
        t2 = time.perf_counter()
        st = self.stats
        st["calls"] += 1
        st["tasks"] += self.T.shape[0]
        st["evaluated"] += idx.size
        st["skipped"] += self.T.shape[0] - int(self.exact.sum())
        st["t_bound"] += t1 - t0
        st["t_eval"] += t2 - t1
        ex = np.flatnonzero(self.exact)
        mx = float(self.UB[ex].max()) / n if ex.size else 0.0
        vi = ex[self.UB[ex] > thr]
        if top is not None and vi.size > top:
            vi = vi[np.argsort(-self.UB[vi])[:top]]
        viol = [(self.key(t, self.arg[t]), self.sgn[t] * self.UB[t] / n) for t in vi]
        return dict(max_ratio=mx / lam if lam > 0 else np.inf, viol=viol, certified=vi.size == 0,
                    n_eval=int(idx.size), n_tasks=int(self.T.shape[0]))

    def max_abs(self, r):
        """Exact max |g| over the lattice (every task evaluated)."""
        nt = self.T.shape[0]
        idx = np.arange(nt, dtype=np.int64)
        om = np.empty(nt); oa = np.empty(nt, dtype=np.int64); os_ = np.empty(nt)
        run_eval(self.XT, self.XS, self.OD, self.KN, self.KC, np.ascontiguousarray(r, dtype=np.float64),
                   self.deg, self.lat, self.T, idx, om, oa, os_, get_num_threads())
        t = int(np.argmax(om))
        return float(om[t]) / self.n, self.key(t, oa[t]), float(os_[t])

    def all_values(self, r):
        """Every lattice value: dict key -> g. Knot mode sweep (tests only)."""
        r = np.ascontiguousarray(r, dtype=np.float64)
        out = {}
        w = None
        from .lattice import column
        for t in range(self.T.shape[0]):
            o1, k1, o2, k2, l = self.T[t]
            D = np.array([[o1, k1, l, -1]], dtype=np.int64)
            if o2 >= 0:
                # two outer knots: fold the first into the base weights
                base = r * self._h(o1, k1)
                D = np.array([[o2, k2, l, -1]], dtype=np.int64)
            else:
                base = r
            V = np.zeros((1, self.KN.shape[1]))
            full_values(self.XT, self.XS, self.OD, self.KN, self.KC, np.ascontiguousarray(base), self.deg,
                        D, self.MLO, V, get_num_threads())
            for a in range(self.KC[l]):
                out[self.key(t, a)] = V[0, a] / self.n
        return out

    def _h(self, j, k):
        x = self.XT[j]
        u = self.KN[j, k]
        return np.maximum(x - u, 0.0) if self.deg == 1 else (x >= u).astype(np.float64)
