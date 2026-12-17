"""Exact gradient engine for the zero-order HAL basis (original code).

A basis column is phi_{S,t}(x) = prod_{j in S} 1[x_j >= knot_j[t_j]], |S| <= 3.
The engine computes g[c, f] = sum_i phi_c(x_i) R[i, f] for all columns c and
all problems f at once. R has one column per problem (full data and each CV
fold). The rows that a problem does not use have R = 0.

Method (this is not a grid scatter):
  - Order 1: one sweep down the rows sorted by the covariate. A running sum
    gives every knot.
  - Order 2: sweep covariate j from the top knot down. Insert the rows of
    each knot level into a 1-D Fenwick tree over covariate k. Query the
    Fenwick suffix sum at each knot of k.
  - Order 3: the same sweep with a 2-D Fenwick tree over (k, l).
Each Fenwick node holds F values, so all problems share one sweep.

Column layout (also used by the oracle): subsets by order, then in
itertools.combinations order; knot tuples in C order inside a subset.
"""
import itertools

import numpy as np
from numba import njit, prange


# ----------------------------------------------------------------------------- dictionary

def make_knots(X, K):
    """Knots per covariate, from the definition of a lower quantile.

    For levels a_k = k / (K + 1), k = 1..K, the knot is the smallest sorted value x_(i) with
    i / n >= a_k, i.e. x_(ceil(a_k n)). Repeated values are kept once. K = None means every
    distinct value. The smallest observed value never gives a knot: its indicator is 1 on every row.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    out = []
    for j in range(X.shape[1]):
        xs = np.sort(X[:, j])
        if K is None:
            cand = xs
        else:
            pos = np.ceil(np.arange(1, K + 1) * n / (K + 1.0) - 1e-12).astype(np.int64)
            cand = xs[np.clip(pos, 1, n) - 1]
        v = np.unique(cand)
        out.append(np.ascontiguousarray(v[v > xs[0]]))
    return out


class Dictionary:
    """Column index of the HAL dictionary of order <= m on fixed knots."""

    def __init__(self, knots, m):
        self.knots = [np.asarray(k, dtype=np.float64) for k in knots]
        self.d = len(knots)
        self.m = m
        self.sizes = np.array([len(k) for k in knots], dtype=np.int64)
        self.subsets = [S for o in range(1, m + 1) for S in itertools.combinations(range(self.d), o)]
        counts = [int(np.prod([self.sizes[j] for j in S])) for S in self.subsets]
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.p = int(self.offsets[-1])
        self.order = np.array([len(S) for S in self.subsets], dtype=np.int64)
        # subset tables for the numba kernels (unused slots are -1)
        self.sub = np.full((len(self.subsets), max(3, m)), -1, dtype=np.int64)
        for b, S in enumerate(self.subsets):
            self.sub[b, :len(S)] = S
        self.pair_index = np.full((self.d, self.d), -1, dtype=np.int64)
        for b, S in enumerate(self.subsets):
            if len(S) == 2:
                self.pair_index[S[0], S[1]] = b
        self.blocks = {o: np.flatnonzero(self.order == o) for o in range(1, m + 1)}

    def key(self, c):
        """Flat column index -> (S, t) with knot indices t (0-based)."""
        b = int(np.searchsorted(self.offsets, c, side="right") - 1)
        S = self.subsets[b]
        t = np.unravel_index(int(c - self.offsets[b]), tuple(int(self.sizes[j]) for j in S))
        return S, tuple(int(v) for v in t)

    def columns(self, X, cols):
        """Evaluate the listed columns at the rows of X. Returns uint8 (len(cols), n)."""
        X = np.asarray(X, dtype=np.float64)
        out = np.ones((len(cols), X.shape[0]), dtype=np.uint8)
        for i, c in enumerate(cols):
            S, t = self.key(int(c))
            for j, s in zip(S, t):
                out[i] &= (X[:, j] >= self.knots[j][s])
        return out


class Data:
    """Rank codes and sorted row orders of a design X for one dictionary."""

    def __init__(self, X, dic):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.n = n
        self.A = np.empty((n, d), dtype=np.int64)   # A[i, j] = number of knots of j that are <= x_ij
        for j in range(d):
            self.A[:, j] = np.searchsorted(dic.knots[j], X[:, j], side="right")
        Kmax = int(dic.sizes.max())
        # ord[j] lists rows by decreasing code; rows with code >= t are ord[j, :ge[j, t]]
        self.ord = np.empty((d, n), dtype=np.int64)
        self.ge = np.zeros((d, Kmax + 2), dtype=np.int64)
        for j in range(d):
            o = np.argsort(-self.A[:, j], kind="stable")
            self.ord[j] = o
            cnt = np.bincount(self.A[:, j], minlength=Kmax + 2)
            self.ge[j] = np.cumsum(cnt[::-1])[::-1]
        self.sizes = dic.sizes
        self.sub = dic.sub
        self.offsets = dic.offsets
        self.pair_index = dic.pair_index


# ----------------------------------------------------------------------------- kernels

@njit(cache=True)
def _order1(A, ordj, ge, j, K, R, out, off):
    """out[off + t-1, :] = sum of R over rows with A[:, j] >= t, t = 1..K."""
    F = R.shape[1]
    acc = np.zeros(F)
    pos = 0
    for t in range(K, 0, -1):
        end = ge[j, t]
        while pos < end:
            i = ordj[pos]
            for f in range(F):
                acc[f] += R[i, f]
            pos += 1
        for f in range(F):
            out[off + t - 1, f] = acc[f]


@njit(cache=True)
def _order2(A, ordj, ge, j, k, Kj, Kk, R, out, off):
    """Pair (j, k): Fenwick sweep. out[off + (t1-1)*Kk + (t2-1), :]."""
    F = R.shape[1]
    N = Kk + 1                       # Fenwick positions u = Kk + 1 - code, 1..Kk+1
    T = np.zeros((N + 1, F))
    pos = 0
    for t1 in range(Kj, 0, -1):
        end = ge[j, t1]
        while pos < end:
            i = ordj[pos]
            u = Kk + 1 - A[i, k]
            while u <= N:
                for f in range(F):
                    T[u, f] += R[i, f]
                u += u & (-u)
            pos += 1
        base = off + (t1 - 1) * Kk
        for t2 in range(1, Kk + 1):
            # code >= t2  <=>  u <= Kk + 1 - t2
            for f in range(F):
                out[base + t2 - 1, f] = 0.0
            u = Kk + 1 - t2
            while u > 0:
                for f in range(F):
                    out[base + t2 - 1, f] += T[u, f]
                u -= u & (-u)


@njit(cache=True)
def _order3(A, ordj, ge, j, k, l, Kj, Kk, Kl, R, out, off):
    """Triple (j, k, l): sweep j, 2-D Fenwick tree over (k, l)."""
    F = R.shape[1]
    N2 = Kk + 1
    N3 = Kl + 1
    T = np.zeros((N2 + 1, N3 + 1, F))
    pos = 0
    for t1 in range(Kj, 0, -1):
        end = ge[j, t1]
        while pos < end:
            i = ordj[pos]
            u = Kk + 1 - A[i, k]
            v0 = Kl + 1 - A[i, l]
            while u <= N2:
                v = v0
                while v <= N3:
                    for f in range(F):
                        T[u, v, f] += R[i, f]
                    v += v & (-v)
                u += u & (-u)
            pos += 1
        for t2 in range(1, Kk + 1):
            base = off + ((t1 - 1) * Kk + (t2 - 1)) * Kl
            for t3 in range(1, Kl + 1):
                c = base + t3 - 1
                for f in range(F):
                    out[c, f] = 0.0
                u = Kk + 1 - t2
                while u > 0:
                    v = Kl + 1 - t3
                    while v > 0:
                        for f in range(F):
                            out[c, f] += T[u, v, f]
                        v -= v & (-v)
                    u -= u & (-u)


@njit(parallel=True, cache=True)
def _sweep_blocks(A, ordr, ge, sizes, sub, offsets, blocks, R, out):
    for bi in prange(blocks.size):
        b = blocks[bi]
        j = sub[b, 0]
        k = sub[b, 1]
        l = sub[b, 2]
        off = offsets[b]
        if k < 0:
            _order1(A, ordr[j], ge, j, sizes[j], R, out, off)
        elif l < 0:
            _order2(A, ordr[j], ge, j, k, sizes[j], sizes[k], R, out, off)
        else:
            _order3(A, ordr[j], ge, j, k, l, sizes[j], sizes[k], sizes[l], R, out, off)


def dominance_sums(data, R, blocks=None, out=None):
    """Return S[c, f] = sum_i phi_c(x_i) R[i, f] for the columns of the given blocks.

    blocks: subset indices (default: all). out: optional (p, F) array to fill in place.
    """
    R = np.ascontiguousarray(R, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    p = int(data.offsets[-1])
    if out is None:
        out = np.zeros((p, R.shape[1]))
    if blocks is None:
        blocks = np.arange(len(data.offsets) - 1, dtype=np.int64)
    _sweep_blocks(data.A, data.ord, data.ge, data.sizes, data.sub, data.offsets,
                  np.asarray(blocks, dtype=np.int64), R, out)
    return out


@njit(cache=True)
def _decode(c, offsets, sub, sizes):
    """Flat index -> (block, j, k, l, t1, t2, t3) with 1-based knot codes (0 = unused)."""
    lo = 0
    hi = offsets.size - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if offsets[mid] <= c:
            lo = mid
        else:
            hi = mid
    b = lo
    r = c - offsets[b]
    j = sub[b, 0]
    k = sub[b, 1]
    l = sub[b, 2]
    t1 = t2 = t3 = 0
    if l >= 0:
        t3 = r % sizes[l] + 1
        r //= sizes[l]
    if k >= 0:
        t2 = r % sizes[k] + 1
        r //= sizes[k]
    t1 = r + 1
    return b, j, k, l, t1, t2, t3


@njit(parallel=True, cache=True)
def column_sums(A, ordr, ge, offsets, sub, sizes, cols, R, out):
    """Exact sum of R over the support of each listed column (one row of out per column).

    The support is scanned from the factor with the fewest rows (its rows are a
    prefix of that covariate's sorted order); the other factors are tested per row.
    """
    F = R.shape[1]
    for q in prange(cols.size):
        b, j, k, l, t1, t2, t3 = _decode(cols[q], offsets, sub, sizes)
        # pick the factor with the smallest support
        a = j
        ta = t1
        if k >= 0 and ge[k, t2] < ge[a, ta]:
            a = k
            ta = t2
        if l >= 0 and ge[l, t3] < ge[a, ta]:
            a = l
            ta = t3
        for f in range(F):
            out[q, f] = 0.0
        end = ge[a, ta]
        oa = ordr[a]
        for pos in range(end):
            i = oa[pos]
            if A[i, j] < t1:
                continue
            if k >= 0 and A[i, k] < t2:
                continue
            if l >= 0 and A[i, l] < t3:
                continue
            for f in range(F):
                out[q, f] += R[i, f]
