"""Exact KKT search over a huge dictionary (the saturated basis: knots at all values, order up to 4).

The full lattice has about n^m columns, so we never store all gradients. We only need:
  (1) is there any column with |g_c| > lam (1 + tol) in some problem, and
  (2) a list of the largest violators.

Order 2, subset (j, l): sweep the rows by decreasing code of j. A segment tree over the codes of l
holds point masses R_i at code a_il. A node keeps (sum, max suffix sum, min suffix sum), so the root
gives max_t and min_t of sum_{a_j >= t_j, a_l >= t} R after each knot level t_j. O(|A| log n) per sweep.
Order k >= 3: an outer loop over the knot levels of the first covariate. The row set grows as the level
goes down. For each level, the order-(k-1) search runs on that row set. A level is skipped when the
positive and negative residual masses of its row set are both below the threshold (no sub-orthant can
exceed them). Every node holds F values, so all CV problems share one sweep.
"""
import numpy as np
from numba import njit, prange

NEG = -1e300


@njit(cache=True)
def _seg_update(sm, mx, mn, size, pos, w, F):
    """Add w (F,) at leaf pos (0-based). Leaves are at size + pos."""
    v = size + pos
    for f in range(F):
        sm[v, f] += w[f]
        mx[v, f] = sm[v, f]
        mn[v, f] = sm[v, f]
    v >>= 1
    while v >= 1:
        L = 2 * v
        Rr = L + 1
        for f in range(F):
            sm[v, f] = sm[L, f] + sm[Rr, f]
            a = mx[Rr, f]
            b = sm[Rr, f] + mx[L, f]
            mx[v, f] = a if a > b else b
            a = mn[Rr, f]
            b = sm[Rr, f] + mn[L, f]
            mn[v, f] = a if a < b else b
        v >>= 1


@njit(cache=True)
def _seg_arg(sm, mx, mn, size, f, want_max):
    """Leaf position whose suffix sum is the root max (or min) for problem f."""
    v = 1
    while v < size:
        L = 2 * v
        Rr = L + 1
        if want_max:
            if mx[Rr, f] >= sm[Rr, f] + mx[L, f]:
                v = Rr
            else:
                v = L
        else:
            if mn[Rr, f] <= sm[Rr, f] + mn[L, f]:
                v = Rr
            else:
                v = L
    return v - size


@njit(cache=True)
def _push(cv, cc, ncand, val, codes, k):
    """Keep the top candidates by |val| in a fixed buffer (replace the smallest when full)."""
    cap = cv.size
    if ncand[0] < cap:
        q = ncand[0]
        ncand[0] += 1
    else:
        q = 0
        for i in range(1, cap):
            if cv[i] < cv[q]:
                q = i
        if cv[q] >= val:
            return
    cv[q] = val
    for e in range(k):
        cc[q, e] = codes[e]


@njit(cache=True)
def _sweep2(A, rows, nr, j, l, Kl, R, thr, prefix, kpre, best, cv, cc, ncand, codes_buf, outP, outN):
    """rows[:nr] sorted by decreasing A[:, j]. Updates best[f] (max |sum| seen) and candidates.
    outP[f], outN[f] = exact max positive sum and max negative magnitude over all columns of the pair."""
    F = R.shape[1]
    size = 1
    while size < Kl:
        size *= 2
    sm = np.zeros((2 * size, F))
    mx = np.zeros((2 * size, F))
    mn = np.zeros((2 * size, F))
    w = np.empty(F)
    for f in range(F):
        outP[f] = 0.0
        outN[f] = 0.0
    pos = 0
    while pos < nr:
        tj = A[rows[pos], j]
        if tj <= 0:
            break
        while pos < nr and A[rows[pos], j] == tj:
            i = rows[pos]
            al = A[i, l]
            if al >= 1:
                for f in range(F):
                    w[f] = R[i, f]
                _seg_update(sm, mx, mn, size, al - 1, w, F)    # leaf al-1; suffix from leaf t-1 = sum over codes >= t
            pos += 1
        for f in range(F):
            a = mx[1, f]
            b = -mn[1, f]
            if a > outP[f]:
                outP[f] = a
            if b > outN[f]:
                outN[f] = b
            v = a if a > b else b
            if v > best[f]:
                best[f] = v
            if v > thr[f]:
                want = a >= b
                p = _seg_arg(sm, mx, mn, size, f, want)
                for e in range(kpre):
                    codes_buf[e] = prefix[e]
                codes_buf[kpre] = tj
                codes_buf[kpre + 1] = p + 1
                _push(cv, cc, ncand, v, codes_buf, kpre + 2)
    return 0


@njit(cache=True)
def _mass_ok(A, R, rows, nr, thr):
    """True when no sub-orthant of these rows can exceed thr in any problem (mass bound)."""
    F = R.shape[1]
    for f in range(F):
        P = 0.0
        N = 0.0
        for q in range(nr):
            v = R[rows[q], f]
            if v > 0:
                P += v
            else:
                N -= v
        if P > thr[f] or N > thr[f]:
            return False
    return True


@njit(cache=True)
def _sweep3(A, ordr, member, s1, s2, s3, K3, R, thr, prune, prefix, kpre, best, cv, cc, ncand, codes, flag, lst,
            stats, ubP, ubN):
    """Order-3 search over rows with member[i] == 1. Outer loop: knot levels of s1, from the top.

    Skip rule: after a full order-2 search on a row set with exact maxima (MP, MN), adding rows G
    gives maxima <= (MP + P(G), MN + N(G)). The mass of the whole set is also a bound. A level is
    searched only when a bound reaches thr in some problem. ubP, ubN (F,) return upper bounds on the
    maxima over every column of this order-3 search (used by the order-4 skip rule).
    """
    n = A.shape[0]
    F = R.shape[1]
    o1 = ordr[s1]
    o2 = ordr[s2]
    for i in range(n):
        flag[i] = 0
    pre = np.empty(4, dtype=np.int64)
    for e in range(kpre):
        pre[e] = prefix[e]
    curP = np.zeros(F)      # bound on max positive sum for the current set
    curN = np.zeros(F)
    totP = np.zeros(F)      # mass of the current set
    totN = np.zeros(F)
    mP = np.zeros(F)
    mN = np.zeros(F)
    for f in range(F):
        ubP[f] = 0.0
        ubN[f] = 0.0
    pos = 0
    while pos < n:
        i = o1[pos]
        c = A[i, s1]
        if c <= 0:
            break
        added = False
        while pos < n and A[o1[pos], s1] == c:
            r = o1[pos]
            if member[r] == 1:
                flag[r] = 1
                added = True
                for f in range(F):
                    v = R[r, f]
                    if v > 0:
                        curP[f] += v
                        totP[f] += v
                    else:
                        curN[f] -= v
                        totN[f] -= v
            pos += 1
        if not added:
            continue
        stats[0] += 1
        need = not prune
        for f in range(F):
            if curP[f] > totP[f]:
                curP[f] = totP[f]
            if curN[f] > totN[f]:
                curN[f] = totN[f]
            if curP[f] > thr[f] or curN[f] > thr[f]:
                need = True
        if not need:
            stats[1] += 1
        else:
            nr = 0
            for q in range(n):
                r = o2[q]
                if flag[r] == 1:
                    lst[nr] = r
                    nr += 1
            pre[kpre] = c
            _sweep2(A, lst, nr, s2, s3, K3, R, thr, pre, kpre + 1, best, cv, cc, ncand, codes, mP, mN)
            stats[2] += 1
            for f in range(F):
                curP[f] = mP[f]
                curN[f] = mN[f]
        for f in range(F):
            if curP[f] > ubP[f]:
                ubP[f] = curP[f]
            if curN[f] > ubN[f]:
                ubN[f] = curN[f]

@njit(parallel=True, cache=True)
def search(A, ordr, sub, korder, sizes, R, thr, prune, cv, cc, ncand, best, stats):
    """Search all subsets. Per subset b: best[b, f] = max |sum| seen (exact over all columns when
    prune is False), candidates (value, knot codes) of every |sum| > thr[f].
    stats[b] = (order-3 levels, skipped, order-2 searches run, order-4 levels, skipped)."""
    nsub = sub.shape[0]
    n = A.shape[0]
    F = R.shape[1]
    for b in prange(nsub):
        k = korder[b]
        j = sub[b, 0]
        codes = np.zeros(4, dtype=np.int64)
        prefix = np.zeros(4, dtype=np.int64)
        bst = best[b]
        if k == 1:
            o = ordr[j]
            acc = np.zeros(F)
            pos = 0
            while pos < n:
                c = A[o[pos], j]
                if c <= 0:
                    break
                while pos < n and A[o[pos], j] == c:
                    for f in range(F):
                        acc[f] += R[o[pos], f]
                    pos += 1
                for f in range(F):
                    v = abs(acc[f])
                    if v > bst[f]:
                        bst[f] = v
                    if v > thr[f]:
                        codes[0] = c
                        _push(cv[b], cc[b], ncand[b:b + 1], v, codes, 1)
        elif k == 2:
            mP = np.zeros(F)
            mN = np.zeros(F)
            _sweep2(A, ordr[j], n, j, sub[b, 1], sizes[sub[b, 1]], R, thr, prefix, 0, bst, cv[b], cc[b],
                    ncand[b:b + 1], codes, mP, mN)
        elif k == 3:
            member = np.ones(n, dtype=np.int64)
            flag = np.zeros(n, dtype=np.int64)
            lst = np.zeros(n, dtype=np.int64)
            uP = np.zeros(F)
            uN = np.zeros(F)
            _sweep3(A, ordr, member, j, sub[b, 1], sub[b, 2], sizes[sub[b, 2]], R, thr, prune, prefix, 0, bst,
                    cv[b], cc[b], ncand[b:b + 1], codes, flag, lst, stats[b], uP, uN)
        else:
            # order 4: outer level of covariate j, then the order-3 search on that row set,
            # with the same skip rule one level up
            member = np.zeros(n, dtype=np.int64)
            flag = np.zeros(n, dtype=np.int64)
            lst = np.zeros(n, dtype=np.int64)
            uP = np.zeros(F)
            uN = np.zeros(F)
            curP = np.zeros(F)
            curN = np.zeros(F)
            totP = np.zeros(F)
            totN = np.zeros(F)
            o = ordr[j]
            pos = 0
            while pos < n:
                c = A[o[pos], j]
                if c <= 0:
                    break
                while pos < n and A[o[pos], j] == c:
                    r = o[pos]
                    member[r] = 1
                    for f in range(F):
                        v = R[r, f]
                        if v > 0:
                            curP[f] += v
                            totP[f] += v
                        else:
                            curN[f] -= v
                            totN[f] -= v
                    pos += 1
                stats[b, 3] += 1
                need = not prune
                for f in range(F):
                    if curP[f] > totP[f]:
                        curP[f] = totP[f]
                    if curN[f] > totN[f]:
                        curN[f] = totN[f]
                    if curP[f] > thr[f] or curN[f] > thr[f]:
                        need = True
                if not need:
                    stats[b, 4] += 1
                    continue
                prefix[0] = c
                _sweep3(A, ordr, member, sub[b, 1], sub[b, 2], sub[b, 3], sizes[sub[b, 3]], R, thr, prune, prefix, 1,
                        bst, cv[b], cc[b], ncand[b:b + 1], codes, flag, lst, stats[b], uP, uN)
                for f in range(F):
                    curP[f] = uP[f]
                    curN[f] = uN[f]

@njit(cache=True)
def _decode_k(c, offsets, sub, korder, sizes, out_codes):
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
    k = korder[b]
    for e in range(k - 1, -1, -1):
        s = sizes[sub[b, e]]
        out_codes[e] = r % s + 1
        r //= s
    return b, k


@njit(parallel=True, cache=True)
def column_sums_k(A, ordr, ge, offsets, sub, korder, sizes, cols, R, out):
    """Exact sum of R over the support of each listed column, any order <= 4."""
    F = R.shape[1]
    for q in prange(cols.size):
        codes = np.zeros(4, dtype=np.int64)
        b, k = _decode_k(cols[q], offsets, sub, korder, sizes, codes)
        a = sub[b, 0]
        ta = codes[0]
        for e in range(1, k):
            if ge[sub[b, e], codes[e]] < ge[a, ta]:
                a = sub[b, e]
                ta = codes[e]
        for f in range(F):
            out[q, f] = 0.0
        oa = ordr[a]
        for pos in range(ge[a, ta]):
            i = oa[pos]
            ok = True
            for e in range(k):
                if A[i, sub[b, e]] < codes[e]:
                    ok = False
                    break
            if ok:
                for f in range(F):
                    out[q, f] += R[i, f]


class MaxCertificate:
    """KKT check of every column of a huge dictionary without storing gradients."""

    def __init__(self, dic, data, nf, kkt_tol=1e-9, cap=512):
        self.dic, self.data = dic, data
        self.nf = np.asarray(nf, dtype=np.float64)
        self.kkt_tol = kkt_tol
        self.cap = cap
        self.korder = dic.order.astype(np.int64)
        self.log = []
        self.stats = dict(checks=0, levels=0, pruned=0, t_search=0.0)

    def exact(self, cols, R):
        cols = np.asarray(cols, dtype=np.int64)
        out = np.zeros((cols.size, R.shape[1]))
        d = self.data
        column_sums_k(d.A, d.ord, d.ge, self.dic.offsets, self.dic.sub, self.korder, self.dic.sizes, cols,
                      np.ascontiguousarray(R), out)
        return out

    def run(self, R, thr, prune=True):
        """Return (best (nsub, F), candidate cols, candidate |sum|)."""
        import time
        t = time.perf_counter()
        nsub = len(self.dic.subsets)
        F = R.shape[1]
        cv = np.zeros((nsub, self.cap))
        cc = np.zeros((nsub, self.cap, 4), dtype=np.int64)
        ncand = np.zeros(nsub, dtype=np.int64)
        best = np.zeros((nsub, F))
        stats = np.zeros((nsub, 5), dtype=np.int64)
        search(self.data.A, self.data.ord, self.dic.sub, self.korder, self.dic.sizes, np.ascontiguousarray(R),
               np.asarray(thr, dtype=np.float64), bool(prune), cv, cc, ncand, best, stats)
        cols, vals = [], []
        for b in range(nsub):
            k = self.korder[b]
            S = self.dic.subsets[b]
            strides = np.ones(k, dtype=np.int64)
            for e in range(k - 2, -1, -1):
                strides[e] = strides[e + 1] * self.dic.sizes[S[e + 1]]
            for q in range(ncand[b]):
                cols.append(int(self.dic.offsets[b] + int(((cc[b, q, :k] - 1) * strides).sum())))
                vals.append(cv[b, q])
        self.stats["checks"] += 1
        self.stats["levels"] += int(stats[:, 0].sum() + stats[:, 3].sum())
        self.stats["pruned"] += int(stats[:, 1].sum() + stats[:, 4].sum())
        self.stats["sweeps2"] = self.stats.get("sweeps2", 0) + int(stats[:, 2].sum())
        self.last_stats = stats
        self.stats["t_search"] += time.perf_counter() - t
        return best, np.asarray(cols, dtype=np.int64), np.asarray(vals)

    def check(self, R, lam):
        thr = lam * self.nf * (1.0 + self.kkt_tol)
        best, cols, vals = self.run(R, thr)
        rec = dict(lam=lam, refresh=True, skipped=0, exact=0)
        # exact values of the candidates (their value is exact already; recompute to get every problem)
        if cols.size:
            cols, first = np.unique(cols, return_index=True)
            S = self.exact(cols, R)
            rmax = (np.abs(S) / (lam * self.nf)[None, :]).max(1)
            keep = rmax > 1.0 + self.kkt_tol
            cols, rmax = cols[keep], rmax[keep]
        else:
            rmax = np.zeros(0)
        rec["max_ratio"] = float((best / (lam * self.nf)[None, :]).max())
        rec["n_viol"] = int(cols.size)
        self.log.append(rec)
        return cols, rmax, rec

    def lam_max_sums(self, Ycen):
        best, _, _ = self.run(Ycen, np.full(Ycen.shape[1], 1e300), prune=False)
        return best.max(0)
