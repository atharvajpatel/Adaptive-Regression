"""Incremental safe KKT certificate (original code).

We keep the exact sums S_ref[c, f] = <phi_c, R_ref[:, f]> from the last full
evaluation. For a new residual R, let dr = R - R_ref. The exact identity is
    S[c, f] = S_ref[c, f] + <phi_c, dr[:, f]>.
For an order-3 column c, its support A_c is inside the support B of each of its
three order-2 sub-columns. So, with P_B = sum of dr+ over B, N_B = sum of dr-
over B and Q_B = sum of dr^2 over B:
    N_B <= <phi_c, dr> <= P_B                (mass form)
    |<phi_c, dr>| <= sqrt(|A_c| Q_B)         (Cauchy-Schwarz on B)
We take the smallest of these over the three sub-pairs. The pair sums are one
cheap order-2 sweep. A column is safe when |S_ref| + bound stays below
lambda * n_f * (1 + kkt_tol) minus a float64 rounding margin. Only the other
columns get an exact evaluation of <phi_c, dr>.

Orders 1 and 2 are always evaluated exactly (they are cheap).
"""
import time

import numpy as np
from numba import njit, prange

from .engine import column_sums, dominance_sums

U = 1.1102230246251565e-16   # unit roundoff of float64


@njit(parallel=True, cache=True)
def _bound_scan(blocks, sub, sizes, offsets, pair_index, Sref, PM, cnt, thr, mode, out_fail):
    """Mark order-3 columns whose safe bound reaches the threshold in any problem.

    thr[f] = lambda * n_f * (1 + kkt_tol) - margin_f. PM[pair col, 3F] = (P, N, Q).
    mode: 0 = min(mass, CS), 1 = mass form only, 2 = Cauchy-Schwarz only.
    out_fail[c] = 1 if column c needs an exact evaluation, else 0.
    """
    F = Sref.shape[1]
    for bi in prange(blocks.size):
        b = blocks[bi]
        j = sub[b, 0]
        k = sub[b, 1]
        l = sub[b, 2]
        Kj = sizes[j]
        Kk = sizes[k]
        Kl = sizes[l]
        ojk = offsets[pair_index[j, k]]
        ojl = offsets[pair_index[j, l]]
        okl = offsets[pair_index[k, l]]
        off = offsets[b]
        for t1 in range(Kj):
            for t2 in range(Kk):
                for t3 in range(Kl):
                    c = off + (t1 * Kk + t2) * Kl + t3
                    p1 = ojk + t1 * Kk + t2
                    p2 = ojl + t1 * Kl + t3
                    p3 = okl + t2 * Kl + t3
                    a = cnt[c]
                    fail = 0
                    for f in range(F):
                        bd = 1e300
                        for pp in (p1, p2, p3):
                            P = PM[pp, f]
                            N = -PM[pp, F + f]
                            m1 = P if P > N else N
                            m2 = np.sqrt(a * PM[pp, 2 * F + f])
                            if mode == 1:
                                v = m1
                            elif mode == 2:
                                v = m2
                            else:
                                v = m1 if m1 < m2 else m2
                            if v < bd:
                                bd = v
                        if abs(Sref[c, f]) + bd > thr[f]:
                            fail = 1
                            break
                    out_fail[c] = fail


@njit(parallel=True, cache=True)
def _ratio_max(S, inv, out):
    """out[c] = max_f |S[c, f]| * inv[f] (inv = 1 / (lam n_f))."""
    F = S.shape[1]
    for c in prange(S.shape[0]):
        m = 0.0
        for f in range(F):
            v = abs(S[c, f]) * inv[f]
            if v > m:
                m = v
        out[c] = m


class Certificate:
    """Exact KKT check of every column, with the incremental safe skip for order 3."""

    def __init__(self, dic, data, nf, kkt_tol=1e-9, refresh_frac=0.05, use_bounds=True, bound_mode="both"):
        self.dic, self.data = dic, data
        self.nf = np.asarray(nf, dtype=np.float64)
        self.kkt_tol = kkt_tol
        self.mode = {"both": 0, "mass": 1, "cs": 2}[bound_mode]
        self.refresh_frac = refresh_frac
        self.use_bounds = use_bounds and dic.m >= 3
        self.low_blocks = np.concatenate([dic.blocks[o] for o in range(1, min(dic.m, 2) + 1)]).astype(np.int64)
        self.b3 = dic.blocks.get(3, np.zeros(0, dtype=np.int64)).astype(np.int64)
        self.p_low = int(dic.offsets[self.low_blocks.max() + 1]) if self.low_blocks.size else 0
        self.p3_lo = self.p_low
        self.p3 = dic.p - self.p_low
        self.Sref = None
        self.Rref = None
        self.cnt = None
        if self.use_bounds:
            self.cnt = dominance_sums(data, np.ones((data.n, 1)))[:, 0].copy()
        self.stats = dict(checks=0, refreshes=0, cols3_checked=0, cols3_skipped=0, cols3_exact=0,
                          t_full=0.0, t_low=0.0, t_bound=0.0, t_exact=0.0)
        self.log = []      # one dict per check

    def full(self, R):
        """Exact sums for all columns from R. Resets the reference."""
        t = time.perf_counter()
        buf = None
        if not self.use_bounds and getattr(self, "_buf", None) is not None and self._buf.shape[1] == R.shape[1]:
            buf = self._buf                      # every entry is overwritten by the sweep
        S = dominance_sums(self.data, R, out=buf)
        if not self.use_bounds:
            self._buf = S
        self.stats["t_full"] += time.perf_counter() - t
        self.Sref = S
        self.Rref = R.copy()
        self.stats["refreshes"] += 1
        return S

    def check(self, R, lam, force_full=False):
        """Return (S_known, exact_mask_3, info).

        S_known[c, f] is exact for orders 1-2 and for order-3 columns that were
        evaluated (exact_mask_3 True or after a refresh). For skipped order-3
        columns S_known holds S_ref and the bound proves |S| <= thr.
        info['viol'] lists every column with |S| > lam n_f (1 + kkt_tol) in some problem.
        """
        st = self.stats
        st["checks"] += 1
        F = R.shape[1]
        thr0 = lam * self.nf * (1.0 + self.kkt_tol)
        rec = dict(lam=lam, refresh=False, skipped=0, exact=0)
        if self.Sref is None or force_full or not self.use_bounds:
            S = self.full(R)
            rec["refresh"] = True
            st["cols3_checked"] += self.p3
            S_out = S
        else:
            # exact orders 1-2 from R
            t = time.perf_counter()
            S_out = self.Sref.copy()
            low = dominance_sums(self.data, R, self.low_blocks, out=np.zeros((self.p_low, F)))
            S_out[:self.p_low] = low
            dr = R - self.Rref
            W3 = np.concatenate([np.maximum(dr, 0.0), np.minimum(dr, 0.0), dr * dr], axis=1)
            PM = dominance_sums(self.data, W3, self.dic.blocks[2], out=np.zeros((self.p_low, 3 * F)))
            st["t_low"] += time.perf_counter() - t
            t = time.perf_counter()
            margin = 2.0 * self.data.n * U * (np.abs(self.Rref).sum(0) + np.abs(dr).sum(0) + np.abs(R).sum(0))
            thr = thr0 - margin
            fail = np.zeros(self.dic.p, dtype=np.uint8)
            _bound_scan(self.b3, self.dic.sub, self.dic.sizes, self.dic.offsets, self.dic.pair_index,
                        self.Sref, PM, self.cnt, thr, self.mode, fail)
            cols = np.flatnonzero(fail).astype(np.int64)
            st["t_bound"] += time.perf_counter() - t
            st["cols3_checked"] += self.p3
            if cols.size > self.refresh_frac * self.p3:
                S_out = self.full(R)
                rec["refresh"] = True
            else:
                t = time.perf_counter()
                D = np.zeros((cols.size, F))
                column_sums(self.data.A, self.data.ord, self.data.ge, self.dic.offsets, self.dic.sub,
                            self.dic.sizes, cols, dr, D)
                S_out[cols] = self.Sref[cols] + D
                st["t_exact"] += time.perf_counter() - t
                rec["skipped"] = int(self.p3 - cols.size)
                rec["exact"] = int(cols.size)
                st["cols3_skipped"] += rec["skipped"]
                st["cols3_exact"] += rec["exact"]
        rmax = np.empty(S_out.shape[0])
        _ratio_max(S_out, 1.0 / (lam * self.nf), rmax)
        viol = np.flatnonzero(rmax > 1.0 + self.kkt_tol)
        rec["max_ratio"] = float(rmax.max())
        rec["n_viol"] = int(viol.size)
        self.log.append(rec)
        return viol, rmax[viol], rec

    def exact(self, cols, R):
        cols = np.asarray(cols, dtype=np.int64)
        out = np.zeros((cols.size, R.shape[1]))
        d = self.data
        column_sums(d.A, d.ord, d.ge, self.dic.offsets, self.dic.sub, self.dic.sizes, cols, np.ascontiguousarray(R), out)
        return out

    def lam_max_sums(self, Ycen):
        S = self.full(Ycen)
        return np.abs(S).max(0)
