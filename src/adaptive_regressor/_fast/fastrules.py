"""Exact twin of r34b_solvers.SubsetModel.predict (the rule member R) by cell tables (new file; frozen code untouched).

Frozen (r34b_solvers._export_eval, numba): for each row i and each active rule r in increasing order, test every
condition lo < x_f <= hi in float32; if all pass, F[i, sid[r]] += coef[r]. predict = b0 + F.sum(1).

Twin. All rules of one feature subset S test the same features. Along each feature, the thresholds of S cut the
line into intervals; a cell of S is one interval per feature. Every row in one cell passes the same rules of S.
So F[i, S] depends only on the cell of row i. At load time, the twin adds the coefficients of the rules of S that
contain each cell, in increasing rule order, starting from 0.0: the same float64 additions in the same order as
the frozen loop. At predict time, F[i, S] = table_S[cell_S(i)]. A row with NaN in a feature of S passes no rule
of S, so F[i, S] = 0.0 (frozen: the NaN comparison is false). F has the frozen shape and column order, and the
frozen F.sum(1) gives the score: the result is the same bit for bit.
A subset whose table would have more than CELL_CAP cells uses the per-rule path (same order, vectorized)."""
from __future__ import annotations

import numpy as np

CELL_CAP = 1 << 18


def subset_ids(rules):
    """Copy of r34b_solvers.subset_ids (the frozen column order of F)."""
    subs = [tuple(sorted(int(f) for f, _, _ in r)) for r in rules]
    uniq = sorted(set(subs), key=lambda s: (len(s), s))
    key = {s: i for i, s in enumerate(uniq)}
    return np.array([key[s] for s in subs], np.int64), uniq


class FastSubsetModel:
    def __init__(self, rules, coef, b0, names=None, cell_cap=CELL_CAP):
        nz = np.flatnonzero(np.asarray(coef) != 0)
        self.rules = [rules[i] for i in nz]
        self.coef = np.asarray(coef, float)[nz]
        self.b0 = float(b0)
        self.names = names
        if len(nz):
            self.sid, self.subsets = subset_ids(self.rules)
        else:
            self.sid, self.subsets = np.zeros(0, np.int64), []
        self.tables, self.feats, self.T = [], [], {}
        if not len(nz):
            return
        # ---- flat conditions (rule a, feature f, lo, hi in float32; -0.0 -> 0.0: equal under float compare)
        A = np.fromiter((a for a, r in enumerate(self.rules) for _ in r), np.int64)
        Fe = np.fromiter((int(c[0]) for r in self.rules for c in r), np.int64)
        LO = np.fromiter((c[1] for r in self.rules for c in r), np.float64).astype(np.float32) + np.float32(0.0)
        HI = np.fromiter((c[2] for r in self.rules for c in r), np.float64).astype(np.float32) + np.float32(0.0)
        # ---- thresholds per feature: T_f = sorted unique float32 values of lo and hi (with +-inf)
        fv = np.concatenate([Fe, Fe])
        vv = np.concatenate([LO, HI])
        o = np.lexsort((vv, fv))
        fs_, vs_ = fv[o], vv[o]
        new = np.ones(len(o), bool)
        new[1:] = (fs_[1:] != fs_[:-1]) | (vs_[1:] != vs_[:-1])
        gid = np.cumsum(new) - 1                         # global unique index of each (f, v), sorted order
        inv = np.empty(len(o), np.int64)
        inv[o] = gid
        uf, uv = fs_[new], vs_[new]
        fstart = np.flatnonzero(np.r_[True, uf[1:] != uf[:-1]])
        fend = np.append(fstart[1:], len(uf))
        start = {}
        for i, j in zip(fstart, fend):
            f = int(uf[i])
            self.feats.append(f)
            start[f] = int(i)
            self.T[f] = np.ascontiguousarray(uv[i:j])
        st = np.zeros(int(Fe.max()) + 1, np.int64)
        for f, v in start.items():
            st[f] = v
        st = st[Fe]
        nc = len(Fe)
        p0 = inv[:nc] - st + 1                           # lo < x  <=>  pos >= idx(lo) + 1
        p1 = inv[nc:] - st                               # x <= hi  <=>  pos <= idx(hi)
        # ---- one interval per (rule, feature): intersect repeated features of a rule
        o = np.lexsort((Fe, A))
        A2, F2, p0, p1 = A[o], Fe[o], p0[o], p1[o]
        gs = np.flatnonzero(np.r_[True, (A2[1:] != A2[:-1]) | (F2[1:] != F2[:-1])])
        A2, F2 = A2[gs], F2[gs]
        p0 = np.maximum.reduceat(p0, gs)
        p1 = np.minimum.reduceat(p1, gs)
        S2 = self.sid[A2]                                # rows grouped by rule; features ascending
        # ---- cell boundaries per (subset, feature): unique of p0 and p1 + 1 over the rules of the subset
        ok = p0 <= p1
        key_s = np.concatenate([S2[ok], S2[ok]])
        key_f = np.concatenate([F2[ok], F2[ok]])
        key_v = np.concatenate([p0[ok], p1[ok] + 1])
        o = np.lexsort((key_v, key_f, key_s))
        ks, kf, kv = key_s[o], key_f[o], key_v[o]
        new = np.r_[True, (ks[1:] != ks[:-1]) | (kf[1:] != kf[:-1]) | (kv[1:] != kv[:-1])]
        bs, bf, bv = ks[new], kf[new], kv[new]
        gstart = np.flatnonzero(np.r_[True, (bs[1:] != bs[:-1]) | (bf[1:] != bf[:-1])])
        gend = np.append(gstart[1:], len(bs))
        B = {(int(bs[i]), int(bf[i])): bv[i:j] for i, j in zip(gstart, gend)}
        # ---- cell range of each (rule, feature) interval: c(p) = #{boundaries <= p}
        c0 = np.zeros(len(A2), np.int64)
        c1 = np.zeros(len(A2), np.int64)
        okr = np.flatnonzero(ok)
        if len(okr):
            # p0 is a boundary of its group: c(p0) = its rank + 1; p1 + 1 is a boundary: c(p1) = its rank
            o2 = np.lexsort((key_v, key_f, key_s))
            rank = np.empty(len(o2), np.int64)
            gidx = np.cumsum(new) - 1                    # unique boundary index of each sorted key
            rank[o2] = gidx - np.repeat(gstart, np.diff(np.append(gstart, len(bs))))[gidx]
            m = len(okr)
            c0[okr] = rank[:m] + 1
            c1[okr] = rank[m:]
        rule_start = np.flatnonzero(np.r_[True, A2[1:] != A2[:-1]])
        rule_end = np.append(rule_start[1:], len(A2))
        per_s = [[] for _ in self.subsets]
        for i, j in zip(rule_start.tolist(), rule_end.tolist()):
            per_s[int(S2[i])].append((int(A2[i]), i, j))
        okl, c0l, c1l = ok.tolist(), c0.tolist(), c1.tolist()
        for s, S in enumerate(self.subsets):
            fs = sorted(set(S))
            Bs = [B.get((s, f), np.zeros(0, np.int64)) for f in fs]
            shape = tuple(len(b) + 1 for b in Bs)
            ncell = float(np.prod(shape, dtype=np.float64))
            items = per_s[s]
            if ncell > cell_cap:
                its = [(a, {int(F2[q]): (int(p0[q]), int(p1[q])) for q in range(i, j)}) for a, i, j in items]
                self.tables.append(("rules", fs, its))
                continue
            val = np.zeros(shape, np.float64)
            for a, i, j in items:                        # increasing rule order inside S
                if not all(okl[i:j]):
                    continue                              # an empty interval: the rule never fires
                val[tuple(slice(c0l[q], c1l[q] + 1) for q in range(i, j))] += self.coef[a]
            look = [np.searchsorted(b, np.arange(len(self.T[f]) + 1), side="right").astype(np.int64)
                    for f, b in zip(fs, Bs)]
            strides = np.array([int(np.prod(shape[q + 1:], dtype=np.int64)) for q in range(len(shape))], np.int64)
            flat = np.append(val.ravel(), 0.0)          # last slot: rows with NaN in a feature of S
            self.tables.append(("cells", fs, look, strides, flat))

    def components(self, X):
        X32 = np.ascontiguousarray(np.asarray(X, np.float32))
        n = len(X32)
        if not len(self.rules):
            return np.zeros((n, 0))
        pos, nan = {}, {}
        for f in self.feats:
            x = X32[:, f]
            pos[f] = np.searchsorted(self.T[f], x, side="left")
            m = np.isnan(x)
            nan[f] = m if m.any() else None
        F = np.empty((n, len(self.subsets)))
        for s, tab in enumerate(self.tables):
            if tab[0] == "cells":
                _, fs, look, strides, flat = tab
                idx = look[0][pos[fs[0]]] * strides[0]
                for j in range(1, len(fs)):
                    idx += look[j][pos[fs[j]]] * strides[j]
                bad = None
                for f in fs:
                    if nan[f] is not None:
                        bad = nan[f] if bad is None else (bad | nan[f])
                if bad is not None:
                    idx[bad] = len(flat) - 1
                F[:, s] = flat[idx]
            else:
                _, fs, items = tab
                col = np.zeros(n)
                for a, iv in items:
                    ok = np.ones(n, bool)
                    for f in fs:
                        p0, p1 = iv[f]
                        ok &= (pos[f] >= p0) & (pos[f] <= p1)
                        if nan[f] is not None:
                            ok &= ~nan[f]
                    col[ok] += self.coef[a]
                F[:, s] = col
        return F

    def predict(self, X):
        return self.b0 + self.components(X).sum(1)
