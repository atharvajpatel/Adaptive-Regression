r"""R34b: scalable solvers for the CatBoost leaf-rule members (new file; earlier solvers are not changed).

Parts:
- design: sparse unique-rule design (CSC + CSR). Identical (tree, leaf) slots merge into one canonical rule.
  kind "ridge": column value sqrt(k_r) (k_r = number of slots that give rule r). Then Z Z^T = the R33 leaf kernel, and
  a ridge on Z with penalty lam |gamma|^2 equals the R33 / R34 arm C ridge on the (tree, leaf) slots.
  kind "en": binary columns, rules with no fit-row support dropped (as R33 en_design).
- RidgePath: ridge path in the primal form by preconditioned CG (Jacobi), warm start from the larger lam.
  Implicit column centring (the design stays sparse). Cost per CG step: 2 sparse mat-vecs (numba, parallel).
- ENPath: elastic net path (sklearn objective, l1_ratio, alpha) by coordinate descent with warm starts,
  sequential strong-rule screening, KKT checks on all columns and a duality-gap stop. Implicit centring.
- SGLPath: sparse-group lasso path, groups = feature subsets of the rules. Block prox-gradient per group.
- export: the fitted rule model as F_S(x_S) per feature subset S (sum of the rules on S), by numpy / numba
  interval tests only. The check is b0 + sum_S F_S(x) = the solver prediction (max abs error).
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import r33AB_rules as R

import numba as nb


# ================================================================================================ design
def design(trees, Xa, Xb_list, kind="ridge"):
    """Returns dict(Za csc, Zb list of csc, rules, k, keep). Za / Zb columns = kept unique rules."""
    ids, rules = R.rule_ids(trees)
    k = np.bincount(ids[ids >= 0], minlength=len(rules)).astype(float)
    mats = [R.rule_matrix(R.route(trees, X), ids, len(rules)) for X in [Xa] + list(Xb_list)]   # value = k_r
    if kind == "ridge":
        s = sp.diags(1.0 / np.sqrt(np.maximum(k, 1.0)))
        mats = [(M @ s).tocsc() for M in mats]                                              # value = sqrt(k_r)
        keep = np.arange(len(rules))
    elif kind == "en":
        for M in mats:
            M.data[:] = 1.0
        mats = [M.tocsc() for M in mats]
        keep = np.flatnonzero(np.diff(mats[0].indptr) > 0)
        mats = [M[:, keep].tocsc() for M in mats]
    else:
        raise ValueError(kind)
    for M in mats:
        M.sort_indices()
    return dict(Za=mats[0], Zb=mats[1:], rules=[rules[i] for i in keep], k=k[keep], keep=keep,
                n_slots=int((ids >= 0).sum()), n_unique=len(rules))


# ================================================================================================ numba kernels
@nb.njit(parallel=True, cache=True)
def _spmv(indptr, indices, data, v, out):
    """out = A v for a CSR A (or A^T v for a CSC A)."""
    for i in nb.prange(len(indptr) - 1):
        s = 0.0
        for q in range(indptr[i], indptr[i + 1]):
            s += data[q] * v[indices[q]]
        out[i] = s


class _Op:
    """Centred design operator: Zc v = Z v - (zbar . v) 1 ; Zc^T u = Z^T u - zbar (1 . u)."""

    def __init__(self, Z):
        Z = Z.tocsc()
        self.n, self.p = Z.shape
        self.csc = Z
        self.csr = Z.tocsr()
        self.csr.sort_indices()
        self.colsum = np.asarray(Z.sum(0)).ravel()
        self.zbar = self.colsum / self.n
        self.sumsq = np.asarray(Z.multiply(Z).sum(0)).ravel()
        self._u = np.empty(self.n)
        self._w = np.empty(self.p)

    def mv(self, v):
        _spmv(self.csr.indptr, self.csr.indices, self.csr.data, v, self._u)
        return self._u - float(self.zbar @ v)

    def rmv(self, u):
        _spmv(self.csc.indptr, self.csc.indices, self.csc.data, u, self._w)
        return self._w - self.zbar * float(u.sum())


def predict_lin(Zb, gamma, b0):
    Zb = Zb.tocsr()
    out = np.empty(Zb.shape[0])
    _spmv(Zb.indptr, Zb.indices, Zb.data, np.ascontiguousarray(gamma, float), out)
    return b0 + out


# ================================================================================================ ridge (PCG)
class RidgePath:
    """min |yc - Zc g|^2 + lam |g|^2. Preconditioned CG on (Zc^T Zc + lam I) g = Zc^T yc."""

    def __init__(self, Z, y):
        self.op = _Op(Z)
        self.ybar = float(np.mean(y))
        self.yc = np.asarray(y, float) - self.ybar
        self.b = self.op.rmv(self.yc)
        self.d0 = np.maximum(self.op.sumsq - self.op.n * self.op.zbar ** 2, 0.0)
        self.tele = []

    def solve(self, lam, x0=None, tol=1e-10, maxit=50000):
        op = self.op
        x = np.zeros(op.p) if x0 is None else x0.copy()
        Minv = 1.0 / (self.d0 + lam)
        r = self.b - (op.rmv(op.mv(x)) + lam * x)
        z = Minv * r
        pd = z.copy()
        rz = float(r @ z)
        bn = float(np.linalg.norm(self.b)) + 1e-300
        it = 0
        while it < maxit:
            rn = float(np.linalg.norm(r))
            if rn <= tol * bn:
                break
            Ap = op.rmv(op.mv(pd)) + lam * pd
            a = rz / float(pd @ Ap)
            x += a * pd
            r -= a * Ap
            z = Minv * r
            rz_new = float(r @ z)
            pd = z + (rz_new / rz) * pd
            rz = rz_new
            it += 1
        self.tele.append(dict(lam=float(lam), it=it, relres=float(np.linalg.norm(r)) / bn))
        return x

    def path(self, lams, tol=1e-10, maxit=50000):
        """Solutions for every lam (any order; solved from the largest lam down, warm starts)."""
        lams = np.asarray(lams, float)
        out = [None] * len(lams)
        x = None
        for i in np.argsort(-lams):
            x = self.solve(lams[i], x, tol=tol, maxit=maxit)
            out[i] = x.copy()
        return out

    def b0(self, g):
        return self.ybar - float(self.op.zbar @ g)


# ================================================================================================ elastic net (CD)
@nb.njit(parallel=True, cache=True)
def _grad_all(indptr, indices, data, r_raw, s, colsum, n, out):
    for j in nb.prange(len(indptr) - 1):
        a = 0.0
        for q in range(indptr[j], indptr[j + 1]):
            a += data[q] * r_raw[indices[q]]
        out[j] = (a + s * colsum[j]) / n


@nb.njit(cache=True)
def _cd_pass(idx, indptr, indices, data, colsum, mu, v, beta, r_raw, s_arr, n, a1, a2):
    """One cyclic CD pass over the columns idx. Returns max (delta^2 v_j)."""
    mx = 0.0
    s = s_arr[0]
    for t in range(len(idx)):
        j = idx[t]
        vj = v[j]
        if vj <= 0.0:
            continue
        a = 0.0
        for q in range(indptr[j], indptr[j + 1]):
            a += data[q] * r_raw[indices[q]]
        g = (a + s * colsum[j]) / n
        rho = g + vj * beta[j]
        if rho > a1:
            new = (rho - a1) / (vj + a2)
        elif rho < -a1:
            new = (rho + a1) / (vj + a2)
        else:
            new = 0.0
        d = new - beta[j]
        if d != 0.0:
            for q in range(indptr[j], indptr[j + 1]):
                r_raw[indices[q]] -= d * data[q]
            s += d * mu[j]
            beta[j] = new
            c = d * d * vj
            if c > mx:
                mx = c
    s_arr[0] = s
    return mx


class ENPath:
    """sklearn ElasticNet objective on a sparse design with intercept:
    (1 / 2n) |yc - Zc b|^2 + alpha l1 |b|_1 + alpha (1 - l1) / 2 |b|^2."""

    def __init__(self, Z, y, l1=0.5):
        Z = Z.tocsc()
        Z.sort_indices()
        self.Z = Z
        self.n, self.p = Z.shape
        self.l1 = l1
        self.colsum = np.asarray(Z.sum(0)).ravel()
        self.mu = self.colsum / self.n
        self.v = np.maximum(np.asarray(Z.multiply(Z).sum(0)).ravel() / self.n - self.mu ** 2, 0.0)
        self.ybar = float(np.mean(y))
        self.yc = np.asarray(y, float) - self.ybar
        self.yy = float(self.yc @ self.yc)
        self.tele = []

    def grad(self, beta, r_raw):
        g = np.empty(self.p)
        s = float(self.mu @ beta)
        _grad_all(self.Z.indptr, self.Z.indices, self.Z.data, r_raw, s, self.colsum, float(self.n), g)
        return g

    def alpha_max(self):
        g = self.grad(np.zeros(self.p), self.yc.copy())
        return float(np.abs(g).max() / self.l1)

    def gap(self, beta, r_raw, alpha):
        """sklearn duality gap (unscaled), relative to yc . yc."""
        s = float(self.mu @ beta)
        Rr = r_raw + s
        g = self.grad(beta, r_raw) * self.n
        a_, b_ = alpha * self.l1 * self.n, alpha * (1 - self.l1) * self.n
        XtA = g - b_ * beta
        dn = float(np.abs(XtA).max()) if self.p else 0.0
        R2 = float(Rr @ Rr)
        w2 = float(beta @ beta)
        if dn > a_:
            const = a_ / dn
            gap = 0.5 * (R2 + R2 * const ** 2)
        else:
            const = 1.0
            gap = R2
        gap += a_ * float(np.abs(beta).sum()) - const * float(Rr @ self.yc) + 0.5 * b_ * (1 + const ** 2) * w2
        return gap / max(self.yy, 1e-300)

    def _primal(self, beta, r_raw, alpha):
        R_ = r_raw + float(self.mu @ beta)
        return (0.5 * float(R_ @ R_) / self.n + alpha * self.l1 * float(np.abs(beta).sum())
                + 0.5 * alpha * (1 - self.l1) * float(beta @ beta))

    def _resid(self, beta):
        nz = np.flatnonzero(beta)
        return self.yc - (self.Z[:, nz] @ beta[nz] if len(nz) else 0.0)

    def path(self, alphas, tol=1e-4, gap_tol=1e-4, max_outer=8, max_ep=2000, M=5, verbose=False):
        """Coefficients for each alpha (decreasing). Working sets (nonzero + top KKT violators), CD with Anderson
        extrapolation every M epochs (accepted only if the objective falls), stop on the full duality gap."""
        Z = self.Z
        beta = np.zeros(self.p)
        r_raw = self.yc.copy()
        s_arr = np.zeros(1)
        out = []
        vy = self.yy / self.n
        for alpha in alphas:
            t0 = time.time()
            a1, a2 = alpha * self.l1, alpha * (1 - self.l1)
            tl = tol
            eps, n_acc, gp, ws = 0, 0, np.nan, np.zeros(0, np.int64)
            for outer in range(max_outer):
                s_arr[0] = float(self.mu @ beta)
                gp = self.gap(beta, r_raw, alpha)
                if gp <= gap_tol:
                    break
                g = self.grad(beta, r_raw)
                score = np.abs(g) / a1
                score[beta != 0] = np.inf
                k = int(min(self.p, max(2 * int((beta != 0).sum()), 100, int((score > 1.0).sum()))))
                ws = np.sort(np.argpartition(-score, k - 1)[:k]).astype(np.int64)
                hist = []
                for ep in range(max_ep):
                    mx = _cd_pass(ws, Z.indptr, Z.indices, Z.data, self.colsum, self.mu, self.v, beta, r_raw,
                                  s_arr, float(self.n), a1, a2)
                    eps += 1
                    if mx < tl ** 2 * vy:
                        break
                    hist.append(beta[ws].copy())
                    if len(hist) == M + 1:
                        U = np.diff(np.stack(hist), axis=0)
                        C = U @ U.T
                        try:
                            z = np.linalg.solve(C + 1e-12 * np.trace(C) * np.eye(M), np.ones(M))
                            c = z / z.sum()
                            be = c @ np.stack(hist[1:])
                            trial = beta.copy()
                            trial[ws] = be
                            rt = self._resid(trial)
                            if self._primal(trial, rt, alpha) < self._primal(beta, r_raw, alpha):
                                beta[:] = trial
                                r_raw[:] = rt
                                s_arr[0] = float(self.mu @ beta)
                                n_acc += 1
                        except np.linalg.LinAlgError:
                            pass
                        hist = []
                tl = tl / 10.0
            s_arr[0] = float(self.mu @ beta)
            gp = self.gap(beta, r_raw, alpha)
            self.tele.append(dict(alpha=float(alpha), epochs=eps, ws=len(ws), anderson=n_acc, outer=outer,
                                  nnz=int((beta != 0).sum()), gap=float(gp), sec=time.time() - t0))
            self.tele[-1]["passes"] = eps
            if verbose:
                print(self.tele[-1], flush=True)
            out.append(beta.copy())
        return out
    def b0(self, beta):
        return self.ybar - float(self.mu @ beta)


# ================================================================================================ sparse-group lasso
@nb.njit(cache=True)
def _sgl_pass(gidx, gptr, gcols, indptr, indices, data, colsum, mu, n, beta, r_raw, s_arr, Lg, wg, a1, a2, inner):
    """One pass of block prox-gradient over the groups gidx. Returns max (delta^2) x L over coordinates."""
    mx = 0.0
    s = s_arr[0]
    for t in range(len(gidx)):
        g = gidx[t]
        c0, c1 = gptr[g], gptr[g + 1]
        m = c1 - c0
        L = Lg[g]
        if L <= 0.0:
            continue
        grad = np.empty(m)
        for it in range(inner):
            allzero = True
            for a in range(m):
                j = gcols[c0 + a]
                acc = 0.0
                for q in range(indptr[j], indptr[j + 1]):
                    acc += data[q] * r_raw[indices[q]]
                grad[a] = (acc + s * colsum[j]) / n
                if beta[j] != 0.0:
                    allzero = False
            if allzero and it == 0:                  # group-zero test at beta_g = 0
                nrm = 0.0
                for a in range(m):
                    u = abs(grad[a]) - a1
                    if u > 0:
                        nrm += u * u
                if np.sqrt(nrm) <= a2 * wg[g]:
                    break
            nrm = 0.0
            u = np.empty(m)
            for a in range(m):
                j = gcols[c0 + a]
                z = beta[j] + grad[a] / L
                th = a1 / L
                if z > th:
                    u[a] = z - th
                elif z < -th:
                    u[a] = z + th
                else:
                    u[a] = 0.0
                nrm += u[a] * u[a]
            nrm = np.sqrt(nrm)
            sc = 0.0
            if nrm > 0.0:
                sc = 1.0 - a2 * wg[g] / (L * nrm)
                if sc < 0.0:
                    sc = 0.0
            step = 0.0
            for a in range(m):
                j = gcols[c0 + a]
                new = sc * u[a]
                d = new - beta[j]
                if d != 0.0:
                    for q in range(indptr[j], indptr[j + 1]):
                        r_raw[indices[q]] -= d * data[q]
                    s += d * mu[j]
                    beta[j] = new
                    step += d * d
            if step * L > mx:
                mx = step * L
            if step * L < 1e-14:
                break
    s_arr[0] = s
    return mx


class SGLPath:
    """(1 / 2n) |yc - Zc b|^2 + alpha (tau |b|_1 + (1 - tau) sum_g sqrt(p_g) |b_g|_2), groups = feature subsets."""

    def __init__(self, Z, y, groups, tau=0.5, power_its=40, seed=0):
        Z = Z.tocsc()
        Z.sort_indices()
        self.Z, self.n, self.p, self.tau = Z, Z.shape[0], Z.shape[1], tau
        self.colsum = np.asarray(Z.sum(0)).ravel()
        self.mu = self.colsum / self.n
        groups = np.asarray(groups, np.int64)
        self.G = int(groups.max()) + 1
        o = np.argsort(groups, kind="stable")
        self.gcols = o.astype(np.int64)
        self.gptr = np.zeros(self.G + 1, np.int64)
        self.gptr[1:] = np.cumsum(np.bincount(groups, minlength=self.G))
        self.wg = np.sqrt(np.diff(self.gptr).astype(float))
        self.ybar = float(np.mean(y))
        self.yc = np.asarray(y, float) - self.ybar
        self.yy = float(self.yc @ self.yc)
        rng = np.random.default_rng(seed)
        self.Lg = np.zeros(self.G)
        csr = Z.tocsr()
        for g in range(self.G):                      # power iteration on (1/n) Zc_g^T Zc_g (x 1.05 safety)
            cols = self.gcols[self.gptr[g]:self.gptr[g + 1]]
            Zg = Z[:, cols]
            mg = self.mu[cols]
            v = rng.standard_normal(len(cols))
            lam = 0.0
            for _ in range(power_its):
                v /= np.linalg.norm(v) + 1e-300
                u = Zg @ v - float(mg @ v)
                w = (Zg.T @ u - mg * u.sum()) / self.n
                lam = float(v @ w)
                v = w
            self.Lg[g] = 1.05 * lam + 1e-12
        del csr
        self.tele = []

    def grad(self, beta, r_raw):
        g = np.empty(self.p)
        _grad_all(self.Z.indptr, self.Z.indices, self.Z.data, r_raw, float(self.mu @ beta), self.colsum,
                  float(self.n), g)
        return g

    def alpha_max(self):
        g = np.abs(self.grad(np.zeros(self.p), self.yc.copy()))
        best = 0.0
        for k in range(self.G):
            gg = g[self.gcols[self.gptr[k]:self.gptr[k + 1]]]
            lo, hi = 0.0, float(gg.max()) / self.tau + 1e-12            # zero group at alpha >= hi surely
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                ok = np.sqrt((np.maximum(gg - mid * self.tau, 0.0) ** 2).sum()) <= mid * (1 - self.tau) * self.wg[k]
                hi, lo = (mid, lo) if ok else (hi, mid)
            best = max(best, hi)
        return best

    def path(self, alphas, tol=1e-6, max_pass=3000, inner=5):
        Z = self.Z
        beta = np.zeros(self.p)
        r_raw = self.yc.copy()
        s_arr = np.zeros(1)
        out = []
        allg = np.arange(self.G, dtype=np.int64)
        vy = self.yy / self.n
        for alpha in alphas:
            t0 = time.time()
            a1, a2 = alpha * self.tau, alpha * (1 - self.tau)
            passes, conv = 0, False
            while passes < max_pass:
                mx = _sgl_pass(allg, self.gptr, self.gcols, Z.indptr, Z.indices, Z.data, self.colsum, self.mu,
                               float(self.n), beta, r_raw, s_arr, self.Lg, self.wg, a1, a2, inner)
                passes += 1
                if mx < tol ** 2 * vy:
                    conv = True
                    break
                nzg = np.array([k for k in range(self.G)
                                if np.any(beta[self.gcols[self.gptr[k]:self.gptr[k + 1]]] != 0)], np.int64)
                for _ in range(20):
                    mx2 = _sgl_pass(nzg, self.gptr, self.gcols, Z.indptr, Z.indices, Z.data, self.colsum, self.mu,
                                    float(self.n), beta, r_raw, s_arr, self.Lg, self.wg, a1, a2, inner)
                    passes += 1
                    if mx2 < tol ** 2 * vy:
                        break
                s_arr[0] = float(self.mu @ beta)
            ng = sum(1 for k in range(self.G) if np.any(beta[self.gcols[self.gptr[k]:self.gptr[k + 1]]] != 0))
            self.tele.append(dict(alpha=float(alpha), passes=passes, conv=conv, nnz=int((beta != 0).sum()),
                                  groups=ng, sec=time.time() - t0))
            out.append(beta.copy())
        return out

    def b0(self, beta):
        return self.ybar - float(self.mu @ beta)


# ================================================================================================ subset export
def subset_ids(rules):
    """Feature subset of each rule (sorted tuple) and an integer id per distinct subset."""
    subs = [tuple(sorted(int(f) for f, _, _ in r)) for r in rules]
    uniq = sorted(set(subs), key=lambda s: (len(s), s))
    key = {s: i for i, s in enumerate(uniq)}
    return np.array([key[s] for s in subs], np.int64), uniq


@nb.njit(parallel=True, cache=True)
def _export_eval(X, feat, lo, hi, coef, sid, nS):
    m = X.shape[0]
    F = np.zeros((m, nS))
    for i in nb.prange(m):
        for r in range(feat.shape[0]):
            ok = True
            for b in range(feat.shape[1]):
                f = feat[r, b]
                if f < 0:
                    break
                x = X[i, f]
                if not (x > lo[r, b] and x <= hi[r, b]):
                    ok = False
                    break
            if ok:
                F[i, sid[r]] += coef[r]
    return F


class SubsetModel:
    """f(x) = b0 + sum_S F_S(x_S), F_S = sum of the active rules whose feature set is S. Interval tests only."""

    def __init__(self, rules, coef, b0, names=None):
        nz = np.flatnonzero(np.asarray(coef) != 0)
        self.rules = [rules[i] for i in nz]
        self.coef = np.asarray(coef, float)[nz]
        self.b0 = float(b0)
        self.sid, self.subsets = subset_ids(self.rules) if len(nz) else (np.zeros(0, np.int64), [])
        D = max([len(r) for r in self.rules] + [1])
        self.feat = -np.ones((len(nz), D), np.int64)
        self.lo = np.full((len(nz), D), -np.inf, np.float32)
        self.hi = np.full((len(nz), D), np.inf, np.float32)
        for a, r in enumerate(self.rules):
            for b, (f, lo, hi) in enumerate(r):
                self.feat[a, b], self.lo[a, b], self.hi[a, b] = f, np.float32(lo), np.float32(hi)
        self.names = names

    def components(self, X):
        X32 = np.ascontiguousarray(np.asarray(X, np.float32))
        if not len(self.rules):
            return np.zeros((len(X32), 0))
        return _export_eval(X32, self.feat, self.lo, self.hi, self.coef, self.sid, len(self.subsets))

    def predict(self, X):
        return self.b0 + self.components(X).sum(1)

    def summary(self, Xref=None):
        orders = np.array([len(r) for r in self.rules], int)
        so = np.array([len(s) for s in self.subsets], int)
        out = dict(n_active=len(self.rules), n_subsets=len(self.subsets),
                   rule_order=np.bincount(orders, minlength=7).tolist() if len(orders) else [0] * 7,
                   subset_order=np.bincount(so, minlength=7).tolist() if len(so) else [0] * 7)
        if Xref is not None and len(self.rules):
            F = self.components(Xref)
            v = F.var(0)
            o = np.argsort(-v)
            cv = np.cumsum(v[o]) / max(v.sum(), 1e-300)
            out["subsets90_var"] = int(np.searchsorted(cv, 0.90) + 1)
            out["top_subsets"] = [dict(S=[self.names[f] if self.names else f"x{f}" for f in self.subsets[q]],
                                       var_share=float(v[q] / max(v.sum(), 1e-300)),
                                       n_rules=int((self.sid == q).sum())) for q in o[:8]]
        return out

    def to_json(self):
        nm = (lambda f: self.names[f]) if self.names else (lambda f: f"x{f}")
        comps = []
        for q, S in enumerate(self.subsets):
            rr = np.flatnonzero(self.sid == q)
            comps.append(dict(S=[nm(f) for f in S], rules=[dict(coef=float(self.coef[a]), box=[
                [nm(int(f)), float(lo), float(hi)] for f, lo, hi in self.rules[a]]) for a in rr]))
        return dict(b0=self.b0, components=comps)





