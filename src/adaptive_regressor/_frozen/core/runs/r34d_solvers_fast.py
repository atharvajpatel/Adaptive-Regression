r"""R34d: fast solvers for the CatBoost leaf-rule members (new file; r34b_solvers.py is not changed).

The objectives are the same as in r34b_solvers.py. Only the solvers change.

ENFast (elastic net, sklearn objective, same alpha grid, same implicit centring):
  (1 / 2n) |yc - Zc b|^2 + alpha l1 |b|_1 + alpha (1 - l1) / 2 |b|^2.
  Each round does three steps:
  - It computes the full gradient and the duality gap (one sparse pass). It stops when the gap is small.
  - It runs a few cyclic CD passes on the working set (support + KKT violators). This step finds the sign pattern.
  - It does an exact Newton step on the support with the signs fixed: (Q_SS + a2 I) b_S = c_S - a1 s_S.
    Q = Zc^T Zc / n. The step stops at the first sign change (an active-set QP step). The objective always falls.
  Q_SS comes from exact integer co-occurrence counts. The counts are stored in float32 and are exact (< 2^24).
  The Gram rows are computed on demand and kept in a cache. Only the rows of the support are computed.
  Option cd="cov": covariance-update CD on the cached Gram (glmnet style), for comparison only.

RidgeDual (ridge on the sqrt(k) rule design = ridge on the (tree, leaf) slots, the same lam as RidgePath):
  The dual form (Kc + lam I) a = yc, K = leaf kernel = exact integer counts (float32 storage, exact).
  mode "hybrid": dual CG for the large lam (few steps), then one float64 Cholesky per small lam.
  mode "chol" / "evd": direct solves only. The primal g = Zc^T a gives the predictions.

lam_rel_grid / en_grid: grid helpers. A unit-invariant EN grid is in en_grid(kind="std") (diagnosis only).
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

import numba as nb

import r34b_solvers as V


# ================================================================================================ Gram kernels
@nb.njit(parallel=True, cache=True)
def _gram_rows(cols, cptr, cidx, rptr, ridx, out):
    """out[a, k] = number of rows that have both column cols[a] and column k (binary design)."""
    for a in nb.prange(len(cols)):
        j = cols[a]
        for q in range(cptr[j], cptr[j + 1]):
            i = cidx[q]
            for t in range(rptr[i], rptr[i + 1]):
                out[a, ridx[t]] += 1.0


@nb.njit(parallel=True, cache=True)
def _leaf_kernel32(La, rows, off, nb_rows, out):
    """out[i, j] = sum_t [La[i, t] == Lb[j, t]] as float32 (exact counts). rows / off index Lb by leaf."""
    n, T = La.shape
    for i in nb.prange(n):
        for t in range(T):
            l = La[i, t]
            for q in range(off[t, l], off[t, l + 1]):
                out[i, rows[t, q]] += 1.0


def leaf_kernel32(La, Lb, n_leaves):
    nbr, T = Lb.shape
    rows = np.argsort(Lb, axis=0, kind="stable").T.astype(np.int64).copy()
    cnt = np.stack([np.bincount(Lb[:, t], minlength=n_leaves) for t in range(T)])
    off = np.zeros((T, n_leaves + 1), np.int64)
    off[:, 1:] = np.cumsum(cnt, 1)
    out = np.zeros((La.shape[0], nbr), np.float32)
    _leaf_kernel32(np.ascontiguousarray(La, np.int64), rows, off, nbr, out)
    return out


class GramCache:
    """Rows of the count Gram C = Z^T Z (binary Z), computed on demand, float32 (exact integers)."""

    def __init__(self, Zcsc, Zcsr):
        self.cptr, self.cidx = Zcsc.indptr, Zcsc.indices
        self.rptr, self.ridx = Zcsr.indptr, Zcsr.indices
        self.p = Zcsc.shape[1]
        self.slot = -np.ones(self.p, np.int64)
        self.buf = np.zeros((0, self.p), np.float32)
        self.used = 0
        self.sec = 0.0
        self.rows_built = 0

    def rows(self, cols):
        """Make sure that the cache holds the count rows of the columns cols."""
        cols = np.asarray(cols, np.int64)
        miss = cols[self.slot[cols] < 0]
        if len(miss):
            t0 = time.time()
            need = self.used + len(miss)
            if need > len(self.buf):
                cap = min(self.p, max(need, 2 * len(self.buf), 256))
                nb_ = np.zeros((cap, self.p), np.float32)
                nb_[: self.used] = self.buf[: self.used]
                self.buf = nb_
            blk = np.zeros((len(miss), self.p), np.float32)
            _gram_rows(miss, self.cptr, self.cidx, self.rptr, self.ridx, blk)
            self.buf[self.used: need] = blk
            self.slot[miss] = np.arange(self.used, need)
            self.used = need
            self.sec += time.time() - t0
            self.rows_built += len(miss)
        return None

    def nbytes(self):
        return self.buf.nbytes


# ================================================================================================ EN kernels
@nb.njit(cache=True)
def _cd_cov_pass(Q, qd, beta, g, a1, a2):
    """One CD pass in covariance form on a dense centred Q (k x k). g = c - Q beta (kept up to date)."""
    k = len(beta)
    mx = 0.0
    for j in range(k):
        vj = qd[j]
        if vj <= 0.0:
            continue
        rho = g[j] + vj * beta[j]
        if rho > a1:
            new = (rho - a1) / (vj + a2)
        elif rho < -a1:
            new = (rho + a1) / (vj + a2)
        else:
            new = 0.0
        d = new - beta[j]
        if d != 0.0:
            for m in range(k):
                g[m] -= d * Q[m, j]
            beta[j] = new
            c = d * d * vj
            if c > mx:
                mx = c
    return mx


class ENFast(V.ENPath):
    """Same objective, same grid and same gap formula as r34b_solvers.ENPath. Exact active-set Newton polish."""

    def __init__(self, Z, y, l1=0.5):
        super().__init__(Z, y, l1=l1)
        self.csr = self.Z.tocsr()
        self.csr.sort_indices()
        self.G = GramCache(self.Z, self.csr)
        self.c0 = self.grad(np.zeros(self.p), self.yc.copy())         # Zc^T yc / n

    # ---------------------------------------------------------------- helpers
    def _gap_from(self, beta, r_raw, g, a1, a2):
        """The same gap as ENPath.gap (a1 = alpha l1, a2 = alpha (1 - l1)), with a gradient already computed."""
        s = float(self.mu @ beta)
        Rr = r_raw + s
        a_, b_ = a1 * self.n, a2 * self.n
        XtA = g * self.n - b_ * beta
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

    def Q(self, S):
        """Centred Q_SS = (C_SS - n mu_S mu_S^T) / n in float64."""
        self.G.rows(S)                                                   # fill the cache (no copy kept)
        C = self.G.buf[np.ix_(self.G.slot[S], S)].astype(np.float64)
        m = self.mu[S]
        C -= self.n * np.outer(m, m)
        C /= self.n
        return C

    def _solve_S(self, S, rhs, a2, tele):
        """Solve (Q_SS + a2 I) x = rhs (float64 Cholesky). The GPU subclass overrides this method."""
        t0 = time.time()
        H = self.Q(S)
        H[np.diag_indices_from(H)] += a2
        tele["q_sec"] += time.time() - t0
        t0 = time.time()
        cf = sla.cho_factor(H, overwrite_a=True, check_finite=False)
        x = sla.cho_solve(cf, rhs, check_finite=False)
        tele["chol_sec"] += time.time() - t0
        return x

    def _obj(self, beta, a1, a2):
        R_ = self._resid(beta) + float(self.mu @ beta)
        return 0.5 * float(R_ @ R_) / self.n + a1 * float(np.abs(beta).sum()) + 0.5 * a2 * float(beta @ beta)

    def _newton(self, beta, a1, a2, tele, max_steps=4):
        """Active-set Newton on the support with fixed signs (at most max_steps factorisations per call).
        Each step solves the restricted quadratic exactly. If some signs change, it tries the points b + t d
        (t = 1, 1/2, 1/4, 1/8 and the first sign change), sets the coordinates that cross zero to 0, and keeps
        the point with the lowest objective. The objective never rises. CD rounds fix the remaining sign errors."""
        for _ in range(max_steps):
            S = np.flatnonzero(beta)
            if not len(S):
                return
            s = np.sign(beta[S])
            bs = self._solve_S(S, self.c0[S] - a1 * s, a2, tele)
            tele["newton"] += 1
            tele["max_S"] = max(tele["max_S"], len(S))
            bad = s * bs <= 0.0
            if not bad.any():
                beta[S] = bs
                return
            b = beta[S]
            d = bs - b
            tt = b[bad] / (b[bad] - bs[bad])
            ts = float(tt.min())                                           # first sign change (safe step)
            best, best_o = None, self._obj(beta, a1, a2)
            for t in (1.0, 0.5, 0.25, 0.125, ts):                          # projected search on the orthant
                nb_ = b + t * d
                nb_[s * nb_ <= 0.0] = 0.0
                trial = beta.copy()
                trial[S] = nb_
                o = self._obj(trial, a1, a2)
                if o < best_o:
                    best, best_o, bt = trial, o, t
            if best is None:
                return
            beta[:] = best
            if bt > ts:
                tele["proj_ok"] += 1

    # ---------------------------------------------------------------- path
    def _pdas(self, beta, g, a1, a2, tele, grow=1.5, extra=300):
        """Primal-dual active-set step. z_j = g_j + v_j b_j (the CD fixed-point argument). The new active set is
        A = {|z_j| > a1} with signs s = sign(z_A). The step solves (Q_AA + a2 I) b_A = c_A - a1 s exactly, with
        b = 0 off A. It is kept only if the objective falls (safeguard). Returns True if the step is kept."""
        z = g + self.v * beta
        A = np.flatnonzero(np.abs(z) > a1)
        nnz = int((beta != 0).sum())
        if not len(A) or len(A) > grow * nnz + extra:
            tele["pdas_skip"] += 1
            return False
        s = np.sign(z[A])
        bA = self._solve_S(A, self.c0[A] - a1 * s, a2, tele)
        tele["max_S"] = max(tele["max_S"], len(A))
        trial = np.zeros_like(beta)
        trial[A] = bA
        if self._obj(trial, a1, a2) < self._obj(beta, a1, a2):
            beta[:] = trial
            tele["pdas_ok"] += 1
            return True
        tele["pdas_fail"] += 1
        return False

    def path(self, alphas, gap_tol=1e-9, n_cd=10, max_rounds=300, cd="resid", newton=True, ws_cap=None,
             pdas=True, pdas_fail_max=2, pairs=None, verbose=False, **_):
        """alphas: the r34b grid (a1 = alpha l1, a2 = alpha (1 - l1)). pairs: explicit (a1, a2) per point
        (diagnosis only, for example a fixed l2 part). Returns one coefficient vector per point."""
        Z = self.Z
        beta = np.zeros(self.p)
        r_raw = self.yc.copy()
        s_arr = np.zeros(1)
        out = []
        vy = self.yy / self.n
        if pairs is None:
            pairs = [(al * self.l1, al * (1 - self.l1)) for al in alphas]
        for a1, a2 in pairs:
            t0 = time.time()
            alpha = a1 / self.l1
            tele = dict(alpha=float(alpha), a1=float(a1), a2=float(a2), rounds=0, epochs=0, newton=0, proj_ok=0,
                        pdas_ok=0, pdas_fail=0, newton_rounds=0, forced=0,
                        pdas_skip=0, chol_sec=0.0, q_sec=0.0, max_S=0, ws=0)
            gp = np.nan
            slow = False                                               # PDAS / Newton only after a slow CD block
            for rnd in range(max_rounds):
                s_arr[0] = float(self.mu @ beta)
                g = self.grad(beta, r_raw)
                gp = self._gap_from(beta, r_raw, g, a1, a2)
                if gp <= gap_tol:
                    break
                tele["rounds"] += 1
                if rnd > 0 and not slow:
                    # CD said "converged" last round, but the gap is still open: CD is stalling (tiny steps
                    # far from the optimum). Force the Newton step in this round.
                    force = True
                    tele["forced"] += 1
                else:
                    force = False
                if pdas and slow and tele["pdas_fail"] < pdas_fail_max and self._pdas(beta, g, a1, a2, tele):
                    r_raw = self._resid(beta)
                    continue
                score = np.abs(g) / a1
                score[beta != 0] = np.inf
                nviol = int((score > 1.0).sum())
                k = int(min(self.p, max(2 * int((beta != 0).sum()), 100, nviol)))
                if ws_cap:
                    k = min(k, ws_cap)
                ws = np.sort(np.argpartition(-score, k - 1)[:k]).astype(np.int64)
                tele["ws"] = max(tele["ws"], len(ws))
                cd_conv = False
                if cd == "resid":
                    prev = np.inf
                    for ep in range(6 * n_cd):
                        mx = V._cd_pass(ws, Z.indptr, Z.indices, Z.data, self.colsum, self.mu, self.v, beta, r_raw,
                                        s_arr, float(self.n), a1, a2)
                        tele["epochs"] += 1
                        if mx < 1e-12 * vy:
                            cd_conv = True                             # CD alone is fast here: no Newton step
                            break
                        if ep + 1 >= n_cd and mx > 0.3 * prev:         # slow linear rate: go to Newton
                            break
                        prev = mx
                else:                                                  # covariance-update CD on the Gram
                    Qw = self.Q(ws)
                    bw = beta[ws].copy()
                    gw = self.c0[ws] - Qw @ bw
                    qd = np.ascontiguousarray(np.diag(Qw))
                    for _ in range(n_cd):
                        mx = _cd_cov_pass(Qw, qd, bw, gw, a1, a2)
                        tele["epochs"] += 1
                        if mx < 1e-12 * vy:
                            break
                    beta[ws] = bw
                slow = not cd_conv
                if newton and (slow or force):
                    self._newton(beta, a1, a2, tele)
                    tele["newton_rounds"] += 1
                if (newton and (slow or force)) or cd != "resid":
                    r_raw = self._resid(beta)
            s_arr[0] = float(self.mu @ beta)
            tele.update(nnz=int((beta != 0).sum()), gap=float(gp), sec=time.time() - t0,
                        gram_rows=self.G.rows_built, gram_sec=self.G.sec, gram_gb=self.G.nbytes() / 1e9)
            tele["passes"] = tele["epochs"]
            self.tele.append(tele)
            if verbose:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tele.items()}, flush=True)
            out.append(beta.copy())
        return out


# ================================================================================================ ridge (dual)
@nb.njit(parallel=True, cache=True)
def _leaf_kernel32_sym(La, rows, off, out):
    """Upper triangle (j >= i) of out[i, j] = sum_t [La[i, t] == La[j, t]] (float32, exact counts).
    rows[t, off[t, l]:off[t, l + 1]] = the rows in leaf l of tree t, in increasing order."""
    n, T = La.shape
    for i in nb.prange(n):
        for t in range(T):
            l = La[i, t]
            lo, hi = off[t, l], off[t, l + 1]
            a, b = lo, hi                                              # binary search: first row >= i
            while a < b:
                m = (a + b) // 2
                if rows[t, m] < i:
                    a = m + 1
                else:
                    b = m
            for q in range(a, hi):
                out[i, rows[t, q]] += 1.0


@nb.njit(parallel=True, cache=True)
def _mirror(out):
    n = out.shape[0]
    for i in nb.prange(n):
        for j in range(i):
            out[i, j] = out[j, i]


def leaf_kernel32_sym(La, n_leaves):
    """Full symmetric train leaf kernel (float32, exact), built from its upper triangle (half the work)."""
    n, T = La.shape
    rows = np.argsort(La, axis=0, kind="stable").T.astype(np.int64).copy()
    cnt = np.stack([np.bincount(La[:, t], minlength=n_leaves) for t in range(T)])
    off = np.zeros((T, n_leaves + 1), np.int64)
    off[:, 1:] = np.cumsum(cnt, 1)
    out = np.zeros((n, n), np.float32)
    _leaf_kernel32_sym(np.ascontiguousarray(La, np.int64), rows, off, out)
    _mirror(out)
    return out


class RidgeDual:
    """Ridge on the sqrt(k) rule design (the r34b RidgePath objective, the same lam):
    min |yc - Zc g|^2 + lam |g|^2  <=>  (Kc + lam I) a = yc,  g = Zc^T a,  Kc = Zc Zc^T (centred leaf kernel).
    mode "hybrid" (default): lam from large to small. Jacobi CG in the dual (matvec = 2 sparse passes, warm start)
      while it converges within cg_max steps. After the first CG miss, one float64 Cholesky per lam.
    mode "chol": one float64 Cholesky per lam. mode "evd": one float64 eigh (driver evd) for all lam.
    The kernel is exact integer counts in float32; it is built only when a direct solve is needed.
    Predictions use the primal g: pred = b0 + Zb g (r34b predict_lin), so no val kernel is needed."""

    def __init__(self, Za, ya, La, n_leaves):
        self.op = V._Op(Za)
        self.La, self.nl = La, n_leaves
        self.n = len(ya)
        self.ybar = float(np.mean(ya))
        self.yc = np.asarray(ya, float) - self.ybar
        self.K = None
        self.tele = dict(kernel_sec=0.0, chol_sec=0.0, cg_its=[], form=[])
        self.dK = None

    def kernel(self):
        if self.K is None:
            t0 = time.time()
            self.K = leaf_kernel32_sym(self.La, self.nl)
            self.kbar = self.K.mean(0, dtype=np.float64)
            self.kk = float(self.kbar.mean())
            self.tele["kernel_sec"] += time.time() - t0
        return self.K

    def _Kc64(self):
        """Centred kernel in float64, Fortran order (LAPACK works in place, no copy)."""
        K = self.kernel()
        M = np.empty((self.n, self.n), order="F")
        M.T[:] = K                                                     # K is symmetric: a C-order write
        M -= self.kbar[None, :]
        M -= self.kbar[:, None]
        M += self.kk
        return M

    def _diag(self):
        if self.dK is None:                                            # diag Kc = |Zc_i|^2 (rows of the centred design)
            Zr = self.op.csr
            rs = np.asarray(Zr.multiply(Zr).sum(1)).ravel()
            zz = float(self.op.zbar @ self.op.zbar)
            cross = Zr @ self.op.zbar
            self.dK = rs - 2 * cross + zz
        return self.dK

    def _cg(self, lam, a, tol, maxit):
        op = self.op
        mv = lambda v: op.mv(op.rmv(v)) + lam * v                     # noqa: E731
        Minv = 1.0 / (self._diag() + lam)
        r = self.yc - mv(a)
        z = Minv * r
        pd = z.copy()
        rz = float(r @ z)
        bn = float(np.linalg.norm(self.yc)) + 1e-300
        for it in range(maxit + 1):
            if float(np.linalg.norm(r)) <= tol * bn:
                return a, it, True
            if it == maxit:
                break
            Ap = mv(pd)
            al = rz / float(pd @ Ap)
            a = a + al * pd
            r = r - al * Ap
            z = Minv * r
            rz2 = float(r @ z)
            pd = z + (rz2 / rz) * pd
            rz = rz2
        return a, maxit, False

    def path_g(self, lams, mode="hybrid", tol=1e-10, cg_max=300):
        """Primal coefficients g (one per lam, input order) and b0 = ybar - zbar . g."""
        lams = np.asarray(lams, float)
        G = [None] * len(lams)
        order = np.argsort(-lams)
        t0 = time.time()
        if mode == "evd":
            M = self._Kc64()
            S, Qm = sla.eigh(M, overwrite_a=True, check_finite=False, driver="evd")
            del M
            S = np.clip(S, 0.0, None)
            qy = Qm.T @ self.yc
            for i in order:
                G[i] = self.op.rmv(Qm @ (qy / (S + lams[i])))
                self.tele["form"].append("evd")
            del Qm
        else:
            a = np.zeros(self.n)
            direct = mode == "chol"
            for i in order:
                lam = lams[i]
                if not direct:
                    a2, its, ok = self._cg(lam, a, tol, cg_max)
                    self.tele["cg_its"].append(its)
                    if ok:
                        a = a2
                        G[i] = self.op.rmv(a)
                        self.tele["form"].append("cg")
                        continue
                    direct = True
                M = self._Kc64()
                M[np.diag_indices(self.n)] += lam
                t1 = time.time()
                cf = sla.cho_factor(M, lower=False, overwrite_a=True, check_finite=False)
                a = sla.cho_solve(cf, self.yc, check_finite=False)
                self.tele["chol_sec"] += time.time() - t1
                del cf, M
                G[i] = self.op.rmv(a)
                self.tele["form"].append("chol")
        self.tele.update(mode=mode, solve_sec=time.time() - t0)
        return G

    def b0(self, g):
        return self.ybar - float(self.op.zbar @ g)


# ================================================================================================ grids
def en_pairs(en, rel, kind="code"):
    """(a1, a2) per grid point. alpha_max = max_j |Zc_j^T yc| / (n l1) (the lam_max of the brief, already used).
    kind "code": a1 = alpha_max rel l1, a2 = alpha_max rel (1 - l1). This is the grid of the running experiments.
      The l1 part scales with the target units, and so does the l2 part. The fit is not unit-invariant.
    kind "std": the code grid for the target y / sd(y), mapped back to the units of y. The l1 part is the same
      as "code". The l2 part is divided by sd(y). The fit is then unit-invariant: b(c y) = c b(y).
    Diagnosis only. The running experiments keep kind "code"."""
    am = en.alpha_max()
    rel = np.asarray(rel, float)
    a1 = am * rel * en.l1
    a2 = am * rel * (1 - en.l1)
    if kind == "code":
        return list(zip(a1, a2))
    if kind == "std":
        sd = float(np.sqrt(en.yy / en.n))
        return list(zip(a1, a2 / sd))
    raise ValueError(kind)
