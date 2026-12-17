r"""R35 Amendment 7: the EN solver of arm E (ENFastDSSN). Source: runs/r35x_en/r35x_enfast2.py (study R35x).

Same objective, grid and certificate as r34d ENFast:
  (1 / 2n) |yc - Zc b|^2 + a1 |b|_1 + (a2 / 2) |b|^2. A point is done when the r34b duality gap <= gap_tol.
Only the search changes. Per grid point (warm start = the previous point):
  1. Working set W = support + the largest KKT violators (at most max(ws_add, |support| / 2) new columns).
  2. Dual semismooth Newton (DSSN) on the sub-problem of W. X = Zc, theta in R^n:
       phi(theta) = (n/2)|theta|^2 - theta.yc + (1/(2 a2)) sum_{j in W} (|X_j.theta| - a1)_+^2.
     phi is C^1, piecewise quadratic and n-strongly convex. Primal point b_j = soft(X_j.theta, a1) / a2.
     Newton step in A space (A = {j in W: |X_j.theta| > a1}): (Q_AA + a2 I) u = X_A^T G / n,
     d = -(G - X_A u) / n. Armijo search on phi.
  3. Primal polish: the production Newton equation (Q_SS + a2 I) b_S = c_S - a1 s_S on the support.
  4. Full KKT check; violators outside W are added; repeat. Stop on the full production gap.
  5. If DSSN does not certify the point, the production rounds (working-set CD + sign-fixed Newton, r34d) go on
     from the DSSN point (fallback). If the point is still not certified, tele["gap"] > gap_tol: the caller
     must report it (r35_rules7 logs GAP_FAIL and writes gap_fail in the call json).
GPU (gpu_class): the r34d ENFastGPU Gram (exact float32 counts) and an fp64 Cholesky on the GPU. The system
  matrix is built in row blocks. If 16 k^2 bytes do not fit the VRAM budget (lease VRAM x 0.85 - allocated, and the
  free device memory), the factor runs on the CPU (LAPACK, fp64, in place). Same equation, same precision.
Telemetry per point (self.tele): gap, nnz, rounds, sec, newton, polish, fallback, fb_rounds, max_S, ws_sizes,
  cpu_chol, chol_sec, q_sec.
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.linalg as sla

import r34b_solvers as V
import r34d_solvers_fast as F

SOLVER = "dssn7"


class ENFastDSSN(F.ENFast):
    # ------------------------------------------------------------------ design products (CSR / CSC spmv, no copies)
    def _Xt(self, u):
        out = np.empty(self.p)
        V._spmv(self.Z.indptr, self.Z.indices, self.Z.data, np.ascontiguousarray(u, dtype=np.float64), out)
        return out - self.mu * float(u.sum())

    def _Zb(self, b):
        out = np.empty(self.n)
        V._spmv(self.csr.indptr, self.csr.indices, self.csr.data, np.ascontiguousarray(b, dtype=np.float64), out)
        return out

    def _X(self, b):
        return self._Zb(b) - float(self.mu @ b)

    def _resid(self, beta):
        """The r34b raw residual yc - Z beta (no centring term), by one CSR pass (no column slice copy)."""
        return self.yc - self._Zb(beta)

    def _gap_b(self, b, a1, a2, W=None):
        r_raw = self._resid(b)
        g = self.grad(b, r_raw)
        if W is not None:
            gs = np.zeros_like(g)
            gs[W] = g[W]
            g = gs
        return self._gap_from(b, r_raw, g, a1, a2)

    def _polish(self, S, sS, a1, a2, tele):
        if not len(S):
            return None
        bs = self._solve_S(S, self.c0[S] - a1 * sS, a2, tele)
        tele["polish"] += 1
        if not np.all(sS * bs > 0):
            return None
        bp = np.zeros(self.p)
        bp[S] = bs
        return bp

    # ------------------------------------------------------------------ DSSN on W
    def _dssn(self, beta, a1, a2, tele, gap_tol, max_newton, W):
        n, yc = self.n, self.yc
        theta = (yc - self._X(beta)) / n
        w = self._Xt(theta)

        def phi(th, w_):
            ex = np.maximum(np.abs(w_[W]) - a1, 0.0)
            return 0.5 * n * float(th @ th) - float(th @ yc) + 0.5 * float(ex @ ex) / a2

        ph = phi(theta, w)
        A_prev = None
        best_b, best_gap = beta.copy(), self._gap_b(beta, a1, a2, W)
        if best_gap <= gap_tol:
            return best_b, best_gap
        for _ in range(max_newton):
            A = W[np.abs(w[W]) > a1]
            sA = np.sign(w[A])
            b = np.zeros(self.p)
            b[A] = (w[A] - a1 * sA) / a2
            G = n * theta - yc + self._X(b)
            gp = self._gap_b(b, a1, a2, W)
            if gp < best_gap:
                best_b, best_gap = b, gp
            if best_gap <= gap_tol:
                break
            if A_prev is not None and len(A) and np.array_equal(A, A_prev):
                bp = self._polish(A, sA, a1, a2, tele)
                if bp is not None:
                    gpp = self._gap_b(bp, a1, a2, W)
                    if gpp < best_gap:
                        best_b, best_gap = bp, gpp
                    if best_gap <= gap_tol:
                        break
            A_prev = A
            if len(A):
                u = self._solve_S(A, self._Xt(G)[A] / n, a2, tele)
                tele["newton"] += 1
                tele["max_S"] = max(tele["max_S"], len(A))
                xu = np.zeros(self.p)
                xu[A] = u
                d = -(G - self._X(xu)) / n
            else:
                d = -G / n
            wd = self._Xt(d)
            slope = float(G @ d)
            if slope >= 0:
                tele["bad_dir"] += 1
                break
            t = 1.0
            for _ls in range(40):
                th2, w2 = theta + t * d, w + t * wd
                p2 = phi(th2, w2)
                if p2 <= ph + 1e-4 * t * slope:
                    break
                t *= 0.5
            else:                                                     # precision limit of the dual: polish on A
                tele["ls_fail"] += 1
                bp = self._polish(A, sA, a1, a2, tele)
                if bp is not None:
                    gpp = self._gap_b(bp, a1, a2, W)
                    if gpp < best_gap:
                        best_b, best_gap = bp, gpp
                break
            theta, w, ph = th2, w2, p2
        return best_b, best_gap

    def _point(self, beta, a1, a2, tele, gap_tol, max_newton, ws_add):
        r_raw = self._resid(beta)
        g = self.grad(beta, r_raw)
        sup = np.flatnonzero(beta)
        viol = np.flatnonzero((np.abs(g) > a1) & (beta == 0))
        m = int(max(ws_add, 0.5 * len(sup)))
        if len(viol) > m:
            viol = viol[np.argpartition(-np.abs(g[viol]), m - 1)[:m]]
        W = np.union1d(sup, viol).astype(np.int64) if ws_add else np.arange(self.p, dtype=np.int64)
        b, gp = beta, np.inf
        for _outer in range(50):
            tele["ws_sizes"].append(int(len(W)))
            b, _ = self._dssn(b, a1, a2, tele, gap_tol, max_newton, W)
            gp = self._gap_b(b, a1, a2)
            if gp > gap_tol and (b != 0).any():
                S = np.flatnonzero(b)
                bp = self._polish(S, np.sign(b[S]), a1, a2, tele)
                if bp is not None:
                    gpp = self._gap_b(bp, a1, a2)
                    if gpp < gp:
                        b, gp = bp, gpp
            if gp <= gap_tol:
                break
            g = self.grad(b, self._resid(b))
            out = np.ones(self.p, bool)
            out[W] = False
            viol = np.flatnonzero(out & (np.abs(g) > a1))
            if not len(viol):
                break
            m = int(max(ws_add, 0.5 * len(W)))
            if len(viol) > m:
                viol = viol[np.argpartition(-np.abs(g[viol]), m - 1)[:m]]
            W = np.union1d(W, viol).astype(np.int64)
        if gp <= gap_tol and (b != 0).any():                          # final polish (the production equation)
            S = np.flatnonzero(b)
            bp = self._polish(S, np.sign(b[S]), a1, a2, tele)
            if bp is not None:
                gpp = self._gap_b(bp, a1, a2)
                if gpp <= gp:
                    b, gp = bp, gpp
        return b, gp

    # ------------------------------------------------------------------ fallback: the r34d production round
    def _rounds(self, beta, a1, a2, tele, gap_tol, n_cd=10, max_rounds=3000):
        Z = self.Z
        beta = beta.copy()
        r_raw = self._resid(beta)
        s_arr = np.zeros(1)
        vy = self.yy / self.n
        last_conv, gp = False, np.inf
        for _ in range(max_rounds):
            s_arr[0] = float(self.mu @ beta)
            g = self.grad(beta, r_raw)
            gp = self._gap_from(beta, r_raw, g, a1, a2)
            if gp <= gap_tol:
                break
            tele["fb_rounds"] += 1
            score = np.abs(g) / a1
            score[beta != 0] = np.inf
            k = int(min(self.p, max(2 * int((beta != 0).sum()), 100, int((score > 1.0).sum()))))
            ws = np.sort(np.argpartition(-score, k - 1)[:k]).astype(np.int64)
            cd_conv, prev = False, np.inf
            for ep in range(6 * n_cd):
                mx = V._cd_pass(ws, Z.indptr, Z.indices, Z.data, self.colsum, self.mu, self.v, beta, r_raw,
                                s_arr, float(self.n), a1, a2)
                if mx < 1e-12 * vy:
                    cd_conv = True
                    break
                if ep + 1 >= n_cd and mx > 0.3 * prev:
                    break
                prev = mx
            if not cd_conv or last_conv:
                self._newton(beta, a1, a2, tele)
                r_raw = self._resid(beta)
            last_conv = cd_conv
        return beta, gp

    # ------------------------------------------------------------------ path (the r34d ENFast.path interface)
    def path(self, alphas, gap_tol=1e-9, pairs=None, max_newton=60, ws_add=500, verbose=False, **_):
        if pairs is None:
            pairs = [(al * self.l1, al * (1 - self.l1)) for al in alphas]
        out = []
        beta = np.zeros(self.p)
        for a1, a2 in pairs:
            t0 = time.time()
            tele = dict(alpha=float(a1 / self.l1), a1=float(a1), a2=float(a2), newton=0, polish=0, ls_fail=0,
                        bad_dir=0, max_S=0, q_sec=0.0, chol_sec=0.0, cpu_chol=0, ws_sizes=[], fallback=0,
                        fb_rounds=0, proj_ok=0)
            b, gp = self._point(beta, a1, a2, tele, gap_tol, max_newton, ws_add)
            if gp > gap_tol:
                tele["fallback"] = 1
                b, gp = self._rounds(b, a1, a2, tele, gap_tol)
            tele.update(nnz=int((b != 0).sum()), gap=float(gp), sec=time.time() - t0,
                        rounds=len(tele["ws_sizes"]) + tele["fb_rounds"])
            tele["passes"] = 0
            self.tele.append(tele)
            if verbose:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tele.items()}, flush=True)
            beta = b.copy()
            out.append(b)
        return out


# ================================================================================================ GPU
_GPU_CLS = [None]


def vram_budget_bytes():
    """Bytes free for one EN system: min(lease VRAM x 0.85 - allocated, free device memory + cached blocks)."""
    import torch
    alloc = torch.cuda.memory_allocated()
    cached = torch.cuda.memory_reserved() - alloc
    free_dev = torch.cuda.mem_get_info()[0]
    lim = float(os.environ.get("R35_EN7_VRAM_GB", os.environ.get("LEASE_VRAM_GB", "4"))) * 0.85 * 2 ** 30
    return max(0.0, min(lim - alloc, free_dev + cached))


def gpu_class():
    """ENFastDSSN with the r34d GPU Gram (MRO: ENFastDSSNGPU -> ENFastDSSN -> r34d ENFastGPU -> ENFast)."""
    if _GPU_CLS[0] is not None:
        return _GPU_CLS[0]
    import torch
    import r34d_rules_gpu as Gm

    class ENFastDSSNGPU(ENFastDSSN, Gm.ENFastGPU):
        def _Hg(self, S, a2, block=2048):
            """(Q_SS + a2 I) in fp64 on the GPU, built in row blocks (no k x p temporary)."""
            Si = torch.as_tensor(np.asarray(S, np.int64), device=Gm.DEV)
            k = len(S)
            H = torch.empty((k, k), dtype=torch.float64, device=Gm.DEV)
            for r0 in range(0, k, block):
                H[r0:r0 + block] = self.Cg.index_select(0, Si[r0:r0 + block]).index_select(1, Si).double()
            m = self.mu_g[Si]
            H.addr_(m, m, alpha=-float(self.n))
            H /= self.n
            H.diagonal().add_(a2)
            return H

        def _Hcpu(self, S, a2, block=2048):
            """The same matrix on the host (Fortran order, for an in-place LAPACK factor)."""
            Si = torch.as_tensor(np.asarray(S, np.int64), device=Gm.DEV)
            k = len(S)
            H = np.empty((k, k), order="F")
            for r0 in range(0, k, block):
                H[r0:r0 + block] = self.Cg.index_select(0, Si[r0:r0 + block]).index_select(1, Si).cpu().numpy()
            m = self.mu[S]
            H -= self.n * np.outer(m, m)
            H /= self.n
            H[np.diag_indices(k)] += a2
            return H

        def _solve_S(self, S, rhs, a2, tele):
            k = len(S)
            t0 = time.time()
            if 16.0 * k * k + 4.0 * 2048 * self.p + 1e6 <= vram_budget_bytes():
                H = self._Hg(S, a2)
                b = torch.as_tensor(rhs, device=Gm.DEV).unsqueeze(1)
                Gm._sync()
                tele["q_sec"] += time.time() - t0
                t0 = time.time()
                L, info = torch.linalg.cholesky_ex(H)
                del H
                if int(info) == 0:
                    x = torch.cholesky_solve(b, L)
                    del L
                    Gm._sync()
                    tele["chol_sec"] += time.time() - t0
                    return x.squeeze(1).cpu().numpy()
                del L                                                  # GPU factor failed: LAPACK on the host
                tele["gpu_chol_fail"] = tele.get("gpu_chol_fail", 0) + 1
                t0 = time.time()
            tele["cpu_chol"] += 1                                      # VRAM guard: fp64 LAPACK on the host
            H = self._Hcpu(S, a2)
            tele["q_sec"] += time.time() - t0
            t0 = time.time()
            cf = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=False)
            x = sla.cho_solve(cf, rhs, check_finite=False)
            del cf, H
            tele["chol_sec"] += time.time() - t0
            return x

    _GPU_CLS[0] = ENFastDSSNGPU
    return ENFastDSSNGPU
