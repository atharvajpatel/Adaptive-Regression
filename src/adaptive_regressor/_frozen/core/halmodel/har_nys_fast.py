"""Faster NysHAR.nested_fit (round 12, stream S2). Same API, same model, same selection rule.

NysHARFast subclasses halmodel.har_nys.NysHAR. With every option off (the defaults of NysHARFast(fast=False)) the
fit runs the same operations in the same order as NysHAR.nested_fit and adds per-phase timers (timing_detail_).
Options (each one is exact algebra; each one changes only rounding; tests: halmodel/tests/test_har_nys_fast.py):

  select   = "eigh"   : baseline. One eigh of each train-set Gram G_T = Q e Q^T; B(lam) = Q (e + lam)^-1 Q^T b_T.
             "tridiag": Householder tridiagonal reduction G_T = H T H^T (cusolver sytrd on the GPU), then
                        B(lam) = H (T + lam I)^-1 H^T b_T with one tridiagonal solve per lam on the CPU (O(p)).
                        No eigenvectors: about the cost of eigvalsh, not eigh. T + lam I is solved by LU with
                        partial pivoting (dgtsv). Note: eigh clamps rounding-negative eigenvalues to 0; tridiag
                        does not. The two differ only where lam is near the rounding floor of G_T.
  eigh_cpu_max = P    : train sets with p <= P go to the CPU (MKL, leased threads) instead of the GPU (small p:
                        the GPU fp64 eigh is latency bound; see report/round12_S2.md). 0 = never.
  dual     = True     : when a train set has n_T < p rows (exact small-n case), the CV curve comes from the
                        n_T x n_T row Gram Z_T Z_T^T (eigh; the nonzero spectrum of G_T is the same) instead of
                        the p x p Gram. Kernel-ridge identity (Z^T Z + lam I)^-1 Z^T = Z^T (Z Z^T + lam I)^-1.
                        Needs the design rows Z of the gamma (kept on the GPU: n x p float64).
  skip_dup_topeig     : no change (kept for symmetry); the lambda grid uses the same _top_eig.

Coefficients (the solve of the chosen lam), the OOF / test predictions and the diagnostics are the baseline code.
Approximate options are NOT implemented here (report only): fp32 eigh, fewer gammas, GCV / LOO.
"""
from __future__ import annotations

import ctypes
import glob
import os
import time

import numpy as np
import torch

from .har_nys import NysHAR, _fsum, _onehot, _top_eig

# ---------------------------------------------------------------------------------------------- cusolver (ctypes)
_CUS = {}


def _cusolver():
    """cusolverDn handle bound to torch's current stream (the DLL that ships with torch)."""
    if "lib" not in _CUS:
        libdir = os.path.join(os.path.dirname(torch.__file__), "lib")
        cand = sorted(glob.glob(os.path.join(libdir, "cusolver64_*.dll"))) or sorted(
            glob.glob(os.path.join(libdir, "libcusolver.so*")))
        cand = [c for c in cand if "Mg" not in os.path.basename(c)]
        lib = ctypes.CDLL(cand[0])
        h = ctypes.c_void_p()
        st = lib.cusolverDnCreate(ctypes.byref(h))
        if st != 0:
            raise RuntimeError(f"cusolverDnCreate status {st}")
        _CUS.update(lib=lib, h=h, stream=None)
    s = torch.cuda.current_stream().cuda_stream
    if _CUS["stream"] != s:
        _CUS["lib"].cusolverDnSetStream(_CUS["h"], ctypes.c_void_p(s))
        _CUS["stream"] = s
    return _CUS["lib"], _CUS["h"]


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def gpu_sytrd(A):
    """In-place Householder tridiagonalization of the symmetric float64 CUDA matrix A (lower storage).
    Returns (A_factored, d, e, tau): A = H T H^T, T = tridiag(e, d, e)."""
    lib, h = _cusolver()
    n = A.shape[0]
    dev = A.device
    d = torch.empty(n, dtype=torch.float64, device=dev)
    e = torch.empty(max(n - 1, 1), dtype=torch.float64, device=dev)
    tau = torch.empty(max(n - 1, 1), dtype=torch.float64, device=dev)
    lw = ctypes.c_int()
    st = lib.cusolverDnDsytrd_bufferSize(h, 0, n, _ptr(A), n, _ptr(d), _ptr(e), _ptr(tau), ctypes.byref(lw))
    if st != 0:
        raise RuntimeError(f"sytrd_bufferSize status {st}")
    work = torch.empty(max(lw.value, 1), dtype=torch.float64, device=dev)
    info = torch.zeros(1, dtype=torch.int32, device=dev)
    st = lib.cusolverDnDsytrd(h, 0, n, _ptr(A), n, _ptr(d), _ptr(e), _ptr(tau), _ptr(work), lw.value, _ptr(info))
    if st != 0:
        raise RuntimeError(f"sytrd status {st}")
    return A, d, e[: n - 1], tau


def gpu_ormtr(Af, tau, C, trans):
    """C <- op(H) C in place, H from gpu_sytrd (lower). C is a (m, n) row-major CUDA tensor = column-major (n, m):
    the operator acts on the length-n columns of the column-major view, i.e. on each row of C."""
    lib, h = _cusolver()
    n = Af.shape[0]
    m = C.shape[0]
    op = 1 if trans else 0
    lw = ctypes.c_int()
    st = lib.cusolverDnDormtr_bufferSize(h, 0, 0, op, n, m, _ptr(Af), n, _ptr(tau), _ptr(C), n, ctypes.byref(lw))
    if st != 0:
        raise RuntimeError(f"ormtr_bufferSize status {st}")
    work = torch.empty(max(lw.value, 1), dtype=torch.float64, device=Af.device)
    info = torch.zeros(1, dtype=torch.int32, device=Af.device)
    st = lib.cusolverDnDormtr(h, 0, 0, op, n, m, _ptr(Af), n, _ptr(tau), _ptr(C), n, _ptr(work), lw.value,
                              _ptr(info))
    if st != 0:
        raise RuntimeError(f"ormtr status {st}")
    return C


def tridiag_solves(d, e, c, lams):
    """Y[l] = (T + lams[l] I)^-1 c for the symmetric tridiagonal T = tridiag(e, d, e). c: (p, K) numpy.
    LAPACK dgtsv (LU, partial pivoting). Returns (nl, p, K)."""
    from scipy.linalg.lapack import dgtsv
    nl = len(lams)
    out = np.empty((nl,) + c.shape)
    if len(d) == 1:
        return np.stack([c / (d[0] + lam) for lam in lams])
    for i, lam in enumerate(lams):
        _, _, _, x, info = dgtsv(e, d + lam, e, c)
        if info != 0:
            raise RuntimeError(f"dgtsv info {info}")
        out[i] = x
    return out


def cpu_beta_path_tridiag(G, b, lams):
    """CPU version of the tridiagonal path. G (p, p), b (p, K) numpy float64. Returns (nl, p, K).
    LAPACK dsytrd (lower) + dormqr on the trailing reflectors (Q = H(1)..H(p-1) acts on rows 1..p-1)."""
    from scipy.linalg.lapack import dormqr, dsytrd
    p = G.shape[0]
    a, dd, ee, tau, info = dsytrd(np.asfortranarray(G), lower=1, lwork=max(1, 64 * p))
    if info != 0:
        raise RuntimeError(f"dsytrd info {info}")
    R = a[1:, :-1]
    c = np.array(b, dtype=np.float64, order="F")
    if p > 1:
        c1, _, info = dormqr(b"L", b"T", R, tau, np.asfortranarray(c[1:]), max(1, 64 * c.shape[1]))
        c[1:] = c1
    Y = tridiag_solves(dd, ee, c, lams)                              # (nl, p, K)
    nl, _, K = Y.shape
    W = np.asfortranarray(Y.transpose(1, 0, 2).reshape(p, nl * K))   # (p, nl K)
    if p > 1:
        w1, _, info = dormqr(b"L", b"N", R, tau, np.asfortranarray(W[1:]), max(1, 64 * nl * K))
        W[1:] = w1
    return W.reshape(p, nl, K).transpose(1, 0, 2)


def _tiles(p, k):
    e = np.linspace(0, p, k + 1).round().astype(int)
    return [(int(e[i]), int(e[i + 1])) for i in range(k) if e[i + 1] > e[i]]


def _syrk_upper(G, Z, k):
    """G[upper block triangle] += (Z^T Z)[upper block triangle]: k (k + 1) / 2 of k^2 tile GEMMs."""
    tl = _tiles(G.shape[0], k)
    for i, (a0, a1) in enumerate(tl):
        Za = Z[:, a0:a1].T
        for (b0, b1) in tl[i:]:
            G[a0:a1, b0:b1] += Za @ Z[:, b0:b1]


def _symmetrize(G, k):
    """Copy the upper tiles to the lower tiles (exact)."""
    tl = _tiles(G.shape[0], k)
    for i, (a0, a1) in enumerate(tl):
        for (b0, b1) in tl[i + 1:]:
            G[b0:b1, a0:a1] = G[a0:a1, b0:b1].T


# ---------------------------------------------------------------------------------------------- timers
class _Clock:
    def __init__(self, sync):
        self.sync, self.t = sync, {}

    def __call__(self, key):
        clk = self

        class _C:
            def __enter__(s):
                if clk.sync:
                    torch.cuda.synchronize()
                s.t0 = time.perf_counter()

            def __exit__(s, *a):
                if clk.sync:
                    torch.cuda.synchronize()
                clk.t[key] = clk.t.get(key, 0.0) + time.perf_counter() - s.t0
        return _C()


# ---------------------------------------------------------------------------------------------- the model
class NysHARFast(NysHAR):
    def __init__(self, select="eigh", eigh_cpu_max=0, dual=False, sync_timers=True, fast=None, dual_ratio=0.9,
                 cpu_worker=False, lazy_diag=False, gram_tiles=1, fold_T=False, **kw):
        super().__init__(**kw)
        self.fold_T = bool(fold_T)
        self.gram_tiles = int(gram_tiles)
        self.dual_max_n = 9000                 # the row Gram is n x n float64 (<= 0.65 GB)
        self.cpu_worker, self.lazy_diag = bool(cpu_worker), bool(lazy_diag)
        if fast is True:                       # the measured-safe default set (report/round12_S2.md)
            select, eigh_cpu_max, dual = "tridiag", 0, True
            self.cpu_worker = self.lazy_diag = True
            self.fold_T = True
        if select not in ("eigh", "tridiag"):
            raise ValueError("select must be 'eigh' or 'tridiag'")
        self.select, self.eigh_cpu_max, self.dual = select, int(eigh_cpu_max), bool(dual)
        self.dual_ratio = float(dual_ratio)
        self.sync_timers = bool(sync_timers)

    # -------------------------------------------------------------------- one train set: CV curves
    def _curves(self, S, train, evs, lt, lams, Zrow, rows_of, ck, on_cpu=False):
        """{i: err_i(lam) for i in evs} for train = list of fold indices. Same values as NysHAR's curves().
        on_cpu: the factorization runs on the CPU (worker thread); the eval stays on the GPU."""
        p = S["G"].shape[1]
        nT = sum(rows_of[i].numel() for i in train) if rows_of is not None else None
        if self.dual and Zrow is not None and nT < self.dual_ratio * p:
            with ck("sel_dual_cpu" if on_cpu else "sel_dual"):
                return self._curves_dual(S, train, evs, lt, Zrow, rows_of, on_cpu)
        Gtr = _fsum(S["G"], train)
        btr = _fsum(S["b"], train)
        if on_cpu:
            with ck("sel_cpu"):
                Gc, bc = Gtr.cpu().numpy(), btr.cpu().numpy()
                del Gtr
                if self.select == "tridiag":
                    Bl = torch.as_tensor(np.ascontiguousarray(cpu_beta_path_tridiag(Gc, bc, lams)), device=lt.device)
                else:
                    e, Q = torch.linalg.eigh(torch.as_tensor(Gc))
                    e = torch.clamp(e, min=0.0)
                    c = Q.T @ torch.as_tensor(bc)
                    Cl = c[None, :, :] / (e[None, :, None] + lt.cpu()[:, None, None])
                    Bl = torch.einsum("pq,lqk->lpk", Q, Cl).to(lt.device)
        elif self.select == "tridiag":
            with ck("sel_tridiag"):
                Bl = self._beta_path_tridiag(Gtr, btr, lams)
        else:
            with ck("sel_eigh"):
                if p <= self.eigh_cpu_max:
                    e, Q = torch.linalg.eigh(Gtr.cpu())
                    e, Q = e.to(Gtr.device), Q.to(Gtr.device)
                else:
                    e, Q = torch.linalg.eigh(Gtr)
            del Gtr
            with ck("sel_path"):
                e = torch.clamp(e, min=0.0)
                c = Q.T @ btr
                Cl = c[None, :, :] / (e[None, :, None] + lt[:, None, None])
                Bl = torch.einsum("pq,lqk->lpk", Q, Cl)
                del Q, Cl
        with ck("sel_eval"):
            out = {}
            for i in evs:
                GB = torch.einsum("pq,lqk->lpk", S["G"][i], Bl)
                quad = (Bl * GB).sum((1, 2))
                lin = torch.einsum("lpk,pk->l", Bl, S["b"][i])
                out[i] = S["yy"][i] - 2.0 * lin + quad
            del Bl
        return out

    def _diag(self, Gtr, btr, beta, lam, qk, yysum, lam0, lam1, n):
        """Diagnostics of the final model (the same code as NysHAR)."""
        ev = torch.clamp(torch.linalg.eigvalsh(Gtr), min=0.0)
        evk = torch.clamp(torch.linalg.eigvalsh(Gtr[:qk, :qk]), min=0.0)
        rss = float(yysum - 2.0 * (beta * btr).sum() + (beta * (Gtr @ beta)).sum())
        if self.keep_spectrum:
            self.spec_ = evk.cpu().numpy()[::-1].copy()
        return dict(tr_H=float((ev / (ev + lam)).sum()), deff_kernel=float((evk / (evk + lam)).sum()),
                    train_mse=rss / n, rank=int(qk), lam_grid=[float(lam0), float(lam1)],
                    top_eig_kernel=float(evk[-1]))

    def _fold_beta(self, mp, beta):
        """Z beta = K (T beta_k) + sqrt(a_lin) Lc beta_lin + c0 beta_c. Returns (T beta_k, lin weights, const)."""
        T, a_lin, c0 = mp
        q = T.shape[1]
        wk = T @ beta[:q]
        if self.linear:
            wl = np.sqrt(a_lin) * beta[q:-1]
        else:
            wl = None
        return wk, wl, c0 * beta[-1:]

    def _pred_folded(self, Kb, Lcb, W):
        wk, wl, wc = W
        out = Kb @ wk + wc                                     # wc: (1, K)
        if wl is not None:
            out = out + Lcb @ wl
        return out

    def decision_function_u(self, Ut):
        if not self.fold_T:
            return super().decision_function_u(Ut)
        dev = self.beta_.device
        kf = self._weighted_cross(self.L_, self.w_, [self.gamma_])
        W = self._fold_beta(self.map_, self.beta_)
        out = []
        for a0 in range(0, Ut.shape[0], self.block):
            a1 = min(Ut.shape[0], a0 + self.block)
            Lcb = torch.as_tensor(Ut[a0:a1] - self.mu_, device=dev)
            out.append(self._pred_folded(kf(Ut[a0:a1])[0], Lcb, W).cpu().numpy())
        return np.concatenate(out, 0)

    def _run_jobs(self, jobs, S, lt, lams, Zrow, rows_of, ck):
        """Curves of every train set. cpu_worker=True: one CPU thread takes jobs from the same queue as the GPU
        (main thread), last jobs first. The result of each job does not depend on who ran it beyond rounding."""
        p = S["G"].shape[1]
        if not self.cpu_worker or p <= self.eigh_cpu_max:
            on_cpu = p <= self.eigh_cpu_max
            return {k: self._curves(S, tr, ev, lt, lams, Zrow, rows_of, ck, on_cpu=on_cpu) for k, tr, ev in jobs}
        import threading
        lock = threading.Lock()
        lo, hi = [0], [len(jobs)]
        res, err = {}, []
        ckw = _Clock(False)

        def take(front):
            with lock:
                if lo[0] >= hi[0]:
                    return None
                if front:
                    lo[0] += 1
                    return jobs[lo[0] - 1]
                hi[0] -= 1
                return jobs[hi[0]]

        def worker():
            try:
                while True:
                    jb = take(False)
                    if jb is None:
                        return
                    res[jb[0]] = self._curves(S, jb[1], jb[2], lt, lams, Zrow, rows_of, ckw, on_cpu=True)
                    self.cpu_jobs_ = getattr(self, "cpu_jobs_", 0) + 1
            except Exception as e:                                       # noqa: BLE001
                err.append(e)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        ck0 = _Clock(False)
        while True:
            jb = take(True)
            if jb is None:
                break
            res[jb[0]] = self._curves(S, jb[1], jb[2], lt, lams, Zrow, rows_of, ck0)
        th.join()
        for k, v in list(ckw.t.items()) + list(ck0.t.items()):
            ck.t["w_" + k] = ck.t.get("w_" + k, 0.0) + v
        if err:
            raise err[0]
        return res

    def _beta_path_tridiag(self, Gtr, btr, lams):
        """B[l] = (G + lam_l I)^-1 b for every lam (nl, p, K), by H T H^T (GPU) + tridiagonal solves (CPU)."""
        A = Gtr.contiguous()                                     # factored in place
        Af, d, e, tau = gpu_sytrd(A)
        C = btr.T.contiguous()                                   # (K, p) row-major = column-major (p, K)
        gpu_ormtr(Af, tau, C, trans=True)                        # H^T b
        Y = tridiag_solves(d.cpu().numpy(), e.cpu().numpy(), C.T.cpu().numpy(), lams)   # (nl, p, K)
        nl, p, K = Y.shape
        Ct = torch.as_tensor(np.ascontiguousarray(Y.transpose(0, 2, 1).reshape(nl * K, p)), device=Gtr.device)
        gpu_ormtr(Af, tau, Ct, trans=False)                      # H y
        return Ct.reshape(nl, K, p).transpose(1, 2)              # (nl, p, K)

    def _curves_dual(self, S, train, evs, lt, Zrow, rows_of, on_cpu=False):
        """Row-space path. R = Z Z^T (n x n, once per gamma). R_TT = U s U^T;
        pred_E(lam) = R_ET U (s + lam)^-1 U^T Y_T. on_cpu: the eigh runs on the CPU (MKL)."""
        Yrow, R = Zrow["Y"], Zrow["R"]
        it = torch.cat([rows_of[i] for i in train])
        Kt = R[it][:, it]
        if on_cpu:
            s, U = torch.linalg.eigh(Kt.cpu())
            s, U = s.to(R.device), U.to(R.device)
        else:
            s, U = torch.linalg.eigh(Kt)
        del Kt
        s = torch.clamp(s, min=0.0)
        c = U.T @ Yrow[it]                                       # (nT, K)
        Cl = c[None, :, :] / (s[None, :, None] + lt[:, None, None])   # (nl, nT, K)
        out = {}
        for i in evs:
            ie = rows_of[i]
            P = R[ie][:, it] @ U                                 # (nE, nT)
            pred = torch.einsum("et,ltk->lek", P, Cl)            # (nl, nE, K)
            r = Yrow[ie][None] - pred
            out[i] = (r * r).sum((1, 2))
        return out

    # -------------------------------------------------------------------- the nested fit (baseline structure)
    def nested_fit(self, X, y, foldid, X_test=None, task="regression", classes=None):
        t0 = time.perf_counter()
        dev = torch.device("cuda")
        ck = _Clock(self.sync_timers)
        tm = {}
        with ck("prep"):
            U = self._prep(X.reset_index(drop=True))
            n, d = U.shape
            if task == "regression":
                Y = np.asarray(y, float)[:, None]
            else:
                self.classes_ = np.array(sorted(np.unique(y))) if classes is None else np.asarray(classes)
                Y = _onehot(y, self.classes_)
                if task == "binary":
                    Y = Y[:, 1:2]
        Kout = Y.shape[1]
        folds = np.unique(foldid)
        F = len(folds)
        t = time.perf_counter()
        with ck("select_landmarks"):
            L, w, exact = self._landmarks(U)
        tm["select_landmarks"] = time.perf_counter() - t
        self.L_, self.w_, self.exact_ = L, w, exact
        with ck("prep"):
            Ut = self._u(self.prep_.transform(X_test.reset_index(drop=True))) if X_test is not None else None
        gams = self._gamma_grid(U, L)
        self.grid_ = list(gams)
        p_est = len(L) + (d if self.linear else 0) + 1
        gg = self.gamma_group or max(1, int(self.gram_gb * 2 ** 30 // (F * p_est * p_est * 8)))
        gg = max(1, min(gg, 16))
        groups = [gams[i:i + gg] for i in range(0, len(gams), gg)]
        mu = U.mean(0)
        Lc = U - mu
        best_out, coef, cache = {}, {}, {}
        self.cv_by_gamma_ = {}
        diag_all = {}
        lazy = None
        # dual path: rows of each fold (indices) and the targets on the GPU
        want_dual = self.dual and (n * 0.6 < self.dual_ratio * p_est) and n <= self.dual_max_n
        rows_of = [torch.as_tensor(np.flatnonzero(foldid == v), device=dev) for v in folds] if want_dual else None
        Yg = torch.as_tensor(Y, device=dev) if want_dual else None
        from tqdm.auto import tqdm
        for grp in tqdm(groups, desc="gamma groups", disable=not self.progress):
            t = time.perf_counter()
            with ck("kmap"):
                kf = self._weighted_cross(L, w, grp)
                KLL = kf(L)
                maps = []
                for gi, g in enumerate(grp):
                    e, Q = torch.linalg.eigh(KLL[gi])
                    keep = e > 1e-10 * e.max()
                    T = Q[:, keep] / torch.sqrt(e[keep])[None, :]
                    kd = float(torch.diagonal(KLL[gi]).mean())
                    a_lin = 1e3 * kd / max(float(np.mean(np.sum(Lc ** 2, 1))), 1e-12) if self.linear else 0.0
                    maps.append((T, a_lin, np.sqrt(1e6 * kd)))
                del KLL
            tm["landmarks"] = tm.get("landmarks", 0.0) + time.perf_counter() - t
            t = time.perf_counter()
            Gs = [None] * len(grp)
            Zs = [None] * len(grp)
            for a0 in range(0, n, self.block):
                a1 = min(n, a0 + self.block)
                with ck("gram_kernel"):
                    Kb = kf(U[a0:a1])
                fb = torch.as_tensor(foldid[a0:a1], device=dev)
                Yb = torch.as_tensor(Y[a0:a1], device=dev)
                for gi in range(len(grp)):
                    with ck("gram_design"):
                        Zb = self._design(Kb[gi], maps[gi], Lc[a0:a1], dev)
                    if Gs[gi] is None:
                        p = Zb.shape[1]
                        Gs[gi] = dict(G=torch.zeros((F, p, p), dtype=torch.float64, device=dev),
                                      b=torch.zeros((F, p, Kout), dtype=torch.float64, device=dev),
                                      yy=torch.zeros(F, dtype=torch.float64, device=dev))
                        if want_dual:
                            Zs[gi] = torch.empty((n, p), dtype=torch.float64, device=dev)
                    if want_dual:
                        Zs[gi][a0:a1] = Zb
                    with ck("gram_accum"):
                        for vi, v in enumerate(folds):
                            m = fb == int(v)
                            if not bool(m.any()):
                                continue
                            Zv, Yv = Zb[m], Yb[m]
                            if self.gram_tiles > 1:
                                _syrk_upper(Gs[gi]["G"][vi], Zv, self.gram_tiles)
                            else:
                                Gs[gi]["G"][vi] += Zv.T @ Zv
                            Gs[gi]["b"][vi] += Zv.T @ Yv
                            Gs[gi]["yy"][vi] += (Yv * Yv).sum()
                del Kb
            if self.gram_tiles > 1:
                with ck("gram_accum"):
                    for gi in range(len(grp)):
                        for vi in range(F):
                            _symmetrize(Gs[gi]["G"][vi], self.gram_tiles)
            tm["gram"] = tm.get("gram", 0.0) + time.perf_counter() - t
            t = time.perf_counter()
            for gi, g in enumerate(grp):
                S = Gs[gi]
                Zrow = None
                if want_dual:
                    with ck("sel_rowgram"):
                        Zrow = dict(R=Zs[gi] @ Zs[gi].T, Y=Yg)
                    Zs[gi] = None
                qk = maps[gi][0].shape[1]
                q = qk if self.lam_ref == "kernel" else S["G"].shape[1]
                with ck("sel_topeig"):
                    lam_ref = _top_eig(S["G"], q)
                lams = lam_ref * np.logspace(np.log10(self.lam_lo), np.log10(self.lam_hi), self.n_lambda)
                lt = torch.as_tensor(lams, device=dev)
                allf = list(range(F))
                nl = len(lams)

                jobs = [(("o", v), [i for i in allf if i != v], [v]) for v in allf]
                if self.nested:
                    jobs += [(("p", u, v), [i for i in allf if i not in (u, v)], [u, v])
                             for u in allf for v in allf if v > u]
                with ck("sel_curves"):
                    res = self._run_jobs(jobs, S, lt, lams, Zrow, rows_of, ck)
                tot = torch.zeros(nl, dtype=torch.float64, device=dev)
                for v in allf:
                    tot += res[("o", v)][v]
                j = int(torch.argmin(tot))
                sc = float(tot[j]) / n
                self.cv_by_gamma_[g] = (sc, float(lams[j]), j in (0, nl - 1), qk)
                upd = []
                if "all" not in best_out or sc < best_out["all"][0]:
                    best_out["all"] = (sc, g, float(lams[j]), j in (0, nl - 1))
                    upd.append("all")
                    if not self.nested:
                        for v in allf:
                            best_out[v] = (sc, g, float(lams[j]), j in (0, nl - 1))
                            upd.append(v)
                if self.nested:
                    nest = {v: torch.zeros(nl, dtype=torch.float64, device=dev) for v in allf}
                    for u in allf:
                        for v in allf:
                            if v <= u:
                                continue
                            cv = res[("p", u, v)]
                            nest[v] += cv[u]
                            nest[u] += cv[v]
                    for v in allf:
                        jv = int(torch.argmin(nest[v]))
                        scv = float(nest[v][jv])
                        if v not in best_out or scv < best_out[v][0]:
                            best_out[v] = (scv, g, float(lams[jv]), jv in (0, nl - 1))
                            upd.append(v)
                    del nest
                with ck("sel_coef"):
                    for k in upd:
                        lam = best_out[k][2]
                        tr = allf if k == "all" else [i for i in allf if i != k]
                        Gtr = _fsum(S["G"], tr)
                        btr = _fsum(S["b"], tr)
                        beta = torch.linalg.solve(Gtr + lam * torch.eye(Gtr.shape[0], dtype=Gtr.dtype, device=dev),
                                                  btr)
                        coef[k] = (g, beta)
                        if k == "all":
                            if self.lazy_diag:                # same inputs, computed once at the end
                                lazy = (Gtr, btr, beta, lam, qk, S["yy"].sum(), float(lams[0]), float(lams[-1]))
                            else:
                                diag_all = self._diag(Gtr, btr, beta, lam, qk, S["yy"].sum(), lams[0], lams[-1], n)
                if upd:
                    cache[g] = maps[gi]
                del tot
            Gs = None
            Zs = None
            S = Zrow = None                          # free this group's blocks before the next group
            live = {coef[k][0] for k in coef}
            for g in list(cache):
                if g not in live:
                    del cache[g]
            torch.cuda.empty_cache()
            tm["select"] = tm.get("select", 0.0) + time.perf_counter() - t
        if lazy is not None:
            with ck("sel_diag"):
                diag_all = self._diag(*lazy, n)
            lazy = None
        t = time.perf_counter()
        with ck("predict"):
            need = {}
            for v in range(F):
                g, beta = coef[v]
                need.setdefault(g, []).append((v, beta))
            _, gstar, lstar, edge = best_out["all"]
            self.beta_ = coef["all"][1]
            self.gamma_, self.lambda_, self.lam_at_edge_ = gstar, lstar, edge
            self.map_ = cache[gstar]
            self.mu_ = mu
            oof = np.zeros((n, Kout))
            self.train_pred_ = np.zeros((n, Kout))
            if gstar not in need:
                need[gstar] = []
            for g, lst in need.items():
                kf = self._weighted_cross(L, w, [g])
                if self.fold_T:                                   # K (T beta): GEMV instead of the design GEMM
                    W = {v: self._fold_beta(cache[g], beta) for v, beta in lst}
                    if g == gstar:
                        W["all"] = self._fold_beta(cache[g], self.beta_)
                for a0 in range(0, n, self.block):
                    a1 = min(n, a0 + self.block)
                    fb = foldid[a0:a1]
                    if self.fold_T:
                        Kb = kf(U[a0:a1])[0]
                        Lcb = torch.as_tensor(Lc[a0:a1], device=dev)
                        for v, beta in lst:
                            m = np.flatnonzero(fb == folds[v])
                            if m.size:
                                mi = torch.as_tensor(m, device=dev)
                                oof[a0 + m] = self._pred_folded(Kb[mi], Lcb[mi], W[v]).cpu().numpy()
                        if g == gstar:
                            self.train_pred_[a0:a1] = self._pred_folded(Kb, Lcb, W["all"]).cpu().numpy()
                        del Kb
                        continue
                    Zb = self._design(kf(U[a0:a1])[0], cache[g], Lc[a0:a1], dev)
                    for v, beta in lst:
                        m = np.flatnonzero(fb == folds[v])
                        if m.size:
                            oof[a0 + m] = (Zb[torch.as_tensor(m, device=dev)] @ beta).cpu().numpy()
                    if g == gstar:
                        self.train_pred_[a0:a1] = (Zb @ self.beta_).cpu().numpy()
            test = self.decision_function_u(Ut) if Ut is not None else None
        tm["predict"] = time.perf_counter() - t
        self.timing_ = {k: round(v, 2) for k, v in tm.items()}
        self.timing_detail_ = {k: round(v, 3) for k, v in ck.t.items()}
        self.seconds_ = time.perf_counter() - t0
        self.cv_mse_ = best_out["all"][0]
        self.choices_ = {str(k): (v[1], v[2]) for k, v in best_out.items()}
        self.fold_lam_edges_ = int(sum(bool(best_out[v][3]) for v in range(F)))
        self.diag_ = diag_all
        self.n_features_, self.n_landmarks_, self.p_ = d, len(L), int(self.beta_.shape[0])
        return oof, test
