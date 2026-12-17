r"""R34d rules: GPU variants of the fast rule-member solvers (torch, CUDA). New file; no existing file changes.

Run under a GPU lease only (lease.ps1 run -VramGB <= 5). The objectives are the same as in r34b_solvers.py.

ENFastGPU (subclass of r34d_solvers_fast.ENFast):
  The full count Gram C = Z^T Z is built once on the GPU (float32 matmul of 0/1 row blocks, TF32 off).
  The counts are integers < 2^24, so float32 holds them exactly. The Newton / PDAS solves
  (Q_SS + a2 I) x = rhs run on the GPU: float64 Cholesky (mode "f64"), or float32 Cholesky plus float64
  iterative refinement (mode "f32r"). CD passes, gradients and the gap stay on the CPU (numba).

RidgeGPU (the same objective as r34b RidgePath and r34d RidgeDual):
  K = S S^T on the GPU, S = one-hot (row, tree-leaf slot) matrix, float32 (exact counts). Kc = centred K.
  mode "hybrid": float64 Jacobi CG for the large lam (matvec from K in row blocks), then one float64 Cholesky
    per small lam (the work matrix is freed after each solve).
  mode "eigh64": one float64 eigh -> all lam (needs ~4.5 GB extra VRAM at n = 12.2k).
  mode "chol64": one float64 Cholesky per lam.
  mode "eigh32r": one float32 eigh, then float64 PCG per lam with the float32 eigen-solver as preconditioner.
  mode "chol32r": per lam one float32 Cholesky on the GPU as preconditioner, float64 PCG with the exact sparse
    matvec (CPU). VRAM 2 n^2 float32 only; the default for n > ~11k (eigh32r needs ~4.2 GB at n = 12.2k).
  The primal g = Zc^T a (CPU sparse) gives the predictions (r34b predict_lin).

Usage (inside a lease, LEASE_* set):
  python runs/r34d_rules_gpu.py en    --tag <tag> [--mode f64|f32r]
  python runs/r34d_rules_gpu.py ridge --tag <tag> [--modes eigh64,chol64,eigh32r]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r34d_speed_bench as B  # noqa: E402  (sets the thread variables from the lease first)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import r34b_solvers as V  # noqa: E402
import r34d_solvers_fast as F  # noqa: E402

DEV = "cuda"


def setup():
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception as exc:  # noqa: BLE001
        print("lease_guard not used:", exc, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False          # TF32 would round the fp32 refinement products
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "no CUDA device (a GPU lease is needed)"


def _sync():
    torch.cuda.synchronize()


# ================================================================================================ Gram on the GPU
def gram_gpu(Zcsr, block=2048):
    """C = Z^T Z for a binary CSR Z, float32 on the GPU (exact integer counts)."""
    n, p = Zcsr.shape
    C = torch.zeros((p, p), dtype=torch.float32, device=DEV)
    for i0 in range(0, n, block):
        Zb = Zcsr[i0:i0 + block]
        D = torch.zeros((Zb.shape[0], p), dtype=torch.float32, device=DEV)
        rows = torch.as_tensor(np.repeat(np.arange(Zb.shape[0]), np.diff(Zb.indptr)), device=DEV)
        cols = torch.as_tensor(Zb.indices.astype(np.int64), device=DEV)
        D[rows, cols] = torch.as_tensor(Zb.data, dtype=torch.float32, device=DEV)
        C.addmm_(D.T, D)
        del D
    return C


class ENFastGPU(F.ENFast):
    def __init__(self, Z, y, l1=0.5, mode="f64"):
        super().__init__(Z, y, l1=l1)
        t0 = time.time()
        self.Cg = gram_gpu(self.csr)
        _sync()
        self.gram_gpu_sec = time.time() - t0
        self.mu_g = torch.as_tensor(self.mu, device=DEV)
        self.mode = mode

    def Q(self, S):                                                    # used by the cov-CD option only
        return self._Qg(S).cpu().numpy()

    def _Qg(self, S):
        Si = torch.as_tensor(np.asarray(S, np.int64), device=DEV)
        H = self.Cg.index_select(0, Si).index_select(1, Si).double()
        m = self.mu_g[Si]
        H -= self.n * torch.outer(m, m)
        H /= self.n
        return H

    def _solve_S(self, S, rhs, a2, tele):
        t0 = time.time()
        H = self._Qg(S)
        H.diagonal().add_(a2)
        b = torch.as_tensor(rhs, device=DEV).unsqueeze(1)
        _sync()
        tele["q_sec"] += time.time() - t0
        t0 = time.time()
        if self.mode == "f64":
            L = torch.linalg.cholesky(H)
            x = torch.cholesky_solve(b, L)
        else:                                                          # f32 factor + f64 iterative refinement
            L = torch.linalg.cholesky(H.float())
            x = torch.cholesky_solve(b.float(), L).double()
            bn = float(b.norm())
            for _ in range(30):
                r = b - H @ x
                if float(r.norm()) <= 1e-13 * bn:
                    break
                x += torch.cholesky_solve(r.float(), L).double()
        _sync()
        tele["chol_sec"] += time.time() - t0
        return x.squeeze(1).cpu().numpy()


# ================================================================================================ ridge on the GPU
class RidgeGPU:
    """Lean VRAM: only the exact float32 count kernel K stays on the GPU. Float64 work matrices are built per
    solve and freed at once. Kc v (float64) is computed in row blocks from K."""

    def __init__(self, Za, ya, La, n_leaves, block=2048):
        self.op = V._Op(Za)
        self.n = len(ya)
        self.block = block
        self.ybar = float(np.mean(ya))
        self.yc = np.asarray(ya, float) - self.ybar
        t0 = time.time()
        T = La.shape[1]
        self.K = torch.zeros((self.n, self.n), dtype=torch.float32, device=DEV)
        for c0 in range(0, T, 250):                                    # one-hot slots, 250 trees at a time
            c1 = min(T, c0 + 250)
            idx = torch.as_tensor(((np.arange(c0, c1)[None, :] - c0) * n_leaves + La[:, c0:c1]).astype(np.int64),
                                  device=DEV)
            S = torch.zeros((self.n, (c1 - c0) * n_leaves), dtype=torch.float32, device=DEV)
            S.scatter_(1, idx, 1.0)
            self.K.addmm_(S, S.T)                                      # exact counts (fp32, TF32 off)
            del S, idx
        self.kbar = self.K.double().mean(0) if self.n <= 8000 else self._colmean()
        self.kk = float(self.kbar.mean())
        _sync()
        self.tele = dict(kernel_sec=time.time() - t0)
        self.yc_g = torch.as_tensor(self.yc, device=DEV)

    def _colmean(self):
        s = torch.zeros(self.n, dtype=torch.float64, device=DEV)
        for r0 in range(0, self.n, self.block):
            s += self.K[r0:r0 + self.block].double().sum(0)
        return s / self.n

    def _Kc64(self):
        M = self.K.double()
        M -= self.kbar[None, :]
        M -= self.kbar[:, None]
        M += self.kk
        return M

    def _mv(self, v):
        """Kc v in float64 (row blocks of K converted to float64)."""
        out = torch.empty_like(v)
        for r0 in range(0, self.n, self.block):
            out[r0:r0 + self.block] = self.K[r0:r0 + self.block].double() @ v
        sv = float(v.sum())
        return out - float(self.kbar @ v) - self.kbar * sv + self.kk * sv

    def _chol_solve(self, lr):
        M = self._Kc64()
        M.diagonal().add_(float(lr))
        L, info = torch.linalg.cholesky_ex(M)
        del M
        a = torch.cholesky_solve(self.yc_g.unsqueeze(1), L).squeeze(1)
        del L
        return a

    def _cg(self, lr, a, tol, maxit, pre=None):
        dK = None
        if pre is None:
            dK = torch.diagonal(self.K).double() - 2 * self.kbar + self.kk + lr
            pre = lambda r: r / dK                                    # noqa: E731
        bn = float(self.yc_g.norm())
        r = self.yc_g - (self._mv(a) + lr * a)
        z = pre(r)
        pd = z.clone()
        rz = float(r @ z)
        for it in range(maxit + 1):
            if float(r.norm()) <= tol * bn:
                return a, it, True
            if it == maxit:
                break
            Ap = self._mv(pd) + lr * pd
            al = rz / float(pd @ Ap)
            a = a + al * pd
            r = r - al * Ap
            z = pre(r)
            rz2 = float(r @ z)
            pd = z + (rz2 / rz) * pd
            rz = rz2
        return a, maxit, False

    def path_g(self, lams, mode="hybrid", tol=1e-10, cg_max=300):
        t0 = time.time()
        lams = [float(v) for v in lams]
        sol = {}
        its = []
        if mode == "eigh64":
            S, Qm = torch.linalg.eigh(self._Kc64())
            S = S.clamp(min=0)
            qy = Qm.T @ self.yc_g
            for lr in lams:
                sol[lr] = Qm @ (qy / (S + lr))
            del Qm
        elif mode == "chol64":
            for lr in lams:
                sol[lr] = self._chol_solve(lr)
        elif mode == "hybrid":
            a = torch.zeros_like(self.yc_g)
            direct = False
            for lr in sorted(lams, reverse=True):
                if not direct:
                    a2, it, ok = self._cg(lr, a, tol, cg_max)
                    its.append(it)
                    if ok:
                        a = a2
                        sol[lr] = a.clone()
                        continue
                    direct = True
                a = self._chol_solve(lr)
                sol[lr] = a.clone()
        elif mode == "chol32r":
            # per lam: float32 Cholesky of Kc + lam I on the GPU (preconditioner), float64 PCG with the exact
            # sparse matvec on the CPU. VRAM: 2 n^2 float32 (K is moved to the host first).
            Kh = self.K.cpu()
            self.K = None
            torch.cuda.empty_cache()
            kb = self.kbar.float()
            a = np.zeros(self.n)
            op = self.op
            for lr in sorted(lams, reverse=True):
                M = Kh.to(DEV)
                M -= kb[None, :]
                M -= kb[:, None]
                M += self.kk
                sh = lr
                while True:
                    M.diagonal().add_(sh if sh == lr else sh - prev_sh)   # noqa: F821
                    L, info = torch.linalg.cholesky_ex(M)
                    if int(info) == 0:
                        break
                    del L
                    prev_sh, sh = sh, sh * 10.0                            # fp32 not PD: shift (precond only)
                del M

                def pre(r, L=L):
                    x = torch.cholesky_solve(torch.as_tensor(r, dtype=torch.float32, device=DEV)[:, None], L)
                    return x[:, 0].double().cpu().numpy()
                mv = lambda v, lr=lr: op.mv(op.rmv(v)) + lr * v           # noqa: E731
                bn = float(np.linalg.norm(self.yc))
                r = self.yc - mv(a)
                z = pre(r)
                pd = z.copy()
                rz = float(r @ z)
                it = 0
                while float(np.linalg.norm(r)) > tol * bn and it < 500:
                    Ap = mv(pd)
                    al = rz / float(pd @ Ap)
                    a = a + al * pd
                    r = r - al * Ap
                    z = pre(r)
                    rz2 = float(r @ z)
                    pd = z + (rz2 / rz) * pd
                    rz = rz2
                    it += 1
                its.append((it, sh / lr))
                sol[lr] = torch.as_tensor(a.copy(), device=DEV)
                del L
                torch.cuda.empty_cache()
            self.K = Kh.to(DEV) if self.n <= 16000 else None
        elif mode == "eigh32r":
            kb = self.kbar.float()
            M = self.K.clone()                                         # fp32 centring: preconditioner only
            M -= kb[None, :]
            M -= kb[:, None]
            M += self.kk
            S, Qm = torch.linalg.eigh(M)
            del M
            S = S.clamp(min=0)
            a = torch.zeros_like(self.yc_g)
            for lr in sorted(lams, reverse=True):
                pre = lambda r, lr=lr: (Qm @ ((Qm.T @ r.float()) / (S + lr))).double()   # noqa: E731
                a, it, ok = self._cg(lr, a, tol, 500, pre=pre)
                its.append(it)
                sol[lr] = a.clone()
            del Qm
        else:
            raise ValueError(mode)
        _sync()
        G = [self.op.rmv(sol[lr].cpu().numpy()) for lr in lams]
        self.tele.update(mode=mode, solve_sec=time.time() - t0, its=its,
                         vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        return G

    def b0(self, g):
        return self.ybar - float(self.op.zbar @ g)


# ================================================================================================ bench
def run_en(tag, mode, cmp_cpu=True):
    d, X, y = B.load(tag)
    D = V.design(d["trees"], X[d["itr"]], [X[d["iva"]]], "en")
    Za, Zb = D["Za"], D["Zb"][0]
    ya, yb = y[d["itr"]], y[d["iva"]]
    t0 = time.time()
    e = ENFastGPU(Za, ya, l1=B.RB.EN_L1, mode=mode)
    am = e.alpha_max()
    Bs = e.path(am * B.RB.EN_REL, verbose=True)
    sec = time.time() - t0
    P = np.stack([V.predict_lin(Zb, b, e.b0(b)) for b in Bs])
    sse = ((P - yb[None, :]) ** 2).sum(1)
    B.record(cmd="en_gpu", tag=tag, solver=f"gpu_{mode}", sec=sec, gram_gpu_sec=e.gram_gpu_sec, sse=sse.tolist(),
             sel=int(np.argmin(sse)), vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
             tele=e.tele)
    if cmp_cpu:
        t0 = time.time()
        c = F.ENFast(Za, ya, l1=B.RB.EN_L1)
        Bc = c.path(am * B.RB.EN_REL)
        sec_c = time.time() - t0
        Pc = np.stack([V.predict_lin(Zb, b, c.b0(b)) for b in Bc])
        rel = (np.abs(P - Pc).max(1) / np.abs(Pc).max(1)).tolist()
        B.record(cmd="en_gpu_cmp", tag=tag, mode=mode, sec_gpu=sec, sec_cpu=sec_c, pred_maxrel=rel,
                 support=[B._supp_cmp(a, b) for a, b in zip(Bs, Bc)],
                 sel_gpu=int(np.argmin(sse)), sel_cpu=int(np.argmin(((Pc - yb[None, :]) ** 2).sum(1))),
                 cpu_tele=c.tele)


def run_ridge(tag, modes):
    d, X, y = B.load(tag)
    trees = d["trees"]
    lams = len(trees) * B.RB.LAMR_REL
    ya, yb = y[d["itr"]], y[d["iva"]]
    nl = 2 ** max(len(t["feat"]) for t in trees)
    D = V.design(trees, X[d["itr"]], [X[d["iva"]]], "ridge")
    La = B.R.route(trees, X[d["itr"]])
    ref = None
    out = {}
    for mode in modes:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rg = RidgeGPU(D["Za"], ya, La, nl)
        G = rg.path_g(lams, mode=mode)
        sec = time.time() - t0
        P = np.stack([V.predict_lin(D["Zb"][0], g, rg.b0(g)) for g in G])
        sse = ((P - yb[None, :]) ** 2).sum(1)
        out[mode] = P
        B.record(cmd="ridge_gpu", tag=tag, solver=mode, sec=sec, sse=sse.tolist(), sel=int(np.argmin(sse)),
                 tele=rg.tele)
        del rg
        torch.cuda.empty_cache()
    if "hybrid_cpu" not in out:
        t0 = time.time()
        rd = F.RidgeDual(D["Za"], ya, La, nl)
        G = rd.path_g(lams, mode="hybrid")
        ref = np.stack([V.predict_lin(D["Zb"][0], g, rd.b0(g)) for g in G])
        B.record(cmd="ridge", tag=tag, solver="hybrid", sec=time.time() - t0, tele=rd.tele,
                 sse=((ref - yb[None, :]) ** 2).sum(1).tolist(), threads=B.THREADS)
        del rd
    for mode, P in out.items():
        rel = (np.abs(P - ref).max(1) / np.abs(ref).max(1)).tolist()
        B.record(cmd="ridge_gpu_cmp", tag=tag, a=mode, b="hybrid_cpu", pred_maxrel=rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("en", "ridge"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="f64")
    ap.add_argument("--modes", default="chol32r,eigh32r")
    ap.add_argument("--nocpu", action="store_true")
    a = ap.parse_args()
    B.ram_ok()
    B._watch()
    setup()
    import numba
    numba.set_num_threads(B.THREADS)
    B.log(f"start gpu {a.cmd} threads {B.THREADS} lease {os.environ.get('LEASE_ID')} "
          f"vram {os.environ.get('LEASE_VRAM_GB')}")
    if a.cmd == "en":
        run_en(a.tag, a.mode, cmp_cpu=not a.nocpu)
    else:
        run_ridge(a.tag, a.modes.split(","))
    B.log(f"done peak {B.PEAK[0]:.2f} GB vram {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
