r"""Speedups and a profiler for the comp_wrapper direct solver (round 11, stream O).

This module does not change the engine files or comp_wrapper.py. It adds a mixin that sits on top of the
comp_wrapper engine classes (FastDirectMixin -> comp_wrapper top class -> AutoPrecondMixin -> engine).

What the mixin does.
  1. Profiler (opts["prof"]). Per-stage, per-operation wall time:
       stages: basis (marginals, setup, rows, scales), stage1 (_cv_search, the order-lambda search),
               stage2 (_cv_component, the per-component multipliers), final (final fit + rest);
       ops:    qbuild (Q, dense design, XQ), pen (reduced penalty), hgemm (X'WX), chol, csolve, mixed,
               forward, adjoint, penalty, proj, newton (count), solves (count).
     On CUDA every timed op synchronizes (only when prof is on).
  2. Exact speedups of the dense direct solve (each one is a switch; all OFF by default):
       active_rows  The row weights of a CV fold are 0 on the held-out rows. H = XQ' diag(w) XQ uses only the
                    rows with w > 0 (about 80 % of the rows). Exact up to rounding (same terms, fewer zeros).
       hcache       Regression: the row weights of a fold do not change with lambda. Keep X'WX per weight
                    vector (exact equality test) and reuse it for every lambda point. Bitwise identical.
                    Binary (hcache_glm, default on with hcache): the stage-2 adjoint solve of fold k uses the
                    weights p(1-p) at the fold solution V_k; the next L-BFGS evaluation starts the Newton loop of
                    fold k at V_k (warm start), so its first step has the same weights. LRU cache, bitwise.
       fcache       Keep the last Cholesky factor, keyed on (weights, lambda, multipliers). The stage-2 adjoint
                    solve of regression uses the same matrix as the fit solve just before it. Bitwise identical.
       syrk         X'WX as a block-triangular GEMM on sqrt(w) X (nb x nb blocks, only the lower blocks):
                    (nb+1)/(2 nb) of the GEMM flops. Exact up to rounding.
       pen_lin      The reduced penalty is linear in lambda. With all multipliers = 1 (stage 1), build one unit
                    penalty per order once per row set; Pen(lambda) = sum_o lambda_o Pen_o (an axpy) in place
                    of one P r^2 build per lambda point. Exact up to rounding.
       pen_fac      Factor the reduced penalty once per row set: Q' S_g Q = F_g F_g' per component (see
                    _direct_penfac). Pen(lambda, multipliers) = F diag(c) F' for every lambda point and every
                    stage-2 evaluation: one (syrk) GEMM, no group loops. Exact up to rounding.
       gram_sub     Regression with hcache: X'W_k X = X'X - X_k' X_k (held-out rows), so a new fold costs
                    0.2 n r^2 instead of 0.8 n r^2. Exact up to rounding (one subtraction).
       reduced_glm  Binary: the Newton loop in the reduced coordinates of the direct solver (see _fit_glm_red):
                    dense products replace the per-group penalty / projection / adjoint loops. Rounding only.
       graph_pen    CUDA: the engine penalty and projection of one column (the Newton loop: gradient, line
                    search, adjoint) are replayed from a captured CUDA graph (same kernels as eager). This removes
                    the launch overhead of the per-group loops. Bitwise identical to the eager GPU path.
  3. Chunked prediction (FastComp*.decision_function / components with pred_chunk rows per block): the local
     index / weights of all prediction rows are not built at once. Exact (every row is independent).

Numerics. "Bitwise" options give the same floating-point result. "Rounding" options change the summation
order only; tests/test_comp_fast.py checks predictions and CV losses to 1e-8 relative.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from . import comp_wrapper as CW

DEFAULT_OPTS = dict(prof=False, active_rows=False, hcache=False, hcache_gb=0.25, fcache=False, syrk=False,
                    syrk_blocks=0, gram_sub=False, pen_lin=False, pen_fac=False, reduced_glm=False, graph_pen=False, pred_chunk=0,
                    cg_defer=0, mcache=False, lazy_jit=False, pcg_defer=0, fold_batch=False)
# Round 25 S3 options (report/round25_S3.md; all off by default; each one gives the SAME floating-point result):
#   cg_defer   mixed-precision CG (direct_prec 'mixed'): the convergence test of iteration j is computed on the
#              device and read in one host sync per block of iterations; the iterate of the first passing test
#              is returned. Same iterations, same result; extra iterations after the stop are discarded.
#              int k >= 2: fixed block of k; -1: 'auto' (first block = the last solve's count - 1, then 2).
#   mcache     mixed CG: keep the float32 preconditioner (scaling s, Cholesky factor) of the last (weights,
#              penalty key) and reuse it when both are equal (the stage-2 adjoint solve after the fold fit).
#   lazy_jit   fp64 direct Cholesky: read the jitter scale from the device only when the factorization fails.
#   pcg_defer  engine graph PCG (P above direct_gb): m graph replays per host sync, with a device copy of the
#              iterate after each replay; the copy at the first passing test is returned (same as today).
#   fold_batch regression on the PCG route: the 5 fold PCGs of a CV evaluation run as one PCG with 5 columns
#              (halmodel/comp_foldbatch25.py). Rounding-level (NOT bitwise): kernels see (P, 5) blocks.
EXACT_ALL = dict(active_rows=True, hcache=True, fcache=True, syrk=True, pen_lin=True, pen_fac=True, graph_pen=True,
                 gram_sub=False)


# ---------------------------------------------------------------------------------------------- helpers
def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def gram(A, w, use_syrk=False, nb=4, rows=None):
    """A' diag(w) A (r x r), symmetric. A (m, r), w (m,) >= 0. rows: optional row index (only these rows of A and
    w; the blocks are gathered one at a time, so no full copy of A is made). use_syrk: only the lower blocks of an
    nb x nb block grid are computed ((nb + 1) / (2 nb) of the GEMM flops; nb <= 0: automatic, r // 500 in
    [2, 8]). Measured (2 threads, CPU): 1.4-1.7x faster than one GEMM; scipy dsyrk (OpenBLAS) was slower than
    the MKL GEMM, so it is not used. Extra memory: one column block of the rows (m x r / nb), not m x r."""
    if rows is not None:
        w = w.index_select(0, rows)
    if not use_syrk:
        Ar = A if rows is None else A.index_select(0, rows)
        H = Ar.T @ (w[:, None] * Ar)
        return 0.5 * (H + H.T)
    r = A.shape[1]
    if nb <= 0:
        nb = max(2, min(8, r // 500))
    nb = max(1, min(nb, r))
    sw = torch.sqrt(w)[:, None]
    edges = np.linspace(0, r, nb + 1).astype(int)

    def blk(i):
        Ab = A[:, edges[i]:edges[i + 1]]
        if rows is not None:
            Ab = Ab.index_select(0, rows)
        return sw * Ab

    H = torch.empty(r, r, dtype=A.dtype, device=A.device)
    for i in range(nb):
        a0, a1 = edges[i], edges[i + 1]
        Si = blk(i)
        for j in range(i + 1):
            b0, b1 = edges[j], edges[j + 1]
            Sj = Si if j == i else blk(j)
            t = Si.T @ Sj
            H[a0:a1, b0:b1] = t
            if j < i:
                H[b0:b1, a0:a1] = t.T
            del Sj, t
    return 0.5 * (H + H.T)


class FastDirectMixin:
    """See the module docstring. Put it first in the MRO, above a comp_wrapper top class."""

    fast_opts = DEFAULT_OPTS

    # ------------------------------------------------------------------ profiler
    def _pt(self):
        if not self.fast_opts.get("prof"):
            return None
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None                                  # inside the engine's own graph capture: no sync, no timer
        _sync(self.device)
        d = getattr(self, "_o_depth", 0)
        self._o_depth = d + 1
        return (time.perf_counter(), d)

    def _pa(self, op, t0, count=True):
        """Record an op. Only top-level ops (depth 0) count toward the stage sum; nested calls (penalty inside the
        penalty build, forward inside the Q build, proj inside adjoint) are kept as 'nested:<op>'."""
        if t0 is None:
            return
        _sync(self.device)
        t, d = t0
        self._o_depth = d
        st = getattr(self, "_o_stage", "final")
        key = op if d == 0 else "nested:" + op
        self.o_time_[(st, key)] += time.perf_counter() - t
        if count:
            self.o_count_[(st, key)] += 1

    def _o_init(self):
        if not hasattr(self, "o_time_"):
            self.o_time_ = defaultdict(float)
            self.o_count_ = defaultdict(int)
            self._o_stage = "basis"
            self.o_stage_wall_ = defaultdict(float)
            self._o_hc = []                     # hcache entries: (w, Hd)
            self._o_fc = None                   # factor cache: (w, key, L)
            self._o_gall = None                 # gram_sub: X'X over all rows (regression)

    def _staged(self, stage, fn, *a, **k):
        self._o_init()
        prev = self._o_stage
        self._o_stage = stage
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            self.o_stage_wall_[stage] += time.perf_counter() - t0
            self._o_stage = "final" if stage in ("stage1", "stage2", "screen") else prev

    def fit(self, X, y, task="regression", foldid=None):
        self._o_init()
        self._o_stage = "basis"
        t0 = time.perf_counter()
        out = super().fit(X, y, task=task, foldid=foldid)
        self.o_stage_wall_["fit_total"] += time.perf_counter() - t0
        self._o_hc, self._o_fc, self._o_gall = [], None, None   # free the caches after the fit
        self.__dict__.pop("_o_gr", None)                        # CUDA graphs hold device buffers
        return out

    def _cv_search(self, *a, **k):
        if self.fast_opts.get("fold_batch") and a:
            from . import comp_foldbatch25 as FB
            if FB.applies(self, a[0]):
                return self._staged("stage1", lambda *x, **y: FB.cv_search(self, *x, **y), *a, **k)
        return self._staged("stage1", super()._cv_search, *a, **k)

    def _cv_component(self, *a, **k):
        if self.fast_opts.get("fold_batch") and a:
            from . import comp_foldbatch25 as FB
            if FB.applies(self, a[0]):
                return self._staged("stage2", lambda *x, **y: FB.cv_component(self, *x, **y), *a, **k)
        return self._staged("stage2", super()._cv_component, *a, **k)

    def _screen_triples(self, *a, **k):
        return self._staged("screen", super()._screen_triples, *a, **k)

    def _fit_glm(self, rows, Y, wrow, lam, V0, tol, max_newton=30):
        n0 = len(self.newton_its_)
        self._o_in_glm = True                       # X'WX cache: Newton-step weights are looked up, not stored
        try:
            if (self.fast_opts.get("reduced_glm") and getattr(self, "task_", "") == "binary" and Y.shape[1] == 1
                    and self._direct_applies(rows, wrow[:, None], 1)):
                self._o_init()
                out = self._fit_glm_red(rows, Y, wrow, lam, V0, tol, max_newton)
            else:
                out = super()._fit_glm(rows, Y, wrow, lam, V0, tol, max_newton)
        finally:
            self._o_in_glm = False
        if self.fast_opts.get("prof"):
            self._o_init()
            st = self._o_stage
            self.o_count_[(st, "newton")] += sum(self.newton_its_[n0:])
            self.o_count_[(st, "glm_fits")] += 1
        return out

    def _forward(self, V, rows, comp_ids=None):
        t0 = self._pt()
        out = super()._forward(V, rows, comp_ids)
        self._pa("forward", t0)
        return out

    def _adjoint(self, R, rows):
        t0 = self._pt()
        out = super()._adjoint(R, rows)
        self._pa("adjoint", t0)
        return out

    def _penalty(self, V, lam):
        t0 = self._pt()
        # graph only the dict-lambda calls of the direct-solver Newton loop. The engine PCG route (_pcg_graph,
        # used above direct_gb) passes lam as a device tensor and captures its own CUDA graph: call the engine
        # penalty unchanged there (round 13 fix: AttributeError 'Tensor' has no attribute 'items').
        if isinstance(lam, dict) and self._graph_ok(V):
            key = ("pen", tuple(sorted((int(k), float(v)) for k, v in lam.items())), tuple(V.shape), self.P_,
                   id(self.groups_))
            out = self._graphed("penalty", lambda U: super(FastDirectMixin, self)._penalty(U, lam), V, key)
        else:
            out = super()._penalty(V, lam)
        self._pa("penalty", t0)
        return out

    def _proj(self, V):
        t0 = self._pt()
        if self._graph_ok(V):
            key = ("proj", tuple(V.shape), self.P_, id(self.groups_))
            out = self._graphed("proj", lambda U: super(FastDirectMixin, self)._proj(U), V, key)
        else:
            out = super()._proj(V)
        self._pa("proj", t0)
        return out

    # ------------------------------------------------------------------ CUDA graphs of the group loops
    def _graph_ok(self, V):
        return (self.fast_opts.get("graph_pen") and self.device.type == "cuda" and V.dim() == 2
                and V.shape[1] == 1 and V.dtype == torch.float64 and not torch.cuda.is_current_stream_capturing())

    def _graphed(self, name, fn, V, key):
        """Replay a captured CUDA graph of fn (the engine penalty or projection: a fixed sequence of many small
        kernels per component group). Same kernels, same inputs, so the same result as the eager call. One graph
        per name; it is captured again when the key (lambda values, shape, structure) changes. The multipliers
        cmult_ are read from device memory at replay (they change in place)."""
        self._o_init()
        gs = self.__dict__.setdefault("_o_gr", {})
        ent = gs.get(name)
        if ent is None or ent[0] != key:
            gs.pop(name, None)
            si = V.clone()
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                fn(si)                                       # warm-up outside the capture
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                so = fn(si)
            gs[name] = ent = (key, g, si, so)
            self.o_count_[(getattr(self, "_o_stage", "final"), "graph_capture_" + name)] += 1
        _, g, si, so = ent
        si.copy_(V)
        g.replay()
        return so.clone()

    # ------------------------------------------------------------------ direct solve (copy of comp_wrapper._pcg_direct + options)
    def _direct_applies(self, rows, W, C):
        n, P = rows["n"], self.P_
        need = 8.0 * (n * P + 3.0 * P * P) / 2 ** 30
        return not (self.solver != "direct" or need > self.direct_gb or (W.shape[1] > 1 and C > 1
                                                                       and not bool((W == W[:, :1]).all())))

    def _direct_q(self, rows):
        """Q (orthonormal basis of range(Pi)), the dense design Xd and XQ of this row set (built once)."""
        if "_q" in rows:
            return rows["_q"], rows["_xq"]
        n, P = rows["n"], self.P_
        dt, dev = torch.float64, self.device
        t0 = self._pt()
        I = torch.eye(P, dtype=dt, device=dev)
        Pi = torch.empty(P, P, dtype=dt, device=dev)
        Xd = torch.empty(n, P, dtype=dt, device=dev)
        for s in range(0, P, 256):
            Pi[:, s:s + 256] = self._proj(I[:, s:s + 256])
            Xd[:, s:s + 256] = self._forward(I[:, s:s + 256], rows)
        del I
        ev, U = torch.linalg.eigh(0.5 * (Pi + Pi.T))
        Q = U[:, ev > 0.5].contiguous()
        del Pi, U, ev
        rows["_q"], rows["_xq"] = Q, Xd @ Q
        rows["_xd"] = Xd
        self._pa("qbuild", t0)
        self._o_hc, self._o_fc, self._o_gall = [], None, None        # new row set: drop the caches
        rows.pop("_peno", None)
        rows.pop("_yr", None)
        rows.pop("_penF", None)
        self.__dict__.pop("_o_gr", None)
        return rows["_q"], rows["_xq"]

    def _direct_pen(self, rows, lam):
        """(key, Pen): the reduced penalty Q' S_lambda Q of this lambda point and multipliers (cached)."""
        o = self.fast_opts
        Q = rows["_q"]
        r = Q.shape[1]
        dt, dev = Q.dtype, self.device
        key = (tuple(sorted((int(k), float(v)) for k, v in lam.items())), self.cmult_.cpu().numpy().tobytes())
        pc = rows.get("_pen")
        if pc is None or pc[0] != key:
            t0 = self._pt()
            if o.get("pen_fac"):
                F, cid = self._direct_penfac(rows)
                lv = torch.tensor([float(lam[ci["order"]]) for ci in self.cinfo_], dtype=dt, device=dev) * self.cmult_
                Pen = gram(F.T, lv[cid], bool(o.get("syrk")), int(o.get("syrk_blocks", 0)))
            elif o.get("pen_lin") and bool((self.cmult_ == 1).all()):
                # the penalty is linear in lambda: Pen(lambda) = sum_o lambda_o Pen_o (multipliers = 1, stage 1)
                po = rows.get("_peno")
                if po is None or set(po) != set(lam):
                    po = {}
                    for oo in lam:
                        unit = {k2: (1.0 if k2 == oo else 0.0) for k2 in lam}
                        Pu = torch.empty(r, r, dtype=dt, device=dev)
                        for s in range(0, r, 512):
                            Pu[:, s:s + 512] = Q.T @ self._proj(self._penalty(Q[:, s:s + 512], unit))
                        po[oo] = 0.5 * (Pu + Pu.T)
                    rows["_peno"] = po
                    self.o_count_[(self._o_stage, "pen_unit_builds")] += len(po)
                Pen = None
                for oo, v in lam.items():
                    Pen = po[oo] * float(v) if Pen is None else Pen + po[oo] * float(v)
            else:
                Pen = torch.empty(r, r, dtype=dt, device=dev)
                for s in range(0, r, 512):
                    Pen[:, s:s + 512] = Q.T @ self._proj(self._penalty(Q[:, s:s + 512], lam))
                Pen = 0.5 * (Pen + Pen.T)
            rows["_pen"] = pc = (key, Pen)
            self.direct_pen_builds_ = getattr(self, "direct_pen_builds_", 0) + 1
            self._pa("pen", t0)
        return pc

    def _direct_penfac(self, rows):
        """(F, cid): Q' S_g Q = F_g F_g' for every component g (unit lambda, unit multiplier, type scale inside),
        F = [F_1 .. F_G] (r x m), cid (m,) = the component of each column. Then for any lambda point and
        multipliers, Pen = F diag(lambda_order(g) cmult_g) F' (one GEMM, no group loops). Built once per row set.
        S_g: the engine penalty with cmult = e_g (the penalty is linear in the per-component coefficient); its
        support = the nonzero rows of S_g Z (Z random); its dense block on the support is factored by eigh
        (eigenvalues <= 1e-13 max dropped: S_g is positive semidefinite)."""
        if "_penF" in rows:
            return rows["_penF"]
        t0 = self._pt()
        Q = rows["_q"]
        P, r = Q.shape
        dt, dev = Q.dtype, self.device
        saved = self.cmult_.clone()
        unit = {o: 1.0 for o in sorted({ci["order"] for ci in self.cinfo_})}
        g = torch.Generator(device=dev).manual_seed(12345)
        Z = torch.randn(P, 2, dtype=dt, device=dev, generator=g)
        Fs, cids = [], []
        try:
            for gi in range(len(self.cinfo_)):
                self.cmult_.zero_()
                self.cmult_[gi] = 1.0
                sz = self._penalty(Z, unit)
                supp = torch.nonzero(sz.abs().sum(1) > 0).squeeze(1)
                if supp.numel() == 0:
                    continue
                E = torch.zeros(P, supp.numel(), dtype=dt, device=dev)
                E[supp, torch.arange(supp.numel(), device=dev)] = 1.0
                B = self._penalty(E, unit)[supp]
                B = 0.5 * (B + B.T)
                ev, U = torch.linalg.eigh(B)
                keep = ev > 1e-13 * float(ev.abs().max())
                if not bool(keep.any()):
                    continue
                T = U[:, keep] * torch.sqrt(ev[keep])[None, :]
                Fs.append(Q[supp].T @ T)
                cids.append(torch.full((int(keep.sum()),), gi, dtype=torch.long, device=dev))
        finally:
            self.cmult_.copy_(saved)
        F = torch.cat(Fs, 1).contiguous()
        cid = torch.cat(cids)
        rows["_penF"] = (F, cid)
        self.o_count_[(self._o_stage, "penfac_cols")] += int(F.shape[1])
        self._pa("penfac", t0)
        return rows["_penF"]

    def _direct_solve_red(self, rows, W, pc, rhs):
        """Y = (XQ' diag(w) XQ + Pen)^-1 rhs in reduced coordinates (rhs = Q' B)."""
        o = self.fast_opts
        Q, XQ = rows["_q"], rows["_xq"]
        n, r = rows["n"], Q.shape[1]
        dt, dev = rhs.dtype, self.device
        key = pc[0]
        w = W[:, 0]
        act = None
        if o.get("active_rows"):
            nz = torch.nonzero(w > 0).squeeze(1)
            if nz.numel() < 0.95 * n:
                act = nz
        if getattr(self, "direct_prec", "fp64") == "mixed" and dev.type == "cuda":
            t0 = self._pt()
            if act is not None:
                Y = CW._mixed_solve(self, XQ.index_select(0, act), w.index_select(0, act), pc[1], rhs)
            elif o.get("cg_defer") or o.get("mcache"):
                Y = _mixed_solve_s3(self, XQ, w, pc[1], rhs, pkey=key)
            else:
                Y = CW._mixed_solve(self, XQ, w, pc[1], rhs)
            self._pa("mixed", t0)
            if Y is not None:
                return Y
            self.mixed_fallbacks_ = getattr(self, "mixed_fallbacks_", 0) + 1
        # factor cache: same weights and same lambda point as the last factorization
        L = None
        reg = getattr(self, "task_", "regression") == "regression"
        if o.get("fcache") and self._o_fc is not None:
            fw, fk, fL = self._o_fc
            if fk == key and fw.shape == w.shape and torch.equal(fw, w):
                L = fL
                self.o_count_[(self._o_stage, "fcache_hit")] += 1
        if L is None:
            t0 = self._pt()
            Hd = None
            use_hc = bool(o.get("hcache")) and (reg or bool(o.get("hcache_glm", True)))
            if use_hc:
                for i, (hw, hH) in enumerate(self._o_hc):
                    if hw.shape == w.shape and torch.equal(hw, w):
                        Hd = hH
                        if not reg:                          # LRU order for the GLM weights
                            self._o_hc.append(self._o_hc.pop(i))
                        self.o_count_[(self._o_stage, "hcache_hit")] += 1
                        break
            if Hd is None:
                use_syrk, nb = bool(o.get("syrk")), int(o.get("syrk_blocks", 0))
                if o.get("gram_sub") and o.get("hcache") and reg and bool(((w == 0) | (w == 1)).all()):
                    if self._o_gall is None:
                        self._o_gall = gram(XQ, torch.ones_like(w), use_syrk, nb)
                    held = torch.nonzero(w == 0).squeeze(1)
                    if held.numel():
                        Ah = XQ.index_select(0, held)
                        Hd = self._o_gall - gram(Ah, torch.ones(held.numel(), dtype=dt, device=dev), use_syrk, nb)
                    else:
                        Hd = self._o_gall
                elif act is not None:
                    Hd = gram(XQ, w, use_syrk, nb, rows=act)
                else:
                    Hd = gram(XQ, w, use_syrk, nb)
                if use_hc:
                    cap = int(float(o.get("hcache_gb", 0.25)) * 2 ** 30 // max(1, 8 * r * r))
                    if reg:
                        if len(self._o_hc) < cap:        # regression: no eviction (the folds cycle; LRU would miss)
                            self._o_hc.append((w.clone(), Hd))
                    elif cap > 0 and not getattr(self, "_o_in_glm", False):
                        # GLM: store only the stage-2 adjoint weights (at the
                        cap = min(cap, 6)                # fold solution) = the first Newton step of the next eval;
                        if len(self._o_hc) >= cap:       # 6 = 5 folds + 1 (each lookup is one equality test)
                            self._o_hc.pop(0)
                        self._o_hc.append((w.clone(), Hd))
            self._pa("hgemm", t0)
            t0 = self._pt()
            H = Hd + pc[1]
            dg = torch.diagonal(H)
            if o.get("lazy_jit"):
                jit = None                                   # same value, read only when a factorization fails
                jt = dg.mean()
                for _ in range(8):
                    L, info = torch.linalg.cholesky_ex(H)
                    if int(info) == 0:
                        break
                    if jit is None:
                        jit = 1e-12 * float(jt)
                    dg += jit
                    jit *= 100
            else:
                jit = 1e-12 * float(dg.mean())
                for _ in range(8):
                    L, info = torch.linalg.cholesky_ex(H)
                    if int(info) == 0:
                        break
                    dg += jit
                    jit *= 100
            del H
            self._pa("chol", t0)
            if o.get("fcache"):
                self._o_fc = (w.clone(), key, L)
        t0 = self._pt()
        Y = torch.cholesky_solve(rhs, L)
        self._pa("csolve", t0)
        return Y

    def _pcg(self, rows, W, lam, B, X0, pre, tol):
        self._o_init()
        if not self._direct_applies(rows, W, B.shape[1]):
            t0 = self._pt()
            out = self._engine_pcg(rows, W, lam, B, X0, pre, tol)
            self._pa("pcg_fallback", t0)
            return out
        t00 = self._tic()
        Q, XQ = self._direct_q(rows)
        pc = self._direct_pen(rows, lam)
        t0 = self._pt()
        rhs = Q.T @ B
        self._pa("csolve", t0, count=False)
        Y = self._direct_solve_red(rows, W, pc, rhs)
        t0 = self._pt()
        out = Q @ Y
        self._pa("csolve", t0, count=False)
        self.pcg_its.append(0)
        self.direct_solves_ = getattr(self, "direct_solves_", 0) + 1
        self.o_count_[(self._o_stage, "solves")] += 1
        self._toc("pcg", t00)
        return out

    # ------------------------------------------------------------------ round 25 S3: deferred PCG checks
    def _pcg_graph(self, rows, W, lam, B, X0, pre, tol):
        m = int(self.fast_opts.get("pcg_defer", 0) or 0)
        if m < 2:
            return super()._pcg_graph(rows, W, lam, B, X0, pre, tol)
        return _pcg_graph_defer(self, rows, W, lam, B, X0, pre, tol, m)

    # ------------------------------------------------------------------ binary Newton in reduced coordinates
    def _fit_glm_red(self, rows, Y, wrow, lam, V0, tol, max_newton=30):
        """The engine _fit_glm (same Newton steps, line search and stop rule) in the reduced coordinates
        V = Q y of the direct solver. Every operator is one dense product: eta = XQ y, Q' Pi X' r = XQ' r,
        Q' Pi S V = Pen y, V' S V = y' Pen y (V is in range(Pi), so Pi Q = Q). The engine path loops over the
        component groups for the penalty, the projection and the adjoint (many small kernels per step).
        Exact up to rounding."""
        Q, XQ = self._direct_q(rows)
        pc = self._direct_pen(rows, lam)
        Pen = pc[1]
        t0 = self._pt()
        yr = None
        for v, yv in rows.get("_yr", []):                   # reuse the reduced form of a returned solution
            if v is V0:
                yr = yv.clone()
                break
        if yr is None:
            yr = Q.T @ V0
        eta = XQ @ yr
        obj = self._nll(eta, Y, wrow) + 0.5 * float((yr * (Pen @ yr)).sum())
        it = 0
        for it in range(max_newton):
            Pr = self._probs(eta)
            Wc = (Pr * (1 - Pr)).clamp_min(1e-10) * wrow[:, None]
            g = XQ.T @ (wrow[:, None] * (Y - Pr)) - Pen @ yr
            self._pa("newton_red", t0)
            D = self._direct_solve_red(rows, Wc, pc, g)
            self.pcg_its.append(0)
            self.direct_solves_ = getattr(self, "direct_solves_", 0) + 1
            self.o_count_[(self._o_stage, "solves")] += 1
            t0 = self._pt()
            step, ok = 1.0, False
            ed = XQ @ D
            for _ in range(20):
                yn = yr + step * D
                en = eta + step * ed
                on = self._nll(en, Y, wrow) + 0.5 * float((yn * (Pen @ yn)).sum())
                if on <= obj + 1e-12 * abs(obj):
                    ok = True
                    break
                step *= 0.5
            if not ok:
                break
            dec = obj - on
            yr, eta, obj = yn, en, on
            if dec < 1e-9 * max(abs(obj), 1.0):
                break
        self.newton_its_.append(it + 1)
        V = Q @ yr
        cache = rows.setdefault("_yr", [])
        cache.append((V, yr))
        if len(cache) > 12:
            cache.pop(0)
        self._pa("newton_red", t0)
        return V

    # ------------------------------------------------------------------ report
    def profile(self):
        """dict: stage walls, per (stage, op) seconds and counts, and the unexplained remainder per stage."""
        self._o_init()
        ops = defaultdict(dict)
        for (st, op), v in self.o_time_.items():
            ops[st][op] = round(v, 3)
        cnt = defaultdict(dict)
        for (st, op), v in self.o_count_.items():
            cnt[st][op] = int(v)
        walls = {k: round(v, 3) for k, v in self.o_stage_wall_.items()}
        rest = {}
        for st in ("stage1", "stage2", "screen"):
            if st in walls:
                rest[st] = round(walls[st] - sum(v for k, v in ops.get(st, {}).items()
                                                 if not k.startswith("nested:")), 3)
        return dict(walls=walls, ops=dict(ops), counts=dict(cnt), python_rest=rest,
                    engine_timers={k: round(v, 3) for k, v in self.timers.items()})


_FAST = {}


# ---------------------------------------------------------------------------------------------- round 25 S3 exact options
def _mixed_solve_s3(self, XPi, w, Pen, rhs, tol=1e-10, maxit=150, pkey=None):
    """comp_wrapper._mixed_solve with two exact options (round 25 S3): mcache (reuse the float32 preconditioner of
    the last equal (weights, penalty key)) and cg_defer (convergence tests read once per block of iterations).
    Every arithmetic operation is the one of _mixed_solve, in the same order, so the result is the same."""
    o = self.fast_opts
    self._o_init()
    ent = None
    if o.get("mcache") and pkey is not None:
        c = getattr(self, "_o_mc", None)
        if c is not None and c[1] == pkey and c[0].shape == w.shape and torch.equal(c[0], w):
            ent = c[2]
            self.o_count_[(getattr(self, "_o_stage", "final"), "mcache_hit")] += 1
    if ent is None:
        d = (w[:, None] * XPi * XPi).sum(0) + torch.diagonal(Pen)
        s = 1.0 / torch.sqrt(d.clamp_min(1e-300))
        A32 = (XPi * s).float()
        H32 = A32.T @ (w.float()[:, None] * A32) + (Pen * s[:, None] * s[None, :]).float()
        H32 = 0.5 * (H32 + H32.T)
        L = None
        for shift in (1e-6, 1e-4, 1e-2):
            Lt, info = torch.linalg.cholesky_ex(H32 + shift * torch.eye(H32.shape[0], dtype=H32.dtype, device=H32.device))
            if int(info) == 0:
                L = Lt
                break
        del H32, A32
        if L is None:
            return None
        ent = (s, L)
        if o.get("mcache") and pkey is not None:
            self._o_mc = (w.clone(), pkey, ent)
    s, L = ent

    def Aop(V):
        return XPi.T @ (w[:, None] * (XPi @ V)) + Pen @ V

    def M(R):
        return (torch.cholesky_solve((R * s[:, None]).float(), L).double()) * s[:, None]

    X = M(rhs)
    R = rhs - Aop(X)
    bn = torch.linalg.norm(rhs, dim=0).clamp_min(1e-300)
    Z = M(R)
    Pp = Z.clone()
    rz = (R * Z).sum(0)
    k = int(o.get("cg_defer", 0) or 0)
    if k == 0:
        k = 1
    first = k
    if k < 0:                                         # auto: aim the first read at the last solve's count
        first = max(1, int(getattr(self, "_o_cg_last", 0)) - 1)
        k = 2
    it = 0
    blk = first
    while it < maxit:
        blk = min(blk, maxit - it)
        Xs, cs = [], []
        for _ in range(blk):
            cs.append((torch.linalg.norm(R, dim=0) / bn).max())
            Xs.append(X)
            AP = Aop(Pp)
            al = rz / (Pp * AP).sum(0).clamp_min(1e-300)
            X = X + al * Pp
            R = R - al * AP
            Z = M(R)
            rzn = (R * Z).sum(0)
            Pp = Z + (rzn / rz.clamp_min(1e-300)) * Pp
            rz = rzn
        cv = torch.stack(cs).cpu().numpy()
        for j in range(len(cs)):
            if float(cv[j]) < tol:
                self.mixed_its_ = getattr(self, "mixed_its_", 0) + it + j
                self._o_cg_last = it + j
                self.o_count_[(getattr(self, "_o_stage", "final"), "cg_wasted")] += len(cs) - 1 - j
                return Xs[j]
        it += len(cs)
        blk = k
    self._o_cg_last = maxit
    return None


def _pcg_graph_defer(self, rows, W, lam, B, X0, pre, tol, m):
    """The engine _pcg_graph (primal_ga2m_core) with m replays per host sync. After each replay the iterate and the
    residual test value are copied on the device; the copy at the first replay whose test passes is returned. The
    engine reads the test after every replay; the replays, the iterates and the returned copy are the same."""
    import math as _m
    from .primal_ga2m_core import DT
    t0 = self._tic()
    C = B.shape[1]
    key = (id(rows), C)
    st = self._gstate.get(key)
    if st is None:
        st = dict(W=torch.zeros_like(W.expand(rows["n"], C)).contiguous(), X=torch.zeros_like(B),
                  R=torch.zeros_like(B), P=torch.zeros_like(B), rz=torch.zeros(C, dtype=DT, device=self.device),
                  bn=torch.ones(C, dtype=DT, device=self.device), rel=torch.zeros(C, dtype=DT, device=self.device),
                  lam=torch.zeros(4, dtype=DT, device=self.device),
                  pre=dict(facs=[torch.zeros_like(f) for f in pre["facs"]], w0=torch.zeros(1, dtype=DT, device=self.device)))
        self._gstate[key] = st
    st["W"].copy_(W.expand(rows["n"], C))
    for o_, v in lam.items():
        st["lam"][o_] = float(v)
    if pre is not st["pre"]:
        for a, b in zip(st["pre"]["facs"], pre["facs"]):
            a.copy_(b)
        st["pre"]["w0"].copy_(pre["w0"])
    sW, slam, spre = st["W"], st["lam"], st["pre"]

    def A(V):
        return self._adjoint(sW * self._forward(V, rows), rows) + self._proj(self._penalty(V, slam))

    def body():
        AP = A(st["P"])
        alpha = st["rz"] / (st["P"] * AP).sum(0).clamp_min(1e-300)
        st["X"].add_(alpha * st["P"])
        st["R"].sub_(alpha * AP)
        Z = self._apply_prec(spre, st["R"])
        rzn = (st["R"] * Z).sum(0)
        beta = rzn / st["rz"].clamp_min(1e-300)
        st["P"].mul_(beta).add_(Z)
        st["rz"].copy_(rzn)
        st["rel"].copy_(torch.linalg.norm(st["R"], dim=0) / st["bn"])

    def init():
        st["X"].copy_(self._proj(X0))
        Bp = self._proj(B)
        st["bn"].copy_(torch.linalg.norm(Bp, dim=0).clamp_min(1e-300))
        st["R"].copy_(Bp - A(st["X"]))
        Z = self._apply_prec(spre, st["R"])
        st["P"].copy_(Z)
        st["rz"].copy_((st["R"] * Z).sum(0))

    init()
    if "graph" not in st:
        sm = torch.cuda.Stream()
        sm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sm):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(sm)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(self.graph_k):
                body()
        st["graph"] = g
        init()
    out = None
    nrep = _m.ceil(self.maxit / self.graph_k)           # the engine loop: replays while it < maxit
    done = 0
    while done < nrep:
        mm = min(m, nrep - done)
        snaps, rels = [], []
        for _ in range(mm):
            st["graph"].replay()
            snaps.append(st["X"].clone())
            rels.append(st["rel"].max().clone())
        cv = torch.stack(rels).cpu().numpy()
        hit = None
        for j in range(mm):
            if float(cv[j]) < tol:
                hit = j
                break
        if hit is not None:
            done += hit + 1
            out = snaps[hit]
            break
        done += mm
        out = snaps[-1]
    self.pcg_its.append(done * self.graph_k)
    self._toc("pcg", t0)
    return out


def _fast_class(top):
    if top not in _FAST:
        _FAST[top] = type(top.__name__ + "O", (FastDirectMixin, top), {})
    return _FAST[top]


def build_engine_fast(config, n, fast_opts=None, **kw):
    """comp_wrapper.build_engine with the FastDirectMixin on top of the engine classes."""
    cl = CW._engine_classes()
    saved = dict(cl)
    try:
        for k, top in saved.items():
            cl[k] = _fast_class(top)
        m = CW.build_engine(config, n, **kw)
    finally:
        cl.clear()
        cl.update(saved)
    m.fast_opts = dict(DEFAULT_OPTS, **(fast_opts or {}))
    return m


class _FastMixinComp:
    """sklearn wrappers: build the engine with build_engine_fast; chunked prediction."""

    fast_opts = None

    def _fit(self, X, yt, task, foldid):
        t0 = time.perf_counter()
        Xp = self._prep_fit(X)
        self.n_fit_ = len(Xp)
        self.model_ = build_engine_fast(self.config, len(Xp), fast_opts=self.fast_opts, seed=self.seed,
                                        device=self.device, cache_gb=self.cache_gb, comp_maxiter=self.comp_maxiter,
                                        n_probe=self.n_probe, verbose=self.verbose, schedule=self.schedule,
                                        **(self.engine_kw or {}))
        self.model_.fit(Xp, yt, task=task, foldid=foldid)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _chunk(self):
        """Rows per prediction block. pred_chunk < 0: automatic, so that the local index / weights of a block
        (active basis entries per row x 24 bytes) stay below 64 MB."""
        ch = int((self.fast_opts or {}).get("pred_chunk", 0) or 0)
        if ch < 0:
            act = 1 + sum(int(np.prod([m.q + 1 for m in ci["margs"]])) for ci in self.model_.cinfo_)
            ch = max(1024, int(64 * 2 ** 20 // (24 * act)))
        return ch

    def decision_function(self, X):
        ch = self._chunk()
        X = pd.DataFrame(X).reset_index(drop=True)
        if ch <= 0 or len(X) <= ch:
            return super().decision_function(X)
        return np.concatenate([super(_FastMixinComp, self).decision_function(X.iloc[s:s + ch])
                               for s in range(0, len(X), ch)], 0)

    def components(self, X, purified=True):
        ch = self._chunk()
        X = pd.DataFrame(X).reset_index(drop=True)
        if ch <= 0 or len(X) <= ch:
            return super().components(X, purified)
        parts = [super(_FastMixinComp, self).components(X.iloc[s:s + ch], purified) for s in range(0, len(X), ch)]
        out = {}
        for k in parts[0]:
            out[k] = parts[0][k] if k == "intercept" else np.concatenate([p[k] for p in parts], 0)
        return out


class FastCompRegressor(_FastMixinComp, CW.CompRegressor):
    def __init__(self, *a, fast_opts=None, **k):
        super().__init__(*a, **k)
        self.fast_opts = fast_opts


class FastCompClassifier(_FastMixinComp, CW.CompClassifier):
    def __init__(self, *a, fast_opts=None, **k):
        super().__init__(*a, **k)
        self.fast_opts = fast_opts


def make_member_fast(config, task, fast_opts=None, **kw):
    if task == "regression":
        return FastCompRegressor(config=config, fast_opts=fast_opts, **kw)
    return FastCompClassifier(config=config, fast_opts=fast_opts, **kw)


# ---------------------------------------------------------------------------------------------- memory / solver choice
def direct_peak_gb(n, P, r=None, hcache_entries=0, pen_fac=True, orders=2):
    """Peak memory (GB) of the dense direct solver, from the arrays it holds (float64):
      Q build: eye + Pi + eigh (vectors + work copy) = 4 P^2, plus the dense design n P;
      steady:  Q (P r) + Xd (n P) + XQ (n r) + Pen, Hd, H, L (4 r^2) + F (about 1.3 r P with pen_fac)
               + the X'WX cache (hcache_entries r^2) + the unit penalties of pen_lin (orders r^2).
    r = rank of the projector (about P minus one per constrained mode); default P."""
    r = P if r is None else r
    qb = 4.0 * P * P + n * P
    st = P * r + n * P + n * r + (4 + hcache_entries + orders) * r * r + (1.3 * r * P if pen_fac else 0.0)
    return 8.0 * max(qb, st) / 2 ** 30


def choose_solver(n, P, mem_gb, task="regression", margin=0.85):
    """'direct' when the direct solver fits margin x mem_gb with the largest useful X'WX cache, else 'pcg' (the
    engine fallback: AutoPrecondMixin / G's classification preconditioner). Returns (solver, direct_gb, hcache_gb):
    direct_gb is the value for comp_wrapper's need test (8 (n P + 3 P^2) bytes, an underestimate of the peak),
    hcache_gb the cache budget left (6 entries for regression = 5 folds + full; 6 for the GLM LRU)."""
    base = direct_peak_gb(n, P)
    if base > margin * mem_gb:
        return "pcg", 0.0, 0.0
    per = 8.0 * P * P / 2 ** 30
    k = int(max(0, min(6, (margin * mem_gb - base) // per)))
    need = 8.0 * (n * P + 3.0 * P * P) / 2 ** 30
    return "direct", max(need * 1.01, 0.01), k * per


def fast_budget_gb(n, P, mem_gb):
    """X'WX cache budget (GB) for the fast options in a lease of mem_gb. Measured (Bank HAR, P 3 349, 1.5 GB
    VRAM cap): a 1 GB cache and full-size row copies ran out of memory. Rule: what choose_solver leaves, capped at
    0.25 GB and at 10 % of the lease; P unknown (0): the caps only."""
    cap = min(0.25, 0.1 * float(mem_gb))
    if not P:
        return cap
    s, _, hc = choose_solver(n, P, mem_gb)
    return min(cap, hc) if s == "direct" else 0.0
