r"""Round 34 D (speed_members): one-pass kernel member fit (kernel cache) for the production HAR library.

What it is. port_fit_fast = halmodel.har_nys_port.port_fit (the engine of every KERNEL@M member and of the local kernel models
of the piecewise (region) members) with two exact changes. No frozen file is edited. Nothing is installed by import.

  kcache   The kernel blocks K_g(U, L) of a "kernel group" of gammas are computed in ONE kernel pass and kept in a
           host (or device) cache. The Gram group (gram_gb, the VRAM limit) stays as it is. The engine computes the
           kernel once per Gram group, and at M >= 4096 a Gram group holds 1 gamma. So the s0 count kernel (one
           popcount pass serves up to 16 gammas) runs 11 times per member. With kcache it runs ceil(G / kg) times,
           kg = the gammas whose blocks fit the cache budget (kcache_gb).
  onepass  The engine reads the kernel again after the selection: one more kernel pass over all n rows, one more
           K_LL and one more eigh of K_LL per gamma that a member uses (the "predict" phase). With onepass the OOF
           and the train predictions of a gamma come from its cached blocks right after its selection, while the
           gamma can still be chosen (running top-k_top of the plain order or of a nested order). A gamma that
           drops out of every top-k_top can never come back (stable sort, grid order), so no prediction is lost.
  reuse_map (cmember_fit) harfinal CMember.fit computes K_LL and its eigh a third time for the predict state. The
           fast path keeps the map of the chosen gamma from the fit.
  prune    (optional; the round-19 tier-1 idea, nys_fast19 "prune", not on in production) Cholesky betas and the
           spectral telemetry eigh only for gammas that can still be chosen. Off by default here; measured apart.

Why exact. The kernel value of a gamma does not depend on its group (each gamma is a separate sum; round 19 N
showed gram_gb bitwise). Row blocks, row order, the map, the betas and the GEMV calls are the same as in the
engine, so OOF and predictions are expected bitwise equal. The tests check it (max relative difference).

CPU harness. The engine hard-codes the CUDA device. This file can run it on the CPU in this process only
(cpu_shim: a torch proxy whose device("cuda") is the CPU; a numpy popcount s0 kernel with the same formula as
halgpu S0Cross; TorchProdCross for s1u / rbf). The reference (engine port_fit) and the fast path run on the same
shim, so the A/B is fair. GPU walls are not measured here (rule: no GPU).

Subcommands:
  equiv --task T --split S --n N --M M --members E4 E6 E7 [--nested auto|yes|no]
        reference vs fast on a row subsample of a dev split (training rows only; no dev test label is read).
        JSONL to runs/logs/r34d/speed_members/equiv.jsonl.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "2")
# R34D_GPU=1: run the engine on the GPU (no shim). Only for the GPU A/B in STATUS.md (a lease is required).
GPU = os.environ.get("R34D_GPU", "0") == "1"
if not GPU:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")     # no GPU in this file's default runs
    os.environ.setdefault("HAL_TORCH_KERNELS", "1")         # s1u / rbf: plain-torch kernels (any device)

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

OUT = os.path.join(HERE, "logs", "r34d", "speed_members")
INPUTS = os.path.join(HERE, "logs", "r30", "G", "inputs")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================= CPU shim
class _CudaNS:
    """torch.cuda stand-in: no device, no-op sync / cache calls."""
    OutOfMemoryError = torch.cuda.OutOfMemoryError

    @staticmethod
    def is_available():
        return False

    @staticmethod
    def synchronize(*a, **k):
        return None

    @staticmethod
    def empty_cache(*a, **k):
        return None

    @staticmethod
    def reset_peak_memory_stats(*a, **k):
        return None

    @staticmethod
    def max_memory_allocated(*a, **k):
        return 0


class _TorchProxy(types.ModuleType):
    """torch with device("cuda") mapped to the CPU (for the engine modules in this process only)."""

    def __init__(self):
        super().__init__("torch_cpu_proxy")
        self.cuda = _CudaNS()

    def __getattr__(self, k):
        return getattr(torch, k)

    @staticmethod
    def device(*a, **k):
        return torch.device("cpu")


def _pw_table(gammas, d, max_order):
    from halgpu.har_gpu import s0_pw_table
    return np.asarray(s0_pw_table(list(gammas), d, max_order), dtype=np.float64)


def _masks(A, R):
    """Bit masks: one uint64 word per 64 features; bit j of (a, k) = 1[a_j >= r_kj]."""
    d = A.shape[1]
    nw = (d + 63) // 64
    out = np.zeros((A.shape[0], R.shape[0], nw), np.uint64)
    for w in range(nw):
        for j in range(w * 64, min(d, (w + 1) * 64)):
            out[:, :, w] |= ((A[:, None, j] >= R[None, :, j]).astype(np.uint64) << np.uint64(j - w * 64))
    return out


class CpuS0Cross:
    """CPU twin of halgpu S0Cross: K_g(a, l) = sum_k w_k PW[g, c(a, l, k)], c = popcount(mask_a & mask_l).
    The value of one gamma does not depend on the other gammas of the call (separate sums)."""

    def __init__(self, L, R, w, gammas, max_order=None, chunk=32):
        self.L = np.ascontiguousarray(L, np.float64)
        self.R = np.ascontiguousarray(R, np.float64)
        self.w = np.asarray(w, np.float64)
        self.gammas = [float(g) for g in gammas]
        self.pw = _pw_table(self.gammas, self.L.shape[1], max_order)
        self.MB = _masks(self.L, self.R)
        self.chunk = int(chunk)
        self.calls = 0

    def __call__(self, A):
        A = np.ascontiguousarray(A, np.float64)
        self.calls += 1
        G, na, nb = len(self.gammas), A.shape[0], self.L.shape[0]
        out = np.empty((G, na, nb), np.float64)
        for a0 in range(0, na, self.chunk):
            a1 = min(na, a0 + self.chunk)
            MA = _masks(A[a0:a1], self.R)                                   # (ca, r, nw)
            c = np.zeros((a1 - a0, nb, self.R.shape[0]), np.int64)
            for w in range(MA.shape[2]):
                c += np.bitwise_count(MA[:, None, :, w] & self.MB[None, :, :, w]).astype(np.int64)
            for g in range(G):
                out[g, a0:a1] = (self.pw[g][c] * self.w[None, None, :]).sum(-1)
        return torch.from_numpy(out)


KERNEL_CALLS = {"rows": 0, "calls": 0}


def _count_kf(kf):
    """Wrap a kernel callable: count calls and kernel rows x gammas (the kernel work)."""
    def f(A):
        K = kf(A)
        KERNEL_CALLS["calls"] += 1
        KERNEL_CALLS["rows"] += int(K.shape[0]) * int(K.shape[1])
        return K
    return f


def cpu_shim():
    """Run the engine on the CPU in this process: proxy torch in har_nys_port / har_nys and a CPU s0 kernel."""
    from halmodel import har_nys as HN
    from halmodel import har_nys_port as H
    if getattr(H, "_r34d_shim", False):
        return H
    px = _TorchProxy()
    H.torch = px
    HN.torch = px

    def s0_cross(self, L, w, gams):
        R, wR = (L, w) if self.R_ is None else (self.R_, self.wR_)
        return _count_kf(CpuS0Cross(L, R, np.asarray(wR, np.int64), gams, self.max_order))

    orig_smooth = H.PortSmooth._weighted_cross

    def smooth_cross(self, L, w, gams):
        k = orig_smooth(self, L, w, gams)
        return _count_kf(k)
    H.PortNys._weighted_cross = s0_cross
    H.PortSmooth._weighted_cross = smooth_cross
    H._r34d_shim = True
    return H


# ================================================================================================= fast port_fit
def port_fit_fast(m, X, y, foldid, X_test=None, task="regression", classes=None, k_top=3, smooth_steps=4,
                  nested=True, keep_curves=False, fold_mean_test=False, fast=None, recon_rows=0,
                  recon_members=("r1",), recon_slow_s=1.0, neutral_budget=0, kcache_gb=2.0, kcache_device="cpu",
                  onepass=True, prune=False):
    """port_fit with the kernel cache (kcache), the one-pass predictions (onepass) and optional prune. Same return
    value. Scope: the production call (X_test None, neutral_budget 0, recon_rows 0, fold_mean_test False)."""
    from halmodel import har_nys_port as H
    from halmodel.har_nys import _fsum, _onehot, _top_eig
    torch_ = H.torch
    if X_test is not None or neutral_budget or recon_rows or fold_mean_test:
        raise NotImplementedError("port_fit_fast covers the production call only (no X_test / neutral / recon)")
    t0 = time.perf_counter()
    dev = torch_.device("cuda")
    tm = {}
    fast = H.FAST if fast is None else bool(fast)
    tri = fast and H._tridiag_ok()
    t = time.perf_counter()
    U = m._prep(X.reset_index(drop=True))
    n, d = U.shape
    if task == "regression":
        Y = np.asarray(y, float)[:, None]
    else:
        m.classes_ = np.array(sorted(np.unique(y))) if classes is None else np.asarray(classes)
        Y = _onehot(y, m.classes_)
        if task == "binary":
            Y = Y[:, 1:2]
    Kout = Y.shape[1]
    folds = np.unique(foldid)
    F = len(folds)
    fidx = np.searchsorted(folds, foldid)
    L, w, exact = m._landmarks(U)
    m.L_, m.w_, m.exact_ = L, w, exact
    gams = list(m._gamma_grid(U, L))
    m.grid_ = gams
    tm["prep_landmarks"] = time.perf_counter() - t
    p_est = len(L) + (d if m.linear else 0) + 1
    gg = m.gamma_group or max(1, int(m.gram_gb * 2 ** 30 // (F * p_est * p_est * 8)))
    gg = max(1, min(gg, 16))
    # kernel group: as many gammas as fit kcache_gb (n x M fp64 per gamma); a multiple of the Gram group
    kg = max(1, int(kcache_gb * 2 ** 30 // max(1, n * len(L) * 8)))
    kg = max(gg, (min(kg, 16) // gg) * gg)
    kgroups = [gams[i:i + kg] for i in range(0, len(gams), kg)]
    mu = U.mean(0)
    Lc = U - mu
    allf = list(range(F))
    nl = m.n_lambda
    blocks = [(a0, min(n, a0 + m.block)) for a0 in range(0, n, m.block)]
    rows_v = [[np.flatnonzero(fidx[a0:a1] == v) for (a0, a1) in blocks] for v in allf]
    rec = {}
    preds = {}                                    # g -> {(kind, v, j): list of per-block arrays}
    maps_keep = {}                                # g -> map (T, a_lin, c0), for the predict state
    seen_plain, seen_nest = [], [[] for _ in allf]
    tm.update(kernel=0.0, map=0.0, gram=0.0, select=0.0, predict=0.0)
    for kgrp in kgroups:
        # ---- one kernel pass for the kernel group (cache)
        t = time.perf_counter()
        kf_all = m._weighted_cross(L, w, kgrp)
        cache = [torch_.empty((n, len(L)), dtype=torch.float64, device=kcache_device) for _ in kgrp]
        for (a0, a1) in blocks:
            Kb = kf_all(U[a0:a1])
            for gi in range(len(kgrp)):
                cache[gi][a0:a1] = Kb[gi]
            del Kb
        KLL_all = kf_all(L)
        tm["kernel"] += time.perf_counter() - t
        for s0 in range(0, len(kgrp), gg):
            grp = kgrp[s0:s0 + gg]
            t = time.perf_counter()
            maps = [H._map(KLL_all[s0 + gi].to(dev), Lc, m.linear) for gi in range(len(grp))]
            tm["map"] += time.perf_counter() - t
            t = time.perf_counter()
            Gs = [None] * len(grp)
            for (a0, a1) in blocks:
                fb = torch_.as_tensor(fidx[a0:a1], device=dev)
                Yb = torch_.as_tensor(Y[a0:a1], device=dev)
                for gi in range(len(grp)):
                    Kb = cache[s0 + gi][a0:a1].to(dev)
                    Zb = m._design(Kb, maps[gi], Lc[a0:a1], dev)
                    if Gs[gi] is None:
                        p = Zb.shape[1]
                        Gs[gi] = dict(G=torch_.zeros((F, p, p), dtype=torch.float64, device=dev),
                                      b=torch_.zeros((F, p, Kout), dtype=torch.float64, device=dev),
                                      yy=torch_.zeros(F, dtype=torch.float64, device=dev))
                    for vi in allf:
                        msk = fb == vi
                        if not bool(msk.any()):
                            continue
                        Zv, Yv = Zb[msk], Yb[msk]
                        Gs[gi]["G"][vi] += Zv.T @ Zv
                        Gs[gi]["b"][vi] += Zv.T @ Yv
                        Gs[gi]["yy"][vi] += (Yv * Yv).sum()
            torch_.cuda.synchronize()
            tm["gram"] += time.perf_counter() - t
            for gi, g in enumerate(grp):
                t = time.perf_counter()
                S = Gs[gi]
                qk = maps[gi][0].shape[1]
                lam_ref = _top_eig(S["G"], qk if m.lam_ref == "kernel" else S["G"].shape[1])
                lams = lam_ref * np.logspace(np.log10(m.lam_lo), np.log10(m.lam_hi), nl)
                lt = torch_.as_tensor(lams, device=dev)
                tot = torch_.zeros(nl, dtype=torch.float64, device=dev)
                for v in allf:
                    _, cv = H._path(S, [i for i in allf if i != v], [v], lt, betas=False, tridiag=tri)
                    tot += cv[v]
                jp = int(torch.argmin(tot))
                r = dict(g=g, lams=lams, qk=qk, score_plain=float(tot[jp]) / n, j_plain=jp,
                         curve_plain=(tot / n).cpu().numpy())
                if nested:
                    nest = {v: torch_.zeros(nl, dtype=torch.float64, device=dev) for v in allf}
                    for u in allf:
                        for v in allf:
                            if v <= u:
                                continue
                            _, cv = H._path(S, [i for i in allf if i not in (u, v)], [u, v], lt, betas=False,
                                            tridiag=tri)
                            nest[v] += cv[u]
                            nest[u] += cv[v]
                    r["j_nest"] = [int(torch.argmin(nest[v])) for v in allf]
                    r["score_nest"] = [float(nest[v][r["j_nest"][v]]) for v in allf]
                    if keep_curves:
                        r["curve_nest"] = [nest[v].cpu().numpy() for v in allf]
                    del nest
                # ---- is g still a possible member gamma? (running top-k_top, stable order = grid order on ties)
                seen_plain.append((r["score_plain"], len(seen_plain), g))
                cand = _in_top(seen_plain, g, k_top)
                if nested:
                    for v in allf:
                        seen_nest[v].append((r["score_nest"][v], len(seen_nest[v]), g))
                        cand = cand or _in_top(seen_nest[v], g, k_top)
                r["r34d_candidate"] = bool(cand)
                need = {("all", jp), ("all", min(jp + smooth_steps, nl - 1))}
                for v in allf:
                    need |= {(v, jp), (v, min(jp + smooth_steps, nl - 1))}
                    if nested:
                        jn = r["j_nest"][v]
                        need |= {(v, jn), (v, min(jn + smooth_steps, nl - 1))}
                r["beta"] = {}
                if cand or not prune:
                    for (v, j) in sorted(need, key=str):
                        tr = allf if v == "all" else [i for i in allf if i != v]
                        r["beta"][(v, j)] = H._solve(S, tr, float(lams[j])).cpu()
                    Gall = _fsum(S["G"], allf)
                    try:
                        ev, Qk = torch.linalg.eigh(Gall[:qk, :qk])
                        ev = torch.clamp(ev, min=0.0).flip(0)
                        Qk = Qk.flip(1)
                        r["spec"] = H._spectral(ev, Qk, _fsum(S["b"], allf), qk, lams[jp], S, Gall,
                                                r["beta"][("all", jp)], n)
                        del Qk
                    except Exception as exc:  # noqa: BLE001 - telemetry must never stop a fit
                        ev = torch.clamp(torch.linalg.eigvalsh(Gall[:qk, :qk]), min=0.0)
                        r["spec"] = dict(error=repr(exc)[:200])
                    r["deff_kernel_plain"] = float((ev / (ev + lams[jp])).sum())
                    del Gall
                else:
                    r["spec"] = dict(skipped=True)
                    r["deff_kernel_plain"] = None
                r["rank"] = int(qk)
                rec[g] = r
                tm["select"] += time.perf_counter() - t
                # ---- one-pass predictions of a candidate gamma from the cached blocks
                if onepass and cand:
                    t = time.perf_counter()
                    preds[g] = _predict_cached(cache[s0 + gi], maps[gi], r, need, blocks, rows_v, Lc, dev,
                                               m.linear, torch_)
                    maps_keep[g] = maps[gi]
                    tm["predict"] += time.perf_counter() - t
            Gs = None
            maps = None
            torch_.cuda.empty_cache()
        cache = None
        KLL_all = None
    # ---- choose the members (same code as the engine)
    gl = list(rec)
    order_plain = sorted(gl, key=lambda g: rec[g]["score_plain"])
    if nested:
        order_nest = [sorted(gl, key=lambda g: rec[g]["score_nest"][v]) for v in allf]
    names = [f"r{i + 1}" for i in range(min(k_top, len(gl)))]
    if smooth_steps:
        names.append("r1s")
    spec = {}
    for nm in names:
        rank = 0 if nm == "r1s" else int(nm[1:]) - 1
        sh = smooth_steps if nm == "r1s" else 0
        gt = order_plain[rank]
        jt = min(rec[gt]["j_plain"] + sh, nl - 1)
        sp = dict(test=(gt, jt), plain=[(gt, jt)] * F)
        if nested:
            sp["nested"] = []
            for v in allf:
                gv = order_nest[v][rank]
                sp["nested"].append((gv, min(rec[gv]["j_nest"][v] + sh, nl - 1)))
        spec[nm] = sp
    t = time.perf_counter()
    out = {nm: dict(oof_plain=np.zeros((n, Kout)), oof_nested=np.zeros((n, Kout)) if nested else None,
                    test=None, train_pred=np.zeros((n, Kout))) for nm in spec}
    if not onepass:
        raise NotImplementedError("onepass=False: use the engine port_fit")
    for nm, sp in spec.items():
        jobs = [("test", None) + tuple(sp["test"])]
        for v in allf:
            jobs.append(("plain", v) + tuple(sp["plain"][v]))
            if nested:
                jobs.append(("nested", v) + tuple(sp["nested"][v]))
        for kind, v, g, j in jobs:
            key = ("all", j) if kind == "test" else (v, j)
            if g not in preds or key not in preds[g]:
                raise RuntimeError(f"r34d: no cached prediction for {g} {key} (candidate rule broken)")
            P = preds[g][key]
            for bi, (a0, a1) in enumerate(blocks):
                if kind == "test":
                    out[nm]["train_pred"][a0:a1] = P[bi]
                else:
                    ii = rows_v[v][bi]
                    if not ii.size:
                        continue
                    out[nm]["oof_plain" if kind == "plain" else "oof_nested"][a0 + ii] = P[bi]
    tm["assemble"] = time.perf_counter() - t
    for nm, sp in spec.items():
        gt, jt = sp["test"]
        out[nm].update(g_test=gt, lam_test=float(rec[gt]["lams"][jt]), j_test=jt,
                       lam_edge=jt in (0, nl - 1), g_edge=len(gl) > 1 and gt in (gl[0], gl[-1]),
                       choices_nested=None if not nested else [(g, float(rec[g]["lams"][j])) for g, j in sp["nested"]],
                       deff_kernel=rec[gt]["deff_kernel_plain"] if sp["test"][1] == rec[gt]["j_plain"] else None)
    info = dict(n=n, d=d, F=F, M=int(m.M), n_landmarks=int(len(L)), exact=bool(exact), grid=[H._gkey(g) for g in gl],
                cv_plain={str(H._gkey(g)): rec[g]["score_plain"] for g in gl},
                cv_nest={str(H._gkey(g)): rec[g]["score_nest"] for g in gl} if nested else None,
                rank={str(H._gkey(g)): rec[g]["rank"] for g in gl},
                spectral={str(H._gkey(g)): rec[g].get("spec") for g in gl},
                timing={k: round(v, 3) for k, v in tm.items()}, seconds=round(time.perf_counter() - t0, 3),
                nested=nested, kinds=list(getattr(m, "kinds_", [])), fast=fast, tridiag=tri,
                neutral=dict(reason="off"), r34d=dict(kg=kg, gg=gg, n_kernel_groups=len(kgroups),
                                                      n_candidates=len(preds), prune=prune))
    m.mu_ = mu
    m._r34d_maps = maps_keep
    if keep_curves:
        info["rec"] = rec
    else:
        for g in rec:
            rec[g].pop("beta", None)
    return dict(members=out, info=info, spec={k: {kk: (vv if kk == "test" else list(vv)) for kk, vv in s.items()}
                                              for k, s in spec.items()})


def _in_top(seen, g, k):
    """True when g is in the first k of `seen` sorted by (score, arrival). sorted() in the engine is stable over
    the grid order, which is the arrival order here."""
    top = sorted(seen, key=lambda s: (s[0], s[1]))[:k]
    return any(s[2] == g for s in top)


def _predict_cached(Kc, mp, r, need, blocks, rows_v, Lc, dev, linear, torch_):
    """Predictions of one gamma for every key it may serve: ("all", j) on all rows; (v, j) on the rows of fold v.
    Same block loop and the same _pred_folded calls as the engine's predict pass."""
    from halmodel import har_nys_port as H
    folded = {}
    out = {}
    for key in sorted(need, key=str):
        if key not in r["beta"]:
            continue
        folded[key] = H._fold_beta(mp, r["beta"][key].to(dev), linear)
        out[key] = []
    for bi, (a0, a1) in enumerate(blocks):
        Kb = Kc[a0:a1].to(dev)
        Lcb = torch_.as_tensor(Lc[a0:a1], device=dev)
        for key in out:
            if key[0] == "all":
                out[key].append(H._pred_folded(Kb, Lcb, folded[key]).cpu().numpy())
            else:
                ii = rows_v[key[0]][bi]
                if not ii.size:
                    out[key].append(None)
                    continue
                it = torch_.as_tensor(ii, device=dev)
                out[key].append(H._pred_folded(Kb[it], Lcb[it], folded[key]).cpu().numpy())
    return out


# ================================================================================================= member fit (CMember)
def cmember_fit(name, M, X, y, foldid, impl="ref", seed=0, nested=None, gram_gb=None, **kw):
    """harfinal CMember.fit (regression, fixed rung M = min(M, U); CMember26 rule) on the shim.
    impl "ref": engine port_fit + the CMember predict-state code (map recomputed).
    impl "fast": port_fit_fast + the kept map. Returns (oof, parts, info, seconds, timing)."""
    if GPU:
        from halmodel import har_nys_port as H
    else:
        H = cpu_shim()
    from harfinal.members import C_CFGS, C_GRAM_GB, NESTED_MAX_N
    t0 = time.perf_counter()
    nested = (len(y) <= NESTED_MAX_N) if nested is None else bool(nested)
    U0 = int(len(X.drop_duplicates()))
    Mf = int(min(U0, M))
    m = H.make_model(C_CFGS[name], M=Mf, gram_gb=C_GRAM_GB if gram_gb is None else gram_gb, seed=seed)
    args = dict(X_test=None, task="regression", classes=None, k_top=1, smooth_steps=0, nested=nested,
                fold_mean_test=False, fast=None, recon_rows=0, neutral_budget=0, keep_curves=True)
    if impl == "ref":
        res = H.port_fit(m, X, y, foldid, **args)
    else:
        res = port_fit_fast(m, X, y, foldid, **args, **kw)
    t_port = time.perf_counter() - t0
    mb = res["members"]["r1"]
    oof = (mb["oof_nested"] if nested else mb["oof_plain"])[..., 0]
    rec, spec = res["info"]["rec"], res["spec"]["r1"]
    g, j = spec["test"]
    keys = [(g, ("all", j))]
    dev = H.torch.device("cuda")
    t = time.perf_counter()
    U = m._u(m.prep_.transform(X.reset_index(drop=True)))
    Lc = U - m.mu_
    parts, maps = [], {}
    for g, key in keys:
        if g not in maps:
            if impl != "ref" and g in getattr(m, "_r34d_maps", {}):
                maps[g] = m._r34d_maps[g]
            else:
                kf = m._weighted_cross(m.L_, m.w_, [g])
                maps[g] = H._map(kf(m.L_)[0], Lc, m.linear)
        wk, wl, wc = H._fold_beta(maps[g], rec[g]["beta"][key].to(dev), m.linear)
        parts.append((g, wk.cpu().numpy(), None if wl is None else wl.cpu().numpy(), wc.cpu().numpy()))
    t_state = time.perf_counter() - t
    timing = dict(res["info"]["timing"], member_state=round(t_state, 3))
    info = dict(g=H._gkey(mb["g_test"]), lam=float(mb["lam_test"]), j=int(mb["j_test"]),
                choices_nested=mb["choices_nested"], nested=nested, M=Mf, n_landmarks=int(len(m.L_)),
                exact=bool(m.exact_), r34d=res["info"].get("r34d"))
    return oof, parts, info, time.perf_counter() - t0, timing


# ================================================================================================= equivalence run
def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    s = max(float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b))) / s


def _sub(d, n, seed=0):
    """Row subsample of the dev training rows (stratified by fold id; fold ids kept)."""
    import pandas as pd
    X, y, f = d["X"], np.asarray(d["y"], float), np.asarray(d["foldid"])
    if n >= len(y):
        return X.reset_index(drop=True), y, f
    rng = np.random.default_rng(seed)
    idx = np.sort(np.concatenate([rng.permutation(np.flatnonzero(f == v))[:n // len(np.unique(f))]
                                  for v in np.unique(f)]))
    return pd.DataFrame(X).iloc[idx].reset_index(drop=True), y[idx], f[idx]


def free_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:  # noqa: BLE001
        return float("nan")


def cmd_equiv(a):
    os.makedirs(OUT, exist_ok=True)
    fr = free_ram_gb()
    if fr == fr and fr < 4.0:
        log(f"free RAM {fr:.1f} GB < 4 GB: skip")
        return
    d = pickle.load(open(os.path.join(INPUTS, f"{a.task}_{a.split}.pkl"), "rb"))
    for bad in ("yt", "y_test", "y_dev_test"):
        assert bad not in d, f"leakage: {bad}"
    X, y, f = _sub(d, a.n)
    del d
    nested = None if a.nested == "auto" else a.nested == "yes"
    try:
        import psutil
        proc = psutil.Process()
    except Exception:  # noqa: BLE001
        proc = None
    for name in a.members:
        row = dict(task=a.task, split=a.split, n=len(y), d=int(X.shape[1]), M=a.M, member=name,
                   threads=torch.get_num_threads(), kcache_gb=a.kcache_gb, gram_gb=a.gram_gb)
        res = {}
        for impl in a.order:
            kw = {} if impl == "ref" else dict(kcache_gb=a.kcache_gb, prune=(impl == "fast_prune"))
            KERNEL_CALLS.update(rows=0, calls=0)
            oof, parts, info, sec, tmg = cmember_fit(name, a.M, X, y, f, impl="ref" if impl == "ref" else "fast",
                                                     nested=nested, gram_gb=a.gram_gb, **kw)
            res[impl] = (oof, parts, info)
            row[f"{impl}_s"] = round(sec, 3)
            row[f"{impl}_timing"] = tmg
            row[f"{impl}_kernel_calls"] = dict(KERNEL_CALLS)
            row[f"{impl}_choice"] = dict(g=info["g"], lam=info["lam"], j=info["j"])
            row["nested"] = info["nested"]
            row["n_landmarks"] = info["n_landmarks"]
            if info.get("r34d"):
                row[f"{impl}_r34d"] = info["r34d"]
            if proc is not None:
                row["rss_gb"] = round(proc.memory_info().rss / 2 ** 30, 3)
            log(name, impl, f"{sec:.2f} s", tmg, dict(KERNEL_CALLS))
        o0, p0, i0 = res["ref"]
        for impl in a.order:
            if impl == "ref":
                continue
            o1, p1, i1 = res[impl]
            same = (i1["g"] == i0["g"] and i1["lam"] == i0["lam"] and i1["choices_nested"] == i0["choices_nested"])
            row[f"{impl}_same_choices"] = bool(same)
            row[f"{impl}_oof_rel"] = _rel(o1, o0)
            row[f"{impl}_wk_rel"] = max(_rel(x[1], z[1]) for x, z in zip(p1, p0))
            row[f"{impl}_wl_rel"] = max((_rel(x[2], z[2]) for x, z in zip(p1, p0) if z[2] is not None), default=0.0)
            row[f"{impl}_wc_rel"] = max(_rel(x[3], z[3]) for x, z in zip(p1, p0))
            row[f"{impl}_speedup"] = round(row["ref_s"] / max(row[f"{impl}_s"], 1e-9), 3)
            log(name, impl, "same choices", same, "oof rel", row[f"{impl}_oof_rel"], "speedup", row[f"{impl}_speedup"])
        with open(os.path.join(OUT, a.out), "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("equiv")
    s.add_argument("--task", default="physiochemical_protein")
    s.add_argument("--split", default="d2_0")
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--M", type=int, default=256)
    s.add_argument("--members", nargs="+", default=["E7", "E6", "E4"])
    s.add_argument("--nested", default="auto", choices=["auto", "yes", "no"])
    s.add_argument("--kcache_gb", type=float, default=1.0)
    s.add_argument("--order", nargs="+", default=["ref", "fast", "fast_prune"])
    s.add_argument("--out", default="equiv.jsonl")
    # gram_gb 1e-6 gives 1 gamma per Gram group: the production regime at M >= 4096 (C_GRAM_GB 0.8, p ~ 4100).
    s.add_argument("--gram_gb", type=float, default=1e-6)
    a = ap.parse_args()
    {"equiv": cmd_equiv}[a.cmd](a)


if __name__ == "__main__":
    main()
