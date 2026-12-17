"""Round 28, stream B: opt-in robust coefficient solve and a fast singularity precheck for the NysHAR engine.

Failure (report/round28_B_stability.md). runs/r26_common.act_c -> harfinal.members.CMember.fit -> har_nys_port.port_fit
-> har_nys_port._solve: (G_T + lam I) beta = b_T by Cholesky, then torch.linalg.solve (LU) raised "singular". This
path does not use halmodel/nys_solve15.py.
Cause 1 (the crash). lam_ref = har_nys._top_eig(...) uses power iteration when q > 6000. Its torch.linalg.norm(w) is
sqrt(sum w^2) without scaling. With the s0 kernel at d 81 and gamma >= 100 the Gram scale is > 1e154, w^2 overflows,
lam_ref = NaN, the whole lambda grid is NaN, and the solve gets G_T + NaN I. Fix: top_eig_guarded (below).
Cause 2 (latent; accuracy). At M = U (exact mode: all unique rows are landmarks) a CV train set holds fewer distinct
rows than design columns (superconductivity d0_0: 5725 distinct train rows, p = 7156 + 81 + 1 = 7238; the inner folds
keep copy rows together). Z_T then has rank <= U_T < p, so G_T = Z_T^T Z_T has an exact null space of dimension
p - U_T (1513 here; 82 even for the all-rows fit). Only lam keeps G_T + lam I positive definite there. At small lam the
computed system can be indefinite (Cholesky fails), and where Cholesky still succeeds, the null-space components of
beta are rounding noise / lam (they change the predictions of rows that are not in the train set). Fix: solve28.

top_eig_guarded(Gf, q): the engine value when it is finite (bit for bit), else top_eig28 (same algorithm, overflow-safe
norm by exact power-of-two scaling).

solve28(S, train, lam) (same signature as har_nys_port._solve):
  mode "fallback" (default):
    1. the engine Cholesky. If it succeeds, the result is the engine result, bit for bit.
    2. else the range solve (below).
  mode "range": always the range solve (more accurate at small lam than the engine; changes the engine numbers).
Range solve. eigh of G_T (lam not added). A computed eigenvalue of a PSD matrix is exact to +- c u ||G_T||, so the
most negative eigenvalue measures the rounding noise. thr = max(noise_mult x |e_min|, p u e_max). Directions with
e <= thr are the null space: the exact right-hand side b_T = Z_T^T y has no component there, so the exact ridge solution
has 0 there. beta = Q_r diag(1 / (e_r + lam)) Q_r^T b_T over e_r > thr. LOG records n_null and the gap (smallest kept
eigenvalue / thr); a small gap (< GAP_WARN) means genuine directions are at the noise level (then the result is the
ridge solution with those directions removed, and the log says so).
The fix is opt-in: install() / with installed(): patches har_nys_port._top_eig and har_nys_port._solve in this
process only. Off = the frozen engine, unchanged.

precheck(X, foldid, M, m=None): 7 ms (raw rows) to 0.2 s (engine transform). overflow_risk: s0 member, M_eff > 6000
and estimated log10 lam_ref > 150. null_space_risk: M_eff + n_lin + 1 > min distinct train rows. The runner can
install the fix for that action, or skip it.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np
import torch

LOG: list = []
CTX = dict(mode="fallback", noise_mult=10.0)
GAP_WARN = 1e3
OVERFLOW_LOG10 = 150.0          # torch.linalg.norm(w) overflows at ||w|| ~ 1.3e154; 4 decades of margin

_ENGINE_SOLVE = None
_ENGINE_TOP = None


def _engine():
    from . import har_nys_port as HP
    return HP


def _norm_safe(x):
    """||x||_2 without overflow: x is scaled by a power of two first (exact), so the value equals torch.linalg.norm(x)
    whenever that one is finite."""
    import math
    m = float(x.abs().max())
    if m == 0.0 or not math.isfinite(m):
        return torch.linalg.norm(x)
    s = 2.0 ** math.floor(math.log2(m))
    return torch.linalg.norm(x / s) * s


def top_eig28(Gf, q, exact_max=6000, iters=300):
    """halmodel.har_nys._top_eig with the overflow-safe norm (same algorithm, same generator, same stop rule).
    The engine version computes torch.linalg.norm(w) = sqrt(sum w^2); with kernel values > ~1e154 (s0 kernel, d 81,
    gamma >= 100) w^2 overflows, lam_ref becomes NaN and so does the whole lambda grid."""
    if q <= exact_max:
        return float(torch.linalg.eigvalsh(Gf.sum(0)[:q, :q])[-1])
    g = torch.Generator(device=Gf.device)
    g.manual_seed(0)
    v = torch.randn(q, dtype=Gf.dtype, device=Gf.device, generator=g)
    v /= _norm_safe(v)
    lam = 0.0
    for _ in range(iters):
        w = torch.zeros_like(v)
        for i in range(Gf.shape[0]):
            w += Gf[i, :q, :q] @ v
        lam_new = float(v @ w)
        v = w / _norm_safe(w)
        if abs(lam_new - lam) <= 1e-9 * abs(lam_new):
            break
        lam = lam_new
    return lam_new


def top_eig_guarded(Gf, q, exact_max=6000, iters=300):
    """Drop-in for har_nys_port._top_eig: the engine value when it is finite (bit for bit), else top_eig28."""
    import math
    lam = _ENGINE_TOP(Gf, q, exact_max, iters) if _ENGINE_TOP is not None else float("nan")
    if math.isfinite(lam):
        return lam
    lam2 = top_eig28(Gf, q, exact_max, iters)
    LOG.append(dict(kind="lam_ref_overflow", engine=repr(lam), safe=lam2, q=int(q)))
    return lam2


def range_solve(G, b, lam, noise_mult=10.0):
    """Range-restricted ridge solve of (G + lam I) beta = b for a PSD G with a null space. Returns (beta, info)."""
    e, Q = torch.linalg.eigh(G)
    emax = float(e[-1])
    u = float(torch.finfo(G.dtype).eps)
    thr = max(noise_mult * max(-float(e[0]), 0.0), G.shape[0] * u * max(emax, 0.0))
    keep = e > thr
    Qr = Q[:, keep]
    x = Qr @ ((Qr.T @ b) / (e[keep] + lam)[:, None])
    kept_min = float(e[keep][0]) if bool(keep.any()) else float("nan")
    gap = kept_min / thr if thr > 0 else float("inf")
    return x, dict(n_null=int((~keep).sum()), e_max=emax, e_min=float(e[0]), thr_rel=thr / emax if emax > 0 else None,
                   gap=gap, gap_warn=bool(gap < GAP_WARN), n_neg=int((e < 0).sum()))


def solve28(S, train, lam):
    """Drop-in for har_nys_port._solve. Mode "fallback": branch 1 = the engine Cholesky, unchanged."""
    from .har_nys import _fsum
    Gtr = _fsum(S["G"], train)
    btr = _fsum(S["b"], train)
    if CTX["mode"] != "range":
        Gtr.diagonal().add_(lam)
        Lc, info = torch.linalg.cholesky_ex(Gtr)
        if int(info) == 0:
            out = torch.cholesky_solve(btr, Lc)
            del Gtr, Lc
            return out
        del Lc
        Gtr = _fsum(S["G"], train)                               # fresh copy (no lam: exact G_T)
    t0 = time.perf_counter()
    rec = dict(lam=float(lam), mode=CTX["mode"], p=int(Gtr.shape[0]),
               train=list(train) if not isinstance(train, str) else train)
    x, inf = range_solve(Gtr, btr, lam, CTX["noise_mult"])
    del Gtr
    rec.update(kind="range_eigh", **inf)
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    rec["finite"] = bool(torch.isfinite(x).all())
    LOG.append(rec)
    return x


def install(mode="fallback"):
    """Patch har_nys_port._top_eig (overflow guard) and har_nys_port._solve in this process. Returns an uninstall
    function."""
    global _ENGINE_SOLVE, _ENGINE_TOP
    HP = _engine()
    if _ENGINE_SOLVE is None:
        _ENGINE_SOLVE, _ENGINE_TOP = HP._solve, HP._top_eig
    CTX["mode"] = mode
    HP._solve, HP._top_eig = solve28, top_eig_guarded

    def uninstall():
        HP._solve, HP._top_eig = _ENGINE_SOLVE, _ENGINE_TOP
        CTX["mode"] = "fallback"
    return uninstall


@contextlib.contextmanager
def installed(mode="fallback"):
    un = install(mode)
    try:
        yield LOG
    finally:
        un()


# ------------------------------------------------------------------------------------------------ precheck
def precheck(X, foldid, M, m=None, n_lin=None):
    """Fast risk test before a kernel fit. X: training frame; foldid: inner fold ids; M: landmark count of the action;
    m: an engine model (make_model ...) to count distinct rows after its transform (else raw rows); n_lin: number of
    linear-block columns (default: X.shape[1] if m is None, else the transformed width; 0 if the member has no
    linear block). Returns dict(risk, M_eff, n_unique, min_distinct_train, p, null_dim, seconds)."""
    t0 = time.perf_counter()
    if m is not None:
        Xr = X.reset_index(drop=True)
        U = m._u(m.prep_.transform(Xr)) if hasattr(m, "prep_") else m._prep(Xr)
        _, inv = np.unique(U, axis=0, return_inverse=True)
        width = U.shape[1]
    else:
        import pandas as pd
        h = pd.util.hash_pandas_object(X.reset_index(drop=True), index=False).to_numpy()
        _, inv = np.unique(h, return_inverse=True)
        width = X.shape[1]
    inv = np.asarray(inv).ravel()
    n_unique = int(inv.max()) + 1
    folds = np.unique(foldid)
    fidx = np.searchsorted(folds, np.asarray(foldid))
    pres = np.zeros((len(folds), n_unique), bool)
    pres[fidx, inv] = True
    counts = [int(pres[[u for u in range(len(folds)) if u != v]].any(0).sum()) for v in range(len(folds))]
    M_eff = int(min(M, n_unique))
    nl = width if n_lin is None else int(n_lin)
    p = M_eff + nl + 1
    min_tr = min(counts)
    # lam_ref overflow (the cause of the round-27 crash): the engine uses power iteration when q > 6000, and its
    # torch.linalg.norm overflows when lam_ref > ~1.3e154. s0 kernel: lam_ref ~ n x max PW = n (1 + gamma_max)^d.
    log10_lam_ref = None
    if m is not None and getattr(m, "family", None) == "s0" and hasattr(m, "_log_pw_max"):
        gams = list(m._gamma_grid(U, U[:1]))
        if gams:
            log10_lam_ref = float(np.log10(len(inv)) + max(m._log_pw_max(g, U.shape[1]) for g in gams) / np.log(10.0))
    overflow = bool(M_eff > 6000 and log10_lam_ref is not None and log10_lam_ref > OVERFLOW_LOG10)
    return dict(risk=bool(p > min_tr or overflow), overflow_risk=overflow, log10_lam_ref_est=log10_lam_ref,
                null_space_risk=bool(p > min_tr), M_eff=M_eff, n_unique=n_unique,
                exact_mode=bool(M_eff == n_unique), min_distinct_train=min_tr, p=p, null_dim=int(max(0, p - min_tr)),
                null_dim_kernel=int(max(0, M_eff - min_tr)), seconds=round(time.perf_counter() - t0, 4))
