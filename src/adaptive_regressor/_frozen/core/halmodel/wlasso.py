"""Exact weighted LASSO on a working set of explicit columns.

Problem (free intercept b):
    min_{b, beta} (1/(2n)) sum_i w_i (z_i - b - h_i beta)^2 + lam * sum_j |beta_j|.

Method:
  1. Center each column and z with the weighted mean. Then b = zbar - hbar beta.
  2. Scale each column to unit weighted RMS (sd_j). The penalty of the scaled coefficient is
     lam / sd_j. This lowers the condition number of the Gram matrix.
  3. Solve on the Gram matrix with the primal active-set method of hal_e2e/solver.py (our v2
     solver). We adapt it to a per-column penalty lam_j. Cholesky factor of the active block,
     one new row on entry, Givens rotations on exit, one step of iterative refinement.
  4. Polish: we compute the gradient from the explicit residual (not from the Gram), and we
     correct the active coefficients with Newton steps on the active block. This removes the
     rounding error of the Gram matrix.
"""
import numpy as np
from numba import njit

from ._paths import add_solver_paths

add_solver_paths()
from hal_e2e.solver import _bwd, _drop_row, _fwd  # noqa: E402


@njit(cache=True)
def _active_set_pf(G, c, beta, lamv, tol, max_iter, dep_tol):
    """Primal active-set LASSO with per-column penalty lamv (adapted from hal_e2e.solver._active_set).

    beta is the warm start; it is changed in place. A column with lamv = inf never enters.
    Returns (iterations, max relative KKT violation on the columns).
    """
    W = G.shape[0]
    L = np.zeros((W, W))
    A = np.empty(W, dtype=np.int64)
    s = np.empty(W)
    inA = np.zeros(W, dtype=np.bool_)
    m = 0
    g = np.empty(W)
    l = np.empty(W)
    w = np.empty(W)
    z = np.empty(W)
    rhs = np.empty(W)
    tmp = np.empty(W)
    q = np.empty(W)
    for j in range(W):
        if beta[j] == 0.0 or not np.isfinite(lamv[j]):
            beta[j] = 0.0
            continue
        for a in range(m):
            g[a] = G[A[a], j]
        _fwd(L, m, g, l)
        d2 = G[j, j]
        for a in range(m):
            d2 -= l[a] * l[a]
        if d2 <= dep_tol * G[j, j] or G[j, j] <= 0.0:
            beta[j] = 0.0
            continue
        for a in range(m):
            L[m, a] = l[a]
        L[m, m] = np.sqrt(d2)
        A[m] = j
        s[m] = 1.0 if beta[j] > 0 else -1.0
        inA[j] = True
        m += 1
    banned = np.zeros(W, dtype=np.bool_)
    nin = np.zeros(W, dtype=np.int64)            # entries per column (anti-cycling)
    last_in = -1
    viol = 0.0
    it = 0
    while it < max_iter:
        it += 1
        if m > 0:
            for a in range(m):
                rhs[a] = c[A[a]] - lamv[A[a]] * s[a]
            _fwd(L, m, rhs, tmp)
            _bwd(L, m, tmp, z)
            for a in range(m):
                t = rhs[a]
                for b in range(m):
                    t -= G[A[a], A[b]] * z[b]
                tmp[a] = t
            _fwd(L, m, tmp, w)
            _bwd(L, m, w, tmp)
            for a in range(m):
                z[a] += tmp[a]
            tmin = 1.0
            kmin = -1
            for a in range(m):
                if z[a] * s[a] <= 0.0:
                    b0 = beta[A[a]]
                    den = b0 - z[a]
                    t = b0 / den if den != 0.0 else 0.0
                    if t < tmin:
                        tmin = t
                        kmin = a
            if kmin >= 0:
                for a in range(m):
                    j = A[a]
                    beta[j] = beta[j] + tmin * (z[a] - beta[j])
                jd = A[kmin]
                if jd == last_in and tmin <= 0.0:
                    banned[jd] = True
                beta[jd] = 0.0
                inA[jd] = False
                _drop_row(L, m, kmin)
                for a in range(kmin, m - 1):
                    A[a] = A[a + 1]
                    s[a] = s[a + 1]
                m -= 1
                continue
            for a in range(m):
                beta[A[a]] = z[a]
        for j in range(W):
            q[j] = c[j]
        for a in range(m):
            ja = A[a]
            bj = beta[ja]
            for j in range(W):
                q[j] -= G[ja, j] * bj
        viol = 0.0
        for a in range(m):
            v = abs(q[A[a]] - lamv[A[a]] * s[a]) / lamv[A[a]]
            if v > viol:
                viol = v
        jbest = -1
        rbest = 1.0 + tol
        for j in range(W):
            if inA[j] or G[j, j] <= 0.0 or not np.isfinite(lamv[j]):
                continue
            r = abs(q[j]) / lamv[j]
            if r - 1.0 > viol:
                viol = r - 1.0
            if r > rbest and not banned[j]:
                rbest = r
                jbest = j
        if jbest < 0:
            break
        sg = 1.0 if q[jbest] > 0 else -1.0
        for a in range(m):
            g[a] = G[A[a], jbest]
        _fwd(L, m, g, l)
        d2 = G[jbest, jbest]
        for a in range(m):
            d2 -= l[a] * l[a]
        if d2 > dep_tol * G[jbest, jbest]:
            for a in range(m):
                L[m, a] = l[a]
            L[m, m] = np.sqrt(d2)
            A[m] = jbest
            s[m] = sg
            inA[jbest] = True
            beta[jbest] = 0.0
            last_in = jbest
            nin[jbest] += 1
            if nin[jbest] > 6:
                banned[jbest] = True         # anti-cycling: the column entered too often
            m += 1
            continue
        # dependent column: move along the null direction until an active coefficient reaches 0.
        # With per-column penalties this lowers the objective only when the rate is negative.
        _bwd(L, m, l, w)
        rate = -lamv[jbest]
        for a in range(m):
            rate += sg * w[a] * s[a] * lamv[A[a]]
        if rate <= 1e-12 * lamv[jbest]:
            banned[jbest] = True
            continue
        tbest = 1e300
        kbest = -1
        for a in range(m):
            dlt = sg * w[a]
            b0 = beta[A[a]]
            if dlt != 0.0 and b0 * dlt > 0.0:
                t = b0 / dlt
                if t < tbest:
                    tbest = t
                    kbest = a
        if kbest < 0:
            banned[jbest] = True
            continue
        for a in range(m):
            beta[A[a]] -= tbest * sg * w[a]
        beta[jbest] = sg * tbest
        jd = A[kbest]
        beta[jd] = 0.0
        inA[jd] = False
        _drop_row(L, m, kbest)
        for a in range(kbest, m - 1):
            A[a] = A[a + 1]
            s[a] = s[a + 1]
        m -= 1
        for a in range(m):
            g[a] = G[A[a], jbest]
        _fwd(L, m, g, l)
        d2 = G[jbest, jbest]
        for a in range(m):
            d2 -= l[a] * l[a]
        if d2 > dep_tol * G[jbest, jbest]:
            for a in range(m):
                L[m, a] = l[a]
            L[m, m] = np.sqrt(d2)
            A[m] = jbest
            s[m] = sg
            inA[jbest] = True
            m += 1
        else:
            beta[jbest] = 0.0
            banned[jbest] = True
    return it, viol


# Round 19 stream S, TIER 2 (fp32): the working-set Gram on the GPU in float32 when k >= min_k.
# The active-set path then runs on a float32-accurate Gram; the explicit-residual polish below and the
# float64 KKT certificate of path.py keep the returned solution certified. Off by default.
GRAM = {"gpu": False, "min_k": 256, "fails": 0}


def _gram(Hw, n):
    k = Hw.shape[1]
    if GRAM["gpu"] and k >= GRAM["min_k"] and GRAM["fails"] < 3:
        try:
            import torch
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = False
                A = torch.from_numpy(np.ascontiguousarray(Hw, dtype=np.float32)).cuda()
                G = (A.T @ A).double().cpu().numpy() / n
                G = 0.5 * (G + G.T)
                if np.all(np.isfinite(G)):
                    return G
        except Exception:                          # fp64 CPU fallback
            GRAM["fails"] += 1
    return Hw.T @ Hw / n


def wlasso(H, z, w, lam, beta0=None, tol=1e-11, polish=3, dep_tol=1e-11):
    """Solve the weighted LASSO on the columns of H (n x k). Returns (b, beta, info).

    info: grad (k,) = H^T W r / n from the explicit residual, eq_gap, ws_ratio (max |g_j| / lam
    outside the support) and the number of active-set iterations.
    """
    n, k = H.shape
    sw = float(w.sum())
    zbar = float(w @ z) / sw
    if k == 0:
        r = z - zbar
        return zbar, np.zeros(0), dict(grad=np.zeros(0), eq_gap=0.0, ws_ratio=0.0, iters=0)
    hbar = (w @ H) / sw
    Hc = H - hbar
    sd = np.sqrt((w @ (Hc * Hc)) / n)
    scale_ok = sd > 1e-12 * np.maximum(1.0, np.abs(H).max(0))
    sdx = np.where(scale_ok, sd, 1.0)
    Hs = Hc / sdx
    sqw = np.sqrt(w)
    Hw = Hs * sqw[:, None]
    G = _gram(Hw, n) if GRAM["gpu"] else Hw.T @ Hw / n
    zc = z - zbar
    c = Hs.T @ (w * zc) / n
    lamv = np.where(scale_ok, lam / sdx, np.inf)
    bs = np.zeros(k) if beta0 is None else np.where(scale_ok, beta0 * sdx, 0.0)
    it, _ = _active_set_pf(G, c, bs, lamv, tol, 20 * k + 2000, dep_tol)
    beta = bs / sdx
    # polish with the explicit residual
    for _ in range(polish):
        r = zc - Hc @ beta
        grad = Hc.T @ (w * r) / n
        act = np.flatnonzero(beta != 0.0)
        if act.size == 0:
            break
        sg = np.sign(beta[act])
        e = grad[act] - lam * sg
        if np.max(np.abs(e)) <= 1e-14 * lam:
            break
        GA = (Hc[:, act] * w[:, None]).T @ Hc[:, act] / n
        try:
            d = np.linalg.solve(GA, e)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(GA, e, rcond=None)[0]
        nb = beta[act] + d
        if np.any(nb * sg <= 0.0):
            break
        beta[act] = nb
    r = zc - Hc @ beta
    grad = Hc.T @ (w * r) / n
    b = zbar - float(hbar @ beta)
    act = beta != 0.0
    eq = float(np.max(np.abs(grad[act] - lam * np.sign(beta[act])))) / lam if act.any() else 0.0
    out = np.abs(grad[~act]).max() / lam if (~act).any() else 0.0
    if (out > 1.0 + 1e-10 or eq > 1e-10) and dep_tol > 1e-14:
        # A near-dependent column was refused. Solve again from this point with a smaller dependence test.
        return wlasso(H, z, w, lam, beta, tol=tol, polish=polish, dep_tol=1e-14)
    return b, beta, dict(grad=grad, eq_gap=eq, ws_ratio=float(out), iters=int(it))
