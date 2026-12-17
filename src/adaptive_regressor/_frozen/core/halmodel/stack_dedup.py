r"""Round 14, stream B: duplicate-invariant front end for the frozen stack (v14 candidate; `cur` is unchanged).

Audit finding (report/round14_B.md): exact copies, column order and member scale change the frozen stacks through
the OPTIMIZER, not through the model. The model only depends on the sum of the weights of identical columns (and,
for the logit / softmax stacks, on w_m * scale_m). The L2 terms are 1e-6 and do not explain the moves. The moves come from:
  - binary `fit_logit_stack`: L-BFGS-B with the scipy default stopping (ftol 2.2e-9, gtol 1e-5) on a problem with
    a flat (singular) direction; the stop point depends on the start, the order and the copies;
  - multiclass `fit_softmax_stack`: one global sd (fixed by stack_norm in v13) plus the same stopping rule;
  - regression `fit_convex` (SLSQP, ftol 1e-14, 2 starts + vertex): fitted values are unique and the solver is
    tight, so copies change the prediction only at round-off.
Fix (smallest first):
  1. `dedup_groups`: find exact / numerically identical columns on the TRAINING OOF only. Scale-free stacks (logit,
     softmax) compare standardized columns (so c * z is a twin of z); the convex NNLS compares raw columns.
     Fit on one representative per group; split its weight over the group (prediction unchanged; weights stay >= 0).
  2. Tight stopping: the SAME objectives with gtol 1e-10, ftol 1e-15, maxiter 20000 (conditioning of the stop rule).
Every map is affine in the member scores with weights >= 0, so the stack stays an exact sum of named components.
"""
from __future__ import annotations

import math

import numpy as np

TIGHT = dict(maxiter=20000, ftol=1e-15, gtol=1e-10, maxcor=30)


def _std_cols(Z, kind):
    """Columns as comparable vectors. kind 'raw' (regression), 'std' (binary: column / rms), 'mc' (multiclass: center
    across classes, then / rms per member; Z (n, M, K)). Twins = positive multiples (c * z, c > 0)."""
    s = _scales(Z, kind) + 1e-300
    if kind == "mc":
        C = Z - Z.mean(axis=2, keepdims=True)
        return (C / s[None, :, None]).transpose(1, 0, 2).reshape(Z.shape[1], -1)
    if kind == "std":
        return (Z / s).T
    return np.asarray(Z, float).T


def dedup_groups(Z, kind, tol=1e-9):
    """Groups of identical columns (list of index lists, first index = representative), by max abs difference of
    the comparable vectors <= tol * max(1, scale). O(M^2 n); M <= ~40 in our pools."""
    V = _std_cols(np.asarray(Z, float), kind)
    M = V.shape[0]
    scale = max(1.0, float(np.max(np.abs(V))) if V.size else 1.0)
    rep = [-1] * M
    groups = []
    for i in range(M):
        if rep[i] >= 0:
            continue
        g = [i]
        rep[i] = i
        for j in range(i + 1, M):
            if rep[j] < 0 and float(np.max(np.abs(V[i] - V[j]))) <= tol * scale:
                g.append(j)
                rep[j] = i
        groups.append(g)
    return groups


def _scales(Z, kind):
    """Positive scale per column (root mean square; no centering, so a twin is c * z with c > 0 and the intercept
    needs no change)."""
    if kind == "mc":
        C = Z - Z.mean(axis=2, keepdims=True)          # softmax-invariant centering is part of the model
        return np.sqrt((C ** 2).mean(axis=(0, 2)))
    if kind == "std":
        return np.sqrt((Z ** 2).mean(0))
    return np.ones(Z.shape[1])


def expand(w_rep, groups, Z, kind):
    """Weights of the representatives -> weights of all columns. Each group shares its representative's
    contribution equally: w_j = w_rep * (s_rep / s_j) / |g| (s = column scale; 1 for raw). Same prediction."""
    s = _scales(np.asarray(Z, float), kind)
    M = sum(len(g) for g in groups)
    w = np.zeros(M)
    for wr, g in zip(w_rep, groups):
        for j in g:
            w[j] = wr * (s[g[0]] / s[j] if s[j] > 0 else 1.0) / len(g)
    return w


def fit_logit_stack_tight(Z, y, l2=1e-6, options=None):
    """runs/r7_interp_stack.fit_logit_stack with tight L-BFGS-B stopping. Returns (b0, w, res)."""
    from scipy.optimize import minimize
    mu, sd = Z.mean(0), Z.std(0) + 1e-12
    Zs = (Z - mu) / sd
    n, k = Zs.shape

    def f(th):
        eta = th[0] + Zs @ th[1:]
        ll = np.logaddexp(0.0, eta) - y * eta
        r = 1.0 / (1.0 + np.exp(-eta)) - y
        return float(ll.mean() + l2 * th[1:] @ th[1:]), np.concatenate([[r.mean()], Zs.T @ r / n + 2 * l2 * th[1:]])

    res = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0.0, None)] * k,
                   options=dict(options or TIGHT))
    w = res.x[1:] / sd
    return float(res.x[0] - w @ mu), w, res


def fit_softmax_norm_tight(S, y, l2=1e-6, options=None):
    """halmodel/stack_norm.fit_softmax_stack_norm with tight stopping. Returns dict(kind='softmax_c', w, b, opt)."""
    from scipy.optimize import minimize
    n, M, K = S.shape
    C = S - S.mean(axis=2, keepdims=True)
    mu = C.mean(axis=0)
    sd = np.sqrt(((C - mu) ** 2).mean(axis=(0, 2))) + 1e-12
    Zs = (C - mu) / sd[None, :, None]
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0

    def f(th):
        a, b = th[:M], np.concatenate([[0.0], th[M:]])
        eta = np.einsum("nmk,m->nk", Zs, a) + b
        mx = eta.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(eta - mx).sum(1))
        P = np.exp(eta - lse[:, None])
        R = (P - Y) / n
        return (float((lse - (Y * eta).sum(1)).mean() + l2 * a @ a),
                np.concatenate([np.einsum("nmk,nk->m", Zs, R) + 2 * l2 * a, R.sum(0)[1:]]))

    th0 = np.concatenate([np.full(M, 1.0 / M), np.log(np.bincount(y, minlength=K).clip(1) / n)[1:]
                          - math.log(max(1, np.sum(y == 0)) / n)])
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * M + [(None, None)] * (K - 1),
                   options=dict(options or TIGHT))
    w = res.x[:M] / sd
    b = np.concatenate([[0.0], res.x[M:]]) - np.einsum("m,mk->k", w, mu)
    return dict(kind="softmax_c", w=w, b=b, opt=dict(success=bool(res.success), nit=int(res.nit), fun=float(res.fun)))


def _fit_core(task, Z, y, q=0.01, tight=None, tol=1e-9):
    """v14 candidate: dedup (training OOF only) + the frozen objectives (+ tight stopping).
    regression: Fix C convex NNLS (winsor q, Z / sd(y)); binary: Fix C logit stack (winsor q); multiclass: the v13
    normalized softmax stack. tight=None: tight stopping for binary only (the default stopping is kept for
    multiclass, where it acts as early-stopping regularization: anneal cross-fitted log-loss +42 % when tight).
    Returns dict(kind, w (all columns), b0 / b, groups)."""
    Z = np.asarray(Z, float)
    if tight is None:            # audit (report/round14_B.md): tight stopping helps binary, hurts multiclass (anneal)
        tight = task == "binary"
    if task == "multiclass":
        groups = dedup_groups(Z, "mc", tol)
        reps = [g[0] for g in groups]
        if tight:
            st = fit_softmax_norm_tight(Z[:, reps], np.asarray(y, int))
        else:
            from halmodel import stack_norm as SN
            st = SN.fit_softmax_stack_norm(Z[:, reps], np.asarray(y, int))
        return dict(kind="softmax_c", w=expand(st["w"], groups, Z, "mc"), b=st["b"], groups=groups, opt=st.get("opt"))
    kind = "raw" if task == "regression" else "std"
    groups = dedup_groups(Z, kind, tol)
    reps = [g[0] for g in groups]
    Zr = Z[:, reps]
    lo, hi = np.quantile(Zr, q, axis=0), np.quantile(Zr, 1 - q, axis=0)
    Zw = np.clip(Zr, lo, hi) if q > 0 else Zr
    if task == "regression":
        from superlearner.nested import fit_weights
        sc = float(np.std(y)) or 1.0
        w = np.asarray(fit_weights(Zw / sc, np.asarray(y, float) / sc), float)
        return dict(kind="nnls", w=expand(w, groups, Z, kind), b0=0.0, groups=groups)
    if tight:
        b0, w, res = fit_logit_stack_tight(Zw, np.asarray(y, float))
        opt = dict(success=bool(res.success), nit=int(res.nit), fun=float(res.fun))
    else:
        from runs.r7_interp_stack import fit_logit_stack
        b0, w = fit_logit_stack(Zw, np.asarray(y, float))
        opt = None
    return dict(kind="logit", w=expand(np.asarray(w, float), groups, Z, kind), b0=float(b0), groups=groups, opt=opt)


def fold_constant_cols(Z, foldid, tol=1e-9):
    """Columns whose training-OOF score is constant inside every inner fold (row-level information 0; the
    variation is between folds only, i.e. k effective points). Typical source: an intercept-only member (a null or an
    all-zero elastic net), whose OOF is the leave-fold-out mean. Z (n, M) or (n, M, K)."""
    Z = np.asarray(Z, float)
    V = (Z - Z.mean(axis=2, keepdims=True)) if Z.ndim == 3 else Z[:, :, None]
    out = []
    for j in range(V.shape[1]):
        c = V[:, j, :]
        scale = max(1.0, float(np.max(np.abs(c))))
        wv = max(float(np.max(np.ptp(c[foldid == v], axis=0))) for v in np.unique(foldid))
        out.append(wv <= tol * scale)
    return np.array(out, bool)


def fit_stack_v14(task, Z, y, q=0.01, tight=None, tol=1e-9, foldid=None, fc_tol=1e-9):
    """v14 candidate. Binary / multiclass: first drop columns that are (a) constant on the training OOF rows or
    (b) constant inside every inner fold when `foldid` (the OOF rows' fold ids) is given; they carry no row-level
    signal (the intercept absorbs a constant; binary: tested on the winsorized column) and, when the applied column varies (e.g. a held fold whose member
    is not constant), a large weight fit on k between-fold levels extrapolates (report/round14_B.md section 5).
    Then: dedup + the frozen objectives (_fit_core). Regression: unchanged (a convex NNLS member that predicts a
    constant is a legitimate model). Dropped columns get weight 0. Returns dict(..., dropped)."""
    Z = np.asarray(Z, float)
    M = Z.shape[1]
    drop = np.zeros(M, bool)
    if task != "regression":
        if Z.ndim == 3:
            V = Z - Z.mean(axis=2, keepdims=True)
        else:                    # binary: test constancy AFTER the Fix C winsor (the column the weight is fit on);
            Zc = Z               # a column that is constant once its 1 % / 99 % tails are clipped gets an unbounded
            if q > 0:            # raw weight (w / sd) that then multiplies its unclipped outliers
                Zc = np.clip(Z, np.quantile(Z, q, axis=0), np.quantile(Z, 1 - q, axis=0))
            V = Zc[:, :, None]
        for j in range(M):
            c = V[:, j, :]
            drop[j] = float(np.max(np.ptp(c, axis=0))) <= fc_tol * max(1.0, float(np.max(np.abs(c))))
        if foldid is not None:
            drop |= fold_constant_cols(Z, np.asarray(foldid), fc_tol)
        if drop.all():
            drop[:] = False
    keep = np.flatnonzero(~drop)
    st = _fit_core(task, Z[:, keep], y, q=q, tight=tight, tol=tol)
    w = np.zeros(M)
    w[keep] = st["w"]
    st["w"] = w
    st["groups"] = [[int(keep[i]) for i in g] for g in st["groups"]]
    st["dropped"] = [int(j) for j in np.flatnonzero(drop)]
    return st


def apply_v14(st, Z):
    Z = np.asarray(Z, float)
    if st["kind"] == "softmax_c":
        return np.einsum("nmk,m->nk", Z - Z.mean(axis=2, keepdims=True), st["w"]) + st["b"]
    return st["b0"] + Z @ st["w"]
