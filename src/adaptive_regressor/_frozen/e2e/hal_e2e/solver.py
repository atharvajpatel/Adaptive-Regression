"""HAL LASSO path with K-fold CV and a strict KKT certificate at every lambda (v2, own design).

Problems: p = 0 is the full data; p = 1..K leaves out fold p. All problems share the lambda grid, the
candidate set W and every certificate sweep. Problem p solves
    min_{b, beta} (1/(2 n_p)) sum_{i in T_p} (y_i - b - h_i beta)^2 + lam ||beta||_1 .

Inner solver (per problem, all problems in parallel): a primal active-set method on the centered training
Gram matrix of W, with a Cholesky factor of the active block that is updated by one row on entry and by
Givens rotations on exit.
  1. With the active set A and signs s fixed, the stationary point is z = G_AA^{-1} (c_A - lam s).
  2. Walk from the current point towards z. If a coefficient reaches 0 first, stop there, drop it, go to 1.
  3. Else accept z. Compute the gradient q = c - G beta on all of W. If max |q_j| <= lam (1 + tol)
     outside A, the problem is solved on W. Else let the worst column enter with sign(q_j), go to 1.
  4. A column that is linearly dependent on A in this problem cannot enter the factor. Then we move along
     the null direction (beta_j up, beta_A down by the solve weights) until an active coefficient reaches 0,
     drop it, and try again. This keeps the fit and lowers the L1 norm.
Every step lowers the objective, so the method ends. The outer loop then checks KKT on the whole
dictionary with the exact engine (engine.py / maxsweep.py) and adds the violators to W.

Path rule (ours): the lambda grid and the fold vector are inputs. CV error = mean over folds of the
held-out mean squared error. With early_stop, the path ends when the CV error has not reached a new
minimum for `stall` consecutive lambdas (after at least `min_lambdas`). lambda.min = argmin CV.
"""
import time

import numpy as np
from numba import njit, prange
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .cert import Certificate
from .engine import Data, Dictionary, dominance_sums, make_knots
from .maxsweep import MaxCertificate


# ----------------------------------------------------------------------------- Cholesky with updates

@njit(cache=True)
def _fwd(L, m, b, out):
    """Solve L x = b for the leading m x m lower factor."""
    for i in range(m):
        t = b[i]
        for k in range(i):
            t -= L[i, k] * out[k]
        out[i] = t / L[i, i]


@njit(cache=True)
def _bwd(L, m, b, out):
    """Solve L^T x = b."""
    for i in range(m - 1, -1, -1):
        t = b[i]
        for k in range(i + 1, m):
            t -= L[k, i] * out[k]
        out[i] = t / L[i, i]


@njit(cache=True)
def _drop_row(L, m, r):
    """Remove variable r from the factor of size m (row/column delete with Givens rotations)."""
    for i in range(r, m - 1):
        for k in range(m):
            L[i, k] = L[i + 1, k]
    for i in range(r, m - 1):
        a = L[i, i]
        b = L[i, i + 1]
        h = np.sqrt(a * a + b * b)
        cs = a / h
        sn = b / h
        for k in range(i, m - 1):
            x = L[k, i]
            z = L[k, i + 1]
            L[k, i] = cs * x + sn * z
            L[k, i + 1] = -sn * x + cs * z
    for k in range(m):
        L[m - 1, k] = 0.0
        L[k, m - 1] = 0.0


# ----------------------------------------------------------------------------- active-set solve

@njit(cache=True)
def _active_set(G, c, beta, W, lam, tol, max_iter, dep_tol):
    """Primal active-set lasso on W for one problem. beta (W,) is the warm start; changed in place.

    Returns (iterations, max KKT violation / lam on W).
    """
    L = np.zeros((W, W))
    A = np.empty(W, dtype=np.int64)          # active columns, in factor order
    s = np.empty(W)                          # their signs
    inA = np.zeros(W, dtype=np.bool_)
    m = 0
    g = np.empty(W)
    l = np.empty(W)
    w = np.empty(W)
    z = np.empty(W)
    rhs = np.empty(W)
    tmp = np.empty(W)
    q = np.empty(W)
    # factor the warm-start support; a dependent column is set to 0
    for j in range(W):
        if beta[j] == 0.0:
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
    last_in = -1
    viol = 0.0
    it = 0
    while it < max_iter:
        it += 1
        # 1. stationary point on A with signs s
        if m > 0:
            for a in range(m):
                rhs[a] = c[A[a]] - lam * s[a]
            _fwd(L, m, rhs, tmp)
            _bwd(L, m, tmp, z)
            # one step of iterative refinement
            for a in range(m):
                t = rhs[a]
                for b in range(m):
                    t -= G[A[a], A[b]] * z[b]
                tmp[a] = t
            _fwd(L, m, tmp, w)
            _bwd(L, m, w, tmp)
            for a in range(m):
                z[a] += tmp[a]
            # 2. walk towards z; stop at the first zero crossing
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
                    banned[jd] = True            # rounding: the entering column moved the wrong way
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
        # 3. gradient on all of W and the worst outside violation
        for j in range(W):
            q[j] = c[j]
        for a in range(m):
            ja = A[a]
            bj = beta[ja]
            for j in range(W):
                q[j] -= G[ja, j] * bj
        viol = 0.0
        for a in range(m):
            v = abs(q[A[a]] - lam * s[a])
            if v > viol:
                viol = v
        jbest = -1
        vbest = lam * (1.0 + tol)
        for j in range(W):
            if inA[j] or G[j, j] <= 0.0:
                continue
            v = abs(q[j])
            if v - lam > viol:
                viol = v - lam
            if v > vbest and not banned[j]:
                vbest = v
                jbest = j
        if jbest < 0:
            break
        # enter jbest with the sign of its gradient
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
            m += 1
            continue
        # 4. dependent column: G_AA w = g; move beta_j = sg t, beta_A -= sg t w until an active hits 0
        _bwd(L, m, l, w)
        tbest = 1e300
        kbest = -1
        for a in range(m):
            dlt = sg * w[a]                      # beta_a changes by -t * dlt
            b0 = beta[A[a]]
            if dlt != 0.0 and b0 * dlt > 0.0:
                t = b0 / dlt
                if t < tbest:
                    tbest = t
                    kbest = a
        if kbest < 0:
            banned[jbest] = True                 # numerically stuck: leave it to the outer check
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
        # jbest now has a nonzero value but is outside the factor: add it if it is independent now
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
    return it, viol / lam


@njit(parallel=True, cache=True)
def _solve_problems(G, c, beta, W, lam, tol, max_iter, dep_tol, iters, viols):
    for p in prange(G.shape[0]):
        it, v = _active_set(G[p], c[p], beta[p], W, lam, tol, max_iter, dep_tol)
        iters[p] = it
        viols[p] = v


# ----------------------------------------------------------------------------- candidate set and Grams

class Candidates:
    """Columns of W: 0/1 values (rows grouped by fold), centered training Gram and correlation per problem."""

    def __init__(self, dic, X, Ycen, fold_rows, exact, nf, max_cols=6000):
        self.dic, self.X, self.exact = dic, X, exact
        self.n = X.shape[0]
        self.Ycen = Ycen
        self.nf = nf
        self.P = len(nf)
        self.order = np.concatenate(fold_rows) if fold_rows else np.arange(self.n)
        rest = np.setdiff1d(np.arange(self.n), self.order)
        self.order = np.concatenate([self.order, rest]).astype(np.int64)
        self.back = np.argsort(self.order)
        self.edges = np.concatenate([[0], np.cumsum([len(r) for r in fold_rows])]).astype(np.int64)
        self.nfold = len(fold_rows)
        self.cap = 256
        self.max_cols = max_cols
        self.V = np.zeros((self.cap, self.n), dtype=np.float32)        # column values, rows in self.order
        self.G = np.zeros((self.P, self.cap, self.cap))
        self.c = np.zeros((self.P, self.cap))
        self.beta = np.zeros((self.P, self.cap))
        self.ones = np.zeros((self.P, self.cap))                       # training counts per problem
        self.cols, self.where, self.seen = [], {}, set()
        self.W = 0
        self.t = 0.0

    def _grow(self, need):
        cap = self.cap
        while cap < need:
            cap *= 2
        if cap == self.cap:
            return
        w = self.W
        V = np.zeros((cap, self.n), dtype=np.float32)
        V[:w] = self.V[:w]
        G = np.zeros((self.P, cap, cap))
        G[:, :w, :w] = self.G[:, :w, :w]
        c = np.zeros((self.P, cap))
        c[:, :w] = self.c[:, :w]
        b = np.zeros((self.P, cap))
        b[:, :w] = self.beta[:, :w]
        o = np.zeros((self.P, cap))
        o[:, :w] = self.ones[:, :w]
        self.V, self.G, self.c, self.beta, self.ones, self.cap = V, G, c, b, o, cap

    def add(self, cols):
        """Add new columns (a column with a full-data pattern already in W is skipped). Returns the count."""
        t0 = time.perf_counter()
        cols = [int(x) for x in cols if int(x) not in self.where]
        if not cols:
            return 0
        vals = self.dic.columns(self.X, cols)
        keep = []
        for i in range(len(cols)):
            key = vals[i].tobytes()
            if key not in self.seen:
                self.seen.add(key)
                keep.append(i)
        if not keep:
            return 0
        cols = [cols[i] for i in keep]
        new = vals[keep][:, self.order].astype(np.float32)
        a, b = self.W, self.W + len(cols)
        if b > self.max_cols:
            raise RuntimeError(f"working set above max_cols={self.max_cols}")
        self._grow(b)
        self.V[a:b] = new
        old = self.V[:b]
        with threadpool_limits(1):
            # held-out counts of each fold; the training counts of problem p are total minus fold p
            hold = []
            for f in range(self.nfold):
                sl = slice(int(self.edges[f]), int(self.edges[f + 1]))
                hold.append((np.rint(new[:, sl] @ old[:, sl].T), new[:, sl].sum(1, dtype=np.float64)))
            if self.nfold:
                tot = sum(h[0] for h in hold)
                cnt = sum(h[1] for h in hold)
                if self.edges[-1] < self.n:
                    sl = slice(int(self.edges[-1]), self.n)
                    tot = tot + np.rint(new[:, sl] @ old[:, sl].T)
                    cnt = cnt + new[:, sl].sum(1, dtype=np.float64)
            else:
                tot = np.rint(new @ old.T)
                cnt = new.sum(1, dtype=np.float64)
        for p in range(self.P):
            if p == 0:
                cross, on = tot, cnt
            else:
                cross, on = tot - hold[p - 1][0], cnt - hold[p - 1][1]
            self.ones[p, a:b] = on
            n_p = self.nf[p]
            blk = (cross - np.outer(on, self.ones[p, :b]) / n_p) / n_p    # centered training Gram rows
            self.G[p, a:b, :b] = blk
            self.G[p, :b, a:b] = blk.T
        sums = self.exact(cols, self.Ycen)                                 # (k, P) sums of h * (y - ybar_p)
        self.c[:, a:b] = (sums / self.nf[None, :]).T
        for i, col in enumerate(cols):
            self.where[col] = a + i
        self.cols.extend(cols)
        self.W = b
        self.t += time.perf_counter() - t0
        return len(cols)


# ----------------------------------------------------------------------------- driver

def lambda_grid(lam_max, n_lambda=100, ratio=1e-3):
    """Log-spaced grid from lam_max down to ratio * lam_max (a declared input for both solvers)."""
    return lam_max * np.logspace(0.0, np.log10(ratio), n_lambda)


def balanced_folds(n, k, seed=0):
    """Fold labels 1..k of equal size (up to one), from a seeded random permutation."""
    lab = np.empty(n, dtype=np.int64)
    lab[np.random.default_rng(seed).permutation(n)] = np.arange(n) % k + 1
    return lab


def lam_max_of(X, y, knots, m):
    """Exact lambda_max of the full data: max_c |<phi_c, y - ybar>| / n."""
    dic = Dictionary(knots, m)
    data = Data(X, dic)
    r = (np.asarray(y, dtype=np.float64) - np.mean(y))[:, None]
    if m <= 3 and int(dic.sizes.max()) <= 64:
        return float(np.abs(dominance_sums(data, r)).max() / len(y))
    return float(MaxCertificate(dic, data, np.array([float(len(y))])).lam_max_sums(r)[0] / len(y))


def fit_hal_path(X, y, knots, m, lambdas, foldid=None, kkt_tol=1e-9, inner_tol=1e-12, early_stop=True,
                 stall=10, min_lambdas=10, use_bounds=False, refresh_frac=0.05, bound_mode="both",
                 engine="auto", max_iter=200000, max_rounds=200, progress=True, verbose=False):
    """Fit the HAL LASSO path. Every recorded lambda is KKT certified on all columns, for every problem."""
    t_start = time.perf_counter()
    T = dict(setup=0.0, solve=0.0, resid=0.0, cv=0.0)
    t = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n = X.shape[0]
    lambdas = np.asarray(lambdas, dtype=np.float64)
    dic = Dictionary(knots, m)
    data = Data(X, dic)
    labels = [] if foldid is None else sorted(set(np.asarray(foldid).tolist()))
    fold_rows = [np.flatnonzero(np.asarray(foldid) == v) for v in labels]
    P = 1 + len(fold_rows)
    use = np.ones((n, P))
    for f, rows in enumerate(fold_rows):
        use[rows, f + 1] = 0.0
    nf = use.sum(0)
    ybar = (use * y[:, None]).sum(0) / nf
    Ycen = use * (y[:, None] - ybar[None, :])
    if engine == "auto":
        engine = "fenwick" if (m <= 3 and dic.p <= 5e7 and int(dic.sizes.max()) <= 64) else "max"
    if engine == "fenwick":
        cert = Certificate(dic, data, nf, kkt_tol=kkt_tol, refresh_frac=refresh_frac, use_bounds=use_bounds,
                           bound_mode=bound_mode)
    else:
        cert = MaxCertificate(dic, data, nf, kkt_tol=kkt_tol)
    cand = Candidates(dic, X, Ycen, fold_rows, cert.exact, nf)
    T["setup"] = time.perf_counter() - t
    stats = dict(iters=0, solves=0, rounds=0)

    cv = np.full((len(fold_rows), len(lambdas)), np.nan)
    path = []
    R = Ycen.copy()
    icpt = ybar.copy()
    best, since_best = np.inf, 0
    stopped = False
    bar = tqdm(range(len(lambdas)), desc="path", disable=not progress, mininterval=2.0)
    for li in bar:
        lam = float(lambdas[li])
        rounds = 0
        tol = inner_tol
        while True:
            rounds += 1
            if cand.W:
                ts = time.perf_counter()
                iters = np.zeros(P, dtype=np.int64)
                viols = np.zeros(P)
                _solve_problems(cand.G, cand.c, cand.beta, cand.W,
                                lam, tol, max_iter, 1e-10, iters, viols)
                stats["iters"] += int(iters.sum())
                stats["solves"] += 1
                T["solve"] += time.perf_counter() - ts
                ts = time.perf_counter()
                R, icpt = _residuals(cand, y, use, nf, ybar)
                T["resid"] += time.perf_counter() - ts
            viol, vr, rec = cert.check(R, lam)
            inW = np.array([v in cand.where for v in viol], dtype=bool) if viol.size else np.zeros(0, bool)
            new, vr = viol[~inW], vr[~inW]
            gap = _eq_gap(cand, cert.exact(cand.cols, R) if cand.W else None, lam, nf)
            rec.update(round=rounds, W=cand.W, eq_gap=gap)
            if verbose:
                print(li, rec, flush=True)
            if viol.size == 0 and gap <= kkt_tol:
                break
            added = cand.add(new[np.argsort(-vr, kind="stable")]) if new.size else 0
            if added == 0:
                if tol < 1e-15:
                    raise RuntimeError(f"cannot certify lam={lam}: {rec}")
                tol /= 100.0
            if rounds >= max_rounds:
                raise RuntimeError("max_rounds reached")
        stats["rounds"] += rounds
        ts = time.perf_counter()
        for f in range(1, P):
            rows = fold_rows[f - 1]
            cv[f - 1, li] = float(np.mean((y[rows] - _predict(cand, f, rows, icpt[f])) ** 2))
        T["cv"] += time.perf_counter() - ts
        b0 = cand.beta[0, :cand.W]
        nz = np.flatnonzero(b0)
        r0 = R[:, 0]
        obj = 0.5 * float(r0 @ r0) / nf[0] + lam * float(np.abs(b0).sum())
        path.append(dict(lam=lam, cols=[cand.cols[j] for j in nz], coef=b0[nz].copy(), intercept=float(icpt[0]),
                         rounds=rounds, W=cand.W, nnz=int(nz.size), objective=obj,
                         max_ratio=rec["max_ratio"], eq_gap=rec["eq_gap"]))
        bar.set_postfix(W=cand.W, nnz=int(nz.size), r=rounds)
        if fold_rows and early_stop:
            e = float(np.mean(cv[:, li]))
            if e < best:
                best, since_best = e, 0
            else:
                since_best += 1
            if li + 1 >= min_lambdas and since_best >= stall:
                stopped = True
                break
    done = len(path)
    if fold_rows:
        cvm = np.mean(cv[:, :done], 0)
        star = int(np.argmin(cvm))
    else:
        cvm, star = None, done - 1
    ts = time.perf_counter()
    sel = path[star]
    final = certify_model(dic, data, X, y, sel["cols"], sel["coef"], sel["intercept"], sel["lam"], engine)
    T["final_cert"] = time.perf_counter() - ts
    T["gram"] = cand.t
    cs = cert.stats
    if engine == "fenwick":
        T.update(engine_full=cs["t_full"], engine_low=cs["t_low"], bound=cs["t_bound"], exact_cols=cs["t_exact"])
    else:
        T.update(engine_search=cs["t_search"])
    T["total"] = time.perf_counter() - t_start
    return dict(dic=dic, knots=knots, lambdas=lambdas[:done], path=path, cv_err=cv[:, :done], cv_mean=cvm,
                star=star, lambda_star=sel["lam"], engine=engine, model=sel, final=final, times=T,
                cert_stats=cs, cert_log=cert.log, stopped_early=stopped, W=cand.W, p=dic.p, solver_stats=stats)


def _residuals(cand, y, use, nf, ybar):
    """Masked residuals R[:, p] = use_p * (y - b_p - H beta_p) and intercepts b_p, from the stored columns."""
    W = cand.W
    B = cand.beta[:, :W]
    sup = np.flatnonzero((B != 0).any(0))
    b = ybar.copy()
    fit = np.zeros((cand.n, B.shape[0]))
    if sup.size:
        Vs = cand.V[sup].astype(np.float64)
        fit = (Vs.T @ B[:, sup].T)[cand.back]
        b = ybar - (cand.ones[:, sup] / nf[:, None] * B[:, sup]).sum(1)
    return use * (y[:, None] - b[None, :] - fit), b


def _predict(cand, p, rows, b):
    B = cand.beta[p, :cand.W]
    nz = np.flatnonzero(B)
    if nz.size == 0:
        return np.full(rows.size, b)
    return b + cand.V[nz][:, cand.back[rows]].astype(np.float64).T @ B[nz]


def _eq_gap(cand, SW, lam, nf):
    """max over problems and nonzeros of |sign(beta) g - lam| / lam, from exact sums SW (W, P)."""
    if cand.W == 0:
        return 0.0
    g = SW.T / nf[:, None]
    B = cand.beta[:, :cand.W]
    on = B != 0
    if not on.any():
        return 0.0
    return float((np.abs(np.sign(B) * g - lam) / lam)[on].max())


def certify_model(dic, data, X, y, cols, coef, intercept, lam, engine="fenwick"):
    """Exact check of one full-data model from scratch: max_c |g_c| / lam over ALL columns, eq gap, objective."""
    n = X.shape[0]
    cols = np.asarray(cols, dtype=np.int64)
    pred = np.full(n, intercept)
    if len(cols):
        pred = pred + dic.columns(X, cols).astype(np.float64).T @ np.asarray(coef)
    r = y - pred
    if engine == "fenwick":
        S = dominance_sums(data, r[:, None])[:, 0]
        gmax = float(np.abs(S).max() / n)
        nviol = int(np.sum(np.abs(S) / n > lam * (1 + 1e-9)))
        gW = S[cols] / n if len(cols) else np.zeros(0)
    else:
        mc = MaxCertificate(dic, data, np.array([float(n)]))
        gmax = float(mc.lam_max_sums(r[:, None])[0] / n)
        nviol = int(gmax > lam * (1 + 1e-9))
        gW = mc.exact(cols, r[:, None])[:, 0] / n if len(cols) else np.zeros(0)
    gap = float(np.max(np.abs(np.sign(coef) * gW - lam) / lam)) if len(cols) else 0.0
    obj = 0.5 * float(r @ r) / n + lam * float(np.abs(coef).sum())
    return dict(max_ratio=gmax / lam, eq_gap=gap, objective=obj, n_viol=nviol, mean_resid=float(r.mean()))
