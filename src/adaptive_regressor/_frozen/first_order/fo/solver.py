"""Exact LASSO on a working set of real-valued spline columns, plus the lattice path.

Objective: (1/2n) ||y - b0 - H beta||^2 + lam * sum_{penalized} |beta_j|. The intercept b0 is free.
Main target: every non-intercept column is penalized. Option unpen_linear=True leaves the pure
products of linear terms (all knots at 0) unpenalized (Ki's convention).

Inner solver: a primal active-set method (adapted from our sievelift active-set QP). On the active
set A with signs s, the stationary point solves X_A^T X_A x = X_A^T y - n lam s. We keep an
incremental factor X_A = Q R (R^T R is the Cholesky factor of the Gram), built by Gram-Schmidt
with re-orthogonalization. So the solve has the condition number of X_A, not of the Gram (~1e10).
A drop updates R by Givens rotations. A column that depends on A gets a degenerate pivot.
"""
import time

import numpy as np
from numba import njit
from scipy.linalg import solve_triangular

from .lattice import column, is_pure_linear
from .screen import Screen


@njit(cache=True)
def _drop(Q, R, qty, k, pos):
    """Remove factor column pos (0 <= pos < k) in place. Givens rotations restore R."""
    n = Q.shape[0]
    for j in range(pos, k - 1):
        for i in range(j + 2):
            R[i, j] = R[i, j + 1]
    for i in range(k):
        R[i, k - 1] = 0.0
    for i in range(pos, k - 1):
        a = R[i, i]
        b = R[i + 1, i]
        h = np.hypot(a, b)
        if h == 0.0:
            continue
        c = a / h
        s = b / h
        for j in range(i, k - 1):
            u = R[i, j]
            v = R[i + 1, j]
            R[i, j] = c * u + s * v
            R[i + 1, j] = -s * u + c * v
        R[i + 1, i] = 0.0
        for t in range(n):
            u = Q[t, i]
            v = Q[t, i + 1]
            Q[t, i] = c * u + s * v
            Q[t, i + 1] = -s * u + c * v
        u = qty[i]
        v = qty[i + 1]
        qty[i] = c * u + s * v
        qty[i + 1] = -s * u + c * v
    for i in range(k):
        R[k - 1, i] = 0.0


class ActiveLasso:
    def __init__(self, Xs, y, deg, unpen_linear=False):
        self.Xs = np.ascontiguousarray(Xs, dtype=np.float64)
        self.n = Xs.shape[0]
        self.deg = deg
        self.unpen_linear = unpen_linear
        self.ybar = float(np.mean(y))
        self.yc = np.asarray(y, dtype=np.float64) - self.ybar
        self.keys, self.pos = [], {}
        self.pcap = 64
        self.C = np.zeros((self.n, self.pcap))       # centered columns (Fortran-like use by column)
        self.cm = np.zeros(self.pcap)                 # column means
        self.pen = np.zeros(self.pcap, dtype=np.bool_)
        self.beta = np.zeros(self.pcap)
        self.kcap = 64
        self.Q = np.zeros((self.n, self.kcap))
        self.R = np.zeros((self.kcap, self.kcap))
        self.qty = np.zeros(self.kcap)
        self.A = []                                   # working-set index of each factor column
        self.s = []                                   # sign (0 for unpenalized)
        self.stats = dict(iters=0, adds=0, drops=0, pivots=0, refine=0)

    # ---------- working set ----------
    @property
    def p(self):
        return len(self.keys)

    def add_keys(self, keys):
        new = [k for k in keys if k not in self.pos]
        if not new:
            return 0
        need = self.p + len(new)
        if need > self.pcap:
            cap = max(need, 2 * self.pcap)
            C2 = np.zeros((self.n, cap)); C2[:, :self.p] = self.C[:, :self.p]
            self.C = C2
            for name in ("cm", "beta"):
                a = np.zeros(cap); a[:self.p] = getattr(self, name)[:self.p]; setattr(self, name, a)
            pe = np.zeros(cap, dtype=np.bool_); pe[:self.p] = self.pen[:self.p]; self.pen = pe
            self.pcap = cap
        for k in new:
            c = column(self.Xs, k, self.deg)
            j = self.p
            mu = c.mean()
            self.C[:, j] = c - mu
            self.cm[j] = mu
            self.pen[j] = not (self.unpen_linear and is_pure_linear(k))
            self.beta[j] = 0.0
            self.keys.append(k)
            self.pos[k] = j
        return len(new)

    def prune(self, lam, frac=0.9):
        """Drop inactive columns with |g| < frac * lam. Safe: the screen re-adds any violator."""
        p = self.p
        if p == 0:
            return 0
        g = self.grad()
        inA = np.zeros(p, dtype=np.bool_)
        inA[self.A] = True
        keep = np.flatnonzero(inA | (np.abs(g) >= frac * lam) | ~self.pen[:p])
        if keep.size == p:
            return 0
        remap = -np.ones(p, dtype=np.int64)
        remap[keep] = np.arange(keep.size)
        self.C[:, :keep.size] = self.C[:, keep]
        self.cm[:keep.size] = self.cm[keep]
        self.pen[:keep.size] = self.pen[keep]
        self.beta[:keep.size] = self.beta[keep]
        self.beta[keep.size:p] = 0.0
        self.keys = [self.keys[j] for j in keep]
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.A = [int(remap[a]) for a in self.A]
        return p - keep.size

    # ---------- factor ----------
    def _grow_k(self):
        cap = 2 * self.kcap
        Q2 = np.zeros((self.n, cap)); Q2[:, :self.kcap] = self.Q; self.Q = Q2
        R2 = np.zeros((cap, cap)); R2[:self.kcap, :self.kcap] = self.R; self.R = R2
        q2 = np.zeros(cap); q2[:self.kcap] = self.qty; self.qty = q2
        self.kcap = cap

    def _orth(self, j):
        k = len(self.A)
        c = self.C[:, j]
        Qk = self.Q[:, :k]
        h = Qk.T @ c
        v = c - Qk @ h
        h2 = Qk.T @ v
        v -= Qk @ h2
        h += h2
        return v, h, float(np.linalg.norm(v)), float(np.linalg.norm(c))

    def _push(self, j, sign, v, h, rho):
        k = len(self.A)
        if k + 1 > self.kcap:
            self._grow_k()
        self.Q[:, k] = v / rho
        self.R[:k, k] = h
        self.R[k, k] = rho
        self.qty[k] = float(self.Q[:, k] @ self.yc)
        self.A.append(j)
        self.s.append(sign)
        self.stats["adds"] += 1

    def _remove(self, pos):
        k = len(self.A)
        _drop(self.Q, self.R, self.qty, k, pos)
        j = self.A.pop(pos)
        self.s.pop(pos)
        self.beta[j] = 0.0
        self.stats["drops"] += 1

    # ---------- residual and gradient ----------
    def residual(self):
        if not self.A:
            return self.yc.copy()
        Ai = np.array(self.A)
        return self.yc - self.C[:, Ai] @ self.beta[Ai]

    def grad(self, r=None):
        r = self.residual() if r is None else r
        return self.C[:, :self.p].T @ r / self.n

    def objective(self, lam):
        r = self.residual()
        pe = self.pen[:self.p]
        return 0.5 * float(r @ r) / self.n + lam * float(np.abs(self.beta[:self.p][pe]).sum())

    def _stationary(self, lam):
        k = len(self.A)
        Rk = self.R[:k, :k]
        s = np.array(self.s)
        z = solve_triangular(Rk, s, trans="T", lower=False)
        return solve_triangular(Rk, self.qty[:k] - self.n * lam * z, lower=False)

    def _try_add(self, j, sign, lam, allow_pivot=True):
        """Add column j with the given sign. Returns True when j is in the factor.

        A column that depends on A gets one degenerate pivot (only from a stationary point):
        c = X_A alpha, so beta_A - t sign alpha, beta_j = t sign keeps the fit and lowers the
        penalty. We stop at the first coefficient that reaches 0 and drop it. On failure the
        state is restored."""
        v, h, rho, cn = self._orth(j)
        if rho > 1e-10 * max(cn, 1e-300):
            self._push(j, sign, v, h, rho)
            return True
        if not allow_pivot or sign == 0.0:
            return False
        k = len(self.A)
        alpha = solve_triangular(self.R[:k, :k], h, lower=False)
        Ai = np.array(self.A)
        sa = np.array(self.s)
        b = self.beta[Ai].copy()
        step = sign * alpha
        ok = (sa != 0) & (step * b > 0)
        # rate of penalty decrease per unit t (in units of lam): sign * (alpha . s_A) - 1.
        # A rate at rounding level means a tie, not a violation: skip it (this stops cycling).
        rate = sign * float(alpha @ sa) - 1.0
        if not ok.any() or rate <= 1e-10:
            return False
        snap = (self.Q[:, :k].copy(), self.R[:k, :k].copy(), self.qty[:k].copy(), list(self.A), list(self.s))
        tt = np.where(ok, b / np.where(ok, step, 1.0), np.inf)
        q = int(np.argmin(tt))
        t = float(tt[q])
        self.beta[Ai] = b - t * step
        self.beta[Ai[q]] = 0.0
        self.stats["pivots"] += 1
        self._remove(q)
        v, h, rho, cn = self._orth(j)
        if rho > 1e-13 * max(cn, 1e-300):
            self.beta[j] = t * sign
            self._push(j, sign, v, h, rho)
            return True
        # restore
        self.Q[:, :k], self.R[:k, :k], self.qty[:k] = snap[0], snap[1], snap[2]
        self.R[k:, :] = 0.0
        self.A, self.s = snap[3], snap[4]
        self.beta[Ai] = b
        return False

    def solve(self, lam, tol=1e-12, add_max=8, max_iter=100000):
        """Exact LASSO on the working set. Returns True when the working-set KKT holds."""
        n = self.n
        it = 0
        amax = add_max
        while it < max_iter:
            it += 1
            k = len(self.A)
            if k:
                x = self._stationary(lam)
                Ai = np.array(self.A)
                sa = np.array(self.s)
                cur = self.beta[Ai]
                bad = (sa != 0) & (x * sa <= 0)
                if bad.any():
                    den = np.where(bad, cur - x, 1.0)
                    tt = np.where(bad, np.where(den != 0.0, cur / np.where(den != 0.0, den, 1.0), 0.0), np.inf)
                    q = int(np.argmin(tt))
                    t = float(np.clip(tt[q], 0.0, 1.0))
                    self.beta[Ai] = cur + t * (x - cur)
                    if t == 0.0:
                        amax = 1
                    drop = sorted({q} | set(np.flatnonzero(bad & (np.abs(self.beta[Ai]) <= 1e-14 * (1 + np.abs(cur)))).tolist()),
                                  reverse=True)
                    for d_ in drop:
                        self._remove(d_)
                    continue
                self.beta[Ai] = x
            r = self.residual()
            g = self.C[:, :self.p].T @ r / n
            ag = np.abs(g)
            ag[~self.pen[:self.p]] = 0.0
            if self.A:
                ag[np.array(self.A)] = 0.0
            cand = np.flatnonzero(ag > lam * (1.0 + tol))
            if cand.size == 0:
                self.stats["iters"] += it
                self._refine(lam)
                return True
            cand = cand[np.argsort(-ag[cand])[:amax]]
            amax = add_max
            added = False
            for j in cand:
                npv = self.stats["pivots"]
                # a pivot is valid only at the stationary point: before any other add
                if self._try_add(int(j), 1.0 if g[j] > 0 else -1.0, lam, allow_pivot=not added):
                    added = True
                if self.stats["pivots"] > npv:
                    break                      # a pivot moved beta: re-solve before more adds
            if not added:
                self.stats["iters"] += it
                return False
        self.stats["iters"] += it
        return False

    def _refine(self, lam, rounds=2):
        """Iterative refinement of the active-set KKT equations (fixed signs)."""
        k = len(self.A)
        if not k:
            return
        Ai = np.array(self.A)
        s = np.array(self.s)
        Rk = self.R[:k, :k]
        for _ in range(rounds):
            r = self.residual()
            e = self.C[:, Ai].T @ r - self.n * lam * s
            z = solve_triangular(Rk, e, trans="T", lower=False)
            dx = solve_triangular(Rk, z, lower=False)
            nb = self.beta[Ai] + dx
            if np.any((s != 0) & (nb * s <= 0)):
                return
            self.beta[Ai] = nb
            self.stats["refine"] += 1

    # ---------- model ----------
    def model(self):
        Ai = [a for a in self.A if self.beta[a] != 0.0]
        keys = [self.keys[a] for a in Ai]
        beta = np.array([self.beta[a] for a in Ai])
        b0 = self.ybar - float(np.dot(beta, self.cm[Ai])) if Ai else self.ybar
        return keys, beta, b0

    def nnz(self):
        return int(sum(1 for a in self.A if self.beta[a] != 0.0))


def pure_linear_keys(d, m, knots):
    """Products of linear terms (all knots at 0) of order <= m, for coordinates that have knot 0."""
    import itertools
    ok = [j for j in range(d) if len(knots[j]) and knots[j][-1] == 0.0]
    out = []
    for q in range(1, m + 1):
        for S in itertools.combinations(ok, q):
            out.append(tuple((j, 0.0) for j in S))
    return out


def run_path(Xtr, ytr, lambdas, knots, m, deg, Xte=None, unpen_linear=False, lat=True, skip=True,
             kkt_tol=1e-9, add_cap=200, progress=None, keep_models=True, prune_frac=0.99):
    """Exact lattice path on one problem. Every lam ends with a full-lattice certificate."""
    t0 = time.perf_counter()
    scr = Screen(Xtr, knots, m, deg, lat=lat, skip=skip)
    las = ActiveLasso(Xtr, ytr, deg, unpen_linear=unpen_linear)
    if unpen_linear:
        las.add_keys(pure_linear_keys(Xtr.shape[1], m, knots))
        # unpenalized columns enter the factor at once (sign 0)
        for j in range(las.p):
            if not las.pen[j]:
                las._try_add(j, 0.0, 0.0)
        las.solve(lambdas[0])
    recs, preds, models = [], [], []
    t_screen = t_solve = 0.0
    for li, lam in enumerate(lambdas):
        tl = time.perf_counter()
        las.prune(lam, frac=prune_frac)
        ts = time.perf_counter()
        las.solve(lam)                     # warm start: solve on the kept working set first
        t_solve += time.perf_counter() - ts
        r = las.residual()
        rounds, fail = 0, False
        while True:
            ts = time.perf_counter()
            out = scr.run(r, lam, tol=kkt_tol, top=add_cap)
            t_screen += time.perf_counter() - ts
            rounds += 1
            if out["certified"]:
                break
            las.prune(lam, frac=prune_frac)      # keep the working set small: active + near-active
            nadd = las.add_keys([k for k, _ in out["viol"]])
            ts = time.perf_counter()
            ok = las.solve(lam)
            t_solve += time.perf_counter() - ts
            r = las.residual()
            if nadd == 0:
                # violators are known columns: tighten the inner solve once, then give up
                las.solve(lam, tol=0.0)
                las._refine(lam, rounds=4)
                r = las.residual()
                out = scr.run(r, lam, tol=kkt_tol, top=add_cap)
                rounds += 1
                fail = not out["certified"]
                break
            if rounds > 200:
                fail = True
                break
        rec = dict(lam=float(lam), max_ratio=float(out["max_ratio"]), certified=bool(out["certified"]),
                   fail=fail, rounds=rounds, nnz=las.nnz(), p_ws=las.p, obj=las.objective(lam),
                   n_eval=out["n_eval"], n_tasks=out["n_tasks"], t=time.perf_counter() - tl)
        recs.append(rec)
        if Xte is not None:
            keys, beta, b0 = las.model()
            from .lattice import predict
            preds.append(predict(Xte, keys, beta, b0, deg))
        if keep_models:
            models.append(las.model())
        if progress is not None:
            progress(li, rec)
    info = dict(seconds=time.perf_counter() - t0, t_screen=t_screen, t_solve=t_solve,
                screen=dict(scr.stats), solver=dict(las.stats))
    return recs, preds, models, info, scr, las
