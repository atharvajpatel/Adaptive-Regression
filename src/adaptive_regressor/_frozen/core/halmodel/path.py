"""Certified LASSO path of one problem (the full training data or one CV training fold).

Loss "squared": (1/(2n)) ||y - b - H beta||^2 + lam ||beta||_1.
Loss "logistic": (1/n) sum_i [log(1 + e^eta_i) - y_i eta_i] + lam ||beta||_1, eta = b + H beta.

Outer loop at each lambda (working-set method):
  1. Solve on the working set W. Squared: one exact weighted LASSO (w = 1).
     Logistic: proximal Newton (IRLS). At each step, w = p (1 - p), z = eta + (y - p) / w, and we
     solve the weighted LASSO on W exactly (wlasso.py). A backtracking step keeps the objective down.
  2. Gradient vector v = y - b - H beta (squared) or v = y - p (logistic). The intercept is free,
     so sum(v) = 0 and the gradient of every column is H^T v / n. The exact engine (basis.py)
     searches ALL columns of the dictionary for |H^T v| / n > lam (1 + kkt_tol).
  3. Add the violators to W and go to 1. Stop when there is no violator and the equality gap on
     the support is <= kkt_tol. Then this lambda is certified.
The fit never sees rows outside its own problem.
"""
import numpy as np

from .wlasso import wlasso


def _sigmoid(t):
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    e = np.exp(t[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def logistic_loss(y, eta):
    return float(np.mean(np.logaddexp(0.0, eta) - y * eta))


def _ckey(k):
    """Canonical key order (round 21 det_ties): interaction order first, then the key tuple
    ((coordinate, knot), ...). It does not depend on threads, engines or the order of the screen."""
    return (len(k), tuple((int(j), float(u)) for j, u in k))


class Problem:
    def __init__(self, basis, X, y, loss, kkt_tol=1e-9, add_cap=200, prune_frac=0.5, det=False):
        self.basis = basis
        self.det = bool(det)              # round 21 det_ties: canonical working set (see _add_det)
        self.ties = 0                     # det_ties: twin events seen by _add_det
        self.twin_rule = "min"            # det_ties twin representative: "min" key or "mid" (median key of the class)
        self.twins = {}                   # det_ties: signature -> every key seen with it (the twin class)
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.n = self.X.shape[0]
        self.loss = loss
        self.kkt_tol = kkt_tol
        self.add_cap = add_cap
        self.prune_frac = prune_frac
        self.engine = basis.engine(self.X)
        if self.det:
            self.engine.det = True        # E2E engine: violator cut by (-|g|, column id), not by an unstable sort
        self.keys = []
        self.pos = {}
        self.seen = {}
        self.H = np.zeros((self.n, 0))
        self.beta = np.zeros(0)
        ybar = float(self.y.mean())
        if loss == "logistic":
            ybar = min(max(ybar, 1e-12), 1 - 1e-12)
            self.b = float(np.log(ybar / (1 - ybar)))
        else:
            self.b = ybar
        self.log = []

    # ---------- working set ----------
    def _add(self, keys):
        if self.det:
            return self._add_det(keys)
        new = []
        for k in keys:
            if k in self.pos:
                continue
            col = self.basis.columns(self.X, [k])[:, 0]
            sig = col.tobytes()
            if sig in self.seen:          # a twin of a column already in W (same values on these rows)
                continue
            self.seen[sig] = k
            self.pos[k] = len(self.keys)
            self.keys.append(k)
            new.append(col)
        if new:
            self.H = np.hstack([self.H, np.column_stack(new)])
            self.beta = np.concatenate([self.beta, np.zeros(len(new))])
        return len(new)

    def _add_det(self, keys):
        """Round 21 det_ties: _add with a fixed key order. The result depends on the SET of keys only.

        1. The new keys are taken in the canonical order ckey(k) = (order, key).
        2. Twin columns (equal on the rows of this problem) keep the representative with the smallest ckey
           (twin_rule "min"), or the lower median ckey of every twin seen so far (twin_rule "mid").
           When the representative changes, the new key takes the place of the old one (same column,
           same coefficient).
        3. The working set W is kept in canonical order. The active-set solve takes the first column in
           W among equal candidates, so its ties are resolved by the key order too.
        Returns the number of new columns (twin swaps are not counted).
        """
        new_k, new_c = [], []
        for k in sorted(set(keys), key=_ckey):
            if k in self.pos:
                continue
            col = self.basis.columns(self.X, [k])[:, 0]
            sig = col.tobytes()
            cls = self.twins.setdefault(sig, set())
            cls.add(k)
            old = self.seen.get(sig)
            if old is not None:
                self.ties += 1                         # a twin event (diagnostic only)
                if self.twin_rule == "mid":
                    srt = sorted(cls, key=_ckey)
                    k = srt[(len(srt) - 1) // 2]       # the lower median key of the twin class
                    if k == old:
                        continue
                if self.twin_rule == "mid" or _ckey(k) < _ckey(old):
                    self.seen[sig] = k
                    if old in self.pos:
                        i = self.pos.pop(old)
                        self.keys[i] = k
                        self.pos[k] = i
                    else:                              # the old twin is in this call's new list
                        j = new_k.index(old)
                        new_k[j] = k
                continue
            if self.twin_rule == "mid" and len(cls) > 1:   # a known class re-enters W (after a prune)
                srt = sorted(cls, key=_ckey)
                k = srt[(len(srt) - 1) // 2]
            self.seen[sig] = k
            new_k.append(k)
            new_c.append(col)
        if new_k:
            self.keys = self.keys + new_k
            self.H = np.hstack([self.H, np.column_stack(new_c)])
            self.beta = np.concatenate([self.beta, np.zeros(len(new_k))])
        order = sorted(range(len(self.keys)), key=lambda i: _ckey(self.keys[i]))
        if order != list(range(len(self.keys))):
            self.keys = [self.keys[i] for i in order]
            self.H = np.ascontiguousarray(self.H[:, order])
            self.beta = self.beta[order]
        self.pos = {k: i for i, k in enumerate(self.keys)}
        return len(new_k)

    def _prune(self, grad, lam):
        keep = np.flatnonzero((self.beta != 0.0) | (np.abs(grad) >= self.prune_frac * lam))
        if keep.size == len(self.keys):
            return
        drop = set(range(len(self.keys))) - set(keep.tolist())
        for j in drop:
            sig = self.H[:, j].tobytes()
            self.seen.pop(sig, None)
        self.keys = [self.keys[j] for j in keep]
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.H = np.ascontiguousarray(self.H[:, keep])
        self.beta = self.beta[keep]

    # ---------- fit on W ----------
    def eta(self):
        return self.b + self.H @ self.beta

    def gvec(self):
        """Gradient vector v (the gradient of column c is <h_c, v> / n)."""
        e = self.eta()
        return self.y - (e if self.loss == "squared" else _sigmoid(e))

    def objective(self, lam):
        e = self.eta()
        pen = lam * float(np.abs(self.beta).sum())
        if self.loss == "squared":
            r = self.y - e
            return 0.5 * float(r @ r) / self.n + pen
        return logistic_loss(self.y, e) + pen

    def _solve_ws(self, lam):
        if self.loss == "squared":
            w = np.ones(self.n)
            self.b, self.beta, info = wlasso(self.H, self.y, w, lam, self.beta)
            return info
        info = None
        f_old = self.objective(lam)
        for it in range(200):
            e = self.eta()
            p = _sigmoid(e)
            w = np.maximum(p * (1.0 - p), 1e-8)
            z = e + (self.y - p) / w
            b_new, beta_new, info = wlasso(self.H, z, w, lam, self.beta)
            b_old, beta_old = self.b, self.beta.copy()
            step = 1.0
            while True:
                self.b = b_old + step * (b_new - b_old)
                self.beta = beta_old + step * (beta_new - beta_old)
                f_new = self.objective(lam)
                if f_new <= f_old + 1e-14 * max(1.0, abs(f_old)) or step < 1e-6:
                    break
                step *= 0.5
            # true logistic KKT on W
            v = self.y - _sigmoid(self.eta())
            g = self.H.T @ v / self.n
            act = self.beta != 0.0
            eq = float(np.max(np.abs(g[act] - lam * np.sign(self.beta[act])))) / lam if act.any() else 0.0
            out = float(np.abs(g[~act]).max()) / lam if (~act).any() else 0.0
            icpt = abs(float(v.mean())) / lam
            info = dict(grad=g, eq_gap=eq, ws_ratio=out, iters=it + 1, icpt=icpt)
            done = eq <= 0.1 * self.kkt_tol and out <= 1.0 + 0.1 * self.kkt_tol and icpt <= 0.1 * self.kkt_tol
            if done or (abs(f_old - f_new) <= 1e-16 * max(1.0, abs(f_old)) and it > 3):
                break
            f_old = f_new
        return info

    def solve(self, lam, max_rounds=100):
        """Solve at lam and certify it on the whole dictionary. Returns a record."""
        if self.keys:
            g = self.H.T @ self.gvec() / self.n
            self._prune(g, lam)
        rounds = 0
        retries = 0
        while True:
            rounds += 1
            info = self._solve_ws(lam) if self.keys else None
            v = self.gvec()
            out = self.engine.screen(v, lam, tol=self.kkt_tol, top=self.add_cap)
            eq = info["eq_gap"] if info else 0.0
            if out["certified"] and eq <= self.kkt_tol:
                break
            added = self._add([k for k, _ in out["viol"]])
            if rounds >= max_rounds:
                break
            if added == 0:
                # The violators are in W already: the inner solve stopped early. Retry a few times.
                retries += 1
                if retries > 3:
                    break
        rec = dict(lam=float(lam), rounds=rounds, max_ratio=float(out["max_ratio"]), eq_gap=float(eq),
                   certified=bool(out["certified"] and eq <= self.kkt_tol), W=len(self.keys),
                   nnz=int(np.count_nonzero(self.beta)), objective=self.objective(lam))
        self.log.append(rec)
        return rec

    def solve_gen(self, lam, max_rounds=100):
        """solve() as a generator (round 19 batch_screen fast path). The same steps in the same order.

        It yields the gradient vector v of each round and receives the engine.screen(v, lam,
        tol=kkt_tol, top=add_cap) output, so one engine pass can serve several problems.
        It returns (StopIteration.value) the record of solve().
        """
        if self.keys:
            g = self.H.T @ self.gvec() / self.n
            self._prune(g, lam)
        rounds = 0
        retries = 0
        while True:
            rounds += 1
            info = self._solve_ws(lam) if self.keys else None
            v = self.gvec()
            out = yield v
            eq = info["eq_gap"] if info else 0.0
            if out["certified"] and eq <= self.kkt_tol:
                break
            added = self._add([k for k, _ in out["viol"]])
            if rounds >= max_rounds:
                break
            if added == 0:
                retries += 1
                if retries > 3:
                    break
        rec = dict(lam=float(lam), rounds=rounds, max_ratio=float(out["max_ratio"]), eq_gap=float(eq),
                   certified=bool(out["certified"] and eq <= self.kkt_tol), W=len(self.keys),
                   nnz=int(np.count_nonzero(self.beta)), objective=self.objective(lam))
        self.log.append(rec)
        return rec

    def model(self):
        nz = np.flatnonzero(self.beta)
        return [self.keys[j] for j in nz], self.beta[nz].copy(), float(self.b)

    def certify(self, lam):
        """From scratch: max over ALL columns of |g_c| / lam (full engine pass) and the eq gap."""
        v = self.gvec()
        out = self.engine.screen(v, lam, tol=self.kkt_tol, top=None, full=True)
        g = self.H.T @ v / self.n
        act = self.beta != 0.0
        eq = float(np.max(np.abs(g[act] - lam * np.sign(self.beta[act])))) / lam if act.any() else 0.0
        return dict(kkt_ratio=float(out["max_ratio"]), eq_gap=eq, intercept_grad=abs(float(v.mean())),
                    certified=bool(out["certified"] and eq <= self.kkt_tol))
