r"""R34: order tools for CatBoost leaf-rule members (rule depth sweep, order-split oracle).

This module imports runs/r33AB_rules.py (frozen; not edited) and adds:
- tree_orders: the interaction order of each oblivious tree = the number of distinct features on its split path.
  Every non-empty leaf of an oblivious tree has this order (all leaves test the same feature set).
- unique_design: unique-rule design Z = Phi_u diag(sqrt(k_r)) for a set of trees. k_r = the number of (tree, leaf)
  slots that give rule r. Then Z Z^T = the R33 leaf kernel K (exact), so a ridge on Z equals the R33 arm C ridge.
- PrimalPath / primal_final: the arm C ridge in the primal form (used when the unique rule count p < n / 2).
- rule_arrays / hoeffding_totals: an exact Hoeffding (functional ANOVA) split of any box-rule model under the product
  of the empirical training marginals (mu). For one box rule 1[x in B] = prod_j 1_j(x_j):
      1_j = p_j + (1_j - p_j),  so  F_S(x) = prod_{j not in S} p_j  prod_{j in S} (1_j(x_j) - p_j).
  The order-q total T_q(x) = sum_{|S| = q} F_S(x) comes from the elementary-symmetric recursion. It is linear in the
  model, so a CatBoost model (sum of leaf values x leaf boxes) and a ridge rule model use the same code. No sampling.
  The same pass gives the SYNTACTIC split: coef x 1[x in B] added to the bucket of the rule's order |B|.
- rule_summary: active rule count, rules for 90 / 99 % of the |coef| x support mass, unique feature subsets,
  counts and |coef| mass by order.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

import r33AB_rules as R

try:
    import numba as nb
except Exception:  # noqa: BLE001
    nb = None


# ================================================================================================ orders
def tree_orders(trees):
    return np.array([len(set(int(f) for f in t["feat"])) for t in trees], np.int64)


# ================================================================================================ unique design
def unique_design(trees, Xa, Xb_list):
    """Z for the fit rows Xa and each Xb in Xb_list (sparse csr, float64), the unique rules and their slot counts k."""
    ids, rules = R.rule_ids(trees)
    k = np.bincount(ids[ids >= 0], minlength=len(rules)).astype(float)
    s = 1.0 / np.sqrt(np.maximum(k, 1.0))
    out = []
    for X in [Xa] + list(Xb_list):
        P = R.rule_matrix(R.route(trees, X), ids, len(rules))   # value = k_r for a row in rule r
        out.append((P @ sp.diags(s)).tocsr())                    # value = sqrt(k_r)
    return out[0], out[1:], rules, k


class PrimalPath:
    """Ridge on Z (n x p dense or sparse) with an intercept: the primal form of the R33 dual BlockRidge without H."""

    def __init__(self, Z, y, Zv):
        Z = Z.toarray() if sp.issparse(Z) else np.asarray(Z, float)
        Zv = Zv.toarray() if sp.issparse(Zv) else np.asarray(Zv, float)
        self.ybar = float(np.mean(y))
        self.zbar = Z.mean(0)
        Zc = Z - self.zbar
        G = Zc.T @ Zc
        S, V = sla.eigh(G, check_finite=False)
        self.S = np.clip(S, 0.0, None)
        self.V = V
        self.b = V.T @ (Zc.T @ (np.asarray(y, float) - self.ybar))
        self.PV = (Zv - self.zbar) @ V

    def predict_path(self, lams):
        return np.stack([self.ybar + self.PV @ (self.b / (self.S + lr)) for lr in lams])


def primal_final(Z, y, Zv, lr, k):
    """Primal fit at lam_R = lr. Returns val predictions and the merged rule coefficients (beta_r = gamma_r sqrt(k_r): Z_r = sqrt(k_r) 1_r)
    and b0, so that f(x) = b0 + sum_r beta_r 1[x in r]."""
    Z = Z.toarray() if sp.issparse(Z) else np.asarray(Z, float)
    Zv = Zv.toarray() if sp.issparse(Zv) else np.asarray(Zv, float)
    ybar = float(np.mean(y))
    zbar = Z.mean(0)
    Zc = Z - zbar
    G = Zc.T @ Zc
    G[np.diag_indices_from(G)] += lr
    g = sla.solve(G, Zc.T @ (np.asarray(y, float) - ybar), assume_a="pos", check_finite=False)
    pv = ybar + (Zv - zbar) @ g
    coef = g * np.sqrt(np.maximum(k, 1.0))
    b0 = ybar - float(zbar @ g)
    return pv, dict(b0=b0, coef=coef, ybar=ybar, lr=lr)


# ================================================================================================ Hoeffding
def rule_arrays(rules, coef, Xref, dmax=None):
    """Pad rules to arrays: feat (R, D) int64 (-1 pad), lo / hi (R, D) float32, p (R, D) float64 = mu-probability of
    each interval (empirical marginal of Xref, float32 compare lo < x <= hi), coef (R,)."""
    X32 = np.asarray(Xref, np.float32)
    keep = [i for i in range(len(rules)) if coef[i] != 0 and rules[i] is not None]
    D = dmax or max([len(rules[i]) for i in keep] + [1])
    nR = len(keep)
    feat = -np.ones((nR, D), np.int64)
    lo = np.full((nR, D), -np.inf, np.float32)
    hi = np.full((nR, D), np.inf, np.float32)
    p = np.ones((nR, D))
    srt = [np.sort(X32[:, j]) for j in range(X32.shape[1])]
    n = len(X32)
    for a, i in enumerate(keep):
        for b, (f, l, h) in enumerate(rules[i]):
            feat[a, b], lo[a, b], hi[a, b] = f, np.float32(l), np.float32(h)
            cnt_h = n if not np.isfinite(h) else np.searchsorted(srt[f], np.float32(h), side="right")
            cnt_l = 0 if not np.isfinite(l) else np.searchsorted(srt[f], np.float32(l), side="right")
            p[a, b] = (cnt_h - cnt_l) / n
    return dict(feat=feat, lo=lo, hi=hi, p=p, coef=np.asarray(coef, float)[keep], D=D)


if nb is not None:
    @nb.njit(parallel=True, cache=True)
    def _hoeff(X, feat, lo, hi, p, coef, D):
        m = X.shape[0]
        nR = feat.shape[0]
        T = np.zeros((m, D + 1))
        Sy = np.zeros((m, D + 1))
        for i in nb.prange(m):
            E = np.zeros(D + 1)
            for r in range(nR):
                E[:] = 0.0
                E[0] = 1.0
                q = 0
                inside = True
                for b in range(D):
                    f = feat[r, b]
                    if f < 0:
                        break
                    x = X[i, f]
                    ind = 1.0 if (x > lo[r, b] and x <= hi[r, b]) else 0.0
                    if ind == 0.0:
                        inside = False
                    pj = p[r, b]
                    dl = ind - pj
                    for k in range(q + 1, 0, -1):
                        E[k] = pj * E[k] + dl * E[k - 1]
                    E[0] = pj * E[0]
                    q += 1
                c = coef[r]
                for k in range(q + 1):
                    T[i, k] += c * E[k]
                if inside:
                    Sy[i, q] += c
        return T, Sy


def hoeffding_totals(ra, X):
    """(T, Sy): T[:, q] = exact Hoeffding order-q total under mu; Sy[:, q] = syntactic order-q part (rules of order q).
    Both sum over q to the rule model minus its intercept."""
    X32 = np.ascontiguousarray(np.asarray(X, np.float32))
    if nb is None:
        raise RuntimeError("numba is required")
    return _hoeff(X32, ra["feat"], ra["lo"], ra["hi"], ra["p"], ra["coef"], ra["D"])


def cb_leaf_rules(parsed, sel=None):
    """CatBoost model as box rules: (rules, coef) with coef = scale x leaf value; empty leaves dropped. sel = tree
    indices to keep (None = all). The bias is not included."""
    rules, coef = [], []
    for t, tr in enumerate(parsed["trees"]):
        if sel is not None and t not in sel:
            continue
        for leaf in range(2 ** len(tr["feat"])):
            r = R.leaf_rule(tr, leaf)
            if r is None:
                continue
            rules.append(r)
            coef.append(parsed["scale"] * tr["values"][leaf])
    return rules, np.asarray(coef, float)


def order_var_shares(T):
    """Covariance shares by order: Cov(T_q, f) / Var(f), f = sum_q T_q (sums to 1), and Var(T_q) / Var(f)."""
    f = T.sum(1)
    v = float(np.var(f)) + 1e-300
    fc = f - f.mean()
    cov = [(float(np.mean((T[:, q] - T[:, q].mean()) * fc)) / v) for q in range(T.shape[1])]
    var = [float(np.var(T[:, q])) / v for q in range(T.shape[1])]
    return cov, var


# ================================================================================================ summaries
def rule_summary(rules, coef, Xref):
    X32 = np.asarray(Xref, np.float32)
    nz = np.flatnonzero(coef != 0)
    sup = np.zeros(len(nz))
    for a, i in enumerate(nz):
        m = np.ones(len(X32), bool)
        for f, lo, hi in rules[i]:
            m &= (X32[:, f] > np.float32(lo)) & (X32[:, f] <= np.float32(hi))
        sup[a] = m.mean()
    mass = np.abs(coef[nz]) * sup
    o = np.argsort(-mass)
    cm = np.cumsum(mass[o]) / max(mass.sum(), 1e-300)
    orders = np.array([len(rules[i]) for i in nz], int)
    subsets = {tuple(sorted(f for f, _, _ in rules[i])) for i in nz}
    D = max(orders.max(initial=0), 1)
    return dict(n_active=int(len(nz)), n_rules=len(rules),
                n90=int(np.searchsorted(cm, 0.90) + 1) if len(nz) else 0,
                n99=int(np.searchsorted(cm, 0.99) + 1) if len(nz) else 0,
                n_subsets=len(subsets),
                n_subsets90=len({tuple(sorted(f for f, _, _ in rules[nz[j]])) for j in o[:np.searchsorted(cm, 0.90) + 1]})
                if len(nz) else 0,
                order_counts=np.bincount(orders, minlength=D + 1).tolist(),
                order_mass=[float(mass[orders == q].sum() / max(mass.sum(), 1e-300)) for q in range(D + 1)])
