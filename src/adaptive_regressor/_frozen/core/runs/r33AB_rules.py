r"""R33-AB: CatBoost leaf rules as an explicit rule dictionary, matched random rules, and a two-block ridge solver.

Mandate: runs/logs/r10/DECISIONS_user.md, section "Round 33". CatBoost is a RULE-DISCOVERY step only. It runs inside
training rows. The exported model is an explicit equation over named rules on the original features (and the frozen
HAR members for arm D). The exported model never calls CatBoost.

Parts:
- cb_fit / parse_cb: fit CatBoost (oblivious trees), read its JSON export (splits, borders, leaf values, scale, bias).
- route: numpy leaf index of each row in each tree (float32 compare "x > border", as CatBoost). No CatBoost call.
- leaf_rules: each leaf as a conjunction of intervals lo < x_f <= hi on named features; interaction order.
- random_trees: matched random oblivious trees (same tree count, depth, repeated-feature pattern; random features;
  thresholds at split quantiles drawn from the CatBoost split-quantile distribution).
- leaf_kernel: K[i, j] = number of trees where row i and row j share a leaf (= Phi Phi^T for the leaf indicators).
- BlockRidge: ridge on [rule block, H block] with separate penalties. One eigh of the centred rule kernel gives the
  whole (lam_R, lam_H) path through Woodbury. final_fit: Cholesky solve plus the explicit primal coefficients.
- export / predict_export: rule list with coefficients, and its numpy predictor (the reconstruction check).
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import scipy.linalg as sla

try:
    import numba as nb
except Exception:  # noqa: BLE001
    nb = None


# ================================================================================================ CatBoost
def cb_fit(X, y, depth=6, iterations=1000, seed=0, threads=4):
    """CatBoost default (auto learning rate, fixed iterations, no early stopping, no eval set)."""
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(iterations=iterations, depth=depth, loss_function="RMSE", random_seed=seed,
                          thread_count=threads, verbose=False, allow_writing_files=False)
    m.fit(np.asarray(X, np.float32), np.asarray(y, float))
    return m


def parse_cb(model):
    """Oblivious trees from the CatBoost JSON export: list of dict(feat, border, values), scale, bias."""
    fd, f = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        model.save_model(f, format="json")
        j = json.load(open(f))
    finally:
        os.remove(f)
    ff = j["features_info"]["float_features"]
    fmap = {int(x["feature_index"]): int(x["flat_feature_index"]) for x in ff}
    nan_tr = {int(x["flat_feature_index"]): x.get("nan_value_treatment", "AsIs") for x in ff}
    assert not j["features_info"].get("categorical_features"), "categorical features are not supported here"
    trees = []
    for t in j["oblivious_trees"]:
        sp = t["splits"]
        assert all(s["split_type"] == "FloatFeature" for s in sp), "only float splits supported"
        trees.append(dict(feat=np.array([fmap[int(s["float_feature_index"])] for s in sp], np.int64),
                          border=np.array([s["border"] for s in sp], np.float32),
                          values=np.asarray(t["leaf_values"], float)))
    sb = j["scale_and_bias"]
    return dict(trees=trees, scale=float(sb[0]), bias=float(np.ravel(sb[1])[0]), nan=nan_tr)


def route(trees, X):
    """Leaf index (n, T) int32. Bit i of the index = (x_f > border) for split i of the tree (CatBoost order).
    NaN gives bit 0 (CatBoost "Min" / "AsIs" for a model fitted without NaN)."""
    X32 = np.asarray(X, np.float32)
    n = X32.shape[0]
    L = np.zeros((n, len(trees)), np.int32)
    for t, tr in enumerate(trees):
        idx = np.zeros(n, np.int32)
        for i, (f, b) in enumerate(zip(tr["feat"], tr["border"])):
            idx |= (X32[:, f] > b).astype(np.int32) << i
        L[:, t] = idx
    return L


def cb_reconstruct(parsed, X):
    """CatBoost prediction from the parsed leaf values (no CatBoost call)."""
    L = route(parsed["trees"], X)
    s = np.zeros(len(L))
    for t, tr in enumerate(parsed["trees"]):
        s += tr["values"][L[:, t]]
    return parsed["bias"] + parsed["scale"] * s, L


# ================================================================================================ rules
def leaf_rule(tr, leaf):
    """Canonical conjunction of one leaf: tuple of (feature, lo, hi) with lo < x_f <= hi (float32 bounds);
    None when the leaf is logically empty."""
    lo, hi = {}, {}
    for i, (f, b) in enumerate(zip(tr["feat"], tr["border"])):
        f, b = int(f), float(b)
        if (leaf >> i) & 1:
            lo[f] = max(lo.get(f, -np.inf), b)
        else:
            hi[f] = min(hi.get(f, np.inf), b)
    feats = sorted(set(lo) | set(hi))
    out = []
    for f in feats:
        a, c = lo.get(f, -np.inf), hi.get(f, np.inf)
        if a >= c:
            return None
        out.append((f, a, c))
    return tuple(out)


def rule_text(rule, names):
    parts = []
    for f, a, c in rule:
        nm = names[f] if names is not None else f"x{f}"
        if np.isfinite(a) and np.isfinite(c):
            parts.append(f"{a:.6g} < {nm} <= {c:.6g}")
        elif np.isfinite(a):
            parts.append(f"{nm} > {a:.6g}")
        else:
            parts.append(f"{nm} <= {c:.6g}")
    return " AND ".join(parts) if parts else "TRUE"


def rule_ids(trees):
    """Map each (tree, leaf) to a unique canonical rule id. Returns (ids (T, 2^depth) int64, -1 = empty), rules list."""
    depth = max(len(t["feat"]) for t in trees)
    ids = -np.ones((len(trees), 2 ** depth), np.int64)
    key, rules = {}, []
    for t, tr in enumerate(trees):
        for leaf in range(2 ** len(tr["feat"])):
            r = leaf_rule(tr, leaf)
            if r is None:
                continue
            if r not in key:
                key[r] = len(rules)
                rules.append(r)
            ids[t, leaf] = key[r]
    return ids, rules


def rule_matrix(L, ids, n_rules):
    """Sparse unique-rule indicator matrix (n, n_rules) with counts (a rule from k trees gets value k)."""
    import scipy.sparse as sp
    n, T = L.shape
    cols = ids[np.arange(T)[None, :], L].ravel()
    assert (cols >= 0).all(), "row routed to an empty leaf"
    rows = np.repeat(np.arange(n), T)
    return sp.csr_matrix((np.ones(n * T), (rows, cols)), shape=(n, n_rules))


# ================================================================================================ random rules
def random_trees(trees, Xfit, seed):
    """Matched random oblivious trees. Per CatBoost tree: same depth and same repeated-feature pattern; each distinct
    feature is replaced by a random distinct feature; each threshold is the empirical quantile (on the fit rows) of
    the new feature at a quantile q drawn from the pooled CatBoost split quantiles."""
    rng = np.random.default_rng(seed)
    X32 = np.asarray(Xfit, np.float32)
    d = X32.shape[1]
    qs = np.concatenate([[np.mean(X32[:, f] <= b) for f, b in zip(t["feat"], t["border"])] for t in trees])
    qs = np.clip(qs, 0.0, 1.0)
    out = []
    for t in trees:
        uniq = list(dict.fromkeys(int(f) for f in t["feat"]))
        new = rng.choice(d, size=len(uniq), replace=len(uniq) > d)
        fmap = dict(zip(uniq, new))
        feat = np.array([fmap[int(f)] for f in t["feat"]], np.int64)
        border = np.array([np.quantile(X32[:, f], rng.choice(qs)) for f in feat], np.float32)
        out.append(dict(feat=feat, border=border, values=np.zeros(2 ** len(feat))))
    return out


def split_quantiles(trees, Xfit):
    X32 = np.asarray(Xfit, np.float32)
    return np.concatenate([[np.mean(X32[:, f] <= b) for f, b in zip(t["feat"], t["border"])] for t in trees])


def rule_stats(L, trees, n_feat):
    """Support sizes (fraction of rows) of the non-empty leaves and the interaction order of each non-empty leaf."""
    sup, order = [], []
    n = L.shape[0]
    for t, tr in enumerate(trees):
        cnt = np.bincount(L[:, t], minlength=2 ** len(tr["feat"]))
        for leaf in np.flatnonzero(cnt):
            r = leaf_rule(tr, leaf)
            sup.append(cnt[leaf] / n)
            order.append(0 if r is None else len(r))
    return np.asarray(sup), np.asarray(order)


# ================================================================================================ leaf kernel
if nb is not None:
    @nb.njit(parallel=True, cache=True)
    def _leafk(La, rows, off, nb_rows):
        na, T = La.shape
        K = np.zeros((na, nb_rows))
        for i in nb.prange(na):
            for t in range(T):
                lf = La[i, t]
                for p in range(off[t, lf], off[t, lf + 1]):
                    K[i, rows[t, p]] += 1.0
        return K


def leaf_kernel(La, Lb, n_leaves):
    """K[i, j] = sum_t [La[i, t] == Lb[j, t]] (float64, exact integer counts)."""
    nbr, T = Lb.shape
    rows = np.argsort(Lb, axis=0, kind="stable").T.astype(np.int64).copy()            # (T, nb)
    cnt = np.stack([np.bincount(Lb[:, t], minlength=n_leaves) for t in range(T)])     # (T, nl)
    off = np.zeros((T, n_leaves + 1), np.int64)
    off[:, 1:] = np.cumsum(cnt, 1)
    if nb is not None:
        return _leafk(np.ascontiguousarray(La, np.int64), rows, off, nbr)
    K = np.zeros((La.shape[0], nbr))                                                  # slow fallback
    for t in range(T):
        K += (La[:, t][:, None] == Lb[:, t][None, :])
    return K


# ================================================================================================ ridge
def center_kernel(K, Kv=None):
    """Centre a train kernel (in place) and a val kernel (train-mean centring). Returns (Kc, Kvc, kbar, kk)."""
    kbar = K.mean(0)
    kk = kbar.mean()
    K -= kbar[None, :]
    K -= kbar[:, None]
    K += kk
    if Kv is not None:
        rv = Kv.mean(1)
        Kv -= kbar[None, :]
        Kv -= rv[:, None]
        Kv += kk
    return K, Kv, kbar, kk


class BlockRidge:
    """min |y - b - Phi beta - H a|^2 + lam_R |beta|^2 + lam_H |a|^2, dual form, all (lam_R, lam_H) from one eigh.
    K = Phi Phi^T (train x train), Kv = Phi_v Phi^T (val x train). H (n, m) / Hv (n_v, m) or None.
    lam_H = inf means no H block (rules only). lam_R = inf means no rule block (H only)."""

    def __init__(self, K, y, Kv, H=None, Hv=None):
        self.ybar = float(np.mean(y))
        yc = np.asarray(y, float) - self.ybar
        self.trK = float(np.trace(K))
        K, Kv, _, _ = center_kernel(K, Kv)
        self.trKc = float(np.trace(K))
        S, Q = sla.eigh(K, overwrite_a=True, check_finite=False, driver=os.environ.get("R33AB_EIGH", "evr"))
        self.S = np.clip(S, 0.0, None)
        self.Q = Q
        self.qy = Q.T @ yc
        self.PR = Kv @ Q                                                   # (n_v, n)
        self.H = H is not None
        if self.H:
            mu = H.mean(0)
            Hc, Hvc = H - mu, Hv - mu
            self.QH = Q.T @ Hc                                             # (n, m)
            self.Hvc = Hvc
            self.trH = float((Hc * Hc).sum())
        self.n = len(yc)

    def predict_path(self, lamsR, lamsH):
        """(len(lamsR), len(lamsH), n_v) val predictions."""
        out = np.empty((len(lamsR), len(lamsH), self.PR.shape[0]))
        for a, lr in enumerate(lamsR):
            d = 1.0 / (self.S / lr + 1.0)
            dq = d * self.qy
            for b, lh in enumerate(lamsH):
                if not np.isfinite(lh) or not self.H:
                    at = dq
                    out[a, b] = self.ybar + self.PR @ at / lr
                    continue
                QU = self.QH / np.sqrt(lh)
                G = np.eye(QU.shape[1]) + QU.T @ (d[:, None] * QU)
                t = QU.T @ dq
                at = dq - d * (QU @ np.linalg.solve(G, t))
                out[a, b] = self.ybar + self.PR @ at / lr + self.Hvc @ (self.QH.T @ at) / lh
        return out

    def edf(self, lr):
        return float(np.sum(self.S / (self.S + lr)))


def path_H_only(H, y, Hv, lamsH):
    """Ridge on the H block alone (diagnostic): (len(lamsH), n_v)."""
    ybar = float(np.mean(y))
    mu = H.mean(0)
    Hc, Hvc = H - mu, Hv - mu
    G = Hc.T @ Hc
    r = Hc.T @ (np.asarray(y, float) - ybar)
    return np.stack([ybar + Hvc @ np.linalg.solve(G + lh * np.eye(len(G)), r) for lh in lamsH])


def final_fit(K, y, Kv, lr, L=None, H=None, Hv=None, lh=np.inf, n_leaves=None):
    """Cholesky fit at (lr, lh). Returns predictions on the val rows and the explicit primal model:
    f(x) = b0 + sum_{t,l} beta[t, l] [leaf_t(x) = l] + sum_k a_k h_k(x).
    K is overwritten. L (n, T) = train leaf indices (for beta)."""
    n = len(y)
    ybar = float(np.mean(y))
    yc = np.asarray(y, float) - ybar
    kbar = K.mean(0)
    kk = kbar.mean()
    Kv_mean = Kv.mean(1)
    M = K
    M -= kbar[None, :]
    M -= kbar[:, None]
    M += kk
    M /= lr
    use_h = H is not None and np.isfinite(lh)
    if use_h:
        mu = H.mean(0)
        Hc = H - mu
        M += Hc @ Hc.T / lh
    M[np.diag_indices(n)] += 1.0
    cf = sla.cho_factor(M, overwrite_a=True, check_finite=False)
    alpha = sla.cho_solve(cf, yc, check_finite=False)
    assert abs(alpha.sum()) < 1e-6 * (np.abs(alpha).sum() + 1e-12), "alpha not orthogonal to 1"
    # kernel prediction (centred val kernel; alpha sums to 0, so only the column centring matters)
    pv = ybar + (Kv @ alpha - kbar @ alpha) / lr
    a = None
    if use_h:
        a = Hc.T @ alpha / lh
        pv = pv + (Hv - mu) @ a
    model = dict(ybar=ybar, lr=lr, lh=lh, a=a)
    if L is not None:
        T = L.shape[1]
        beta = np.zeros((T, n_leaves))
        for t in range(T):
            beta[t] = np.bincount(L[:, t], weights=alpha, minlength=n_leaves) / lr
        phibar_beta = float(beta[np.arange(T)[None, :], L].sum(1).mean())
        b0 = ybar - phibar_beta - (float(mu @ a) if use_h else 0.0)
        model.update(beta=beta, b0=b0)
        # generalization telemetry: |beta|, Rademacher bound of the ball {|beta| <= B}: B sqrt(sum_i |phi_i|^2) / n,
        # |phi_i|^2 = T (each row is in exactly one leaf per tree)
        bn = float(np.sqrt((beta ** 2).sum()))
        model["tele"] = dict(beta_norm=bn, rad_bound=bn * np.sqrt(T * n) / n, n_nonzero_beta=int((beta != 0).sum()))
    return pv, model


def predict_export(model, trees, X, Hx=None):
    """Explicit-equation prediction from the exported (tree, leaf) coefficients (numpy router, no CatBoost)."""
    L = route(trees, X)
    beta = model["beta"]
    f = model["b0"] + beta[np.arange(L.shape[1])[None, :], L].sum(1)
    if model.get("a") is not None:
        f = f + Hx @ model["a"]
    return f


def merge_rules(model, trees):
    """Merge identical canonical rules across trees (coefficients summed: exact). Returns (rules, coef)."""
    ids, rules = rule_ids(trees)
    beta = model["beta"]
    coef = np.zeros(len(rules))
    for t in range(ids.shape[0]):
        m = ids[t] >= 0
        np.add.at(coef, ids[t][m], beta[t][: ids.shape[1]][m])
    return rules, coef


def predict_merged(model, rules, coef, X, Hx=None):
    """Prediction from the merged canonical rule list (interval tests on named features only)."""
    X32 = np.asarray(X, np.float32)
    f = np.full(len(X32), model["b0"])
    for r, c in zip(rules, coef):
        if c == 0:
            continue
        m = np.ones(len(X32), bool)
        for fe, a, b in r:
            m &= (X32[:, fe] > np.float32(a)) & (X32[:, fe] <= np.float32(b))
        f += c * m
    if model.get("a") is not None:
        f = f + Hx @ model["a"]
    return f


def top_rules(rules, coef, names, Xfit, k=10):
    """Top-k rules by |coef| x support (fraction of fit rows), as text."""
    X32 = np.asarray(Xfit, np.float32)
    out = []
    for i in np.flatnonzero(coef != 0):
        m = np.ones(len(X32), bool)
        for fe, a, b in rules[i]:
            m &= (X32[:, fe] > np.float32(a)) & (X32[:, fe] <= np.float32(b))
        out.append(dict(rule=rule_text(rules[i], names), order=len(rules[i]), coef=float(coef[i]),
                        support=float(m.mean())))
    out.sort(key=lambda r: -abs(r["coef"]) * r["support"])
    return out[:k]
