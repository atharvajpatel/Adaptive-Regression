# ruff: noqa: C408, RUF046, SIM114, C401, RUF059
# (verbatim port of verified research code: style lints are not fixed, so the numeric code stays a text copy)
r"""Feature-level exact API (port of the verified research module har_feature.py). CPU. Reads a fitted work dir only.
Port: the numeric code is a text copy. Changes: the import of the core module, and two export helpers at the end
(rule_conditions_raw, make_grid: copies of the functions of the research script export_feature.py).

API (a = one ORIGINAL input feature; x = raw rows as for predict):
  FA = FeatureAPI(HARExplainer(work))
  FA.evaluate(X)                        exact deployed predictor from the stored coefficients: member values,
                                        active region per piecewise (region) member, score, clip, prediction.
  FA.explain_subset(X, S, kind)         one named subset S. kind "purified" (mu-centred Hoeffding term) or "raw"
                                        (the kernel's own expansion prod(1 + t) - 1 = sum_S prod_{j in S} t_j; rule
                                        member: the production F_S). Per member and region.
  FA.explain_feature(X, a)              ALL terms that contain a, as one factorized aggregate per member and region:
                                        purified  C_a(x) = sum_{S contains a} F_S(x)
                                        raw       R_a(x) = sum_{S contains a} F^raw_S(x)
                                        and, for the rule member, the explicit list of rules that contain a.
  FA.feature_complexity(a)              counts of explicit and implicit terms that contain a, per member and region.
  FA.feature_function(a, x, grid)       f(a = g, x_-a) for g in grid through the FULL deployed predictor (routers,
                                        boxes, stack weights, clip), with the per-member values and regions.
  FA.feature_breakpoints(a, x)          s0 knots, rule thresholds, router / box boundaries, clip crossings in RAW
                                        units of a (transformed thresholds are mapped back by bisection on the
                                        deployed, monotone input map).
  FA.delta(a, g1, g0, x)                f(g1, x_-a) - f(g0, x_-a), split by member (model-predicted change only).

Conventions (they must not be mixed):
  raw subset terms        anchor t = 0 (kernel expansion); intercept = wc; sum over all S = member value.
  purified subset terms   anchor = mu (product of the training marginals of the original variables); each F_S has
                          mean 0 in every variable of S; sum over all S = member value.
  feature aggregates      C_a and R_a contain EVERY interaction that contains a. An interaction {a, b} is in C_a
                          AND in C_b. So sum_a C_a is NOT the prediction minus the intercept (double counting).
                          Identity used to check C_a: f(x) - C_a(x) = E_{x'_a ~ mu_a} f(x'_a, x_-a).
                          Identity used to check R_a: f(x) - R_a(x) = f evaluated with every column factor of a set
                          to t = 0 (kernel) / with the rules that contain a removed (rule member).
  conditional change      feature_function / delta: the deployed prediction along a with x_-a fixed. Includes
                          region switches, stack weights and the clip. Not a causal effect.
  piecewise (region)      (E8 / E9 box, E10 / E11) C_a / R_a are given for the local function of the region that is active
  members                 at x (regional terms, regions as fitted). The region can change with a; that change is
                          only in feature_function / delta / breakpoints.
  E2 / E3              (kind "ga2m", module _ga2m) global members; raw = the member's own components, purified =
                          the same function re-purified under mu; breakpoints = the knots of the spline bases.
"""
from __future__ import annotations

import copy

import numpy as np

from . import _core as H


# ============================================================================================ term-level kernels
def _J(term, o):
    return np.flatnonzero(term.orig == o)


def smooth_contain(term, U, o):
    """(purified C_o, raw R_o) of one SmoothTerm (rbf / s1u) on rows U, local variable o. Exact."""
    import torch
    J = _J(term, o)
    n, M = len(U), len(term.L)
    pur, raw = np.zeros(n), np.zeros(n)
    nr = term._rows(n, M * term.d * 3)
    Jt = torch.as_tensor(J, device=term.dev)
    for a0 in range(0, n, nr):
        t = term.tau(U[a0:a0 + nr])                                   # (n, M, d)
        if term.order is None:
            lg = torch.log1p(t)
            lga = lg.index_select(2, Jt).sum(2)
            rest = torch.exp(lg.sum(2) - lga)                         # prod_{o' != o} G_o'
            Ga = torch.exp(lga)
            pur[a0:a0 + nr] = (((Ga - term.A[None, :, o]) * rest) @ term.C).cpu().numpy()
            raw[a0:a0 + nr] = ((torch.expm1(lga) * rest) @ term.C).cpu().numpy()
        else:
            ta = t.index_select(2, Jt)
            sa = ta.sum(2)
            wa = 0.5 * (sa * sa - (ta * ta).sum(2)) if term.order == 2 else 0.0 * sa
            S = t.sum(2)
            other = (S - sa) if term.order == 2 else 0.0 * S
            Esw = term.Esw[None, :, o]
            Es = term.Es[None, :, o]
            pur[a0:a0 + nr] = (((sa + wa - Esw) + (sa - Es) * other) @ term.C).cpu().numpy()
            raw[a0:a0 + nr] = (((sa + wa) + sa * other) @ term.C).cpu().numpy()
    lin = ((U[:, J] - term.mu_u[J]) * term.wl[J]).sum(1)
    return pur + lin - term.lin_mean[o], raw + lin


def s0_contain(term, U, o):
    """(purified C_o, raw R_o) of one S0Term (step kernel, all orders or order 2). Exact (integer counts)."""
    import torch
    J = _J(term, o)
    n, nk, nl = len(U), len(term.R), len(term.L)
    dev = term.dev
    Ut = H._t(U, dev)
    Lt = H._t(term.L, dev)
    wk = H._t(term.wk, dev)
    Jt = torch.as_tensor(J, device=dev)
    pur = torch.zeros(n, dtype=torch.float64, device=dev)
    raw = torch.zeros(n, dtype=torch.float64, device=dev)
    lg = float(np.log1p(term.gam))
    g = term.gam
    kc = max(1, int(H.CHUNK_EL // max(1, 3 * nl * n + n * term.d + nl * term.d)))
    for k0 in range(0, nk, kc):
        ks = np.arange(k0, min(nk, k0 + kc))
        Rk = H._t(term.R[ks], dev)
        A = (Ut[None] >= Rk[:, None, :]).to(torch.float32)                 # (kc, n, d)
        B = (Lt[None] >= Rk[:, None, :]).to(torch.float32)                 # (kc, nl, d)
        cnt = torch.bmm(A, B.transpose(1, 2)).round().to(torch.float64)    # (kc, n, nl)
        Aa, Ba = A.index_select(2, Jt), B.index_select(2, Jt)
        ca = torch.bmm(Aa, Ba.transpose(1, 2)).round().to(torch.float64)
        n1 = Ba.to(torch.float64).sum(2)                                   # (kc, nl) active state count
        n0 = (Ba.to(torch.float64) * H._t(term.alpha0[ks][:, J], dev)[:, None, :]).sum(2)
        q = H._t(term.q[ks, o], dev)[:, None]
        wC = H._t(term.wR[ks], dev)[:, None] * wk[None, :]                 # (kc, nl)
        if term.order is None:
            e1, e0 = torch.exp(n1 * lg), torch.exp(n0 * lg)
            Aexp = e0 + q * (e1 - e0)                                      # (kc, nl)
            Ga = torch.exp(ca * lg)
            rest = torch.exp((cnt - ca) * lg)
            pur += torch.einsum("knl,kl->n", (Ga - Aexp[:, None, :]) * rest, wC)
            raw += torch.einsum("knl,kl->n", torch.expm1(ca * lg) * rest, wC)
        else:
            s1, s0 = g * n1, g * n0
            w1, w0 = g * g * n1 * (n1 - 1) / 2, g * g * n0 * (n0 - 1) / 2
            Es = (s0 + q * (s1 - s0))[:, None, :]
            Esw = ((s0 + w0) + q * (s1 + w1 - s0 - w0))[:, None, :]
            sa = g * ca
            wa = g * g * ca * (ca - 1) / 2
            other = g * (cnt - ca)
            pur += torch.einsum("knl,kl->n", (sa + wa - Esw) + (sa - Es) * other, wC)
            raw += torch.einsum("knl,kl->n", (sa + wa) + sa * other, wC)
    lin = ((U[:, J] - term.mu_u[J]) * term.wl[J]).sum(1)
    return pur.cpu().numpy() + lin - term.lin_mean[o], raw.cpu().numpy() + lin


def kernel_contain(term, U, o):
    return s0_contain(term, U, o) if isinstance(term, H.S0Term) else smooth_contain(term, U, o)


def kernel_predict_zero(term, U, o):
    """Member value with every column factor t_j of variable o set to 0 (raw anchor), linear block of o removed.
    Independent arithmetic (whole-kernel evaluation), used to check R_o."""
    import torch
    J = _J(term, o)
    if isinstance(term, H.SmoothTerm):
        M = len(term.L)
        nr = term._rows(len(U), M * term.d * 2)
        out = []
        for a0 in range(0, len(U), nr):
            t = term.tau(U[a0:a0 + nr])
            t[:, :, J] = 0.0
            if term.order is None:
                K = torch.prod(1.0 + t, dim=2) - 1.0
            else:
                E = [torch.ones_like(t[:, :, 0])] + [torch.zeros_like(t[:, :, 0]) for _ in range(term.order)]
                for j in range(t.shape[2]):
                    for s in range(term.order, 0, -1):
                        E[s] = E[s] + t[:, :, j] * E[s - 1]
                K = sum(E[1:])
            out.append((K @ term.C).cpu().numpy())
        f = np.concatenate(out)
    else:
        nk, nl = len(term.R), len(term.L)
        Lt = H._t(term.L, term.dev)
        wk = H._t(term.wk, term.dev)
        cc = torch.arange(term.d + 1, dtype=torch.float64, device=term.dev)
        phi = torch.expm1(cc * float(np.log1p(term.gam))) if term.order is None else \
            term.gam * cc + term.gam ** 2 * cc * (cc - 1) / 2
        f = torch.zeros(len(U), dtype=torch.float64, device=term.dev)
        kc = max(1, int(H.CHUNK_EL // max(1, nl * (term.d + len(U)) + len(U) * term.d)))
        for k0 in range(0, nk, kc):
            ks = np.arange(k0, min(nk, k0 + kc))
            Rk = H._t(term.R[ks], term.dev)
            A = (H._t(U, term.dev)[None] >= Rk[:, None, :]).to(torch.float32)
            A[:, :, J] = 0.0
            B = (Lt[None] >= Rk[:, None, :]).to(torch.float32)
            cnt = torch.bmm(A, B.transpose(1, 2)).round().long()
            f += (H._t(term.wR[ks], term.dev)[:, None] * (phi[cnt] @ wk)).sum(0)
        f = f.cpu().numpy()
    keep = np.ones(term.d, bool)
    keep[J] = False
    return f + ((U - term.mu_u) * term.wl)[:, keep].sum(1) + term.wc


def kernel_raw_subset(term, U, S):
    """Raw (t = 0 anchored) term F^raw_S of one kernel member, S = tuple of local variables. S = () -> wc."""
    import torch
    n = len(U)
    if len(S) == 0:
        return np.full(n, term.wc)
    lin = ((U[:, _J(term, S[0])] - term.mu_u[_J(term, S[0])]) * term.wl[_J(term, S[0])]).sum(1) if len(S) == 1 \
        else np.zeros(n)
    if term.order is not None and len(S) > term.order:
        return lin
    if isinstance(term, H.SmoothTerm):
        out = np.zeros(n)
        nr = term._rows(n, len(term.L) * term.d * 2)
        for a0 in range(0, n, nr):
            t = term.tau(U[a0:a0 + nr])
            fac = None
            for o in S:
                tj = t[:, :, torch.as_tensor(_J(term, o), device=term.dev)]
                if term.order is None:
                    v = torch.expm1(torch.log1p(tj).sum(2))
                elif len(S) == 1:
                    sa = tj.sum(2)
                    v = sa + 0.5 * (sa * sa - (tj * tj).sum(2))
                else:
                    v = tj.sum(2)
                fac = v if fac is None else fac * v
            out[a0:a0 + nr] = (fac @ term.C).cpu().numpy()
        return out + lin
    nk, nl = len(term.R), len(term.L)
    Lt = H._t(term.L, term.dev)
    wk = H._t(term.wk, term.dev)
    lg = float(np.log1p(term.gam))
    g = term.gam
    f = torch.zeros(n, dtype=torch.float64, device=term.dev)
    kc = max(1, int(H.CHUNK_EL // max(1, (len(S) + 1) * nl * n + n * term.d)))
    for k0 in range(0, nk, kc):
        ks = np.arange(k0, min(nk, k0 + kc))
        Rk = H._t(term.R[ks], term.dev)
        A = (H._t(U, term.dev)[None] >= Rk[:, None, :]).to(torch.float32)
        B = (Lt[None] >= Rk[:, None, :]).to(torch.float32)
        fac = None
        for o in S:
            Jt = torch.as_tensor(_J(term, o), device=term.dev)
            c = torch.bmm(A.index_select(2, Jt), B.index_select(2, Jt).transpose(1, 2)).round().to(torch.float64)
            if term.order is None:
                v = torch.expm1(c * lg)
            elif len(S) == 1:
                v = g * c + g * g * c * (c - 1) / 2
            else:
                v = g * c
            fac = v if fac is None else fac * v
        f += torch.einsum("knl,kl->n", fac, H._t(term.wR[ks], term.dev)[:, None] * wk[None, :])
    return f.cpu().numpy() + lin


# ============================================================================================ rule member
def rule_contain(rt, U32, o):
    """(purified C_o, raw R_o, ids of the rules that contain o) of the rule member (local variable o)."""
    G = rt.Gall(U32)                                                     # (n, nR, qmax), padded = 1
    has = (rt.rv == o)                                                   # (nR, qmax)
    ids = np.flatnonzero(has.any(1))
    n = len(U32)
    if not len(ids):
        return np.zeros(n), np.zeros(n), ids
    pos = has[ids].argmax(1)
    Gi = G[:, ids, :]
    Ga = Gi[:, np.arange(len(ids)), pos]
    Aa = rt.Aall[ids, pos]
    full = np.prod(Gi, 2)
    rest = np.prod(np.where(np.arange(Gi.shape[2])[None, None, :] == pos[None, :, None], 1.0, Gi), 2)
    coef = rt.sm.coef[ids]
    return ((Ga - Aa[None]) * rest) @ coef, full @ coef, ids


def rule_predict_without(rt, U32, ids):
    sm = copy.copy(rt.sm)
    c = np.array(sm.coef, float).copy()
    c[ids] = 0.0
    sm.coef = c
    return sm.predict(U32)


# ============================================================================================ the API
class FeatureAPI:
    def __init__(self, ex):
        self.ex = ex
        self.V = list(ex.var_names)
        self.Xref = ex.Xref
        self.E = ex.E
        self.lo, self.hi = [float(v) for v in ex.stack["y_range"]]
        self._bp_cache = {}
        self.n_thr_total = {}

    # ---------------------------------------------------------------- frames
    def clean(self, X):
        return self.E.clean_frame(X, self.ex.pred.schema)

    def is_num(self, a):
        import pandas as pd
        s = self.Xref[a]
        return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)

    def frame(self, x, a, values):
        """Raw frame: the row x (1-row frame) repeated, column a set to values (raw units / levels)."""
        import pandas as pd
        F = pd.concat([x] * len(values), ignore_index=True)
        if self.is_num(a):
            F[a] = np.asarray(values, float)
        else:
            col = x[a]
            if isinstance(col.dtype, pd.CategoricalDtype):
                cats = list(col.cat.categories) + [v for v in values if v not in set(col.cat.categories)]
                F[a] = pd.Categorical(list(values), categories=cats)
            else:
                F[a] = np.asarray(values, dtype=object)
        return F

    # ---------------------------------------------------------------- exact evaluator
    def _members(self):
        for jcol, ((kind, aid), wj) in enumerate(zip(self.ex.names, self.ex.w)):
            key = f"{kind}:{aid}"
            if key in self.ex.members:
                yield jcol, key, wj, self.ex.members[key]

    def evaluate(self, X, clean=True):
        Xc = self.clean(X) if clean else X
        n = len(Xc)
        cols = np.zeros((n, len(self.ex.w)))
        regions, member_vals = {}, {}
        for jcol, key, wj, mm in self._members():
            if mm["kind"] == "rule":
                v = mm["term"].predict(Xc)
            elif mm["kind"] in ("linear", "ga2m"):
                v = mm["term"].predict(Xc)
            else:
                v = np.zeros(n)
                lab = np.empty(n, object)
                for gname, msk, term in self.ex.gates(mm, Xc):
                    ii = np.flatnonzero(msk)
                    lab[ii] = gname
                    if len(ii):
                        v[ii] = term.predict(term.u(Xc.iloc[ii].reset_index(drop=True)))
                if mm["kind"] != "kernel":
                    regions[key] = lab
            cols[:, jcol] = v
            member_vals[key] = wj * v
        b0 = float(self.ex.stack.get("b0", 0.0))
        score = b0 + cols @ self.ex.w
        pred = np.clip(score, self.lo, self.hi)
        return dict(score=score, pred=pred, delta_clip=pred - score, member_values=member_vals, regions=regions,
                    b0=b0, clipped=(pred != score))

    # ---------------------------------------------------------------- per (member, gate) term lists
    def parts(self, Xc):
        """(key, gate, mask, term, weight, kind) for every member and gate on the rows of Xc."""
        out = []
        n = len(Xc)
        for jcol, key, wj, mm in self._members():
            if mm["kind"] in ("rule", "linear", "ga2m"):
                out.append((key, "global", np.ones(n, bool), mm["term"], wj, mm["kind"]))
            else:
                for gname, msk, term in self.ex.gates(mm, Xc):
                    out.append((key, gname, msk, term, wj, "kernel"))
        return out

    # ---------------------------------------------------------------- 1. named subset
    def explain_subset(self, X, S, kind="purified"):
        Xc = self.clean(X)
        n = len(Xc)
        S = tuple(S)
        res, tot = {}, np.zeros(n)
        for key, gname, msk, term, wj, k in self.parts(Xc):
            v = np.zeros(n)
            ii = np.flatnonzero(msk)
            if not all(s in term.var_names for s in S):
                res[(key, gname)] = v
                continue
            loc = tuple(sorted(term.var_names.index(s) for s in S))
            if k == "rule":
                if kind == "purified":
                    p = term.purified(Xc)
                    v = term.intercept * np.ones(n) if not loc else p.get(loc, np.zeros(n))
                else:
                    raw, b0 = term.raw(Xc)
                    v = np.full(n, b0) if not loc else raw.get(loc, np.zeros(n))
            elif k == "linear":
                e = term.explain(Xc)
                if not loc:
                    v = np.full(n, e["intercept"]) if kind == "purified" else np.full(n, e["intercept"] - 0.0)
                elif len(loc) == 1:
                    v = e["mains"][:, loc[0]] if kind == "purified" else e["mains"][:, loc[0]] + term.mean[loc[0]]
                if kind == "raw" and not loc:
                    v = np.full(n, term.intercept - term.mean.sum())
            elif k == "ga2m":
                if not loc:
                    v = np.full(n, term.intercept if kind == "purified" else term.intercept_raw)
                else:
                    d = term.purified(Xc) if kind == "purified" else term.raw(Xc)
                    v = d.get(loc, np.zeros(n))
            elif len(ii):
                U = term.u(Xc.iloc[ii].reset_index(drop=True))
                v[ii] = term.subsets(U, [loc])[:, 0] if kind == "purified" else kernel_raw_subset(term, U, loc)
            res[(key, gname)] = wj * v
            tot += wj * v
        return dict(total=tot, by_part=res, kind=kind, S=S)

    # ---------------------------------------------------------------- 2. every term that contains a
    def explain_feature(self, X, a, with_rules=True):
        Xc = self.clean(X)
        n = len(Xc)
        res = {}
        pur_tot, raw_tot = np.zeros(n), np.zeros(n)
        for key, gname, msk, term, wj, k in self.parts(Xc):
            p, r = np.zeros(n), np.zeros(n)
            extra = None
            if a in term.var_names:
                o = term.var_names.index(a)
                ii = np.flatnonzero(msk)
                if k == "rule":
                    p, r, ids = rule_contain(term, term.u(Xc), o)
                    extra = dict(rule_ids=ids)
                elif k == "linear":
                    e = term.explain(Xc)
                    p = e["mains"][:, o]
                    r = p + term.mean[o]
                elif k == "ga2m":
                    p, r = term.contain(Xc, o)
                elif len(ii):
                    U = term.u(Xc.iloc[ii].reset_index(drop=True))
                    p[ii], r[ii] = kernel_contain(term, U, o)
            res[(key, gname)] = dict(purified=wj * p, raw=wj * r, weight=wj, mask=msk, extra=extra)
            pur_tot += wj * p
            raw_tot += wj * r
        out = dict(purified=pur_tot, raw=raw_tot, by_part=res, feature=a)
        if with_rules:
            out["rules"] = self.rules_containing(a)
        return out

    def rules_containing(self, a, max_list=None):
        rt = None
        for _, key, wj, mm in self._members():
            if mm["kind"] == "rule":
                rt, w = mm["term"], wj
        if rt is None or a not in rt.var_names:
            return []
        o = rt.var_names.index(a)
        names = list(rt.im.names)
        out = []
        for i in np.flatnonzero((rt.rv == o).any(1)):
            conds = [dict(column=names[f], lo_u=float(lo), hi_u=float(hi), var=rt.var_names[int(rt.orig[f])])
                     for f, lo, hi in rt.sm.rules[i]]
            out.append(dict(rule=int(i), coef=float(rt.sm.coef[i]), weighted_coef=float(w * rt.sm.coef[i]),
                            order=int(rt.q[i]), vars=[rt.var_names[v] for v in rt.rule_vars[i]], conditions=conds))
            if max_list and len(out) >= max_list:
                break
        return out

    # ---------------------------------------------------------------- 3. complexity
    def feature_complexity(self, a, x=None):
        rows = []
        Xc = self.clean(x) if x is not None else None
        for jcol, key, wj, mm in self._members():
            if mm["kind"] == "linear":
                t = mm["term"]
                nz = 0
                for m in t.mods:
                    W, _ = m._coef()
                    nz += int(sum(1 for j, c in enumerate(m.names_) if c == a and W[0, j] != 0.0))
                rows.append(dict(member=key, gate="global", kind="linear", explicit_linear_coefs=nz,
                                 n_models=len(t.mods), implicit_subsets_with_a=1 if nz else 0))
                continue
            if mm["kind"] == "ga2m":
                rows.append(dict(member=key, gate="global", **mm["term"].complexity(a)))
                continue
            if mm["kind"] == "rule":
                t = mm["term"]
                if a not in t.var_names:
                    rows.append(dict(member=key, gate="global", kind="rule", explicit_rules_with_a=0))
                    continue
                o = t.var_names.index(a)
                ids = np.flatnonzero((t.rv == o).any(1))
                qs = np.bincount(t.q[ids], minlength=int(t.q.max()) + 1)[1:] if len(ids) else []
                thr = set()
                for i in ids:
                    for f, lo, hi in t.sm.rules[i]:
                        if int(t.orig[f]) == o:
                            thr.update(v for v in (float(lo), float(hi)) if np.isfinite(v))
                partners = sorted({v for i in ids for v in t.rule_vars[i]} - {o})
                rows.append(dict(member=key, gate="global", kind="rule", explicit_rules_with_a=int(len(ids)),
                                 rules_by_order={int(q + 1): int(c) for q, c in enumerate(qs) if c},
                                 distinct_thresholds_on_a=len(thr), partner_variables=len(partners),
                                 nonzero_purified_subsets_with_a=int(sum(2 ** (int(t.q[i]) - 1) for i in ids)),
                                 note="purified subsets counted with multiplicity across rules (upper bound)"))
                continue
            gl = self.ex.gates(mm, Xc) if Xc is not None else (
                [("global", None, mm["term"])] if mm["kind"] == "kernel" else
                [(f"region{k}", None, t) for k, t in enumerate(mm["locals"])] +
                ([("fallback_global", None, mm["glob"])] if "glob" in mm else []))
            router_dep = None
            if mm["kind"] == "routed":
                router_dep = a in list(mm["obj"].router.features)
            elif mm["kind"] == "piecewise_box":
                r = mm["obj"].m.router
                router_dep = a in r.orig
            for gname, msk, term in gl:
                if Xc is not None and not msk.any():
                    continue
                rows.append(dict(member=key, gate=gname, router_uses_a=router_dep, **self._kernel_complexity(term, a)))
        return rows

    def _kernel_complexity(self, term, a):
        fam = getattr(term.m, "family", "s0")
        if a not in term.var_names:
            return dict(kind=f"{fam}/o{term.order or 'A'}", depends_on_a=False)
        o = term.var_names.index(a)
        J = _J(term, o)
        D, M = term.D, len(term.L)
        lin = int(np.sum(term.wl[J] != 0.0))
        out = dict(kind=f"{fam}/o{term.order or 'A'}", columns_of_a=len(J), explicit_linear_coefs=lin, D=D)
        if isinstance(term, H.S0Term):
            b = (term.L[None, :, J] >= term.R[:, None, J])                   # (nk, nl, |J|)
            n1 = b.sum(2)
            n0 = (b * term.alpha0[:, None, J]).sum(2)
            dep = (n1 != n0) & (term.q[:, o][:, None] > 0) & (term.q[:, o][:, None] < 1)
            knots = np.unique(term.R[:, J[0]]) if len(J) == 1 else np.zeros(0)
            out.update(atoms_total=int(len(term.R) * M), atoms_depending_on_a=int(dep.sum()),
                       knots_on_a=int(len(knots)) if len(J) == 1 else None,
                       compact_factorized_terms=int(dep.sum()))
        else:
            out.update(atoms_total=M, atoms_depending_on_a=M, compact_factorized_terms=M,
                       knots_on_a=None)
        if term.order is None:
            out["represented_subsets_with_a"] = f"2^{D - 1}" if D > 60 else int(2 ** (D - 1))
        else:
            out["represented_subsets_with_a"] = int(sum(__import__("math").comb(D - 1, q - 1)
                                                        for q in range(1, term.order + 1)))
        return out

    # ---------------------------------------------------------------- 4. conditional response
    def feature_function(self, a, x, grid):
        F = self.frame(x, a, list(grid))
        ev = self.evaluate(F)
        ev["grid"] = np.asarray(grid, object if not self.is_num(a) else float)
        ev["frame"] = F
        return ev

    def delta(self, a, g1, g0, x):
        ev = self.feature_function(a, x, [g0, g1])
        d = dict(total=float(ev["pred"][1] - ev["pred"][0]), score=float(ev["score"][1] - ev["score"][0]),
                 clip=float(ev["delta_clip"][1] - ev["delta_clip"][0]),
                 members={k: float(v[1] - v[0]) for k, v in ev["member_values"].items()},
                 regions={k: (str(v[0]), str(v[1])) for k, v in ev["regions"].items()},
                 note="model-predicted change of the deployed prediction; not a causal effect")
        return d


    # ---------------------------------------------------------------- batched breakpoint search (all features)
    def _uframe(self, x, items, vals):
        """Frame of len(vals) rows: row k = x with feature items[k] set to vals[k] (numeric features only)."""
        import pandas as pd
        F = pd.concat([x] * len(vals), ignore_index=True)
        feats = np.array(items, object)
        for a in dict.fromkeys(items):
            ii = np.flatnonzero(feats == a)
            col = F[a].to_numpy(float).copy()
            col[ii] = vals[ii]
            F[a] = col
        return F

    def _batch_bisect(self, x, items, cols, thr, ufun, strict, iters=80):
        """items[k]: feature, cols[k]: column of u, thr[k]: threshold. Predicate: u >= thr (strict False) or
        u > thr (float32, strict True). Returns (t1, t0): smallest raw t with the predicate true, and the largest
        tested t below it with the predicate false (nan when the predicate does not change in the bracket)."""
        n = len(items)
        if n == 0:
            return np.zeros(0), np.zeros(0)
        br = {a: self._bracket(a) for a in dict.fromkeys(items)}
        L = np.array([br[a][0] for a in items], float)
        R = np.array([br[a][1] for a in items], float)
        cols = np.asarray(cols)
        thr = np.asarray(thr, float)

        def P(vals):
            U = ufun(self.clean(self._uframe(x, items, vals)))
            u = U[np.arange(n), cols]
            return (u.astype(np.float32) > thr.astype(np.float32)) if strict else (u >= thr)
        okL, okR = P(L), P(R)
        valid = (~okL) & okR
        for _ in range(iters):
            if np.all((R - L) <= np.spacing(np.maximum(np.abs(L), np.abs(R))) * 2):
                break
            mid = 0.5 * (L + R)
            ok = P(mid)
            R = np.where(ok, mid, R)
            L = np.where(ok, L, mid)
        return np.where(valid, R, np.nan), np.where(valid, L, np.nan)

    def precompute_breaks(self, x, feats, max_per=None):
        """Fill the knot / rule-threshold cache for all numeric feats with one batched bisection per term."""
        feats = [a for a in feats if self.is_num(a)]
        for jcol, key, wj, mm in self._members():
            if mm["kind"] in ("linear", "ga2m"):
                continue
            if mm["kind"] == "rule":
                rt = mm["term"]
                items, cols, thr, keys = [], [], [], []
                for a in feats:
                    if a not in rt.var_names:
                        continue
                    o = rt.var_names.index(a)
                    cs = {}
                    for i in np.flatnonzero((rt.rv == o).any(1)):
                        for f, l, h in rt.sm.rules[i]:
                            if int(rt.orig[f]) == o:
                                cs.setdefault(int(f), set()).update(v for v in (float(l), float(h)) if np.isfinite(v))
                    for f, th in cs.items():
                        th = np.array(sorted(th))
                        self.n_thr_total[(a, "rule")] = self.n_thr_total.get((a, "rule"), 0) + len(th)
                        if max_per and len(th) > max_per:
                            th = th[np.unique(np.linspace(0, len(th) - 1, max_per).round().astype(int))]
                        if ("rule", id(rt), f) in self._bp_cache:
                            continue
                        keys.append((("rule", id(rt), f), th, len(items)))
                        items += [a] * len(th)
                        cols += [f] * len(th)
                        thr += list(th)
                t1, t0 = self._batch_bisect(x, items, cols, thr, rt.u, True)
                for ck, th, s0 in keys:
                    self._bp_cache[ck] = (th, t1[s0:s0 + len(th)], t0[s0:s0 + len(th)])
                continue
            terms = [mm["term"]] if mm["kind"] == "kernel" else list(mm["locals"]) + ([mm["glob"]] if "glob" in mm else [])
            for term in terms:
                if not isinstance(term, H.S0Term):
                    continue
                items, cols, thr, keys = [], [], [], []
                for a in feats:
                    if a not in term.var_names:
                        continue
                    J = _J(term, term.var_names.index(a))
                    if len(J) != 1 or (id(term), J[0]) in self._bp_cache:
                        continue
                    r = np.unique(term.R[:, J[0]])
                    self.n_thr_total[(a, "knot")] = self.n_thr_total.get((a, "knot"), 0) + len(r)
                    if max_per and len(r) > max_per:
                        r = r[np.unique(np.linspace(0, len(r) - 1, max_per).round().astype(int))]
                    keys.append(((id(term), J[0]), r, len(items)))
                    items += [a] * len(r)
                    cols += [J[0]] * len(r)
                    thr += list(r)
                t1, t0 = self._batch_bisect(x, items, cols, thr, term.u, False)
                for ck, r, s0 in keys:
                    self._bp_cache[ck] = (r, t1[s0:s0 + len(r)], t0[s0:s0 + len(r)])

    # ---------------------------------------------------------------- 5. breakpoints
    def _bisect(self, x, a, pred_fn, thr, lo, hi, iters=80):
        """For each threshold: the smallest raw value t in (lo, hi] with pred_fn(u(t), thr) True (monotone).
        Returns t (nan if the predicate does not change inside the bracket)."""
        thr = np.asarray(thr, float)
        L = np.full(len(thr), float(lo))
        R = np.full(len(thr), float(hi))
        okL = pred_fn(self.frame(x, a, L), thr)
        okR = pred_fn(self.frame(x, a, R), thr)
        valid = (~okL) & okR
        for _ in range(iters):
            mid = 0.5 * (L + R)
            if np.all((R - L) <= np.spacing(np.maximum(np.abs(L), np.abs(R))) * 2):
                break
            ok = pred_fn(self.frame(x, a, mid), thr)
            R = np.where(ok, mid, R)
            L = np.where(ok, L, mid)
        return np.where(valid, R, np.nan), np.where(valid, L, np.nan)

    def _bracket(self, a):
        v = self.Xref[a].to_numpy(float)
        v = v[np.isfinite(v)]
        lo, hi = float(v.min()), float(v.max())
        r = max(hi - lo, 1.0)
        return lo - r, hi + r

    def feature_breakpoints(self, a, x, grid=None, with_clip=True):
        """All points where the deployed prediction can jump or switch, in raw units of a. x: 1-row raw frame."""
        out = dict(feature=a, knots=[], rule_thresholds=[], routing=[], clip=[], categorical=not self.is_num(a))
        if not self.is_num(a):
            out["levels"] = sorted(map(str, self.Xref[a].astype(str).unique()))
            return out
        lo, hi = self._bracket(a)
        Xc = self.clean(x)
        for jcol, key, wj, mm in self._members():
            if mm["kind"] == "linear":
                continue
            if mm["kind"] == "ga2m":                  # spline / hinge breakpoints: an affine map of the raw value
                for t in mm["term"].knots(a):
                    out["knots"].append(dict(member=key, gate="global", u_knot=t, raw=t,
                                             raw_below=float(np.nextafter(t, -np.inf))))
                continue
            if mm["kind"] == "rule":
                out["rule_thresholds"] += self._rule_breaks(mm["term"], a, x, lo, hi, key)
                continue
            terms = [("global", mm["term"])] if mm["kind"] == "kernel" else \
                [(f"region{k}", t) for k, t in enumerate(mm["locals"])] + \
                ([("fallback_global", mm["glob"])] if "glob" in mm else [])
            for gname, term in terms:
                if isinstance(term, H.S0Term) and a in term.var_names:
                    o = term.var_names.index(a)
                    J = _J(term, o)
                    if len(J) != 1:
                        continue
                    j = J[0]
                    ck = (id(term), j)
                    if ck not in self._bp_cache:
                        r = np.unique(term.R[:, j])

                        def pf(F, thr, term=term, j=j):
                            return term.u(self.clean(F))[:, j] >= thr
                        t1, t0 = self._bisect(x, a, pf, r, lo, hi)
                        self._bp_cache[ck] = (r, t1, t0)
                    r, t1, t0 = self._bp_cache[ck]
                    for rr, a1, a0_ in zip(r, t1, t0):
                        if np.isfinite(a1):
                            out["knots"].append(dict(member=key, gate=gname, u_knot=float(rr), raw=float(a1),
                                                     raw_below=float(a0_)))
            if mm["kind"] in ("routed", "piecewise_box"):
                seen = set()
                for b in self._route_breaks(mm, key, a, Xc, x):
                    k = (b["kind"], round(b["raw"], 12), b.get("from_state"), b.get("to_state"))
                    if k not in seen:
                        seen.add(k)
                        out["routing"].append(b)
        if with_clip and grid is not None:
            out["clip"] = self._clip_breaks(a, x, grid)
        return out

    def _rule_breaks(self, rt, a, x, lo, hi, key):
        if a not in rt.var_names:
            return []
        o = rt.var_names.index(a)
        res = []
        cols = {}
        for i in np.flatnonzero((rt.rv == o).any(1)):
            for f, l, h in rt.sm.rules[i]:
                if int(rt.orig[f]) == o:
                    cols.setdefault(int(f), set()).update(v for v in (float(l), float(h)) if np.isfinite(v))
        for f, thr in cols.items():
            thr = np.array(sorted(thr))
            ck = ("rule", id(rt), f)
            if ck not in self._bp_cache:
                def pf(F, th, f=f):
                    return rt.u(self.clean(F))[:, f] > th.astype(np.float32)
                t1, t0 = self._bisect(x, a, pf, thr, lo, hi)
                self._bp_cache[ck] = (thr, t1, t0)
            thr, t1, t0 = self._bp_cache[ck]
            for th, a1, a0_ in zip(thr, t1, t0):
                if np.isfinite(a1):
                    res.append(dict(member=key, column=str(rt.im.names[f]), u_threshold=float(th), raw=float(a1),
                                    raw_below=float(a0_)))
        return res

    def _route_breaks(self, mm, key, a, Xc, x):
        """Analytic switch points of the router / box along a (x_-a fixed), confirmed by the deployed router."""
        res = []
        if mm["kind"] == "routed":
            rr = mm["obj"].router
            if type(rr).__name__ != "ThresholdRouter":
                raise NotImplementedError(type(rr).__name__)
            for f, T in zip(rr.features, rr.thresholds):
                if f == a:
                    for t in T:
                        res.append(dict(member=key, kind="threshold router", raw=float(t),
                                        rule="region = #{thresholds < x}; x = t stays in the lower region"))
            return res
        sm = mm["obj"].m
        r, env = sm.router, sm.env
        if a not in r.num:
            return res
        E = r.encode(Xc)[0]
        ca = r.num.index(a)
        cands = []
        if ca in list(np.asarray(r.cols)):
            p = list(np.asarray(r.cols)).index(ca)
            z = (E[r.cols] - r.mu) / r.sd
            Rk = ((z[None, :] - r.C) ** 2).sum(1) - (z[p] - r.C[:, p]) ** 2
            K = len(r.C)
            for k in range(K):
                for m in range(k + 1, K):
                    dc = r.C[k, p] - r.C[m, p]
                    if dc != 0:
                        zs = (Rk[k] - Rk[m] + r.C[k, p] ** 2 - r.C[m, p] ** 2) / (2 * dc)
                        cands.append(("kmeans cell", float(zs * r.sd[p] + r.mu[p])))
        for k in range(len(env.lo)):
            cands.append(("box lower edge", float(env.lo[k, ca])))
            cands.append(("box upper edge", float(env.hi[k, ca])))
        if not cands:
            return res
        t = np.array([c[1] for c in cands])
        eps = np.maximum(np.abs(t), 1.0) * 1e-9
        F = self.frame(x, a, np.concatenate([t - eps, t + eps]))
        Fc = self.clean(F)
        Ee = r.encode(Fc)
        lab = r.assign_E(Ee)
        ins = env.inside(Ee)[np.arange(len(Fc)), lab]
        st = np.where(ins, lab, -1)
        m = len(t)
        for i, (kind, tv) in enumerate(cands):
            if st[i] != st[m + i]:
                res.append(dict(member=key, kind=kind, raw=tv,
                                from_state=("fallback" if st[i] < 0 else f"cell{st[i]}"),
                                to_state=("fallback" if st[m + i] < 0 else f"cell{st[m + i]}")))
        return res

    def _clip_breaks(self, a, x, grid, iters=11, k=33):
        """Crossings of the score with y_min / y_max along a: sign changes on the grid, refined by k-point
        subdivision (each round shrinks the bracket k - 1 times; 11 rounds reach float resolution)."""
        g = np.sort(np.asarray(grid, float))
        ev = self.evaluate(self.frame(x, a, g))
        res = []
        for bound, name in ((self.hi, "y_max"), (self.lo, "y_min")):
            s = np.sign(ev["score"] - bound)
            idx = np.flatnonzero(s[:-1] * s[1:] < 0)
            for i in idx:
                L, R, sL = g[i], g[i + 1], s[i]
                for _ in range(iters):
                    if R - L <= np.spacing(max(abs(L), abs(R))) * 4:
                        break
                    t = np.linspace(L, R, k)
                    st = np.sign(self.evaluate(self.frame(x, a, t))["score"] - bound)
                    j = int(np.flatnonzero(st != sL)[0])
                    L, R = t[j - 1], t[j]
                res.append(dict(bound=name, value=bound, raw=float(0.5 * (L + R)), width=float(R - L)))
        return res


# ============================================================================================ export helpers
def rule_conditions_raw(FA, rt, rule_ids, x):
    """Conditions of the listed rules in original units (exact: the raw switch points of each U-column test)."""
    out = []
    names = list(rt.im.names)
    for i in rule_ids:
        conds = []
        for f, lo, hi in rt.sm.rules[int(i)]:
            v = rt.var_names[int(rt.orig[f])]
            nm = names[f]
            if " = " in nm:                                      # one-hot level column (0 / 1 after min-max)
                lev = nm.split(" = ", 1)[1]
                p1 = (np.float32(lo) < np.float32(1.0)) and (np.float32(1.0) <= np.float32(hi))
                p0 = (np.float32(lo) < np.float32(0.0)) and (np.float32(0.0) <= np.float32(hi))
                conds.append(f"{v} == {lev}" if p1 and not p0 else f"{v} != {lev}" if p0 and not p1 else
                             f"{v}: any level ({nm})")
                continue
            ck = ("rule", id(rt), int(f))
            txt = []
            if ck in FA._bp_cache:
                th, t1, t0 = FA._bp_cache[ck]
                lut = dict(zip(np.round(th, 15), t1))
                tl = lut.get(np.round(float(lo), 15), np.nan) if np.isfinite(lo) else np.nan
                th_ = lut.get(np.round(float(hi), 15), np.nan) if np.isfinite(hi) else np.nan
                if np.isfinite(tl):
                    txt.append(f"{v} >= {tl:.10g}")
                if np.isfinite(th_):
                    txt.append(f"{v} < {th_:.10g}")
            if not txt:
                txt.append(f"{nm}: {lo:.6g} < u <= {hi:.6g} (transformed; no switch inside the bracket)")
            conds.append(" and ".join(txt))
        out.append(" AND ".join(conds))
    return out


def make_grid(FA, a, x, bp, mode, n_uni):
    if not FA.is_num(a):
        return sorted(map(str, FA.Xref[a].astype(str).unique())) + ["__unseen_level__"], 0, 0
    v = FA.Xref[a].to_numpy(float)
    v = v[np.isfinite(v)]
    lo, hi = float(v.min()), float(v.max())
    r = hi - lo if hi > lo else 1.0
    g = list(np.linspace(lo - 0.05 * r, hi + 0.05 * r, n_uni)) + list(np.quantile(v, np.linspace(0, 1, n_uni)))
    g.append(float(x[a].iloc[0]))
    pairs = []
    for k in ("knots", "rule_thresholds"):
        for b in bp[k]:
            pairs.append((b["raw"], b["raw_below"]))
    pairs = sorted(set(pairs))
    n_all = len(pairs)
    if mode == "coarse" and len(pairs) > 20:
        idx = np.linspace(0, len(pairs) - 1, 20).round().astype(int)
        pairs = [pairs[i] for i in sorted(set(idx.tolist()))]
    for b in bp["routing"]:
        eps = max(abs(b["raw"]), 1.0) * 1e-9
        pairs.append((b["raw"] + eps, b["raw"] - eps) if "box upper" in b["kind"] or "threshold" in b["kind"]
                     else (b["raw"], b["raw"] - eps))
    for t1, t0 in pairs:
        g += [t1, t0]
    return sorted(set(float(z) for z in g if np.isfinite(z))), n_all, len(pairs)
