r"""Exact export of the GA2M members of HAR: E2 (additive splines) and E3 (main effects + pairs).

This module only reads the fitted member objects. It does not change them and it does not call their engine code
(the E3 engine can hold CUDA tensors; here every number is a numpy array on CPU).

Member structure (halmodel.primal_ga2m_core.LocalGA2M, through comp_wrapper / comp_fast / comp_hier):
    f(x) = c + sum over components S of f_S(x_S),   f_S(x) = sum_a T_S[a] prod_{l in S} B_l(x_l)[a_l].
    B_l = the local basis of the marginal of column l (clamped B-spline on quantile breakpoints of the min-max
    scaled column; categorical: one indicator per fit level, an unknown level has the zero vector).
    The model input is the member's own map of the cleaned frame (CompBase._prep: ':' -> '_' in the names, the
    constant columns dropped, numeric NaN -> the fit-row median).
  E2 (harfinal.members.DMember "E2", regression): the deployed value is the MEAN of the 5 outer-fold models
    (no full refit). Each fold model is v12_members.AdditiveV12: main effects only (bs3_psc_pc, cubic B-splines);
    its decision_function is DEFINED as intercept + sum of the engine's purified components (purify() with the
    fold's fit-row marginal means wmarg_, at the chosen arm's coefficients hier_path_[arm]["V"]), and a component
    that holds a categorical column with a level that the fold did not see is 0 on that row (unseen rule).
  E3 (runs/r26_common._E3Pred, Standard only): the deployed value is the full-data refit (har_s1c_pc: degree-1 hat
    bases, all pairs, "center" constraint); decision_function = V[0] + sum of the raw components.

Exported pieces. Each fold model (E2) or the refit (E3) gives a list of pieces (component, marginals, tensor T)
and an intercept: E2 = the engine's purify() pieces (numpy copy of the same algebra), E3 = the raw coefficient
blocks. The member value is alpha-weighted (alpha = 1/5 for the fold mean, 1 for the refit):
    m(x) = sum_k alpha_k (c_k + sum over pieces of T x_1 B_1(x) ... x_r B_r(x)).

Views (same conventions as the other members; see adaptive_regressor.explain):
  raw       F^raw_S = the member's own component export, summed over the models with their alpha (E2: the
            fold mean of the engine's purified components; E3: the engine's components). intercept = sum alpha c_k.
            The sum over all S is the member value.
  purified  mu = product of the empirical marginals of the HAR training rows (data.pkl X), the same mu as all other
            members. With wbar_l = E_mu B_l (mean basis vector over the training rows, through the same input map):
                T x_l B_l = sum over U subset of the modes of T x_{l in U} (B_l - wbar_l) x_{l not in U} wbar_l.
            The term with mode set U has mean 0 under mu in each variable of U, so it is a part of F_U. This
            identity is exact for any basis vector, also the zero vector of an unknown level (no partition of unity
            is used). F_() is a constant (the intercept). The sum over all S is the member value.
"""

from __future__ import annotations

import itertools

import numpy as np


def _np(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, np.float64)


def _purify_np(V, cinfo, wmarg):
    """numpy copy of LocalGA2M.purify (same loops and the same contraction order). V (P, C); wmarg: key -> (K,).
    Returns (intercept (C,), list of (comp, margs, T (K_1, .., K_r, C)))."""
    C = V.shape[1]
    icpt = V[0].copy()
    out = []
    queue = {}
    for ci in cinfo:
        T = V[ci["off"] : ci["off"] + ci["p"]].reshape(*ci["shape"], C).copy()
        queue.setdefault(len(ci["comp"]), []).append((ci["comp"], list(ci["margs"]), T))
    for r in sorted(queue, reverse=True):
        for comp, margs, T in queue[r]:
            ws = [wmarg[(c, id(m))] for c, m in zip(comp, margs)]
            for U in itertools.product([0, 1], repeat=r):
                Tt = T
                for li in range(r - 1, -1, -1):
                    if U[li] == 0:
                        Tt = np.tensordot(Tt, ws[li], axes=([li], [0]))
                keep = [li for li in range(r) if U[li] == 1]
                for pos, li in enumerate(keep):
                    Tt = Tt - np.expand_dims(np.tensordot(Tt, ws[li], axes=([pos], [0])), pos)
                if not keep:
                    icpt = icpt + Tt.reshape(C)
                elif len(keep) == r:
                    out.append((tuple(comp), list(margs), Tt))
                else:
                    out.append((tuple(comp[li] for li in keep), [margs[li] for li in keep], Tt))
    return icpt, out


def _contract(T, facs, n):
    """T (K_1, .., K_r); facs[l]: (K_l,) (fixed vector) or (n, K_l) (row basis). Returns (n,)."""
    R = T[None]
    for f in reversed(facs):
        if f.ndim == 1:
            R = R @ f
        elif R.shape[0] == 1:
            R = np.einsum("...k,nk->n...", R[0], f)
        else:
            R = np.einsum("n...k,nk->n...", R, f)
    return np.array(np.broadcast_to(R, (n,)), np.float64)


class _Model:
    """One engine model of the member: the input map (wrapper), the pieces, the intercept, the weight alpha and
    the unseen-level sets (E2 only)."""

    def __init__(self, cw, icpt, pieces, alpha, levels):
        self.cw, self.alpha, self.levels = cw, float(alpha), levels
        if icpt.shape != (1,):
            raise NotImplementedError("GA2M member with several outputs (classification): not in the regression export")
        self.c = float(icpt[0])
        self.pieces = [(comp, margs, T[..., 0]) for comp, margs, T in pieces]
        inv = {v: k for k, v in cw.rename_.items()}
        self.orig = {c: inv[c] for comp, _, _ in self.pieces for c in comp}

    def basis(self, Xc):
        """dict id(marginal) -> (n, K) dense basis rows of the member's input map (unseen rule applied)."""
        import pandas as pd

        Xp = self.cw._prep(Xc)
        n = len(Xp)
        un = {}
        if self.levels:  # AdditiveV12.components: unseen level -> component 0
            Xr = pd.DataFrame(Xc).reset_index(drop=True)
            for c, lv in self.levels.items():
                if c in Xr.columns:
                    m = ~Xr[c].astype(str).isin(lv).to_numpy()
                    if m.any():
                        un[c] = m
        out = {}
        for comp, margs, _ in self.pieces:
            for c, m in zip(comp, margs):
                if id(m) in out:
                    continue
                st, W = m.local(Xp[c].to_numpy())
                B = np.zeros((n, m.K))
                for a in range(W.shape[1]):
                    np.add.at(B, (np.arange(n), st + a), W[:, a])
                o = self.orig[c]
                if o in un:
                    B[un[o]] = 0.0
                out[id(m)] = B
        return out


class GA2MTerm:
    """Exact raw and purified subset terms of one GA2M member (E2 or E3). X: the cleaned frame (as the
    member's predict receives it). Local variables = the original columns that the member uses."""

    def __init__(self, models, X_ref, family, name):
        self.models, self.family, self.name = models, family, name
        cols = list(X_ref.columns)
        used = {o for md in models for o in md.orig.values()}
        self.var_names = [c for c in cols if c in used]
        self.D = len(self.var_names)
        self.order = max((len(comp) for md in models for comp, _, _ in md.pieces), default=1)
        Xr = X_ref.reset_index(drop=True)
        self.wbar = []  # per model: id(marginal) -> E_mu B (training rows)
        icpt_pur = 0.0
        for md in models:
            B = md.basis(Xr)
            wb = {k: v.mean(0) for k, v in B.items()}
            self.wbar.append(wb)
            c = md.c
            for comp, margs, T in md.pieces:
                c += float(_contract(T, [wb[id(m)] for m in margs], 1)[0])
            icpt_pur += md.alpha * c
        self.intercept = float(icpt_pur)  # purified F_()
        self.intercept_raw = float(sum(md.alpha * md.c for md in models))

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_dmember(cls, dm, X_ref):
        """E2 (harfinal.members.DMember): the fold mean (or the full refit when the member has one)."""
        mods = [dm.full_model_] if dm.full_model_ is not None else list(dm.fold_models_)
        alpha = 1.0 / len(mods)
        out = []
        for mdl in mods:
            eng = mdl.m_.model_
            V = _np(mdl.m_.model_.hier_path_[dm.arm_]["V"])
            wm = {k: _np(v) for k, v in eng.wmarg_.items()}
            icpt, pieces = _purify_np(V, eng.cinfo_, wm)
            out.append(_Model(mdl.m_, icpt, pieces, alpha, getattr(mdl, "levels_", None)))
        return cls(out, X_ref, f"E2/{dm.arm_}", dm.name)

    @classmethod
    def from_e3(cls, vp, X_ref):
        """E3 (runs/r26_common._E3Pred): the full-data refit; raw coefficient blocks."""
        cw = vp.m
        eng = cw.model_
        V = _np(eng.V_)
        pieces = [
            (tuple(ci["comp"]), list(ci["margs"]), V[ci["off"] : ci["off"] + ci["p"]].reshape(*ci["shape"], -1))
            for ci in eng.cinfo_
        ]
        return cls([_Model(cw, V[0].copy(), pieces, 1.0, None)], X_ref, "E3/har_s1c_pc", "E3")

    # ------------------------------------------------------------------ evaluation
    def _loc(self, md, comp):
        return tuple(self.var_names.index(md.orig[c]) for c in comp)

    def evaluate(self, X, purified=True, raw=True):
        """dict: f (n,) member value; raw {S: (n,)}; purified {S: (n,)} (S = sorted tuple of local variables,
        S non-empty; the constants are intercept_raw / intercept)."""
        Xc = X.reset_index(drop=True)
        n = len(Xc)
        f = np.full(n, self.intercept_raw)
        R, P = {}, {}
        for md, wb in zip(self.models, self.wbar):
            B = md.basis(Xc)
            for comp, margs, T in md.pieces:
                loc = self._loc(md, comp)
                if len(set(loc)) != len(loc):
                    raise NotImplementedError("GA2M component with a repeated variable")
                v = md.alpha * _contract(T, [B[id(m)] for m in margs], n)
                f += v
                if raw:
                    S = tuple(sorted(loc))
                    R[S] = R.get(S, 0.0) + v
                if purified:
                    r = len(comp)
                    for U in itertools.product([0, 1], repeat=r):
                        if not any(U):
                            continue
                        facs = [(B[id(m)] - wb[id(m)][None]) if u else wb[id(m)] for m, u in zip(margs, U)]
                        S = tuple(sorted(loc[i] for i in range(r) if U[i]))
                        P[S] = P.get(S, 0.0) + md.alpha * _contract(T, facs, n)
        return {"f": f, "raw": R, "purified": P}

    def predict(self, X):
        return self.evaluate(X, purified=False, raw=False)["f"]

    def purified(self, X):
        return self.evaluate(X, raw=False)["purified"]

    def raw(self, X):
        return self.evaluate(X, purified=False)["raw"]

    def contain(self, X, o):
        """(purified C_o, raw R_o) of local variable o: all terms that contain o."""
        e = self.evaluate(X)
        n = len(X)
        p = sum((v for S, v in e["purified"].items() if o in S), np.zeros(n))
        r = sum((v for S, v in e["raw"].items() if o in S), np.zeros(n))
        return p, r

    def all_subsets(self, X):
        """All 2^D purified subsets (n, 2^D), indexed by the local variable bit mask. Column 0 = F_()."""
        e = self.evaluate(X, raw=False)
        out = np.zeros((len(X), 2**self.D))
        out[:, 0] = self.intercept
        for S, v in e["purified"].items():
            out[:, sum(1 << o for o in S)] += v
        return out, e["f"]

    # ------------------------------------------------------------------ structure
    def knots(self, a):
        """Breakpoints of the marginal bases of original numeric column a, in raw units (lo + t * scale)."""
        out = set()
        for md in self.models:
            for comp, margs, _ in md.pieces:
                for c, m in zip(comp, margs):
                    if md.orig[c] == a and m.kind == "num":
                        out.update(float(m.lo + t * m.scale) for t in m.t)
        return sorted(out)

    def complexity(self, a):
        if a not in self.var_names:
            return {"kind": self.family, "depends_on_a": False}
        o = self.var_names.index(a)
        comps, coefs, by_order = set(), 0, {}
        for md in self.models:
            for comp, _, T in md.pieces:
                loc = self._loc(md, comp)
                if o in loc:
                    comps.add(tuple(sorted(self.var_names[i] for i in loc)))
                    coefs += int(np.count_nonzero(T))
        subs = set()
        for S in comps:
            by_order[len(S)] = by_order.get(len(S), 0) + 1
            rest = [v for v in S if v != a]
            for q in range(len(rest) + 1):
                subs.update(tuple(sorted((a, *R))) for R in itertools.combinations(rest, q))
        return {
            "kind": self.family,
            "n_models": len(self.models),
            "components_with_a": sorted(":".join(S) for S in comps),
            "components_by_order": by_order,
            "nonzero_coefficients_with_a": coefs,
            "knots_on_a": len(self.knots(a)),
            "purified_subsets_with_a": len(subs),
        }
