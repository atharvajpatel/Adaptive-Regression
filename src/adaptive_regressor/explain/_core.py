# ruff: noqa: C408, B023
# (verbatim port of verified research code: style lints are not fixed, so the numeric code stays a text copy)
r"""Stack-level exact decomposition of a fitted HAR work dir (port of the verified research module har_explain.py).

This module only reads a fitted work dir. It does not change the fit, the members or the predictions. It runs on CPU
(torch CPU tensors). At load, the CUDA storages in the member pickles are mapped to CPU (only during the load).
Port: the numeric code is a text copy of the research module. Changes: the research sys.path setup is replaced by
the package loader (_load_engine), and the CPU storage map is scoped to the load. Later addition: the GA2M members
E2 and E3 (kind "ga2m", module _ga2m). Public API: adaptive_regressor.explain.

Model (engine.HAR35Predictor):
    score(x) = b0 + sum_j w_j m_j(x),   yhat(x) = clip(score(x), y_min, y_max),   Delta_clip(x) = yhat(x) - score(x).
Members m_j and their exact parts:
  E4 / E5 / E6 / E7 (CMember26, Nystrom kernel ridge; folded weights parts_ = (gamma, wk, wl, wc)):
      m(x) = sum_l wk_l K(u(x), L_l) + sum_j wl_j (u_j(x) - mu_j) + wc.
      u = per-column map of the member (min-max, or rank + clip to [0, 1]); L = landmarks.
  E8@M / E9@M (PiecewiseBoxMember28): m(x) = f_{r(x)}(x) if x is inside box r(x), else g(x). r = k-means cell on the
      encoded row (all columns). f_k, g = kernel members. Piecewise (region) form.
  E10 / E11 (RoutedPredictor, ThresholdRouter on one feature): m(x) = sum_k 1[r(x) = k] f_k(x).
  E1 (DMember): fold mean of 5 ridge models on one-hot + standardized (clipped) numerics. Additive.
  R (rule member, SubsetModel): b0_R + sum_S F_S(x), each rule = coef * prod of interval indicators.
  E2 (DMember, fold mean of 5 additive spline models) and E3 (_E3Pred, full refit, main effects + pairs):
      GA2M members. Exact export in _ga2m.py (added after the port; not part of the research module).

Identifiability convention (purified terms). Reference measure mu = product over ORIGINAL variables o of the
empirical marginal of x_o over the training rows of the HAR fit (data.pkl X; a categorical variable keeps its one-hot
columns together). Every term F_S (S non-empty) has mean 0 under mu_o for each o in S. The same mu is used for every
member and every region, so sums of terms over members stay purified. The terms are exact algebra, not estimates.

Kernel families (column factor t_j, original variable o owns the columns J_o):
  rbf  t_lj(x) = c exp(-h (u_j - L_lj)^2)                 (landmark atoms l; E7: all orders)
  s1u  t_lj(x) = c m^2 (3 M - m) / 6, m = min, M = max     (landmark atoms l; E6: order <= 2)
  s0   knots k = landmarks (weights w_k = duplicate counts), atoms (k, l):
       t_klj(x) = gamma a_kj(x) b_klj, a_kj = 1[u_j >= L_kj], b_klj = 1[L_lj >= L_kj]   (E4 all orders, E5 order <= 2)
All orders:  atom value prod_o G_o(x) - 1, G_o = prod_{j in J_o} (1 + t_j).  A_o = E_mu G_o.
             F_S(x) = sum_atoms c (prod_{o not in S} A_o) prod_{o in S} (G_o(x) - A_o),  F_0 = sum_atoms c (prod_o A_o - 1).
Order <= 2:  atom value sum_o (s_o + w_o) + sum_{o < o'} s_o s_o', s_o = sum_{J_o} t_j, w_o = e2(t_j, j in J_o).
             F_{oo'} = sum c ds_o ds_o',  ds = s - E s;   F_o = sum c [d(s + w)_o + ds_o (sum_{o' != o} E s_o')];
             F_0 = sum c [sum_o E(s + w)_o + sum_{o < o'} E s_o E s_o'].   Orders > 2 are 0.
s0 detail: for each knot k and variable o the column indicators take two patterns only (numeric column: a = 0 / 1;
one-hot variable: "row at the knot's level" or not). So G_klo(x) = e0 + beta_ko(x) (e1 - e0), beta in {0, 1}, and
G - A = (beta - q_ko) (e1 - e0), q_ko = mu(beta_ko = 1). The x part and the landmark part factor:
F_S(x) = sum_k prod_{o in S} (beta_ko(x) - q_ko) H_kS,  H_kS = w_k sum_l wk_l pi_kl prod_{o in S} psi_klo.
The linear block (u - mu) wl is a main effect per variable (purified the same way); wc goes to F_0.

What each family gives (see REPORT.md): intercept, all main effects, any named subset on demand, all pairs (when
the pair count is small enough), order totals (smooth kernels: exact elementary-symmetric sums up to QCAP plus one exact
bucket "order > QCAP"), all 2^D subsets when D <= 12. s0 all-orders: interactions of order >= 2 are given as ONE exact
remainder (member value - F_0 - sum of mains) plus any named subset on demand.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import os
import pickle
import shutil
import sys
import time

import numpy as np

from . import _ga2m

QCAP = 12           # exact order totals up to this order; above it one exact bucket
ALLSUB_D = 12        # all 2^D subsets only for D <= this
PAIR_D = 128         # all pairs only for D <= this (else named pairs on demand)
CHUNK_EL = 1.5e7     # max elements of one float64 work tensor


@contextlib.contextmanager
def _cpu_storages():
    """Map the CUDA storages of the pickled members to CPU during the load. Restore the torch hook after."""
    import torch
    old = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    try:
        yield
    finally:
        torch.storage._load_from_bytes = old


def _load_engine(work):
    """Return (engine module, frozen HAR35Predictor) of a work dir, loaded from the packaged engine on CPU."""
    import adaptive_regressor as A
    if str(A.ENGINE_HOME) not in sys.path:
        sys.path.insert(0, str(A.ENGINE_HOME))
    from har35 import engine as E
    wdir, view = A.portable_work_dir(str(work))
    try:
        with _cpu_storages():
            pred = E.HAR35Predictor(wdir, str(A.HAR_ROOT))
    finally:
        if view:
            shutil.rmtree(view, ignore_errors=True)
    if pred.kind == "prior":
        raise NotImplementedError("the work dir holds a training-mean model (kind 'prior'): nothing to explain")
    return E, pred


def _t(a, dev):
    import torch
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=dev)


def _groups(vars_):
    names = list(dict.fromkeys(vars_))
    orig = np.array([names.index(v) for v in vars_], np.int64)
    return names, orig


# ================================================================================================ kernel members
class _KernelBase:
    """Common part of one fitted kernel member (CMember26). X_ref: training rows (reference measure mu)."""

    def __init__(self, cm, X_ref, dev="cpu"):
        import torch
        self.dev = torch.device(dev)
        if len(cm.parts_) != 1:
            raise NotImplementedError("kernel member with several fold parts (binary task): not in the regression export")
        m = cm.model_
        self.m = m
        self.name = cm.name
        g, wk, wl, wc = cm.parts_[0]
        self.g = g
        self.wk = np.asarray(wk, np.float64)[:, 0]
        d = m.L_.shape[1]
        self.wl = np.zeros(d) if wl is None else np.asarray(wl, np.float64)[:, 0]
        self.wc = float(np.asarray(wc).ravel()[0])
        self.mu_u = np.asarray(m.mu_, np.float64)
        self.L = np.ascontiguousarray(m.L_, np.float64)
        self.d = d
        mo = m.max_order
        self.order = None if (mo is None or int(mo) >= d) else int(mo)
        self.var_names, self.orig = _groups(list(m.prep_.vars_))
        self.D = len(self.var_names)
        self.Uref = self.u(X_ref)
        # linear block: purified main effect per variable
        lin_ref = self._lin(self.Uref)
        self.lin_mean = lin_ref.mean(0)                  # (D,)

    def u(self, X):
        return np.ascontiguousarray(self.m._u(self.m.prep_.transform(X.reset_index(drop=True))), np.float64)

    def _lin(self, U):
        out = np.zeros((len(U), self.D))
        np.add.at(out.T, self.orig, ((U - self.mu_u) * self.wl[None, :]).T)
        return out

    def lin_main(self, U):
        return self._lin(U) - self.lin_mean[None, :]

    def _rows(self, n, per_row):
        return max(1, int(CHUNK_EL // max(1, per_row)))


class SmoothTerm(_KernelBase):
    """rbf / s1u kernel member (E7, E6). Atoms = landmarks."""

    def __init__(self, cm, X_ref, dev="cpu"):
        super().__init__(cm, X_ref, dev)
        m = self.m
        if m.family == "rbf":
            self.mode, self.h, self.c = 0, float(self.g[0]), float(self.g[1])
        elif m.family == "s1u":
            self.mode, self.h, self.c = 1, 0.0, float(self.g)
        else:
            raise NotImplementedError(f"smooth family {m.family}")
        if self.order not in (None, 1, 2):
            raise NotImplementedError("order cap > 2 not in the production configs")
        self.family = m.family
        t0 = time.perf_counter()
        self._precompute()
        self.t_pre = time.perf_counter() - t0

    # ---- column factors
    def tau(self, U):
        import torch
        a = _t(U, self.dev)[:, None, :]
        b = _t(self.L, self.dev)[None, :, :]
        if self.mode == 1:
            mn, mx = torch.minimum(a, b), torch.maximum(a, b)
            return self.c * mn * mn * (3.0 * mx - mn) / 6.0
        return self.c * torch.exp(-self.h * (a - b) ** 2)

    def _var_parts(self, U):
        """Per (row, landmark, variable): all orders -> G - 1 (exact, expm1 of a log1p sum); order <= 2 -> (s, w)."""
        import torch
        t = self.tau(U)
        n, M, d = t.shape
        orig = torch.as_tensor(self.orig, device=self.dev)
        if self.order is None:
            if self.D == d:                                # one column per variable: orig = arange(d), G - 1 = t
                return t
            lg = torch.zeros((n, M, self.D), dtype=torch.float64, device=self.dev).index_add_(2, orig, torch.log1p(t))
            return torch.expm1(lg)
        s = torch.zeros((n, M, self.D), dtype=torch.float64, device=self.dev).index_add_(2, orig, t)
        q = torch.zeros_like(s).index_add_(2, orig, t * t)
        w = 0.5 * (s * s - q)
        return s, w

    def _precompute(self):
        import torch
        M = len(self.L)
        nr = self._rows(len(self.Uref), M * self.d * 3)
        C = _t(self.wk, self.dev)
        if self.order is None:
            acc = torch.zeros((M, self.D), dtype=torch.float64, device=self.dev)
            for a0 in range(0, len(self.Uref), nr):
                acc += self._var_parts(self.Uref[a0:a0 + nr]).sum(0)
            self.Am1 = acc / len(self.Uref)                         # A - 1
            self.A = 1.0 + self.Am1
            self.logpi = torch.log(self.A).sum(1)
            self.a = C * torch.exp(self.logpi)                       # wk_l pi_l
            self.icpt_kernel = float((C * torch.expm1(self.logpi)).sum())
        else:
            Es = torch.zeros((M, self.D), dtype=torch.float64, device=self.dev)
            Esw = torch.zeros_like(Es)
            for a0 in range(0, len(self.Uref), nr):
                s, w = self._var_parts(self.Uref[a0:a0 + nr])
                Es += s.sum(0)
                Esw += (s + w).sum(0)
            self.Es, self.Esw = Es / len(self.Uref), Esw / len(self.Uref)
            if self.order == 1:
                self.Esw = self.Es.clone()
            ES = self.Es.sum(1)
            pair0 = 0.5 * (ES * ES - (self.Es ** 2).sum(1)) if self.order == 2 else 0.0 * ES
            self.icpt_kernel = float((C * (self.Esw.sum(1) + pair0)).sum())
            self.ES = ES
        self.C = C
        self.intercept = self.icpt_kernel + self.wc + float(self.lin_mean.sum())

    # ---- independent predictor (kernel arithmetic, no decomposition)
    def predict(self, U):
        import torch
        M = len(self.L)
        nr = self._rows(len(U), M * self.d * 2)
        out = []
        for a0 in range(0, len(U), nr):
            t = self.tau(U[a0:a0 + nr])
            if self.order is None:
                K = torch.prod(1.0 + t, dim=2) - 1.0
            else:
                E = [torch.ones_like(t[:, :, 0])] + [torch.zeros_like(t[:, :, 0]) for _ in range(self.order)]
                for j in range(t.shape[2]):
                    for s in range(self.order, 0, -1):
                        E[s] = E[s] + t[:, :, j] * E[s - 1]
                K = sum(E[1:])
            out.append((K @ self.C).cpu().numpy())
        f = np.concatenate(out) if out else np.zeros(0)
        return f + (U - self.mu_u) @ self.wl + self.wc

    # ---- decomposition
    def explain(self, U, want_pairs=None, want_orders=True):
        """dict: intercept (float), mains (n, D), orders (n, Q+1) with orders[:, 0] = intercept (smooth: exact
        ESP totals; all orders: last column = exact bucket "order > QCAP"), pairs (n, D, D) upper triangle or None."""
        import torch
        n, M, D = len(U), len(self.L), self.D
        want_pairs = (D <= PAIR_D) if want_pairs is None else want_pairs
        mains = np.zeros((n, D))
        pairs = np.zeros((n, D, D)) if want_pairs else None
        if self.order is None:
            Qc = min(D, QCAP)
            orders = np.zeros((n, Qc + 2))
        else:
            orders = np.zeros((n, 3))
        nr = self._rows(n, M * max(self.d, D) * 4 + (M * D * D if want_pairs else 0))
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            if self.order is None:
                Gm1 = self._var_parts(U[a0:a1])
                r = (Gm1 - self.Am1[None]) / self.A[None]             # (G - A) / A
                mains[a0:a1] = torch.einsum("nlo,l->no", r, self.a).cpu().numpy()
                if want_pairs:
                    pairs[a0:a1] = torch.einsum("nlo,l,nlp->nop", r, self.a, r).cpu().numpy()
                if want_orders:
                    E = torch.zeros((a1 - a0, M, Qc + 1), dtype=torch.float64, device=self.dev)
                    E[:, :, 0] = 1.0
                    for o in range(D):
                        ro = r[:, :, o:o + 1]
                        top = min(o + 1, Qc)
                        E[:, :, 1:top + 1] = E[:, :, 1:top + 1] + ro * E[:, :, 0:top]
                    tot = torch.exp(torch.log1p(r).sum(2))                # prod_o (1 + r_o) = prod G / A
                    for q in range(1, Qc + 1):
                        orders[a0:a1, q] = (E[:, :, q] @ self.a).cpu().numpy()
                    if D > Qc:
                        orders[a0:a1, Qc + 1] = ((tot - E.sum(2)) @ self.a).cpu().numpy()
            else:
                s, w = self._var_parts(U[a0:a1])
                ds = s - self.Es[None]
                dsw = (s + w) - self.Esw[None] if self.order == 2 else ds
                if self.order == 2:
                    mains[a0:a1] = torch.einsum("nlo,l->no", dsw + ds * (self.ES[None, :, None] - self.Es[None]),
                                                self.C).cpu().numpy()
                    if want_pairs:
                        pairs[a0:a1] = torch.einsum("nlo,l,nlp->nop", ds, self.C, ds).cpu().numpy()
                    S1 = ds.sum(2)
                    orders[a0:a1, 2] = (0.5 * (S1 * S1 - (ds * ds).sum(2)) @ self.C).cpu().numpy()
                else:
                    mains[a0:a1] = torch.einsum("nlo,l->no", ds, self.C).cpu().numpy()
        mains += self.lin_main(U)
        orders[:, 0] = self.intercept
        orders[:, 1] = mains.sum(1)
        if pairs is not None:
            iu = np.triu_indices(D, 1)
            P = np.zeros_like(pairs)
            P[:, iu[0], iu[1]] = pairs[:, iu[0], iu[1]]
            pairs = P
        return dict(intercept=self.intercept, mains=mains, orders=orders, pairs=pairs,
                    order_kind="exact" if self.order is not None or D <= QCAP else f"exact <= {QCAP} + bucket")

    def mains(self, U):
        return self.explain(U, want_pairs=False, want_orders=False)["mains"]

    def subsets(self, U, S_list):
        """Exact F_S for each S (tuple of variable indices) -> (n, len(S_list))."""
        n, M = len(U), len(self.L)
        out = np.zeros((n, len(S_list)))
        nr = self._rows(n, M * self.d * 4)
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            if self.order is None:
                r = (self._var_parts(U[a0:a1]) - self.Am1[None]) / self.A[None]
                for i, S in enumerate(S_list):
                    if not S:
                        out[a0:a1, i] = self.intercept
                        continue
                    p = r[:, :, S[0]].clone()
                    for o in S[1:]:
                        p *= r[:, :, o]
                    out[a0:a1, i] = (p @ self.a).cpu().numpy()
            else:
                s, w = self._var_parts(U[a0:a1])
                ds = s - self.Es[None]
                dsw = (s + w) - self.Esw[None]
                for i, S in enumerate(S_list):
                    if not S:
                        out[a0:a1, i] = self.intercept
                    elif len(S) == 1:
                        o = S[0]
                        v = dsw[:, :, o] + ds[:, :, o] * (self.ES[None] - self.Es[None, :, o]) if self.order == 2 \
                            else ds[:, :, o]
                        out[a0:a1, i] = (v @ self.C).cpu().numpy()
                    elif len(S) == 2 and self.order == 2:
                        out[a0:a1, i] = ((ds[:, :, S[0]] * ds[:, :, S[1]]) @ self.C).cpu().numpy()
        lm = self.lin_main(U)
        for i, S in enumerate(S_list):
            if len(S) == 1:
                out[:, i] += lm[:, S[0]]
        return out

    def all_subsets(self, U):
        """All 2^D subsets (D <= ALLSUB_D): (n, 2^D) indexed by the bit mask of the variables. Column 0 = F_0."""
        import torch
        n, M, D = len(U), len(self.L), self.D
        if D > ALLSUB_D:
            raise ValueError(f"D = {D} > {ALLSUB_D}")
        if self.order is not None:
            S_list = [()] + [(o,) for o in range(D)] + list(itertools.combinations(range(D), 2))
            v = self.subsets(U, S_list)
            out = np.zeros((n, 2 ** D))
            for i, S in enumerate(S_list):
                out[:, sum(1 << o for o in S)] = v[:, i]
            return out
        out = np.zeros((n, 2 ** D))
        nr = self._rows(n, M * 2 ** D + M * self.d * 3)
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            r = (self._var_parts(U[a0:a1]) - self.Am1[None]) / self.A[None]
            P = torch.zeros((a1 - a0, M, 2 ** D), dtype=torch.float64, device=self.dev)
            P[:, :, 0] = 1.0
            for o in range(D):
                b = 1 << o
                P[:, :, b:2 * b] = P[:, :, 0:b] * r[:, :, o:o + 1]
            out[a0:a1] = torch.einsum("nls,l->ns", P, self.a).cpu().numpy()
        out[:, 0] = self.intercept
        lm = self.lin_main(U)
        for o in range(D):
            out[:, 1 << o] += lm[:, o]
        return out


class S0Term(_KernelBase):
    """s0 step kernel member (E4 all orders, E5 order <= 2). Atoms = (knot k, landmark l)."""

    def __init__(self, cm, X_ref, dev="cpu"):
        super().__init__(cm, X_ref, dev)
        m = self.m
        self.gam = float(self.g)
        if self.order not in (None, 2):
            raise NotImplementedError("s0 order cap other than 2: not in the production configs")
        R, wR = (m.L_, m.w_) if getattr(m, "R_", None) is None else (m.R_, m.wR_)
        self.R = np.ascontiguousarray(R, np.float64)
        self.wR = np.asarray(wR, np.float64)
        self.multi = [o for o in range(self.D) if (self.orig == o).sum() > 1]
        # alpha0: column pattern of the inactive state. Single column: a = 0. Multi-column variable (one-hot):
        # the pattern of the column minimum over the reference rows (u >= r only where r = 0).
        vmin = self.Uref.min(0)
        a0 = np.zeros((len(self.R), self.d))
        for o in self.multi:
            J = np.flatnonzero(self.orig == o)
            a0[:, J] = (vmin[None, J] >= self.R[:, J]).astype(np.float64)
        self.alpha0 = a0
        self.q = self._q(self.Uref)                         # (nk, D) mu(beta_ko = 1)
        t0 = time.perf_counter()
        self._precompute()
        self.t_pre = time.perf_counter() - t0

    # ---- binary state per (row, knot, variable)
    def beta(self, U, ks=None, vars_=None, check=True):
        """(n, nk, D_sel) float64 in {0, 1}: the row's columns of variable o all pass their knot test."""
        R = self.R if ks is None else self.R[ks]
        vs = range(self.D) if vars_ is None else vars_
        out = np.empty((len(U), len(R), len(vs)))
        for i, o in enumerate(vs):
            J = np.flatnonzero(self.orig == o)
            if len(J) == 1:
                out[:, :, i] = U[:, None, J[0]] >= R[None, :, J[0]]
            else:
                al = U[:, None, J] >= R[None, :, J]
                b = al.all(2)
                if check:
                    a0 = (self.alpha0 if ks is None else self.alpha0[ks])[:, J].astype(bool)
                    bad = (~b) & (al != a0[None]).any(2)
                    if bad.any():
                        raise NotImplementedError(f"variable {self.var_names[o]}: a third column pattern")
                out[:, :, i] = b
        return out

    def _q(self, U):
        q = np.zeros((len(self.R), self.D))
        for o in range(self.D):
            J = np.flatnonzero(self.orig == o)
            if len(J) == 1:
                s = np.sort(U[:, J[0]])
                q[:, o] = 1.0 - np.searchsorted(s, self.R[:, J[0]], side="left") / len(s)
            else:
                V, cnt = np.unique(U[:, J], axis=0, return_counts=True)
                b = (V[None, :, :] >= self.R[:, None, J]).all(2)          # (nk, nv)
                q[:, o] = (b * cnt[None]).sum(1) / len(U)
        return q

    def _kchunk(self):
        return max(1, int(CHUNK_EL // max(1, len(self.L) * max(self.d, self.D) * 3)))

    def _counts(self, ks):
        """n1, n0 (kc, nl, D): number of shared active columns of variable o in the active / inactive state."""
        import torch
        Rk = _t(self.R[ks], self.dev)
        Lt = _t(self.L, self.dev)
        b = (Lt[None, :, :] >= Rk[:, None, :]).to(torch.float64)           # (kc, nl, d)
        orig = torch.as_tensor(self.orig, device=self.dev)
        if self.D == self.d and not self.multi:
            n1 = b
            n0 = torch.zeros_like(b)
        else:
            z = torch.zeros((len(ks), len(self.L), self.D), dtype=torch.float64, device=self.dev)
            n1 = z.clone().index_add_(2, orig, b)
            n0 = z.index_add_(2, orig, b * _t(self.alpha0[ks], self.dev)[:, None, :])
        return n1, n0

    def _ek(self, ks):
        """Per knot chunk: (a_kl, psi_klo) all orders; (C w, ds, dsw, Es, Esw) order 2."""
        import torch
        n1, n0 = self._counts(ks)
        q = _t(self.q[ks], self.dev)[:, None, :]
        wC = _t(self.wR[ks], self.dev)[:, None] * _t(self.wk, self.dev)[None, :]   # (kc, nl)
        lg = float(np.log1p(self.gam))
        if self.order is None:
            e1, e0 = torch.exp(n1 * lg), torch.exp(n0 * lg)
            A = e0 + q * (e1 - e0)
            psi = (e1 - e0) / A
            logpi = torch.log(A).sum(2)
            return dict(a=wC * torch.exp(logpi), psi=psi, icpt=float((wC * torch.expm1(logpi)).sum()))
        g = self.gam
        s1, s0 = g * n1, g * n0
        w1, w0 = g * g * n1 * (n1 - 1) / 2, g * g * n0 * (n0 - 1) / 2
        Es = s0 + q * (s1 - s0)
        Esw = (s0 + w0) + q * (s1 + w1 - s0 - w0)
        ES = Es.sum(2)
        icpt = float((wC * (Esw.sum(2) + 0.5 * (ES * ES - (Es * Es).sum(2)))).sum())
        hm = (s1 + w1 - s0 - w0) + (s1 - s0) * (ES[:, :, None] - Es)
        return dict(wC=wC, dS=s1 - s0, hm=hm, icpt=icpt)

    def _precompute(self):
        import torch
        nk = len(self.R)
        self.Hm = np.zeros((nk, self.D))
        self.Hp = np.zeros((nk, self.D, self.D)) if (self.order == 2 and self.D <= PAIR_D) else None
        icpt = 0.0
        kc = self._kchunk()
        for k0 in range(0, nk, kc):
            ks = np.arange(k0, min(nk, k0 + kc))
            e = self._ek(ks)
            icpt += e["icpt"]
            if self.order is None:
                self.Hm[ks] = torch.einsum("kl,klo->ko", e["a"], e["psi"]).cpu().numpy()
            else:
                self.Hm[ks] = torch.einsum("kl,klo->ko", e["wC"], e["hm"]).cpu().numpy()
                if self.Hp is not None:
                    self.Hp[ks] = torch.einsum("kl,klo,klp->kop", e["wC"], e["dS"], e["dS"]).cpu().numpy()
        self.icpt_kernel = icpt
        self.intercept = icpt + self.wc + float(self.lin_mean.sum())

    # ---- independent predictor (kernel arithmetic as halgpu: counts of shared active columns)
    def predict(self, U):
        import torch
        nk, nl = len(self.R), len(self.L)
        Ut = _t(U, self.dev).to(torch.float32)
        Lt = _t(self.L, self.dev)
        wk = _t(self.wk, self.dev)
        cmax = self.d
        cc = torch.arange(cmax + 1, dtype=torch.float64, device=self.dev)
        if self.order is None:
            phi = torch.expm1(cc * float(np.log1p(self.gam)))
        else:
            phi = self.gam * cc + self.gam ** 2 * cc * (cc - 1) / 2
        out = torch.zeros(len(U), dtype=torch.float64, device=self.dev)
        kc = max(1, int(CHUNK_EL // max(1, nl * (self.d + len(U)) + len(U) * self.d)))
        for k0 in range(0, nk, kc):
            ks = np.arange(k0, min(nk, k0 + kc))
            Rk = _t(self.R[ks], self.dev)
            A = (_t(U, self.dev)[None, :, :] >= Rk[:, None, :]).to(torch.float32)      # (kc, n, d)
            B = (Lt[None, :, :] >= Rk[:, None, :]).to(torch.float32)                 # (kc, nl, d)
            cnt = torch.bmm(A, B.transpose(1, 2)).round().long()                      # exact integers
            Kk = phi[cnt]                                                             # (kc, n, nl)
            out += (_t(self.wR[ks], self.dev)[:, None] * (Kk @ wk)).sum(0)
        del Ut
        return out.cpu().numpy() + (U - self.mu_u) @ self.wl + self.wc

    # ---- decomposition
    def mains(self, U):
        n, nk, D = len(U), len(self.R), self.D
        out = np.zeros((n, D))
        nr = max(1, int(CHUNK_EL // max(1, nk * D)))
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            out[a0:a1] = np.einsum("nko,ko->no", self.beta(U[a0:a1]) - self.q[None], self.Hm)
        return out + self.lin_main(U)

    def explain(self, U, want_pairs=None, want_orders=True, f=None):
        """intercept, mains (exact). Order 2: all pairs (exact). All orders: 'rest' = f - F_0 - sum mains (the exact
        sum of all interactions of order >= 2); f = member value (computed when not given)."""
        n, nk, D = len(U), len(self.R), self.D
        mains = np.zeros((n, D))
        pairs = None
        nr = max(1, int(CHUNK_EL // max(1, nk * D)))
        want_pairs = (self.order == 2 and self.Hp is not None) if want_pairs is None else want_pairs
        if want_pairs:
            pairs = np.zeros((n, D, D))
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            bq = self.beta(U[a0:a1]) - self.q[None]
            mains[a0:a1] = np.einsum("nko,ko->no", bq, self.Hm)
            if want_pairs:
                pairs[a0:a1] = np.einsum("nko,kop,nkp->nop", bq, self.Hp, bq)
        mains += self.lin_main(U)
        if pairs is not None:
            iu = np.triu_indices(D, 1)
            P = np.zeros_like(pairs)
            P[:, iu[0], iu[1]] = pairs[:, iu[0], iu[1]]
            pairs = P
        orders = np.zeros((n, 3))
        orders[:, 0] = self.intercept
        orders[:, 1] = mains.sum(1)
        if self.order == 2 and pairs is not None:
            orders[:, 2] = pairs.sum((1, 2))
            kind = "exact (order <= 2 kernel: F_0 + mains + pairs is complete)"
        else:
            f = self.predict(U) if f is None else f
            orders[:, 2] = f - orders[:, 0] - orders[:, 1]
            kind = "intercept + mains exact; column 2 = exact remainder (all orders >= 2) = f - F_0 - mains"
        return dict(intercept=self.intercept, mains=mains, orders=orders, pairs=pairs, order_kind=kind)

    def subsets(self, U, S_list):
        """Exact F_S for each S (tuple of variable indices) -> (n, len(S_list)). One pass over the knots."""
        n, nk = len(U), len(self.R)
        out = np.zeros((n, len(S_list)))
        need = sorted({o for S in S_list for o in S})
        H = np.zeros((nk, len(S_list)))
        kc = self._kchunk()
        if self.order is None:
            for k0 in range(0, nk, kc):
                ks = np.arange(k0, min(nk, k0 + kc))
                e = self._ek(ks)
                for i, S in enumerate(S_list):
                    if len(S) >= 1:
                        p = e["psi"][:, :, S[0]].clone()
                        for o in S[1:]:
                            p *= e["psi"][:, :, o]
                        H[ks, i] = (e["a"] * p).sum(1).cpu().numpy()
        else:
            for i, S in enumerate(S_list):
                if len(S) == 1:
                    H[:, i] = self.Hm[:, S[0]]
                elif len(S) == 2:
                    if self.Hp is not None:
                        H[:, i] = self.Hp[:, S[0], S[1]]
                    else:
                        for k0 in range(0, nk, kc):
                            ks = np.arange(k0, min(nk, k0 + kc))
                            e = self._ek(ks)
                            H[ks, i] = (e["wC"] * e["dS"][:, :, S[0]] * e["dS"][:, :, S[1]]).sum(1).cpu().numpy()
        nr = max(1, int(CHUNK_EL // max(1, nk * max(1, len(need)))))
        pos = {o: i for i, o in enumerate(need)}
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            bq = self.beta(U[a0:a1], vars_=need) - self.q[None][:, :, need] if need else None
            for i, S in enumerate(S_list):
                if not S:
                    out[a0:a1, i] = self.intercept
                    continue
                if self.order == 2 and len(S) > 2:
                    continue
                p = bq[:, :, pos[S[0]]].copy()
                for o in S[1:]:
                    p *= bq[:, :, pos[o]]
                out[a0:a1, i] = p @ H[:, i]
        lm = self.lin_main(U)
        for i, S in enumerate(S_list):
            if len(S) == 1:
                out[:, i] += lm[:, S[0]]
        return out

    def all_subsets(self, U):
        """All 2^D subsets (D <= ALLSUB_D) -> (n, 2^D) indexed by the variable bit mask."""
        import torch
        n, nk, D = len(U), len(self.R), self.D
        if D > ALLSUB_D:
            raise ValueError(f"D = {D} > {ALLSUB_D}")
        if self.order == 2:
            S_list = [()] + [(o,) for o in range(D)] + list(itertools.combinations(range(D), 2))
            v = self.subsets(U, S_list)
            out = np.zeros((n, 2 ** D))
            for i, S in enumerate(S_list):
                out[:, sum(1 << o for o in S)] = v[:, i]
            return out
        H = getattr(self, "_Hall", None)                  # x-independent landmark table: built once, then cached
        if H is None:
            t0 = time.perf_counter()
            H = np.zeros((nk, 2 ** D))
            kc = max(1, int(CHUNK_EL // max(1, len(self.L) * (2 ** D + 3 * self.d))))
            for k0 in range(0, nk, kc):
                ks = np.arange(k0, min(nk, k0 + kc))
                e = self._ek(ks)
                P = torch.zeros((len(ks), len(self.L), 2 ** D), dtype=torch.float64, device=self.dev)
                P[:, :, 0] = 1.0
                for o in range(D):
                    b = 1 << o
                    P[:, :, b:2 * b] = P[:, :, 0:b] * e["psi"][:, :, o:o + 1]
                H[ks] = torch.einsum("kl,kls->ks", e["a"], P).cpu().numpy()
            self._Hall = H
            self.t_pre_allsub = time.perf_counter() - t0
        out = np.zeros((n, 2 ** D))
        nr = max(1, int(CHUNK_EL // max(1, nk * 2 ** D)))
        for a0 in range(0, n, nr):
            a1 = min(n, a0 + nr)
            bq = self.beta(U[a0:a1]) - self.q[None]
            P = np.zeros((a1 - a0, nk, 2 ** D))
            P[:, :, 0] = 1.0
            for o in range(D):
                b = 1 << o
                P[:, :, b:2 * b] = P[:, :, 0:b] * bq[:, :, o:o + 1]
            out[a0:a1] = np.einsum("nks,ks->ns", P, H)
        out[:, 0] = self.intercept
        lm = self.lin_main(U)
        for o in range(D):
            out[:, 1 << o] += lm[:, o]
        return out


def kernel_term(cm, X_ref, dev="cpu"):
    fam = getattr(cm.model_, "family", "s0")
    if fam == "s0":
        return S0Term(cm, X_ref, dev)
    if fam in ("rbf", "s1u"):
        return SmoothTerm(cm, X_ref, dev)
    raise NotImplementedError(f"kernel family {fam!r} (s1 with knots is not used by the frozen entries)")


# ================================================================================================ other members
class LinearTerm:
    """E1 (DMember of LinearV12NoPatch): fold mean of ridge models. Purified main effect per variable."""

    def __init__(self, dm, X_ref):
        self.dm = dm
        mods = [dm.full_model_] if dm.full_model_ is not None else list(dm.fold_models_)
        self.mods = mods
        self.var_names = list(dict.fromkeys(c for m in mods for c in m.names_))
        self.D = len(self.var_names)
        raw = self._raw(X_ref)
        self.mean = raw["mains"].mean(0)
        self.intercept = float(raw["b"] + self.mean.sum())

    def _raw(self, X):
        n = len(X)
        mains = np.zeros((n, self.D))
        b = 0.0
        for m in self.mods:
            Z, _ = m._design(X.reset_index(drop=True).copy())
            W, b0 = m._coef()
            for j, c in enumerate(m.names_):
                mains[:, self.var_names.index(c)] += Z[:, j] * W[0, j] / len(self.mods)
            b += float(b0[0]) / len(self.mods)
        return dict(mains=mains, b=b)

    def explain(self, X):
        raw = self._raw(X)
        mains = raw["mains"] - self.mean[None]
        return dict(intercept=self.intercept, mains=mains)

    def predict(self, X):
        return np.asarray(self.dm.predict(X), float)


class RuleTerm:
    """Rule member R (SubsetModel). raw: the exported F_S (sets of U columns -> sets of original variables).
    purified: each rule = coef prod_o G_o(x_o), G_o = product of the rule's interval tests on the columns of o;
    F_S = coef prod_{o not in S} A_o prod_{o in S} (G_o - A_o), A_o = mu(G_o = 1). Exact."""

    def __init__(self, im, sm, X_ref):
        self.im, self.sm = im, sm
        vars_ = list(im.prep.vars_)
        self.var_names, self.orig = _groups(vars_)
        self.D = len(self.var_names)
        self.rule_vars = []
        for r in sm.rules:
            vs = sorted({int(self.orig[f]) for f, _, _ in r})
            self.rule_vars.append(vs)
        nR = len(sm.rules)
        self.q = np.array([len(v) for v in self.rule_vars], np.int64)
        qmax = int(self.q.max()) if nR else 1
        self.pos = -np.ones(sm.feat.shape, np.int64)                       # slot -> position of its variable
        self.rv = -np.ones((nR, qmax), np.int64)                           # rule -> variable indices
        for a, r in enumerate(sm.rules):
            self.rv[a, :len(self.rule_vars[a])] = self.rule_vars[a]
            for b, (f, _, _) in enumerate(r):
                self.pos[a, b] = self.rule_vars[a].index(int(self.orig[f]))
        Uref = np.asarray(im.apply(X_ref.reset_index(drop=True)), np.float32)
        A = np.zeros((nR, qmax))
        for a0 in range(0, len(Uref), 2048):
            A += self.Gall(Uref[a0:a0 + 2048]).sum(0)
        self.Aall = A / len(Uref)                                          # padded slots: G = 1 -> A = 1
        self.A = [self.Aall[a, :self.q[a]] for a in range(nR)]
        self.intercept = float(sm.b0 + np.sum(sm.coef * np.prod(self.Aall, 1))) if nR else float(sm.b0)

    def Gall(self, U32):
        """(n, nR, qmax) interval tests grouped by variable; padded positions = 1."""
        sm = self.sm
        nR, qmax = self.rv.shape
        G = np.ones((len(U32), nR, qmax))
        ar = np.arange(nR)
        for b in range(sm.feat.shape[1]):
            f = sm.feat[:, b]
            ok_rule = f >= 0
            x = U32[:, np.where(ok_rule, f, 0)]
            ok = (x > sm.lo[None, :, b]) & (x <= sm.hi[None, :, b])
            ok[:, ~ok_rule] = True
            pb = np.where(ok_rule, self.pos[:, b], 0)
            G[:, ar, pb] *= ok
        return G

    def _G(self, U32, a):
        """(n, |vars|) 0/1 interval tests of rule a grouped by variable (float32 tests as SubsetModel)."""
        vs = self.rule_vars[a]
        G = np.ones((len(U32), len(vs)))
        for f, lo, hi in self.sm.rules[a]:
            x = U32[:, f]
            ok = (x > np.float32(lo)) & (x <= np.float32(hi))
            G[:, vs.index(int(self.orig[f]))] *= ok
        return G

    def u(self, X):
        return np.asarray(self.im.apply(X.reset_index(drop=True)), np.float32)

    def raw(self, X):
        """dict var-tuple -> (n,) raw F_S (the production export grouped by original variable), and b0."""
        U = self.u(X)
        F = self.sm.components(U)
        out = {}
        for i, S in enumerate(self.sm.subsets):
            key = tuple(sorted({int(self.orig[f]) for f in S}))
            out[key] = out.get(key, 0.0) + F[:, i]
        return out, float(self.sm.b0)

    def purified(self, X):
        """dict var-tuple -> (n,) purified F_S (key () = the constant part, added to the intercept)."""
        import scipy.sparse as sp
        if getattr(self, "_plan", None) is None:                          # key map: depends on the rules only
            keys, kid, plan = [], {}, []
            for q in np.unique(self.q):
                rs = np.flatnonzero(self.q == q)
                for mask in range(1, 1 << int(q)):
                    ids = []
                    for r in rs:
                        key = tuple(int(self.rv[r, i]) for i in range(int(q)) if (mask >> i) & 1)
                        if key not in kid:
                            kid[key] = len(keys)
                            keys.append(key)
                        ids.append(kid[key])
                    plan.append((int(q), rs, mask, np.asarray(ids)))
            mats = [sp.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))), shape=(len(keys), len(ids)))
                    for _, _, _, ids in plan]
            self._plan, self._keys, self._mats = plan, keys, mats
        U = self.u(X)
        n = len(U)
        out = np.zeros((n, len(self._keys)))
        ch = max(1, int(CHUNK_EL // max(1, self.rv.size)))
        for a0 in range(0, n, ch):
            a1 = min(n, a0 + ch)
            T = self.Gall(U[a0:a1]) - self.Aall[None]
            for (q, rs, mask, ids), S in zip(self._plan, self._mats):
                v = np.broadcast_to(self.sm.coef[None, rs], (a1 - a0, len(rs))).copy()
                for i in range(q):
                    v *= T[:, rs, i] if (mask >> i) & 1 else self.Aall[None, rs, i]
                out[a0:a1] += np.asarray(S @ v.T).T
        return {k: out[:, i] for i, k in enumerate(self._keys)}

    def predict(self, X):
        return self.sm.predict(self.u(X))


# ================================================================================================ the explainer
class HARExplainer:
    """Exact explanation of a finished HAR35 work dir. Loads on CPU. X: raw feature frame (as for predict)."""

    def __init__(self, work, dev="cpu", pairs=True):
        t0 = time.perf_counter()
        E, pred = _load_engine(work)
        self.E = E
        self.pred = pred
        with open(os.path.join(work, "data.pkl"), "rb") as f:
            self.Xref = pickle.load(f)["X"]
        self.dev, self.pairs = dev, pairs
        self.t_load = time.perf_counter() - t0
        p = self.pred
        self.stack = p.final["stack"]
        self.w = np.asarray(self.stack["w"], float)
        self.names = p.names if p.kind != "prior" else []
        self.members = {}          # name -> dict(kind, weight, parts)
        t0 = time.perf_counter()
        for (kind, aid), wj in zip(self.names, self.w):
            if wj == 0.0:
                continue
            key = f"{kind}:{aid}"
            if kind == "lib":
                self.members[key] = self._wrap(p.members[aid], wj)
            elif kind == "E12":
                self.members[key] = dict(kind="rule", weight=wj,
                                         term=RuleTerm(p.rule["im"], p.rule["E12"], self.Xref))
            else:
                raise NotImplementedError(f"stack column kind {kind}")
        self.t_pre = time.perf_counter() - t0
        allv = []
        for mm in self.members.values():
            for t in self._terms(mm):
                allv += t.var_names
        self.var_names = list(self.Xref.columns)

    def _wrap(self, obj, wj):
        t = type(obj).__name__
        if t == "CMember26":
            return dict(kind="kernel", weight=wj, term=kernel_term(obj, self.Xref, self.dev))
        if t == "DMember":
            if obj.name == "E2":                                   # additive splines: exact GA2M export
                return dict(kind="ga2m", weight=wj, term=_ga2m.GA2MTerm.from_dmember(obj, self.Xref))
            if obj.name != "E1":
                raise NotImplementedError(f"DMember {obj.name}")
            return dict(kind="linear", weight=wj, term=LinearTerm(obj, self.Xref))
        if t == "_E3Pred":                                            # E3 (mains + pairs): exact GA2M export
            return dict(kind="ga2m", weight=wj, term=_ga2m.GA2MTerm.from_e3(obj, self.Xref))
        if t == "PiecewiseBoxMember28":
            sm = obj.m
            if sm.zones is not None:
                raise NotImplementedError("soft zones")
            locs = [kernel_term(_cmember(m), self.Xref, self.dev) for m in sm.models]
            glob = kernel_term(_cmember(sm.g), self.Xref, self.dev)
            return dict(kind="piecewise_box", weight=wj, obj=obj, locals=locs, glob=glob)
        if t == "RoutedPredictor":
            locs = [kernel_term(_cmember(m), self.Xref, self.dev) for m in obj.models]
            return dict(kind="routed", weight=wj, obj=obj, locals=locs)
        raise NotImplementedError(f"member type {t}")

    @staticmethod
    def _terms(mm):
        if mm["kind"] in ("kernel", "linear", "rule", "ga2m"):
            return [mm["term"]]
        return list(mm["locals"]) + ([mm["glob"]] if "glob" in mm else [])

    # ---- gates
    def gates(self, mm, Xc):
        """list of (label, row mask, term) whose masked sum is the member value."""
        if mm["kind"] == "piecewise_box":
            sm = mm["obj"].m
            Ee = sm.router.encode(Xc)
            r = sm.router.assign_E(Ee)
            ins = sm.env.inside(Ee)[np.arange(len(Xc)), r]
            out = [(f"cell{k}", (r == k) & ins, t) for k, t in enumerate(mm["locals"])]
            out.append(("fallback_global", ~ins, mm["glob"]))
            return out
        if mm["kind"] == "routed":
            r = mm["obj"].router.route(Xc)
            return [(f"region{k}", r == k, t) for k, t in enumerate(mm["locals"])]
        return [("global", np.ones(len(Xc), bool), mm["term"])]

    # ---- main entry
    def explain(self, X, all_subsets=None, subsets=()):
        """Exact decomposition of the prediction for the rows of X.

        Returns dict with per-row arrays: pred (final), score, delta_clip, b0, member_values (Level 1: w_j m_j(x)),
        and parts: one dict per (member, gate) with, already times the stack weight and the gate,
          intercept (n,), mains (n, V), pairs {(a, b): (n,)} (a < b, global variable indices), rest (n,) (all
          higher-order terms; s0 all-orders: everything of order >= 2), named {S: (n,)} for the requested subsets,
          allsub (rows of the gate, 2^D) when D <= 12 (local variable bit masks; var_idx maps them).
        recon = b0 + sum over parts (intercept + mains + pairs + rest) + delta_clip  (== pred up to rounding).
        subsets: named subsets as tuples of original column names (on demand, every member and region).
        Variables are the ORIGINAL columns of the cleaned frame (one-hot levels grouped)."""
        Xc = self.E.clean_frame(X, self.pred.schema)
        n = len(Xc)
        V = self.var_names
        tim = {}
        parts, member_vals = [], {}
        cols = np.zeros((n, len(self.w)))
        for jcol, ((kind, aid), wj) in enumerate(zip(self.names, self.w)):
            key = f"{kind}:{aid}"
            if key not in self.members:
                continue
            mm = self.members[key]
            t0 = time.perf_counter()
            if mm["kind"] == "rule":
                term = mm["term"]
                fval = term.predict(Xc)
                pur = term.purified(Xc)
                mains = np.zeros((n, len(V)))
                pairs, rest, nz = {}, np.zeros(n), 0
                for S, v in pur.items():
                    gS = tuple(sorted(V.index(term.var_names[o]) for o in S))
                    nz += 1
                    if len(gS) == 1:
                        mains[:, gS[0]] += wj * v
                    elif len(gS) == 2:
                        pairs[gS] = pairs.get(gS, 0.0) + wj * v
                    else:
                        rest += wj * v
                named = {}
                for S in subsets:
                    if all(s in term.var_names for s in S):
                        sidx = tuple(sorted(term.var_names.index(s) for s in S))
                        named[tuple(S)] = wj * pur.get(sidx, np.zeros(n)) if sidx else np.full(n, wj * term.intercept)
                    else:
                        named[tuple(S)] = np.zeros(n)
                parts.append(dict(member=key, gate="global", family="rule", mask=np.ones(n, bool), weight=wj,
                                  intercept=np.full(n, wj * term.intercept), mains=mains, pairs=pairs, rest=rest,
                                  named=named, f=fval, n_subsets=nz, order_kind="purified rules: all subsets exact",
                                  var_idx=[V.index(v) for v in term.var_names]))
                cols[:, jcol] = fval
            elif mm["kind"] == "linear":
                term = mm["term"]
                ex = term.explain(Xc)
                fval = term.predict(Xc)
                mains = np.zeros((n, len(V)))
                for o, nm in enumerate(term.var_names):
                    mains[:, V.index(nm)] = wj * ex["mains"][:, o]
                named = {tuple(S): (mains[:, V.index(S[0])] if len(S) == 1 and S[0] in term.var_names
                                    else np.zeros(n)) for S in subsets}
                parts.append(dict(member=key, gate="global", family="linear", mask=np.ones(n, bool), weight=wj,
                                  intercept=np.full(n, wj * ex["intercept"]), mains=mains, pairs={}, rest=np.zeros(n),
                                  named=named, f=fval, n_subsets=term.D, order_kind="additive: exact",
                                  var_idx=[V.index(v) for v in term.var_names]))
                cols[:, jcol] = fval
            elif mm["kind"] == "ga2m":
                term = mm["term"]
                ev = term.evaluate(Xc, raw=False)
                fval, pur = ev["f"], ev["purified"]
                gi = [V.index(v) for v in term.var_names]
                mains = np.zeros((n, len(V)))
                pairs, rest = {}, np.zeros(n)
                for S, v in pur.items():
                    gS = tuple(sorted(gi[o] for o in S))
                    if len(gS) == 1:
                        mains[:, gS[0]] += wj * v
                    elif len(gS) == 2:
                        pairs[gS] = pairs.get(gS, 0.0) + wj * v
                    else:
                        rest += wj * v
                named = {}
                for S in subsets:
                    if all(s in term.var_names for s in S):
                        sidx = tuple(sorted(term.var_names.index(s) for s in S))
                        named[tuple(S)] = wj * pur.get(sidx, np.zeros(n)) if sidx else np.full(n, wj * term.intercept)
                    else:
                        named[tuple(S)] = np.zeros(n)
                allsub = None
                if (all_subsets if all_subsets is not None else True) and term.D <= ALLSUB_D:
                    allsub = np.zeros((n, 2 ** term.D))
                    allsub[:, 0] = term.intercept
                    for S, v in pur.items():
                        allsub[:, sum(1 << o for o in S)] += v
                    allsub = wj * allsub
                parts.append(dict(member=key, gate="global", family=term.family, mask=np.ones(n, bool), weight=wj,
                                  intercept=np.full(n, wj * term.intercept), mains=mains, pairs=pairs, rest=rest,
                                  named=named, f=fval, allsub=allsub, allsub_rows=np.arange(n), n_subsets=len(pur),
                                  order_kind=f"GA2M (order <= {term.order}): purified, all subsets exact",
                                  var_idx=gi))
                cols[:, jcol] = fval
            else:
                fval = np.zeros(n)
                for gname, msk, term in self.gates(mm, Xc):
                    ii = np.flatnonzero(msk)
                    p = self._kernel_part(term, Xc.iloc[ii].reset_index(drop=True), all_subsets, subsets)
                    fval[ii] = p["f"]
                    full = self._scatter(p, ii, n, wj, len(V), term, V)
                    full.update(member=key, gate=gname, mask=msk, weight=wj)
                    parts.append(full)
                cols[:, jcol] = fval
            member_vals[key] = wj * cols[:, jcol]
            tim[key] = time.perf_counter() - t0
        b0 = float(self.stack.get("b0", 0.0))
        score = b0 + cols @ self.w
        lo, hi = self.stack["y_range"]
        pred = np.clip(score, lo, hi)
        recon = np.full(n, b0)
        for p in parts:
            recon = recon + self.part_sum(p)
        recon = recon + (pred - score)
        return dict(pred=pred, score=score, delta_clip=pred - score, b0=b0, member_values=member_vals, parts=parts,
                    recon=recon, var_names=V, timing=tim)

    def _kernel_part(self, term, Xg, all_subsets, subsets):
        n = len(Xg)
        if n == 0:
            return dict(f=np.zeros(0), ex=None, allsub=None, named={})
        U = term.u(Xg)
        t0 = time.perf_counter()
        f = term.predict(U)
        t_pred = time.perf_counter() - t0
        t0 = time.perf_counter()
        if isinstance(term, S0Term):
            ex = term.explain(U, f=f, want_pairs=self.pairs and term.order == 2 and term.Hp is not None)
        else:
            ex = term.explain(U, want_pairs=self.pairs and term.D <= PAIR_D)
        t_ex = time.perf_counter() - t0
        allsub = None
        t0 = time.perf_counter()
        if (all_subsets if all_subsets is not None else True) and term.D <= ALLSUB_D:
            allsub = term.all_subsets(U)
        t_all = time.perf_counter() - t0
        named = {}
        if subsets:
            idx = [tuple(sorted(term.var_names.index(s) for s in S)) if all(s in term.var_names for s in S) else None
                   for S in subsets]
            ok = [s for s in idx if s is not None]
            vals = term.subsets(U, ok) if ok else np.zeros((n, 0))
            c = 0
            for S, s in zip(subsets, idx):
                if s is None:
                    named[tuple(S)] = np.zeros(n)
                else:
                    named[tuple(S)] = vals[:, c]
                    c += 1
        return dict(f=f, ex=ex, allsub=allsub, named=named, t_pred=t_pred, t_ex=t_ex, t_all=t_all)

    @staticmethod
    def _scatter(p, ii, n, wj, DV, term, V):
        ex = p["ex"]
        mains = np.zeros((n, DV))
        rest = np.zeros(n)
        pairs = {}
        icpt = np.zeros(n)
        gi = [V.index(nm) for nm in term.var_names]
        if ex is not None:
            icpt[ii] = wj * ex["intercept"]
            mains[np.ix_(ii, gi)] = wj * ex["mains"]
            if ex.get("pairs") is not None:
                P = ex["pairs"]
                for a in range(len(gi)):
                    for b in range(a + 1, len(gi)):
                        z = np.zeros(n)
                        z[ii] = wj * P[:, a, b]
                        pairs[tuple(sorted((gi[a], gi[b])))] = z
                rest[ii] = wj * (ex["orders"][:, 3:].sum(1) if ex["orders"].shape[1] > 3 else 0.0)
            else:
                rest[ii] = wj * ex["orders"][:, 2:].sum(1)
        named = {}
        for S, v in p["named"].items():
            z = np.zeros(n)
            z[ii] = wj * v
            named[S] = z
        allsub = p["allsub"]
        return dict(family=f"{getattr(term.m, 'family', 's0')}/o{term.order or 'A'}", intercept=icpt, mains=mains,
                    pairs=pairs, rest=rest, named=named, allsub=None if allsub is None else wj * allsub,
                    allsub_rows=ii, f=p["f"], f_rows=ii, order_kind=None if ex is None else ex["order_kind"],
                    orders=None if ex is None else wj * ex["orders"], name=term.name, D=term.D, M=len(term.L),
                    timing=dict(predict=p.get("t_pred", 0.0), explain=p.get("t_ex", 0.0), allsub=p.get("t_all", 0.0)),
                    var_idx=gi)

    @staticmethod
    def part_sum(p):
        s = p["intercept"] + p["mains"].sum(1) + p["rest"]
        for v in p["pairs"].values():
            s = s + v
        return s

    def global_terms(self, ex, max_order=2):
        """Level 2 (members fit on all rows) and Level 3 (piecewise (region) members) views. Returns dict:
          global: {S (tuple of names): (n,)} summed over the members with gate 'global' (intercept under ()).
          regional: {(member, gate, S): (n,)} region parts (the region mask is already applied).
          rest_global / rest_regional: the exact higher-order remainders."""
        V = ex["var_names"]
        G, R = {}, {}
        rg, rr = 0.0, 0.0
        for p in ex["parts"]:
            tgt = G if p["gate"] == "global" else R
            pre = () if p["gate"] == "global" else (p["member"], p["gate"])

            def add(S, v):
                k = pre + (S,) if pre else S
                tgt[k] = tgt.get(k, 0.0) + v
            add((), p["intercept"])
            for o in np.flatnonzero(np.any(p["mains"] != 0, 0)):
                add((V[o],), p["mains"][:, o])
            if max_order >= 2:
                for (a, b), v in p["pairs"].items():
                    add((V[a], V[b]), v)
            if p["gate"] == "global":
                rg = rg + p["rest"]
            else:
                rr = rr + p["rest"]
        return dict(global_=G, regional=R, rest_global=rg, rest_regional=rr)


def _cmember(m):
    t = type(m).__name__
    if t == "CMember26":
        return m
    if t == "DF":
        return _cmember(m.m)
    if hasattr(m, "m_"):
        return _cmember(m.m_)
    raise NotImplementedError(f"local model {t}")
