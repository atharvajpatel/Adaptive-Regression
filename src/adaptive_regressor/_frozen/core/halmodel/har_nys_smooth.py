"""Smooth Nystrom HAR family: the NysHAR engine (halmodel.har_nys) with smooth kernels.

Same engine as NysHAR: landmarks L (all unique rows when there are at most M of them, which gives exact kernel ridge),
Nystrom map Phi(x) = K(x, L) Q_+ e_+^-1/2, design [Phi, linear part, constant column], every training row in the
fit, per-fold Gram blocks streamed on the GPU, closed-form CV and honest nested selection of (kernel parameter,
lambda), multi-output targets, float64. Only the kernel and its parameter grid change. Inputs are the min-max
features clipped to [0, 1] (as halmodel.har2.kernel_input does for hinge features).

family = "s1"  : hinge HAL kernel, knots = the landmarks (weights = duplicate counts):
                 K(x, x') = sum_k w_k [ prod_j (1 + gamma (x_j - r_kj)_+ (x'_j - r_kj)_+) - 1 ].
                 max_knots < M uses a fixed random subset of the landmarks as knots (mass kept). Cost per row:
                 M x knots x d.
family = "s1u" : s1 with a uniform product knot measure (closed form, cubic-spline ANOVA kernel):
                 K(x, x') = prod_j (1 + gamma m_j^2 (3 M_j - m_j) / 6) - 1, m_j = min(x_j, x'_j), M_j = max.
                 Cost per row: M x d.
family = "rbf" : ANOVA-RBF, parameters (h, c), no ARD: K(x, x') = prod_j (1 + c exp(-h (x_j - x'_j)^2)) - 1.
max_order = m (s1u, rbf): keep only the feature subsets of size <= m in the expansion
                 prod_j (1 + c t_j) - 1 = sum_S c^|S| prod_{j in S} t_j (elementary symmetric polynomials).
Landmark rules (NysHAR `landmarks`) work for s1u and rbf (the kernel does not depend on the landmarks). Not for s1.
Overflow guard: a parameter is kept only when the log of the largest kernel factor product is below 300 (margin for eigh and the Gram sums).
"""
from __future__ import annotations

import numpy as np

from .har_nys import NysHAR

S1_GAMMAS = tuple(10.0 ** np.arange(-4.0, 4.01, 0.5))       # smoke: ga2m picked 0.1, then 10^-2.5 (old lower edges)
RBF_PARAMS = tuple((h, c) for h in (0.5, 2.0, 8.0, 32.0) for c in (0.001, 0.01, 0.1, 1.0))   # smoke: c lower edge
FAMILIES = ("s1", "s1u", "rbf")
LOG_MAX = 300.0


class SmoothNysHAR(NysHAR):
    def __init__(self, family="s1", M=4096, gammas=None, max_knots=None, progress=True, lam_ref="kernel", **kw):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if family == "s1" and (kw.get("max_order") is not None or kw.get("landmarks", "uniform") != "uniform"):
            raise ValueError("s1: max_order and adaptive landmarks are not implemented")
        if gammas is None:
            gammas = RBF_PARAMS if family == "rbf" else S1_GAMMAS
        if family == "rbf":                                        # (h, c) tuples: hashable keys in NysHAR
            gammas = tuple((float(p[0]), float(p[1])) for p in gammas)
        super().__init__(M=M, gammas=gammas, progress=progress, lam_ref=lam_ref, **kw)
        self.family, self.max_knots = family, max_knots

    # ------------------------------------------------------------------ inputs, knots, parameter grid
    def _u(self, Z):
        return np.ascontiguousarray(np.clip(super()._u(Z), 0.0, 1.0))

    def _set_knots(self, Uu, cnt):
        """The smooth families do not use the s0 knot set."""
        self.R_ = self.wR_ = None

    def _knots(self, L, w):
        """Knots for s1: the landmarks, or a fixed random subset of them (total weight kept)."""
        if self.max_knots is None or len(L) <= self.max_knots:
            return L, np.asarray(w, np.float64)
        rng = np.random.default_rng(self.seed + 23)
        idx = np.sort(rng.choice(len(L), self.max_knots, replace=False))
        wk = np.asarray(w, np.float64)[idx]
        return L[idx], wk * (float(np.sum(w)) / float(wk.sum()))

    def _log_max_factor(self, g, L):
        """Upper bound of log prod_j (largest factor of feature j). Inputs are in [0, 1]."""
        if self.family == "s1":
            R, wk = self._knots(L, self.w_)
            hmax = np.clip(1.0 - R.min(0), 0.0, 1.0)
            return float(np.sum(np.log1p(g * hmax ** 2)) + np.log(wk.sum()))
        from .har_nys import log_order_sum
        d = L.shape[1]
        c = g / 3.0 if self.family == "s1u" else g[1]
        if self.max_order is None or self.max_order >= d:
            return float(d * np.log1p(c))
        return log_order_sum(np.log(c), d, self.max_order)

    def _gamma_grid(self, U, L):
        keep = [g for g in self.gammas if self._log_max_factor(g, L) < LOG_MAX]
        if not keep:
            raise ValueError("every kernel parameter overflows for this d")
        self.dropped_params_ = [g for g in self.gammas if g not in keep]
        return keep

    def _weighted_cross(self, L, w, gams):
        from halgpu.har_smooth_gpu import HingeCross, ProdCross
        if self.family == "s1":
            R, wk = self._knots(L, w)
            return HingeCross(L, R, wk, gams)
        if self.family == "s1u":
            return ProdCross(L, gams, mode=1, order=self.max_order)
        return ProdCross(L, gams, mode=0, order=self.max_order)

    def summary(self):
        out = super().summary()
        kept = [g for g in self.gammas if g not in getattr(self, "dropped_params_", [])]
        g = self.gamma_
        if self.family == "rbf":
            hs, cs = sorted({k[0] for k in kept}), sorted({k[1] for k in kept})
            edge = (len(hs) > 1 and g[0] in (hs[0], hs[-1])) or (len(cs) > 1 and g[1] in (cs[0], cs[-1]))
        else:
            edge = len(kept) > 1 and g in (min(kept), max(kept))
        out.update(family=self.family, max_knots=self.max_knots, param_at_edge=bool(edge),
                   dropped_params=[list(g) if isinstance(g, tuple) else g for g in getattr(self, "dropped_params_", [])])
        return out
