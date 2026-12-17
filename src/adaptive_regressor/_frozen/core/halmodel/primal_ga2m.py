r"""Component-wise primal HAR for GA2M / GA3M (round 8, stream B).

Basis (HAR, per component). Main j: f_j(x) = sum_a b_ja phi_ja(x_j). Pair jk: f_jk = sum_ab b_jkab phi_ja(x_j) phi_kb(x_k).
  basis = "s0": phi_a(u) = 1[u >= t_a] (steps at the interior breakpoints t_a).
  basis = "s1": phi_a(u) = (u - t_a)_+ (hinges at the breakpoints t_0 .. t_{m-2}); u is the min-max scaled feature,
                clamped to the training range.
  Categorical: one column per level (pairs drop level 0).
Fit: ridge  sum (y - f)^2 + lambda_main ||b_main||^2 + lambda_pair ||b_pair||^2 (+ lambda_triple ||b_triple||^2), all
components jointly on all training rows; lambdas by honest K-fold CV on the training rows.
Solver: the hinge (step) basis spans the same space as the linear (degree-0) B-splines on the same breakpoints, up
to an invertible map T (c = T b). Ridge on b is then the generalized ridge c' T^-T T^-1 c on the B-spline
coefficients c (pairs: the Kronecker product). The engine (halmodel.primal_ga2m_core.LocalGA2M) solves this with a
sparse local design and PCG on the GPU. har_design() builds the explicit HAR columns; the tests use it to check
that both forms give the same fit.
"""
from __future__ import annotations

import itertools

import numpy as np

from .primal_ga2m_core import LocalGA2M, har_ext_basis

SCHEDULE = {2000: (32, 8), 8000: (64, 12), 32000: (128, 24), 100000: (256, 32)}


class PrimalGA2MBlock(LocalGA2M):
    """The round 8 class (block-Jacobi preconditioner). PrimalGA2M (below) is the default: precond="auto"."""

    def __init__(self, basis="s1", knots_main=64, knots_pair=12, knots_triple=6, knot_rule="quantile", **kw):
        if basis not in ("s0", "s1"):
            raise ValueError("basis must be s0 or s1")
        super().__init__(degree=0 if basis == "s0" else 1, knots_main=knots_main, knots_pair=knots_pair,
                         knots_triple=knots_triple, knot_rule=knot_rule, penalty="har", **kw)
        self.basis = basis


def __getattr__(name):
    """Round 10 default: PrimalGA2M is the class with precond="auto" (halmodel.primal_fast).
    PrimalGA2MBlock is the round 8 block-Jacobi class. The import is lazy: primal_fast imports this module."""
    if name == "PrimalGA2M":
        from .primal_fast import FastPrimalGA2M
        return FastPrimalGA2M
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def har_design(model, X):
    """Explicit HAR design (dense) for a fitted model structure: columns [1, main blocks, pair blocks, ...] with the
    anchored HAR functions (no constant column inside a component). Returns D (n, p_har) and the column blocks
    (component, order). Use for small tests only."""
    cols = [np.ones((len(X), 1))]
    blocks = []
    for ci in model.cinfo_:
        mats = []
        for c, m, mm in zip(ci["comp"], ci["margs"], ci["modemask"]):
            if m.kind == "cat":
                st, W = m.local(X[c].to_numpy())
                E = np.zeros((len(X), m.K))
                E[np.arange(len(X)), st] = W[:, 0]
                E = E[:, mm > 0]
            else:
                u = (X[c].to_numpy().astype(np.float64) - m.lo) / m.scale
                E = har_ext_basis(u, m.t, m.q)[:, 1:]                       # drop the constant (anchor)
            mats.append(E)
        B = mats[0]
        for E in mats[1:]:
            B = (B[:, :, None] * E[:, None, :]).reshape(len(X), -1)
        cols.append(B)
        blocks.append((ci["comp"], ci["order"], B.shape[1]))
    return np.hstack(cols), blocks
