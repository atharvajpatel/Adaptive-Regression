r"""Sparse local B-spline tensor GA2M / GA3M (round 8, stream B).

Cubic (degree 3) B-splines on quantile or uniform breakpoints. A row activates at most 4 functions per main effect
and 16 per pair. The design is sparse and local; the engine (halmodel.primal_ga2m_core.LocalGA2M) applies it
matrix-free on the GPU and solves the penalized least squares problem with block-Jacobi PCG.
Penalties:
  penalty = "pspline" (A): difference penalty of order diff_order (default 2) per main; pairs and triples use the
            te() sum of row / column (/ slice) difference penalties (Wood 2006), plus a ridge of weight nu_null on
            the one-dimensional anchored null space (bilinear term) of each numeric interaction.
  penalty = "har" (B): the HAR coefficient geometry. For degree q the HAR basis on the same breakpoints is
            {1, (u - t_0)^p / p! (p <= q), (u - t_a)_+^q / q! (interior t_a)}. It spans the same space as the
            degree-q B-splines, so an exact invertible map T exists for every q (q = 1: hinge <-> hat; q = 3:
            truncated power <-> cubic B-spline). Ridge on the HAR coefficients = c' T^-T T^-1 c.
Identifiability: anchoring at the lower breakpoint (see the engine). purify() gives the zero-mean decomposition.
"""
from __future__ import annotations

from .primal_ga2m_core import LocalGA2M


class BSplineGA2MBlock(LocalGA2M):
    """The round 8 class (block-Jacobi preconditioner). BSplineGA2M is the default: precond="auto"."""

    def __init__(self, degree=3, penalty="pspline", knots_main=64, knots_pair=12, knots_triple=6, knot_rule="quantile",
                 **kw):
        super().__init__(degree=degree, knots_main=knots_main, knots_pair=knots_pair, knots_triple=knots_triple,
                         knot_rule=knot_rule, penalty=penalty, **kw)


def __getattr__(name):
    """Round 10 default: BSplineGA2M is the class with precond="auto" (halmodel.primal_fast).
    BSplineGA2MBlock is the round 8 block-Jacobi class. The import is lazy: primal_fast imports this module."""
    if name == "BSplineGA2M":
        from .primal_fast import FastBSplineGA2M
        return FastBSplineGA2M
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
