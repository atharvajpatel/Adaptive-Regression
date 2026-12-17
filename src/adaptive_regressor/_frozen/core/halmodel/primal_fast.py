r"""Automatic preconditioner selection for the component-wise GA2M / GA3M engine (round 10, stream G).

This module wraps halmodel.primal_spectral.SpectralMixin. It does not change the frozen modules.
precond="auto" (default) picks the preconditioner for each call of _precond:
  regression, HAR penalty in centered coordinates      -> "coupled" (exact joint main-pair penalty, Woodbury core)
  regression, any other penalty (block diagonal)       -> "dr"      (same operator as "block", cached DR basis)
  binary / multiclass                                  -> "block"   (the Gram changes at each Newton step, so a
                                                                     cached DR basis gives no gain)
Fallback: if "dr" or "coupled" fails (core size m > max_core, core not positive definite, non-finite DR basis),
the model uses "block" for the rest of that structure and records the event in precond_fallbacks_.
The estimator does not change: every mode solves the same penalized least squares problem. Only the PCG path
changes ("dr": same iterates as "block"; "coupled": other iterates, same solution to the PCG tolerance).
Truncation (trunc) is a different estimator; "auto" does not accept it.

Speedup (exact): a preconditioner cache. The CV loops call _precond with the same Gram, lambda, multipliers and
Gram scale for every fold, and again for the adjoint solve of the hypergradient (up to 10 equal builds per CV
evaluation). The cache returns the same factors; only w0 (it depends on the row-weight sum) is recomputed.
Telemetry: precond_log_ (calls per effective mode), precond_cache_hits_, timers["cv_order"] (wall time of the
order-level lambda search), timers["precond_cached"] (number of cache hits).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch

from .primal_ga2m_core import DT, LocalGA2M
from .primal_spectral import SpectralMixin

try:                                          # after the round 10 default patch: the block classes have new names
    from .bspline_ga2m import BSplineGA2MBlock as _BSplineBase
    from .primal_ga2m import PrimalGA2MBlock as _PrimalBase
except ImportError:                           # before the patch
    from .bspline_ga2m import BSplineGA2M as _BSplineBase
    from .primal_ga2m import PrimalGA2M as _PrimalBase


def choose_precond(penalty, constraint, task="regression"):
    """The preconditioner mode that is valid and fastest for this penalty, constraint and task."""
    if task != "regression":
        return "block"
    if penalty == "har" and constraint == "center":
        return "coupled"
    return "dr"


class AutoPrecondMixin(SpectralMixin):
    """SpectralMixin with precond="auto", a block fallback and an exact preconditioner cache."""

    def __init__(self, *args, precond="auto", cache_precond=True, **kw):
        if precond == "auto" and kw.get("trunc") is not None:
            raise ValueError("trunc changes the estimator; use precond='dr' explicitly")
        self.precond_request = precond
        super().__init__(*args, precond=("block" if precond == "auto" else precond), **kw)
        self.cache_precond = cache_precond
        self.precond_log_ = Counter()
        self.precond_fallbacks_ = []
        self.precond_cache_hits_ = 0
        self._fb = False
        self._pcache = None

    # ------------------------------------------------------------------ mode
    def _want(self):
        if self.precond_request != "auto":
            return self.precond_request
        if self._fb:
            return "block"
        return choose_precond(self.penalty, self.constraint, getattr(self, "task_", "regression"))

    def _reset_mode(self):
        self._fb = False
        self._pcache = None

    def _setup(self, comps, order_override=None):
        super()._setup(comps, order_override)
        self._reset_mode()

    def _load_struct(self, d):
        super()._load_struct(d)
        self._reset_mode()

    def _sp_build(self, grams):
        self._pcache = None
        super()._sp_build(grams)
        for st in self._sp["grp"]:
            for k in ("V", "a", "b"):
                if not bool(torch.isfinite(st[k]).all()):
                    self._sp = None
                    raise RuntimeError(f"non-finite DR basis ({k})")

    # ------------------------------------------------------------------ cache key
    def _pkey(self, grams, lam, gscale):
        fp = np.array([float(g.sum()) for g in grams] + [float((grams[0] ** 2).sum())])
        lk = tuple(sorted((int(o), float(v)) for o, v in lam.items()))
        return (self.precond, fp.tobytes(), lk, self.cmult_.cpu().numpy().tobytes(), float(gscale))

    @staticmethod
    def _copy_out(pre, out):
        for a_, b_ in zip(out["facs"], pre["facs"]):
            a_.copy_(b_)
        out["w0"].copy_(pre["w0"])
        return out

    # ------------------------------------------------------------------ preconditioner
    def _precond(self, grams, lam, gscale=1.0, wsum=1.0, out=None):
        want = self._want()
        if want != self.precond:                          # buffers of the old mode have other shapes: drop them
            self.precond = want
            self._sp = None
            self._gstate = {}
            self._pcache = None
            out = None
        eff = self.precond if self._sp_active() else "block"
        if eff == "block":                                # the round 8 path, unchanged (in place, no cache)
            self.precond_log_["block"] += 1
            return LocalGA2M._precond(self, grams, lam, gscale, wsum, out)
        w0 = torch.full((1,), 1.0 / max(gscale * wsum, 1e-300), dtype=DT, device=self.device)
        key = None
        if self.cache_precond and isinstance(lam, dict):
            key = self._pkey(grams, lam, gscale)
            c = self._pcache
            if c is not None and c[0] == key and self._sp is not None and self._same_fp(grams):
                self.precond_cache_hits_ += 1
                self.timers["precond_cached"] += 1
                self.precond_log_[eff] += 1
                pre = dict(facs=c[1], w0=w0)
                return self._copy_out(pre, out) if out is not None else pre
        try:
            pre = super()._precond(grams, lam, gscale, wsum, None)
        except RuntimeError as e:                         # torch.linalg.LinAlgError is a RuntimeError
            if self.precond == "block" or self.precond_request != "auto":
                raise
            self.precond_fallbacks_.append(dict(mode=self.precond, n_comp=len(self.cinfo_), error=repr(e)[:200]))
            self._log(f"  [precond] {self.precond} failed ({e!r:.120}); use block for this structure")
            self._fb = True
            self.precond = "block"
            self._sp = None
            self._gstate = {}
            self._pcache = None
            self.precond_log_["block"] += 1
            return LocalGA2M._precond(self, grams, lam, gscale, wsum, None)
        self.precond_log_[eff] += 1
        if key is not None:
            self._pcache = (key, pre["facs"])
        return self._copy_out(pre, out) if out is not None else pre

    # ------------------------------------------------------------------ telemetry
    def _cv_search(self, rows, Yt, foldid, orders, desc="cv", start=None):
        t0 = time.perf_counter()
        try:
            return super()._cv_search(rows, Yt, foldid, orders, desc, start)
        finally:
            self.timers["cv_order"] += time.perf_counter() - t0

    def precond_info(self):
        return dict(request=self.precond_request, mode=self.precond, calls=dict(self.precond_log_),
                    cache_hits=self.precond_cache_hits_, sp_builds=self.sp_builds, fallbacks=list(self.precond_fallbacks_))

    def summary(self):
        s = super().summary()
        s["precond"] = self.precond_info()
        return s


class FastPrimalGA2M(AutoPrecondMixin, _PrimalBase):
    """PrimalGA2M (HAR s0 / s1) with precond="auto"."""


class FastBSplineGA2M(AutoPrecondMixin, _BSplineBase):
    """BSplineGA2M with precond="auto"."""
