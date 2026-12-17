r"""Round 11, stream N: K's hierarchical per-component lambda (rho = 1) as a drop-in for the E3 members.

The E3 members use comp_wrapper's engine classes (patched grouping, nested HAR breakpoints, dense direct solver).
K's HierLambdaMixin (halmodel/hier_lambda.py) replaces only the per-component lambda stage (_cv_component). Here
the mixin sits on top of comp_wrapper's class, so everything else is the E3 engine. The engine files and
comp_wrapper.py are not edited.
Member names: har_s1c_hier1 (= har_s1c_pc + hier rho 1), bs3_psc_hier1 (= bs3_psc_pc + hier rho 1).
The model stays one penalized fit in the same basis: an exact sum of the same purified components.
"""
from __future__ import annotations

from . import comp_wrapper as CW

HIER = {"har_s1c_hier1": "har_s1c_pc", "bs3_psc_hier1": "bs3_psc_pc"}
_CACHE = {}


def _hier_class(base):
    from .hier_lambda import HierLambdaMixin
    if base not in _CACHE:
        _CACHE[base] = type(base.__name__ + "Hier", (HierLambdaMixin, base), {})
    return _CACHE[base]


def build_engine_hier(config, n, rho=1.0, **kw):
    """comp_wrapper.build_engine for the base config, then the same object re-classed with the hier mixin.
    The mixin's own __init__ attributes are set by hand (the engine object is already built)."""
    m = CW.build_engine(HIER.get(config, config), n, **kw)
    m.__class__ = _hier_class(type(m))
    m.rho_grid, m.onesided_grid, m.fixed_grid = (float(rho),), (), ()
    m.arms, m.select = ("indep", "hier"), f"hier_{rho:g}"
    m.outer_folds, m.keep_rows, m.progress = 5, False, False
    m.hier_path_, m.nested_ = None, None
    return m


class _HierMixin:
    rho = 1.0

    def _fit(self, X, yt, task, foldid):
        import time
        t0 = time.perf_counter()
        Xp = self._prep_fit(X)
        self.n_fit_ = len(Xp)
        self.model_ = build_engine_hier(self.config, len(Xp), rho=self.rho, seed=self.seed, device=self.device,
                                        cache_gb=self.cache_gb, comp_maxiter=self.comp_maxiter, n_probe=self.n_probe,
                                        verbose=self.verbose, schedule=self.schedule, **(self.engine_kw or {}))
        self.model_.fit(Xp, yt, task=task, foldid=foldid)
        self.fit_seconds_ = time.perf_counter() - t0
        return self


class HierCompRegressor(_HierMixin, CW.CompRegressor):
    pass


class HierCompClassifier(_HierMixin, CW.CompClassifier):
    pass


def make_member(config, task, **kw):
    if config in HIER:
        C = HierCompRegressor if task == "regression" else HierCompClassifier
        m = C(config=config, **kw)
        return m
    from . import comp_restart as CR
    if config in CR.RS:
        C = CR.RSCompRegressor if task == "regression" else CR.RSCompClassifier
        return C(config=config, **kw)
    return CW.make_member(config, task, **kw)
