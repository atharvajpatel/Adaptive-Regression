r"""Hierarchical per-component penalty multipliers for the component-wise GA2M / GA3M engine (round 10, stream K).

Model. Each component S gets the penalty lambda_S = lambda_order(S) * scale * 10^d_S (as in lam_mode="component").
The hierarchical form writes d_S = mu + gamma_order(S) + delta_S and adds rho' sum_S delta_S^2 to the 5-fold CV loss.
mu and gamma have no penalty. So, for fixed d, the best (mu, gamma) puts gamma_o at the mean of d over order o, and
the penalty becomes the within-order spread:
    J(d) = CV(d) + rho' sum_o sum_{S in o} (d_S - dbar_o)^2,   rho' = rho * CV(0) / n.
We tune d directly with the same bounds as today (|d_S| <= 4). This is the same model as the (mu, gamma, delta)
form; mu and gamma are reported as mu = mean of gamma, gamma_o = dbar_o - mu, delta_S = d_S - dbar_o.
Scale of rho: n * CV / CV(0) is a deviance in units of sigma^2. A Gaussian prior delta ~ N(0, tau^2) adds
sum delta^2 / tau^2 to it. So rho = 1 / tau^2 (tau in log10 units): rho = 0.1 -> tau 3.2, 1 -> 1, 10 -> 0.32.
Limits: rho = 0 is the current independent tuning (same code path, same start). rho = inf is d_S = gamma_o (one
multiplier per order, tuned by gradient on top of the stage-1 grid lambdas).

Arms (one fit computes all of them; they share the marginals, the stage-1 search and the CV at d = 0):
  global : one multiplier mu for all components, on top of the best TIED lambda of the stage-1 path (one lambda
           for every order, after the type scales). If the stage-1 cache has no tied point (GA3M refit), the start
           is the geometric mean of the order lambdas.
  order  : one multiplier per order (rho = inf).
  indep  : one multiplier per component (rho = 0), the round-8 procedure.
  hier_<rho> : hierarchical, rho from rho_grid (finite, > 0).
  h1f_<rho>  : VARIANT (round 11). One-sided with a FIXED anchor: rho' sum min(d_S - a_o, 0)^2, a_o = the
           multiplier of the order arm (tuned by its own CV first). The anchor does not move when null components
           go up, so the group level cannot drift and weaken the penalty on the true components.
  h1s_<rho>  : VARIANT (round 10). One-sided: rho' sum min(d_S - dbar_o, 0)^2. Only a downward deviation from the order
           mean has a cost, so a null component can still go up to the +4 bound (switched off).
Hypergradient. CV(d) and dCV/dd come from the engine (implicit differentiation, one adjoint PCG solve per fold).
For a reduced map d = A theta (global: A = ones; order: A = order indicator) the gradient is A' dJ/dd.
Selection of rho: fit(select="nested") runs an honest nested CV: K outer folds on the training rows; on each outer
training part the whole procedure runs (stage 1 + all arms); the outer held-out rows score every arm. The rho with
the lowest nested CV wins; the full-data path then gives the final model. The test set is never used.
The estimator stays one joint penalized least squares fit in the same basis, so the model is an exact sum of the
same purified components for every arm.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .primal_ga2m_core import DT, trim_working_set
from .primal_fast import FastBSplineGA2M, FastPrimalGA2M

INF = float("inf")
RHO_GRID = (0.01, 0.1, 1.0, 10.0)        # finite, > 0; rho = 0 is "indep" and rho = inf is "order"


def arm_key(kind, rho=None):
    if kind in ("global", "order", "indep"):
        return kind
    return f"{kind}_{rho:g}"


def hier_penalty(d, groups, rho_s, onesided=False, anchor=None):
    """Penalty rho_s * sum_o sum_S e_S^2 (e = d - dbar_o; one-sided: min(e, 0)) and its gradient in d.
    groups: list of index arrays (one per order). rho_s is the scaled weight (rho * CV(0) / n).
    anchor: a fixed level per component (h1f arms). Then e = d - anchor, and the level does not move with d."""
    pen, g = 0.0, np.zeros_like(d)
    if rho_s == 0.0:
        return pen, g
    if anchor is not None:
        e = d - anchor
        m = np.minimum(e, 0.0) if onesided else e
        return rho_s * float(m @ m), 2.0 * rho_s * m
    for idx in groups:
        e = d[idx] - d[idx].mean()
        if onesided:
            m = np.minimum(e, 0.0)
            pen += rho_s * float(m @ m)
            g[idx] = 2.0 * rho_s * (m - m.mean())        # d dbar / d d_S = 1 / |o| for every S in o
        else:
            pen += rho_s * float(e @ e)
            g[idx] = 2.0 * rho_s * e                      # the dbar term sums to zero
    return pen, g


def decompose(d, groups, orders):
    """(mu, gamma per order, delta per component) of the profiled hierarchical form."""
    dbar = {o: float(d[idx].mean()) for o, idx in zip(orders, groups)}
    mu = float(np.mean(list(dbar.values())))
    delta = np.zeros_like(d)
    for o, idx in zip(orders, groups):
        delta[idx] = d[idx] - dbar[o]
    return mu, {str(o): dbar[o] - mu for o in orders}, delta


class HierLambdaMixin:
    """Adds the arms above to the component stage. Use with the Fast classes (see the bottom of this file)."""

    def __init__(self, *args, rho_grid=RHO_GRID, onesided_grid=(), arms=("global", "order", "indep", "hier"),
                 select="indep", outer_folds=5, keep_rows=False, progress=False, fixed_grid=(), **kw):
        kw["lam_mode"] = "component"                     # the base fit then calls _cv_component (our hook)
        super().__init__(*args, **kw)
        self.rho_grid = tuple(float(r) for r in rho_grid)
        self.onesided_grid = tuple(float(r) for r in onesided_grid)
        self.fixed_grid = tuple(float(r) for r in fixed_grid)     # h1f: one-sided, anchor = the order arm
        self.arms = tuple(arms)
        if self.fixed_grid and "order" not in self.arms:
            raise ValueError("h1f arms need the order arm (it gives the fixed anchor)")
        self.select = select                             # "nested" | an arm key ("indep", "order", "hier_1", ...)
        self.outer_folds = outer_folds
        self.keep_rows = keep_rows
        self.progress = progress                         # one short line per arm and per outer fold
        self.hier_path_ = None
        self.nested_ = None

    # ------------------------------------------------------------------ arm list
    def arm_keys(self):
        ks = []
        if "global" in self.arms:
            ks.append("global")
        if "order" in self.arms:
            ks.append("order")
        if "indep" in self.arms:
            ks.append("indep")
        if "hier" in self.arms:
            ks += [arm_key("hier", r) for r in self.rho_grid]
        ks += [arm_key("h1s", r) for r in self.onesided_grid]
        ks += [arm_key("h1f", r) for r in self.fixed_grid]
        return ks

    def rho_of(self, key):
        """rho of a hierarchical-family key (indep -> 0, order -> inf); None for other keys."""
        if key == "indep":
            return 0.0
        if key == "order":
            return INF
        if key.startswith("hier_"):
            return float(key[5:])
        return None

    # ------------------------------------------------------------------ CV objective (copy of the engine fg)
    def _cv_eval(self, st, d):
        """CV loss and dCV/dd (log10 units) at d. st holds rows, folds, warm starts (updated in place)."""
        rows, Yt, lam, F, n = st["rows"], st["Yt"], st["lam"], self.n_folds, st["rows"]["n"]
        trim_working_set()
        self.cmult_.copy_(torch.tensor(10.0 ** d, dtype=DT, device=self.device))
        tot = 0.0
        grad = torch.zeros(len(self.cinfo_), dtype=DT, device=self.device)
        for k in range(F):
            fm = st["fmask"][k]
            wrow = (~fm).to(DT)
            V = self._fit_fixed(rows, Yt, wrow, lam, st["warm"][k], self.tol_cv, st["grams"], (F - 1) / F)
            st["warm"][k] = V
            eta = self._forward(V, rows)
            tot += self._score(eta, Yt, fm)
            hm = fm.to(DT)[:, None]
            if self.task_ == "regression":
                R, W, cfac = (Yt - eta) * hm, wrow[:, None], 2.0
                pre = self._precond(st["grams"], lam, (F - 1) / F, float(wrow.sum()))
            else:
                Pr = self._probs(eta)
                R = (Yt - Pr) * hm
                W = (Pr * (1 - Pr)).clamp_min(1e-10) * wrow[:, None]
                cfac = 1.0
                pre = self._precond(self._gram_blocks(rows, W.mean(1)), lam, 1.0, float(W.mean(1).sum()))
            rhs = self._adjoint(R, rows)
            a = self._pcg(rows, W, lam, rhs, st["aw"][k], pre, self.tol_cv)
            st["aw"][k] = a
            grad += cfac * self._block_inner(a, V, lam)
        st["n_eval"] += 1
        return tot / n, (grad / n * math.log(10.0)).cpu().numpy()

    def _state(self, rows, Yt, foldid, lam, warm):
        F = self.n_folds
        grams = self._gram_blocks(rows, torch.ones(rows["n"], dtype=DT, device=self.device)) \
            if self.task_ == "regression" else None
        return dict(rows=rows, Yt=Yt, lam=lam, grams=grams, n_eval=0,
                    fmask=[torch.tensor(foldid == k, device=self.device) for k in range(F)],
                    warm=[w.clone() for w in warm], aw=[torch.zeros_like(w) for w in warm])

    @staticmethod
    def _snap(st):
        s = dict(st)
        s["warm"] = [w.clone() for w in st["warm"]]
        s["aw"] = [w.clone() for w in st["aw"]]
        s["n_eval"] = 0
        return s

    def _tune(self, st, A, rho, onesided, f0g0, maxiter, bound, desc, anchor=None):
        """L-BFGS-B on J(theta) = CV(A theta) + penalty(A theta), |theta| <= bound. A: (n_comp, n_par) or None
        (identity). f0g0: the CV value and gradient at d = 0 (shared by the arms with the same lambda). If f0g0 is
        None, this arm computes it, and n_grad, pcg_its and sec include that evaluation."""
        from scipy.optimize import minimize
        G = len(self.cinfo_)
        npar = G if A is None else A.shape[1]
        groups = self._order_groups()
        memo = {}
        hist = []
        its0 = len(self.pcg_its)
        t0 = time.perf_counter()
        if f0g0 is None:
            f0g0 = self._cv_eval(st, np.zeros(G))
        rho_s = (rho * f0g0[0] / st["rows"]["n"]) if (A is None and rho > 0) else 0.0

        def to_d(th):
            return th if A is None else A @ th

        def fg(th):
            key = np.asarray(th, dtype=np.float64).tobytes()
            if key in memo:
                return memo[key][1], memo[key][2]
            d = to_d(th)
            if not np.any(d) and f0g0 is not None:
                f, g = f0g0                                   # the shared evaluation at d = 0
            else:
                f, g = self._cv_eval(st, d)
            p, gp = hier_penalty(d, groups, rho_s, onesided, anchor) if A is None else (0.0, 0.0)
            J = f + p
            gJ = g + gp
            gt = gJ if A is None else A.T @ gJ
            memo[key] = (f, J, gt)
            hist.append((f, J))
            self._log(f"  [{desc}] eval {len(hist)}: cv {f:.6f} J {J:.6f} |g| {np.linalg.norm(gt):.2e}")
            return J, gt

        th0 = np.zeros(npar)
        fg(th0)
        res = minimize(fg, th0, jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * npar,
                       options=dict(maxiter=maxiter, maxfun=maxiter + 10))
        J0 = memo[th0.tobytes()][1]
        th = res.x if res.fun <= J0 else th0               # same fallback rule as the engine
        k = np.asarray(th, dtype=np.float64).tobytes()
        cv = memo[k][0] if k in memo else self._cv_eval(st, to_d(th))[0]
        d = to_d(th)
        return dict(d=d, theta=th, cv0=f0g0[0], cv=float(cv), J=float(min(res.fun, J0)), n_eval=len(hist),
                    n_grad=st["n_eval"], n_iter=int(res.nit), success=bool(res.success),
                    at_bound=int(np.sum(np.abs(d) > bound - 1e-6)), pcg_its=int(sum(self.pcg_its[its0:])),
                    pcg_solves=len(self.pcg_its) - its0, sec=time.perf_counter() - t0, rho=rho, rho_s=rho_s)

    def _order_groups(self):
        orders = sorted({ci["order"] for ci in self.cinfo_})
        o = np.array([ci["order"] for ci in self.cinfo_])
        return [np.where(o == k)[0] for k in orders]

    def _order_matrix(self):
        groups = self._order_groups()
        A = np.zeros((len(self.cinfo_), len(groups)))
        for j, idx in enumerate(groups):
            A[idx, j] = 1.0
        return A

    def _tied_lambda(self, lam):
        """Best tied point (one log10 lambda for every order) of the stage-1 cache; else the geometric mean."""
        import ast
        best, src = None, "geomean"
        for k, v in getattr(self, "cv_", {}).get("curve", {}).items():
            key = ast.literal_eval(k)
            if len(key) == len(lam) and len(set(key)) == 1 and (best is None or v < best[1]):
                best = (key[0], v)
        if best is not None:
            a, src = best[0], "tied_path"
        else:
            a = float(np.mean([math.log10(v) for v in lam.values()]))
        return {o: 10.0 ** a for o in lam}, src, a

    # ------------------------------------------------------------------ the hook
    def _cv_component(self, rows, Yt, foldid, lam, warm, maxiter=30, bound=4.0):
        t_all = time.perf_counter()
        lam_o = dict(lam)
        path = {}
        keys = self.arm_keys()
        orders = sorted({ci["order"] for ci in self.cinfo_})
        groups = self._order_groups()
        st0 = self._state(rows, Yt, foldid, lam_o, warm)
        f0g0 = self._cv_eval(st0, np.zeros(len(self.cinfo_)))        # shared start (the engine's first eval)
        base_snap = self._snap(st0)
        from tqdm.auto import tqdm
        for key in tqdm(keys, desc="arms", leave=False, disable=not self.verbose):
            st = self._snap(base_snap)
            lam_k, tied_src = lam_o, None
            if key == "global":
                lam_k, tied_src, tied_a = self._tied_lambda(lam_o)
                st = self._state(rows, Yt, foldid, lam_k, warm)
                # f0g0 None: the arm does its own d = 0 evaluation (other lambda), so its counts include it
                r = self._tune(st, np.ones((len(self.cinfo_), 1)), 0.0, False, None, maxiter, bound, key)
                r["tied_log10"], r["tied_src"] = tied_a, tied_src
            elif key == "order":
                r = self._tune(st, self._order_matrix(), INF, False, f0g0, maxiter, bound, key)
            elif key.startswith("h1f_"):
                anchor = path["order"]["d"].copy()           # fixed: the per-order level tuned by its own CV
                r = self._tune(st, None, float(key[4:]), True, f0g0, maxiter, bound, key, anchor=anchor)
                r["anchor"] = anchor
            else:
                rho = 0.0 if key == "indep" else float(key.split("_")[1])
                r = self._tune(st, None, rho, key.startswith("h1s"), f0g0, maxiter, bound, key)
            # full-data refit at the tuned multipliers
            t0 = time.perf_counter()
            self.cmult_.copy_(torch.tensor(10.0 ** r["d"], dtype=DT, device=self.device))
            wall = torch.ones(rows["n"], dtype=DT, device=self.device)
            r["V"] = self._fit_fixed(rows, Yt, wall, lam_k, self._init_V(Yt), self.tol_final)
            r["sec_refit"] = time.perf_counter() - t0
            r["lam"] = dict(lam_k)
            mu, gam, delta = decompose(r["d"], groups, orders)
            if "anchor" in r:                                 # h1f: delta is the deviation from the fixed anchor
                mu, gam, _ = decompose(r["anchor"], groups, orders)
                delta = r["d"] - r["anchor"]
            r["mu"], r["gamma"], r["delta"] = mu, gam, delta
            path[key] = r
            if self.progress:
                print(f"  [hier] n {rows['n']} arm {key}: cv {r['cv']:.5f} evals {r['n_grad']} pcg {r['pcg_its']} "
                      f"{r['sec']:.1f}s", flush=True)
        self.hier_path_ = path
        self.hier_names_ = [":".join(c["comp"]) for c in self.cinfo_]
        self.hier_lam_order_ = lam_o
        self.timers["hier_arms"] += time.perf_counter() - t_all
        if self.keep_rows:
            self._hier_rows, self._hier_Yt = rows, Yt
        sel = self._selected_key()
        r = path[sel]
        lam.clear()
        lam.update(r["lam"])                                # self.lam_ is this dict: the final fit uses it
        self.cmult_.copy_(torch.tensor(10.0 ** r["d"], dtype=DT, device=self.device))
        return dict(d=r["d"], cv0=r["cv0"], cv=r["cv"], n_eval=r["n_eval"], at_bound=r["at_bound"],
                    success=r["success"])

    def _selected_key(self):
        sel = self.select if self.select != "nested" else getattr(self, "_nested_pick", "indep")
        if sel not in self.arm_keys():
            raise ValueError(f"select {sel!r} is not an arm of this model ({self.arm_keys()})")
        return sel

    # ------------------------------------------------------------------ nested CV (training rows only)
    def outer_split(self, n):
        return np.random.default_rng(self.seed + 11).permutation(n) % self.outer_folds

    def outer_fit(self, X, y, tr, k, task="regression"):
        """Fit the whole procedure (all arms) on the rows tr only. Returns the fitted inner model."""
        kw = dict(self._kw)
        kw.update(select="indep", seed=self.seed + 100 * (k + 1), verbose=False, keep_rows=False)
        m = type(self)(**kw)
        m.fit(X.iloc[tr].reset_index(drop=True), np.asarray(y)[tr], task=task, foldid=None)
        return m

    def nested_cv(self, X, y, task="regression"):
        """Honest nested CV of every arm. Returns dict key -> outer CV MSE and the fold ids."""
        from tqdm.auto import tqdm
        n = len(X)
        ofold = self.outer_split(n)
        y = np.asarray(y)
        sse, info = {}, []
        for k in tqdm(range(self.outer_folds), desc="outer", leave=False, disable=not self.verbose):
            tr, ho = np.where(ofold != k)[0], np.where(ofold == k)[0]
            assert len(np.intersect1d(tr, ho)) == 0 and len(tr) + len(ho) == n
            t0 = time.perf_counter()
            m = self.outer_fit(X, y, tr, k, task)
            Xho = X.iloc[ho].reset_index(drop=True)
            for key, r in m.hier_path_.items():
                p = m.decision_function(Xho, V=r["V"])[:, 0]
                sse[key] = sse.get(key, 0.0) + float(np.sum((p - y[ho]) ** 2))
            # the engine fit resets the CUDA peak counter, so keep the peak of each inner fit here
            info.append(dict(k=k, n_tr=len(tr), n_ho=len(ho), sec=time.perf_counter() - t0,
                             peak_vram_gb=float(getattr(m, "peak_vram_gb_", 0.0)),
                             n_grad={kk: r["n_grad"] for kk, r in m.hier_path_.items()},
                             pcg_its={kk: r["pcg_its"] for kk, r in m.hier_path_.items()}))
            if self.progress:
                el = sum(i["sec"] for i in info)
                print(f"  [outer] fold {k + 1}/{self.outer_folds}: {info[-1]['sec']:.0f}s, "
                      f"eta {el / (k + 1) * (self.outer_folds - k - 1):.0f}s", flush=True)
            del m
            import gc
            gc.collect()                                     # free the CUDA-graph pools of the inner model now
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {kk: v / n for kk, v in sse.items()}, ofold, info

    def pick_rho(self, ncv, family="hier"):
        """The arm of the family with the lowest nested CV. hier: indep, hier_*, order (rho = 0 .. inf).
        h1s / h1f: indep and h1s_* / h1f_* (rho = 0 and that one-sided grid)."""
        if family == "hier":
            cand = [k for k in ncv if k in ("indep", "order") or k.startswith("hier_")]
        else:                                               # h1s / h1f: indep and that one-sided grid
            cand = [k for k in ncv if k == "indep" or k.startswith(family + "_")]
        return min(cand, key=lambda k: ncv[k])

    def fit(self, X, y, task="regression", foldid=None):
        if self.select == "nested":
            if task != "regression":
                raise NotImplementedError("the nested score is squared error (regression only)")
            t0 = time.perf_counter()
            X = X.reset_index(drop=True)
            ncv, ofold, info = self.nested_cv(X, y, task)
            self._nested_pick = self.pick_rho(ncv)
            self.nested_ = dict(cv=ncv, pick=self._nested_pick, folds=ofold, info=info,
                                pick_h1s=self.pick_rho(ncv, "h1s") if self.onesided_grid else None,
                                pick_h1f=self.pick_rho(ncv, "h1f") if self.fixed_grid else None,
                                sec=time.perf_counter() - t0)
        super().fit(X, y, task=task, foldid=foldid)
        if self.select == "nested":
            self.timers["nested"] = self.nested_["sec"]
        return self

    def hier_summary(self):
        """JSON-ready view of the path (no tensors)."""
        out = {}
        for k, r in (self.hier_path_ or {}).items():
            out[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in r.items()
                      if kk not in ("V", "theta", "d", "delta")}
            out[k]["d"] = {nm: round(float(v), 3) for nm, v in zip(self.hier_names_, r["d"])}
            out[k]["lam"] = {str(o): round(math.log10(v), 3) for o, v in r["lam"].items()}
        return out


def _remember_kw(cls):
    """Store the constructor keywords (for the inner models of the nested CV)."""
    init = cls.__init__

    def __init__(self, *args, **kw):
        if args:
            raise TypeError(f"{cls.__name__} takes keyword arguments only")
        self._kw = dict(kw)
        init(self, **kw)
    cls.__init__ = __init__
    return cls


@_remember_kw
class HierFastBSplineGA2M(HierLambdaMixin, FastBSplineGA2M):
    """FastBSplineGA2M with the hierarchical multiplier arms."""


@_remember_kw
class HierFastPrimalGA2M(HierLambdaMixin, FastPrimalGA2M):
    """FastPrimalGA2M (HAR) with the hierarchical multiplier arms."""
