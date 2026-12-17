r"""Exact explanations of a fitted Adaptive Regression (AR) model: stack-level parts, feature terms and feature response functions.

Use::

    from adaptive_regressor import explain
    ex = explain.load(work_dir)                        # a finished work dir (fit output)
    parts = ex.explain(X)                              # stack-level parts (views 1 and 2)
    terms = ex.explain_subset(X, ("carat", "clarity"), kind="purified")   # one named subset, view 2 ("raw": view 1)
    agg = ex.explain_feature(X, "carat")               # C_a and R_a (view 3: overlapping, do NOT add over features)
    curve = ex.feature_function("carat", x)            # g_a(t; x_-a) of the deployed prediction (view 4)
    out = ex.export_feature("carat", x)                # one feature's risk-score function as a JSON-ready dict

Model. score s(x) = b0 + sum_j w_j m_j(x). Prediction yhat(x) = clip(s(x), y_min, y_max). The explanation reports
the clip part Delta_clip(x) = yhat(x) - s(x) separately. The members m_j are the stack members with a non-zero weight.

AR is exactly decomposable into feature and feature-subset terms. Members with regions (E8 / E9 box, E10 / E11) are
piecewise functions: each region has its own exact decomposition, and the prediction switches between regions at
fixed cut points. Such a piecewise (region) member is 1[x in region r] times the terms of the local function f_r.

Members (every member type that AR_StandardR and AR_Fast can fit): E1 (main effects), the kernel members
E4 / E5 / E6 / E7 and their landmark ladder rungs (subset terms), the piecewise (region) members E8 / E9 box and
E10 / E11 (per region, as the kernel members), E2 (additive cubic splines, the mean of 5 outer-fold models; main
effects), E3 (hinge splines, main effects and all pairs; the full-data refit) and the rule member E12 (rule subsets).

Four views. Keep them apart. Do not mix the numbers of two views.

1. Raw subset terms F^raw_S. Anchor t = 0 (the kernel expansion prod(1 + t) - 1 = sum_S prod_{j in S} t_j; the rule
   member uses its production F_S). The sum over all S is the member value.
2. Purified subset terms F_S. Anchor mu = product of the training marginals of the original features (one-hot
   levels of one feature stay together; the same mu for all members and regions). Each F_S has mean 0 under mu_o for
   each o in S. Each S is counted once. This is the reconstruction view: intercept + all F_S = score.
3. Feature aggregates C_a = sum_{S contains a} F_S (purified) and R_a = sum_{S contains a} F^raw_S (raw). They
   OVERLAP: an interaction {a, b} is in C_a and in C_b. Do NOT add C_a or R_a over features. Identity (no gate changes
   with a): s(x) - C_a(x) = E_{x'_a ~ mu_a} s(x'_a, x_-a).
4. Conditional response g_a(t; x_-a) and delta. The deployed prediction along a with x_-a fixed. It includes the
   router and box switches, the stack weights and the clip. It is a model-predicted change, not a causal effect.

Piecewise (region) members: views 1 to 3 give the terms of the region that is active at x. The region can change
with a. That change shows only in view 4 and in the breakpoints.

E2 and E3: view 1 is the member's own component export (E2: the fold mean of the engine's purified
components; E3: the engine's components of the refit). View 2 re-purifies the same function under mu.

Hardware. The explanation runs on CPU (torch CPU tensors). It does not need CUDA: at load, the CUDA storages of the
member files are mapped to CPU. The verified runs hid CUDA (CUDA_VISIBLE_DEVICES=-1). The fit needs CUDA for the
kernel members, and load_predictor needs CUDA to predict. ``Explainer.evaluate`` recomputes the deployed prediction
from the stored coefficients for the explanation only. It is not a supported predictor; use
``adaptive_regressor.load_predictor`` for predictions. The load reads data.pkl (the training rows, a pandas
pickle) for mu: use a pandas version that reads the pickle of the fit (the same major version as the fit).

Verification (research code, same arithmetic; REPORT of the interpretability export): view 4 equals the frozen GPU
predictor on about 82 000 grid points (diamonds 9/9, QSAR_fish 6/6, superconductivity 81/81, QSAR-TID-11
1024/1024 features): max relative error 2.3e-8, max absolute error 2.5e-6 on diamonds (prediction sd about 2 300).
Grids include both sides of knots, rule thresholds, router and box switches and clip crossings.

Not supported (the load raises NotImplementedError): a training-mean model (nothing to explain), and structures
that AR_StandardR and AR_Fast do not fit: E15 rule ensembles, soft E8 / E9 zones, binary tasks.
"""

from __future__ import annotations

import os

import numpy as np

from . import _core, _feature

VIEWS = {
    "raw": "view 1: raw subset terms F^raw_S, anchor t = 0; sum over all S = member value",
    "purified": "view 2: purified subset terms F_S under mu (product of training marginals); reconstruction view",
    "aggregate": "view 3: C_a / R_a = all terms that contain feature a; OVERLAPPING, never add them over features",
    "response": "view 4: g_a(t; x_-a) of the deployed prediction incl. routers, boxes, stack weights and clip",
}
AGGREGATE_NOTE = (
    "C_a and R_a overlap: an interaction {a, b} is in C_a and in C_b. Do not add them over features. "
    "Use explain() (view 2) for a decomposition that sums to the score."
)


def load(work_dir: str, pairs: bool = True) -> Explainer:
    """Load a finished work dir for explanation. Return an ``Explainer``.

    The load reads the work dir only (final.json, schema.json, data.pkl, the member files, rules.pkl). It does not
    change any file. It runs on CPU. ``pairs``: compute all pairwise purified terms in ``explain`` (when the
    feature count is small enough).
    """
    return Explainer(_core.ARExplainer(str(work_dir), dev="cpu", pairs=pairs))


class Explainer:
    """Exact explanation of one fitted AR model. Make it with ``adaptive_regressor.explain.load``.

    X: a raw feature frame, as for ``predict``. x: a raw frame with one row. a: the name of one original feature.
    """

    def __init__(self, core: _core.ARExplainer):
        self.core = core
        self.features = _feature.FeatureAPI(core)

    # ------------------------------------------------------------------ model facts
    @property
    def feature_names(self) -> list[str]:
        """The original features (columns of the training frame)."""
        return list(self.core.var_names)

    @property
    def y_range(self) -> tuple[float, float]:
        """The clip range (y_min, y_max) of the prediction."""
        return self.features.lo, self.features.hi

    @property
    def stack_weights(self) -> dict[str, float]:
        """The non-zero stack weights w_j, by member key."""
        return {f"{k}:{a}": float(w) for (k, a), w in zip(self.core.names, self.core.w) if w != 0.0}

    # ------------------------------------------------------------------ stack level (views 1 and 2)
    def evaluate(self, X):
        """Score, clip and prediction from the stored coefficients, with the member values and active regions."""
        return self.features.evaluate(X)

    def explain(self, X, all_subsets=None, subsets=()):
        """Stack-level exact decomposition of the rows of X (purified terms, view 2).

        Returns a dict: pred, score, delta_clip, b0, member_values, parts, recon, var_names, timing. Each part is one
        (member, gate) with the stack weight and the gate mask applied: intercept, mains (n, V), pairs {(a, b): (n,)},
        rest (all higher-order terms), named subsets, and all 2^D subsets when D <= 12.
        recon = b0 + sum over parts (intercept + mains + pairs + rest) + delta_clip. recon equals pred up to rounding.
        """
        return self.core.explain(X, all_subsets=all_subsets, subsets=subsets)

    def global_terms(self, result, max_order=2):
        """Split an ``explain`` result into global terms (members fit on all rows) and regional terms (piecewise members)."""
        return self.core.global_terms(result, max_order=max_order)

    @staticmethod
    def part_sum(part):
        """Sum of one part of an ``explain`` result (intercept + mains + pairs + rest)."""
        return _core.ARExplainer.part_sum(part)

    def explain_subset(self, X, S, kind="purified"):
        """One named subset S (tuple of feature names), per member and region.

        kind "purified" = view 2 (F_S under mu). kind "raw" = view 1 (F^raw_S, anchor t = 0).
        """
        if kind not in ("purified", "raw"):
            raise ValueError(f"kind must be 'purified' or 'raw', not {kind!r}")
        return self.features.explain_subset(X, S, kind=kind)

    # ------------------------------------------------------------------ feature level (view 3)
    def explain_feature(self, X, a, with_rules=True):
        """All terms that contain feature a: C_a (purified) and R_a (raw), per member and region (view 3).

        The result has ``additive = False``. C_a and R_a overlap between features: do not add them over features.
        """
        out = self.features.explain_feature(X, a, with_rules=with_rules)
        out["additive"] = False
        out["view"] = VIEWS["aggregate"]
        out["note"] = AGGREGATE_NOTE
        return out

    def rules_containing(self, a, max_list=None):
        """The rules of the rule member that contain feature a (conditions in transformed units)."""
        return self.features.rules_containing(a, max_list=max_list)

    def feature_complexity(self, a, x=None):
        """Counts of the explicit and implicit terms that contain feature a, per member and region."""
        return self.features.feature_complexity(a, x)

    # ------------------------------------------------------------------ conditional response (view 4)
    def feature_breakpoints(self, a, x, grid=None, with_clip=True):
        """Knots, rule thresholds, router and box switches and clip crossings along feature a, in raw units."""
        return self.features.feature_breakpoints(a, x, grid=grid, with_clip=with_clip)

    def feature_grid(self, a, x, mode="full", n_uniform=None):
        """A grid for feature a: uniform points, training quantiles, x_a, and both sides of every breakpoint.

        mode "full": all knot and rule-threshold pairs. mode "coarse": 20 of them. Router and box switches: always.
        Categorical feature: all training levels plus one unseen level.
        """
        bp = self.feature_breakpoints(a, x, with_clip=False)
        n_uni = n_uniform or (101 if mode == "full" else 11)
        return _feature.make_grid(self.features, a, x, bp, mode, n_uni)[0]

    def feature_function(self, a, x, grid=None):
        """g_a(t; x_-a): the deployed prediction for t in grid with x_-a fixed (view 4).

        Returns pred, score, delta_clip, member_values, regions, clipped, grid. grid None: ``feature_grid(a, x)``.
        """
        if grid is None:
            grid = self.feature_grid(a, x)
        return self.features.feature_function(a, x, grid)

    def delta(self, a, g1, g0, x):
        """yhat(a = g1, x_-a) - yhat(a = g0, x_-a), split by member. A model-predicted change, not a causal effect."""
        return self.features.delta(a, g1, g0, x)

    # ------------------------------------------------------------------ export
    def export_feature(self, a, x, mode="full", partners=True):
        """One feature's risk-score function at one observation, as a JSON-ready dict.

        Contents: the prediction at x; the conditional response g_a(t; x_-a) on a grid with both sides of every
        breakpoint (view 4); the breakpoints; the terms that contain a at x (C_a, R_a per member and region; view 3,
        overlapping); the rules that contain a with their conditions in original units; term counts.
        partners: search the rule thresholds of all numeric features first, so that the rule conditions of the
        partner features are also in original units.
        """
        FA, ex = self.features, self.core
        x = x.iloc[[0]].reset_index(drop=True) if len(x) != 1 else x.reset_index(drop=True)
        feats = [c for c in FA.V if FA.is_num(c)] if partners else ([a] if FA.is_num(a) else [])
        FA.precompute_breaks(x, feats, max_per=None if mode == "full" else 10)
        bp = FA.feature_breakpoints(a, x, with_clip=False)
        grid, n_all, n_used = _feature.make_grid(FA, a, x, bp, mode, 101 if mode == "full" else 11)
        ev = FA.feature_function(a, x, grid)
        if FA.is_num(a):
            bp["clip"] = FA._clip_breaks(a, x, grid)
        ev0 = FA.evaluate(x)
        ef = FA.explain_feature(x, a, with_rules=False)
        parts = []
        rules = []
        for (key, gname), d in ef["by_part"].items():
            if d["mask"].size and not d["mask"][0]:
                continue
            p = {
                "member": key,
                "gate": gname,
                "weight": float(d["weight"]),
                "C_a": float(d["purified"][0]),
                "R_a": float(d["raw"][0]),
            }
            if d["extra"] is not None:
                rt = ex.members[key]["term"]
                ids = np.asarray(d["extra"]["rule_ids"], int)
                txt = _feature.rule_conditions_raw(FA, rt, ids, x)
                fires = np.prod(rt.Gall(rt.u(FA.clean(x)))[0][ids], 1) if len(ids) else []
                for i, tx, fi in zip(ids, txt, fires):
                    rules.append(
                        {
                            "rule": int(i),
                            "coef": float(rt.sm.coef[i]),
                            "weighted_coef": float(d["weight"] * rt.sm.coef[i]),
                            "order": int(rt.q[i]),
                            "vars": [rt.var_names[v] for v in rt.rule_vars[i]],
                            "fires_at_x": bool(fi),
                            "condition": tx,
                        }
                    )
                p["n_rules"] = len(ids)
            parts.append(p)
        num = FA.is_num(a)
        return {
            "feature": a,
            "x": {c: (float(v) if FA.is_num(c) else str(v)) for c, v in x.iloc[0].items()},
            "pred": float(ev0["pred"][0]),
            "score": float(ev0["score"][0]),
            "b0": float(ev0["b0"]),
            "y_range": list(self.y_range),
            "stack_weights": self.stack_weights,
            "members": {k: float(v[0]) for k, v in ev0["member_values"].items()},
            "regions": {k: str(v[0]) for k, v in ev0["regions"].items()},
            "response": {
                "view": VIEWS["response"],
                "grid": [float(t) if num else str(t) for t in ev["grid"]],
                "pred": ev["pred"].tolist(),
                "score": ev["score"].tolist(),
                "members": {k: v.tolist() for k, v in ev["member_values"].items()},
                "regions": {k: [str(z) for z in v] for k, v in ev["regions"].items()},
                "clipped": int(np.sum(ev["clipped"])),
                "n_breakpoint_pairs_all": n_all,
                "n_breakpoint_pairs_in_grid": n_used,
            },
            "breakpoints": {
                "knots": sorted({round(b["raw"], 12) for b in bp["knots"]}),
                "rule": sorted({round(b["raw"], 12) for b in bp["rule_thresholds"]}),
                "routing": bp["routing"],
                "clip": bp["clip"],
                "levels": bp.get("levels"),
            },
            "terms": {
                "view": VIEWS["aggregate"],
                "additive": False,
                "note": AGGREGATE_NOTE,
                "total_C_a": float(ef["purified"][0]),
                "total_R_a": float(ef["raw"][0]),
                "parts": parts,
            },
            "rules": rules,
            "complexity": FA.feature_complexity(a, x),
        }

    def save_feature(self, a, x, folder, mode="full", partners=True):
        """Write ``export_feature`` to <folder>/<a>.json and the response grid to <folder>/<a>_grid.csv. Return paths."""
        import json

        import pandas as pd

        out = self.export_feature(a, x, mode=mode, partners=partners)
        os.makedirs(folder, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(a))
        pj = os.path.join(folder, f"{safe}.json")
        pc = os.path.join(folder, f"{safe}_grid.csv")
        with open(pj, "w") as f:
            json.dump(out, f, indent=1, default=float)
        r = out["response"]
        df = pd.DataFrame({a: r["grid"], "pred": r["pred"], "score": r["score"]})
        for k, v in r["members"].items():
            df[f"member {k}"] = v
        for k, v in r["regions"].items():
            df[f"region {k}"] = v
        df.to_csv(pc, index=False)
        return pj, pc


__all__ = ["AGGREGATE_NOTE", "VIEWS", "Explainer", "load"]
