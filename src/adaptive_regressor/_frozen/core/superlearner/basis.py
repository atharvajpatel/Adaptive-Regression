"""Term keys and term evaluation for HAL rules.

A HAL term is a product of one-variable splines:
    prod_j  h_s(x_j - t_j)
    h_0(u) = 1{u >= 0}           (smoothness 0: an indicator)
    h_s(u) = max(u, 0) ** s      (smoothness s >= 1)
The thresholds t_j are in the ORIGINAL units of the variables.

Variable names:
- "col"          a numeric column. Missing values get the training median.
- "col=val"      a one-hot indicator, 1 when col == val.
- "isna(col)"    a missing-value indicator.

This module is the default evaluator. If an estimator has `term_matrix(X, rules_df)`,
the Super Learner uses that method instead, so the two codes cannot disagree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INTERCEPT = "(intercept)"


def canon_key(variables, thresholds, smoothness):
    """Return a hashable key. Sort the (variable, threshold) pairs by variable name."""
    if isinstance(variables, str):
        variables = (variables,)
    if np.isscalar(thresholds):
        thresholds = (thresholds,)
    pairs = sorted(zip(variables, [float(t) for t in thresholds]))
    v = tuple(p[0] for p in pairs)
    # Round to 12 significant digits. Then knots from different fits that are equal compare equal.
    t = tuple(float(f"{p[1]:.12g}") for p in pairs)
    return (v, t, int(smoothness))


def term_label(key) -> str:
    """Write the term in plain words, for example 'x1 >= 0.3 AND x2 >= 1'."""
    v, t, s = key
    parts = []
    for name, thr in zip(v, t):
        if s == 0:
            parts.append(f"{name} >= {thr:.6g}")
        elif s == 1:
            parts.append(f"max({name} - {thr:.6g}, 0)")
        else:
            parts.append(f"max({name} - {thr:.6g}, 0)^{s}")
    return (" AND " if s == 0 else " * ").join(parts)


def fill_values(X: pd.DataFrame) -> dict:
    """Compute the median of each numeric column. Use only training data here."""
    out = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            med = X[c].median()
            out[c] = 0.0 if pd.isna(med) else float(med)
    return out


def variable_values(X: pd.DataFrame, name: str, fill: dict) -> np.ndarray:
    """Return the values of one basis variable as float."""
    if name.startswith("isna(") and name.endswith(")"):
        return X[name[5:-1]].isna().to_numpy(dtype=float)
    if name in X.columns:
        col = X[name]
        if pd.api.types.is_bool_dtype(col):
            return col.to_numpy(dtype=float)
        v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
        return np.where(np.isnan(v), fill.get(name, 0.0), v)
    if "=" in name:
        col, val = name.split("=", 1)
        if col in X.columns:
            return (X[col].astype(str) == val).to_numpy(dtype=float)
    raise KeyError(f"unknown basis variable {name!r}")


def eval_key(X: pd.DataFrame, key, fill: dict, cache: dict | None = None) -> np.ndarray:
    """Evaluate one term on X."""
    v, t, s = key
    out = np.ones(len(X))
    for name, thr in zip(v, t):
        if cache is not None and name in cache:
            x = cache[name]
        else:
            x = variable_values(X, name, fill)
            if cache is not None:
                cache[name] = x
        u = x - thr
        out *= (u >= 0).astype(float) if s == 0 else np.maximum(u, 0.0) ** s
    return out


def term_matrix(X: pd.DataFrame, keys, fill: dict) -> np.ndarray:
    """Evaluate many terms on X. Return an (n, len(keys)) matrix."""
    cache: dict = {}
    B = np.empty((len(X), len(keys)))
    for j, k in enumerate(keys):
        B[:, j] = eval_key(X, k, fill, cache)
    return B


def keys_from_rules(df: pd.DataFrame) -> list:
    """Read the canonical keys from a rules DataFrame. Skip the intercept row."""
    keys = []
    for _, r in df.iterrows():
        if r["term"] == INTERCEPT:
            continue
        keys.append(canon_key(r["variables"], r["thresholds"], r["smoothness"]))
    return keys
