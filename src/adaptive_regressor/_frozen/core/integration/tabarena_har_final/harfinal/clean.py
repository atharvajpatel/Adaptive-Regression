"""Label-free column cleaning and label coding for the HAR Final system.

Rules (TabArena system contract):
- Every function here reads only the frame it gets. It uses dtypes, never a dataset name, a task id,
  a meta.json file or a dataset document.
- clean_columns is a fixed function of each column. It has no fitted state, so a training row and a test
  row with the same values get the same output, alone or in any batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clean_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Copy of runs/r11_lite_bench.clean_columns (v16 data path), without the attrs cache.

    A non-numeric column becomes a category of strings. A missing value becomes its own level "__nan__".
    Numeric and bool columns stay as they are. The engine finds categorical columns from these dtypes.
    """
    X = X.copy()
    X.columns = [str(c) for c in X.columns]
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_bool_dtype(s) or (
            pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
        ):
            continue
        v = s.astype(object)
        v = v.where(v.notna(), "__nan__").map(str)
        X[c] = pd.Categorical(v)
    return X.reset_index(drop=True)


def d_clean(X: pd.DataFrame) -> int:
    """Number of columns with more than one value (the v16 E2 size rule counts these)."""
    return int(sum(X[c].nunique(dropna=False) > 1 for c in X.columns))


def d_encoded(X: pd.DataFrame, max_onehot: int = 20) -> int:
    """Encoded width estimate for the cost rule: one column per numeric feature, levels for small categories."""
    d = 0
    for c in X.columns:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s):
            k = int(s.nunique(dropna=False))
            d += k if k <= max_onehot else 1
        else:
            d += 1
    return max(1, d)


class LabelCoder:
    """Training labels -> engine codes. Binary: 0 / 1 with positive class = classes_[1] (sorted labels).
    Multiclass: 0..K-1 in sorted label order. Regression: float."""

    def fit(self, y: pd.Series, problem_type: str) -> "LabelCoder":
        self.problem_type = problem_type
        if problem_type == "regression":
            self.classes_ = None
            return self
        vals = pd.Series(y).dropna().unique()
        try:
            self.classes_ = list(np.sort(np.asarray(vals)))
        except TypeError:                                   # mixed types: sort by the string form
            self.classes_ = sorted(vals, key=str)
        if problem_type == "binary" and len(self.classes_) != 2:
            raise ValueError(f"binary task with {len(self.classes_)} classes")
        return self

    def transform(self, y: pd.Series) -> np.ndarray:
        if self.problem_type == "regression":
            return np.asarray(y, dtype=float)
        idx = {c: i for i, c in enumerate(self.classes_)}
        codes = np.array([idx[v] for v in pd.Series(y).tolist()], dtype=int)
        return codes.astype(float) if self.problem_type == "binary" else codes
