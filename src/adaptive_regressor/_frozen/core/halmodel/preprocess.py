"""Preprocessing for HAL. Every statistic comes from the training rows given to fit().

Steps:
  - Categorical columns (object, category, bool dtype, or named in cat_cols):
      cardinality <= max_onehot: one indicator column per training level ("color = red").
        A level that is not in the training data gives all zeros.
      cardinality  > max_onehot: target encoding. The training rows get out-of-fold means
        (fit_transform); new rows get the full-training means. Smoothing pulls rare levels
        to the global mean. Option high_card="frequency" uses the training level share.
  - Numeric columns: if a training value is missing, add the column "<name> is missing" and fill
    with the training median. A missing value in new data with no indicator gets the median.
  - Constant columns (in the training data) are dropped.
  - Scaling for splines: u = clip((x - lo) / sc, 0, 1) with the training min and range.
The output Z is in ORIGINAL units (one-hot 0/1, filled numbers). scale() gives the [0,1] copy.
"""
import numpy as np
import pandas as pd


class Feature:
    """One output column: its name, the original variable, and its kind."""

    def __init__(self, name, var, kind, level=None):
        self.name, self.var, self.kind, self.level = name, var, kind, level


class Preprocessor:
    def __init__(self, cat_cols=None, max_onehot=20, high_card="target", te_folds=5, te_smooth=10.0, seed=0,
                 numeric_levels=True):
        self.cat_cols = cat_cols
        self.numeric_levels = numeric_levels
        self.max_onehot = max_onehot
        self.high_card = high_card
        self.te_folds = te_folds
        self.te_smooth = te_smooth
        self.seed = seed

    @staticmethod
    def _frame(X):
        if isinstance(X, pd.DataFrame):
            return X
        X = np.asarray(X)
        return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])

    def _is_cat(self, X, c):
        if self.cat_cols is not None and c in self.cat_cols:
            return True
        dt = X[c].dtype
        cat = (isinstance(dt, pd.CategoricalDtype) or dt == object or pd.api.types.is_bool_dtype(dt)
               or pd.api.types.is_string_dtype(dt))
        if cat and not pd.api.types.is_bool_dtype(dt) and self.numeric_levels:
            # Levels that all read as numbers (for example '0.0', '15.4') are a numeric column.
            # This uses only the values, not the labels.
            v = X[c].dropna().astype(str)
            if len(v) and pd.to_numeric(v, errors="coerce").notna().all() and v.nunique() > 2:
                return False
        return cat

    def _te_map(self, s, y):
        g = pd.DataFrame({"s": s.astype(str).values, "y": y}).groupby("s")["y"].agg(["sum", "count"])
        mu = float(np.mean(y))
        return ((g["sum"] + self.te_smooth * mu) / (g["count"] + self.te_smooth)).to_dict(), mu

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        """Fit on the training rows. Return Z for the same rows (out-of-fold target encodings)."""
        X = self._frame(X)
        y = np.asarray(y, dtype=np.float64)
        self.columns_in_ = list(X.columns)
        self.specs_ = []
        self.features_ = []
        train_te = {}
        for c in X.columns:
            if self._is_cat(X, c):
                s = X[c].astype(object).where(X[c].notna(), "<missing>").astype(str)
                levels = sorted(s.unique().tolist())
                if len(levels) <= self.max_onehot:
                    self.specs_.append(("onehot", c, levels))
                    for lv in levels:
                        self.features_.append(Feature(f"{c} = {lv}", c, "onehot", lv))
                else:
                    if self.high_card == "frequency":
                        mp = (s.value_counts() / len(s)).to_dict()
                        self.specs_.append(("freq", c, mp))
                        self.features_.append(Feature(f"{c} (level share)", c, "freq"))
                    else:
                        mp, mu = self._te_map(s, y)
                        self.specs_.append(("target", c, (mp, mu)))
                        self.features_.append(Feature(f"{c} (target mean)", c, "target"))
                        oof = np.empty(len(s))
                        fold = np.random.default_rng(self.seed).permutation(len(s)) % self.te_folds
                        for f in range(self.te_folds):
                            tr, te = fold != f, fold == f
                            m2, mu2 = self._te_map(s[tr], y[tr])
                            oof[te] = s[te].map(m2).fillna(mu2).values.astype(float)
                        train_te[c] = oof
            else:
                v = pd.to_numeric(X[c].astype(object), errors="coerce").astype(float).values
                miss = np.isnan(v)
                med = float(np.nanmedian(v)) if (~miss).any() else 0.0
                self.specs_.append(("num", c, (med, bool(miss.any()))))
                self.features_.append(Feature(str(c), c, "num"))
                if miss.any():
                    self.features_.append(Feature(f"{c} is missing", c, "missing"))
        Z = self._transform(X, train_te)
        lo = Z.min(0)
        hi = Z.max(0)
        keep = hi > lo
        self.keep_ = np.flatnonzero(keep)
        self.features_ = [self.features_[j] for j in self.keep_]
        Z = Z[:, self.keep_]
        self.lo_ = lo[self.keep_]
        self.sc_ = (hi - lo)[self.keep_]
        self.hi_ = hi[self.keep_]
        self.names_ = [f.name for f in self.features_]
        self.vars_ = [f.var for f in self.features_]
        return Z

    def _transform(self, X, train_te=None):
        cols = []
        for kind, c, info in self.specs_:
            if kind == "onehot":
                s = X[c].astype(object).where(X[c].notna(), "<missing>").astype(str).values
                for lv in info:
                    cols.append((s == lv).astype(float))
            elif kind in ("target", "freq"):
                if train_te is not None and c in train_te:
                    cols.append(train_te[c])
                else:
                    s = X[c].astype(object).where(X[c].notna(), "<missing>").astype(str)
                    if kind == "target":
                        mp, mu = info
                        cols.append(s.map(mp).fillna(mu).values.astype(float))
                    else:
                        cols.append(s.map(info).fillna(0.0).values.astype(float))
            else:
                med, has_ind = info
                v = pd.to_numeric(X[c].astype(object), errors="coerce").astype(float).values
                miss = np.isnan(v)
                cols.append(np.where(miss, med, v))
                if has_ind:
                    cols.append(miss.astype(float))
        return np.column_stack(cols) if cols else np.zeros((len(X), 0))

    def transform(self, X):
        """Z for new rows, in original units (no clipping)."""
        X = self._frame(X)
        missing = [c for c in self.columns_in_ if c not in X.columns]
        if missing:
            raise ValueError(f"columns missing at transform: {missing}")
        return self._transform(X)[:, self.keep_]

    def scale(self, Z):
        """[0, 1] copy for the spline bases. Values outside the training range are clipped."""
        return np.clip((Z - self.lo_) / self.sc_, 0.0, 1.0)

    def clip(self, Z):
        """Z clipped to the training range (the values the spline bases see, in original units)."""
        return np.clip(Z, self.lo_, self.hi_)
