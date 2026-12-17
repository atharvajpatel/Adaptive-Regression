"""Exact twin of harfinal.members.DMember.predict for E1 (LinearV12NoPatch fold models).

Frozen path, per fold model: X.copy(); for each numeric column: X[c] = clip(X[c].to_numpy(float), lo, hi) (pandas
column set, slow when there are many columns); then _design: a = X[c].to_numpy(float); a = where(isnan(a), med, a);
(a - mean) / sd; categorical: (X[c].astype(str).to_numpy() == level).astype(float); Z = column_stack(cols);
e = Z @ W.T + b. predict = sum over models of e / n_models, in model order.
Twin: read each numeric column once (same to_numpy(float) call), then the same element-wise operations on a matrix
(broadcast over columns: the same IEEE operation on each element), the same Z (C order, float64), the same matmul."""
import numpy as np


class FastDLin:
    def __init__(self, dm):
        assert dm.name == "E1" and dm.arm_ is None
        self.dm = dm
        self.models = [dm.full_model_] if dm.full_model_ is not None else list(dm.fold_models_)
        m0 = self.models[0]
        self.cols = list(m0.spec_.keys())
        for m in self.models:
            assert list(m.spec_.keys()) == self.cols
        self.num = [c for c in self.cols if m0.spec_[c][0] == "num"]
        for m in self.models:
            assert [c for c in self.cols if m.spec_[c][0] == "num"] == self.num
        self.plan = []
        for m in self.models:
            clip = bool(getattr(m, "clip", False))
            lo = np.array([m.range_[c][0] for c in self.num], float) if clip else None
            hi = np.array([m.range_[c][1] for c in self.num], float) if clip else None
            med = np.array([m.spec_[c][1] for c in self.num], float)
            mu = np.array([m.spec_[c][2] for c in self.num], float)
            sd = np.array([m.spec_[c][3] for c in self.num], float)
            W, b = m._coef()
            # column order of Z: spec order; numeric -> 1 column, categorical -> one column per level (per model)
            layout, j = [], 0
            for c in self.cols:
                sp = m.spec_[c]
                if sp[0] == "num":
                    layout.append(("num", self.num.index(c), j))
                    j += 1
                else:
                    layout.append(("cat", c, j))
                    j += len(sp[1])
            self.plan.append((clip, lo, hi, med, mu, sd, W, b, layout, j))
        self.cat_cols = [c for c in self.cols if m0.spec_[c][0] != "num"]

    def predict(self, X):
        X = X.reset_index(drop=True)
        n = len(X)
        R = np.column_stack([X[c].to_numpy(float) for c in self.num]) if self.num else np.empty((n, 0))
        cats = {c: X[c].astype(str).to_numpy() for c in self.cat_cols}
        nm = len(self.models)
        acc = None
        for (clip, lo, hi, med, mu, sd, W, b, layout, p), m in zip(self.plan, self.models):
            A = np.clip(R, lo, hi) if clip else R
            A = np.where(np.isnan(A), med, A)                 # a new C-order array
            np.subtract(A, mu, out=A)                         # in place: the same element-wise result
            np.divide(A, sd, out=A)
            if not self.cat_cols:
                Z = A                                         # all numeric: Z columns = A columns, same order
            else:
                Z = np.empty((n, p))
            for kind, key, j in (layout if self.cat_cols else ()):
                if kind == "num":
                    Z[:, j] = A[:, key]
                else:
                    v = cats[key]
                    for q, lv in enumerate(m.spec_[key][1]):
                        Z[:, j + q] = (v == lv).astype(float)
            e = Z @ W.T + b
            e = e[:, 0] if e.shape[1] == 1 else e
            s = np.asarray(e, float)
            if self.dm.full_model_ is not None:
                return s
            s = s / nm
            acc = s if acc is None else acc + s
        return acc
