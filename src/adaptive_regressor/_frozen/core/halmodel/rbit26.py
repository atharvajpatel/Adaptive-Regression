r"""Round 26 P0: label-free eligibility rule R_BIT (PROVISIONAL).

Port of runs/r26O3_elig.profile (round 26 stream O3, report/round26_O3_binary.md section 6). The constants and the
four conditions are the same. The rule reads the training X only. It reads no label and no column name.

R_BIT on the non-constant training columns:
  1. n2 = numeric-dtype columns with exactly two distinct values; n2 >= 64.
  2. n2 / non-constant columns >= 0.90.
  3. median minority share over the two-valued columns <= 0.20.
  4. c_i = number of two-valued columns at their minority value on row i. sd(c) / mean(c) >= 0.10 and c has >= 10
     distinct values.

Action when R_BIT fires: the runner fits E4 and E7 WITHOUT the linear block (linear=False; this is tau 0 in
runs/r23LP_tau.py). No other action changes. No action is added.

PROVISIONAL: R_BIT fires on 1 of the 13 TabArena regression tasks (QSAR-TID-11). The O3 gain (-14.98 %, 9 / 9 grouped
dev splits) is within one task. External validation on sparse-binary regression data is necessary before any claim of
generality (runs/logs/r10/DECISIONS_user.md, "Round 26 post-campaign decisions").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N2_MIN, SHARE_MIN, MINOR_MAX, CV_MIN, NVAL_MIN = 64, 0.90, 0.20, 0.10, 10
PROVISIONAL = True
RBIT_MEMBERS = ("E4", "E7")          # the members that lose the linear block when R_BIT fires


def profile(X) -> dict:
    """R_BIT profile of a training X (DataFrame or array). Same arithmetic as runs/r26O3_elig.profile."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
    nc = [c for c in X.columns if X[c].nunique(dropna=False) > 1]
    two = [c for c in nc if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique(dropna=False) == 2]
    out = dict(d=int(X.shape[1]), d_nonconst=len(nc), n2=len(two), share2=len(two) / max(len(nc), 1))
    if two:
        M = np.zeros((len(X), len(two)), bool)
        minor = []
        for k, c in enumerate(two):
            v = X[c].to_numpy()
            vals, cnt = np.unique(v, return_counts=True)
            mv = vals[np.argmin(cnt)] if cnt[0] != cnt[1] else vals.min()   # tie: smaller value (swap-invariant share)
            minor.append(cnt.min() / cnt.sum())
            M[:, k] = v == mv
        c = M.sum(1)
        out.update(minor_median=float(np.median(minor)), row_mean=float(c.mean()),
                   row_cv=float(c.std() / c.mean()) if c.mean() > 0 else 0.0, row_nval=int(len(np.unique(c))))
    else:
        out.update(minor_median=None, row_mean=0.0, row_cv=0.0, row_nval=0)
    r = dict(c1=out["n2"] >= N2_MIN, c2=out["share2"] >= SHARE_MIN,
             c3=out["minor_median"] is not None and out["minor_median"] <= MINOR_MAX,
             c4=out["row_cv"] >= CV_MIN and out["row_nval"] >= NVAL_MIN)
    out.update({k: bool(v) for k, v in r.items()}, fires=bool(all(r.values())), provisional=PROVISIONAL)
    return out


def fires(X) -> bool:
    return bool(profile(X)["fires"])
