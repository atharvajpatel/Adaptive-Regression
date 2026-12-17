"""Combined Super Learner: HAL members + HAR2 members, stacked by convex NNLS per outer split.

Data flow for one outer split (training rows only, until the last step):
  1. Fit each HAL member once on the outer training rows (halmodel2). Its internal 5-fold CV gives
     the out-of-fold (OOF) path predictions for every training row.
  2. Make the honest OOF vector: for fold v, pick the lambda index on the other K-1 folds only, then
     take the fold-v predictions at that index. Each OOF value comes from a fold fit that did not see
     the row, at a lambda that the row's fold did not choose. (The "cvmin" vector uses the lambda
     chosen on all folds. It is slightly optimistic. We keep it for a check.)
  3. Read the HAR2 member predictions (runs/har2_preds): training-row LOO or 5-fold OOF, and test.
  4. Fit convex weights (w >= 0, sum 1) by least squares on the training-row OOF matrix.
  5. Apply the weights to the member test predictions. Score the test rows once.
Binary tasks: all columns are scores for the positive class (HAL: probability; HAR2: squared-loss
score). The stack minimizes squared error on 0/1 labels. The metric is 1 - AUC.
"""
from __future__ import annotations

import os

import numpy as np

from . import meta as MT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HAR2_PRED = os.path.join(ROOT, "runs", "har2_preds")
HAL_PRED = os.path.join(ROOT, "runs", "hal_preds")

# HAL library per dataset: (s, m, loss). The members are the configs with the best mean inner-CV
# score in runs/hal_single.jsonl (cv_min rule). m = "full" is the exhaustive row-knot HAL.
# wine: s0 full is left out (about 6700 s per fit). heloc: s1 m3 / s0 m3 are left out (about 500 s).
HAL_LIBRARY = {
    "diabetes": [(1, 1, "logistic"), (1, 2, "logistic"), (1, 2, "squared"), (1, 3, "logistic"),
                 (1, "full", "logistic")],
    "concrete_compressive_strength": [(0, "full", "squared"), (0, 2, "squared"), (0, 3, "squared"),
                                      (1, "full", "squared")],
    "airfoil_self_noise": [(0, "full", "squared"), (0, 2, "squared"), (1, 3, "squared"), (0, 3, "squared")],
    "wine_quality": [(0, 3, "squared"), (0, 2, "squared"), (1, 3, "squared"), (1, 2, "squared")],
    "heloc": [(1, 1, "logistic"), (1, 2, "logistic"), (1, 2, "squared"), (0, 2, "logistic"),
              (0, 1, "logistic")],
}

# HAR2 candidate members (the har2_summary list). Only members with saved predictions on all
# splits of a dataset are used.
HAR2_MEMBERS = ["s0_wide", "s0_lin", "mix_tf", "mix_tf_lin", "mix_ard_lin_cv", "sum1rbf_ard_lin_cv",
                "sum1arbf_ard_lin_cv"]


def hal_name(s, m, loss):
    return f"hal_s{s}_m{m}_{loss[:3]}"


def fold_losses(raw, y, foldid, loss):
    """Per-fold CV loss on the path. raw: (n, L) OOF scores (logit for logistic). Return (K, L)."""
    K = int(foldid.max()) + 1
    out = np.empty((K, raw.shape[1]))
    for f in range(K):
        idx = foldid == f
        e, yy = raw[idx], y[idx][:, None]
        if loss == "logistic":
            out[f] = np.mean(np.logaddexp(0.0, e) - yy * e, axis=0)
        else:
            out[f] = np.mean((yy - e) ** 2, axis=0)
    return out


def honest_oof(raw, y, foldid, loss):
    """OOF vector with the lambda index chosen without the row's own fold.

    Return (oof_raw (n,), chosen index per fold (K,)). The fold fits of the path never saw their
    held-out rows. The index for fold v minimizes the mean loss over the other folds.
    """
    cvf = fold_losses(raw, y, foldid, loss)
    K = cvf.shape[0]
    out = np.empty(raw.shape[0])
    picks = np.empty(K, dtype=int)
    for f in range(K):
        others = np.delete(cvf, f, axis=0).mean(0)
        i = int(np.argmin(others))
        picks[f] = i
        idx = foldid == f
        out[idx] = raw[idx, i]
    return out, picks


def har2_members(ds, splits):
    """HAR2 members with an npz file for every split."""
    return [v for v in HAR2_MEMBERS
            if all(os.path.exists(os.path.join(HAR2_PRED, v, f"{ds}_r{r}_f{f}.npz")) for r, f in splits)]


def load_har2(ds, r, f, v):
    z = np.load(os.path.join(HAR2_PRED, v, f"{ds}_r{r}_f{f}.npz"))
    return dict(oof=np.asarray(z["loo"], float), test=np.asarray(z["test"], float),
                y_train=np.asarray(z["y_train"], float), y_test=np.asarray(z["y_test"], float))


def hal_pred_path(name, ds, r, f):
    return os.path.join(HAL_PRED, name, f"{ds}_r{r}_f{f}.npz")


def load_hal(name, ds, r, f, which="oof_honest"):
    z = np.load(hal_pred_path(name, ds, r, f))
    return dict(oof=np.asarray(z[which], float), test=np.asarray(z["test"], float),
                y_train=np.asarray(z["y_train"], float), y_test=np.asarray(z["y_test"], float))


def stack(Ztr, ytr, Zte):
    """Convex NNLS (w >= 0, sum 1) on the training OOF matrix. Return (weights, test prediction)."""
    w = MT.fit_convex("nnls", Ztr, ytr)
    return w, Zte @ w
