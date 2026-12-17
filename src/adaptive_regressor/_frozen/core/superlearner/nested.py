"""Nested Super Learner: HAL + HAR2 + new members, with the strict protocol.

This module fixes the three protocol caveats of superlearner/combined.py (report/combined_sl.md):
  (a) HAL member choice per outer split. The choice uses only the inner-CV scores of that split
      (training rows of that split). It does not pool scores over splits.
  (b) Honest OOF for HAR2 members. For each inner fold v, we refit the full HAR2 procedure
      (transform search, gamma / lambda choice) on the other folds and predict fold v. So no
      hyperparameter choice saw the row. Expensive members keep their LOO / CV column; we flag
      that column as "selection_optimistic" and use it only in the "mixed" stack.
  (c) Honest-lambda HAL OOF (oof_honest) is the default HAL column.

All members of one outer split use the same inner folds: the HAL fold ids in runs/hal_preds
(see inner_folds). New members from other agents must use inner_folds() too.

Member registry. A member column lives in one npz per split, with the keys of runs/har2_preds:
  loo (training-row OOF, positive-class score for binary), test, y_train, y_test [, foldid].
Places:
  runs/hal_preds/<hal name>/<ds>_r<r>_f<f>.npz    HAL (keys oof_honest / oof_cvmin, not loo)
  runs/har2_preds/<variant>/...                     HAR2 full fits (LOO or 5-fold CV column)
  runs/next_preds/<member>/...                      new members; member.json gives the metadata
member.json keys: family, oof_kind ("honest_refit" | "honest_lambda" | "selection_optimistic"),
  replaces (optional: name of the optimistic member that this one replaces), stack (bool, default
  true), compact (bool), n_terms (int, optional).

Stack variants (per outer split, convex NNLS, weights >= 0 and sum 1):
  nested_strict  HAL per-split choice (oof_honest) + members with an honest OOF only.  PRIMARY.
  nested_mixed   nested_strict + optimistic members where no honest version exists.
  hal_only       the HAL per-split choice only.
Test rows are scored only when allow_test=True. The smoke never sets it.
"""
from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from . import combined as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")
NEXT_PRED = os.path.join(RUNS, "next_preds")
HAL_SINGLE = os.path.join(RUNS, "hal_single.jsonl")
HAL_MEMBERS_LOG = os.path.join(RUNS, "combined_hal_members.jsonl")
HAL_FILL_LOG = os.path.join(RUNS, "next_hal_cv.jsonl")

HONEST_KINDS = ("honest_refit", "honest_lambda")
PRIMARY = "nested_strict"

# Cheap HAR2 members that get the per-inner-fold refit. The order is the priority order.
# mix_tf is affordable only on the small sets (airfoil, concrete, diabetes); see runs/next_jobs.json.
NESTED_HAR2 = ["s0_lin", "s0_wide", "mix_tf"]
NESTED_SUFFIX = "_nested"

# The --set overrides of the original full HAR2 runs (runs/har2_full*_groups.txt). The refit uses
# the same settings, so that the nested OOF column and the copied test column come from one procedure.
HAR2_OVERRIDES = {
    ("mix_tf", "wine_quality"): dict(search_rows=1300, search_full_grid=0),
    ("mix_tf", "heloc"): dict(search_rows=1000, search_full_grid=0),
    ("s0_wide", "heloc"): dict(final_scales=(1.0,)),
}


# ------------------------------------------------------------------ inner folds
def make_folds(y, task_type, K=5, seed=0):
    """Fallback fold ids (only when a split has no HAL fit). Stratified for binary tasks."""
    from sklearn.model_selection import KFold, StratifiedKFold
    n = len(y)
    out = np.empty(n, dtype=int)
    cv = StratifiedKFold(K, shuffle=True, random_state=seed) if task_type == "binary" else \
        KFold(K, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(n), y)):
        out[te] = k
    return out


def inner_folds(ds, r, f, y=None, task_type=None):
    """Shared inner fold ids for one outer split: the HAL fold ids in runs/hal_preds.

    All HAL members of one split use the same ids (tests check this). When no HAL fit exists,
    use make_folds (needs y and task_type).
    """
    for p in sorted(glob.glob(os.path.join(C.HAL_PRED, "*", f"{ds}_r{r}_f{f}.npz"))):
        z = np.load(p)
        if "foldid" in z.files:
            return np.asarray(z["foldid"], int)
    if y is None:
        raise FileNotFoundError(f"no HAL fold ids for {ds} r{r} f{f}, and no y given")
    return make_folds(y, task_type)


# ------------------------------------------------------------------ HAL per-split choice
def _cfg_key(s, m, loss):
    return (int(s), str(m), str(loss))


def _cfg_tuple(key):
    s, m, loss = key
    return (s, m if m == "full" else int(m), loss)


def hal_cv_table(paths=None):
    """Inner-CV score of every HAL config on every split (training rows of that split only).

    Score = the CV score at the CV-chosen lambda. Regression: RMSE (sqrt of hal_single cv_score,
    the MSE). Binary: 1 - AUC of the OOF column (hal_single inner_auc_err).
    Sources in order of preference: hal_single.jsonl, combined_hal_members.jsonl, next_hal_cv.jsonl.
    Return {(ds, r, f): {(s, m, loss): dict(score, fit_seconds, source)}}.
    """
    paths = paths or dict(single=HAL_SINGLE, members=HAL_MEMBERS_LOG, fill=HAL_FILL_LOG)
    out = {}

    def put(k, c, rec):
        out.setdefault(k, {})
        if c not in out[k]:                      # the first source wins
            out[k][c] = rec

    if os.path.exists(paths["single"]):
        for line in open(paths["single"]):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("lambda_rule") != "cv_min":
                continue
            sc = r["inner_auc_err"] if r["task_type"] == "binary" else float(np.sqrt(r["cv_score"]))
            put((r["dataset"], r["repeat"], r["fold"]), _cfg_key(r["s"], r["m"], r["loss"]),
                dict(score=float(sc), fit_seconds=float(r["fit_seconds"]), source="hal_single"))
    for key in ("members", "fill"):
        if not os.path.exists(paths[key]):
            continue
        for line in open(paths[key]):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            put((r["dataset"], r["repeat"], r["fold"]), _cfg_key(r["s"], r["m"], r["loss"]),
                dict(score=float(r["oof_score_cvmin"]), fit_seconds=float(r["fit_seconds"]), source=key))
    return out


def hal_pool(ds, table, cost_cap_s=1500.0):
    """A-priori HAL config pool of one dataset.

    Pool = every config of the phase-1 grid (the configs with a score on repeat 0), minus the
    configs whose median fit time on repeat 0 is above cost_cap_s. This rule uses fit time only,
    not any error. Return a sorted list of (s, m, loss) keys.
    """
    secs = {}
    for (d, r, f), cfgs in table.items():
        if d != ds or r != 0:
            continue
        for c, rec in cfgs.items():
            secs.setdefault(c, []).append(rec["fit_seconds"])
    return sorted(c for c, v in secs.items() if float(np.median(v)) <= cost_cap_s)


def choose_hal(ds, r, f, table, pool, k=5):
    """Top-k pool configs by the inner-CV score of THIS split only (lower is better).

    Return (chosen keys, missing keys). missing = pool configs with no score on this split; the
    choice is complete only when missing is empty (the hal-fill job fills them).
    """
    cfgs = table.get((ds, r, f), {})
    scored = [(cfgs[c]["score"], c) for c in pool if c in cfgs]
    missing = [c for c in pool if c not in cfgs]
    scored.sort()
    return [c for _, c in scored[:k]], missing


def hal_name_of(key):
    return C.hal_name(*_cfg_tuple(key))


# ------------------------------------------------------------------ honest inner-fold OOF
def inner_oof(fit_predict, foldid, record=None):
    """Generic honest OOF. For each fold v: fit on rows with foldid != v, predict rows with foldid == v.

    fit_predict(train_idx, pred_idx) -> predictions for pred_idx.
    record: optional list; gets (train_idx, pred_idx) per fold (the leakage test reads it).
    Return (oof (n,), seconds per fold).
    """
    foldid = np.asarray(foldid, int)
    oof = np.full(len(foldid), np.nan)
    secs = []
    try:
        from devkit import track
    except Exception:
        def track(x, **kw):
            return x
    for v in track(np.unique(foldid), desc="inner folds", leave=False):
        tr = np.flatnonzero(foldid != v)
        te = np.flatnonzero(foldid == v)
        assert np.intersect1d(tr, te).size == 0
        t0 = time.perf_counter()
        oof[te] = np.asarray(fit_predict(tr, te), float)
        secs.append(time.perf_counter() - t0)
        if record is not None:
            record.append((tr.copy(), te.copy()))
    assert np.isfinite(oof).all(), "OOF has missing rows"
    return oof, secs


def har2_params(variant, ds):
    """HAR2 estimator settings of one variant (runs.har2_run.VARIANTS + the dataset overrides)."""
    from runs.har2_run import VARIANTS
    kw = dict(VARIANTS[variant])
    kw.update(HAR2_OVERRIDES.get((variant, ds), {}))
    return kw


def har2_gen(m, y_fit, task_type, spectrum=True):
    """T2 generalization telemetry of one fitted HAR2 model (Gram matrix, dual coefficients, inputs)."""
    import torch
    from .gen_telemetry import kernel_gen
    K = m._kmat(m.comps_, m.Utr_)
    U = m.Utr_[0]
    U = U.detach().cpu().numpy() if hasattr(U, "detach") else np.asarray(U)
    y01 = np.asarray(y_fit, float)
    out = kernel_gen(K, m.alpha_, U, y01, m.loo_pred_, task_type, spectrum=spectrum)
    del K
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def har2_nested_oof(variant, ds, X, y, foldid, task_type, positive_class=None, backend="gpu", threads=2,
                    record=None, gen=False):
    """Honest OOF of one HAR2 variant on training rows X, y: the full procedure is refit per inner fold.

    Binary: the column is the score of positive_class. Return (oof, seconds per fold, fold summaries).
    gen=True adds the T2 generalization telemetry of each fold model to its summary.
    """
    from halmodel.har2 import HAR2Classifier, HAR2Regressor
    kw = har2_params(variant, ds)
    Est = HAR2Classifier if task_type == "binary" else HAR2Regressor
    yv = np.asarray(y)
    summ = []

    def fp(tr, te):
        m = Est(backend=backend, n_threads=threads, **kw).fit(X.iloc[tr].reset_index(drop=True), yv[tr])
        d = dict(cv_score=float(m.cv_score_), fit_seconds=float(m.fit_seconds_), n_fit=len(tr))
        if gen:
            t0 = time.perf_counter()
            yf = (yv[tr] == m.classes_[1]).astype(float) if task_type == "binary" else yv[tr]
            try:
                d.update(har2_gen(m, yf, task_type, spectrum=not summ))   # RMT on the first fold only
            except Exception as e:                       # telemetry must never stop a fit
                d["gen/error"] = repr(e)
            d["gen/seconds"] = time.perf_counter() - t0
        summ.append(d)
        if task_type == "binary":
            return m.predict_proba(X.iloc[te].reset_index(drop=True))[:, list(m.classes_).index(positive_class)]
        return m.predict(X.iloc[te].reset_index(drop=True))

    oof, secs = inner_oof(fp, foldid, record)
    return oof, secs, summ


# ------------------------------------------------------------------ member registry
@dataclass
class Member:
    name: str
    family: str
    oof_kind: str
    replaces: str | None = None
    stack: bool = True
    compact: bool = False
    in_next: bool = False          # True: the files are in runs/next_preds (any family name)


def _member_meta(d):
    p = os.path.join(d, "member.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return {}


def write_member_meta(name, **meta):
    d = os.path.join(NEXT_PRED, name)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"member.json.tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(dict(name=name, **meta), fh, indent=1)
    os.replace(tmp, os.path.join(d, "member.json"))


def next_members(next_dir=NEXT_PRED):
    """Members under runs/next_preds (one folder each). A folder with no member.json is 'unknown'."""
    out = []
    if not os.path.isdir(next_dir):
        return out
    for d in sorted(glob.glob(os.path.join(next_dir, "*"))):
        if not os.path.isdir(d):
            continue
        m = _member_meta(d)
        out.append(Member(name=os.path.basename(d), family=m.get("family", "next"),
                          oof_kind=m.get("oof_kind", "unknown"), replaces=m.get("replaces"),
                          stack=bool(m.get("stack", True)), compact=bool(m.get("compact", False)), in_next=True))
    return out


def member_path(m: Member, ds, r, f, next_dir=NEXT_PRED):
    if m.in_next:                  # a next member can say family "hal" or "har2"; its files stay in next_preds
        return os.path.join(next_dir, m.name, f"{ds}_r{r}_f{f}.npz")
    if m.family == "hal":
        return C.hal_pred_path(m.name, ds, r, f)
    if m.family == "har2":
        return os.path.join(C.HAR2_PRED, m.name, f"{ds}_r{r}_f{f}.npz")
    return os.path.join(next_dir, m.name, f"{ds}_r{r}_f{f}.npz")


def load_member(m: Member, ds, r, f, next_dir=NEXT_PRED):
    z = np.load(member_path(m, ds, r, f, next_dir))
    key = "oof_honest" if m.family == "hal" and not m.in_next else "loo"
    return dict(oof=np.asarray(z[key], float), test=np.asarray(z["test"], float),
                y_train=np.asarray(z["y_train"], float), y_test=np.asarray(z["y_test"], float))


def split_members(ds, r, f, table, pool, hal_k=5, next_dir=NEXT_PRED):
    """Members for one outer split, by stack variant. Return (dict variant -> [Member], info)."""
    chosen, missing = choose_hal(ds, r, f, table, pool, hal_k)
    hal = [Member(hal_name_of(c), "hal", "honest_lambda") for c in chosen]
    hal_ok = [m for m in hal if os.path.exists(member_path(m, ds, r, f))]
    nxt = [m for m in next_members(next_dir) if m.stack and os.path.exists(member_path(m, ds, r, f, next_dir))]
    replaced = {m.replaces for m in nxt if m.replaces and m.oof_kind in HONEST_KINDS}
    har2 = [Member(v, "har2", "selection_optimistic") for v in C.HAR2_MEMBERS
            if v not in replaced and os.path.exists(member_path(Member(v, "har2", ""), ds, r, f))]
    honest = [m for m in nxt if m.oof_kind in HONEST_KINDS]
    optim = [m for m in nxt if m.oof_kind not in HONEST_KINDS] + har2
    variants = {"hal_only": hal_ok, "nested_strict": hal_ok + honest, "nested_mixed": hal_ok + honest + optim}
    info = dict(hal_chosen=[hal_name_of(c) for c in chosen], hal_missing_score=[hal_name_of(c) for c in missing],
                hal_missing_pred=[m.name for m in hal if m not in hal_ok], pool_complete=not missing)
    return variants, info


# ------------------------------------------------------------------ stacking
def check_alignment(cols):
    """All members must use the same rows in the same order (identical y_train and y_test)."""
    names = list(cols)
    y, yt = cols[names[0]]["y_train"], cols[names[0]]["y_test"]
    for n in names[1:]:
        if not np.array_equal(cols[n]["y_train"], y):
            raise AssertionError(f"y_train differs: {names[0]} vs {n}")
        if not np.array_equal(cols[n]["y_test"], yt):
            raise AssertionError(f"y_test differs: {names[0]} vs {n}")
        if len(cols[n]["oof"]) != len(y) or len(cols[n]["test"]) != len(yt):
            raise AssertionError(f"length differs: {n}")
    return y, yt


def fit_weights(Z, y):
    """Convex NNLS weights (w >= 0, sum 1)."""
    w = np.asarray(C.MT.fit_convex("nnls", Z, y), float)
    assert np.all(w >= -1e-12) and abs(w.sum() - 1.0) < 1e-8, ("weights not convex", w)
    return w


def stack_cv_mse(Z, y, foldid):
    """Cross-validated MSE of the stack on training rows: weights fit on K-1 folds, scored on fold v."""
    pred = np.empty(len(y))
    for v in np.unique(foldid):
        tr, te = foldid != v, foldid == v
        pred[te] = Z[te] @ fit_weights(Z[tr], y[tr])
    return float(np.mean((pred - y) ** 2)), pred


def stack_one(cols, foldid=None, allow_test=False, score=None, test_pred=False, task_type=None):
    """Stack one split. cols: name -> dict(oof, test, y_train, y_test).

    allow_test: score the test rows. test_pred: return the test prediction WITHOUT a score (test seal).
    task_type: when given, add the T2 generalization telemetry of the stack (key "gen").
    """
    y, yt = check_alignment(cols)
    names = list(cols)
    Ztr = np.column_stack([cols[n]["oof"] for n in names])
    w = fit_weights(Ztr, y)
    out = dict(weights={n: round(float(x), 6) for n, x in zip(names, w)},
               train_oof_mse=float(np.mean((Ztr @ w - y) ** 2)),
               member_oof_mse={n: float(np.mean((cols[n]["oof"] - y) ** 2)) for n in names})
    if score is not None:
        out["train_oof_score"] = score(y, Ztr @ w)
    if foldid is not None:
        out["stack_cv_mse"], _ = stack_cv_mse(Ztr, y, foldid)
    if task_type is not None:
        from .gen_telemetry import stack_gen
        out["gen"] = stack_gen(Ztr, y, w, task_type)
    if allow_test or test_pred:
        Zte = np.column_stack([cols[n]["test"] for n in names])
        out["test_pred"] = Zte @ w
        if allow_test and score is not None:
            out["error"] = score(yt, out["test_pred"])
    return out


def run_stack(datasets, splits_of, task_type_of, score_of, allow_test=False, hal_k=5, cost_cap_s=1500.0,
              next_dir=NEXT_PRED, table=None, pred_dir=None, logger=None):
    """Nested stack over all splits. Return a list of rows (one per dataset x split x variant).

    splits_of(ds) -> [(r, f)]; score_of(ds) -> score(y, pred). Test errors only if allow_test.
    pred_dir: save the test prediction of every stack to <pred_dir>/<variant>/<ds>_r<r>_f<f>.npz
    (keys test, y_test) WITHOUT a score (test seal; the full run scores them later).
    """
    try:
        from devkit import track
    except Exception:                                  # devkit is optional for this function
        def track(x, **kw):
            return x
    table = table if table is not None else hal_cv_table()
    rows = []
    step = 0
    for ds in track(datasets, desc="stack datasets"):
        pool = hal_pool(ds, table, cost_cap_s)
        for (r, f) in track(splits_of(ds), desc=f"stack {ds[:8]}", leave=False):
            variants, info = split_members(ds, r, f, table, pool, hal_k, next_dir)
            try:
                foldid = inner_folds(ds, r, f)
            except FileNotFoundError:
                foldid = None
            for var, mem in variants.items():
                if not mem:
                    continue
                cols, dropped = {}, {}
                for m in mem:                              # one bad member must not stop the whole stack
                    try:
                        c = load_member(m, ds, r, f, next_dir)
                        if cols:
                            check_alignment({"ref": next(iter(cols.values())), m.name: c})
                        cols[m.name] = c
                    except Exception as e:
                        dropped[m.name] = repr(e)[:200]
                if not cols:
                    continue
                if foldid is not None and len(foldid) != len(next(iter(cols.values()))["y_train"]):
                    foldid = None
                res = stack_one(cols, foldid, allow_test, score_of(ds), test_pred=pred_dir is not None,
                                task_type=task_type_of(ds))
                tp = res.pop("test_pred", None)
                if pred_dir is not None and tp is not None:
                    p = os.path.join(pred_dir, var, f"{ds}_r{r}_f{f}.npz")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    yt = next(iter(cols.values()))["y_test"]
                    np.savez_compressed(p, test=tp, y_test=yt, weights=np.array(list(res["weights"].values())),
                                        members=np.array(list(res["weights"].keys())))
                if logger is not None:
                    logger.log(step, **{f"{var}/{k}": v for k, v in res["gen"].items()},
                               **{f"{var}/train_oof_mse": res["train_oof_mse"],
                                  f"{var}/stack_cv_mse": res.get("stack_cv_mse", float("nan"))})
                    step += 1
                rows.append(dict(dataset=ds, repeat=r, fold=f, task=task_type_of(ds), variant=var,
                                 primary=(var == PRIMARY), members=list(cols),
                                 oof_kinds={m.name: m.oof_kind for m in mem if m.name in cols},
                                 dropped=dropped, **info, **res))
    return rows
