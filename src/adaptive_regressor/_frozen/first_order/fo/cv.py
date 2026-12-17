"""K-fold CV over a declared lambda grid and fold vector.

CV rule (ours): every problem (each fold and the full data) runs the full declared path.
lambda* = argmin of the pooled held-out MSE. No early stop.
The K+1 problems run as parallel processes; each gets LEASE_THREADS // (K+1) threads.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .lattice import gpuhal_knots, lattice_knots, predict


def knots_for(Xtr, Xfull, kind):
    if kind == "lat1":
        return lattice_knots(Xtr, 1), 1, True
    if kind == "lat0":
        return lattice_knots(Xtr, 0), 0, True
    if kind.startswith("q"):                      # gpuhal dictionary: fixed knots from the full data
        return gpuhal_knots(Xfull, int(kind[1:])), 1, False
    raise ValueError(kind)


def _job(args):
    (Xtr, ytr, Xte, lambdas, m, kind, Xfull, unpen, threads, keep_models) = args
    import numba
    numba.set_num_threads(threads)
    from .solver import run_path
    knots, deg, lat = knots_for(Xtr, Xfull, kind)
    recs, preds, models, info, scr, las = run_path(Xtr, ytr, lambdas, knots, m, deg, Xte=Xte,
                                                   unpen_linear=unpen, lat=lat, keep_models=keep_models)
    return recs, (np.array(preds) if preds else None), models, info


def fit_cv(X, y, foldid, lambdas, m, kind="lat1", unpen=False, workers=6):
    t0 = time.perf_counter()
    K = int(foldid.max())
    nproc = min(workers, K + 1)
    th = max(1, workers // nproc)
    args = []
    for f in range(1, K + 1):
        tr, te = foldid != f, foldid == f
        args.append((X[tr], y[tr], X[te], lambdas, m, kind, X, unpen, th, False))
    args.append((X, y, None, lambdas, m, kind, X, unpen, th, True))
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    for k in old:
        os.environ[k] = str(th)
    try:
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            outs = list(ex.map(_job, args))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    t_fit = time.perf_counter() - t0
    sse = np.zeros(len(lambdas))
    for f in range(1, K + 1):
        te = foldid == f
        P = outs[f - 1][1]
        sse += ((P - y[te][None, :]) ** 2).sum(1)
    cv = sse / len(y)
    il = int(np.argmin(cv))
    full_recs, _, models, full_info = outs[-1]
    fold_recs = [o[0] for o in outs[:-1]]
    allr = [r for rs in fold_recs + [full_recs] for r in rs]
    return dict(t_fit=t_fit, cv=cv.tolist(), ilam=il, lam_star=float(lambdas[il]), model=models[il],
                models=models, full_recs=full_recs, fold_recs=fold_recs,
                max_ratio_path=float(max(r["max_ratio"] for r in allr)),
                all_certified=bool(all(r["certified"] for r in allr)),
                any_fail=bool(any(r["fail"] for r in allr)),
                full_info=full_info, fold_info=[o[3] for o in outs[:-1]])
