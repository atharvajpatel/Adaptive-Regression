r"""R34c: rule-member fits that KEEP the inner-fold path predictions (for stack-aware penalty selection).
PREREG: runs/logs/r34c/PREREG.md.

The fits are the R34b arm "en" at CatBoost depth 4 (r34b_run.fit_arm, same grid, same tolerances).
R34b kept only the inner-fold SSE. This script also keeps the inner-fold path predictions, so that the
selection step (runs/r34c_select.py) can run a stack-level CV on training rows only.
CatBoost is a rule proposer on training rows only. Dev-test labels are never read here.

Per call c (each outer fold, and "full"):
  inner: for each inner fold j of the call's training rows: CatBoost + EN path -> predictions on fold j.
  final: CatBoost + EN path on all training rows of the call -> path predictions on the call's target rows.
         For the R34b houses dev splits the cached final predictions of the outer calls are reused.
         The full call is always refitted; its models are saved (export, interpretability).

Usage:
  python runs/r34c_run.py unit --task houses --split d2_0 [--sub N]
  python runs/r34c_run.py queue --name H      # resumable; QUEUE_DONE in the log
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r34b_run as RB  # noqa: E402  (fit_arm, THREADS, BUDGET_GB; not edited)
import r34_run as RR  # noqa: E402
import r34b_solvers as V  # noqa: E402

R = RB.R
THREADS = RB.THREADS
OUT = os.path.join(HERE, "logs", "r34c")
CACHE = os.path.join(HERE, "logs", "r34b", "calls", "c_d4")
VARIANT = "s_d4"
DEPTH = 4
STOPF = os.path.join(OUT, "STOP")
QUEUES = {
    "H": [("houses", s) for s in ("d2_0", "d2_1", "d2_2")],
    "HD": [("houses", s) for s in RR.HOUSES],
    "X": [(t, s) for s in ("d2_0", "d2_1") for t in ("superconductivity", "miami_housing", "wine_quality",
                                                     "diamonds", "physiochemical_protein")],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_unit(task, sp):
    """Label-free unit input. houses d0 / d1: R33-AB units. Every d2 unit (houses too): R33-B units."""
    if task == "houses" and sp[:2] in ("d0", "d1"):
        return RR.load_unit(task, sp)
    u = np.load(os.path.join(RR.UNITS_B, f"d2__{task}__{sp}.npz"), allow_pickle=True)
    assert str(u["y_sha"]) == RR.sha_arr(u["y"])
    X = np.asarray(u["U"], float)
    return dict(X=X, Xt=np.asarray(u["Ut"], float), y=np.asarray(u["y"], float), fid=np.asarray(u["fid"]),
                feats=[f"u{j}" for j in range(X.shape[1])], y_sha=str(u["y_sha"]))


def _inner_P(trees, Xa, ya, Xb):
    try:
        import numba as _nb
        _nb.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    tim = dict(design=0.0, ridge=0.0, en=0.0, sgl=0.0)
    P, _, tele = RB.fit_arm("en", trees, Xa, ya, Xb, tim)
    return P, tele, tim


def run_call(U, y, tr_rows, Xtg, tim, cached=None, full=False):
    X, fid = U["X"], U["fid"]
    folds = np.unique(fid[tr_rows])
    jobs = []
    t0 = time.time()
    for j in folds:
        itr = tr_rows[fid[tr_rows] != j]
        iva = tr_rows[fid[tr_rows] == j]
        assert not np.intersect1d(itr, iva).size
        m = R.cb_fit(X[itr], y[itr], depth=DEPTH, iterations=RB.ITERS, seed=0, threads=THREADS)
        P = R.parse_cb(m)
        del m
        jobs.append((int(j), P["trees"], itr, iva))
    tim["cb_inner"] += time.time() - t0
    t0 = time.time()
    from joblib import Parallel, delayed
    est = len(tr_rows) * len(jobs[0][1]) * 40 / 1e9 + 0.25
    nj = max(1, min(THREADS, len(jobs), int(RB.BUDGET_GB / est)))
    out = Parallel(n_jobs=nj, backend="loky")(delayed(_inner_P)(tr_, X[i1], y[i1], X[i2]) for (_, tr_, i1, i2) in jobs)
    tim["en_inner_wall"] += time.time() - t0
    inner, sse = {}, 0.0
    for (j, _, _, iva), (P, tele, tm) in zip(jobs, out):
        inner[f"idx_{j}"] = iva
        inner[f"P_{j}"] = P
        sse = sse + ((P - y[iva][None, :]) ** 2).sum(1)
        tim["design_inner"] += tm["design"] / nj
        tim["en_inner"] += tm["en"] / nj
    log(f"    inner folds {len(folds)} {time.time() - t0:.1f}s nj {nj} rss {RR.rss_gb():.2f}GB")
    preds, path, mods_out = {}, [], None
    if cached is not None:
        preds = dict(cached)
    else:
        t0 = time.time()
        Xtr, ytr = X[tr_rows], y[tr_rows]
        m = R.cb_fit(Xtr, ytr, depth=DEPTH, iterations=RB.ITERS, seed=0, threads=THREADS)
        P = R.parse_cb(m)
        preds["CBown"] = m.predict(np.asarray(Xtg, np.float32))
        del m
        tim["cb_final"] += time.time() - t0
        t1 = dict(design=0.0, ridge=0.0, en=0.0, sgl=0.0)
        Pp, mods, tele = RB.fit_arm("en", P["trees"], Xtr, ytr, Xtg, t1)
        tim["design_final"] += t1["design"]
        tim["en_final"] += t1["en"]
        for i in range(len(Pp)):
            preds[f"en_{i}"] = Pp[i]
            t2 = time.time()
            sm = V.SubsetModel(*mods[i], names=U["feats"])
            pe = sm.predict(Xtg)
            t_exp = time.time() - t2
            tim["export"] += t_exp
            s = sm.summary(Xtr if full else None)
            path.append(dict(i=i, recon_maxabs=float(np.max(np.abs(pe - Pp[i]))), export_sec=t_exp,
                             **{k: v for k, v in s.items()}))
        if full:
            mods_out = mods
    return preds, inner, dict(sse=np.asarray(sse).tolist(), path=path, nj=nj), mods_out


def run_unit(task, sp, sub=None):
    t_unit = time.time()
    U = load_unit(task, sp)
    y = U["y"]
    if sub:
        rs = np.sort(np.random.default_rng(0).choice(len(y), sub, replace=False))
        U = dict(U, X=U["X"][rs], fid=U["fid"][rs], Xt=U["Xt"][: sub // 2])
        y = y[rs]
    tag = VARIANT + (f"_sub{sub}" if sub else "")
    cdir = os.path.join(OUT, "calls", tag, f"{task}_{sp}")
    os.makedirs(cdir, exist_ok=True)
    fid = U["fid"]
    n = len(y)
    calls = [int(k) for k in np.unique(fid)] + ["full"]
    from tqdm import tqdm
    for c in tqdm(calls, desc=f"{task}_{sp}/{tag}", file=sys.stdout, mininterval=30):
        f = os.path.join(cdir, f"call_{c}.npz")
        if os.path.exists(f):
            continue
        tim = dict(cb_inner=0.0, design_inner=0.0, en_inner=0.0, en_inner_wall=0.0, cb_final=0.0,
                   design_final=0.0, en_final=0.0, export=0.0)
        t0 = time.time()
        if c == "full":
            tr, Xtg = np.arange(n), U["Xt"]
        else:
            tr, Xtg = np.flatnonzero(fid != c), U["X"][fid == c]
            assert not np.intersect1d(tr, np.flatnonzero(fid == c)).size
        cached = None
        cf = os.path.join(CACHE, f"{task}_{sp}", f"call_{c}.npz")
        if c != "full" and not sub and os.path.exists(cf):
            z = np.load(cf)
            cached = {k[2:]: z[k] for k in z.files if k.startswith("p_en_") and k[5:].isdigit()}
            cached["CBown"] = z["p_CBown"]
        preds, inner, meta, mods = run_call(U, y, tr, Xtg, tim, cached=cached, full=(c == "full"))
        for k, v in preds.items():
            assert np.isfinite(v).all(), f"non-finite {k}"
        meta.update(call=str(c), sec=time.time() - t0, tim=tim, rss_peak=RR._PEAK[0], n_tr=len(tr),
                    reused_final=cached is not None, threads=THREADS)
        if mods is not None:
            pickle.dump(mods, open(f.replace(".npz", "_mods.pkl"), "wb"))
        np.savez(f, **{f"p_{k}": v for k, v in preds.items()}, **inner)
        json.dump(meta, open(f.replace(".npz", ".json"), "w"), default=float)
        log(f"  call {c}: {meta['sec']:.0f}s tim {json.dumps({k: round(v, 1) for k, v in tim.items()})} "
            f"sel_alone {int(np.argmin(meta['sse']))} peak {RR._PEAK[0]:.2f}GB")
    open(os.path.join(cdir, "DONE"), "w").write(f"{time.time() - t_unit:.0f}")
    log(f"UNIT_DONE {task}_{sp} {tag} {time.time() - t_unit:.0f}s peak {RR._PEAK[0]:.2f}GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("unit", "queue"))
    ap.add_argument("--task", default="houses")
    ap.add_argument("--split", default="d2_0")
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--name", default="H")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    RR._rss_watch()
    log(f"start {a.cmd} threads {THREADS} lease {os.environ.get('LEASE_ID')}")
    if a.cmd == "unit":
        run_unit(a.task, a.split, a.sub or None)
        return
    for name in a.name.split(","):
        for t, s in QUEUES[name]:
            if os.path.exists(os.path.join(OUT, "calls", VARIANT, f"{t}_{s}", "DONE")):
                log("skip done", t, s)
                continue
            if os.path.exists(STOPF):
                log("STOP file found; queue ends")
                return
            try:
                run_unit(t, s)
            except MemoryError as exc:
                log(f"UNIT_OOM {t}_{s} {exc!r}; queue ends (no restart)")
                return
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                log(f"UNIT_FAIL {t}_{s} {exc!r}")
    log("QUEUE_DONE")


if __name__ == "__main__":
    main()
