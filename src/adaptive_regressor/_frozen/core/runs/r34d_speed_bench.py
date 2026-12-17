r"""R34d speed bench: old solvers (r34b_solvers) vs new solvers (r34d_solvers_fast) on one inner fold.

Light runs only: 2 threads, RAM check before each run. Dev-train rows only (inner folds of one outer call).
Dev-test labels are never read. Outputs: runs/logs/r34d/speed_rules/.

Usage:
  python runs/r34d_speed_bench.py prep  --task physiochemical_protein --split d2_0 --call 0 --fold 1 [--sub N]
  python runs/r34d_speed_bench.py en    --tag <tag> [--old] [--new] [--cov] [--ref]
  python runs/r34d_speed_bench.py ridge --tag <tag> [--old] [--chol] [--evd]
  python runs/r34d_speed_bench.py scale --tag <tag> [--rel ...]       # unit-rescaling invariance test
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
import time

_NT = os.environ.get("LEASE_THREADS", "2")              # 2 threads without a lease, the lease size inside one
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = _NT
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import psutil  # noqa: E402

import r34c_run as C  # noqa: E402  (load_unit; not edited)
import r34b_run as RB  # noqa: E402  (grids, ITERS; not edited)
import r34b_solvers as V  # noqa: E402
import r34d_solvers_fast as F  # noqa: E402

R = RB.R
OUT = os.path.join(HERE, "logs", "r34d", "speed_rules")
CACHE = os.path.join(OUT, "cache")
RES = os.path.join(OUT, "bench.jsonl")
THREADS = int(_NT)
PEAK = [0.0]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _watch():
    pr = psutil.Process()

    def run():
        while True:
            PEAK[0] = max(PEAK[0], pr.memory_info().rss / 1e9)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()


def ram_ok(need_gb=4.0):
    free = psutil.virtual_memory().available / 1e9
    log(f"free RAM {free:.2f} GB")
    if free < need_gb:
        log("SKIP: free RAM below 4 GB")
        sys.exit(3)


def record(**kw):
    kw.update(peak_gb=PEAK[0], time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(RES, "a") as fh:
        fh.write(json.dumps(kw, default=float) + "\n")
    log("RECORD", json.dumps({k: v for k, v in kw.items() if not isinstance(v, list) or len(v) < 20}, default=float))


# ================================================================================================ prep
def prep(task, split, call, fold, sub=None):
    """CatBoost on the inner-fold training rows (dev-train only). Saves trees, fit / val rows and y."""
    U = C.load_unit(task, split)
    y, fid = U["y"], U["fid"]
    X = U["X"]
    tr = np.flatnonzero(fid != call)
    if fold < 0:                                   # final fit of the call: all its training rows -> fold `call`
        itr, iva = tr, np.flatnonzero(fid == call)
    else:
        itr = tr[fid[tr] != fold]
        iva = tr[fid[tr] == fold]
    assert not np.intersect1d(itr, iva).size
    if sub:
        rng = np.random.default_rng(0)
        itr = np.sort(rng.choice(itr, min(sub, len(itr)), replace=False))
        iva = np.sort(rng.choice(iva, min(sub // 3, len(iva)), replace=False))
    t0 = time.time()
    m = R.cb_fit(X[itr], y[itr], depth=4, iterations=RB.ITERS, seed=0, threads=THREADS)
    P = R.parse_cb(m)
    t_cb = time.time() - t0
    tag = f"{task}_{split}_c{call}_f{fold if fold >= 0 else 'final'}" + (f"_sub{sub}" if sub else "")
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(dict(trees=P["trees"], itr=itr, iva=iva, task=task, split=split, call=call, fold=fold, sub=sub),
                open(os.path.join(CACHE, tag + ".pkl"), "wb"))
    record(cmd="prep", tag=tag, n_fit=len(itr), n_val=len(iva), t_cb=t_cb)
    return tag


def load(tag):
    d = pickle.load(open(os.path.join(CACHE, tag + ".pkl"), "rb"))
    U = C.load_unit(d["task"], d["split"])
    return d, U["X"], U["y"]


# ================================================================================================ EN
def en(tag, old=False, new=True, cov=False, ref=False, scale=1.0, rel=None, save=True, n_cd=10):
    d, X, y = load(tag)
    y = y * scale
    rel = RB.EN_REL if rel is None else np.asarray(rel)
    t0 = time.time()
    D = V.design(d["trees"], X[d["itr"]], [X[d["iva"]]], "en")
    t_des = time.time() - t0
    Za, Zb = D["Za"], D["Zb"][0]
    ya, yb = y[d["itr"]], y[d["iva"]]
    p = Za.shape[1]
    ndup = _dup_cols(Za)
    log(f"EN design {Za.shape} nnz {Za.nnz} dup cols {ndup} {t_des:.1f}s")
    res = {}
    runs = []
    if old:
        runs.append(("old", lambda: V.ENPath(Za, ya, l1=RB.EN_L1), dict()))
    if new:
        runs.append(("new", lambda: F.ENFast(Za, ya, l1=RB.EN_L1), dict(n_cd=n_cd)))
    if cov:
        runs.append(("cov", lambda: F.ENFast(Za, ya, l1=RB.EN_L1), dict(cd="cov", newton=False, n_cd=100,
                                                                       max_rounds=6)))
    if ref:
        # independent reference: the old CD solver, run to a tight gap with large caps
        runs.append(("ref", lambda: V.ENPath(Za, ya, l1=RB.EN_L1), dict(gap_tol=1e-11, max_outer=40, max_ep=20000)))
    for name, mk, kw in runs:
        t0 = time.time()
        e = mk()
        am = e.alpha_max()
        B = e.path(am * rel, verbose=True, **kw)
        sec = time.time() - t0
        P = np.stack([V.predict_lin(Zb, b, e.b0(b)) for b in B])
        sse = ((P - yb[None, :]) ** 2).sum(1)
        obj = [e._primal(b, e._resid(b), a) for b, a in zip(B, am * rel)]
        res[name] = dict(P=P, B=B, sse=sse, obj=obj)
        c0 = np.abs(e.grad(np.zeros(e.p), e.yc.copy()))
        diag = dict(v_median=float(np.median(e.v)), v_max=float(e.v.max()), a2_min=float(am * rel[-1] * (1 - e.l1)),
                    a1_min=float(am * rel[-1] * e.l1), n_c0_above_0316max=int((c0 > 0.316 * c0.max()).sum()),
                    top5_c0_over_max=np.sort(c0)[-5:][::-1].tolist(), y_sd=float(np.std(ya)),
                    ybar=float(np.mean(ya)), nnz_path=[int((b != 0).sum()) for b in B],
                    val_rmse=np.sqrt(sse / len(yb)).tolist())
        record(cmd="en", tag=tag, solver=name, scale=scale, sec=sec, t_design=t_des, p=p, n=Za.shape[0],
               nnz_design=Za.nnz, dup_cols=ndup, alpha_max=am, sse=sse.tolist(), sel=int(np.argmin(sse)),
               obj=obj, diag=diag, tele=e.tele)
    if save:
        np.savez(os.path.join(OUT, f"en_{tag}_s{scale:g}_{'-'.join(res)}.npz"),
                 **{f"{k}_P": v["P"] for k, v in res.items()}, **{f"{k}_sse": v["sse"] for k, v in res.items()},
                 **{f"{k}_B": np.stack(v["B"]) for k, v in res.items()}, yb=yb)
    _compare(tag, res, yb)
    return res


def _dup_cols(Z):
    """Number of columns that equal an earlier column on the fit rows (exact duplicates)."""
    Z = Z.tocsc()
    h = {}
    dup = 0
    for j in range(Z.shape[1]):
        key = Z.indices[Z.indptr[j]:Z.indptr[j + 1]].tobytes()
        if key in h:
            dup += 1
        else:
            h[key] = j
    return dup


def _compare(tag, res, yb):
    names = list(res)
    base = "ref" if "ref" in res else ("new" if "new" in res else None)
    if base is None:
        return
    for k in names:
        if k == base:
            continue
        Pa, Pb = res[k]["P"], res[base]["P"]
        rel = np.abs(Pa - Pb).max(1) / (np.abs(Pb).max(1) + 1e-300)
        sd = np.abs(Pa - Pb).max(1) / (np.std(yb) + 1e-300)
        sup = [_supp_cmp(a, b) for a, b in zip(res[k]["B"], res[base]["B"])]
        dobj = [(a - b) / max(abs(b), 1e-300) for a, b in zip(res[k]["obj"], res[base]["obj"])]
        record(cmd="compare", tag=tag, a=k, b=base, pred_maxrel=rel.tolist(), pred_max_over_sd=sd.tolist(),
               support=sup, obj_rel_excess=dobj, sel_a=int(np.argmin(res[k]["sse"])),
               sel_b=int(np.argmin(res[base]["sse"])))


def _supp_cmp(a, b, tie=1e-8):
    sa, sb = a != 0, b != 0
    big = max(np.abs(b).max(), 1e-300)
    diff = np.flatnonzero(sa != sb)
    small = np.maximum(np.abs(a[diff]), np.abs(b[diff])) <= tie * big     # tie: coefficient ~ 0 in both
    return dict(n_a=int(sa.sum()), n_b=int(sb.sum()), n_diff=int(len(diff)), n_diff_nontie=int((~small).sum()))


# ================================================================================================ ridge
def ridge(tag, old=False, hybrid=True, chol=False, evd=False, old_maxit=4000, old_tol=1e-8):
    d, X, y = load(tag)
    trees = d["trees"]
    lams = len(trees) * RB.LAMR_REL
    ya, yb = y[d["itr"]], y[d["iva"]]
    res = {}
    if old:
        t0 = time.time()
        D = V.design(trees, X[d["itr"]], [X[d["iva"]]], "ridge")
        t_des = time.time() - t0
        t0 = time.time()
        rp = V.RidgePath(D["Za"], ya)
        G = rp.path(lams, tol=old_tol, maxit=old_maxit)
        P = np.stack([V.predict_lin(D["Zb"][0], g, rp.b0(g)) for g in G])
        sec = time.time() - t0
        sse = ((P - yb[None, :]) ** 2).sum(1)
        res["old"] = dict(P=P, sse=sse)
        record(cmd="ridge", tag=tag, solver=f"pcg_tol{old_tol:g}_maxit{old_maxit}", sec=sec, t_design=t_des,
               p=D["Za"].shape[1], its=[t["it"] for t in rp.tele], relres=[t["relres"] for t in rp.tele],
               sse=sse.tolist(), sel=int(np.argmin(sse)))
        del D, rp, G
    for mode, on in (("hybrid", hybrid), ("chol", chol), ("evd", evd)):
        if not on:
            continue
        nl = 2 ** max(len(t["feat"]) for t in trees)
        t0 = time.time()
        D = V.design(trees, X[d["itr"]], [X[d["iva"]]], "ridge")
        La = R.route(trees, X[d["itr"]])
        t_des = time.time() - t0
        rd = F.RidgeDual(D["Za"], ya, La, nl)
        G = rd.path_g(lams, mode=mode)
        P = np.stack([V.predict_lin(D["Zb"][0], g, rd.b0(g)) for g in G])
        sec = time.time() - t0
        sse = ((P - yb[None, :]) ** 2).sum(1)
        res[mode] = dict(P=P, sse=sse)
        record(cmd="ridge", tag=tag, solver=mode, sec=sec, t_design=t_des, n=len(ya), sse=sse.tolist(),
               sel=int(np.argmin(sse)), tele=rd.tele)
        del rd, D, G
    np.savez(os.path.join(OUT, f"ridge_{tag}.npz"), **{f"{k}_P": v["P"] for k, v in res.items()}, yb=yb)
    ks = list(res)
    for a in ks:
        for b in ks:
            if a < b:
                Pa, Pb = res[a]["P"], res[b]["P"]
                rel = np.abs(Pa - Pb).max(1) / (np.abs(Pb).max(1) + 1e-300)
                record(cmd="compare_ridge", tag=tag, a=a, b=b, pred_maxrel=rel.tolist(),
                       sel_a=int(np.argmin(res[a]["sse"])), sel_b=int(np.argmin(res[b]["sse"])))


# ================================================================================================ invariance
def scale_test(tag, scales, rel=None, old=True):
    """Unit-rescaling test. Fit with c y for each c at the grid as coded (alpha_max of c y x rel). If the fit is
    unit-invariant, then P(c y) / c = P(y) and the support is the same. Variants: old (r34b ENPath as coded),
    new_code (exact solver, the same grid), new_std (exact solver, l2 part / sd(y): see en_pairs)."""
    d, X, y0 = load(tag)
    rel = RB.EN_REL if rel is None else np.asarray(rel)
    D = V.design(d["trees"], X[d["itr"]], [X[d["iva"]]], "en")
    Za, Zb = D["Za"], D["Zb"][0]
    out = {}
    for c in scales:
        ya, yb = c * y0[d["itr"]], c * y0[d["iva"]]
        vs = (["old"] if old else []) + ["new_code", "new_std"]
        for v in vs:
            t0 = time.time()
            if v == "old":
                e = V.ENPath(Za, ya, l1=RB.EN_L1)
                B = e.path(e.alpha_max() * rel)
                pairs = [(a * e.l1, a * (1 - e.l1)) for a in e.alpha_max() * rel]
            else:
                e = F.ENFast(Za, ya, l1=RB.EN_L1)
                pairs = F.en_pairs(e, rel, "code" if v == "new_code" else "std")
                B = e.path(None, pairs=pairs)
            sec = time.time() - t0
            P = np.stack([V.predict_lin(Zb, b, e.b0(b)) for b in B]) / c
            rm = np.sqrt(((P - yb[None, :] / c) ** 2).mean(1))
            out[(v, c)] = dict(P=P, B=np.stack(B) / c)
            record(cmd="scale", tag=tag, variant=v, c=c, sec=sec, alpha_max=e.alpha_max(),
                   a1=[p[0] for p in pairs], a2=[p[1] for p in pairs], v_median=float(np.median(e.v)),
                   v_max=float(e.v.max()), y_sd=float(np.std(ya)), nnz=[int((b != 0).sum()) for b in B],
                   val_rmse_over_c=rm.tolist(), sel=int(np.argmin(rm)),
                   gap=[t.get("gap") for t in e.tele], passes=[t.get("passes") for t in e.tele])
    for v in ("old", "new_code", "new_std"):
        if (v, 1.0) not in out:
            continue
        for c in scales:
            if c == 1.0:
                continue
            Pa, Pb = out[(v, c)]["P"], out[(v, 1.0)]["P"]
            rel_d = (np.abs(Pa - Pb).max(1) / (np.abs(Pb).max(1) + 1e-300)).tolist()
            Ba, Bb = out[(v, c)]["B"], out[(v, 1.0)]["B"]
            sup = [_supp_cmp(a, b) for a, b in zip(Ba, Bb)]
            record(cmd="scale_cmp", tag=tag, variant=v, c=c, pred_maxrel_vs_c1=rel_d,
                   supp_diff=[s_["n_diff"] for s_ in sup])


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "en", "ridge", "scale"))
    ap.add_argument("--task", default="physiochemical_protein")
    ap.add_argument("--split", default="d2_0")
    ap.add_argument("--call", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--nonew", action="store_true")
    ap.add_argument("--cov", action="store_true")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--evd", action="store_true")
    ap.add_argument("--nochol", action="store_true")
    ap.add_argument("--chol", action="store_true")
    ap.add_argument("--ncd", type=int, default=10)
    ap.add_argument("--scales", default="1e-3,1,1e3")
    ap.add_argument("--rel", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ram_ok()
    _watch()
    import numba
    numba.set_num_threads(THREADS)
    log(f"start {a.cmd} numba threads {numba.get_num_threads()}")
    rel = [float(v) for v in a.rel.split(",")] if a.rel else None
    if a.cmd == "prep":
        prep(a.task, a.split, a.call, a.fold, a.sub or None)
    elif a.cmd == "en":
        en(a.tag, old=a.old, new=not a.nonew, cov=a.cov, ref=a.ref, rel=rel, n_cd=a.ncd)
    elif a.cmd == "ridge":
        ridge(a.tag, old=a.old, hybrid=not a.nochol, chol=a.chol, evd=a.evd)
    elif a.cmd == "scale":
        scale_test(a.tag, [float(v) for v in a.scales.split(",")], rel=rel, old=not a.nonew)
    log(f"done peak {PEAK[0]:.2f} GB")


if __name__ == "__main__":
    main()
