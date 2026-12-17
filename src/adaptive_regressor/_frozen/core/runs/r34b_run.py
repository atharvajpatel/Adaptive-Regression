r"""R34b: rule-member pilots with the fast solvers (runs/r34b_solvers.py). PREREG: runs/logs/r34b/PREREG.md.

CatBoost is a rule-discovery step only: it is fitted on training rows only (default, 1000 iterations, no eval set).
Each new column is an explicit rule model; its subset export (interval tests) is checked against the solver.
Dev-test labels are never read here (unit inputs are label-free; the same loaders as r34_run.py).

Arms (each gives separate stack-member columns):
  en      elastic net (l1_ratio 0.5) on the binary unique rules (R33 C_en design). Grid alpha_max x EN_REL.
          Columns: en_<i> (fixed path point i, no selection) and en_sel (point chosen by inner CV, nested).
  sgl     sparse-group lasso, groups = feature subsets of the rules, tau 0.5, weights sqrt(group size).
          Columns: sgl_<i> and sgl_sel.
  ridge   arm C ridge (sqrt(k) design, lam_R = T x logspace(-4, 3, 15)), PCG. Column: ridge_sel.

Variants (houses: R33-AB units; other tasks: R33-B d2 units):
  c_d<k>        arms en + sgl at CatBoost depth k  (task C)
  cperm_d<k>    as c_d<k> on permuted dev-train labels (null), arms en only
  crand_d<k>    matched random trees (r33AB_rules.random_trees), arm en only (random-rule control)
  x_d<k>        arms ridge + en (task D)
  xperm_d<k>    as x_d<k> on permuted labels (null)
  verify        equivalence check against stored R33 / R34 columns (full call of houses d0_0)

Usage:
  python runs/r34b_run.py unit --task houses --split d0_0 --variant c_d4 [--sub N]
  python runs/r34b_run.py queue --name C       # resumable queue; QUEUE_DONE in the log
  python runs/r34b_run.py verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "integration", "tabarena_har_final"), HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
THREADS = int(os.environ.get("LEASE_THREADS", 4))
try:
    import numba
    numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))
except Exception:  # noqa: BLE001
    pass
import r33AB_rules as R  # noqa: E402
import r34_run as RR  # noqa: E402  (load_unit, seeds; not edited)
import r34b_solvers as V  # noqa: E402

OUT = os.path.join(HERE, "logs", "r34b")
RES = os.path.join(OUT, "results.jsonl")
ITERS = 1000
EN_L1 = 0.5
EN_REL = np.logspace(-0.5, -3.0, 6)           # x alpha_max; the R33 grid logspace(-0.5, -4, 8) minus its last 2 points
SGL_TAU = 0.5
SGL_REL = np.logspace(-0.5, -3.0, 6)          # x alpha_max (SGL)
LAMR_REL = RR.LAMR_REL                        # x T
STOPF = os.path.join(OUT, "STOP")
BUDGET_GB = float(os.environ.get("R34B_BUDGET_GB", 2.2))   # RAM for the process pool (leased RAM minus main)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def variant_cfg(v):
    """(depth, arms, dictionary, permuted)."""
    kind, d = v.rsplit("_d", 1)
    d = int(d)
    return {"c": (d, ("en", "sgl"), "cb", False), "cperm": (d, ("en",), "cb", True),
            "crand": (d, ("en",), "rand", False), "x": (d, ("ridge", "en"), "cb", False),
            "xperm": (d, ("ridge", "en"), "cb", True)}[kind]


# ================================================================================================ arm fits
NDUAL = int(os.environ.get("R34B_NDUAL", 12000))   # ridge: dual eigh (R33 solver) up to this n, PCG above


def fit_arm(arm, trees, Xa, ya, Xb, tim, only=None):
    """Path predictions on Xb (n_grid, m), plus models (rules, coef, b0) per grid point and telemetry.
    only = grid index: fit that point only (ridge final fit); other rows of P are NaN, mods None."""
    t0 = time.time()
    if arm == "ridge":
        lams = len(trees) * LAMR_REL
        P = np.full((len(lams), len(Xb)), np.nan)
        mods = [None] * len(lams)
        if len(ya) <= NDUAL:                   # exact dual (R33 BlockRidge / final_fit on the slot kernel)
            nl = 2 ** max(len(t["feat"]) for t in trees)
            La, Lb = R.route(trees, Xa), R.route(trees, Xb)
            K, Kv = R.leaf_kernel(La, La, nl), R.leaf_kernel(Lb, La, nl)
            tim["design"] += time.time() - t0
            t0 = time.time()
            if only is None:
                P = R.BlockRidge(K, ya, Kv).predict_path(lams, [np.inf])[:, 0, :]
            else:
                pv, mod = R.final_fit(K, ya, Kv, lams[only], L=La, n_leaves=nl)
                rules, coef = R.merge_rules(mod, trees)
                P[only], mods[only] = pv, (rules, coef, mod["b0"])
            tele = dict(form="dual", n=len(ya))
        else:                                  # PCG primal on the merged sqrt(k) design
            D = V.design(trees, Xa, [Xb], "ridge")
            tim["design"] += time.time() - t0
            t0 = time.time()
            rp = V.RidgePath(D["Za"], ya)
            if only is None:
                G = rp.path(lams, tol=1e-8, maxit=4000)          # inner CV path: capped, relres logged
                P = np.stack([V.predict_lin(D["Zb"][0], g, rp.b0(g)) for g in G])
            else:
                x = None
                for lr in lams[only:][::-1]:   # warm path from the largest lam down to the chosen one
                    x = rp.solve(lr, x, tol=1e-10, maxit=20000)
                P[only] = V.predict_lin(D["Zb"][0], x, rp.b0(x))
                mods[only] = (D["rules"], x * np.sqrt(D["k"]), rp.b0(x))
            tele = dict(form="pcg", its=[t["it"] for t in rp.tele], relres=max(t["relres"] for t in rp.tele),
                        p=D["Za"].shape[1], slots=D["n_slots"])
    elif arm == "en":
        D = V.design(trees, Xa, [Xb], "en")
        tim["design"] += time.time() - t0
        t0 = time.time()
        en = V.ENPath(D["Za"], ya, l1=EN_L1)
        B = en.path(en.alpha_max() * EN_REL)
        P = np.stack([V.predict_lin(D["Zb"][0], b, en.b0(b)) for b in B])
        mods = [(D["rules"], b, en.b0(b)) for b in B]
        tele = dict(nnz=[t["nnz"] for t in en.tele], gap=max(t["gap"] for t in en.tele),
                    passes=[t["passes"] for t in en.tele], p=D["Za"].shape[1])
    elif arm == "sgl":
        D = V.design(trees, Xa, [Xb], "en")
        tim["design"] += time.time() - t0
        t0 = time.time()
        sid, _ = V.subset_ids(D["rules"])
        sg = V.SGLPath(D["Za"], ya, sid, tau=SGL_TAU)
        B = sg.path(sg.alpha_max() * SGL_REL, tol=1e-4, max_pass=150)
        P = np.stack([V.predict_lin(D["Zb"][0], b, sg.b0(b)) for b in B])
        mods = [(D["rules"], b, sg.b0(b)) for b in B]
        tele = dict(nnz=[t["nnz"] for t in sg.tele], groups=[t["groups"] for t in sg.tele],
                    conv=[t["conv"] for t in sg.tele], passes=[t["passes"] for t in sg.tele], G=sg.G)
    else:
        raise ValueError(arm)
    tim[arm] += time.time() - t0
    return P, mods, tele


def _inner_job(arm, trees, Xa, ya, Xb, yb, single=True):
    """Worker: one arm on one inner fold. Returns (val SSE per grid point, telemetry, timers)."""
    if single:
        try:
            import numba as _nb
            _nb.set_num_threads(1)
        except Exception:  # noqa: BLE001
            pass
    tim = dict(design=0.0, ridge=0.0, en=0.0, sgl=0.0)
    P, _, tele = fit_arm(arm, trees, Xa, ya, Xb, tim)
    return ((P - yb[None, :]) ** 2).sum(1), tele, tim


def _final_job(arm, trees, Xa, ya, Xb, only, single=True):
    if single:
        try:
            import numba as _nb
            _nb.set_num_threads(max(1, THREADS // 2))
        except Exception:  # noqa: BLE001
            pass
    tim = dict(design=0.0, ridge=0.0, en=0.0, sgl=0.0)
    P, mods, tele = fit_arm(arm, trees, Xa, ya, Xb, tim, only=only)
    return P, mods, tele, tim


def grid_len(arm):
    return {"ridge": len(LAMR_REL), "en": len(EN_REL), "sgl": len(SGL_REL)}[arm]


# ================================================================================================ one outer call
def run_call(U, y, tr_rows, Xtg, variant, tim, full=False):
    depth, arms, dic, _ = variant_cfg(variant)
    X, fid = U["X"], U["fid"]
    folds = np.unique(fid[tr_rows])
    sse = {a: np.zeros(grid_len(a)) for a in arms}
    inner = []
    jobs = []
    t0 = time.time()
    for j in folds:                            # CatBoost fits first (sequential, all leased threads)
        itr = tr_rows[fid[tr_rows] != j]
        iva = tr_rows[fid[tr_rows] == j]
        assert not np.intersect1d(itr, iva).size
        m = R.cb_fit(X[itr], y[itr], depth=depth, iterations=ITERS, seed=0, threads=THREADS)
        P = R.parse_cb(m)
        del m
        trees = P["trees"]
        if dic == "rand":
            trees = R.random_trees(trees, X[itr], seed=RR.RAND_SEED + 7 * int(j))
        for a in arms:
            jobs.append((int(j), a, trees, itr, iva))
    tim["cb_fit"] += time.time() - t0
    t0 = time.time()
    par = [jb for jb in jobs if jb[1] != "ridge"]
    seq = [jb for jb in jobs if jb[1] == "ridge"]  # dual eigh uses BLAS threads: no process pool
    res, nj = {}, 1
    if par:
        from joblib import Parallel, delayed
        est = len(tr_rows) * len(jobs[0][2]) * 40 / 1e9 + 0.25           # GB per worker (design build peak)
        nj = max(1, min(THREADS, len(par), int(BUDGET_GB / est)))
        out = Parallel(n_jobs=nj, backend="loky")(
            delayed(_inner_job)(a, tr_, X[i1], y[i1], X[i2], y[i2]) for (_, a, tr_, i1, i2) in par)
        for jb, o in zip(par, out):
            res[(jb[0], jb[1])] = o
    for (j, a, tr_, i1, i2) in seq:
        res[(j, a)] = _inner_job(a, tr_, X[i1], y[i1], X[i2], y[i2], single=False)
    for j in folds:
        rec = dict(fold=int(j))
        for a in arms:
            e, tele, tm = res[(int(j), a)]
            sse[a] += e
            rec[a] = tele
            for k, v in tm.items():
                tim[k] += v / (nj if a != "ridge" and par else 1)   # wall-share estimate
        inner.append(rec)
    log(f"    inner folds: {len(folds)} x {list(arms)} {time.time() - t0:.1f}s rss {RR.rss_gb():.2f}GB")
    sel = {a: dict(i=int(np.argmin(sse[a])), edge=int(np.argmin(sse[a])) in (0, grid_len(a) - 1),
                   cv_rmse=float(np.sqrt(sse[a].min() / len(tr_rows))), sse=sse[a].tolist()) for a in arms}
    # ---- final fits on all training rows
    t0 = time.time()
    Xtr, ytr = X[tr_rows], y[tr_rows]
    m = R.cb_fit(Xtr, ytr, depth=depth, iterations=ITERS, seed=0, threads=THREADS)
    P = R.parse_cb(m)
    tim["cb_fit"] += time.time() - t0
    cb_pred = m.predict(np.asarray(Xtg, np.float32))
    cb_rec, _ = R.cb_reconstruct(P, Xtg)
    chk = dict(cb_recon_maxabs=float(np.max(np.abs(cb_rec - cb_pred))))
    del m
    trees = P["trees"]
    if dic == "rand":
        trees = R.random_trees(trees, Xtr, seed=RR.RAND_SEED + 1000)
    preds = {"CBown": cb_pred}
    path = {}
    feats = U["feats"]
    fin = {}
    par = [a for a in arms if a != "ridge"]
    if len(par) > 1:
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=len(par), backend="loky")(delayed(_final_job)(a, trees, Xtr, ytr, Xtg, None) for a in par)
        fin.update(zip(par, out))
    for a in arms:
        if a not in fin:
            fin[a] = _final_job(a, trees, Xtr, ytr, Xtg, sel[a]["i"] if a == "ridge" else None, single=False)
    for a in arms:
        Pp, mods, tele, tm = fin[a]
        for k, v in tm.items():
            tim[k] += v
        chk[a] = dict(tele=tele)
        rows = []
        for i in range(len(Pp)):
            if mods[i] is None:
                continue
            if a != "ridge":
                preds[f"{a}_{i}"] = Pp[i]
            t1 = time.time()
            sm = V.SubsetModel(*mods[i], names=feats)
            pe = sm.predict(Xtg)
            t_inf = time.time() - t1
            s = sm.summary(Xtr if (full and i == sel[a]["i"]) else None)
            rows.append(dict(i=i, recon_maxabs=float(np.max(np.abs(pe - Pp[i]))), infer_sec=t_inf,
                             **{k: v for k, v in s.items()}))
            if full and i == sel[a]["i"]:
                json.dump(sm.to_json(), open(os.path.join(OUT, "export", f"{U['tag']}_{a}_sel.json"), "w"))
        preds[f"{a}_sel"] = Pp[sel[a]["i"]]
        path[a] = rows
    return preds, dict(sel=sel, chk=chk, inner=inner, path=path)


# ================================================================================================ one unit
def run_unit(task, sp, variant, sub=None):
    t_unit = time.time()
    U = RR.load_unit(task, sp)
    _, _, _, perm = variant_cfg(variant)
    y = U["y"].copy()
    if perm:
        y = y[np.random.default_rng(RR.PERM_SEED).permutation(len(y))]
    if sub:
        rs = np.sort(np.random.default_rng(0).choice(len(y), sub, replace=False))
        U = dict(U, X=U["X"][rs], fid=U["fid"][rs], Xt=U["Xt"][: sub // 2])
        y = y[rs]
    tag = variant + (f"_sub{sub}" if sub else "")
    U["tag"] = f"{task}_{sp}_{tag}"
    cdir = os.path.join(OUT, "calls", tag, f"{task}_{sp}")
    os.makedirs(cdir, exist_ok=True)
    os.makedirs(os.path.join(OUT, "export"), exist_ok=True)
    fid = U["fid"]
    n = len(y)
    calls = [int(k) for k in np.unique(fid)] + ["full"]
    from tqdm import tqdm
    oof, test = {}, None
    for c in tqdm(calls, desc=f"{task}_{sp}/{tag}", file=sys.stdout, mininterval=30):
        f = os.path.join(cdir, f"call_{c}.npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            pr = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
        else:
            tim = dict(cb_fit=0.0, design=0.0, ridge=0.0, en=0.0, sgl=0.0)
            t0 = time.time()
            if c == "full":
                tr, Xtg = np.arange(n), U["Xt"]
            else:
                tr, Xtg = np.flatnonzero(fid != c), U["X"][fid == c]
                assert not np.intersect1d(tr, np.flatnonzero(fid == c)).size, "train / target rows overlap"
            pr, meta = run_call(U, y, tr, Xtg, variant, tim, full=(c == "full"))
            for k, v in pr.items():
                assert np.isfinite(v).all(), f"non-finite column {k}"
            meta.update(call=str(c), sec=time.time() - t0, tim=tim, rss_gb=RR.rss_gb(), rss_peak=RR._PEAK[0],
                        n_tr=len(tr))
            np.savez(f, **{f"p_{k}": v for k, v in pr.items()})
            json.dump(meta, open(f.replace(".npz", ".json"), "w"), default=float)
            with open(RES, "a") as fh:
                fh.write(json.dumps(dict(unit=f"{task}_{sp}|{tag}", call=str(c), sec=meta["sec"], tim=tim,
                                         rss_peak=RR._PEAK[0], sel={a: s["i"] for a, s in meta["sel"].items()},
                                         recon={a: max(r["recon_maxabs"] for r in rows)
                                                for a, rows in meta["path"].items()}), default=float) + "\n")
            log(f"  call {c}: {meta['sec']:.0f}s tim {json.dumps({k: round(v, 1) for k, v in tim.items()})} "
                f"sel {json.dumps({a: s['i'] for a, s in meta['sel'].items()})} "
                f"recon {max(max(r['recon_maxabs'] for r in rows) for rows in meta['path'].values()):.1e} "
                f"peak {RR._PEAK[0]:.2f}GB")
        if c == "full":
            test = pr
        else:
            for k, v in pr.items():
                oof.setdefault(k, np.full(n, np.nan))[fid == c] = v
    for k, v in oof.items():
        assert np.isfinite(v).all(), f"OOF hole {k}"
    cd = os.path.join(OUT, "cols", tag)
    os.makedirs(cd, exist_ok=True)
    np.savez(os.path.join(cd, f"{task}_{sp}.npz"), foldid=fid, y_sha=U["y_sha"] if not sub else "sub",
             **{f"oof_{k}": v for k, v in oof.items()}, **{f"test_{k}": v for k, v in test.items() if k in oof})
    log(f"UNIT_DONE {task}_{sp} {tag} {time.time() - t_unit:.0f}s peak {RR._PEAK[0]:.2f}GB")


# ================================================================================================ verify
def verify():
    """Full call of houses d0_0 (all dev-train rows -> dev-test rows): refit CatBoost (deterministic), then
    (a) R34 s1_d4 ridge at its selected lam vs the stored test_C column; (b) R33 C (d6 ridge) at its selected lam;
    (c) R33 C_en (d6 EN) at its selected alpha. Stored columns are read for predictions only (no labels)."""
    U = RR.load_unit("houses", "d0_0")
    X, y, Xt = U["X"], U["y"], U["Xt"]
    sd = float(np.std(y))
    out = {}
    for name, depth, src, key, kind in (("s1_d4", 4, os.path.join(HERE, "logs", "r34", "cols", "s1_d4", "houses_d0_0.npz"), "test_C", "ridge"),
                                        ("R33_C", 6, os.path.join(HERE, "logs", "r33", "AB", "cols", "real", "d0_0.npz"), "test_C", "ridge"),
                                        ("R33_Cen", 6, os.path.join(HERE, "logs", "r33", "AB", "cols", "en", "d0_0.npz"), "test_C_en", "en")):
        t0 = time.time()
        stored = np.load(src, allow_pickle=True)[key]
        m = R.cb_fit(X, y, depth=depth, iterations=ITERS, seed=0, threads=THREADS)
        P = R.parse_cb(m)
        t_cb = time.time() - t0
        trees = P["trees"]
        t0 = time.time()
        if name == "s1_d4":
            iR = json.load(open(os.path.join(HERE, "logs", "r34", "calls", "s1_d4", "houses_d0_0", "call_full.json")))["sel"]["C"]["iR"]
        elif name == "R33_C":
            iR = json.load(open(os.path.join(HERE, "logs", "r33", "AB", "calls", "real", "d0_0", "call_full.json")))["sel"]["C"]["iR"]
        else:
            iR = json.load(open(os.path.join(HERE, "logs", "r33", "AB", "calls", "en", "d0_0", "call_full.json")))["sel"]["C_en"]["iA"]
        D = V.design(trees, X, [Xt], kind)
        t_des = time.time() - t0
        t0 = time.time()
        if kind == "ridge":
            lr = len(trees) * LAMR_REL[iR]
            rp = V.RidgePath(D["Za"], y)
            g = rp.solve(lr)
            pv = V.predict_lin(D["Zb"][0], g, rp.b0(g))
            sm = V.SubsetModel(D["rules"], g * np.sqrt(D["k"]), rp.b0(g))
            extra = dict(its=rp.tele[-1]["it"], relres=rp.tele[-1]["relres"])
        else:
            en = V.ENPath(D["Za"], y, l1=EN_L1)
            al = en.alpha_max() * np.logspace(-0.5, -4.0, 8)
            B = en.path(al[: iR + 1])                       # warm path down to the selected alpha
            b = B[-1]
            pv = V.predict_lin(D["Zb"][0], b, en.b0(b))
            sm = V.SubsetModel(D["rules"], b, en.b0(b))
            extra = dict(nnz=int((b != 0).sum()), gap=en.tele[-1]["gap"], passes=en.tele[-1]["passes"])
        t_fit = time.time() - t0
        rec = float(np.max(np.abs(sm.predict(Xt) - pv)))
        out[name] = dict(sel=iR, maxabs_vs_stored=float(np.max(np.abs(pv - stored))),
                         rel_sd=float(np.max(np.abs(pv - stored))) / sd,
                         rmse_diff_rel=float(np.sqrt(np.mean((pv - stored) ** 2))) / sd,
                         t_cb=t_cb, t_design=t_des, t_fit=t_fit, export_recon=rec, peak=RR._PEAK[0],
                         p=D["Za"].shape[1], **extra)
        log("VERIFY", name, json.dumps(out[name], default=float))
    json.dump(out, open(os.path.join(OUT, "verify.json"), "w"), indent=1, default=float)
    log("VERIFY_DONE")


# ================================================================================================ queues
HOUSES = RR.HOUSES
QUEUES = {
    "C": [("c_d4", "houses", s) for s in HOUSES] + [("cperm_d4", "houses", "d0_0")],
    "D": [("x_d4", t, "d2_0") for t in ("superconductivity", "miami_housing", "diamonds", "physiochemical_protein",
                                         "wine_quality")]
         + [("xperm_d4", t, "d2_0") for t in ("miami_housing", "superconductivity")],
    "C2": [("cperm_d4", "houses", "d1_0")] + [("crand_d4", "houses", s) for s in ("d0_0", "d1_0")]
          + [("c_d3", "houses", s) for s in HOUSES],
    "D2": [("x_d4", t, "d2_1") for t in ("superconductivity", "miami_housing", "diamonds", "physiochemical_protein",
                                          "wine_quality")],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("unit", "queue", "verify"))
    ap.add_argument("--task", default="houses")
    ap.add_argument("--split", default="d0_0")
    ap.add_argument("--variant", default="c_d4")
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--name", default="C")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    RR._rss_watch()
    log(f"start {a.cmd} threads {THREADS} lease {os.environ.get('LEASE_ID')}")
    if a.cmd == "verify":
        verify()
        return
    if a.cmd == "unit":
        run_unit(a.task, a.split, a.variant, a.sub or None)
        return
    for names in a.name.split(","):
        for v, t, s in QUEUES[names]:
            if os.path.exists(os.path.join(OUT, "cols", v, f"{t}_{s}.npz")):
                log("skip done", v, t, s)
                continue
            if os.path.exists(STOPF):
                log("STOP file found; queue ends")
                break
            try:
                run_unit(t, s, v)
            except MemoryError as exc:
                log(f"UNIT_OOM {t}_{s} {v} {exc!r}; queue ends (no restart)")
                return
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                log(f"UNIT_FAIL {t}_{s} {v} {exc!r}")
    log("QUEUE_DONE")


if __name__ == "__main__":
    main()






