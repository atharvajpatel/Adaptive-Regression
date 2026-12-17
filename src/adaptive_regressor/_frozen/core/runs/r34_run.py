r"""R34: rule depth sweep (S1) and order-split oracle (S2) for the CatBoost leaf-rule member (arm C of R33-AB).

PREREG: runs/logs/r34/PREREG.md. CatBoost is a rule-discovery step only. It is fitted on training rows only (fixed
iterations, no early stopping, no eval set). Every new column is an explicit rule equation (numpy interval tests);
each is checked against its solver prediction. Dev-test labels are never read here (unit inputs are label-free).

Arm C (as R33): ridge on the CatBoost leaf indicators, penalty lam_R from the grid T_g x logspace(-4, 3, 15)
(T_g = number of trees in the group), chosen by inner CV over the frozen folds with the rules RE-EXTRACTED in each
inner fold (new CatBoost fit). Then CatBoost and the ridge are refit on the outer training rows.
Solver: dual (R33 BlockRidge / final_fit, one eigh per inner fold) or primal (r34_rules.PrimalPath) when the unique
rule count p < n / 2. The two forms give the same model (test_r34.py).

Variants:
  s1_d<k>      arm C at CatBoost depth k (S1)
  s1rand_d<k>  arm E_C at depth k: matched random trees (r33AB_rules.random_trees), same nesting (S1 control)
  s1perm_d<k>  arm C at depth k on permuted dev-train labels (S1 null)
  s2           depth 6; ridge on rule groups by tree order (o1: order 1 trees, o12: order <= 2, o3p: order >= 3);
               plus the exact Hoeffding split of the fitted CatBoost function under the product of the training
               marginals (H0..H3p) and its syntactic split by tree order (S1..S3p). Diagnostic oracle only.
  s2x          as s2, plus group "all" (= arm C at depth 6), for tasks without an R33 arm C column
  s2perm       s2 on permuted dev-train labels (S2 null)

Usage:
  python runs/r34_run.py unit --task houses --split d0_0 --variant s1_d2 [--sub N]
  python runs/r34_run.py run [--queue default]       # resumable queue; RUN_DONE at the end
"""
from __future__ import annotations

import argparse
import hashlib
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
import r34_rules as Q  # noqa: E402

OUT = os.environ.get("R34_OUT", os.path.join(HERE, "logs", "r34"))
RES = os.path.join(OUT, "results.jsonl")
UNITS_AB = os.path.join(HERE, "logs", "r33", "AB", "units")
UNITS_B = os.path.join(HERE, "logs", "r33", "B", "units")
HOUSES = ("d0_0", "d0_1", "d0_2", "d1_0", "d1_1", "d1_2")
ITERS = 1000
LAMR_REL = np.logspace(-4, 3, 15)            # x T_g
PERM_SEED = 20261203                         # the R33 permutation
RAND_SEED = 3303                             # the R33 random-tree seed base
PRIMAL_FRAC = 0.5                            # primal path when p_unique < PRIMAL_FRAC x n
NMAX_DUAL = int(os.environ.get("R34_NMAX_DUAL", 12000))   # dual n x n solve skipped above this n (RAM)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha_arr(a):
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 30
    except Exception:  # noqa: BLE001
        return float("nan")


_PEAK = [0.0]


def _rss_watch():
    import threading

    def loop():
        while True:
            _PEAK[0] = max(_PEAK[0], rss_gb())
            time.sleep(0.5)
    threading.Thread(target=loop, daemon=True).start()


# ================================================================================================ inputs
def load_unit(task, sp):
    """Label-free unit input: X, Xt (float), dev-train y, fold ids. houses: R33-AB units; others: R33-B units (U)."""
    if task == "houses":
        u = np.load(os.path.join(UNITS_AB, f"houses_{sp}.npz"), allow_pickle=True)
        assert str(u["y_sha"]) == sha_arr(u["y"])
        return dict(X=np.asarray(u["X"], float), Xt=np.asarray(u["Xt"], float), y=np.asarray(u["y"], float),
                    fid=np.asarray(u["fid"]), feats=[str(v) for v in u["feats"]], y_sha=str(u["y_sha"]))
    u = np.load(os.path.join(UNITS_B, f"d2__{task}__{sp}.npz"), allow_pickle=True)
    assert str(u["y_sha"]) == sha_arr(u["y"])
    X = np.asarray(u["U"], float)
    return dict(X=X, Xt=np.asarray(u["Ut"], float), y=np.asarray(u["y"], float), fid=np.asarray(u["fid"]),
                feats=[f"u{j}" for j in range(X.shape[1])], y_sha=str(u["y_sha"]))


def variant_cfg(v):
    """(depth, groups, dictionary, permuted, hoeffding columns)."""
    if v.startswith("s1_d"):
        return int(v[4:]), ("C",), "cb", False, False
    if v.startswith("s1rand_d"):
        return int(v[8:]), ("E_C",), "rand", False, False
    if v.startswith("s1perm_d"):
        return int(v[8:]), ("C",), "cb", True, False
    if v == "s2":
        return 6, ("o1", "o12", "o3p"), "cb", False, True
    if v == "s2x":
        return 6, ("o1", "o12", "o3p", "all"), "cb", False, True
    if v == "s2perm":
        return 6, ("o1", "o12", "o3p"), "cb", True, True
    raise ValueError(v)


def group_sel(g, orders):
    if g in ("C", "E_C", "all"):
        return np.arange(len(orders))
    if g == "o1":
        return np.flatnonzero(orders == 1)
    if g == "o12":
        return np.flatnonzero(orders <= 2)
    if g == "o3p":
        return np.flatnonzero(orders >= 3)
    raise ValueError(g)


# ================================================================================================ ridge per group
def _n_unique(trees):
    return len(R.rule_ids(trees)[1]) if trees else 0


def path_sse(trees, Xa, ya, Xb, yb, nl, tim):
    """Validation SSE over the lam_R grid for the ridge on the leaf indicators of `trees`. Returns (sse, info)."""
    Tg = len(trees)
    if Tg == 0:
        return np.full(len(LAMR_REL), float(((yb - ya.mean()) ** 2).sum())), dict(T=0, p=0, form="empty")
    lams = Tg * LAMR_REL
    p = _n_unique(trees)
    t1 = time.time()
    if p < PRIMAL_FRAC * len(ya):
        Za, (Zb,), _, _ = Q.unique_design(trees, Xa, [Xb])
        tim["kernel"] += time.time() - t1
        t1 = time.time()
        Pp = Q.PrimalPath(Za, ya, Zb).predict_path(lams)
        form = "primal"
    else:
        if len(ya) > NMAX_DUAL:
            return None, dict(T=Tg, p=p, form="skipped_dual")
        La, Lb = R.route(trees, Xa), R.route(trees, Xb)
        K = R.leaf_kernel(La, La, nl)
        Kv = R.leaf_kernel(Lb, La, nl)
        tim["kernel"] += time.time() - t1
        t1 = time.time()
        br = R.BlockRidge(K, ya, Kv)
        del K, Kv
        Pp = br.predict_path(lams, [np.inf])[:, 0, :]
        del br
        form = "dual"
    tim["solve"] += time.time() - t1
    return ((Pp - yb[None, :]) ** 2).sum(1), dict(T=Tg, p=p, form=form)


def final_group(trees, Xa, ya, Xb, lr, nl, tim):
    """Final fit of one group at lam_R = lr. Returns val prediction, (rules, coef, b0), check record."""
    Tg = len(trees)
    if Tg == 0:
        return np.full(len(Xb), ya.mean()), ([], np.zeros(0), float(ya.mean())), dict(form="empty", export_maxabs=0.0)
    p = _n_unique(trees)
    t1 = time.time()
    if p < PRIMAL_FRAC * len(ya):
        Za, (Zb,), rules, k = Q.unique_design(trees, Xa, [Xb])
        pv, mod = Q.primal_final(Za, ya, Zb, lr, k)
        coef, b0, form = mod["coef"], mod["b0"], "primal"
        rec = dict(form=form)
    else:
        if len(ya) > NMAX_DUAL:
            return None, None, dict(form="skipped_dual")
        La, Lb = R.route(trees, Xa), R.route(trees, Xb)
        K = R.leaf_kernel(La, La, nl)
        Kv = R.leaf_kernel(Lb, La, nl)
        pv, mod = R.final_fit(K, ya, Kv, lr, L=La, n_leaves=nl)
        del K, Kv
        pe = R.predict_export(mod, trees, Xb)
        rules, coef = R.merge_rules(mod, trees)
        b0, form = mod["b0"], "dual"
        rec = dict(form=form, tree_export_maxabs=float(np.max(np.abs(pe - pv))), tele=mod.get("tele"))
    pm = R.predict_merged(dict(b0=b0), rules, coef, Xb)
    rec.update(export_maxabs=float(np.max(np.abs(pm - pv))), T=Tg, p=len(rules), lam_R=float(lr))
    tim["final"] += time.time() - t1
    return pv, (rules, np.asarray(coef, float), float(b0)), rec


# ================================================================================================ one outer call
def run_call(U, y, tr_rows, Xtg, variant, tim, full=False):
    depth, groups, dic, _, hoeff = variant_cfg(variant)
    X, fid = U["X"], U["fid"]
    nl = 2 ** depth
    folds = np.unique(fid[tr_rows])
    sse = {g: 0.0 for g in groups}
    inner = []
    for j in folds:
        t0 = time.time()
        itr = tr_rows[fid[tr_rows] != j]
        iva = tr_rows[fid[tr_rows] == j]
        m = R.cb_fit(X[itr], y[itr], depth=depth, iterations=ITERS, seed=0, threads=THREADS)
        P = R.parse_cb(m)
        del m
        tim["cb_fit"] += time.time() - t0
        trees = P["trees"]
        if dic == "rand":
            trees = R.random_trees(trees, X[itr], seed=RAND_SEED + 7 * int(j))
        orders = Q.tree_orders(trees)
        rec = dict(fold=int(j), n_tr=len(itr), order_trees=np.bincount(orders, minlength=depth + 1).tolist())
        for g in groups:
            sel = group_sel(g, orders)
            e, info = path_sse([trees[t] for t in sel], X[itr], y[itr], X[iva], y[iva], nl, tim)
            if e is None:
                sse[g] = None
            elif sse[g] is not None:
                sse[g] = sse[g] + e
            rec[g] = info
        inner.append(rec)
        log(f"    inner fold {j}: n_tr {len(itr)} {time.time() - t0:.1f}s rss {rss_gb():.2f}GB "
            f"{json.dumps({g: (rec[g]['T'], rec[g]['p'], rec[g]['form']) for g in groups})}")
    sel = {}
    for g in groups:
        if sse[g] is None:
            sel[g] = dict(skipped=True)
            continue
        i = int(np.argmin(sse[g]))
        sel[g] = dict(iR=i, edge_R=i in (0, len(LAMR_REL) - 1), top_edge=i == len(LAMR_REL) - 1,
                      cv_rmse=float(np.sqrt(sse[g][i] / len(tr_rows))))
    # ---- final fits on all training rows
    t0 = time.time()
    Xtr, ytr = X[tr_rows], y[tr_rows]
    m = R.cb_fit(Xtr, ytr, depth=depth, iterations=ITERS, seed=0, threads=THREADS)
    P = R.parse_cb(m)
    tim["cb_fit"] += time.time() - t0
    cb_pred = m.predict(np.asarray(Xtg, np.float32))
    cb_rec, Ltg = R.cb_reconstruct(P, Xtg)
    li = m.calc_leaf_indexes(np.asarray(Xtg, np.float32))
    chk = dict(cb_recon_maxabs=float(np.max(np.abs(cb_rec - cb_pred))), route_mismatch=int((li != Ltg).sum()))
    del m
    trees = P["trees"]
    if dic == "rand":
        trees = R.random_trees(trees, Xtr, seed=RAND_SEED + 1000)
    orders = Q.tree_orders(trees)
    chk["order_trees"] = np.bincount(orders, minlength=depth + 1).tolist()
    preds, models = {"CBown": cb_pred}, {}
    for g in groups:
        if sel[g].get("skipped"):
            continue
        tg = [trees[t] for t in group_sel(g, orders)]
        lr = (len(tg) or 1) * LAMR_REL[sel[g]["iR"]]
        pv, mod, rec = final_group(tg, Xtr, ytr, Xtg, lr, nl, tim)
        if pv is None:
            sel[g]["skipped"] = True
            continue
        preds[g] = pv
        models[g] = mod
        chk[g] = rec
    if hoeff:                                   # exact Hoeffding split of the CatBoost function (oracle columns)
        t1 = time.time()
        rules, coef = Q.cb_leaf_rules(P)
        ra = Q.rule_arrays(rules, coef, Xtr, dmax=depth)
        T, Sy = Q.hoeffding_totals(ra, Xtg)
        b = P["bias"]
        chk["hoeff_maxabs"] = float(np.max(np.abs(b + T.sum(1) - cb_pred)))
        chk["synt_maxabs"] = float(np.max(np.abs(b + Sy.sum(1) - cb_pred)))
        preds.update(H0=b + T[:, 0], H1=T[:, 1], H2=T[:, 2], H3p=T[:, 3:].sum(1),
                     S1=Sy[:, 1], S2=Sy[:, 2], S3p=Sy[:, 3:].sum(1))
        cov, var = Q.order_var_shares(T[:, 1:])
        covs, vars_ = Q.order_var_shares(Sy[:, 1:])
        chk["cb_hoeff_share"] = dict(cov=cov, var=var)
        chk["cb_synt_share"] = dict(cov=covs, var=vars_)
        tim["hoeff"] += time.time() - t1
    if full:                                    # interpretability record of the dev-test models
        t1 = time.time()
        rec = {}
        for g, (rules, coef, b0) in models.items():
            if not len(rules):
                continue
            s = Q.rule_summary(rules, coef, Xtr)
            ra = Q.rule_arrays(rules, coef, Xtr, dmax=depth)
            T, Sy = Q.hoeffding_totals(ra, Xtg)
            s["hoeff_maxabs"] = float(np.max(np.abs(b0 + T.sum(1) - preds[g])))
            cov, var = Q.order_var_shares(T[:, 1:])
            covs, vars_ = Q.order_var_shares(Sy[:, 1:])
            s.update(hoeff_cov=cov, hoeff_var=var, synt_cov=covs, synt_var=vars_,
                     top=R.top_rules(rules, coef, U["feats"], Xtr, k=10))
            rec[g] = s
        chk["full_models"] = rec
        tim["summary"] += time.time() - t1
    return preds, dict(sel=sel, chk=chk, inner=inner)


# ================================================================================================ one unit
def run_unit(task, sp, variant, sub=None):
    t_unit = time.time()
    U = load_unit(task, sp)
    _, _, _, perm, _ = variant_cfg(variant)
    y = U["y"].copy()
    if perm:
        y = y[np.random.default_rng(PERM_SEED).permutation(len(y))]
    if sub:                                                     # smoke: row subsample (keeps fold ids)
        rs = np.sort(np.random.default_rng(0).choice(len(y), sub, replace=False))
        U = dict(U, X=U["X"][rs], fid=U["fid"][rs], Xt=U["Xt"][: sub // 2])
        y = y[rs]
    tag = variant + (f"_sub{sub}" if sub else "")
    cdir = os.path.join(OUT, "calls", tag, f"{task}_{sp}")
    os.makedirs(cdir, exist_ok=True)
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
            tim = dict(cb_fit=0.0, kernel=0.0, solve=0.0, final=0.0, hoeff=0.0, summary=0.0)
            t0 = time.time()
            if c == "full":
                tr, Xtg = np.arange(n), U["Xt"]
            else:
                tr, Xtg = np.flatnonzero(fid != c), U["X"][fid == c]
                assert not np.intersect1d(tr, np.flatnonzero(fid == c)).size, "train / target rows overlap"
            pr, meta = run_call(U, y, tr, Xtg, variant, tim, full=(c == "full"))
            for k, v in pr.items():
                assert np.isfinite(v).all(), f"non-finite column {k}"
            meta.update(call=str(c), sec=time.time() - t0, tim=tim, rss_gb=rss_gb(), rss_peak=_PEAK[0], n_tr=len(tr))
            np.savez(f, **{f"p_{k}": v for k, v in pr.items()})
            json.dump(meta, open(f.replace(".npz", ".json"), "w"), default=float)
            with open(RES, "a") as fh:
                fh.write(json.dumps(dict(unit=f"{task}_{sp}|{tag}", call=str(c), sec=meta["sec"], tim=tim,
                                         rss_gb=meta["rss_gb"], rss_peak=_PEAK[0], sel=meta["sel"],
                                         chk={k: v for k, v in meta["chk"].items() if k != "full_models"}),
                                    default=float) + "\n")
            log(f"  call {c}: {meta['sec']:.0f}s tim {json.dumps({k: round(v, 1) for k, v in tim.items()})} "
                f"sel {json.dumps({g: s.get('iR') for g, s in meta['sel'].items()})} "
                f"cbrec {meta['chk']['cb_recon_maxabs']:.1e} route_mis {meta['chk']['route_mismatch']} "
                f"exp {json.dumps({g: v['export_maxabs'] for g, v in meta['chk'].items() if isinstance(v, dict) and 'export_maxabs' in v})} "
                f"peak {_PEAK[0]:.2f}GB")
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
    log(f"UNIT_DONE {task}_{sp} {tag} {time.time() - t_unit:.0f}s peak {_PEAK[0]:.2f}GB")


def default_queue():
    Q_ = []
    Q_ += [("s1_d2", "houses", s) for s in HOUSES]
    Q_ += [("s1_d1", "houses", s) for s in HOUSES]           # S2 arm b*: order-1 rules (additive CatBoost)
    Q_ += [("s1_d4", "houses", s) for s in HOUSES]
    Q_ += [("s2", "houses", s) for s in HOUSES]
    Q_ += [("s1perm_d2", "houses", s) for s in ("d0_0", "d1_0")]
    Q_ += [("s1perm_d4", "houses", s) for s in ("d0_0", "d1_0")]
    Q_ += [("s2perm", "houses", s) for s in ("d0_0",)]
    Q_ += [("s1_d3", "houses", s) for s in HOUSES]
    Q_ += [("s1rand_d2", "houses", s) for s in ("d0_0", "d1_0", "d1_1")]
    Q_ += [("s1rand_d4", "houses", s) for s in ("d0_0", "d1_0", "d1_1")]
    Q_ += [("s2x", "diamonds", s) for s in ("d2_0", "d2_1", "d2_2")]
    Q_ += [("s2x", "superconductivity", s) for s in ("d2_0", "d2_1", "d2_2")]
    return Q_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("unit", "run"))
    ap.add_argument("--task", default="houses")
    ap.add_argument("--split", default="d0_0")
    ap.add_argument("--variant", default="s1_d2")
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list of variants to run from the default queue")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    _rss_watch()
    log(f"start {a.cmd} threads {THREADS} lease {os.environ.get('LEASE_ID')} eigh {os.environ.get('R33AB_EIGH', 'evr')}")
    if a.cmd == "unit":
        run_unit(a.task, a.split, a.variant, a.sub or None)
        return
    only = set(x for x in a.only.split(",") if x)
    if only == {"s2x"} and not os.path.exists(os.path.join(OUT, "S4", "s4.log")):
        # S4 (conditional; PREREG) runs before the optional extra tasks, inside the same lease.
        import subprocess
        os.makedirs(os.path.join(OUT, "S4"), exist_ok=True)
        log("S4 hook: start runs/r34_s4.py")
        with open(os.path.join(OUT, "S4", "s4.log"), "a") as fh:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "r34_s4.py")], stdout=fh, stderr=subprocess.STDOUT)
        log(f"S4 hook: exit {rc}")
    for v, t, sp in default_queue():
        if only and v not in only:
            continue
        if os.path.exists(os.path.join(OUT, "cols", v, f"{t}_{sp}.npz")):
            log("skip done", v, t, sp)
            continue
        if os.path.exists(os.path.join(OUT, "STOP")):
            log("STOP file found; queue ends")
            break
        try:
            run_unit(t, sp, v)
        except MemoryError as exc:
            log(f"UNIT_OOM {t}_{sp} {v} {exc!r}; queue ends (no restart)")
            break
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            log(f"UNIT_FAIL {t}_{sp} {v} {exc!r}")
    log("RUN_DONE")


if __name__ == "__main__":
    main()
