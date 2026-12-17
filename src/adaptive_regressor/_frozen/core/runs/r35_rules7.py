r"""R35 Amendment 7 runner (copy of r35_rules.py `unit`; `select` stays in r35_rules.py).

Changes vs r35_rules.py (Amendment 7, user approved):
  1. Arm E solver: r35_en7.ENFastDSSN (CPU) / r35_en7.gpu_class() (GPU). Same objective, grid and gap rule.
     A point with gap > GAP_TOL is logged as GAP_FAIL and listed in the call json ("gap_fail").
  2. Exact fit reuse inside one unit process: the trees and the full E / R paths of a training row set are kept
     (key = excluded fold ids, variant, label transform, tree seed, solver, threads). Call c fold j and call j
     fold c fit the same rows; the full call fold j fits the rows of the call j final fit. A reused fit only
     predicts the new rows. On resume the cache is empty and the fits are computed again (same result).
     R35_FITCACHE=0 switches the reuse off (test only).
  Outputs (file names, npz keys, json keys) are the r35_rules.py outputs; new json keys: solver7, fit_cache,
  gap_fail, code_sha256_amend7.

Original r35_rules.py text follows.
R35: the rule member as a production action. Arm R (ridge, FROZEN) and arm E (standardized EN, stack-aware).

PREREG: runs/logs/r35/PREREG.md sections 4-5. Regression only. Dev-train rows only; dev-test labels are never read
here (the units are label-free; scoring is runs/r35_score.py).

Rules. CatBoost depth 4, 1000 iterations, seed 0, default otherwise (r33AB_rules.cb_fit), fitted on the training
rows of each fold only. It is a rule proposer: the leaf boxes are parsed (r33AB_rules.parse_cb) and CatBoost is
never called at prediction time. Every prediction is b0 + sum_S F_S(x_S) with interval tests on the boxes.

Arm R (frozen candidate) = r34b x_d4 ridge: sqrt(k) rule design, lam_R = T x logspace(-4, 3, 15), standalone inner
  CV over the call's inner folds (SSE on the inner validation rows). Solvers (r34d, exact): RidgeGPU chol32r on a
  GPU lease (R35_RULE_GPU=1), RidgeDual "hybrid" on the CPU. Final fit on all call training rows at the chosen lam.
Arm E (candidate, on top of R) = EN on the binary unique rules, l1 0.5, standardized penalty
  a1 = alpha_max rel l1, a2 = alpha_max rel (1 - l1) / sd(y_fit) (r34d en_pairs kind "std"), rel = logspace(-0.5,
  -4.0, 8). Solver r34d ENFast (ENFastGPU on a GPU lease), gap_tol 1e-9. The call keeps the inner-fold path
  predictions; the penalty is chosen by STACK-AWARE inner CV in `select` (inner stack SSE on the training rows of
  the call; conditioning set = the frozen Standard library columns + R).
Ties: relative tolerance 1e-6 (TIE); a tie goes to the STRONGER penalty (R: larger lam = higher index; E: larger
  alpha = lower index). Edge selections are flagged.
Controls (same code, same selection rules): rperm (R on permuted labels), rrand (R on matched random trees),
  eperm (E on permuted labels; conditioning set = library + the real R). Permutation: the R33 seed 20261203.
  A control column is always stacked against the REAL labels.

Outputs: runs/logs/r35/rules/<variant>/<task>_<split>/call_<c>.{npz,json} (+ call_full_mods.pkl), DONE.json;
  select: runs/logs/r35/rules/cols/<variant>/<task>_<split>.npz + sel json; export: runs/logs/r35/export/.
Every call json holds the code sha256 (r35_common.code_shas), the solver mode and the solver telemetry.

Usage:
  python runs/r35_rules.py unit --task houses --split d3_0 --variant main [--sub N] [--calls 0,full] [--out DIR]
  python runs/r35_rules.py select --task houses --split d3_0 --variant main
"""
from __future__ import annotations

import os

_NT = os.environ.get("LEASE_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = _NT
if os.environ.get("R35_RULE_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r35_common as RC  # noqa: E402  (sets sys.path for halmodel / harfinal)
import r33AB_rules as R  # noqa: E402
import r34b_solvers as V  # noqa: E402
import r34d_solvers_fast as F  # noqa: E402
import r35_en7 as EN7  # noqa: E402  (Amendment 7 EN solver)
import r34b_run as RB  # noqa: E402  (frozen grids; asserted below)

THREADS = int(_NT)
GPU = os.environ.get("R35_RULE_GPU", "0") == "1"
DEPTH, ITERS = 4, 1000
LAMR_REL = np.logspace(-4, 3, 15)
EN_L1 = 0.5
EN_REL = np.logspace(-0.5, -4.0, 8)
GAP_TOL = 1e-9
EN_KIND = "std"               # PREREG penalty; r35_check.py sets "code" + the r34b grid for the equivalence test
PERM_SEED = 20261203
RAND_SEED = 3303
TIE = RC.TIE
assert np.array_equal(LAMR_REL, RB.LAMR_REL) and ITERS == RB.ITERS and EN_L1 == RB.EN_L1, "grid drift vs r34b"
VARIANTS = {"main": dict(arms=("E12", "E15"), perm=False, rand=False),
            "rperm": dict(arms=("E12",), perm=True, rand=False),
            "rrand": dict(arms=("E12",), perm=False, rand=True),
            "eperm": dict(arms=("E15",), perm=True, rand=False),
            # lead item 2 (REPORTED, not a gate): E with the target in other units (y x 1e-3, y x 1e3)
            "escale_lo": dict(arms=("E15",), perm=False, rand=False, scale=1e-3),
            "escale_hi": dict(arms=("E15",), perm=False, rand=False, scale=1e3)}
NE = len(EN_REL)
FITCACHE = os.environ.get("R35_FITCACHE", "1") != "0"
WS_ADD = 500
NEW_FILES = ("runs/r35_rules7.py", "runs/r35_en7.py")
_CACHE = {}
_Gm = [None]
PEAK = [0.0]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _watch():
    import psutil

    def loop():
        pr = psutil.Process()
        while True:
            try:
                PEAK[0] = max(PEAK[0], pr.memory_info().rss / 2 ** 30)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
    threading.Thread(target=loop, daemon=True).start()


def _vram_peak():
    if not GPU:
        return 0.0
    import torch
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)


def gpu():
    if GPU and _Gm[0] is None:
        import r34d_rules_gpu as Gm
        Gm.setup()
        _Gm[0] = Gm
    return _Gm[0]


# ================================================================================================ selection rules
def pick_lo(scores, tie=TIE):
    """Lowest index within (1 + tie) x min. E: index 0 = largest alpha = strongest penalty."""
    s = np.asarray(scores, float)
    return int(np.flatnonzero(s <= s.min() * (1 + tie))[0])


def pick_hi(scores, tie=TIE):
    """Highest index within (1 + tie) x min. R: lam_R increases with the index, so the highest = strongest."""
    s = np.asarray(scores, float)
    return int(np.flatnonzero(s <= s.min() * (1 + tie))[-1])


# ================================================================================================ arm fits
def ridge_fit(trees, Xa, ya, Xb, tim, key, only=None, cached=None):
    """Ridge path (or the single point `only`) on the sqrt(k) design. Returns (P, model or None, tele, entry).
    cached = an entry of an earlier fit on the same rows (full path): only the predictions on Xb are new."""
    t0 = time.time()
    lams = len(trees) * LAMR_REL
    D = V.design(trees, Xa, [Xb], "ridge")
    if cached is not None:
        G, b0s, tele0 = cached
        tim[key + "_design"] += time.time() - t0
        t0 = time.time()
        P = np.stack([V.predict_lin(D["Zb"][0], g, b0) for g, b0 in zip(G, b0s)])
        tim[key] += time.time() - t0
        return P, None, dict(tele0, cache_hit=True), cached
    La = R.route(trees, Xa)
    nl = 2 ** max(len(t["feat"]) for t in trees)
    tim[key + "_design"] += time.time() - t0
    t0 = time.time()
    ls = lams if only is None else lams[only:only + 1]
    if GPU:
        rd = gpu().RidgeGPU(D["Za"], ya, La, nl)
        G = rd.path_g(ls, mode="chol32r")
        tele = dict(solver="gpu_chol32r", its=rd.tele.get("its"), solve_sec=round(rd.tele.get("solve_sec", 0), 3),
                    vram_peak_gb=round(rd.tele.get("vram_peak_gb", 0), 3))
    else:
        rd = F.RidgeDual(D["Za"], ya, La, nl)
        G = rd.path_g(ls, mode="hybrid", cg_max=300 if only is None else 5000)
        tele = dict(solver="cpu_hybrid", form=rd.tele.get("form"), cg_its=rd.tele.get("cg_its"),
                    chol_sec=round(rd.tele.get("chol_sec", 0), 3), kernel_sec=round(rd.tele.get("kernel_sec", 0), 3))
    # exactness check: relative residual of the primal normal equations Zc^T (yc - Zc g) = lam g
    op = rd.op
    yc = np.asarray(ya, float) - float(np.mean(ya))
    rhs = np.linalg.norm(op.rmv(yc)) + 1e-300
    tele["kkt_rel"] = [float(np.linalg.norm(op.rmv(yc - op.mv(g)) - lr * g) / rhs) for g, lr in zip(G, ls)]
    b0s = [rd.b0(g) for g in G]
    P = np.stack([V.predict_lin(D["Zb"][0], g, b0) for g, b0 in zip(G, b0s)])
    mod = None
    if only is not None:
        mod = (D["rules"], G[0] * np.sqrt(D["k"]), rd.b0(G[0]))
    tele.update(p=int(D["Za"].shape[1]), slots=int(D["n_slots"]), n=len(ya))
    del rd
    tim[key] += time.time() - t0
    return P, mod, tele, (None if only is not None else (G, b0s, dict(tele)))


def en_fit(trees, Xa, ya, Xb, tim, key, cached=None):
    """Standardized EN path (8 points). Returns (P (8, m), models, tele, entry).
    cached = the entry of an earlier fit on the same rows: only the predictions on Xb are new (bitwise reuse)."""
    t0 = time.time()
    D = V.design(trees, Xa, [Xb], "en")
    tim[key + "_design"] += time.time() - t0
    t0 = time.time()
    if cached is not None:
        Bs, b0s, tele0 = cached
        P = np.stack([V.predict_lin(D["Zb"][0], b, b0) for b, b0 in zip(Bs, b0s)])
        mods = [(D["rules"], b, b0) for b, b0 in zip(Bs, b0s)]
        tim[key] += time.time() - t0
        return P, mods, dict(tele0, cache_hit=True), cached
    if GPU:
        import torch
        torch.cuda.empty_cache()                   # free the cached ridge blocks before the EN Gram
        e = EN7.gpu_class()(D["Za"], ya, l1=EN_L1)
    else:
        e = EN7.ENFastDSSN(D["Za"], ya, l1=EN_L1)
    pairs = F.en_pairs(e, EN_REL, EN_KIND)
    Bs = e.path(None, pairs=pairs, gap_tol=GAP_TOL, ws_add=WS_ADD)
    b0s = [e.b0(b) for b in Bs]
    P = np.stack([V.predict_lin(D["Zb"][0], b, b0) for b, b0 in zip(Bs, b0s)])
    mods = [(D["rules"], b, b0) for b, b0 in zip(Bs, b0s)]
    tele = dict(solver=("gpu_" if GPU else "cpu_") + EN7.SOLVER, gaps=[float(t["gap"]) for t in e.tele],
                nnz=[int(t["nnz"]) for t in e.tele], rounds=[int(t["rounds"]) for t in e.tele],
                a1=[float(a) for a, _ in pairs], a2=[float(b) for _, b in pairs],
                alpha_max=float(e.alpha_max()), sd_fit=float(np.sqrt(e.yy / e.n)), p=int(D["Za"].shape[1]),
                sec=[round(t["sec"], 3) for t in e.tele],
                newton=[int(t["newton"]) for t in e.tele], polish=[int(t["polish"]) for t in e.tele],
                fallback=[int(t["fallback"]) for t in e.tele], fb_rounds=[int(t["fb_rounds"]) for t in e.tele],
                max_S=[int(t["max_S"]) for t in e.tele], cpu_chol=[int(t["cpu_chol"]) for t in e.tele],
                ws_sizes=[t["ws_sizes"] for t in e.tele], chol_sec=round(sum(t["chol_sec"] for t in e.tele), 3),
                q_sec=round(sum(t["q_sec"] for t in e.tele), 3), ws_add=WS_ADD, cache_hit=False)
    tele["gap_ok"] = bool(max(tele["gaps"]) <= GAP_TOL)
    if not tele["gap_ok"]:
        log(f"GAP_FAIL {key}: gaps {['%.1e' % g for g in tele['gaps']]} (gap_tol {GAP_TOL})")
    del e
    tim[key] += time.time() - t0
    return P, mods, tele, (Bs, b0s, dict(tele))


def export_err(mod, Xb, pred, sd):
    """max |b0 + sum_S F_S(x) - prediction| / sd(y) of one model on the rows Xb (interval tests only)."""
    sm = V.SubsetModel(*mod)
    return float(np.max(np.abs(sm.predict(Xb) - pred)) / sd) if len(pred) else 0.0


# ================================================================================================ one call
def _ckey(cfg, excl, tree_seed):
    return (tuple(sorted(int(v) for v in excl)), cfg["name"], float(cfg.get("scale", 1.0)), bool(cfg["perm"]),
            tree_seed, "gpu" if GPU else "cpu", THREADS)


def _trees(U, yfit, rows, cfg, excl, rand_seed, tim, tkey, hits):
    """CatBoost trees of the rows (cached by key). rand_seed: the matched random tree seed (rrand) or None."""
    X = U["X"]
    k = _ckey(cfg, excl, rand_seed) + ("trees",)
    if FITCACHE and k in _CACHE:
        hits.append(f"trees{list(k[0])}")
        return _CACHE[k]
    t0 = time.time()
    m = R.cb_fit(X[rows], yfit[rows], depth=DEPTH, iterations=ITERS, seed=0, threads=THREADS)
    trees = R.parse_cb(m)["trees"]
    del m
    if cfg["rand"]:
        trees = R.random_trees(trees, X[rows], seed=rand_seed)
    tim[tkey] += time.time() - t0
    if FITCACHE:
        _CACHE[k] = trees
    return trees


def run_call(U, yfit, tr, Xtg, cfg, tim):
    X, fid = U["X"], U["fid"]
    arms = cfg["arms"]
    allf = set(int(v) for v in np.unique(fid))
    hits = []
    folds = np.unique(fid[tr])
    sse = {"E12": np.zeros(len(LAMR_REL)), "E15": np.zeros(len(EN_REL))}
    inner, tele_in = {}, []
    for j in folds:
        itr, iva = tr[fid[tr] != j], tr[fid[tr] == j]
        assert not np.intersect1d(itr, iva).size, "inner fit / validation rows overlap"
        excl = allf - set(int(v) for v in np.unique(fid[itr]))
        rseed = RAND_SEED + 7 * int(j) if cfg["rand"] else None
        trees = _trees(U, yfit, itr, cfg, excl, rseed, tim, "cb_inner", hits)
        rec = dict(fold=int(j), n_fit=len(itr), n_val=len(iva), T=len(trees))
        if "E12" in arms:
            kR = _ckey(cfg, excl, rseed) + ("E12",)
            Pr, _, te, ent = ridge_fit(trees, X[itr], yfit[itr], X[iva], tim, "E12_inner",
                                       cached=_CACHE.get(kR) if FITCACHE else None)
            if FITCACHE:
                if te.get("cache_hit"):
                    hits.append(f"R{list(kR[0])}")
                else:
                    _CACHE[kR] = ent
            sse["E12"] += ((Pr - yfit[iva][None, :]) ** 2).sum(1)
            rec["E12"] = te
        if "E15" in arms:
            kE = _ckey(cfg, excl, rseed) + ("E15",)
            Pe, _, te, ent = en_fit(trees, X[itr], yfit[itr], X[iva], tim, "E15_inner",
                                    cached=_CACHE.get(kE) if FITCACHE else None)
            if FITCACHE:
                if te.get("cache_hit"):
                    hits.append(f"E{list(kE[0])}")
                else:
                    _CACHE[kE] = ent
            sse["E15"] += ((Pe - yfit[iva][None, :]) ** 2).sum(1)
            inner[f"idx_{j}"] = iva
            inner[f"P_{j}"] = Pe
            rec["E15"] = te
        tele_in.append(rec)
    sel = {}
    if "E12" in arms:
        i = pick_hi(sse["E12"])
        sel["E12"] = dict(i=i, edge=i in (0, len(LAMR_REL) - 1), i_argmin=int(np.argmin(sse["E12"])),
                        cv_rmse=float(np.sqrt(sse["E12"].min() / len(tr))), sse=sse["E12"].tolist())
    if "E15" in arms:                               # standalone choice: reference only (E uses `select`)
        i = pick_lo(sse["E15"])
        sel["E15_alone"] = dict(i=i, edge=i in (0, len(EN_REL) - 1), i_argmin=int(np.argmin(sse["E15"])),
                              sse=sse["E15"].tolist())
    excl = allf - set(int(v) for v in np.unique(fid[tr]))
    rseed = RAND_SEED + 1000 if cfg["rand"] else None
    trees = _trees(U, yfit, tr, cfg, excl, rseed, tim, "cb_final", hits)
    preds, mods, tele_fin, exp = {}, {}, {}, {}
    sd = float(np.std(yfit[tr]))
    if "E12" in arms:
        Pr, mod, te, _ = ridge_fit(trees, X[tr], yfit[tr], Xtg, tim, "E12_final", only=sel["E12"]["i"])
        preds["E12"] = Pr[0]
        mods["E12"] = mod
        tele_fin["E12"] = te
        t0 = time.time()
        exp["E12"] = export_err(mod, Xtg, Pr[0], sd)
        tim["export"] += time.time() - t0
    if "E15" in arms:
        kE = _ckey(cfg, excl, rseed) + ("E15",)
        Pe, ms, te, ent = en_fit(trees, X[tr], yfit[tr], Xtg, tim, "E15_final",
                                 cached=_CACHE.get(kE) if FITCACHE else None)
        if FITCACHE:
            if te.get("cache_hit"):
                hits.append(f"E{list(kE[0])}")
            else:
                _CACHE[kE] = ent
        for i in range(len(EN_REL)):
            preds[f"E15_{i}"] = Pe[i]
        mods["E15"] = ms
        tele_fin["E15"] = te
        t0 = time.time()
        exp["E15"] = [export_err(ms[i], Xtg, Pe[i], sd) for i in range(len(EN_REL))]
        tim["export"] += time.time() - t0
    gap_fail = [f"inner{r['fold']}:{i}" for r in tele_in if "E15" in r for i, g in enumerate(r["E15"]["gaps"])
                if g > GAP_TOL]
    if "E15" in tele_fin:
        gap_fail += [f"final:{i}" for i, g in enumerate(tele_fin["E15"]["gaps"]) if g > GAP_TOL]
    return preds, inner, mods, dict(sel=sel, tele_inner=tele_in, tele_final=tele_fin, export_err_sd=exp, T=len(trees),
                                    fit_cache=dict(on=FITCACHE, hits=hits), gap_fail=gap_fail)


# ================================================================================================ one unit
def unit_dir(variant, task, sp, out=None):
    return os.path.join(out or RC.RULES, variant, f"{task}_{sp}")


def fit_labels(U, cfg):
    y = U["y"]
    y = y * float(cfg.get("scale", 1.0))
    return y[np.random.default_rng(PERM_SEED).permutation(len(y))] if cfg["perm"] else y.copy()


def run_unit(task, sp, variant, sub=None, calls=None, out=None):
    t_unit = time.time()
    cfg = dict(VARIANTS[variant], name=variant)
    _CACHE.clear()
    U = RC.load_unit(task, sp)
    if sub:
        rs = np.sort(np.random.default_rng(0).choice(len(U["y"]), sub, replace=False))
        U = dict(U, X=U["X"][rs], y=U["y"][rs], fid=U["fid"][rs], Xt=U["Xt"][: max(50, sub // 2)])
    yfit = fit_labels(U, cfg)
    fid, n = U["fid"], len(U["y"])
    cdir = unit_dir(variant, task, sp, out)
    os.makedirs(cdir, exist_ok=True)
    shas = RC.code_shas()
    shas7 = {f: RC.sha_file(os.path.join(RC.ROOT, f)) for f in NEW_FILES}
    shas.update(shas7)
    n_gap_fail = 0
    allc = [int(k) for k in np.unique(fid)] + ["full"]
    calls = allc if calls is None else calls
    from tqdm import tqdm
    for c in tqdm(calls, desc=f"{task}_{sp}/{variant}", file=sys.stdout, mininterval=60):
        f = os.path.join(cdir, f"call_{c}.json")
        if os.path.exists(f):
            continue
        tim = {k: 0.0 for k in ("cb_inner", "E12_inner", "E12_inner_design", "E15_inner", "E15_inner_design", "cb_final",
                                "E12_final", "E12_final_design", "E15_final", "E15_final_design", "export")}
        t0 = time.time()
        if c == "full":
            tr, Xtg = np.arange(n), U["Xt"]
        else:
            tr, Xtg = np.flatnonzero(fid != c), U["X"][fid == c]
            assert not np.intersect1d(tr, np.flatnonzero(fid == c)).size, "train / target rows overlap"
            assert (fid[tr] != c).all()
        preds, inner, mods, meta = run_call(U, yfit, tr, Xtg, cfg, tim)
        for k, v in preds.items():
            assert np.isfinite(v).all(), f"non-finite {k}"
        meta.update(task=task, split=sp, variant=variant, call=str(c), sec=time.time() - t0, tim=tim, n_tr=len(tr),
                    n_target=len(Xtg), threads=THREADS, gpu=GPU, lease=os.environ.get("LEASE_ID"),
                    rss_peak_gb=round(PEAK[0], 3), code_sha256=shas, scale=cfg.get("scale", 1.0),
                    vram_peak_gb=_vram_peak(), sub=sub, perm_seed=PERM_SEED if cfg["perm"] else None,
                    rand_seed=RAND_SEED if cfg["rand"] else None, tie=TIE, gap_tol=GAP_TOL,
                    grids=dict(lamr_rel=LAMR_REL.tolist(), en_rel=EN_REL.tolist(), en_l1=EN_L1, penalty="std"),
                    solver7=dict(name=EN7.SOLVER, ws_add=WS_ADD, gpu=GPU), code_sha256_amend7=shas7, amendment=7)
        if meta["gap_fail"]:
            n_gap_fail += len(meta["gap_fail"])
            log(f"GAP_FAIL {task}_{sp}/{variant} call {c}: {meta['gap_fail']}")
        if c == "full":
            with open(os.path.join(cdir, "call_full_mods.pkl.tmp"), "wb") as fh:
                pickle.dump(mods, fh, protocol=4)
            os.replace(os.path.join(cdir, "call_full_mods.pkl.tmp"), os.path.join(cdir, "call_full_mods.pkl"))
        tmp = os.path.join(cdir, f"call_{c}.tmp.npz")
        np.savez(tmp, **{f"p_{k}": v for k, v in preds.items()}, **inner)
        os.replace(tmp, os.path.join(cdir, f"call_{c}.npz"))
        RC.atomic_json(f, meta)                    # the json is written last: it marks the call as done
        ex = meta["export_err_sd"]
        log(f"  {task}_{sp}/{variant} call {c}: {meta['sec']:.0f}s "
            f"tim {json.dumps({k: round(v, 1) for k, v in tim.items() if v})} "
            f"sel {json.dumps({a: s['i'] for a, s in meta['sel'].items()})} "
            f"exp {max([ex.get('E12', 0.0)] + list(ex.get('E15', [0.0]))):.1e} peak {PEAK[0]:.2f}GB "
            f"cache_hits {len(meta['fit_cache']['hits'])} gap_fail {len(meta['gap_fail'])}")
    if calls == allc:
        RC.atomic_json(os.path.join(cdir, "DONE.json"), dict(sec=time.time() - t_unit, peak_gb=PEAK[0],
                                                            time=time.strftime("%Y-%m-%d %H:%M:%S"),
                                                            amendment=7, gap_fail=n_gap_fail))
    log(f"UNIT_DONE {task}_{sp} {variant} {time.time() - t_unit:.0f}s peak {PEAK[0]:.2f}GB")


# ================================================================================================ base library
def load_base(task, sp, with_labels=False):
    """Frozen Standard library of one split (the r30S_common.load_run rule; the stack reconstruction is checked).
    with_labels=False: no dev-test label is read (selection). True: scoring only."""
    import glob
    import re
    rd = os.path.join(RC.HAR, "runs", f"{task}_{sp}_ref_standard")
    if not os.path.exists(os.path.join(rd, "DONE.json")):
        return None
    d = pickle.load(open(os.path.join(RC.INPUTS, f"{task}_{sp}.pkl"), "rb"))
    com = [json.loads(x) for x in open(os.path.join(rd, "commits.jsonl")) if x.strip()]
    last = com[-1]
    files = sorted(glob.glob(os.path.join(rd, "cols_*.npz")), key=lambda f: int(re.findall(r"cols_(\d+)", f)[0]))
    z = np.load(files[-1], allow_pickle=True)
    cols = {k[6:]: (np.asarray(z["oof__" + k[6:]], float), np.asarray(z[k], float)) for k in z.files
            if k.startswith("test__")}
    hist = os.path.join(rd, "history", f"test_{last['seq']}.npy")
    final = np.load(hist) if os.path.exists(hist) else np.asarray(z["final_test"], float)
    w = dict(zip(last["members"], last["w"] or []))
    ytr = np.asarray(d["y"], float)
    recon = np.clip(sum(w[m] * cols[m][1] for m in w if m in cols), ytr.min(), ytr.max())
    chk = float(np.max(np.abs(recon - final)) / (np.std(final) + 1e-12))
    assert chk < 1e-6, f"stack reconstruction error {chk}"
    assert np.allclose(ytr, z["y"]), "y mismatch"
    out = dict(y=ytr, fid=np.asarray(d["foldid"]), cols=cols, names=sorted(cols), har=np.asarray(final, float),
               w=w, recon_err=chk, run_dir=rd)
    if with_labels:
        out["yt"] = RC.load_dev_labels(task, sp)
    return out


def read_calls(cdir, fid):
    calls = [int(k) for k in np.unique(fid)] + ["full"]
    Z, J = {}, {}
    for c in calls:
        Z[str(c)] = np.load(os.path.join(cdir, f"call_{c}.npz"))
        J[str(c)] = json.load(open(os.path.join(cdir, f"call_{c}.json")))
    return Z, J


def r_column(cdir, fid, n):
    Z, J = read_calls(cdir, fid)
    oof = np.full(n, np.nan)
    for c in np.unique(fid):
        oof[fid == c] = Z[str(int(c))]["p_E12"]
    assert np.isfinite(oof).all(), "R OOF hole"
    return (oof, np.asarray(Z["full"]["p_E12"], float)), J


# ================================================================================================ select (E)
def select(task, sp, variant="main"):
    """Training-only step. R / control columns from the unit; E: stack-aware choice per call. Then the exact
    export (main). Writes rules/cols/<variant>/<task>_<sp>.npz and _sel.json. No dev-test label is read."""
    from halmodel.anytime26 import Stack26
    ST = Stack26("raw")
    t00 = time.time()
    U = RC.load_unit(task, sp)
    base = load_base(task, sp)
    assert base is not None, "base Standard run missing"
    y, fid = base["y"], base["fid"]
    assert np.array_equal(fid, U["fid"]) and RC.sha_arr(y) == U["y_sha"], "unit / library mismatch"
    n = len(y)
    Zlib = np.column_stack([base["cols"][k][0] for k in base["names"]])
    out = dict(task=task, split=sp, variant=variant, lib=base["names"], code_sha256=RC.code_shas(), tie=TIE)
    cols = {}
    cfg = VARIANTS[variant]
    if "E12" in cfg["arms"]:
        cols["E12"], J = r_column(unit_dir(variant, task, sp), fid, n)
        out["E12"] = dict(i_calls={c: J[c]["sel"]["E12"]["i"] for c in J}, edge={c: J[c]["sel"]["E12"]["edge"] for c in J},
                        kkt_rel_max=max(max(J[c]["tele_final"]["E12"]["kkt_rel"]) for c in J),
                        export_err_sd_max=max(J[c]["export_err_sd"]["E12"] for c in J))
    if "E15" in cfg["arms"]:
        Rcol = cols["E12"] if "E12" in cols else r_column(unit_dir("main", task, sp), fid, n)[0]
        sc = float(cfg.get("scale", 1.0))            # escale_*: the stack CV runs in the scaled units
        Z, J = read_calls(unit_dir(variant, task, sp), fid)
        rec = {}
        t0 = time.time()
        for c in [int(k) for k in np.unique(fid)] + ["full"]:
            z = Z[str(c)]
            rows = np.arange(n) if c == "full" else np.flatnonzero(fid != c)
            col = np.full((NE, n), np.nan)
            for k in z.files:
                if k.startswith("idx_"):
                    col[:, z[k]] = z["P_" + k[4:]]
            assert np.isfinite(col[:, rows]).all(), f"inner OOF hole {c}"
            Zc = sc * np.column_stack([Zlib[rows], Rcol[0][rows]])
            cv = []
            for i in range(NE):
                po = ST.crossfit(np.column_stack([Zc, col[i, rows]]), sc * y[rows], fid[rows])
                cv.append(float(np.sqrt(np.mean((sc * y[rows] - po) ** 2))))
            i = pick_lo(cv)
            rec[str(c)] = dict(i_stk=i, edge=i in (0, NE - 1), cv=cv, i_alone=J[str(c)]["sel"]["E15_alone"]["i"],
                               gap_max=max(J[str(c)]["tele_final"]["E15"]["gaps"]),
                               export_err_sd=J[str(c)]["export_err_sd"]["E15"][i])
        oof = np.full(n, np.nan)
        for c in np.unique(fid):
            oof[fid == c] = Z[str(int(c))][f"p_E15_{rec[str(int(c))]['i_stk']}"]
        cols["E15"] = (oof / sc, np.asarray(Z["full"][f"p_E15_{rec['full']['i_stk']}"], float) / sc)   # y units
        out["E15"] = dict(calls=rec, sel_sec=time.time() - t0,
                        gap_max=max(r["gap_max"] for r in rec.values()),
                        inner_gap_max=max(max(t["E15"]["gaps"]) for c in J for t in J[c]["tele_inner"]))
    cd = os.path.join(RC.RULES, "cols", variant)
    os.makedirs(cd, exist_ok=True)
    tmp = os.path.join(cd, f"{task}_{sp}.tmp.npz")
    np.savez(tmp, foldid=fid, y_sha=RC.sha_arr(y), **{f"oof_{k}": v[0] for k, v in cols.items()},
             **{f"test_{k}": v[1] for k, v in cols.items()})
    os.replace(tmp, os.path.join(cd, f"{task}_{sp}.npz"))
    if variant == "main":
        out["export"] = export_full(task, sp, U, out, cols)
    out["sec"] = time.time() - t00
    RC.atomic_json(os.path.join(cd, f"{task}_{sp}_sel.json"), out)
    log(f"SELECT_DONE {task}_{sp} {variant} {out['sec']:.1f}s",
        json.dumps({a: (out[a].get("calls", {}).get("full", {}).get("i_stk") if a == "E15" else out[a]["i_calls"]["full"])
                    for a in ("E12", "E15") if a in out}))
    return out


def export_full(task, sp, U, sel, cols):
    """Exact F_S export of the full-call R model and the E model at the chosen point. The export stores the input
    map (pickle path + sha256) and the name map. The check starts from the RAW dev-test X: raw X -> stored map ->
    U -> b0 + sum_S F_S(U_S); it must equal the stored prediction to 1e-9 x sd(y)."""
    cdir = unit_dir("main", task, sp)
    mods = pickle.load(open(os.path.join(cdir, "call_full_mods.pkl"), "rb"))
    d = pickle.load(open(os.path.join(RC.INPUTS, f"{task}_{sp}.pkl"), "rb"))
    im = pickle.load(open(U["map_path"], "rb"))
    assert RC.sha_file(U["map_path"]) == U["map_sha"], "input map file changed"
    Ut = im.apply(d["Xt"])
    map_equal = bool(np.array_equal(Ut, U["Xt"]))
    sd = float(np.std(U["y"]))
    res = {}
    os.makedirs(RC.EXPORT, exist_ok=True)
    for arm, mod in (("E12", mods["E12"]), ("E15", mods["E15"][sel["E15"]["calls"]["full"]["i_stk"]])):
        sm = V.SubsetModel(*mod, names=U["feats"])
        F_ = sm.components(Ut)
        err = float(np.max(np.abs(sm.b0 + F_.sum(1) - cols[arm][1])) / sd)
        js = sm.to_json()
        js.update(task=task, split=sp, arm=arm, input_map=dict(path=os.path.relpath(U["map_path"], RC.ROOT),
                                                                sha256=U["map_sha"], kind="r32A_arms.input_map (E7)",
                                                                columns_in=im.columns_in),
                  name_map={f"u{j}": nm for j, nm in enumerate(im.names)}, b0_plus_FS_err_sd=err,
                  n_active=len(sm.rules), n_subsets=len(sm.subsets))
        RC.atomic_json(os.path.join(RC.EXPORT, f"{task}_{sp}_{arm}.json"), js)
        s = sm.summary(U["X"])
        res[arm] = dict(err_sd=err, ok=err <= 1e-9, n_active=s["n_active"], n_subsets=s["n_subsets"],
                        subsets90=s.get("subsets90_var"), subset_order=s["subset_order"],
                        top_subsets=s.get("top_subsets"), file=os.path.join(RC.EXPORT, f"{task}_{sp}_{arm}.json"))
    res["map_equal_from_raw"] = map_equal
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("unit",))       # select: r35_rules.py (unchanged)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--variant", default="main", choices=list(VARIANTS))
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--calls", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _watch()
    import numba
    numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))
    log(f"start {a.cmd} {a.task} {a.split} {a.variant} threads {THREADS} gpu {GPU} lease {os.environ.get('LEASE_ID')}")
    if a.cmd == "unit":
        calls = None
        if a.calls:
            calls = [int(v) if v != "full" else "full" for v in a.calls.split(",")]
        run_unit(a.task, a.split, a.variant, a.sub or None, calls, a.out or None)


if __name__ == "__main__":
    main()
