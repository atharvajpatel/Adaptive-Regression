r"""Round 34 D, GPU A/B: one-pass kernel-cache kernel member fit (r34d_members_fast.port_fit_fast) on the laptop GPU.

No existing file is edited. The engine (halmodel.har_nys_port) is not changed. This file imports the engine and the
r34d prototype and runs them on the GPU, in one process, under one lease.

Variants of one kernel member fit (harfinal CMember.fit, regression, fixed rung M = min(M, U), k_top 1):
  ref      engine port_fit + the CMember predict-state code (the production path).
  ref2     ref again in the same process. ref2 vs ref is the null (GPU run-to-run noise).
  fast     r34d kcache + onepass + reuse_map, kernel cache in host RAM (the CPU-tested prototype).
  fastdev  fast with the kernel cache in GPU memory (no host <-> device copies of the kernel blocks).
  t1       fastdev + nys_fast19 tier 1: nosync (host fold-row index arrays) + prune (betas and telemetry only for
           gammas that can still be chosen).
  t1g      t1 with gram_gb 1.6 (2 gammas per Gram group at M 4096).
Each variant is compared to ref: same (gamma, lambda) choices (test and nested), max relative difference of the OOF
and of the predict state (wk, wl, wc). Walls are GPU walls (torch.cuda.synchronize before the clock stops).

Subcommands:
  ab     --task T --split S --n N --M M --members E4 E7 --variants ref fast ref2 ...
         JSONL rows to runs/logs/r34d/gpu_ab/<out>. A member row that is in the file already is skipped (resume).
  kpass  --task T --split S --M 4096 7156 8192 --kg 1 3
         Time of the s0 kernel passes (all rows U and the landmarks L) for kg gammas in one call (E4 kernel).
         This is the work that kcache removes. Use it where the full fit does not fit the VRAM lease (M 8192).

Dev training rows only (the inputs file has no dev test labels). Regression only.
"""
from __future__ import annotations

import os

os.environ["R34D_GPU"] = "1"                       # the prototype must not install its CPU shim

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import r34d_members_fast as F  # noqa: E402  (sets sys.path for halmodel / harfinal)
import torch  # noqa: E402

OUT = os.path.join(HERE, "logs", "r34d", "gpu_ab")
INPUTS = F.INPUTS
log = F.log


# ================================================================================================= lease
def setup_lease():
    """Leased threads and the VRAM cap (lease_guard). Returns a ThermalGuard or None."""
    try:
        import lease_guard as lg
        lg.setup_torch()
        log("lease", os.environ.get("LEASE_ID"), "threads", lg.threads(), "vram_gb", lg.vram_gb())
        return lg.ThermalGuard(save_fn=None, checkpoint_minutes=60, verbose=True)
    except Exception as exc:  # noqa: BLE001
        log("lease_guard not available:", repr(exc)[:200])
        return None


def sync():
    torch.cuda.synchronize()


RESERVED_OVER_EST = 1.5      # measured: peak reserved / har_nys_port.vram_peak_gb (super E4 M 4096: 2.87 / 1.9)


def pick_cache_device(n, M, d, kg, gg):
    """"auto" cache device: GPU memory only when the cache plus the expected reserved peak of the fit fit 90 % of
    the VRAM cap of this process. Otherwise host RAM. (16:31: a 2 GB device cache gave a CUDA OOM at the 5 GB cap on
    superconductivity E4 M 4096.)"""
    from halmodel.har_nys_port import vram_peak_gb
    cap = float(os.environ.get("LEASE_VRAM_GB") or 0) or torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    # 17:21 (physio E4 fastdev OOM): add the kcache device terms (K_LL and kernel blocks of kg gammas)
    extra = (kg * M * M * 8 + kg * 2048 * M * 8) / 2 ** 30
    need = kg * n * M * 8 / 2 ** 30 + 1.53 * (vram_peak_gb(M, d, gg=gg) + extra)
    return "cuda" if need <= 0.9 * cap else "cpu"


# ================================================================================================= fast port_fit (GPU options)
def port_fit_gpu(m, X, y, foldid, X_test=None, task="regression", classes=None, k_top=3, smooth_steps=4,
                 nested=True, keep_curves=False, fold_mean_test=False, fast=None, recon_rows=0,
                 recon_members=("r1",), recon_slow_s=1.0, neutral_budget=0, kcache_gb=2.0, kcache_device="cpu",
                 nosync=False, prune=False):
    """r34d port_fit_fast (onepass) with two more exact options.
    kcache_device "cuda": keep the kernel cache in GPU memory. The cached values are the same fp64 values.
    nosync: take the fold rows of a block with host index arrays (no boolean mask, no bool(mask.any()) sync).
    The rows and their order are the same, so the GEMM inputs are the same."""
    from halmodel import har_nys_port as H
    from halmodel.har_nys import _fsum, _onehot, _top_eig
    if X_test is not None or neutral_budget or recon_rows or fold_mean_test:
        raise NotImplementedError("production call only")
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    tm = {}
    fast = H.FAST if fast is None else bool(fast)
    tri = fast and H._tridiag_ok()
    t = time.perf_counter()
    U = m._prep(X.reset_index(drop=True))
    n, d = U.shape
    if task == "regression":
        Y = np.asarray(y, float)[:, None]
    else:
        m.classes_ = np.array(sorted(np.unique(y))) if classes is None else np.asarray(classes)
        Y = _onehot(y, m.classes_)
        if task == "binary":
            Y = Y[:, 1:2]
    Kout = Y.shape[1]
    folds = np.unique(foldid)
    Fn = len(folds)
    fidx = np.searchsorted(folds, foldid)
    L, w, exact = m._landmarks(U)
    m.L_, m.w_, m.exact_ = L, w, exact
    gams = list(m._gamma_grid(U, L))
    m.grid_ = gams
    tm["prep_landmarks"] = time.perf_counter() - t
    p_est = len(L) + (d if m.linear else 0) + 1
    gg = m.gamma_group or max(1, int(m.gram_gb * 2 ** 30 // (Fn * p_est * p_est * 8)))
    gg = max(1, min(gg, 16))
    kg = max(1, int(kcache_gb * 2 ** 30 // max(1, n * len(L) * 8)))
    kg = max(gg, (min(kg, 16) // gg) * gg)
    kgroups = [gams[i:i + kg] for i in range(0, len(gams), kg)]
    if kcache_device == "auto":
        kcache_device = pick_cache_device(n, len(L), d, kg, gg)
    mu = U.mean(0)
    Lc = U - mu
    allf = list(range(Fn))
    nl = m.n_lambda
    blocks = [(a0, min(n, a0 + m.block)) for a0 in range(0, n, m.block)]
    rows_v = [[np.flatnonzero(fidx[a0:a1] == v) for (a0, a1) in blocks] for v in allf]
    # nosync: the device index tensors of the fold rows of each block (made once; same rows as fb == v)
    rows_dev = [[(v, torch.as_tensor(rows_v[v][bi], device=dev)) for v in allf if rows_v[v][bi].size]
                for bi in range(len(blocks))] if nosync else None
    rec, preds, maps_keep = {}, {}, {}
    seen_plain, seen_nest = [], [[] for _ in allf]
    tm.update(kernel=0.0, map=0.0, gram=0.0, select=0.0, predict=0.0)
    n_pruned = 0
    for kgrp in kgroups:
        t = time.perf_counter()
        kf_all = m._weighted_cross(L, w, kgrp)
        cache = [torch.empty((n, len(L)), dtype=torch.float64, device=kcache_device) for _ in kgrp]
        for (a0, a1) in blocks:
            Kb = kf_all(U[a0:a1])
            for gi in range(len(kgrp)):
                cache[gi][a0:a1] = Kb[gi]
            del Kb
        KLL_all = kf_all(L)
        sync()
        tm["kernel"] += time.perf_counter() - t
        for s0 in range(0, len(kgrp), gg):
            grp = kgrp[s0:s0 + gg]
            t = time.perf_counter()
            maps = [H._map(KLL_all[s0 + gi].to(dev), Lc, m.linear) for gi in range(len(grp))]
            tm["map"] += time.perf_counter() - t
            t = time.perf_counter()
            Gs = [None] * len(grp)
            for bi, (a0, a1) in enumerate(blocks):
                Yb = torch.as_tensor(Y[a0:a1], device=dev)
                if nosync:
                    it_rows = rows_dev[bi]
                else:
                    fb = torch.as_tensor(fidx[a0:a1], device=dev)
                for gi in range(len(grp)):
                    Kb = cache[s0 + gi][a0:a1].to(dev)
                    Zb = m._design(Kb, maps[gi], Lc[a0:a1], dev)
                    if Gs[gi] is None:
                        p = Zb.shape[1]
                        Gs[gi] = dict(G=torch.zeros((Fn, p, p), dtype=torch.float64, device=dev),
                                      b=torch.zeros((Fn, p, Kout), dtype=torch.float64, device=dev),
                                      yy=torch.zeros(Fn, dtype=torch.float64, device=dev))
                    if nosync:
                        it = it_rows
                    else:
                        it = []
                        for vi in allf:
                            msk = fb == vi
                            if bool(msk.any()):
                                it.append((vi, msk))
                    for vi, ix in it:
                        Zv, Yv = Zb[ix], Yb[ix]
                        Gs[gi]["G"][vi] += Zv.T @ Zv
                        Gs[gi]["b"][vi] += Zv.T @ Yv
                        Gs[gi]["yy"][vi] += (Yv * Yv).sum()
            sync()
            tm["gram"] += time.perf_counter() - t
            for gi, g in enumerate(grp):
                t = time.perf_counter()
                S = Gs[gi]
                qk = maps[gi][0].shape[1]
                lam_ref = _top_eig(S["G"], qk if m.lam_ref == "kernel" else S["G"].shape[1])
                lams = lam_ref * np.logspace(np.log10(m.lam_lo), np.log10(m.lam_hi), nl)
                lt = torch.as_tensor(lams, device=dev)
                tot = torch.zeros(nl, dtype=torch.float64, device=dev)
                for v in allf:
                    _, cv = H._path(S, [i for i in allf if i != v], [v], lt, betas=False, tridiag=tri)
                    tot += cv[v]
                jp = int(torch.argmin(tot))
                r = dict(g=g, lams=lams, qk=qk, score_plain=float(tot[jp]) / n, j_plain=jp,
                         curve_plain=(tot / n).cpu().numpy())
                if nested:
                    nest = {v: torch.zeros(nl, dtype=torch.float64, device=dev) for v in allf}
                    for u in allf:
                        for v in allf:
                            if v <= u:
                                continue
                            _, cv = H._path(S, [i for i in allf if i not in (u, v)], [u, v], lt, betas=False,
                                            tridiag=tri)
                            nest[v] += cv[u]
                            nest[u] += cv[v]
                    r["j_nest"] = [int(torch.argmin(nest[v])) for v in allf]
                    r["score_nest"] = [float(nest[v][r["j_nest"][v]]) for v in allf]
                    if keep_curves:
                        r["curve_nest"] = [nest[v].cpu().numpy() for v in allf]
                    del nest
                seen_plain.append((r["score_plain"], len(seen_plain), g))
                cand = F._in_top(seen_plain, g, k_top)
                if nested:
                    for v in allf:
                        seen_nest[v].append((r["score_nest"][v], len(seen_nest[v]), g))
                        cand = cand or F._in_top(seen_nest[v], g, k_top)
                need = {("all", jp), ("all", min(jp + smooth_steps, nl - 1))}
                for v in allf:
                    need |= {(v, jp), (v, min(jp + smooth_steps, nl - 1))}
                    if nested:
                        jn = r["j_nest"][v]
                        need |= {(v, jn), (v, min(jn + smooth_steps, nl - 1))}
                r["beta"] = {}
                if cand or not prune:
                    for (v, j) in sorted(need, key=str):
                        tr = allf if v == "all" else [i for i in allf if i != v]
                        r["beta"][(v, j)] = H._solve(S, tr, float(lams[j])).cpu()
                    Gall = _fsum(S["G"], allf)
                    try:
                        ev, Qk = torch.linalg.eigh(Gall[:qk, :qk])
                        ev = torch.clamp(ev, min=0.0).flip(0)
                        Qk = Qk.flip(1)
                        r["spec"] = H._spectral(ev, Qk, _fsum(S["b"], allf), qk, lams[jp], S, Gall,
                                                r["beta"][("all", jp)], n)
                        del Qk
                    except Exception as exc:  # noqa: BLE001 - telemetry must never stop a fit
                        ev = torch.clamp(torch.linalg.eigvalsh(Gall[:qk, :qk]), min=0.0)
                        r["spec"] = dict(error=repr(exc)[:200])
                    r["deff_kernel_plain"] = float((ev / (ev + lams[jp])).sum())
                    del Gall
                else:
                    n_pruned += 1
                    r["spec"] = dict(skipped=True)
                    r["deff_kernel_plain"] = None
                r["rank"] = int(qk)
                rec[g] = r
                tm["select"] += time.perf_counter() - t
                if cand:
                    t = time.perf_counter()
                    preds[g] = F._predict_cached(cache[s0 + gi], maps[gi], r, need, blocks, rows_v, Lc, dev,
                                                 m.linear, torch)
                    maps_keep[g] = maps[gi]
                    tm["predict"] += time.perf_counter() - t
            Gs = None
            maps = None
            torch.cuda.empty_cache()
        cache = None
        KLL_all = None
    # ---- choose the members (same code as the engine and the prototype)
    gl = list(rec)
    order_plain = sorted(gl, key=lambda g: rec[g]["score_plain"])
    if nested:
        order_nest = [sorted(gl, key=lambda g: rec[g]["score_nest"][v]) for v in allf]
    names = [f"r{i + 1}" for i in range(min(k_top, len(gl)))]
    if smooth_steps:
        names.append("r1s")
    spec = {}
    for nm in names:
        rank = 0 if nm == "r1s" else int(nm[1:]) - 1
        sh = smooth_steps if nm == "r1s" else 0
        gt = order_plain[rank]
        jt = min(rec[gt]["j_plain"] + sh, nl - 1)
        sp = dict(test=(gt, jt), plain=[(gt, jt)] * Fn)
        if nested:
            sp["nested"] = []
            for v in allf:
                gv = order_nest[v][rank]
                sp["nested"].append((gv, min(rec[gv]["j_nest"][v] + sh, nl - 1)))
        spec[nm] = sp
    t = time.perf_counter()
    out = {nm: dict(oof_plain=np.zeros((n, Kout)), oof_nested=np.zeros((n, Kout)) if nested else None,
                    test=None, train_pred=np.zeros((n, Kout))) for nm in spec}
    for nm, sp in spec.items():
        jobs = [("test", None) + tuple(sp["test"])]
        for v in allf:
            jobs.append(("plain", v) + tuple(sp["plain"][v]))
            if nested:
                jobs.append(("nested", v) + tuple(sp["nested"][v]))
        for kind, v, g, j in jobs:
            key = ("all", j) if kind == "test" else (v, j)
            if g not in preds or key not in preds[g]:
                raise RuntimeError(f"r34d: no cached prediction for {g} {key} (candidate rule broken)")
            P = preds[g][key]
            for bi, (a0, a1) in enumerate(blocks):
                if kind == "test":
                    out[nm]["train_pred"][a0:a1] = P[bi]
                else:
                    ii = rows_v[v][bi]
                    if not ii.size:
                        continue
                    out[nm]["oof_plain" if kind == "plain" else "oof_nested"][a0 + ii] = P[bi]
    tm["assemble"] = time.perf_counter() - t
    for nm, sp in spec.items():
        gt, jt = sp["test"]
        out[nm].update(g_test=gt, lam_test=float(rec[gt]["lams"][jt]), j_test=jt,
                       lam_edge=jt in (0, nl - 1), g_edge=len(gl) > 1 and gt in (gl[0], gl[-1]),
                       choices_nested=None if not nested else [(g, float(rec[g]["lams"][j])) for g, j in sp["nested"]],
                       deff_kernel=rec[gt]["deff_kernel_plain"] if sp["test"][1] == rec[gt]["j_plain"] else None)
    info = dict(n=n, d=d, F=Fn, M=int(m.M), n_landmarks=int(len(L)), exact=bool(exact),
                timing={k: round(v, 3) for k, v in tm.items()}, seconds=round(time.perf_counter() - t0, 3),
                nested=nested, r34d=dict(kg=kg, gg=gg, n_kernel_groups=len(kgroups), n_candidates=len(preds),
                                         n_pruned=n_pruned, prune=prune, nosync=nosync, kcache_device=kcache_device))
    m.mu_ = mu
    m._r34d_maps = maps_keep
    info["rec"] = rec
    return dict(members=out, info=info, spec={k: {kk: (vv if kk == "test" else list(vv)) for kk, vv in s.items()}
                                              for k, s in spec.items()})


# ================================================================================================= member fit
VARIANTS = {
    "ref": None,
    "ref2": None,
    "fast": dict(kcache_device="cpu"),
    "fastdev": dict(kcache_device="cuda"),
    # t1 / t1g: "auto" cache device since 16:33 (before: "cuda", which gave OOM rows at the 5 GB cap).
    "t1": dict(kcache_device="auto", nosync=True, prune=True),
    "t1g": dict(kcache_device="auto", nosync=True, prune=True, gram_gb=1.6),
    "t1h": dict(kcache_device="cpu", nosync=True, prune=True),
}

QUEUE = os.path.join(OUT, "queue.json")     # extra ab jobs (arg lists) for the running lease; run after each ab step


def run_queue(guard, parser):
    """Run the extra ab jobs of queue.json that are not done. A done job gets a marker file (QDONE_<k>)."""
    if not os.path.exists(QUEUE):
        return
    for k, args in enumerate(json.load(open(QUEUE))):
        mark = os.path.join(OUT, f"QDONE_{k}")
        if os.path.exists(mark):
            continue
        log("queue job", k, " ".join(args))
        a = parser.parse_args(args + ["--no_warmup"])
        cmd_ab(a, guard)
        open(mark, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def cmember_fit_gpu(name, M, X, y, foldid, variant, nested=None, gram_gb=None, kcache_gb=2.0, seed=0):
    """harfinal CMember.fit (regression, fixed rung) on the GPU. ref / ref2: engine port_fit and the CMember
    predict-state code. Other variants: port_fit_gpu and the kept map. Returns (oof, parts, info, s, timing, mem)."""
    from halmodel import har_nys_port as H
    from harfinal.members import C_CFGS, C_GRAM_GB, NESTED_MAX_N
    kw = dict(VARIANTS[variant] or {})
    gg_gb = kw.pop("gram_gb", None) or (C_GRAM_GB if gram_gb is None else gram_gb)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    nested = (len(y) <= NESTED_MAX_N) if nested is None else bool(nested)
    U0 = int(len(X.drop_duplicates()))
    Mf = int(min(U0, M))
    m = H.make_model(C_CFGS[name], M=Mf, gram_gb=gg_gb, seed=seed)
    args = dict(X_test=None, task="regression", classes=None, k_top=1, smooth_steps=0, nested=nested,
                fold_mean_test=False, fast=None, recon_rows=0, neutral_budget=0, keep_curves=True)
    if variant.startswith("ref"):
        res = H.port_fit(m, X, y, foldid, **args)
    else:
        res = port_fit_gpu(m, X, y, foldid, **args, kcache_gb=kcache_gb, **kw)
    mb = res["members"]["r1"]
    oof = (mb["oof_nested"] if nested else mb["oof_plain"])[..., 0]
    rec, spec = res["info"]["rec"], res["spec"]["r1"]
    g, j = spec["test"]
    dev = torch.device("cuda")
    t = time.perf_counter()
    U = m._u(m.prep_.transform(X.reset_index(drop=True)))
    Lc = U - m.mu_
    if not variant.startswith("ref") and g in getattr(m, "_r34d_maps", {}):
        mp = m._r34d_maps[g]
    else:
        kf = m._weighted_cross(m.L_, m.w_, [g])
        mp = H._map(kf(m.L_)[0], Lc, m.linear)
    wk, wl, wc = H._fold_beta(mp, rec[g]["beta"][("all", j)].to(dev), m.linear)
    parts = [(g, wk.cpu().numpy(), None if wl is None else wl.cpu().numpy(), wc.cpu().numpy())]
    sync()
    t_state = time.perf_counter() - t
    sec = time.perf_counter() - t0
    timing = dict(res["info"]["timing"], member_state=round(t_state, 3))
    mem = dict(peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
               peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3))
    info = dict(g=H._gkey(mb["g_test"]), lam=float(mb["lam_test"]), j=int(mb["j_test"]),
                choices_nested=mb["choices_nested"], nested=nested, M=Mf, n_landmarks=int(len(m.L_)),
                exact=bool(m.exact_), r34d=res["info"].get("r34d"), gram_gb=gg_gb)
    del res, rec, m
    torch.cuda.empty_cache()
    return oof, parts, info, sec, timing, mem


# ================================================================================================= ab
def _done(path):
    out = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001 - partial last line
                continue
            out.add((r["task"], r["split"], int(r["M"]), r["member"], tuple(r["variants"])))
    return out


def _cmp(row, tag, a, b):
    """Write the comparison of fit a (variant) to fit b (ref) into row."""
    oa, pa, ia = a
    ob, pb, ib = b
    same = (ia["g"] == ib["g"] and ia["lam"] == ib["lam"] and ia["choices_nested"] == ib["choices_nested"])
    row[f"{tag}_same_choices"] = bool(same)
    row[f"{tag}_oof_rel"] = F._rel(oa, ob)
    row[f"{tag}_wk_rel"] = max(F._rel(x[1], z[1]) for x, z in zip(pa, pb))
    row[f"{tag}_wl_rel"] = max((F._rel(x[2], z[2]) for x, z in zip(pa, pb) if z[2] is not None), default=0.0)
    row[f"{tag}_wc_rel"] = max(F._rel(x[3], z[3]) for x, z in zip(pa, pb))
    return same


def warmup(guard):
    """One small fit per kernel family: NVRTC compile, cusolver / cublas handles. Not timed."""
    import pandas as pd
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 5)))
    y = rng.normal(size=600)
    f = np.arange(600) % 5
    t = time.perf_counter()
    for name in ("E4", "E6", "E7"):
        for v in ("ref", "t1"):
            cmember_fit_gpu(name, 128, X, y, f, v)
    log(f"warmup {time.perf_counter() - t:.1f} s")
    if guard:
        guard.step()


def cmd_ab(a, guard):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, a.out)
    done = _done(path)
    d = pickle.load(open(os.path.join(INPUTS, f"{a.task}_{a.split}.pkl"), "rb"))
    for bad in ("yt", "y_test", "y_dev_test"):
        assert bad not in d, f"leakage: {bad}"
    X, y, f = F._sub(d, a.n)
    del d
    nested = None if a.nested == "auto" else a.nested == "yes"
    # 16:59: the GPU is shared, and ref vs ref2 differed by 1.4x (super E7). With the flag file ALWAYS_REF2, every
    # row gets a ref2 fit at the end, so that the baseline is bracketed (ref before, ref2 after the variants).
    if os.path.exists(os.path.join(OUT, "ALWAYS_REF2")) and "ref2" not in a.variants and "ref" in a.variants:
        a.variants = list(a.variants) + ["ref2"]
    if not a.no_warmup:
        warmup(guard)
    import psutil
    proc = psutil.Process()
    for name in a.members:
        key = (a.task, a.split, int(a.M), name, tuple(a.variants))
        if key in done:
            log("skip (done)", key)
            continue
        row = dict(task=a.task, split=a.split, n=len(y), d=int(X.shape[1]), M=a.M, member=name,
                   variants=list(a.variants), threads=torch.get_num_threads(), kcache_gb=a.kcache_gb,
                   lease_vram_gb=os.environ.get("LEASE_VRAM_GB"), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        res = {}
        for v in a.variants:
            try:
                oof, parts, info, sec, tmg, mem = cmember_fit_gpu(name, a.M, X, y, f, v, nested=nested,
                                                                  kcache_gb=a.kcache_gb)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                row[f"{v}_error"] = "OOM " + repr(exc)[:160]
                log(name, v, "OOM")
                continue
            res[v] = (oof, parts, info)
            row[f"{v}_s"] = round(sec, 3)
            row[f"{v}_timing"] = tmg
            row[f"{v}_mem"] = mem
            row[f"{v}_choice"] = dict(g=info["g"], lam=info["lam"], j=info["j"])
            row[f"{v}_r34d"] = info["r34d"]
            row["nested"] = info["nested"]
            row["n_landmarks"] = info["n_landmarks"]
            row["rss_gb"] = round(proc.memory_info().rss / 2 ** 30, 3)
            log(name, v, f"{sec:.2f} s", tmg, mem, row[f"{v}_choice"])
            if guard:
                guard.step()
        if "ref" in res:
            for v in res:
                if v == "ref":
                    continue
                same = _cmp(row, v, res[v], res["ref"])
                row[f"{v}_speedup"] = round(row["ref_s"] / max(row[f"{v}_s"], 1e-9), 3)
                log(name, v, "same choices", same, "oof rel", row[f"{v}_oof_rel"], "wk rel", row[f"{v}_wk_rel"],
                    "speedup", row[f"{v}_speedup"])
        with open(path, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


# ================================================================================================= kpass
def cmd_kpass(a, guard):
    """GPU time of the s0 kernel passes of E4 (all rows + K_LL) for kg gammas in one call."""
    from halmodel import har_nys_port as H
    from harfinal.members import C_CFGS
    os.makedirs(OUT, exist_ok=True)
    d = pickle.load(open(os.path.join(INPUTS, f"{a.task}_{a.split}.pkl"), "rb"))
    X, y, f = F._sub(d, a.n)
    del d
    U0 = int(len(X.drop_duplicates()))
    for M in a.M:
        Mf = int(min(U0, M))
        m = H.make_model(C_CFGS[a.member], M=Mf, gram_gb=0.8, seed=0)
        U = m._prep(X.reset_index(drop=True))
        L, w, exact = m._landmarks(U)
        gams = list(m._gamma_grid(U, L))
        n = U.shape[0]
        for kg in a.kg:
            grp = gams[:kg]
            for rep in range(a.reps):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                sync()
                t = time.perf_counter()
                kf = m._weighted_cross(L, w, grp)
                for a0 in range(0, n, m.block):
                    a1 = min(n, a0 + m.block)
                    Kb = kf(U[a0:a1])
                    del Kb
                sync()
                t_rows = time.perf_counter() - t
                t = time.perf_counter()
                KLL = kf(L)
                sync()
                t_ll = time.perf_counter() - t
                del KLL, kf
                row = dict(task=a.task, split=a.split, n=n, d=int(U.shape[1]), U=U0, M=Mf, member=a.member, kg=kg,
                           rep=rep, rows_s=round(t_rows, 3), kll_s=round(t_ll, 3),
                           peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                           n_gammas=len(gams), cache_gb_per_gamma=round(n * Mf * 8 / 2 ** 30, 3))
                log(row)
                with open(os.path.join(OUT, a.out), "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                if guard:
                    guard.step()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ab")
    s.add_argument("--task", required=True)
    s.add_argument("--split", default="d2_0")
    s.add_argument("--n", type=int, default=100000)
    s.add_argument("--M", type=int, default=4096)
    s.add_argument("--members", nargs="+", required=True)
    s.add_argument("--variants", nargs="+", default=["ref", "fast", "ref2"])
    s.add_argument("--nested", default="auto", choices=["auto", "yes", "no"])
    s.add_argument("--kcache_gb", type=float, default=2.0)
    s.add_argument("--out", default="ab.jsonl")
    s.add_argument("--no_warmup", action="store_true")
    k = sub.add_parser("kpass")
    k.add_argument("--task", required=True)
    k.add_argument("--split", default="d2_0")
    k.add_argument("--n", type=int, default=100000)
    k.add_argument("--M", type=int, nargs="+", default=[4096, 8192])
    k.add_argument("--kg", type=int, nargs="+", default=[1, 3])
    k.add_argument("--member", default="E4")
    k.add_argument("--reps", type=int, default=2)
    k.add_argument("--out", default="kpass.jsonl")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: run this file under a GPU lease")
    guard = setup_lease()
    {"ab": cmd_ab, "kpass": cmd_kpass}[a.cmd](a, guard)
    if a.cmd == "ab":
        run_queue(guard, ap)
    log("done", a.cmd)


if __name__ == "__main__":
    main()
