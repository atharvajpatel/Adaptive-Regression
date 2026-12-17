"""NysHAR portfolio (round 12, stream C): many exact-additive Nystrom HAR members from one shared fit.

Idea. For one kernel configuration (family, max_order, input transform, landmark rule, seed, M) the engine
builds the per-fold Gram blocks G_v = Z_v^T Z_v once per kernel parameter (gamma). One eigh of each train-set Gram
gives the whole lambda path. NysHAR keeps only the argmin (gamma, lambda). This module keeps several points of
the same path as separate members:
  r1     the CV argmin (gamma, lambda): the same model as NysHAR.nested_fit.
  r2..rk the best lambda of the gamma with the 2nd .. k-th best CV score (distinct gammas: diversity).
  r1s    the r1 gamma with a lambda `smooth_steps` grid steps larger (more shrinkage; variance control).
Each member is one kernel ridge model with one kernel, so it stays an exact sum of named feature-subset
components (the kernel is a sum over subsets S of prod_{j in S} k_j, see har_nys.py / har_nys_smooth.py).

Honest OOF. Two OOF columns per member from the same Gram blocks:
  oof_nested : outer fold v uses the member rank chosen by CV on the other folds only (train sets all - v - u).
  oof_plain  : outer fold v uses the member chosen by the 5-fold CV on all rows (optimistic; for the study).
The test prediction uses the 5-fold CV on all rows (as NysHAR).

Input transform (fit on the training x only; per column, monotone, so each component keeps its original-feature
identity): "orig" = min-max (NysHAR), "rank" = empirical CDF (har2.FeatureTransform "rank"), "log" = shifted log
for skewed columns (skew > 0.5; har2.FeatureTransform "log"), min-max else. Columns with < 3 levels stay min-max.
Note: the s0 step kernel with data-row knots does not change under a monotone map of a column (1[x >= r] is
invariant), so for s0 only the linear part changes. The transform matters for the smooth families (s1u, rbf).

M policy (m_policy): the largest M (multiple of 512) whose estimated peak VRAM fits the budget, capped by n_unique.
Do not edit har_nys.py while round-11 jobs import it: this module only subclasses it.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .har_nys import NysHAR, _fsum, _onehot, _top_eig
from .har_nys_smooth import SmoothNysHAR

TRANSFORMS = ("orig", "rank", "log")
# v12 (round 12, S2 patch, report/round12_S2.md): fast=True is the default. It changes only rounding:
#   tridiag : CV curves from a Householder tridiagonal reduction (cusolver sytrd, NVIDIA only) + O(p) tridiagonal
#             solves per lambda, instead of eigh; falls back to eigh where cusolver is missing (ROCm, CPU).
#   fold_T  : predictions Z beta = K (T beta_k) + lin + const (a GEMV) instead of the n x M x q design GEMM.
# The coefficients of the chosen lambdas are always the Cholesky solve (unchanged). FAST = False restores the
# round-12 dev-study code path. S2's dual / cpu_worker options live inside NysHARFast.nested_fit: not ported.
FAST = True


# ---------------------------------------------------------------------------------------------- model classes
class _TransformMixin:
    """Per-column monotone input map before the min-max scale. Set self.transform before the fit."""
    transform = "orig"
    clip01 = False

    def _kinds(self):
        tf = self.tf_
        if getattr(self, "_kinds_tf", None) is not tf:
            ks = []
            for j in range(len(tf.lo_)):
                opts = tf.options(j)
                if self.transform == "rank" and "rank" in opts:
                    ks.append("rank")
                elif self.transform == "log" and "log" in opts:
                    ks.append("log")
                else:
                    ks.append("minmax")
            self.kinds_, self._kinds_tf = ks, tf
        return self.kinds_

    def _u(self, Z):
        U = self.tf_.apply(Z, self._kinds())
        if self.clip01:
            U = np.clip(U, 0.0, 1.0)
        return np.ascontiguousarray(U, dtype=np.float64)


class PortNys(_TransformMixin, NysHAR):
    """s0 step kernel (NysHAR) with an input transform."""

    def __init__(self, transform="orig", **kw):
        if transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}")
        super().__init__(**kw)
        self.transform, self.family = transform, "s0"


class PortSmooth(_TransformMixin, SmoothNysHAR):
    """s1 / s1u hinge or rbf ANOVA kernel (SmoothNysHAR) with an input transform (clipped to [0, 1])."""
    clip01 = True

    def __init__(self, transform="orig", **kw):
        if transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}")
        super().__init__(**kw)
        self.transform = transform

    def _weighted_cross(self, L, w, gams):
        if self.family in ("s1u", "rbf") and use_torch_kernels():
            return TorchProdCross(L, gams, mode=1 if self.family == "s1u" else 0, order=self.max_order)
        return super()._weighted_cross(L, w, gams)


def use_torch_kernels():
    """Plain-torch s1u / rbf kernels (no NVRTC): on ROCm builds, or when HAL_TORCH_KERNELS=1."""
    import os
    return bool(getattr(torch.version, "hip", None)) or os.environ.get("HAL_TORCH_KERNELS", "0") == "1"


class TorchProdCross:
    """Plain-torch twin of halgpu.har_smooth_gpu.ProdCross (same values; any torch device, CUDA or ROCm).
    t_j = c m^2 (3 M - m) / 6 (s1u, m = min, M = max) or c exp(-h (a_j - l_j)^2) (rbf).
    order None: prod_j (1 + t_j) - 1. order k: sum over subsets |S| <= k of prod_{j in S} t_j (elementary
    symmetric polynomials, built feature by feature). Memory: (k + 1) x rows x landmarks float64 per parameter."""

    def __init__(self, L, params, mode, order=None, device=None):
        self.dev = device or torch.device("cuda")
        self.Lt = torch.as_tensor(np.ascontiguousarray(L), dtype=torch.float64, device=self.dev)
        d = self.Lt.shape[1]
        self.order = None if (order is None or int(order) >= d) else int(order)
        self.mode = int(mode)
        self.params = [((0.0, float(p)) if mode == 1 else (float(p[0]), float(p[1]))) for p in params]

    def __call__(self, A):
        At = torch.as_tensor(np.ascontiguousarray(A), dtype=torch.float64, device=self.dev)
        out = torch.empty((len(self.params), At.shape[0], self.Lt.shape[0]), dtype=torch.float64, device=self.dev)
        for g, (h, c) in enumerate(self.params):
            k = self.order
            E = None if k is None else [torch.ones_like(out[0])] + [torch.zeros_like(out[0]) for _ in range(k)]
            acc = torch.ones_like(out[0]) if k is None else None
            for j in range(self.Lt.shape[1]):
                a, b = At[:, j:j + 1], self.Lt[None, :, j]
                if self.mode == 1:
                    mn, mx = torch.minimum(a, b), torch.maximum(a, b)
                    t = c * mn * mn * (3.0 * mx - mn) / 6.0
                else:
                    t = c * torch.exp(-h * (a - b) ** 2)
                if k is None:
                    acc *= 1.0 + t
                else:
                    for s in range(k, 0, -1):
                        E[s] += t * E[s - 1]
            out[g] = acc - 1.0 if k is None else sum(E[1:])
        return out


S0_GRID = tuple(10.0 ** np.arange(-2.0, 3.01, 0.5))
S1U_GRID = tuple(10.0 ** np.arange(-3.0, 3.01, 0.75))
RBF_GRID = tuple((h, c) for h in (1.0, 4.0, 16.0) for c in (0.01, 0.1, 1.0))


def make_model(cfg, M=4096, gram_gb=0.8, seed=0, progress=False):
    """cfg: dict(family in s0 | s1u | s1 | rbf, order None | int, transform, landmarks, seed_offset)."""
    fam = cfg.get("family", "s0")
    kw = dict(M=M, gram_gb=gram_gb, lam_ref="kernel", seed=seed + int(cfg.get("seed_offset", 0)),
              landmarks=cfg.get("landmarks", "uniform"), progress=progress, max_order=cfg.get("order"))
    if cfg.get("lm_param") is not None:
        kw["lm_param"] = cfg["lm_param"]
    if fam == "s0":
        return PortNys(transform=cfg.get("transform", "orig"), gammas=cfg.get("gammas", S0_GRID), **kw)
    grid = cfg.get("gammas", RBF_GRID if fam == "rbf" else S1U_GRID)
    if fam == "s1":
        kw.pop("max_order")
        kw.pop("landmarks")
        return PortSmooth(family="s1", transform=cfg.get("transform", "orig"), gammas=grid,
                          max_knots=cfg.get("max_knots"), **kw)
    return PortSmooth(family=fam, transform=cfg.get("transform", "orig"), gammas=grid, **kw)


def cfg_name(cfg):
    o = cfg.get("order")
    s = f"{cfg.get('family', 's0')}_o{'A' if o is None else o}_{cfg.get('transform', 'orig')}"
    if cfg.get("landmarks", "uniform") != "uniform":
        s += "_" + cfg["landmarks"].replace("+", "p")
    if cfg.get("seed_offset", 0):
        s += f"_s{cfg['seed_offset']}"
    return s


# ---------------------------------------------------------------------------------------------- M policy
def vram_peak_gb(M, d, F=5, K=1, block=2048, gg=1):
    """Estimated peak torch VRAM (GB) of one portfolio / NysHAR fit at M landmarks (fit to the round-11 records:
    M 4096, d <= 100, gram_gb 0.8 -> 2.1-2.6 GB measured). p = M + d + 1 design columns.
    Terms: F + 1 fold Gram blocks per gamma in the group, ~6 p x p work matrices (fold sum, eigh, Q, solve),
    K_LL and the map (2 M^2), kernel blocks and design blocks (block x M x (gg + 2))."""
    p = M + d + 1
    b = 8.0 * ((F * gg + 6) * p * p + 2 * M * M + block * M * (gg + 2) + 50 * p * K * (F + 1))
    return b / 2 ** 30


def m_policy(n_unique, d, vram_gb, F=5, K=1, frac=0.8, m_min=512, m_max=8192, step=512):
    """Predetermined M rule: the largest multiple of `step` (<= m_max) whose estimated peak fits frac x the VRAM
    lease; never above the unique row count (then the fit is exact kernel ridge)."""
    best = m_min
    for M in range(m_min, m_max + 1, step):
        if vram_peak_gb(M, d, F, K) <= frac * vram_gb:
            best = M
    return int(min(best, n_unique))


# ---------------------------------------------------------------------------------------------- the shared fit
def port_fit(m, X, y, foldid, X_test=None, task="regression", classes=None, k_top=3, smooth_steps=4,
             nested=True, keep_curves=False, fold_mean_test=False, fast=None, recon_rows=0,
             recon_members=("r1",), recon_slow_s=1.0, neutral_budget=0):
    """Fit one kernel configuration and return its members.

    m: a PortNys / PortSmooth (or NysHAR) instance. Returns dict(members=..., info=...). members[name] =
    dict(oof_nested (n, K) or None, oof_plain (n, K), test (nt, K) or None, g_test, lam_test, choices_nested).
    fold_mean_test=True (opt-in, stream B request): also test_foldmean = the mean of the F outer-fold models of the
    nested OOF (each fold model at its own nested choice; TabArena-style bag without refit). A mean of exact additive
    models is exact additive. test_folds (F, nt, K) keeps each fold model's test prediction.
    """
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    tm = {}
    fast = FAST if fast is None else bool(fast)
    tri = fast and _tridiag_ok()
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
    F = len(folds)
    fidx = np.searchsorted(folds, foldid)
    L, w, exact = m._landmarks(U)
    m.L_, m.w_, m.exact_ = L, w, exact
    Ut = m._u(m.prep_.transform(X_test.reset_index(drop=True))) if X_test is not None else None
    gams = list(m._gamma_grid(U, L))
    m.grid_ = gams
    tm["prep_landmarks"] = time.perf_counter() - t
    p_est = len(L) + (d if m.linear else 0) + 1
    gg = m.gamma_group or max(1, int(m.gram_gb * 2 ** 30 // (F * p_est * p_est * 8)))
    gg = max(1, min(gg, 16))
    groups = [gams[i:i + gg] for i in range(0, len(gams), gg)]
    mu = U.mean(0)
    Lc = U - mu
    allf = list(range(F))
    nl = m.n_lambda
    # per gamma: plain score + lam index; nested score per outer fold + lam index; betas
    rec = {}
    from tqdm.auto import tqdm
    for grp in tqdm(groups, desc="gamma groups", disable=not m.progress):
        t = time.perf_counter()
        kf = m._weighted_cross(L, w, grp)
        KLL = kf(L)
        maps = []
        for gi, g in enumerate(grp):
            maps.append(_map(KLL[gi], Lc, m.linear))
        del KLL
        tm["map"] = tm.get("map", 0.0) + time.perf_counter() - t
        t = time.perf_counter()
        Gs = [None] * len(grp)
        for a0 in range(0, n, m.block):
            a1 = min(n, a0 + m.block)
            Kb = kf(U[a0:a1])
            fb = torch.as_tensor(fidx[a0:a1], device=dev)
            Yb = torch.as_tensor(Y[a0:a1], device=dev)
            for gi in range(len(grp)):
                Zb = m._design(Kb[gi], maps[gi], Lc[a0:a1], dev)
                if Gs[gi] is None:
                    p = Zb.shape[1]
                    Gs[gi] = dict(G=torch.zeros((F, p, p), dtype=torch.float64, device=dev),
                                  b=torch.zeros((F, p, Kout), dtype=torch.float64, device=dev),
                                  yy=torch.zeros(F, dtype=torch.float64, device=dev))
                for vi in allf:
                    msk = fb == vi
                    if not bool(msk.any()):
                        continue
                    Zv, Yv = Zb[msk], Yb[msk]
                    Gs[gi]["G"][vi] += Zv.T @ Zv
                    Gs[gi]["b"][vi] += Zv.T @ Yv
                    Gs[gi]["yy"][vi] += (Yv * Yv).sum()
            del Kb
        torch.cuda.synchronize()
        tm["gram"] = tm.get("gram", 0.0) + time.perf_counter() - t
        t = time.perf_counter()
        for gi, g in enumerate(grp):
            S = Gs[gi]
            qk = maps[gi][0].shape[1]
            lam_ref = _top_eig(S["G"], qk if m.lam_ref == "kernel" else S["G"].shape[1])
            lams = lam_ref * np.logspace(np.log10(m.lam_lo), np.log10(m.lam_hi), nl)
            lt = torch.as_tensor(lams, device=dev)
            # plain CV: train = all - v. One eigh per train set gives the whole lambda curve.
            tot = torch.zeros(nl, dtype=torch.float64, device=dev)
            for v in allf:
                _, cv = _path(S, [i for i in allf if i != v], [v], lt, betas=False, tridiag=tri)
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
                        _, cv = _path(S, [i for i in allf if i not in (u, v)], [u, v], lt, betas=False,
                                      tridiag=tri)
                        nest[v] += cv[u]
                        nest[u] += cv[v]
                r["j_nest"] = [int(torch.argmin(nest[v])) for v in allf]
                r["score_nest"] = [float(nest[v][r["j_nest"][v]]) for v in allf]
                if keep_curves:
                    r["curve_nest"] = [nest[v].cpu().numpy() for v in allf]
                del nest
            # coefficients at the lambdas that a member can use (rank member: own argmin; r1s: + smooth_steps).
            # Direct solve (Cholesky) instead of the eigen path: the eigen path is fine for the CV curve, but its
            # coefficients lose up to ~1e-6 (relative) to the conditioning of the near-unpenalized constant column.
            need = {("all", jp), ("all", min(jp + smooth_steps, nl - 1))}
            for v in allf:
                need |= {(v, jp), (v, min(jp + smooth_steps, nl - 1))}
                if nested:
                    jn = r["j_nest"][v]
                    need |= {(v, jn), (v, min(jn + smooth_steps, nl - 1))}
            r["beta"] = {}
            for (v, j) in sorted(need, key=str):
                tr = allf if v == "all" else [i for i in allf if i != v]
                r["beta"][(v, j)] = _solve(S, tr, float(lams[j])).cpu()
            Gall = _fsum(S["G"], allf)                                  # d_eff diagnostic (the M policy check)
            try:                                                        # spectral telemetry (one eigh, kernel block)
                ev, Qk = torch.linalg.eigh(Gall[:qk, :qk])
                ev = torch.clamp(ev, min=0.0).flip(0)
                Qk = Qk.flip(1)
                r["spec"] = _spectral(ev, Qk, _fsum(S["b"], allf), qk, lams[jp], S, Gall, r["beta"][("all", jp)], n)
                del Qk
            except Exception as exc:                                    # telemetry must never stop a fit
                ev = torch.clamp(torch.linalg.eigvalsh(Gall[:qk, :qk]), min=0.0)
                r["spec"] = dict(error=repr(exc)[:200])
            r["deff_kernel_plain"] = float((ev / (ev + lams[jp])).sum())
            r["rank"] = int(qk)
            del Gall
            rec[g] = r
        Gs = None
        torch.cuda.empty_cache()
        tm["select"] = tm.get("select", 0.0) + time.perf_counter() - t
    # ---- choose the members (ranks by score; distinct gammas)
    gl = list(rec)
    order_plain = sorted(gl, key=lambda g: rec[g]["score_plain"])
    if nested:
        order_nest = [sorted(gl, key=lambda g: rec[g]["score_nest"][v]) for v in allf]
    names = [f"r{i + 1}" for i in range(min(k_top, len(gl)))]
    if smooth_steps:
        names.append("r1s")
    spec = {}                       # name -> dict(test=(g, j), plain=[(g, j)]*F, nested=[(g, j)]*F)
    for nm in names:
        rank = 0 if nm == "r1s" else int(nm[1:]) - 1
        sh = smooth_steps if nm == "r1s" else 0
        gt = order_plain[rank]
        jt = min(rec[gt]["j_plain"] + sh, nl - 1)
        sp = dict(test=(gt, jt), plain=[(gt, jt)] * F)
        if nested:
            sp["nested"] = []
            for v in allf:
                gv = order_nest[v][rank]
                sp["nested"].append((gv, min(rec[gv]["j_nest"][v] + sh, nl - 1)))
        spec[nm] = sp
    # ---- neutral rule for unseen category levels (v12; route and names of halmodel/unseen_posthoc.py):
    # test rows with an unseen level of an original categorical variable get E over the fit levels of those
    # variables (fit-frequency weights; exact for NysHAR). One enumeration frame for every member and fold model.
    enum = None
    if neutral_budget and X_test is not None:
        enum = _neutral_enum(X.reset_index(drop=True), X_test.reset_index(drop=True), neutral_budget)
        info_neutral = {k: v for k, v in enum.items() if k in ("n_rows_changed", "n_evals", "reason")}
        if enum.get("R") is not None:
            enum["U"] = m._u(m.prep_.transform(enum["R"]))
        else:
            enum = None
    else:
        info_neutral = dict(reason="off")
    # ---- predictions: one pass per gamma that any member uses
    t = time.perf_counter()
    used = {}
    for nm, sp in spec.items():
        used.setdefault(sp["test"][0], []).append((nm, "test", None, sp["test"][1]))
        for v in allf:
            used.setdefault(sp["plain"][v][0], []).append((nm, "plain", v, sp["plain"][v][1]))
            if nested:
                used.setdefault(sp["nested"][v][0], []).append((nm, "nested", v, sp["nested"][v][1]))
    out = {nm: dict(oof_plain=np.zeros((n, Kout)), oof_nested=np.zeros((n, Kout)) if nested else None,
                    test=None if Ut is None else np.zeros((len(Ut), Kout)), train_pred=np.zeros((n, Kout)))
           for nm in spec}
    for g, jobs in used.items():
        kf = m._weighted_cross(L, w, [g])
        mp = _map(kf(L)[0], Lc, m.linear)
        r = rec[g]
        folded = {}                                              # fold_T: (T beta_k, lin weights, const) per beta

        def W(key):
            if key not in folded:
                folded[key] = _fold_beta(mp, r["beta"][key].to(dev), m.linear)
            return folded[key]

        for a0 in range(0, n, m.block):
            a1 = min(n, a0 + m.block)
            Kb = kf(U[a0:a1])[0]
            Lcb = torch.as_tensor(Lc[a0:a1], device=dev)
            Zb = None if fast else m._design(Kb, mp, Lc[a0:a1], dev)
            fb = fidx[a0:a1]
            for nm, kind, v, j in jobs:
                key = ("all", j) if kind == "test" else (v, j)
                ii = None if kind == "test" else np.flatnonzero(fb == v)
                if ii is not None and not ii.size:
                    continue
                if fast:
                    it = None if ii is None else torch.as_tensor(ii, device=dev)
                    pr = _pred_folded(Kb if it is None else Kb[it], Lcb if it is None else Lcb[it], W(key))
                else:
                    beta = r["beta"][key].to(dev)
                    pr = (Zb if ii is None else Zb[torch.as_tensor(ii, device=dev)]) @ beta
                if kind == "test":
                    out[nm]["train_pred"][a0:a1] = pr.cpu().numpy()
                else:
                    out[nm]["oof_plain" if kind == "plain" else "oof_nested"][a0 + ii] = pr.cpu().numpy()
        if Ut is not None:
            for nm, kind, v, j in jobs:
                fold_kind = "nested" if nested else "plain"          # fold models of the OOF that is used
                if kind != "test" and (kind != fold_kind or not fold_mean_test):
                    continue
                key = ("all", j) if kind == "test" else (v, j)
                beta = r["beta"][key].to(dev)

                def P(Ux):
                    res = []
                    for a0 in range(0, len(Ux), m.block):
                        a1 = min(len(Ux), a0 + m.block)
                        if fast:
                            res.append(_pred_folded(kf(Ux[a0:a1])[0], torch.as_tensor(Ux[a0:a1] - mu, device=dev),
                                                    W(key)).cpu().numpy())
                        else:
                            Zb = m._design(kf(Ux[a0:a1])[0], mp, Ux[a0:a1] - mu, dev)
                            res.append((Zb @ beta).cpu().numpy())
                    return np.concatenate(res, 0)

                pt = P(Ut)
                pn = None
                if enum is not None:
                    pn = pt.copy()
                    pe = P(enum["U"]) * enum["w"][:, None]
                    acc = np.zeros_like(pt)
                    np.add.at(acc, enum["row"], pe)
                    pn[enum["rows"]] = acc[enum["rows"]]
                if kind == "test":
                    out[nm]["test"] = pt
                    if pn is not None:
                        out[nm]["test_neutral"] = pn
                else:
                    tf = out[nm].setdefault("test_folds", np.zeros((F, len(Ut), Kout)))
                    tf[v] = pt
                    out[nm]["test_foldmean"] = tf.mean(0)
                    if pn is not None:
                        tn = out[nm].setdefault("test_folds_neutral", np.zeros((F, len(Ut), Kout)))
                        tn[v] = pn
                        out[nm]["test_foldmean_neutral"] = tn.mean(0)
        del mp
    torch.cuda.empty_cache()
    tm["predict"] = time.perf_counter() - t
    for nm, sp in spec.items():
        gt, jt = sp["test"]
        out[nm].update(g_test=gt, lam_test=float(rec[gt]["lams"][jt]), j_test=jt,
                       lam_edge=jt in (0, nl - 1), g_edge=len(gl) > 1 and gt in (gl[0], gl[-1]),
                       choices_nested=None if not nested else [(g, float(rec[g]["lams"][j])) for g, j in sp["nested"]],
                       deff_kernel=rec[gt]["deff_kernel_plain"] if sp["test"][1] == rec[gt]["j_plain"] else None)
    info = dict(n=n, d=d, F=F, M=int(m.M), n_landmarks=int(len(L)), exact=bool(exact), grid=[_gkey(g) for g in gl],
                cv_plain={str(_gkey(g)): rec[g]["score_plain"] for g in gl},
                cv_nest={str(_gkey(g)): rec[g]["score_nest"] for g in gl} if nested else None,
                rank={str(_gkey(g)): rec[g]["rank"] for g in gl},
                spectral={str(_gkey(g)): rec[g].get("spec") for g in gl},
                timing={k: round(v, 3) for k, v in tm.items()}, seconds=round(time.perf_counter() - t0, 3),
                nested=nested, kinds=list(getattr(m, "kinds_", [])), fast=fast, tridiag=tri,
                neutral=info_neutral)
    m.mu_ = mu
    if recon_rows and Ut is not None:                           # exact decomposition check (test X rows only)
        t = time.perf_counter()
        info["recon"] = {}
        for nm in recon_members:
            if nm not in spec:
                continue
            try:
                info["recon"][nm] = _recon_check(m, X, Ut, rec, spec[nm]["test"], Lc, dev, recon_rows, recon_slow_s,
                                                 out[nm]["test"])
            except Exception as exc:                            # the check must never stop a fit
                info["recon"][nm] = dict(error=repr(exc)[:300])
        info["timing"]["recon"] = round(time.perf_counter() - t, 3)
    if keep_curves:
        info["rec"] = rec
    else:
        for g in rec:
            rec[g].pop("beta", None)
    return dict(members=out, info=info, spec={k: {kk: (vv if kk == "test" else list(vv)) for kk, vv in s.items()}
                                              for k, s in spec.items()})


def _gkey(g):
    return list(g) if isinstance(g, tuple) else float(g)


def _map(KLL, Lc, linear):
    e, Q = torch.linalg.eigh(KLL)
    keep = e > 1e-10 * e.max()
    T = Q[:, keep] / torch.sqrt(e[keep])[None, :]
    kd = float(torch.diagonal(KLL).mean())
    a_lin = 1e3 * kd / max(float(np.mean(np.sum(Lc ** 2, 1))), 1e-12) if linear else 0.0
    return (T, a_lin, np.sqrt(1e6 * kd))


def _tridiag_ok():
    """cusolver sytrd / ormtr through ctypes (halmodel/har_nys_fast.py): NVIDIA CUDA builds only."""
    if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return False
    try:
        from .har_nys_fast import _cusolver
        _cusolver()
        return True
    except Exception:
        return False


def _fold_beta(mp, beta, linear):
    """Z beta = K (T beta_k) + sqrt(a_lin) Lc beta_lin + c0 beta_c -> (T beta_k, lin weights, const)."""
    T, a_lin, c0 = mp
    q = T.shape[1]
    return T @ beta[:q], (np.sqrt(a_lin) * beta[q:-1]) if linear else None, c0 * beta[-1:]


def _pred_folded(Kb, Lcb, W):
    wk, wl, wc = W
    out = Kb @ wk + wc
    if wl is not None:
        out = out + Lcb @ wl
    return out


def _path(S, train, evs, lt, betas=True, tridiag=False):
    """One factorization of the train-set Gram gives beta(lam) for every lam and the CV error curves of the eval
    folds. tridiag=False: eigh. tridiag=True: S2's H T H^T path (same algebra; rounding only)."""
    Gtr = _fsum(S["G"], train)
    btr = _fsum(S["b"], train)
    Q = Cl = None
    if tridiag:
        from .har_nys_fast import NysHARFast
        Bl = NysHARFast._beta_path_tridiag(None, Gtr, btr, lt.cpu().numpy())
        del Gtr
    else:
        e, Q = torch.linalg.eigh(Gtr)
        del Gtr
        e = torch.clamp(e, min=0.0)
        c = Q.T @ btr
        Cl = c[None, :, :] / (e[None, :, None] + lt[:, None, None])
        Bl = torch.einsum("pq,lqk->lpk", Q, Cl)
    out = {}
    for i in evs:
        GB = torch.einsum("pq,lqk->lpk", S["G"][i], Bl)
        quad = (Bl * GB).sum((1, 2))
        lin = torch.einsum("lpk,pk->l", Bl, S["b"][i])
        out[i] = S["yy"][i] - 2.0 * lin + quad
    del Q, Cl
    if not betas:
        del Bl
        return None, out
    return Bl, out


def _solve(S, train, lam):
    """beta = (G_T + lam I)^-1 b_T by Cholesky (LU if the factorization fails)."""
    Gtr = _fsum(S["G"], train)
    btr = _fsum(S["b"], train)
    Gtr.diagonal().add_(lam)
    Lc, info = torch.linalg.cholesky_ex(Gtr)
    if int(info) == 0:
        out = torch.cholesky_solve(btr, Lc)
    else:
        out = torch.linalg.solve(Gtr, btr)
    del Gtr, Lc
    return out


def _spectral(ev, Qk, ball, qk, lam, S, Gall, beta, n):
    """Spectral telemetry of one gamma at its plain-CV lambda (kernel block of the all-rows Gram, eigenvalues e
    descending): d_eff = sum e / (e + lam); top-k eigenvalue shares; alignment of Phi^T y with the eigenvectors
    (energy share in the top 10 / 50 / 200 directions; the "useful rank" for 90 % of it; y centred); train MSE of the
    full fit."""
    tot = float(ev.sum()) or 1.0
    # centre y: Phi^T (y - ybar) = Phi^T y - ybar Phi^T 1. The last design column is the constant c0, so
    # Phi^T 1 = G[:q, -1] / c0, c0 = sqrt(G[-1, -1] / n), ybar = b[-1] / (c0 n). (Without the centring the top
    # eigenvector, close to the constant direction, takes almost all of ||Phi^T y||^2.)
    c0 = float(torch.sqrt(Gall[-1, -1] / n))
    ybar = ball[-1:, :] / (c0 * n)
    bc = ball[:qk] - (Gall[:qk, -1:] / c0) * ybar
    a2 = ((Qk.T @ bc) ** 2).sum(1)
    at = float(a2.sum()) or 1.0
    cs = torch.cumsum(a2, 0) / at
    out = dict(deff=float((ev / (ev + lam)).sum()), q=int(qk), centered=True,
               eig_share={str(k): float(ev[:k].sum()) / tot for k in (1, 10, 50, 200)},
               align_share={str(k): float(cs[min(k, qk) - 1]) for k in (10, 50, 200)},
               useful_rank90=int(torch.searchsorted(cs, torch.tensor([0.9], dtype=cs.dtype, device=cs.device))[0]) + 1)
    b = beta.to(Gall.device)
    rss = float(S["yy"].sum() - 2.0 * (b * ball).sum() + (b * (Gall @ b)).sum())
    out["train_mse"] = rss / n
    return out



def _recon_check(m, X, Ut, rec, gj, Lc, dev, rows, slow_s, test_pred, seed=0):
    """Exact decomposition check of one member on a sample of test X rows (labels are never read): max relative
    |prediction - (intercept + sum of the named original-feature subset parts)|, with halmodel/nys_decomp.py (s0)
    or halmodel/nys_decomp_smooth.py (s1u / rbf). Cost bound: 1 warm-up row (numba compile), then 16 rows; the other
    rows (up to `rows`) only when the query takes <= slow_s seconds per row."""
    g, j = gj
    m.gamma_ = g
    kf = m._weighted_cross(m.L_, m.w_, [g])
    m.map_ = _map(kf(m.L_)[0], Lc, m.linear)
    m.beta_ = rec[g]["beta"][("all", j)].to(dev)
    if getattr(m, "family", "s0") == "s0":
        from .nys_decomp import NysDecomposition as Dec
    else:
        from .nys_decomp_smooth import SmoothNysDecomposition as Dec
    t = time.perf_counter()
    dec = Dec(m, X.reset_index(drop=True))
    t_pre = time.perf_counter() - t
    idx = np.random.default_rng(seed).permutation(len(Ut))[:rows]
    U = np.ascontiguousarray(Ut[idx])
    dec.decompose_u(U[:1])                                      # warm-up (numba compile)
    errs, secs, done = [], 0.0, 0
    for a0, a1 in ((0, min(16, len(U))), (min(16, len(U)), len(U))):
        if a1 <= a0:
            continue
        if a0 > 0 and secs / max(1, done) > slow_s:
            break
        t = time.perf_counter()
        o, _, _ = dec.decompose_u(U[a0:a1])
        secs += time.perf_counter() - t
        f = np.asarray(m.decision_function_u(U[a0:a1]), np.float64).reshape(a1 - a0, -1)
        errs.append(np.abs(o.sum(1) - f).max(1))
        done += a1 - a0
    e = np.concatenate(errs)
    ref = np.asarray(test_pred, np.float64)[idx[:done]]
    scale = max(float(np.abs(ref).max()), 1e-12)
    pred_gap = float(np.abs(np.asarray(m.decision_function_u(U[:done]), np.float64).reshape(done, -1) - ref).max())
    return dict(recon_err_rel=float(e.max()) / scale, recon_err_abs=float(e.max()), recon_rows=int(done),
                recon_sec_per_row=secs / max(1, done), recon_precompute_s=round(t_pre, 3), n_parts_vars=int(dec.D),
                pred_vs_member_test=pred_gap / scale)



def _neutral_enum(Xfit, Xte, budget):
    """Enumeration frame of the neutral rule (halmodel/unseen_posthoc.py: unseen_sets, level_codes; the same
    product enumeration and fit-frequency weights as neutral_by_level_average, but one frame for all models).
    Returns dict(R, w, row, rows, n_rows_changed, n_evals, reason)."""
    import itertools

    import pandas as pd

    from .unseen_posthoc import level_codes, unseen_sets
    U = unseen_sets(Xfit, Xte)
    rows = [i for i, u in enumerate(U) if u]
    if not rows:
        return dict(R=None, n_rows_changed=0, n_evals=0, reason="no unseen levels")
    tables, n_eval = {}, 0
    for i in rows:
        for c in U[i]:
            if c not in tables:
                tables[c] = level_codes(Xfit, c)
        n_eval += int(np.prod([len(tables[c]) for c in U[i]]))
    if n_eval > budget:
        return dict(R=None, n_rows_changed=0, n_evals=n_eval, reason="as-predicted, labelled (n_evals > budget)")
    frames, ws, idx = [], [], []
    for i in rows:
        cols = sorted(U[i])
        combos = list(itertools.product(*[tables[c] for c in cols]))
        R = pd.concat([Xte.iloc[[i]]] * len(combos), ignore_index=True)
        w = np.ones(len(combos))
        for j, c in enumerate(cols):
            levs = [cb[j][0] for cb in combos]
            if isinstance(Xfit[c].dtype, pd.CategoricalDtype):
                R[c] = pd.Categorical(levs, categories=Xfit[c].cat.categories)
            else:
                R[c] = np.asarray(levs, dtype=object)
            w *= np.array([cb[j][1] for cb in combos])
        frames.append(R)
        ws.append(w)
        idx.append(np.full(len(combos), i))
    R = pd.concat(frames, ignore_index=True)
    if hasattr(Xte, "attrs"):
        R.attrs.update(Xte.attrs)
    return dict(R=R, w=np.concatenate(ws), row=np.concatenate(idx), rows=np.asarray(rows),
                n_rows_changed=len(rows), n_evals=n_eval, reason="neutral (level average, exact)")
