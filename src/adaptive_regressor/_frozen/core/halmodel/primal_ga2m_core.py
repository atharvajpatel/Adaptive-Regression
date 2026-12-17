r"""Shared engine for component-wise functional ANOVA models (GA2M / GA3M) with local bases.

Model. f(x) = b0 + sum_j f_j(x_j) + sum_{j<k} f_jk(x_j, x_k) [+ sum over selected triples f_jkl].
Each component has its own tensor basis. A marginal basis of a numeric feature is a clamped B-spline basis of
degree q (q = 0: bins, q = 1: hats, q = 3: cubic) on quantile or uniform breakpoints of the min-max scaled
feature. A categorical feature has one column per level. A component of order r has the tensor basis of its r
marginals. Each row activates (q + 1) functions per numeric marginal, so a pair activates at most (q + 1)^2
coefficients per row. The design is never stored as a matrix: the operator gathers and scatter-adds on the GPU.

Identifiability (anchoring). Each numeric main effect and each mode of an interaction drops the first basis
function. For clamped B-splines this sets f(t_0) = 0 at the lower breakpoint t_0. This is the HAL / HAR anchor
(all HAR step and hinge functions vanish at the lowest knot). A categorical main effect keeps all levels (the
ridge makes it unique); a categorical mode of an interaction drops level 0. The decomposition into named
components is exact by construction. purify() moves the same fit to the purified (zero marginal mean)
decomposition under the product of the empirical marginals. The predictions do not change.

Penalties (per component, from per-mode factors, sum of Kronecker terms):
  "har"    : P = R_1 (x) ... (x) R_r, R = T^-T T^-1. T maps the HAR coefficients (constant, polynomial part and
             truncated powers (u - t_a)_+^q / q!, q = 0: steps 1[u >= t_a]) to B-spline coefficients. Ridge on
             the HAR coefficients is then exactly the generalized ridge c' P c on the B-spline coefficients c.
  "pspline": difference penalty S = D'D of order diff_order. Interactions use the te() sum
             S_1 (x) I + I (x) S_2 (+ S_3 term), plus nu * (u_1 u_1') (x) (u_2 u_2') on the 1-dim null space.
Lambda: one value per order (main, pair, triple), times a fixed scale per component type
(tr(X_g'X_g) / tr(P_g), summed over the type). Selection: K-fold CV on training rows only (rows of the
held-out fold get weight 0), coordinate search on a log10 grid, warm starts per fold.
Solver: preconditioned CG on (X'WX + P) v = X'Wz. This class has the block-Jacobi preconditioner (one dense
Cholesky block per component, float64). Since round 10 the public classes PrimalGA2M / BSplineGA2M use
halmodel.primal_fast (precond="auto": dr / coupled for regression, block for classification).
Classification: penalized IRLS (binary), per-class block Newton with line search (multiclass, one additive score
per class, softmax).
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

DT = torch.float64


def trim_working_set():
    """Windows: return unused pages of this process to the OS (the lease budgets host RAM). No-op elsewhere."""
    try:
        import ctypes
        import sys
        if sys.platform == "win32":
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(h)
    except Exception:
        pass


# ============================================================================ marginal bases
def bspline_local(u, t, q):
    """Local clamped B-spline basis of degree q on breakpoints t (sorted, distinct).
    Returns start (n,) int64 and weights (n, q + 1): functions start..start+q are active. Inputs are clamped
    to [t_0, t_last] (constant extrapolation)."""
    u = np.clip(np.asarray(u, np.float64), t[0], t[-1])
    m = len(t)
    i = np.clip(np.searchsorted(t, u, side="right") - 1, 0, m - 2)
    n = len(u)
    if q == 0:
        return i.astype(np.int64), np.ones((n, 1))
    U = np.concatenate([np.full(q, t[0]), t, np.full(q, t[-1])])
    s = i + q
    N = np.zeros((n, q + 1))
    N[:, 0] = 1.0
    left = np.zeros((n, q + 1))
    right = np.zeros((n, q + 1))
    for j in range(1, q + 1):
        left[:, j] = u - U[s + 1 - j]
        right[:, j] = U[s + j] - u
        saved = np.zeros(n)
        for r in range(j):
            den = right[:, r + 1] + left[:, j - r]
            temp = N[:, r] / den
            N[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        N[:, j] = saved
    return i.astype(np.int64), N


def bspline_dense(u, t, q):
    st, W = bspline_local(u, t, q)
    K = len(t) + q - 1
    B = np.zeros((len(st), K))
    for a in range(q + 1):
        np.add.at(B, (np.arange(len(st)), st + a), W[:, a])
    return B


def har_ext_basis(u, t, q):
    """HAR basis on the clamped input: constant, (u - t_0)^p / p! (p = 1..q), and for the interior breakpoints
    t_a (a = 1..m-2) the truncated power (u - t_a)_+^q / q! (q = 0: the step 1[u >= t_a])."""
    u = np.clip(np.asarray(u, np.float64), t[0], t[-1])
    cols = [np.ones_like(u)]
    for p in range(1, q + 1):
        cols.append((u - t[0]) ** p / math.factorial(p))
    for a in range(1, len(t) - 1):
        if q == 0:
            cols.append((u >= t[a]).astype(np.float64))
        else:
            cols.append(np.maximum(u - t[a], 0.0) ** q / math.factorial(q))
    return np.column_stack(cols)


def har_transform(t, q):
    """T with B(u) T = E(u) for all u (B-spline basis B, HAR basis E). Returns T and the fit residual."""
    pts = [np.linspace(t[a], t[a + 1], q + 3) for a in range(len(t) - 1)]
    pts = np.concatenate(pts)
    B = bspline_dense(pts, t, q)
    E = har_ext_basis(pts, t, q)
    T, *_ = np.linalg.lstsq(B, E, rcond=None)
    res = float(np.max(np.abs(B @ T - E)))
    return T, res


def diff_penalty(K, order):
    D = np.eye(K)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D.T @ D


class Marginal:
    """One feature's marginal basis and penalty factors."""

    def __init__(self, name, x, kind, K, q, rule, penalty, diff_order=2):
        self.name, self.kind = name, kind
        if kind == "cat":
            self.levels = np.array(sorted(pd.unique(pd.Series(x).astype(str))))
            self.K, self.q = len(self.levels), 0
            self.R = np.eye(self.K)
            self.u_null = None
            return
        x = np.asarray(x, np.float64)
        self.lo, self.hi = float(np.min(x)), float(np.max(x))
        self.scale = self.hi - self.lo if self.hi > self.lo else 1.0
        uu = (x - self.lo) / self.scale
        nuniq = len(np.unique(uu))
        q = int(q)
        m = max(2, min(K - q + 1, nuniq))
        if rule == "quantile":
            t = np.unique(np.quantile(uu, np.linspace(0, 1, m)))
        else:
            t = np.linspace(0.0, 1.0, m)
        if len(t) < 2:
            t = np.array([0.0, 1.0])
        self.t, self.q = t, q
        self.K = len(t) + q - 1
        if penalty == "har":
            T, res = har_transform(t, q)
            if res > 1e-8:
                raise RuntimeError(f"HAR transform residual {res:.2e} for {name}")
            Ti = np.linalg.inv(T)
            self.R = Ti.T @ Ti
            self.T = T
            self.u_null = None
        else:
            self.R = diff_penalty(self.K, min(diff_order, self.K - 1))
            Sa = self.R[1:, 1:]
            ev, V = np.linalg.eigh(Sa)
            self.u_null = None
            if ev[0] < 1e-9 * max(ev[-1], 1e-300):
                un = np.zeros(self.K)
                un[1:] = V[:, 0]
                self.u_null = un

    def set_center(self, col):
        """Training mean w of the basis vector; Z (K, K-1): orthonormal basis of {c: w'c = 0}; Pi: the projector;
        u_null_c: the unit null vector of the difference penalty inside {w'c = 0} (numeric features)."""
        st, W = self.local(col)
        w = np.zeros(self.K)
        for a in range(W.shape[1]):
            np.add.at(w, st + a, W[:, a])
        w /= len(st)
        self.wmean = w
        self.Pi = np.eye(self.K) - np.outer(w, w) / (w @ w)
        ev, U = np.linalg.eigh(self.Pi)
        self.Z = U[:, ev > 0.5]
        self.u_null_c = None
        if self.kind == "num":
            ev2, N = np.linalg.eigh(self.R)
            N = N[:, ev2 < 1e-9 * max(ev2[-1], 1e-300)]
            if N.shape[1] >= 2:
                a = np.linalg.svd((w @ N)[None, :])[2][-1]
                u = N @ a
                self.u_null_c = u / np.linalg.norm(u)

    def local(self, col):
        if self.kind == "cat":
            s = pd.Series(np.asarray(col)).astype(str)
            code = pd.Categorical(s, categories=self.levels).codes.astype(np.int64)
            w = (code >= 0).astype(np.float64)[:, None]
            return np.maximum(code, 0), w
        u = (np.asarray(col, np.float64) - self.lo) / self.scale
        return bspline_local(u, self.t, self.q)


# ============================================================================ the model
class LocalGA2M:
    """Component-wise GA2M / GA3M with local bases (see the module docstring)."""

    def __init__(self, degree=3, knots_main=64, knots_pair=12, knots_triple=6, knot_rule="quantile",
                 penalty="pspline", diff_order=2, nu_null=0.01, pairs="all", n_folds=5, seed=0, tol_cv=1e-6,
                 tol_final=1e-9, maxit=2000, device="cuda", cache_gb=0.6, lam_bounds=(-10.0, 8.0),
                 tied_start=3.0, steps=(1.0, 0.5, 0.25), n_probe=8, verbose=True, triples=None,
                 n_triples=5, triple_screen_knots=4, normalize=True, constraint="anchor", fine_timers=False,
                 use_graph=True, graph_k=5, lam_mode="order", comp_maxiter=30):
        self.degree, self.knots_main, self.knots_pair, self.knots_triple = degree, knots_main, knots_pair, knots_triple
        self.knot_rule, self.penalty, self.diff_order, self.nu_null = knot_rule, penalty, diff_order, nu_null
        self.pairs, self.n_folds, self.seed = pairs, n_folds, seed
        self.tol_cv, self.tol_final, self.maxit = tol_cv, tol_final, maxit
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.cache_gb, self.lam_bounds, self.tied_start, self.steps = cache_gb, lam_bounds, tied_start, steps
        self.n_probe, self.verbose, self.triples, self.n_triples = n_probe, verbose, triples, n_triples
        self.triple_screen_knots, self.normalize = triple_screen_knots, normalize
        if constraint not in ("anchor", "center"):
            raise ValueError("constraint: anchor | center")
        self.constraint = constraint
        self.fine_timers = fine_timers
        self.use_graph, self.graph_k = use_graph, graph_k
        self.lam_mode, self.comp_maxiter = lam_mode, comp_maxiter
        self.block_elems = 1.2e7                              # rows per block in the operator: elems / (G*A*C)
        self.timers = defaultdict(float)
        self.pcg_its = []
        self._rebase_cache = {}
        self._gstate = {}

    # ------------------------------------------------------------------ helpers
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _tic(self, fine=False):
        if fine and not self.fine_timers:
            return None
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def _toc(self, key, t0):
        if t0 is None:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.timers[key] += time.perf_counter() - t0

    # ------------------------------------------------------------------ structure
    def _build_marginals(self, X):
        self.cols_ = list(X.columns)
        self.kinds_ = {c: ("num" if (pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])) else "cat")
                       for c in self.cols_}
        self.marg_ = {}
        self._rebase_cache = {}
        for order, K in ((1, self.knots_main), (2, self.knots_pair), (3, self.knots_triple), (9, self.triple_screen_knots)):
            for c in self.cols_:
                q = self.degree
                self.marg_[(c, order)] = Marginal(c, X[c].to_numpy(), self.kinds_[c], K, q, self.knot_rule,
                                                  self.penalty, self.diff_order)
                if self.constraint == "center":
                    self.marg_[(c, order)].set_center(X[c].to_numpy())

    def _components(self, triples):
        comps = [(c,) for c in self.cols_]
        if self.pairs == "all":
            comps += list(itertools.combinations(self.cols_, 2))
        elif self.pairs:
            comps += [tuple(p) for p in self.pairs]
        comps += [tuple(t) for t in (triples or [])]
        return comps

    def _setup(self, comps, order_override=None):
        """Offsets, masks, penalty groups for a component list. order_override maps component -> marginal key."""
        dev = self.device
        self._gstate = {}
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self.comps_ = comps
        self.cinfo_ = []
        off = 1
        for cp in comps:
            r = len(cp)
            mk = order_override.get(cp, r) if order_override else r
            margs = [self.marg_[(c, mk)] for c in cp]
            shape = tuple(m.K for m in margs)
            cons = [not (r == 1 and m.kind == "cat") for m in margs]
            anch = cons if self.constraint == "anchor" else [False] * r
            modemask, amask = [], []
            for m, a, c0 in zip(margs, anch, cons):
                mm = np.ones(m.K)
                if a:
                    mm[0] = 0.0
                modemask.append(mm)
                am = np.ones(m.K)
                if c0:
                    am[0] = 0.0
                amask.append(am)
            hc = self.constraint == "center" and self.penalty == "har"
            pmask = amask if hc else modemask
            am_full = amask[0]
            for mm in amask[1:]:
                am_full = np.multiply.outer(am_full, mm)
            mask = modemask[0]
            for mm in modemask[1:]:
                mask = np.multiply.outer(mask, mm)
            p = int(np.prod(shape))
            tsig = tuple(m.kind for m in margs)
            self.cinfo_.append(dict(comp=cp, order=r, margs=margs, shape=shape, p=p, off=off, modemask=modemask, cons=cons,
                                    amask=am_full.reshape(-1), pmask=pmask, mask=mask.reshape(-1), tsig=tsig, qs=tuple(m.q for m in margs)))
            off += p
        self.P_ = off
        mask = np.zeros(off)
        mask[0] = 1.0
        for ci in self.cinfo_:
            mask[ci["off"]:ci["off"] + ci["p"]] = ci["mask"]
        self.mask_ = torch.tensor(mask, dtype=DT, device=dev)[:, None]
        self.cmult_ = torch.ones(len(self.cinfo_), dtype=DT, device=dev)
        am = np.zeros(off)
        am[0] = 1.0
        for ci in self.cinfo_:
            am[ci["off"]:ci["off"] + ci["p"]] = ci["amask"]
        self.amask_ = torch.tensor(am, dtype=DT, device=dev)[:, None]
        # groups of components with the same shape and type signature (batched penalty and preconditioner)
        gd = defaultdict(list)
        for gi, ci in enumerate(self.cinfo_):
            gd[(ci["order"], ci["shape"], ci["tsig"])].append(gi)
        self.groups_ = []
        for key, members in gd.items():
            order, shape, tsig = key
            r = len(shape)
            p = int(np.prod(shape))
            gidx = torch.stack([torch.arange(self.cinfo_[g]["off"], self.cinfo_[g]["off"] + p, device=dev)
                                for g in members])
            terms = self._penalty_terms(members, r)
            te = self.penalty != "har" and r > 1
            skip = [[(te and l != ti and ti < r) for l in range(r)] for ti in range(len(terms))]
            grp = dict(members=members, order=order, shape=shape, tsig=tsig, r=r, p=p, gidx=gidx, skip=skip,
                       cid=torch.tensor(members, dtype=torch.long, device=dev),
                       terms=terms, scale=torch.ones(len(members), dtype=DT, device=dev), center=False)
            if self.constraint == "center" and any(self.cinfo_[members[0]]["cons"]):
                def st(fn):
                    return [torch.tensor(np.stack([fn(self.cinfo_[g], l) for g in members]), dtype=DT, device=dev)
                            for l in range(r)]
                grp["center"] = True
                grp["Pi"] = st(lambda ci, l: ci["margs"][l].Pi if ci["cons"][l] else np.eye(ci["shape"][l]))
                grp["Z"] = st(lambda ci, l: ci["margs"][l].Z if ci["cons"][l] else np.eye(ci["shape"][l]))
                grp["Zt"] = [z.transpose(1, 2).contiguous() for z in grp["Z"]]
                grp["shape_red"] = tuple(int(z.shape[2]) for z in grp["Z"])
                grp["p_red"] = int(np.prod(grp["shape_red"]))
                if self.penalty == "har":
                    self._har_center_maps(grp)
            self.groups_.append(grp)

    def _penalty_terms(self, members, r):
        """List of (coef (G,), [M_1 .. M_r] each (G, K_l, K_l)) Kronecker terms, masked by the anchors."""
        dev = self.device

        def stack(fn):
            return [torch.tensor(np.stack([fn(self.cinfo_[g], l) for g in members]), dtype=DT, device=dev)
                    for l in range(r)]

        def masked(M, mm):
            return M * np.outer(mm, mm)

        ones = torch.ones(len(members), dtype=DT, device=dev)
        if self.penalty == "har" or r == 1:
            return [(ones, stack(lambda ci, l: masked(ci["margs"][l].R, ci["pmask"][l])))]
        terms = []
        for lt in range(r):
            terms.append((ones, stack(lambda ci, l, lt=lt: masked(ci["margs"][l].R if l == lt else np.eye(ci["shape"][l]),
                                                                    ci["pmask"][l]))))
        attr = "u_null_c" if self.constraint == "center" else "u_null"
        hn = np.array([float(all(getattr(m, attr, None) is not None for m in self.cinfo_[g]["margs"])) for g in members])
        if self.nu_null > 0 and hn.any():
            def nullm(ci, l):
                u = getattr(ci["margs"][l], attr, None)
                return np.outer(u, u) if u is not None else np.zeros((ci["shape"][l],) * 2)
            terms.append((torch.tensor(hn * self.nu_null, dtype=DT, device=dev), stack(nullm)))
        return terms

    # ------------------------------------------------------------------ data on device
    def _prep_rows(self, X, cache=True):
        """Per feature: start index and local weights on the device. Per group: chunks of members whose local
        index (n, G_c * A) and weights are cached when they fit in cache_gb (else rebuilt on each use)."""
        dev = self.device
        n = len(X)
        feats = {}
        for ci in self.cinfo_:
            for c, m in zip(ci["comp"], ci["margs"]):
                key = (c, id(m))
                if key not in feats:
                    st, W = m.local(X[c].to_numpy())
                    feats[key] = (torch.tensor(st, device=dev), torch.tensor(W, dtype=DT, device=dev))
        rows = dict(n=n, feats=feats, chunks=[])
        budget = self.cache_gb * 2 ** 30 if cache else 0.0
        for grp in self.groups_:
            A = int(np.prod([m.q + 1 for m in self.cinfo_[grp["members"][0]]["margs"]]))
            per = n * A * 12
            gc = max(1, int(1.5e8 // per))                     # members per chunk (about 150 MB when built)
            mem = grp["members"]
            for s in range(0, len(mem), gc):
                sl = mem[s:s + gc]
                need = per * len(sl)
                if need <= budget:
                    rows["chunks"].append([sl, self._chunk_local(sl, rows)])
                    budget -= need
                else:
                    rows["chunks"].append([sl, None])
        return rows

    def _chunk_local(self, sl, rows):
        ii, ww = [], []
        for gi in sl:
            i, w = self._local(self.cinfo_[gi], rows)
            ii.append(i.to(torch.int32))
            ww.append(w)
        return torch.cat(ii, 1), torch.cat(ww, 1)

    def _local(self, ci, rows):
        idx, w = None, None
        for l, (c, m) in enumerate(zip(ci["comp"], ci["margs"])):
            st, W = rows["feats"][(c, id(m))]
            a = st[:, None] + torch.arange(m.q + 1, device=self.device)[None, :]
            stride = int(np.prod(ci["shape"][l + 1:]))
            a = a * stride
            if idx is None:
                idx, w = a, W
            else:
                idx = (idx[:, :, None] + a[:, None, :]).reshape(len(st), -1)
                w = (w[:, :, None] * W[:, None, :]).reshape(len(st), -1)
        return idx + ci["off"], w

    def _get_local(self, gi, rows):
        return self._local(self.cinfo_[gi], rows)

    def _iter_chunks(self, rows):
        for sl, data in rows["chunks"]:
            yield data if data is not None else self._chunk_local(sl, rows)

    def _forward(self, V, rows, comp_ids=None):
        """eta (n, C) = X V. V is (P, C)."""
        t0 = self._tic(fine=True)
        n = rows["n"]
        if comp_ids is not None:
            eta = torch.zeros(n, V.shape[1], dtype=DT, device=self.device)
            for gi in comp_ids:
                idx, w = self._local(self.cinfo_[gi], rows)
                eta += (V[idx] * w[:, :, None]).sum(1)
            return eta
        eta = V[0:1, :].expand(n, -1).clone()
        C = V.shape[1]
        for idx, w in self._iter_chunks(rows):
            nb = max(256, int(self.block_elems // (idx.shape[1] * C)))
            if C == 1:
                for s0 in range(0, n, nb):
                    eta[s0:s0 + nb, 0] += (V[idx[s0:s0 + nb], 0] * w[s0:s0 + nb]).sum(1)
            else:
                for s0 in range(0, n, nb):
                    eta[s0:s0 + nb] += (V[idx[s0:s0 + nb]] * w[s0:s0 + nb, :, None]).sum(1)
        self._toc("forward", t0)
        return eta

    def _adjoint(self, R, rows):
        """X' R (P, C). R is (n, C)."""
        t0 = self._tic(fine=True)
        C = R.shape[1]
        out = torch.zeros(self.P_, C, dtype=DT, device=self.device)
        out[0] = R.sum(0)
        n = R.shape[0]
        for idx, w in self._iter_chunks(rows):
            nb = max(256, int(self.block_elems // (idx.shape[1] * C)))
            for s0 in range(0, n, nb):
                ii, ww = idx[s0:s0 + nb], w[s0:s0 + nb]
                if C == 1:
                    out[:, 0].index_add_(0, ii.reshape(-1), (ww * R[s0:s0 + nb, 0:1]).reshape(-1))
                else:
                    out.index_add_(0, ii.reshape(-1), (ww[:, :, None] * R[s0:s0 + nb, None, :]).reshape(-1, C))
        self._toc("adjoint", t0)
        return self._proj(out)

    # ------------------------------------------------------------------ HAR objective in centered coordinates
    def _rebase_matrix(self, ms, mt):
        """M (K_t, K_s) with B_t M = B_s (exact when the breakpoints of ms are inside those of mt)."""
        key = (id(ms), id(mt))
        if key in self._rebase_cache:
            return self._rebase_cache[key]
        if ms is mt or ms.kind == "cat":
            M = np.eye(ms.K)
        else:
            pts = np.unique(np.concatenate([np.linspace(mt.t[a], mt.t[a + 1], mt.q + 3) for a in range(len(mt.t) - 1)]
                                           + [np.linspace(ms.t[a], ms.t[a + 1], ms.q + 3) for a in range(len(ms.t) - 1)]))
            Bs, Bt = bspline_dense(pts, ms.t, ms.q), bspline_dense(pts, mt.t, mt.q)
            M, *_ = np.linalg.lstsq(Bt, Bs, rcond=None)
            res = float(np.max(np.abs(Bt @ M - Bs)))
            if res > 1e-8:
                raise ValueError(f"HAR with constraint=center needs nested knots ({ms.name}: residual {res:.1e}); "
                                 "use interval counts that divide each other")
        self._rebase_cache[key] = M
        return M

    def _har_center_maps(self, grp):
        """For the HAR penalty in centered coordinates: the map A (centered -> anchored) sends each component to
        its anchored part plus anchored pieces of lower order (the function at the anchor in some modes).
        Store, per proper subset of kept modes, the target offsets and the rebase matrices; and the
        preconditioner terms (x)_l (A_l' R_l A_l) with A_l = I - 1 e_0'."""
        dev = self.device
        members, r = grp["members"], grp["r"]
        comp_of = {ci["comp"]: (gi, ci) for gi, ci in enumerate(self.cinfo_)}
        grp["push"] = []
        for S in itertools.product([0, 1], repeat=r):
            keep = [l for l in range(r) if S[l] == 1]
            if len(keep) in (0, r):
                continue
            tg, mats = [], [[] for _ in keep]
            for g in members:
                ci = self.cinfo_[g]
                sub = tuple(ci["comp"][l] for l in keep)
                if sub not in comp_of:
                    raise ValueError(f"HAR center: sub-component {sub} is missing")
                _, ct = comp_of[sub]
                tg.append(torch.arange(ct["off"], ct["off"] + ct["p"], device=dev))
                for i, l in enumerate(keep):
                    mats[i].append(self._rebase_matrix(ci["margs"][l], ct["margs"][i]))
            grp["push"].append(dict(S=S, keep=keep, tgt=torch.stack(tg),
                                    mats=[torch.tensor(np.stack(mm), dtype=DT, device=dev) for mm in mats]))

        def amat(ci, l):
            K = ci["shape"][l]
            A = np.eye(K)
            if ci["cons"][l]:
                A[:, 0] -= 1.0
            mm = ci["pmask"][l]
            Rm = ci["margs"][l].R * np.outer(mm, mm)
            return A.T @ Rm @ A
        def tens(fn):
            return [torch.tensor(np.stack([fn(self.cinfo_[g], l, k) for k, g in enumerate(members)]), dtype=DT,
                                 device=dev) for l in range(r)]
        ones = torch.ones(len(members), dtype=DT, device=dev)
        own_key = (grp["order"], grp["tsig"])
        grp["pre_terms"] = [(ones, tens(lambda ci, l, k: amat(ci, l)), grp["order"], own_key,
                             torch.tensor(members, dtype=torch.long, device=dev))]
        # diagonal-block part of A' P A from the pieces pushed to lower-order components (Kronecker terms):
        # kept mode l: A_l' M_l' R_tgt M_l A_l; dropped mode: e0 e0'
        for ps in grp["push"]:
            keep = ps["keep"]
            ct0 = comp_of[tuple(self.cinfo_[members[0]]["comp"][l] for l in keep)][1]
            tkey = (ct0["order"], ct0["tsig"])

            def fn(ci, l, k, ps=ps, keep=keep):
                K = ci["shape"][l]
                if not ps["S"][l]:
                    E = np.zeros((K, K))
                    E[0, 0] = 1.0
                    return E
                i = keep.index(l)
                ct = comp_of[tuple(ci["comp"][ll] for ll in keep)][1]
                mm = ct["pmask"][i]
                Rt = ct["margs"][i].R * np.outer(mm, mm)
                A = np.eye(K)
                if ci["cons"][l]:
                    A[:, 0] -= 1.0
                MA = ps["mats"][i][k].cpu().numpy() @ A
                return MA.T @ Rt @ MA
            tcid = torch.tensor([comp_of[tuple(self.cinfo_[g]["comp"][l] for l in keep)][0] for g in members],
                                dtype=torch.long, device=dev)
            grp["pre_terms"].append((ones, tens(fn), ct0["order"], tkey, tcid))

    def _anchor_map(self, U):
        """Centered coefficients U (P, C) -> anchored coefficients (same function). Linear and differentiable."""
        V = torch.zeros_like(U)
        V = V.index_add(0, torch.zeros(1, dtype=torch.long, device=self.device), U[0:1])
        for grp in self.groups_:
            G, r, C = len(grp["members"]), grp["r"], U.shape[1]
            T = U[grp["gidx"]].reshape(G, *grp["shape"], C)
            if not grp["center"]:
                V = V.index_add(0, grp["gidx"].reshape(-1), T.reshape(G * grp["p"], C))
                continue
            # own anchored part: (I - 1 e0') on every mode
            Tt = T
            for l in range(r):
                Tt = Tt - Tt.select(1 + l, 0).unsqueeze(1 + l)
            V = V.index_add(0, grp["gidx"].reshape(-1), Tt.reshape(G * grp["p"], C))
            # the corner value goes to the intercept
            c0 = T
            for l in range(r - 1, -1, -1):
                c0 = c0.select(1 + l, 0)
            V = V.index_add(0, torch.zeros(1, dtype=torch.long, device=self.device), c0.sum(0, keepdim=True))
            for ps in grp["push"]:
                Tt = T
                for l in range(r - 1, -1, -1):
                    if ps["S"][l] == 0:
                        Tt = Tt.select(1 + l, 0)
                for pos in range(len(ps["keep"])):
                    Tt = Tt - Tt.select(1 + pos, 0).unsqueeze(1 + pos)
                Tt = self._modeprod(ps["mats"], Tt, len(ps["keep"]))
                V = V.index_add(0, ps["tgt"].reshape(-1), Tt.reshape(-1, C))
        return V

    def _anchor_map_T(self, Q):
        """Adjoint of _anchor_map: Q (P, C) in anchored coordinates -> centered coordinates."""
        U = torch.zeros_like(Q)
        U[0] = Q[0]
        for grp in self.groups_:
            G, r, C = len(grp["members"]), grp["r"], Q.shape[1]
            Qg = Q[grp["gidx"]].reshape(G, *grp["shape"], C)
            if not grp["center"]:
                U[grp["gidx"].reshape(-1)] += Qg.reshape(G * grp["p"], C)
                continue
            acc = Qg.clone()
            for l in range(r):                                  # adjoint of (I - 1 e0') is (I - e0 1')
                sm = acc.sum(1 + l)
                acc.select(1 + l, 0).sub_(sm)
            corner = acc
            ix = (slice(None),) + (0,) * r
            acc[ix] += Q[0].unsqueeze(0)                         # corner value -> intercept
            for ps in grp["push"]:
                Y = Q[ps["tgt"]].reshape(G, *[int(m.shape[1]) for m in ps["mats"]], C)
                Y = self._modeprod([m.transpose(1, 2) for m in ps["mats"]], Y, len(ps["keep"]))
                Y = Y.clone()
                for pos in range(len(ps["keep"])):
                    sm = Y.sum(1 + pos)
                    Y.select(1 + pos, 0).sub_(sm)
                ix = (slice(None),) + tuple(slice(None) if ps["S"][l] else 0 for l in range(r))
                acc[ix] += Y
            U[grp["gidx"].reshape(-1)] += acc.reshape(G * grp["p"], C)
        return U

    def _har_center_penalty(self, U, lam):
        return self._anchor_map_T(self._penalty_raw(self._anchor_map(U), lam))

    # ------------------------------------------------------------------ constraint projector
    def _proj(self, V):
        """Project onto the constrained coefficient space (anchor: zero the anchored entries; center: sum-to-zero)."""
        if self.constraint == "anchor":
            return V * self.mask_
        out = V.clone()
        for grp in self.groups_:
            if not grp["center"]:
                continue
            G, C = len(grp["members"]), V.shape[1]
            Vg = V[grp["gidx"]].reshape(G, *grp["shape"], C)
            out[grp["gidx"].reshape(-1)] = self._modeprod(grp["Pi"], Vg, grp["r"]).reshape(G * grp["p"], C)
        return out

    # ------------------------------------------------------------------ penalty
    @staticmethod
    def _modeprod(Ms, V, r, skip=None):
        """V (G, K_1, .., K_r, C) times M_l (G, a_l, K_l) on each mode l (batched matmuls). skip[l]: identity."""
        for l, M in enumerate(Ms):
            if skip is not None and skip[l]:
                continue
            Vm = V.movedim(1 + l, 1)
            sh = Vm.shape
            out = torch.bmm(M, Vm.reshape(sh[0], sh[1], -1)).reshape(sh[0], M.shape[1], *sh[2:])
            V = out.movedim(1, 1 + l)
        return V

    @staticmethod
    def _kron(Ms, r):
        G = Ms[0].shape[0]
        if r == 1:
            return Ms[0].clone()
        a = int(np.prod([M.shape[1] for M in Ms]))
        b = int(np.prod([M.shape[2] for M in Ms]))
        if r == 2:
            return torch.einsum("gab,gcd->gacbd", Ms[0], Ms[1]).reshape(G, a, b)
        return torch.einsum("gab,gcd,gef->gacebdf", Ms[0], Ms[1], Ms[2]).reshape(G, a, b)

    def _lam_vec(self, grp, lam):
        cm = self.cmult_[grp["cid"]]                         # per-component multipliers (1 unless tuned)
        if isinstance(lam, torch.Tensor):                    # graph mode: lam[order] lives on the device
            return grp["scale"] * lam[grp["order"]] * cm
        return grp["scale"] * float(lam[grp["order"]]) * cm

    def _penalty(self, V, lam):
        if self.constraint == "center" and self.penalty == "har":
            return self._har_center_penalty(V, lam)
        return self._penalty_raw(V, lam)

    def _penalty_raw(self, V, lam):
        out = torch.zeros_like(V)
        for grp in self.groups_:
            G, C = len(grp["members"]), V.shape[1]
            Vg = V[grp["gidx"]].reshape(G, *grp["shape"], C)
            acc = torch.zeros_like(Vg)
            for ti, (coef, Ms) in enumerate(grp["terms"]):
                acc += coef.view(-1, *([1] * (grp["r"] + 1))) * self._modeprod(Ms, Vg, grp["r"], grp["skip"][ti])
            lv = self._lam_vec(grp, lam).view(-1, *([1] * (grp["r"] + 1)))
            out[grp["gidx"].reshape(-1)] = (lv * acc).reshape(G * grp["p"], C)
        return out

    def _dense_penalty(self, grp, sl=slice(None), lam=None):
        """Dense lambda-weighted penalty blocks (G_sl, p, p) for the preconditioner."""
        P = None
        if "pre_terms" in grp:
            terms = [(coef * self.type_scale_[tkey] * float(lam[o]) * self.cmult_[cid], Ms)
                     for coef, Ms, o, tkey, cid in grp["pre_terms"]]
        else:
            lv = self._lam_vec(grp, lam)
            terms = [(coef * lv, Ms) for coef, Ms in grp["terms"]]
        for coef, Ms in terms:
            D = self._kron([M[sl] for M in Ms], grp["r"])
            D.mul_(coef[sl].view(-1, 1, 1))
            if P is None:
                P = D
            else:
                P += D
                del D
        return P

    def _set_scales(self, rows):
        """scale per component type = sum tr(X_g'X_g) / sum tr(P_g) over the type (unit row weights)."""
        trG = np.zeros(len(self.cinfo_))
        for gi in range(len(self.cinfo_)):
            idx, w = self._get_local(gi, rows)
            m = self.amask_[idx.reshape(-1), 0].reshape(idx.shape)
            trG[gi] = float(((w ** 2) * m).sum())
        trP = {}
        for grp in self.groups_:
            tr = torch.zeros(len(grp["members"]), dtype=DT, device=self.device)
            for coef, Ms in grp["terms"]:
                prod = torch.ones_like(tr)
                for M in Ms:
                    prod = prod * torch.diagonal(M, dim1=1, dim2=2).sum(1)
                tr += coef * prod
            for g, v in zip(grp["members"], tr.tolist()):
                trP[g] = v
        bytype = defaultdict(lambda: [0.0, 0.0])
        for gi, ci in enumerate(self.cinfo_):
            bytype[(ci["order"], ci["tsig"])][0] += trG[gi]
            bytype[(ci["order"], ci["tsig"])][1] += trP[gi]
        wfac = 1.0
        if self.normalize and getattr(self, "task_", "regression") != "regression" and getattr(self, "ybar_", None) is not None:
            wfac = float(np.mean(self.ybar_ * (1 - self.ybar_)))       # GLM: Hessian weight of the null model
        self.type_scale_ = {k: (wfac * v[0] / v[1] if (self.normalize and v[1] > 0) else 1.0) for k, v in bytype.items()}
        for grp in self.groups_:
            s = self.type_scale_[(grp["order"], grp["tsig"])]
            grp["scale"] = torch.full((len(grp["members"]),), s, dtype=DT, device=self.device)

    # ------------------------------------------------------------------ preconditioner
    def _gram_blocks(self, rows, w):
        """Per group: (G, p, p) blocks sum_i w_i x_ig x_ig' (w: (n,) row weights)."""
        t0 = self._tic()
        out = []
        n = rows["n"]
        for grp in self.groups_:
            G, p = len(grp["members"]), grp["p"]
            Gm = torch.zeros(G * p * p, dtype=DT, device=self.device)
            for k, gi in enumerate(grp["members"]):
                idx, lw = self._get_local(gi, rows)
                li = idx - self.cinfo_[gi]["off"]
                A = li.shape[1]
                ch = max(1, int(4e7 // (A * A)))
                for s in range(0, n, ch):
                    a = li[s:s + ch]
                    b = lw[s:s + ch] * torch.sqrt(w[s:s + ch])[:, None]
                    fi = (a[:, :, None] * p + a[:, None, :]).reshape(-1) + k * p * p
                    Gm.index_add_(0, fi, (b[:, :, None] * b[:, None, :]).reshape(-1))
            out.append(Gm.reshape(G, p, p))
        self._toc("gram", t0)
        return out

    def _precond(self, grams, lam, gscale=1.0, wsum=1.0, out=None):
        """Cholesky factors of gscale * G_g + lambda P_g (+ identity on anchored coordinates). Members are done
        in small chunks to bound the temporary memory."""
        t0 = self._tic()
        facs = []
        for grp, Gm in zip(self.groups_, grams):
            G, p = len(grp["members"]), grp["p"]
            pr = grp["p_red"] if grp["center"] else p
            L = out["facs"][len(facs)] if out is not None else torch.empty(G, pr, pr, dtype=DT, device=self.device)
            mkall = self.mask_[grp["gidx"].reshape(-1), 0].reshape(G, p)
            lv = self._lam_vec(grp, lam)
            cs = max(1, int(1.5e7 // (p * p)))           # members per chunk: about 120 MB temporaries
            for s0 in range(0, G, cs):
                sl = slice(s0, min(G, s0 + cs))
                M = self._dense_penalty(grp, sl, lam)
                M.add_(Gm[sl], alpha=gscale)
                mk = mkall[sl]
                M.mul_(mk[:, :, None] * mk[:, None, :])
                if grp["center"]:
                    Zk = self._kron([z[sl] for z in grp["Z"]], grp["r"])
                    M = torch.bmm(Zk.transpose(1, 2), torch.bmm(M, Zk))
                    del Zk
                    mk = torch.ones(M.shape[0], M.shape[1], dtype=DT, device=self.device)
                dg = torch.diagonal(M, dim1=1, dim2=2)
                dg.add_(1.0 - mk)
                jit = 1e-11 * dg.mean(1).clamp_min(1e-300)
                tot = torch.zeros_like(jit)
                for _ in range(8):
                    Lc, info = torch.linalg.cholesky_ex(M)
                    if int(info.max()) == 0:
                        break
                    dg.add_(jit[:, None])
                    tot += jit
                    jit = jit * 100
                L[sl] = torch.cholesky_inverse(Lc)              # explicit block inverse: bmm in each PCG step
                del M, Lc
            facs.append(L)
        self._toc("precond", t0)
        w0 = torch.full((1,), 1.0 / max(gscale * wsum, 1e-300), dtype=DT, device=self.device)
        if out is not None:
            out["w0"].copy_(w0)
            return out
        return dict(facs=facs, w0=w0)

    def _apply_prec(self, pre, R):
        Z = torch.zeros_like(R)
        Z[0] = R[0] * pre["w0"]
        for grp, L in zip(self.groups_, pre["facs"]):
            G = len(grp["members"])
            Rg = R[grp["gidx"]]                                   # (G, p, C)
            if grp["center"]:
                C = R.shape[1]
                Rr = self._modeprod(grp["Zt"], Rg.reshape(G, *grp["shape"], C), grp["r"]).reshape(G, grp["p_red"], C)
                Sr = torch.bmm(L, Rr).reshape(G, *grp["shape_red"], C)
                Z[grp["gidx"].reshape(-1)] = self._modeprod(grp["Z"], Sr, grp["r"]).reshape(G * grp["p"], C)
                continue
            Z[grp["gidx"].reshape(-1)] = torch.bmm(L, Rg).reshape(G * grp["p"], -1)
        return self._proj(Z)

    # ------------------------------------------------------------------ PCG
    def _pcg(self, rows, W, lam, B, X0, pre, tol):
        if self.use_graph and self.device.type == "cuda":
            return self._pcg_graph(rows, W, lam, B, X0, pre, tol)
        return self._pcg_eager(rows, W, lam, B, X0, pre, tol)

    def _static_pre(self, rows, C):
        """The preconditioner buffers of the captured graph for (rows, C), when they exist (no second copy)."""
        if not (self.use_graph and self.device.type == "cuda"):
            return None
        st = self._gstate.get((id(rows), C))
        return st["pre"] if st is not None else None

    def _pcg_graph(self, rows, W, lam, B, X0, pre, tol):
        """PCG with the iteration body captured in a CUDA graph (graph_k iterations per replay). The graph reads
        lambda, the row weights and the preconditioner from static device buffers."""
        t0 = self._tic()
        C = B.shape[1]
        key = (id(rows), C)
        st = self._gstate.get(key)
        if st is None:
            st = dict(W=torch.zeros_like(W.expand(rows["n"], C)).contiguous(), X=torch.zeros_like(B),
                      R=torch.zeros_like(B), P=torch.zeros_like(B), rz=torch.zeros(C, dtype=DT, device=self.device),
                      bn=torch.ones(C, dtype=DT, device=self.device), rel=torch.zeros(C, dtype=DT, device=self.device),
                      lam=torch.zeros(4, dtype=DT, device=self.device),
                      pre=dict(facs=[torch.zeros_like(f) for f in pre["facs"]], w0=torch.zeros(1, dtype=DT, device=self.device)))
            self._gstate[key] = st
        st["W"].copy_(W.expand(rows["n"], C))
        for o, v in lam.items():
            st["lam"][o] = float(v)
        if pre is not st["pre"]:
            for a, b in zip(st["pre"]["facs"], pre["facs"]):
                a.copy_(b)
            st["pre"]["w0"].copy_(pre["w0"])
        sW, slam, spre = st["W"], st["lam"], st["pre"]

        def A(V):
            return self._adjoint(sW * self._forward(V, rows), rows) + self._proj(self._penalty(V, slam))

        def body():
            AP = A(st["P"])
            alpha = st["rz"] / (st["P"] * AP).sum(0).clamp_min(1e-300)
            st["X"].add_(alpha * st["P"])
            st["R"].sub_(alpha * AP)
            Z = self._apply_prec(spre, st["R"])
            rzn = (st["R"] * Z).sum(0)
            beta = rzn / st["rz"].clamp_min(1e-300)
            st["P"].mul_(beta).add_(Z)
            st["rz"].copy_(rzn)
            st["rel"].copy_(torch.linalg.norm(st["R"], dim=0) / st["bn"])

        def init():
            st["X"].copy_(self._proj(X0))
            Bp = self._proj(B)
            st["bn"].copy_(torch.linalg.norm(Bp, dim=0).clamp_min(1e-300))
            st["R"].copy_(Bp - A(st["X"]))
            Z = self._apply_prec(spre, st["R"])
            st["P"].copy_(Z)
            st["rz"].copy_((st["R"] * Z).sum(0))

        init()
        if "graph" not in st:
            sm = torch.cuda.Stream()
            sm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sm):
                for _ in range(2):
                    body()
            torch.cuda.current_stream().wait_stream(sm)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(self.graph_k):
                    body()
            st["graph"] = g
            init()
        it = 0
        while it < self.maxit:
            st["graph"].replay()
            it += self.graph_k
            if float(st["rel"].max()) < tol:
                break
        self.pcg_its.append(it)
        self._toc("pcg", t0)
        return st["X"].clone()

    def _pcg_eager(self, rows, W, lam, B, X0, pre, tol):
        """Solve (X' diag(W_c) X + P) v_c = B_c for every column c. W (n, C)."""
        t0 = self._tic()

        def A(V):
            return self._adjoint(W * self._forward(V, rows), rows) + self._proj(self._penalty(V, lam))

        X = self._proj(X0)
        Bp = self._proj(B)
        Rr = Bp - A(X)
        bn = torch.linalg.norm(Bp, dim=0).clamp_min(1e-300)
        Z = self._apply_prec(pre, Rr)
        Pp = Z.clone()
        rz = (Rr * Z).sum(0)
        it = 0
        for it in range(1, self.maxit + 1):
            AP = A(Pp)
            alpha = rz / (Pp * AP).sum(0).clamp_min(1e-300)
            X += alpha * Pp
            Rr -= alpha * AP
            if it % 5 == 0 or it == self.maxit:                  # one host sync per 5 iterations
                rel = torch.linalg.norm(Rr, dim=0) / bn
                if float(rel.max()) < tol:
                    break
            Z = self._apply_prec(pre, Rr)
            rz_new = (Rr * Z).sum(0)
            Pp = Z + (rz_new / rz.clamp_min(1e-300)) * Pp
            rz = rz_new
        self.pcg_its.append(it)
        self._toc("pcg", t0)
        return X

    # ------------------------------------------------------------------ fits at fixed lambda
    def _fit_ls(self, rows, y, wrow, lam, V0, tol, grams=None, gscale=1.0):
        W = wrow[:, None]
        if grams is None:
            grams, gscale = self._gram_blocks(rows, wrow), 1.0
        pre = self._precond(grams, lam, gscale, float(wrow.sum()), out=self._static_pre(rows, y.shape[1]))
        B = self._adjoint(W * y, rows)
        return self._pcg(rows, W, lam, B, V0, pre, tol)

    def _nll(self, eta, Y, wrow):
        if self.task_ == "binary":
            return float((wrow * (torch.nn.functional.softplus(eta[:, 0]) - Y[:, 0] * eta[:, 0])).sum())
        return float((wrow * (torch.logsumexp(eta, 1) - (Y * eta).sum(1))).sum())

    def _probs(self, eta):
        if self.task_ == "binary":
            return torch.sigmoid(eta)
        return torch.softmax(eta, 1)

    def _fit_glm(self, rows, Y, wrow, lam, V0, tol, max_newton=30):
        V = V0.clone()
        eta = self._forward(V, rows)
        obj = self._nll(eta, Y, wrow) + 0.5 * float((V * self._penalty(V, lam)).sum())
        for it in range(max_newton):
            Pr = self._probs(eta)
            Wc = (Pr * (1 - Pr)).clamp_min(1e-10) * wrow[:, None]
            grad = self._adjoint(wrow[:, None] * (Y - Pr), rows) - self._proj(self._penalty(V, lam))
            grams = self._gram_blocks(rows, Wc.mean(1))
            pre = self._precond(grams, lam, 1.0, float(Wc.mean(1).sum()), out=self._static_pre(rows, Y.shape[1]))
            del grams
            D = self._pcg(rows, Wc, lam, grad, torch.zeros_like(V), pre, max(tol, 1e-7))
            step, ok = 1.0, False
            ed = self._forward(D, rows)
            for _ in range(20):
                Vn = V + step * D
                en = eta + step * ed
                on = self._nll(en, Y, wrow) + 0.5 * float((Vn * self._penalty(Vn, lam)).sum())
                if on <= obj + 1e-12 * abs(obj):
                    ok = True
                    break
                step *= 0.5
            if not ok:
                break
            dec = obj - on
            V, eta, obj = Vn, en, on
            if dec < 1e-9 * max(abs(obj), 1.0):
                break
        self.newton_its_.append(it + 1)
        return V

    def _fit_fixed(self, rows, Yt, wrow, lam, V0, tol, grams=None, gscale=1.0):
        if self.task_ == "regression":
            return self._fit_ls(rows, Yt, wrow, lam, V0, tol, grams, gscale)
        return self._fit_glm(rows, Yt, wrow, lam, V0, tol)

    def _score(self, eta, Yt, sel):
        if self.task_ == "regression":
            return float(((eta[sel] - Yt[sel]) ** 2).sum())
        return self._nll(eta[sel], Yt[sel], torch.ones(int(sel.sum()), dtype=DT, device=self.device))

    # ------------------------------------------------------------------ per-component lambdas (gradient CV)
    def _block_inner(self, A, B, lam):
        """Per component g: sum over its coordinates of A * (P_lambda B) (both (P, C)); for the HAR penalty in
        centered coordinates the sums are in anchored coordinates. Returns (n_components,)."""
        if self.constraint == "center" and self.penalty == "har":
            A, B = self._anchor_map(A), self._anchor_map(B)
        Q = self._penalty_raw(B, lam)
        out = torch.zeros(len(self.cinfo_), dtype=DT, device=self.device)
        for grp in self.groups_:
            G = len(grp["members"])
            v = (A[grp["gidx"]] * Q[grp["gidx"]]).reshape(G, -1).sum(1)
            out.index_add_(0, grp["cid"], v)
        return out

    def _cv_component(self, rows, Yt, foldid, lam, warm, maxiter=30, bound=4.0):
        """Tune log10 per-component multipliers d_g (lambda_g = lambda_order * scale * 10^d_g) by L-BFGS-B on the
        K-fold CV loss. Gradient by implicit differentiation: dL/dlog(lambda_g) = c sum_k a_k' (lambda_g P_g b_k),
        a_k = H_k^-1 X_heldout' r_k (one adjoint solve per fold). Training rows only."""
        from scipy.optimize import minimize
        n, F = rows["n"], self.n_folds
        fmask = [torch.tensor(foldid == k, device=self.device) for k in range(F)]
        grams_all = self._gram_blocks(rows, torch.ones(n, dtype=DT, device=self.device)) \
            if self.task_ == "regression" else None
        aw = [torch.zeros_like(w) for w in warm]
        hist = []
        ln10 = math.log(10.0)

        def fg(d):
            trim_working_set()
            self.cmult_.copy_(torch.tensor(10.0 ** d, dtype=DT, device=self.device))
            tot = 0.0
            grad = torch.zeros(len(self.cinfo_), dtype=DT, device=self.device)
            for k in range(F):
                wrow = (~fmask[k]).to(DT)
                V = self._fit_fixed(rows, Yt, wrow, lam, warm[k], self.tol_cv, grams_all, (F - 1) / F)
                warm[k] = V
                eta = self._forward(V, rows)
                tot += self._score(eta, Yt, fmask[k])
                hm = fmask[k].to(DT)[:, None]
                if self.task_ == "regression":
                    R = (Yt - eta) * hm
                    W = wrow[:, None]
                    cfac = 2.0
                else:
                    Pr = self._probs(eta)
                    R = (Yt - Pr) * hm
                    W = (Pr * (1 - Pr)).clamp_min(1e-10) * wrow[:, None]
                    cfac = 1.0
                rhs = self._adjoint(R, rows)
                if self.task_ == "regression":
                    pre = self._precond(grams_all, lam, (F - 1) / F, float(wrow.sum()))
                else:
                    pre = self._precond(self._gram_blocks(rows, W.mean(1)), lam, 1.0, float(W.mean(1).sum()))
                a = self._pcg(rows, W, lam, rhs, aw[k], pre, self.tol_cv)
                aw[k] = a
                grad += cfac * self._block_inner(a, V, lam)
            f = tot / n
            g = (grad / n * ln10).cpu().numpy()                  # d f / d log10 lambda_g
            hist.append(f)
            self._log(f"  [cv-comp] eval {len(hist)}: cv {f:.6f}  |g| {np.linalg.norm(g):.2e}  d range "
                      f"[{d.min():.2f}, {d.max():.2f}]")
            return f, g

        d0 = np.zeros(len(self.cinfo_))
        res = minimize(fg, d0, jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * len(d0),
                       options=dict(maxiter=maxiter, maxfun=maxiter + 10))
        f0 = hist[0]
        best = int(np.argmin(hist))
        d = res.x if res.fun <= f0 else d0
        self.cmult_.copy_(torch.tensor(10.0 ** d, dtype=DT, device=self.device))
        return dict(d=d, cv0=f0, cv=float(min(res.fun, f0)), n_eval=len(hist), at_bound=int(np.sum(np.abs(d) > bound - 1e-6)),
                    success=bool(res.success))

    # ------------------------------------------------------------------ CV search
    def _cv_search(self, rows, Yt, foldid, orders, desc="cv", start=None):
        n = rows["n"]
        F = self.n_folds
        fmask = [torch.tensor(foldid == k, device=self.device) for k in range(F)]
        V0 = self._init_V(Yt)
        warm = [V0.clone() for _ in range(F)]
        cache = {}
        grams_all = self._gram_blocks(rows, torch.ones(n, dtype=DT, device=self.device)) \
            if self.task_ == "regression" else None
        lo, hi = self.lam_bounds
        best_oof = {}

        def evaluate(key):
            if key in cache:
                return cache[key]
            trim_working_set()
            lam = {o: 10.0 ** key[i] for i, o in enumerate(orders)}
            tot = 0.0
            oof = torch.zeros(n, Yt.shape[1], dtype=DT, device=self.device)
            for k in range(F):
                wrow = (~fmask[k]).to(DT)
                V = self._fit_fixed(rows, Yt, wrow, lam, warm[k], self.tol_cv, grams_all, (F - 1) / F)
                warm[k] = V
                eta = self._forward(V, rows)
                oof[fmask[k]] = eta[fmask[k]]
                tot += self._score(eta, Yt, fmask[k])
            cache[key] = tot / n
            best_oof[key] = oof
            self._log(f"  [{desc}] log10 lam {dict(zip(orders, key))}: cv {tot / n:.6f}  pcg its {self.pcg_its[-F:]}")
            return cache[key]

        pbar = tqdm(desc=desc, disable=not self.verbose, leave=False)
        # stage 1: tied lambda path, high to low
        best, bad, prev = None, 0, None
        a = self.tied_start
        if start is not None:                      # warm start point: skip the tied path
            best = tuple(round(v, 4) for v in start)
            evaluate(best)
            a = lo - 10.0
        while a >= lo - 1e-9:
            key = tuple([round(a, 4)] * len(orders))
            s = evaluate(key)
            pbar.update(1)
            if best is None or s < cache[best]:
                best, bad = key, 0
            else:
                bad += 1
                if bad >= 2:
                    break
            a -= 1.0
        # stage 2: coordinate search
        for step in self.steps:
            for _ in range(8):
                improved = False
                for d in range(len(orders)):
                    for sgn in (+1, -1):
                        cand = list(best)
                        cand[d] = round(cand[d] + sgn * step, 4)
                        if not (lo - 1e-9 <= cand[d] <= hi + 1e-9):
                            continue
                        cand = tuple(cand)
                        s = evaluate(cand)
                        pbar.update(1)
                        if s < cache[best] - 1e-12:
                            best, improved = cand, True
                if not improved:
                    break
        pbar.close()
        edges = {o: bool(abs(best[i] - lo) < 1e-9 or abs(best[i] - hi) < 1e-9) for i, o in enumerate(orders)}
        return best, cache, edges, best_oof[best]

    def _init_V(self, Yt):
        V = torch.zeros(self.P_, Yt.shape[1], dtype=DT, device=self.device)
        if self.task_ == "regression":
            V[0] = Yt.mean(0)
        elif self.task_ == "binary":
            p = Yt.mean().clamp(1e-6, 1 - 1e-6)
            V[0] = torch.log(p / (1 - p))
        else:
            V[0] = torch.log(Yt.mean(0).clamp_min(1e-6))
        return V

    def _targets(self, y):
        Yt = self._targets_raw(y)
        self.ybar_ = Yt.mean(0).cpu().numpy()
        return Yt

    def _targets_raw(self, y):
        y = np.asarray(y)
        if self.task_ == "regression":
            return torch.tensor(y, dtype=DT, device=self.device)[:, None]
        if self.task_ == "binary":
            return torch.tensor(y.astype(np.float64), dtype=DT, device=self.device)[:, None]
        self.classes_ = np.unique(y)
        Yt = (y[:, None] == self.classes_[None, :]).astype(np.float64)
        return torch.tensor(Yt, dtype=DT, device=self.device)

    # ------------------------------------------------------------------ triple screening (training rows only)
    def _screen_triples(self, rows_main, X, oof, Yt, foldid):
        """Rank all triples by the K-fold CV gain of a small ridge fit of the OOF working residual."""
        t0 = time.perf_counter()
        res = (Yt - oof) if self.task_ == "regression" else (Yt - self._probs(oof))     # (n, C) working residual
        cols = [c for c in self.cols_]
        cand = list(itertools.combinations(cols, 3))
        cons_save, self.constraint = self.constraint, "anchor"          # the screen uses anchored triples only
        save = self._save_struct()
        self._setup(cand, order_override={t: 9 for t in cand})
        rows = self._prep_rows(X, cache=False)
        gains = []
        fm = [torch.tensor(foldid == k, device=self.device) for k in range(self.n_folds)]
        for gi, ci in enumerate(self.cinfo_):
            idx, w = self._local(ci, rows)
            li = idx - ci["off"]
            p = ci["p"]
            am = np.ones(1)
            for K in ci["shape"]:
                e = np.ones(K)
                e[0] = 0.0
                am = np.multiply.outer(am, e)
            mk = torch.tensor(am.reshape(-1), dtype=DT, device=self.device)      # anchored screen basis
            gain = 0.0
            for k in range(self.n_folds):
                tr = ~fm[k]
                a, b = li[tr], w[tr]
                G = torch.zeros(p * p, dtype=DT, device=self.device)
                G.index_add_(0, (a[:, :, None] * p + a[:, None, :]).reshape(-1), (b[:, :, None] * b[:, None, :]).reshape(-1))
                G = G.reshape(p, p) * mk[:, None] * mk[None, :]
                C = res.shape[1]
                rhs = torch.zeros(p, C, dtype=DT, device=self.device)
                rhs.index_add_(0, a.reshape(-1), (b[:, :, None] * res[tr][:, None, :]).reshape(-1, C))
                rhs = rhs * mk[:, None]
                lamr = 1e-3 * torch.diagonal(G).mean() + 1e-12
                beta = torch.linalg.solve(G + lamr * torch.eye(p, dtype=DT, device=self.device), rhs)
                pr = (beta[li[fm[k]]] * w[fm[k]][:, :, None]).sum(1)
                gain += float((res[fm[k]] ** 2).sum() - ((res[fm[k]] - pr) ** 2).sum())
            gains.append((gain / rows["n"], ci["comp"]))
        self._load_struct(save)
        self.constraint = cons_save
        gains.sort(key=lambda z: -z[0])
        self.timers["triple_screen"] += time.perf_counter() - t0
        return gains

    _STRUCT = ("comps_", "cinfo_", "P_", "mask_", "amask_", "cmult_", "groups_", "type_scale_")

    def _save_struct(self):
        return {k: getattr(self, k) for k in self._STRUCT if hasattr(self, k)}

    def _load_struct(self, d):
        for k, v in d.items():
            setattr(self, k, v)
        self._gstate = {}

    # ------------------------------------------------------------------ public API
    def fit(self, X, y, task="regression", foldid=None):
        t_all = time.perf_counter()
        self.task_ = task
        self.newton_its_ = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        X = X.reset_index(drop=True)
        n = len(X)
        if foldid is None:
            foldid = np.random.default_rng(self.seed + 5).permutation(n) % self.n_folds
        foldid = np.asarray(foldid)
        t0 = time.perf_counter()
        self._build_marginals(X)
        Yt = self._targets(y)
        self.timers["marginals"] += time.perf_counter() - t0
        comps = self._components(self.triples if isinstance(self.triples, (list, tuple)) else None)
        t0 = time.perf_counter()
        self._setup(comps)
        rows = self._prep_rows(X)
        self._set_scales(rows)
        self.timers["setup"] += time.perf_counter() - t0
        orders = sorted({ci["order"] for ci in self.cinfo_})
        best, cache, edges, oof = self._cv_search(rows, Yt, foldid, orders, desc=f"cv{orders}")
        self.cv_ = dict(orders=orders, best=best, curve={str(k): v for k, v in cache.items()}, edges=edges,
                        score=cache[best])
        self.triple_info_ = None
        if self.triples == "auto":
            gains = self._screen_triples(rows, X, oof, Yt, foldid)
            sel = [t for g, t in gains[:self.n_triples] if g > 0]
            self.triple_info_ = dict(top=[(round(g, 6), list(t)) for g, t in gains[:10]], selected=[list(t) for t in sel])
            self._log(f"  triple screen top: {self.triple_info_['top'][:6]}")
            if sel:
                cv2 = self.cv_
                save = self._save_struct()
                del rows
                self._setup(comps + sel)
                rows = self._prep_rows(X)
                self._set_scales(rows)
                orders3 = sorted({ci["order"] for ci in self.cinfo_})
                st3 = [best[orders.index(o)] if o in orders else best[-1] for o in orders3]
                b3, c3, e3, _ = self._cv_search(rows, Yt, foldid, orders3, desc=f"cv{orders3}", start=st3)
                self.triple_info_["cv_ga2m"], self.triple_info_["cv_ga3m"] = cv2["score"], c3[b3]
                if c3[b3] < cv2["score"]:
                    self.cv_ = dict(orders=orders3, best=b3, curve={str(k): v for k, v in c3.items()}, edges=e3,
                                    score=c3[b3])
                    best, orders = b3, orders3
                    self.triple_info_["used"] = True
                else:
                    self.triple_info_["used"] = False
                    del rows
                    self._load_struct(save)
                    rows = self._prep_rows(X)
        self.lam_ = {o: 10.0 ** best[i] for i, o in enumerate(orders)}
        self.comp_info_ = None
        if self.lam_mode == "component":
            t0 = time.perf_counter()
            warm = [self._init_V(Yt) for _ in range(self.n_folds)]
            ci = self._cv_component(rows, Yt, foldid, self.lam_, warm, maxiter=self.comp_maxiter)
            names = [":".join(c["comp"]) for c in self.cinfo_]
            self.comp_info_ = dict(cv_order=ci["cv0"], cv_comp=ci["cv"], n_eval=ci["n_eval"], at_bound=ci["at_bound"],
                                   d={nm: round(float(v), 2) for nm, v in zip(names, ci["d"])})
            self.cv_["score_comp"] = ci["cv"]
            self.timers["cv_comp"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        wall = torch.ones(n, dtype=DT, device=self.device)
        self.V_ = self._fit_fixed(rows, Yt, wall, self.lam_, self._init_V(Yt), self.tol_final)
        self.timers["final_fit"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        self.edf_ = self._edf(rows, Yt, wall) if self.n_probe else None
        self.timers["edf"] += time.perf_counter() - t0
        self.n_ = n
        self.wmarg_ = self._marginal_means(rows)
        self.timers["total"] = time.perf_counter() - t_all
        self.peak_vram_gb_ = (torch.cuda.max_memory_allocated() / 2 ** 30) if self.device.type == "cuda" else 0.0
        return self

    def fit_fixed(self, X, y, lam, task="regression", tol=1e-11):
        """Fit at fixed lambdas (dict order -> value; multiplied by the type scales unless normalize=False)."""
        self.task_ = task
        self.newton_its_ = []
        X = X.reset_index(drop=True)
        self._build_marginals(X)
        Yt = self._targets(y)
        self._setup(self._components(self.triples if isinstance(self.triples, (list, tuple)) else None))
        rows = self._prep_rows(X)
        self._set_scales(rows)
        self.lam_ = dict(lam)
        w = torch.ones(len(X), dtype=DT, device=self.device)
        self.V_ = self._fit_fixed(rows, Yt, w, self.lam_, self._init_V(Yt), tol)
        self.n_ = len(X)
        self.wmarg_ = self._marginal_means(rows)
        return self

    def _edf(self, rows, Yt, wrow):
        """Hutchinson estimate of tr((X'WX + P)^-1 X'WX), total and per order."""
        g = torch.Generator(device=self.device).manual_seed(self.seed + 77)
        if self.task_ == "regression":
            W = wrow[:, None]
        else:
            Pr = self._probs(self._forward(self.V_, rows))
            W = (Pr * (1 - Pr)).mean(1, keepdim=True) * wrow[:, None]
        grams = self._gram_blocks(rows, W[:, 0])
        pre = self._precond(grams, self.lam_, 1.0, float(W.sum()))
        del grams
        Z = (torch.randint(0, 2, (self.P_, self.n_probe), generator=g, device=self.device).to(DT) * 2 - 1)
        Z = self._proj(Z)
        prod = torch.zeros_like(Z)
        for j in range(self.n_probe):                     # one probe at a time: reuses the C = 1 graph
            z = Z[:, j:j + 1]
            gz = self._adjoint(W * self._forward(z, rows), rows)
            hz = self._pcg(rows, W, self.lam_, gz, torch.zeros_like(z), pre, 1e-6)
            prod[:, j:j + 1] = z * hz
        out = dict(total=float(prod.sum(0).mean()), total_se=float(prod.sum(0).std() / math.sqrt(self.n_probe)))
        out["intercept"] = float(prod[0].mean())
        for o in sorted({ci["order"] for ci in self.cinfo_}):
            ids = torch.cat([torch.arange(ci["off"], ci["off"] + ci["p"], device=self.device)
                             for ci in self.cinfo_ if ci["order"] == o])
            out[f"order{o}"] = float(prod[ids].sum(0).mean())
        return out

    def _marginal_means(self, rows):
        """w_j = mean over training rows of the marginal basis vector (for purification)."""
        out = {}
        for ci in self.cinfo_:
            for c, m in zip(ci["comp"], ci["margs"]):
                key = (c, id(m))
                if key in out:
                    continue
                st, W = rows["feats"][key]
                v = torch.zeros(m.K, dtype=DT, device=self.device)
                for a in range(W.shape[1]):
                    v.index_add_(0, st + a, W[:, a])
                out[key] = v / rows["n"]
        return out

    # ------------------------------------------------------------------ prediction and decomposition
    def decision_function(self, X, V=None):
        rows = self._prep_rows(X.reset_index(drop=True), cache=False)
        eta = self._forward(self.V_ if V is None else V, rows)
        return eta.cpu().numpy()

    def predict(self, X):
        eta = self.decision_function(X)
        if self.task_ == "regression":
            return eta[:, 0]
        if self.task_ == "binary":
            return (eta[:, 0] > 0).astype(int)
        return self.classes_[eta.argmax(1)]

    def predict_proba(self, X):
        eta = torch.tensor(self.decision_function(X), dtype=DT)
        if self.task_ == "binary":
            p = torch.sigmoid(eta[:, 0]).numpy()
            return np.column_stack([1 - p, p])
        return torch.softmax(eta, 1).numpy()

    def components(self, X, V=None):
        """dict name -> (n, C) component values; 'intercept' -> (C,). The sum equals decision_function."""
        V = self.V_ if V is None else V
        rows = self._prep_rows(X.reset_index(drop=True), cache=False)
        out = {"intercept": V[0].cpu().numpy()}
        for gi, ci in enumerate(self.cinfo_):
            out[":".join(ci["comp"])] = self._forward(V, rows, comp_ids=[gi]).cpu().numpy()
        return out

    def purify(self):
        """The same function in the purified decomposition. Every component has zero mean over each of its
        variables under the product of the empirical training marginals. Exact: coefficient algebra and the
        partition of unity of the bases (no refit). A purified component is a list of pieces
        (marginals, coefficient tensor); a main effect can hold pieces on the main basis and on pair bases.
        Returns dict name -> list of (marginals, tensor (K_1, .., K_r, C)); 'intercept' -> tensor (C,)."""
        V = self.V_
        C = V.shape[1]
        out = defaultdict(list)
        icpt = V[0].clone()
        work = []
        for ci in self.cinfo_:
            T = V[ci["off"]:ci["off"] + ci["p"]].reshape(*ci["shape"], C).clone()
            work.append((ci["comp"], list(ci["margs"]), T))
        # process pieces from high order to low order; pushed-down pieces join the lower-order queue
        queue = defaultdict(list)
        for comp, margs, T in work:
            queue[len(comp)].append((comp, margs, T))
        for r in sorted(queue.keys(), reverse=True):
            for comp, margs, T in queue[r]:
                ws = [self.wmarg_[(c, id(m))] for c, m in zip(comp, margs)]
                for U in itertools.product([0, 1], repeat=r):        # 1: kept (centered) mode, 0: averaged mode
                    Tt = T
                    for l in range(r - 1, -1, -1):
                        if U[l] == 0:
                            Tt = torch.tensordot(Tt, ws[l], dims=([l], [0]))
                    keep = [l for l in range(r) if U[l] == 1]
                    for pos, l in enumerate(keep):
                        Tt = Tt - torch.tensordot(Tt, ws[l], dims=([pos], [0])).unsqueeze(pos)
                    if not keep:
                        icpt = icpt + Tt.reshape(C)
                    elif len(keep) == r:
                        out[comp].append((margs, Tt))
                    else:
                        sub = tuple(comp[l] for l in keep)
                        out[sub].append(([margs[l] for l in keep], Tt))
        res = {"intercept": icpt}
        for k, v in out.items():
            res[k] = v
        return res

    def components_purified(self, X, pur=None):
        """dict name -> (n, C) values of the purified components; their sum + intercept = decision_function."""
        pur = self.purify() if pur is None else pur
        X = X.reset_index(drop=True)
        out = {"intercept": pur["intercept"].cpu().numpy()}
        cache = {}
        for comp, pieces in pur.items():
            if comp == "intercept":
                continue
            tot = None
            for margs, T in pieces:
                val = self._eval_piece(X, comp, margs, T, cache)
                tot = val if tot is None else tot + val
            out[":".join(comp)] = tot.cpu().numpy()
        return out

    def _eval_piece(self, X, comp, margs, T, cache):
        n = len(X)
        idx, w = None, None
        shape = T.shape[:-1]
        for l, (c, m) in enumerate(zip(comp, margs)):
            key = (c, id(m))
            if key not in cache:
                st, W = m.local(X[c].to_numpy())
                cache[key] = (torch.tensor(st, device=self.device), torch.tensor(W, dtype=DT, device=self.device))
            st, W = cache[key]
            a = (st[:, None] + torch.arange(m.q + 1, device=self.device)[None, :]) * int(np.prod(shape[l + 1:]))
            if idx is None:
                idx, w = a, W
            else:
                idx = (idx[:, :, None] + a[:, None, :]).reshape(n, -1)
                w = (w[:, :, None] * W[:, None, :]).reshape(n, -1)
        Tf = T.reshape(-1, T.shape[-1])
        return (Tf[idx] * w[:, :, None]).sum(1)

    def summary(self):
        its = np.array(self.pcg_its) if self.pcg_its else np.zeros(1)
        pfree = int(self.mask_.sum()) if self.constraint == "anchor" else 1 + sum(
            len(g["members"]) * (g["p_red"] if g["center"] else g["p"]) for g in self.groups_)
        s = dict(p=int(self.P_), p_free=pfree, n_components=len(self.cinfo_), constraint=self.constraint,
                 active_per_row=int(1 + sum(int(np.prod([m.q + 1 for m in ci["margs"]])) for ci in self.cinfo_)),
                 lam_log10={str(k): round(math.log10(v), 3) for k, v in self.lam_.items()},
                 lam_edge=getattr(self, "cv_", {}).get("edges"), cv_score=getattr(self, "cv_", {}).get("score"),
                 n_cv_evals=len(getattr(self, "cv_", {}).get("curve", {})), edf=self.edf_ if hasattr(self, "edf_") else None,
                 pcg_its_mean=float(its.mean()), pcg_its_max=int(its.max()), n_solves=len(self.pcg_its),
                 newton_its_mean=float(np.mean(self.newton_its_)) if self.newton_its_ else None,
                 timers={k: round(v, 2) for k, v in self.timers.items()},
                 peak_vram_gb=round(getattr(self, "peak_vram_gb_", 0.0), 3),
                 knots=dict(main=self.knots_main, pair=self.knots_pair, triple=self.knots_triple),
                 degree=self.degree, penalty=self.penalty, rule=self.knot_rule)
        if getattr(self, "triple_info_", None):
            s["triples"] = self.triple_info_
        if getattr(self, "comp_info_", None):
            s["comp_lambda"] = self.comp_info_
        return s
