r"""Component-wise spectral (Demmler-Reinsch) tools for the component-wise GA2M / GA3M engine (round 9, stream E).

The engine is halmodel.primal_ga2m_core.LocalGA2M. This file does not change it. It adds a mixin that replaces the
preconditioner and (optionally) the constraint projector.

Demmler-Reinsch (DR) basis of one component S. C_S = Z_S' X_S' X_S Z_S is the reduced data Gram (Z_S: the centered
coordinates). P_S is the unit penalty of S in the same coordinates (lambda = 1). We solve the pencil with
M = C_S + sigma P_S (always positive definite; sigma = tr C / tr P): M = L L', L^-1 (sigma P) L^-T = Q diag(s) Q',
V = L^-T Q. Then V' C V = diag(1 - s) and V' P V = diag(s / sigma). So for every g and lambda
    (g C_S + lambda P_S)^-1 = V diag(1 / (g a + lambda b)) V',   a = 1 - s, b = s / sigma.
The penalty null space (constant and linear parts, s = 0) gets b = 0. A data-free direction (s = 1) gets a = 0.
The columns of V are in the order smooth (s small) to rough (s large).

Preconditioner modes (argument precond):
  "block"  : the parent block-Jacobi (one dense Cholesky inverse per component, rebuilt for each lambda).
  "dr"     : the same block-Jacobi operator from the cached DR basis. One eigen-solve per Gram; a new lambda only
             changes the diagonal. Mathematically equal to "block" (same PCG iterates). Not for the HAR penalty in
             centered coordinates (that diagonal block has several lambdas).
  "coupled": M = D + G' P_L G. G maps the centered coefficients to the anchored coefficients of the components
             that receive pieces from higher orders (set L: the mains, and the pairs inside selected triples).
             P_L is their penalty. D is block diagonal: the data block of each component, plus the own penalty
             of the components outside L. So M has the exact joint penalty (all main-pair penalty coupling) and
             drops only the cross-component data coupling. M^-1 is applied by the Woodbury identity with the DR
             blocks of D and a dense core of size m = sum of the penalty ranks over L. For a block-diagonal
             penalty (P-spline) L is empty and "coupled" = "dr".
Truncation (argument trunc, needs "dr"): keep the r_S smoothest DR directions of each component. This is a
different estimator (Galerkin restriction of the same objective to span(V_S[:, :r_S])). The DR basis comes from
X only (all training rows), never from y.
Per-feature knots (argument knots_by): dict {(feature, order): basis size} overrides knots_main / knots_pair.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .bspline_ga2m import BSplineGA2MBlock as BSplineGA2M
from .primal_ga2m import PrimalGA2MBlock as PrimalGA2M
from .primal_ga2m_core import DT, LocalGA2M, Marginal


# ============================================================================ dense helpers
def dr_pencil(C, P, eps=1e-13):
    """Batched DR basis of the pencil (C, P). C, P: (G, p, p) symmetric PSD, C + P positive definite on the
    used coordinates. Returns V (G, p, p), a (G, p), b (G, p) with V'CV = diag(a), V'PV = diag(b).
    Columns: s = b / (a + sigma b) ascending (smooth first)."""
    C = 0.5 * (C + C.transpose(1, 2))
    P = 0.5 * (P + P.transpose(1, 2))
    trC = torch.diagonal(C, dim1=1, dim2=2).sum(1)
    trP = torch.diagonal(P, dim1=1, dim2=2).sum(1)
    sig = torch.where(trP > 0, trC / trP.clamp_min(1e-300), torch.ones_like(trC))
    M = C + sig[:, None, None] * P
    dg = torch.diagonal(M, dim1=1, dim2=2)
    jit = 1e-14 * dg.mean(1).clamp_min(1e-300)
    for _ in range(10):
        L, info = torch.linalg.cholesky_ex(M)
        if int(info.max()) == 0:
            break
        M = M + torch.diag_embed(jit[:, None].expand_as(dg))
        jit = jit * 100
    A = torch.linalg.solve_triangular(L, sig[:, None, None] * P, upper=False)          # L^-1 sP
    S = torch.linalg.solve_triangular(L, A.transpose(1, 2), upper=False)              # L^-1 sP L^-T
    S = 0.5 * (S + S.transpose(1, 2))
    s, Q = torch.linalg.eigh(S)
    s = s.clamp(0.0, 1.0)
    V = torch.linalg.solve_triangular(L.transpose(1, 2), Q, upper=True)               # L^-T Q
    a = (1.0 - s).clamp_min(eps)
    b = s / sig[:, None]
    return V, a, b


def _psd_factor(Pm, rtol=1e-12):
    """S with S'S = Pm (rows = numerical rank)."""
    ev, U = np.linalg.eigh(0.5 * (Pm + Pm.T))
    keep = ev > rtol * max(ev[-1], 1e-300)
    return (np.sqrt(ev[keep])[:, None] * U[:, keep].T)


def _kron_list(ms):
    out = ms[0]
    for m in ms[1:]:
        out = np.kron(out, m)
    return out


# ============================================================================ the mixin
class SpectralMixin:
    """Spectral preconditioners, DR truncation and per-feature knots for LocalGA2M (see the module docstring)."""

    def __init__(self, *args, precond="dr", trunc=None, knots_by=None, screen_rows=20000, max_core=9000, **kw):
        super().__init__(*args, **kw)
        self.max_core = max_core
        self.screen_rows = screen_rows
        if precond not in ("block", "dr", "coupled"):
            raise ValueError("precond: block | dr | coupled")
        if trunc is not None and precond != "dr":
            raise ValueError("trunc needs precond='dr'")
        self.precond, self.trunc, self.knots_by = precond, trunc, knots_by
        self._sp = None
        self.sp_builds = 0

    # ------------------------------------------------------------------ structure hooks
    def _build_marginals(self, X):
        super()._build_marginals(X)
        for (c, order), K in (self.knots_by or {}).items():
            if c not in self.kinds_ or self.kinds_[c] == "cat":
                continue
            m = Marginal(c, X[c].to_numpy(), "num", int(K), self.degree, self.knot_rule, self.penalty, self.diff_order)
            if self.constraint == "center":
                m.set_center(X[c].to_numpy())
            self.marg_[(c, order)] = m

    def _setup(self, comps, order_override=None):
        super()._setup(comps, order_override)
        self._sp = None

    def _load_struct(self, d):
        super()._load_struct(d)
        self._sp = None

    def _screen_triples(self, rows_main, X, oof, Yt, foldid):
        """The engine triple screen (same gains), with the Gram and the right-hand side accumulated in row chunks
        of screen_rows rows. The engine builds an (n_train * A^2) index at once (2.4 GB at n = 100k, cubic)."""
        if not self.screen_rows:
            return super()._screen_triples(rows_main, X, oof, Yt, foldid)
        import itertools
        t0 = time.perf_counter()
        res = (Yt - oof) if self.task_ == "regression" else (Yt - self._probs(oof))
        cand = list(itertools.combinations(list(self.cols_), 3))
        cons_save, self.constraint = self.constraint, "anchor"
        save = self._save_struct()
        self._setup(cand, order_override={t: 9 for t in cand})
        rows = self._prep_rows(X, cache=False)
        gains = []
        F = self.n_folds
        fm = [torch.tensor(foldid == k, device=self.device) for k in range(F)]
        ch = int(self.screen_rows)
        C = res.shape[1]
        for gi, ci in enumerate(self.cinfo_):
            idx, w = self._local(ci, rows)
            li = idx - ci["off"]
            p = ci["p"]
            am = np.ones(1)
            for K in ci["shape"]:
                e = np.ones(K)
                e[0] = 0.0
                am = np.multiply.outer(am, e)
            mk = torch.tensor(am.reshape(-1), dtype=DT, device=self.device)
            gain = 0.0
            for k in range(F):
                tr = torch.nonzero(~fm[k]).reshape(-1)
                G = torch.zeros(p * p, dtype=DT, device=self.device)
                rhs = torch.zeros(p, C, dtype=DT, device=self.device)
                for s0 in range(0, len(tr), ch):
                    ii = tr[s0:s0 + ch]
                    a, b = li[ii], w[ii]
                    G.index_add_(0, (a[:, :, None] * p + a[:, None, :]).reshape(-1), (b[:, :, None] * b[:, None, :]).reshape(-1))
                    rhs.index_add_(0, a.reshape(-1), (b[:, :, None] * res[ii][:, None, :]).reshape(-1, C))
                G = G.reshape(p, p) * mk[:, None] * mk[None, :]
                rhs = rhs * mk[:, None]
                lamr = 1e-3 * torch.diagonal(G).mean() + 1e-12
                beta = torch.linalg.solve(G + lamr * torch.eye(p, dtype=DT, device=self.device), rhs)
                pr = (beta[li[fm[k]]] * w[fm[k]][:, :, None]).sum(1)
                gain += float((res[fm[k]] ** 2).sum() - ((res[fm[k]] - pr) ** 2).sum())
                del G, rhs
            gains.append((gain / rows["n"], ci["comp"]))
        self._load_struct(save)
        self.constraint = cons_save
        gains.sort(key=lambda z: -z[0])
        self.timers["triple_screen"] += time.perf_counter() - t0
        return gains

    def _sp_active(self):
        if self.precond == "block" or getattr(self, "task_", "regression") != "regression":
            return False
        if self.precond == "dr" and self.constraint == "center" and self.penalty == "har":
            raise ValueError("precond='dr' does not fit the HAR penalty in centered coordinates; use 'coupled'")
        return True

    # ------------------------------------------------------------------ reduced coordinates
    def _red_dim(self, grp):
        return grp["p_red"] if grp["center"] else grp["p"]

    def _to_red(self, grp, Rg):
        """Rg (G, p, C) full -> (G, p_red, C) reduced."""
        G, C = Rg.shape[0], Rg.shape[-1]
        if grp["center"]:
            return self._modeprod(grp["Zt"], Rg.reshape(G, *grp["shape"], C), grp["r"]).reshape(G, grp["p_red"], C)
        mk = self.mask_[grp["gidx"].reshape(-1), 0].reshape(G, grp["p"], 1)
        return Rg * mk

    def _from_red(self, grp, S):
        G, C = S.shape[0], S.shape[-1]
        if grp["center"]:
            return self._modeprod(grp["Z"], S.reshape(G, *grp["shape_red"], C), grp["r"]).reshape(G, grp["p"], C)
        mk = self.mask_[grp["gidx"].reshape(-1), 0].reshape(G, grp["p"], 1)
        return S * mk

    def _red_basis(self, grp, sl):
        """Dense (g, p, p_red) map reduced -> full for members sl."""
        if grp["center"]:
            return self._kron([z[sl] for z in grp["Z"]], grp["r"])
        return None

    def _unit_pen(self, grp, sl):
        """Own unit penalty (lambda = 1, no type scale, no multiplier) in full coordinates, (g, p, p)."""
        if "pre_terms" in grp:
            coef, Ms = grp["pre_terms"][0][0], grp["pre_terms"][0][1]
            terms = [(coef, Ms)]
        else:
            terms = grp["terms"]
        P = None
        for coef, Ms in terms:
            D = self._kron([M[sl] for M in Ms], grp["r"]) * coef[sl].view(-1, 1, 1)
            P = D if P is None else P + D
        return P

    def _reduce_pair(self, grp, sl, A):
        """Full (g, p, p) -> reduced (g, pr, pr)."""
        Zk = self._red_basis(grp, sl)
        if Zk is not None:
            return torch.bmm(Zk.transpose(1, 2), torch.bmm(A, Zk))
        G = A.shape[0]
        mk = self.mask_[grp["gidx"][sl].reshape(-1), 0].reshape(G, grp["p"])
        return A * mk[:, :, None] * mk[:, None, :]

    # ------------------------------------------------------------------ build the spectral cache
    @staticmethod
    def _fingerprint(grams):
        return np.array([float(g.sum()) for g in grams] + [float((grams[0] ** 2).sum())])

    def _same_fp(self, grams):
        fp = self._fingerprint(grams)
        return np.allclose(fp, self._sp["fp"], rtol=1e-9, atol=0.0)

    def _sp_build(self, grams):
        t0 = self._tic()
        dev = self.device
        if self._sp is not None:
            self._gstate = {}                                  # captured graphs read the old buffers: drop them
        self._sp = None
        sp = dict(fp=self._fingerprint(grams), grp=[])
        comp_of = {ci["comp"]: gi for gi, ci in enumerate(self.cinfo_)}
        coupled = self.precond == "coupled"
        Lset = set()
        if coupled:
            for grp in self.groups_:
                for ps in grp.get("push", []):
                    for g in grp["members"]:
                        Lset.add(comp_of[tuple(self.cinfo_[g]["comp"][l] for l in ps["keep"])])
        for grp, Gm in zip(self.groups_, grams):
            G, p = len(grp["members"]), grp["p"]
            pr = self._red_dim(grp)
            V = torch.empty(G, pr, pr, dtype=DT, device=dev)
            a = torch.empty(G, pr, dtype=DT, device=dev)
            b = torch.empty(G, pr, dtype=DT, device=dev)
            cs = max(1, int(3e6 // (p * p)))
            for s0 in range(0, G, cs):
                sl = slice(s0, min(G, s0 + cs))
                Cr = self._reduce_pair(grp, sl, Gm[sl])
                if not grp["center"]:
                    mk = self.mask_[grp["gidx"][sl].reshape(-1), 0].reshape(-1, p)
                    Cr = Cr + torch.diag_embed(1.0 - mk)
                Pr = self._reduce_pair(grp, sl, self._unit_pen(grp, sl))
                V[sl], a[sl], b[sl] = dr_pencil(Cr, Pr)
                del Cr, Pr
            inL = torch.tensor([float(g in Lset) for g in grp["members"]], dtype=DT, device=dev)
            b = b * (1.0 - inL)[:, None]                       # components in L: data block only in D
            sp["grp"].append(dict(V=V, a=a, b=b, inL=inL))
        sp["m"] = 0
        if coupled and Lset:
            self._sp_coupling(sp, Lset, comp_of)
        if self.trunc is not None:
            self._sp_trunc(sp)
        self._sp = sp
        self.sp_builds += 1
        self._toc("sp_build", t0)

    def _sp_coupling(self, sp, Lset, comp_of):
        """Rows of S_t G_{t,c} for every component c and every target t in L that c feeds (own part or push)."""
        dev = self.device
        Lrows, off = {}, 0
        Sfac = {}
        for t in sorted(Lset):
            ci = self.cinfo_[t]
            grp = next(g for g in self.groups_ if t in g["members"])
            k = grp["members"].index(t)
            coef, Ms = grp["terms"][0]
            Pt = _kron_list([M[k].cpu().numpy() for M in Ms]) * float(coef[k])
            Sfac[t] = _psd_factor(Pt)
            Lrows[t] = (off, Sfac[t].shape[0])
            off += Sfac[t].shape[0]
        m = off
        if m > self.max_core:
            raise RuntimeError(f"coupled preconditioner core m = {m} > max_core = {self.max_core}")
        sp["m"] = m
        for gpos, grp in enumerate(self.groups_):
            G, r, p = len(grp["members"]), grp["r"], grp["p"]
            per = []
            for k, g in enumerate(grp["members"]):
                ci = self.cinfo_[g]
                blocks = []
                if g in Lset:
                    if grp["center"]:
                        A = [np.eye(K) - np.outer(np.ones(K), np.eye(K)[0]) for K in ci["shape"]]
                        Gown = _kron_list(A)
                    else:
                        Gown = np.diag(ci["mask"])
                    blocks.append((g, Gown))
                for ps in grp.get("push", []):
                    ops = []
                    for l in range(r):
                        K = ci["shape"][l]
                        if ps["S"][l]:
                            i = ps["keep"].index(l)
                            Al = np.eye(K) - np.outer(np.ones(K), np.eye(K)[0])
                            ops.append(ps["mats"][i][k].cpu().numpy() @ Al)
                        else:
                            ops.append(np.eye(K)[0:1])
                    t = comp_of[tuple(ci["comp"][l] for l in ps["keep"])]
                    blocks.append((t, _kron_list(ops)))
                rows_idx, mats, tcomp = [], [], []
                for t, Gf in blocks:
                    o, rk = Lrows[t]
                    mats.append(Sfac[t] @ Gf)
                    rows_idx.append(np.arange(o, o + rk))
                    tcomp.append(np.full(rk, t))
                per.append((np.concatenate(rows_idx) if rows_idx else np.zeros(0, int),
                            np.vstack(mats) if mats else np.zeros((0, p)),
                            np.concatenate(tcomp) if tcomp else np.zeros(0, int)))
            R = max(len(x[0]) for x in per)
            st = sp["grp"][gpos]
            if R == 0:
                st["EV"] = None
                continue
            pr = self._red_dim(grp)
            E = torch.zeros(G, R, p, dtype=DT, device=dev)
            tidx = torch.full((G, R), m, dtype=torch.long, device=dev)
            tc = torch.zeros(G, R, dtype=torch.long, device=dev)
            for k, (ri, Mf, tcp) in enumerate(per):
                nr = len(ri)
                E[k, :nr] = torch.tensor(Mf, dtype=DT, device=dev)
                tidx[k, :nr] = torch.tensor(ri, device=dev)
                tc[k, :nr] = torch.tensor(tcp, device=dev)
            Zk = self._red_basis(grp, slice(None))
            Er = torch.bmm(E, Zk) if Zk is not None else E * self.mask_[grp["gidx"].reshape(-1), 0].reshape(G, 1, p)
            del E
            st["EV"] = torch.bmm(Er, st["V"])                    # (G, R, pr): S G Z V
            st["EVt"] = st["EV"].transpose(1, 2).contiguous()
            st["tidx"], st["tcomp"] = tidx, tc
            st["valid"] = (tidx < m).to(DT)
            st["flat"] = (tidx[:, :, None] * (m + 1) + tidx[:, None, :]).reshape(-1)

    def _sp_trunc(self, sp):
        """Truncation masks and orthonormal bases Q of span(V[:, :r]) per component."""
        names = [":".join(ci["comp"]) for ci in self.cinfo_]
        for grp, st in zip(self.groups_, sp["grp"]):
            pr = st["V"].shape[1]
            ranks = []
            for g in grp["members"]:
                tr = self.trunc
                if callable(tr):
                    tr = tr(self, names[g], pr)
                if isinstance(tr, dict):
                    r = tr.get(names[g], pr)
                elif isinstance(tr, float):
                    r = int(math.ceil(tr * pr))
                else:
                    r = pr
                ranks.append(max(0, min(pr, int(r))))
            rk = torch.tensor(ranks, device=self.device)
            st["tmask"] = (torch.arange(pr, device=self.device)[None, :] < rk[:, None]).to(DT)
            st["ranks"] = ranks
            st["Q"] = torch.linalg.qr(st["V"])[0] if min(ranks) < pr else None

    # ------------------------------------------------------------------ preconditioner
    def _lam_all(self, lam):
        out = torch.zeros(len(self.cinfo_), dtype=DT, device=self.device)
        for grp in self.groups_:
            out.index_copy_(0, grp["cid"], self._lam_vec(grp, lam).to(DT).expand(len(grp["members"])))
        return out

    def _precond(self, grams, lam, gscale=1.0, wsum=1.0, out=None):
        if not self._sp_active():
            return super()._precond(grams, lam, gscale, wsum, out)
        if self._sp is None or not self._same_fp(grams):
            self._sp_build(grams)
        t0 = self._tic()
        sp = self._sp
        facs = []
        lam_all = self._lam_all(lam)
        for grp, st in zip(self.groups_, sp["grp"]):
            lv = lam_all[grp["cid"]]
            w = 1.0 / (gscale * st["a"] + lv[:, None] * st["b"]).clamp_min(1e-300)
            if "tmask" in st:
                w = w * st["tmask"]
            facs.append(w)
        if sp["m"] > 0:
            m = sp["m"]
            Kf = torch.zeros((m + 1) * (m + 1), dtype=DT, device=self.device)
            for grp, st, w in zip(self.groups_, sp["grp"], facs[:len(self.groups_)]):
                if st.get("EV") is None:
                    lr = torch.zeros(1, 1, dtype=DT, device=self.device)
                    facs.append(lr)
                    continue
                lr = torch.sqrt(lam_all[st["tcomp"]]) * st["valid"]
                F = st["EV"] * torch.sqrt(w)[:, None, :]
                Q = torch.bmm(F, F.transpose(1, 2)) * (lr[:, :, None] * lr[:, None, :])
                Kf.index_add_(0, st["flat"], Q.reshape(-1))
                facs.append(lr)
                del F, Q
            K = Kf.view(m + 1, m + 1)[:m, :m]
            K.diagonal().add_(1.0)
            Lc, info = torch.linalg.cholesky_ex(K)
            if int(info) != 0:
                raise RuntimeError("coupled preconditioner core is not positive definite")
            facs.append(torch.cholesky_inverse(Lc))
            del Kf, K, Lc
        w0 = torch.full((1,), 1.0 / max(gscale * wsum, 1e-300), dtype=DT, device=self.device)
        self._toc("precond", t0)
        if out is not None:
            for a_, b_ in zip(out["facs"], facs):
                a_.copy_(b_)
            out["w0"].copy_(w0)
            return out
        return dict(facs=facs, w0=w0)

    def _apply_prec(self, pre, R):
        if not self._sp_active():
            return super()._apply_prec(pre, R)
        sp = self._sp
        ng = len(self.groups_)
        facs = pre["facs"]
        C = R.shape[1]
        Z = torch.zeros_like(R)
        Z[0] = R[0] * pre["w0"]
        ys, wqs = [], []
        for grp, st, w in zip(self.groups_, sp["grp"], facs[:ng]):
            Rr = self._to_red(grp, R[grp["gidx"]])
            wq = w[:, :, None] * torch.bmm(st["V"].transpose(1, 2), Rr)
            wqs.append(wq)
            ys.append(torch.bmm(st["V"], wq))
        if sp["m"] > 0:
            m = sp["m"]
            Kinv = facs[-1]
            t = torch.zeros(m + 1, C, dtype=DT, device=self.device)
            for st, wq, lr in zip(sp["grp"], wqs, facs[ng:2 * ng]):
                if st.get("EV") is None:
                    continue
                tg = torch.bmm(st["EV"], wq) * lr[:, :, None]
                t.index_add_(0, st["tidx"].reshape(-1), tg.reshape(-1, C))
            u = torch.cat([Kinv @ t[:m], torch.zeros(1, C, dtype=DT, device=self.device)], 0)
            for i, (st, lr) in enumerate(zip(sp["grp"], facs[ng:2 * ng])):
                if st.get("EV") is None:
                    continue
                c = torch.bmm(st["EVt"], lr[:, :, None] * u[st["tidx"]])
                w = facs[i]
                ys[i] = ys[i] - torch.bmm(st["V"], w[:, :, None] * c)
        for grp, y in zip(self.groups_, ys):
            G = len(grp["members"])
            Z[grp["gidx"].reshape(-1)] = self._from_red(grp, y).reshape(G * grp["p"], C)
        return self._proj(Z)

    # ------------------------------------------------------------------ truncation projector
    def _proj(self, V):
        out = super()._proj(V)
        sp = self._sp
        if sp is None or self.trunc is None:
            return out
        for grp, st in zip(self.groups_, sp["grp"]):
            if st.get("Q") is None:
                continue
            G, C = len(grp["members"]), V.shape[1]
            Rr = self._to_red(grp, out[grp["gidx"]])
            Rr = torch.bmm(st["Q"], st["tmask"][:, :, None] * torch.bmm(st["Q"].transpose(1, 2), Rr))
            out[grp["gidx"].reshape(-1)] = self._from_red(grp, Rr).reshape(G * grp["p"], C)
        return out

    # ------------------------------------------------------------------ diagnostics
    def deff_block(self, lam=None, g=1.0):
        """Per component: block-diagonal effective degrees of freedom sum_a g a / (g a + lambda b) (exact for a
        model with this component only; ignores the cross-component coupling). Needs the DR cache."""
        lam = self.lam_ if lam is None else lam
        lam_all = self._lam_all(lam)
        out = {}
        for grp, st in zip(self.groups_, self._sp["grp"]):
            lv = lam_all[grp["cid"]]
            b = st["b"] if self.precond != "coupled" else st["b"]
            dfe = (g * st["a"] / (g * st["a"] + lv[:, None] * b)).clamp(0, 1)
            if "tmask" in st:
                dfe = dfe * st["tmask"]
            for k, gi in enumerate(grp["members"]):
                out[":".join(self.cinfo_[gi]["comp"])] = (float(dfe[k].sum()), int(st["V"].shape[1]))
        return out


class SpectralBSplineGA2M(SpectralMixin, BSplineGA2M):
    pass


class SpectralPrimalGA2M(SpectralMixin, PrimalGA2M):
    pass


# ============================================================================ explicit DR-coordinate solve (exact change of variables)
def dr_coordinate_solve(m, rows, Yt, wrow, lam, gscale=1.0, tol=1e-12, maxit=5000):
    """Solve the same penalized LS in DR coordinates alpha (v_S = Z_S V_S alpha_S per component, intercept raw).
    Plain PCG with the diagonal preconditioner 1 / (g a + lambda b) (= the block-Jacobi inverse in these
    coordinates). Returns the full-coordinate solution V (P, C) and the iteration count."""
    sp = m._sp
    W = wrow[:, None]
    lam_all = m._lam_all(lam)

    def to_full(al):
        V = torch.zeros(m.P_, al[0].shape[-1], dtype=DT, device=m.device)
        V[0] = al[0][0]
        for grp, st, ag in zip(m.groups_, sp["grp"], al[1:]):
            G = len(grp["members"])
            V[grp["gidx"].reshape(-1)] = m._from_red(grp, torch.bmm(st["V"], ag)).reshape(G * grp["p"], -1)
        return m._proj(V)

    def to_alpha(Vf):
        out = [Vf[0:1]]
        for grp, st in zip(m.groups_, sp["grp"]):
            out.append(torch.bmm(st["V"].transpose(1, 2), m._to_red(grp, Vf[grp["gidx"]])))
        return out

    dinv = [torch.full((1, 1), 1.0 / float(gscale * wrow.sum()), dtype=DT, device=m.device)]
    for grp, st in zip(m.groups_, sp["grp"]):
        lv = lam_all[grp["cid"]]
        dinv.append((1.0 / (gscale * st["a"] + lv[:, None] * st["b"]))[:, :, None])

    def A(al):
        v = to_full(al)
        return to_alpha(m._adjoint(W * m._forward(v, rows), rows) + m._proj(m._penalty(v, lam)))

    def dot(x, y):
        return sum(float((a * b).sum()) for a, b in zip(x, y))

    b = to_alpha(m._adjoint(W * Yt, rows))
    x = [torch.zeros_like(t) for t in b]
    r = [t.clone() for t in b]
    z = [d * t for d, t in zip(dinv, r)]
    p = [t.clone() for t in z]
    rz = dot(r, z)
    bn = math.sqrt(dot(b, b))
    it = 0
    for it in range(1, maxit + 1):
        Ap = A(p)
        al = rz / dot(p, Ap)
        x = [xi + al * pi for xi, pi in zip(x, p)]
        r = [ri - al * api for ri, api in zip(r, Ap)]
        if math.sqrt(dot(r, r)) / bn < tol:
            break
        z = [d * t for d, t in zip(dinv, r)]
        rzn = dot(r, z)
        p = [zi + (rzn / rz) * pi for zi, pi in zip(z, p)]
        rz = rzn
    return to_full(x), it


# ============================================================================ fixed-lambda fits and diagnostics
def setup_at(m, X, y, lam_log10, d=None, triples=None, task="regression"):
    """Build the structure of m on (X, y) and set lambda (log10 per order) and per-component multipliers d
    (dict name -> log10). Returns rows, Yt, lam."""
    m.task_ = task
    m.newton_its_ = []
    X = X.reset_index(drop=True)
    m._build_marginals(X)
    Yt = m._targets(y)
    m._setup(m._components(triples))
    rows = m._prep_rows(X)
    m._set_scales(rows)
    lam = {int(k): 10.0 ** float(v) for k, v in lam_log10.items()}
    if d:
        names = [":".join(ci["comp"]) for ci in m.cinfo_]
        m.cmult_.copy_(torch.tensor([10.0 ** float(d.get(nm, 0.0)) for nm in names], dtype=DT, device=m.device))
    m.lam_ = lam
    return rows, Yt, lam


def fit_at(m, rows, Yt, lam, tol=1e-9, wrow=None):
    n = rows["n"]
    w = torch.ones(n, dtype=DT, device=m.device) if wrow is None else wrow
    m.pcg_its = []
    t0 = time.perf_counter()
    V = m._fit_fixed(rows, Yt, w, lam, m._init_V(Yt), tol)
    if m.device.type == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    m.V_ = V
    m.n_ = n
    m.wmarg_ = m._marginal_means(rows)
    return V, sec, list(m.pcg_its)


def dense_blocks(m, rows, gi):
    """Dense reduced design of component gi: (n, p_red) on the device."""
    ci = m.cinfo_[gi]
    grp = next(g for g in m.groups_ if gi in g["members"])
    k = grp["members"].index(gi)
    idx, w = m._local(ci, rows)
    li = idx - ci["off"]
    B = torch.zeros(rows["n"], ci["p"], dtype=DT, device=m.device)
    B.scatter_add_(1, li, w)
    if grp["center"]:
        Zk = m._kron([z[k:k + 1] for z in grp["Z"]], grp["r"])[0]
        return B @ Zk
    return B[:, torch.tensor(ci["mask"] > 0, device=m.device)]


def canon_corr(A, B, k=3):
    """Largest k canonical correlations between the column spaces of A and B (n x p each)."""
    def basis(M):
        M = M - M.mean(0, keepdim=True)
        U, s, _ = torch.linalg.svd(M, full_matrices=False)
        return U[:, s > 1e-10 * s.max()]
    sv = torch.linalg.svdvals(basis(A).T @ basis(B))
    return [float(v) for v in sv[:k].clamp(0, 1)]


def block_conditioning(m, rows, lam):
    """Per component: eigenvalues of C_S = X_S'X_S / n (reduced), numerical rank, effective rank (participation
    ratio and exp-entropy), cond(C_S), cond(C_S + P_S / n) with P_S the block-Jacobi diagonal penalty block at lam."""
    n = rows["n"]
    grams = m._gram_blocks(rows, torch.ones(n, dtype=DT, device=m.device))
    out = []
    for grp, Gm in zip(m.groups_, grams):
        G, p = len(grp["members"]), grp["p"]
        cs = max(1, int(3e6 // (p * p)))
        for s0 in range(0, G, cs):
            sl = slice(s0, min(G, s0 + cs))
            Cr = SpectralMixin._reduce_pair(m, grp, sl, Gm[sl]) / n
            Pd = SpectralMixin._reduce_pair(m, grp, sl, m._dense_penalty(grp, sl, lam)) / n
            if not grp["center"]:
                mk = m.mask_[grp["gidx"][sl].reshape(-1), 0].reshape(-1, p) > 0
            for j in range(Cr.shape[0]):
                c, pp = Cr[j], Pd[j]
                if not grp["center"]:
                    c, pp = c[mk[j]][:, mk[j]], pp[mk[j]][:, mk[j]]
                ev = torch.linalg.eigvalsh(0.5 * (c + c.T)).clamp_min(0)
                evm = torch.linalg.eigvalsh(0.5 * (c + pp + (c + pp).T))
                q = ev / ev.sum()
                gi = grp["members"][s0 + j]
                out.append(dict(comp=":".join(m.cinfo_[gi]["comp"]), order=grp["r"], p_red=int(ev.numel()),
                                num_rank=int((ev > 1e-10 * ev.max()).sum()),
                                eff_rank_pr=float(ev.sum() ** 2 / (ev ** 2).sum()),
                                eff_rank_ent=float(torch.exp(-(q[q > 0] * torch.log(q[q > 0])).sum())),
                                ev_max=float(ev.max()), ev_min=float(ev.min()),
                                cond_C=float(ev.max() / max(float(ev.min()), 1e-300)),
                                cond_CP=float(evm.max() / max(float(evm.min()), 1e-300)),
                                log10_lam=float(math.log10(max(float(m._lam_vec(grp, lam)[s0 + j]), 1e-300)))))
    return out


def joint_dense(m, rows, lam):
    """Dense reduced joint system at small n: T (P, p_free) maps reduced -> full; H = T'(X'X + Pen)T.
    Returns H, the data part, the penalty part, the block layout, and T."""
    dev = m.device
    cols, layout = [], []
    Tcols = [torch.zeros(m.P_, 1, dtype=DT, device=dev)]
    Tcols[0][0, 0] = 1.0
    layout.append(("intercept", 0, 1))
    pos = 1
    for grp in m.groups_:
        for k, gi in enumerate(grp["members"]):
            ci = m.cinfo_[gi]
            if grp["center"]:
                Zk = m._kron([z[k:k + 1] for z in grp["Z"]], grp["r"])[0]
            else:
                Zk = torch.eye(ci["p"], dtype=DT, device=dev)[:, torch.tensor(ci["mask"] > 0, device=dev)]
            T = torch.zeros(m.P_, Zk.shape[1], dtype=DT, device=dev)
            T[ci["off"]:ci["off"] + ci["p"]] = Zk
            Tcols.append(T)
            layout.append((":".join(ci["comp"]), pos, Zk.shape[1]))
            pos += Zk.shape[1]
    T = torch.cat(Tcols, 1)
    # the reduced dense design, block by block (a forward pass with p_free columns needs too much memory)
    Xr = torch.cat([torch.ones(rows["n"], 1, dtype=DT, device=dev)]
                   + [dense_blocks(m, rows, gi) for grp in m.groups_ for gi in grp["members"]], 1)
    Hd = Xr.T @ Xr
    Pj = torch.cat([T.T @ m._proj(m._penalty(T[:, s0:s0 + 256].contiguous(), lam))
                    for s0 in range(0, T.shape[1], 256)], 1)
    Pj = 0.5 * (Pj + Pj.T)
    return Hd + Pj, Hd, Pj, layout, T, Xr


def dense_pcg_its(H, b, Minv=None, tol=1e-9, maxit=20000):
    """Dense PCG iteration count to relative residual tol (Minv: dense inverse preconditioner or None)."""
    x = torch.zeros_like(b)
    r = b.clone()
    z = r if Minv is None else Minv @ r
    p = z.clone()
    rz = float(r @ z)
    bn = float(torch.linalg.norm(b))
    for it in range(1, maxit + 1):
        Ap = H @ p
        al = rz / float(p @ Ap)
        x += al * p
        r -= al * Ap
        if float(torch.linalg.norm(r)) / bn < tol:
            return it, x
        z = r if Minv is None else Minv @ r
        rzn = float(r @ z)
        p = z + (rzn / rz) * p
        rz = rzn
    return maxit, x


def precond_spectrum(H, Minv):
    """Eigenvalues of Minv^(1/2) H Minv^(1/2) (Minv SPD)."""
    Minv = 0.5 * (Minv + Minv.T)
    L = torch.linalg.cholesky(Minv)
    ev = torch.linalg.eigvalsh(L.T @ H @ L)
    return ev


def dense_minv(m, T, pre):
    """Dense reduced matrix of the engine preconditioner: T' M^-1 T."""
    out = []
    for s0 in range(0, T.shape[1], 512):
        out.append(T.T @ m._apply_prec(pre, T[:, s0:s0 + 512]))
    Mi = torch.cat(out, 1)
    return 0.5 * (Mi + Mi.T)


# ============================================================================ predictive signal per DR direction
def oof_fits(m, rows, Yt, foldid, lam, tol=1e-8):
    """K fold fits at fixed lambda (training rows only). Returns the list of V_k."""
    F = int(foldid.max()) + 1
    Vs = []
    grams = m._gram_blocks(rows, torch.ones(rows["n"], dtype=DT, device=m.device))
    for k in range(F):
        w = torch.tensor(foldid != k, dtype=DT, device=m.device)
        Vs.append(m._fit_fixed(rows, Yt, w, lam, m._init_V(Yt), tol, grams, (F - 1) / F))
    return Vs


def direction_signal(m, rows, target, Vs, foldid):
    """Per component S: z_a = <phi_a, r_S> over all training rows, with phi_a the a-th DR direction function
    (unit norm over the training rows) and r_S the cross-fitted partial residual target - eta^oof + f_S^oof
    (out-of-fold: the fit on the other folds). Returns dict name -> z (numpy, DR order smooth -> rough)."""
    n = rows["n"]
    F = len(Vs)
    fm = [torch.tensor(foldid == k, device=m.device) for k in range(F)]
    eta = torch.zeros(n, 1, dtype=DT, device=m.device)
    for k in range(F):
        e = m._forward(Vs[k], rows)
        eta[fm[k]] = e[fm[k]]
    e = target - eta
    base = m._adjoint(e, rows)
    out = {}
    for grp, st in zip(m.groups_, m._sp["grp"]):
        for j, gi in enumerate(grp["members"]):
            ci = m.cinfo_[gi]
            fS = torch.zeros(n, 1, dtype=DT, device=m.device)
            for k in range(F):
                v = m._forward(Vs[k], rows, comp_ids=[gi])
                fS[fm[k]] = v[fm[k]]
            idx, w = m._local(ci, rows)
            acc = torch.zeros(m.P_, dtype=DT, device=m.device)
            acc.index_add_(0, idx.reshape(-1), (w * fS).reshape(-1))
            blk = (base[ci["off"]:ci["off"] + ci["p"], 0] + acc[ci["off"]:ci["off"] + ci["p"]])
            red = _red_one(m, grp, j, blk)
            z = (st["V"][j].T @ red) / torch.sqrt(st["a"][j])
            out[":".join(ci["comp"])] = z.cpu().numpy()
    return out


def _red_one(m, grp, j, vec):
    """Reduced coordinates of one member's full-coordinate vector (p,) (adjoint of the reduced -> full map)."""
    if grp["center"]:
        Zk = m._kron([z[j:j + 1] for z in grp["Z"]], grp["r"])[0]
        return Zk.T @ vec
    ci = m.cinfo_[grp["members"][j]]
    return vec * torch.tensor(ci["mask"], dtype=DT, device=m.device)


def cusum_rank(z2, mu0, frac=0.99):
    """Smallest rank r with cumsum(z2 - mu0)[:r] >= frac * max_r cumsum (0 if the max is <= 0)."""
    c = np.cumsum(z2 - mu0)
    mx = float(np.max(c)) if len(c) else 0.0
    if mx <= 0:
        return 0
    return int(np.argmax(c >= frac * mx)) + 1


def mp_count(ev, n, p):
    """Exploratory: number of eigenvalues of the standardized sample covariance above the Marchenko-Pastur edge
    (1 + sqrt(p / n))^2 times the mean eigenvalue (iid bulk assumption; not expected to hold here)."""
    ev = np.asarray(ev)
    return int(np.sum(ev > (1 + math.sqrt(p / n)) ** 2 * ev.mean()))
