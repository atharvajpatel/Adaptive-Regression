r"""Round 28 A1: production E8@2048 / E9@2048 action (regression only). Child side of the anytime28 runner.

Member (LIBRARY_r27 "E8@2048 / E9@2048"; the same objects as the S1 export check, runs/r27S1_export_check.py):
  router  r26P1_local.Router.fit_kmeans(X, 4, n_min = max(300, 0.02 n)) on ALL encoded columns (seed 20261201);
          k drops to 3 / 2 while a region has fewer than n_min rows. Label-free.
  locals  one kernel member per region at M = min(2048, region U). The largest region picks gamma on the full grid; the
          other regions reuse that gamma (E8 / E9 rule; r27_anytime.CLocalG).
  box     soft26.BoxEnvelope(E_train, part, K): per region, per encoded column [min, max] of the training rows.
  global  g = the committed core member params["global_aid"] (e.g. "E4@2048"); the runner passes its file and sha256
          (anytime28 AnytimeRunner28._resolve_needs); the child checks the sha256. When no committed member exists, the
          action fits g itself (CLocal at params["global_M"] on all rows).
  m(x)  = f_{r(x)}(x) if x is inside box r(x), else g(x)     (soft26.SoftRoutedMember, envelope = box, no zones).
OOF: each training row lies inside the box of its own region (the box holds every training row of the region), so the
fallback never fires on a training row and the OOF is the hard routed OOF (asserted: train_fallback_rows == 0).
Export: router_export = SoftRoutedMember.export(router.names) (the S1 adapter keys) + "kmeans" (cols, mu, sd, centres
as numbers), so the region, the box test and the member value rebuild from JSON numbers only (rebuild_box_member).

Test-only local kind: params["local_kind"] = "fake" uses FakeDF (a ridge on the encoded numeric columns), no GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from halmodel import anytime26 as A  # noqa: E402
from halmodel import enames as EN  # noqa: E402

ROUTER_SEED = 20261201


def n_min_of(n):
    return max(300, int(0.02 * n))


# ================================================================================================= adapters
class DF:
    """decision_function adapter (SoftRoutedMember calls decision_function) for a member with predict(X)."""

    def __init__(self, m):
        self.m = m

    def decision_function(self, X):
        return np.asarray(self.m.predict(X), float).reshape(-1, 1)

    def predict(self, X):
        return np.asarray(self.m.predict(X), float).ravel()


class FakeDF:
    """Test local model: ridge on the numeric columns (CPU, deterministic)."""

    def __init__(self, lam=1e-3):
        self.lam = lam

    def _E(self, X):
        import pandas as pd
        num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        return np.column_stack([np.ones(len(X))] + [X[c].to_numpy(float) for c in num])

    def fit(self, X, y, foldid=None):
        E = self._E(X)
        self.mu_, self.sd_ = E[:, 1:].mean(0), np.where(E[:, 1:].std(0) > 0, E[:, 1:].std(0), 1.0)
        Z = np.column_stack([E[:, :1], (E[:, 1:] - self.mu_) / self.sd_])
        self.b_ = np.linalg.solve(Z.T @ Z + self.lam * np.eye(Z.shape[1]), Z.T @ y)
        oof = np.zeros(len(y))
        if foldid is not None:
            for v in np.unique(foldid):
                tr = foldid != v
                b = np.linalg.solve(Z[tr].T @ Z[tr] + self.lam * np.eye(Z.shape[1]), Z[tr].T @ y[tr])
                oof[~tr] = Z[~tr] @ b
        self.info_ = dict(kind="fake")
        return oof

    def predict(self, X):
        E = self._E(X)
        return np.column_stack([E[:, :1], (E[:, 1:] - self.mu_) / self.sd_]) @ self.b_


class PiecewiseBoxMember28:
    """Deployable E8@2048 / E9@2048 member: predict(X) = SoftRoutedMember.predict(X); router_export (anytime26 Model26
    export_equation collects it). Same object graph as the S1 BoxRoutedAdapter."""

    def __init__(self, member, names):
        self.m = member
        e = member.export(names)
        r = member.router
        e["kmeans"] = dict(cols=np.asarray(r.cols).tolist(), mu=np.asarray(r.mu).tolist(), sd=np.asarray(r.sd).tolist(),
                           C=np.asarray(r.C).tolist(), names=list(r.names), num=list(r.num),
                           cat={k: list(v) for k, v in r.cat.items()},
                           rule="z = (E(x)[cols] - mu) / sd; region = argmin_k ||z - C_k||^2 (ties: lowest k)")
        self.router_export = e

    def predict(self, X):
        return self.m.predict(X)

    def complexity(self):
        return dict(K=len(self.m.models), box_cols=len(self.router_export["fallback"]["lo"][0]))


def build_router(X):
    import r26P1_local as P
    r = P.Router(X)
    part = r.fit_kmeans(X, 4, n_min=n_min_of(len(X)))
    return r, part


def build_member(router, part, models, global_model, X, name):
    """Production builder: the same calls as runs/r27S1_export_check.py (S1 path)."""
    from halmodel import soft26 as S
    box = S.BoxEnvelope(router.encode(X), part, router.K)
    sm = S.SoftRoutedMember(router, models, global_model=global_model, envelope=box, name=name)
    return PiecewiseBoxMember28(sm, router.names)


def encode_from_export(e, X):
    """Encoded matrix E(x) from the exported column lists only (numeric, then one 0/1 per categorical level)."""
    k = e["kmeans"]
    Acols = [X[k["num"]].to_numpy(np.float64)]
    for c, lv in k["cat"].items():
        s = X[c].astype(str).to_numpy()
        Acols.append(np.stack([(s == v).astype(np.float64) for v in lv], 1))
    return np.ascontiguousarray(np.concatenate(Acols, 1))


def rebuild_box_member(e, X, local_vals, global_vals):
    """Member value from JSON numbers only: region (k-means numbers), box flags (lo / hi), local / global values.
    local_vals: n x K values f_k(x); global_vals: n values g(x). Returns (value, region, inside_own)."""
    k = e["kmeans"]
    E = encode_from_export(e, X)
    cols = np.asarray(k["cols"], int)
    Z = (E[:, cols] - np.asarray(k["mu"])) / np.asarray(k["sd"])
    C = np.asarray(k["C"])
    reg = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(-1), 1)
    lo, hi = np.asarray(e["fallback"]["lo"]), np.asarray(e["fallback"]["hi"])
    i = np.arange(len(reg))
    ins = ((E >= lo[reg]) & (E <= hi[reg])).all(1)
    F = np.asarray(local_vals, float)
    return np.where(ins, F[i, reg], np.asarray(global_vals, float)), reg, ins


# ================================================================================================= action
def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _local(kind, member, M, linear, gamma=None):
    if kind == "fake":
        return FakeDF()
    import r26_common as C
    if gamma is not None:
        import r27_anytime as R
        return R.CLocalG(member, M, linear, gamma)
    return C.CLocal(member, M, linear)


def act_kmeans_box28(data, a):
    """E8@<M> / E9@<M>. params: member, M (2048), linear, global_aid, global_M, [global_file, global_sha256 from the
    runner], local_kind ("c" | "fake")."""
    p = a["params"]
    kind = p.get("local_kind", "c")
    if kind != "fake":
        try:
            import lease_guard as lg
            lg.setup_torch()
        except Exception:
            pass
    X = data["X"].reset_index(drop=True)
    y = np.asarray(data["y"], float)
    fid = np.asarray(data["foldid"])
    t0 = time.perf_counter()
    router, part = build_router(X)
    sizes = np.bincount(part, minlength=router.K)
    t_router = time.perf_counter() - t0
    order = list(np.argsort(-sizes, kind="stable"))          # largest region first: it picks gamma
    models = [None] * router.K
    oof = np.zeros(len(y))
    gamma, infos, peak = None, {}, 0.0
    for k in order:
        i = np.flatnonzero(part == k)
        if len(np.unique(fid[i])) < len(np.unique(fid)):
            raise A.NotApplicable(f"kmeans_shared_box: region {k} misses an outer fold")
        Mk = int(min(int(p["M"]), len(i)))
        m = _local(kind, p["member"], Mk, p.get("linear", True), gamma)
        oof[i] = np.asarray(m.fit(X.iloc[i].reset_index(drop=True), y[i], fid[i]), float).ravel()
        infos[int(k)] = getattr(m, "info_", {})
        peak = max(peak, float((infos[int(k)] or {}).get("peak_vram_gb") or 0.0))
        if gamma is None and kind != "fake":
            gamma = infos[int(k)].get("g")
        models[k] = DF(m)
    # global fallback model
    gsrc = None
    if p.get("global_file"):
        if _sha(p["global_file"]) != p.get("global_sha256"):
            raise RuntimeError("global member file: sha256 mismatch")
        with open(p["global_file"], "rb") as f:
            g = pickle.load(f)
        gsrc = dict(kind="committed", aid=p.get("global_aid"), sha256=p["global_sha256"])
    else:
        g = _local(kind, p["member"], int(p.get("global_M", p["M"])), p.get("linear", True))
        g.fit(X, y, fid if kind == "fake" else fid)
        gsrc = dict(kind="fitted", M=int(p.get("global_M", p["M"])))
    model = build_member(router, part, models, DF(g), X, EN.piecewise_aid(p["arm"], p["member"], p["M"]))
    # every training row is inside its own region box -> the OOF is the hard routed OOF
    ins_tr = model.m.env.inside(router.encode(X))[np.arange(len(y)), part]
    if not ins_tr.all():
        raise RuntimeError("box: a training row is outside its own region box")
    t = time.perf_counter()
    te = model.predict(data["Xt"].reset_index(drop=True)) if data.get("Xt") is not None else None
    fb_te = None
    if data.get("Xt") is not None:
        Ete = router.encode(data["Xt"].reset_index(drop=True))
        rte = router.assign_E(Ete)
        fb_te = int((~model.m.env.inside(Ete)[np.arange(len(rte)), rte]).sum())
    info = dict(region_sizes=sizes.tolist(), K=int(router.K), shared_gamma=gamma, local_info=infos, global_source=gsrc,
                train_fallback_rows=int((~ins_tr).sum()), test_fallback_rows=fb_te,
                t_router=round(t_router, 3), t_fit=round(time.perf_counter() - t0, 3),
                t_predict=round(time.perf_counter() - t, 3), peak_vram_gb=round(peak, 3))
    info = json.loads(json.dumps(info, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return dict(oof=oof, te=te, model=model, info=info)


def kmeans_box_actions(core_M, U, rbit=False, M=2048, members=("E4", "E7"), family="PIECEWISE_SHARED", local_kind="c",
                   refine_M=(1024,)):
    """Library rows: E8@<M> / E9@<M> + their predefined refinement rungs (smaller local M). Returns
    (actions, refine). The global fallback is the committed core member at core_M (E<k>@core_M)."""
    acts, refine = [], {}
    for mem in members:
        def mk(Mx):
            lin = not (rbit and mem in ("E4", "E7"))
            prm = dict(arm=f"kmeans_shared{Mx}_box", member=mem, M=int(Mx), K=4, local=dict(member=mem, M=int(min(Mx, max(1, U // 4)))),
                       linear=lin, rbit=bool(rbit), global_aid=f"{mem}@{int(min(core_M, U))}", global_M=int(min(core_M, U)),
                       local_kind=local_kind)
            return A.Action(EN.piecewise_aid(f"kmeans_shared{Mx}_box", mem, Mx), family, "r28_actions:act_kmeans_box28",
                            prm, block=6)
        acts.append(mk(M))
        refine[EN.piecewise_aid(f"kmeans_shared{M}_box", mem, M)] = [mk(m) for m in refine_M if m < M]
    return acts, refine


# ================================================================================================= stream B precheck
def _solve28():
    """halmodel.solve28 (stream B) or None when it cannot be imported / installed in this process."""
    try:
        from halmodel import solve28 as S28
        return S28
    except Exception:  # noqa: BLE001
        return None


def precheck_c(data, p, S28=None):
    """solve28.precheck before a kernel fit (about 0.2 s, label-free): the engine transform of the member config at M."""
    S28 = S28 or _solve28()
    if S28 is None:
        return None
    from harfinal.members import C_CFGS
    from halmodel.har_nys_port import make_model
    m = make_model(C_CFGS[p["member"]], M=int(p["M"]))
    n_lin = 0 if not p.get("linear", True) else None
    return S28.precheck(data["X"], np.asarray(data["foldid"]), int(p["M"]), m=m, n_lin=n_lin)


def act_c28(data, a):
    """Production kernel action (round 28): r26_common.act_c with the stream B precheck (report/round28_B_stability.md
    sections 6 and 8).
      1. pc = solve28.precheck(X, foldid, M, m=make_model(cfg, M));
      2. pc["risk"] (overflow_risk or null_space_risk): fit inside solve28.installed(); copy solve28.LOG into the
         info (an empty LOG = the fit is bit-identical to the engine);
      3. solve28 cannot be imported / installed: an overflow_risk action is skipped BEFORE the fit (NotApplicable;
         it cannot succeed); a null_space_risk-only action is fit by the plain engine;
      4. no risk: the plain engine (act_c).
    params["precheck"] = False switches it off; params["solve_hook"] = "module:factory" (optional) wraps the fit in
    factory(params) as well."""
    import contextlib
    import r26_common as C
    p = a.get("params") or {}
    hook = p.get("solve_hook")
    outer = (A.resolve(hook)(p) if hook else None) or contextlib.nullcontext()
    if not p.get("precheck", True):
        with outer:
            return C.act_c(data, a)
    S28 = _solve28()
    t = time.perf_counter()
    pc = None
    err = None
    try:
        pc = precheck_c(data, p, S28)
    except Exception as e:  # noqa: BLE001 - a failed precheck never blocks the fit
        err = repr(e)[:200]
    pinfo = dict(precheck=pc, precheck_error=err, precheck_s=round(time.perf_counter() - t, 3))
    if pc is None or not pc.get("risk"):
        with outer:
            res = C.act_c(data, a)
        pinfo["solve28"] = "not needed" if pc is not None else "precheck unavailable"
    else:
        ctx = None
        if S28 is not None:
            try:
                ctx = S28.installed()
            except Exception as e:  # noqa: BLE001
                pinfo["install_error"] = repr(e)[:200]
        if ctx is None:
            if pc.get("overflow_risk"):
                raise A.NotApplicable(f"overflow_risk (log10 lam_ref est {pc.get('log10_lam_ref_est')}) and solve28 "
                                      "cannot be installed: skipped before the fit")
            with outer:
                res = C.act_c(data, a)
            pinfo["solve28"] = "not installable; null_space_risk only: plain engine"
        else:
            del S28.LOG[:]
            with outer, ctx:
                res = C.act_c(data, a)
            pinfo["solve28"] = "installed"
            pinfo["solve28_log"] = json.loads(json.dumps(list(S28.LOG), default=str))[:200]
            pinfo["bit_identical_to_engine"] = len(S28.LOG) == 0
    inf = res.setdefault("info", {})
    inf.update(pinfo)
    # OOM halving (harfinal CMember.fit halves M on CUDA OOM): the member is then NOT the listed rung. Record it.
    mp = inf.get("m_policy") or {}
    inf["oom_halved"] = bool(mp.get("oom_halved")) if isinstance(mp, dict) else False
    inf["M_requested"] = int(p.get("M", 0))
    inf["M_fit"] = inf.get("M")
    if hook:
        res["info"]["solve_hook"] = hook
    return res
