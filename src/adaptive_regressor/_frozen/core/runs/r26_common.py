r"""Round 26 O5: regression-only HAR runner, member side (actions, data, cost laws, action lists).

Engine-agnostic parts are in halmodel/anytime26.py. This file connects them to the existing engine members.
No frozen engine file is edited. Classification is out of scope (no stack_mk / stack_norm / nys_logit / sqcls import).

Data (training rows only during the fit):
  source "lite"    : Lite r0_f0 training rows (+ test X, no test label).
  source "dev:dR_F": dev split dR_F of halmodel/devsplits25 inside the Lite r0_f0 training rows (grouped when the
                     exact-X copy share >= 2 %, the round-25 F rule). Dev test X is given; dev test y is read only by
                     score_dev() after the fit.
  Outer folds of the members and of the stack: Lite -> harfinal.members.make_folds(seed 0); dev -> the split's
  inner_fold ids (5 folds).

Actions (each = one complete column: OOF over the 5 outer folds + a fitted predictor):
  E1, E2        harfinal.members.DMember (v16 protocol); predictor = DMember (fold mean / full model)
  E<k>@M               harfinal.members.CMember with a FIXED landmark count M (rung); predictor = CMember (refit)
  HAL_s{0,1}_m1       halmodel.hal26.HALRegressor26 per outer fold (deterministic work caps); predictor = fold mean.
                      Research-only since P0: no regime list contains HAL (weight 0 on all v16 tasks). Code kept.
  E3                  comp_fast har_s1c_pc. Stage 2 stops after j = 10 L-BFGS iterations (comp_maxiter 10; SIM section
                      4). This is a deterministic work limit, not a time stop. Size gate d_enc <= 40, n <= 15 000 (O5).
                      Solver (round 27 S1 P2a): runs/r27_e3policy.action_policy picks direct / PCG from the basis size
                      P, the rows and LEASE_VRAM_GB (was: fixed direct_gb 1.0). R27_E3_LEGACY=1 restores the old value.
  PIECEWISE              halmodel.routed26 piecewise (region) member (router + one local kernel model per region). Plumbing only (P0):
                      no regime list contains it. P1 uses it.
Action lists per regime: har_actions() (finite, size-adaptive, label-free except the landmark ladder rule).
R_BIT (PROVISIONAL; halmodel/rbit26.py): when it fires on the training X, E4 and E7 are fit WITHOUT the linear block
(params linear=False, = tau 0). No action is added. It fires on 1 of 13 tasks; external validation is still necessary.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "runs"), os.path.join(ROOT, "integration", "tabarena_har_final")):
    if p not in sys.path:
        sys.path.insert(0, p)

from halmodel import anytime26 as A  # noqa: E402
from halmodel import enames as EN  # noqa: E402

CACHE = os.path.join(ROOT, "data", "lite51_cache")
OUTROOT = os.path.join(ROOT, "runs", "logs", "r26", "O5")
S1_COSTMODEL = os.path.join(ROOT, "runs", "logs", "r25", "S1", "costmodel.json")
COSTMODEL26 = os.path.join(OUTROOT, "costmodel26.json")
REG_TASKS = ("QSAR_fish_toxicity", "concrete_compressive_strength", "healthcare_insurance_expenses",
             "airfoil_self_noise", "Another-Dataset-on-used-Fiat-500", "QSAR-TID-11", "wine_quality",
             "miami_housing", "houses", "superconductivity", "Food_Delivery_Time", "physiochemical_protein",
             "diamonds")
C_MEMBERS = ("E7", "E6", "E4", "E5")
LADDER = (256, 512, 1024, 2048, 4096, 8192)
E3_MAXITER = 10                 # E3 stage-2 work limit j (SIM section 4: j 10 = j 30 error at 0.69x time)
E3_MAX_DENC, E3_MAX_N = 40, 15000
RBIT_MEMBERS = ("E4", "E7")    # members without the linear block when R_BIT fires (halmodel/rbit26.py)
INDUCTIVE_ROWS = 32


def log(msg):
    print(f"[r26 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================================================= data
def _read(task):
    from harfinal.clean import clean_columns
    d = os.path.join(CACHE, task)
    meta = json.load(open(os.path.join(d, "meta.json")))
    if meta["problem_type"] != "regression":
        raise ValueError(f"{task}: problem type {meta['problem_type']} (regression only)")
    df = pd.read_parquet(os.path.join(d, "data.parquet"))
    z = np.load(os.path.join(d, "split_r0f0.npz"))
    return meta, df, z["train"], z["test"], clean_columns


def load_data(task, source="lite"):
    """Training data dict for the runner. No test label in the dict."""
    from harfinal.members import make_folds
    from halmodel import devsplits25 as DS
    meta, df, tr, te, clean_columns = _read(task)
    Xall = clean_columns(df.drop(columns="__target__"))
    yall = df["__target__"].to_numpy(float)
    if source == "lite":
        X, y, Xt = Xall.iloc[tr].reset_index(drop=True), yall[tr], Xall.iloc[te].reset_index(drop=True)
        foldid = make_folds(y, "regression", seed=0)
        info = dict(source="lite", n_test=len(te))
    elif source.startswith("dev:"):
        name = source.split(":", 1)[1]
        outer = DS.load_lite_outer(task)
        Xtr = Xall.iloc[outer.train].reset_index(drop=True)
        groups, ginfo = DS.resolve_groups(DS.x_keys(Xtr), "auto")
        splits = DS.make_dev_splits(outer.train, yall[outer.train], "regression", groups=groups,
                                    n_repeats=3, n_folds=3, inner_folds=5, forbidden=outer.test)
        sp = next(s for s in splits if s.name == name)
        pos = {int(r): i for i, r in enumerate(outer.train)}
        itr = np.array([pos[int(r)] for r in sp.train])
        ite = np.array([pos[int(r)] for r in sp.test])
        X, y = Xtr.iloc[itr].reset_index(drop=True), yall[outer.train][itr]
        Xt = Xtr.iloc[ite].reset_index(drop=True)
        foldid = np.asarray(sp.inner_fold)
        info = dict(source=source, grouped=bool(sp.grouped), copy_share=ginfo.get("copy_share"),
                    n_test=len(ite), dev_test_rows_sha=DS.sha256_ids(sp.test))
    else:
        raise ValueError(source)
    del df
    return dict(task=task, X=X, y=np.asarray(y, float), Xt=Xt, foldid=np.asarray(foldid), info=info,
                cat_cols=[c for c in X.columns if str(X[c].dtype) in ("category", "object", "bool")])


def dev_test_labels(task, source):
    """Dev-split test labels (training rows of the Lite split). Called only after the fit (score_dev)."""
    from halmodel import devsplits25 as DS
    meta, df, tr, te, _ = _read(task)
    name = source.split(":", 1)[1]
    outer = DS.load_lite_outer(task)
    yall = df["__target__"].to_numpy(float)
    Xtr = _read(task)[4](df.drop(columns="__target__")).iloc[outer.train].reset_index(drop=True)
    groups, _ = DS.resolve_groups(DS.x_keys(Xtr), "auto")
    splits = DS.make_dev_splits(outer.train, yall[outer.train], "regression", groups=groups, n_repeats=3, n_folds=3,
                                inner_folds=5, forbidden=outer.test)
    sp = next(s for s in splits if s.name == name)
    return yall[sp.test]


# ================================================================================================= profile
def profile(data):
    """Label-free profile (recipe25.profile) + memory and sparsity numbers for the capacity table."""
    from halmodel import recipe25 as R
    X = data["X"]
    prof = R.profile(X, dict(problem_type="regression", cat_cols=data.get("cat_cols") or []))
    num = X.select_dtypes(include=[np.number])
    zero_share = float((num.to_numpy(float) == 0).mean()) if num.shape[1] else 0.0
    card = [int(X[c].nunique()) for c in X.columns if c in (data.get("cat_cols") or [])]
    prof.update(zero_share=round(zero_share, 4), n_cat=len(card), max_card=max(card or [0]),
                x_mem_gb=round(8.0 * prof["n"] * max(1, prof["d_enc"]) / 2 ** 30, 4),
                rules=sorted(R.fire_rules(prof), key=EN.rule_key))
    from halmodel import rbit26
    rb = rbit26.profile(X)                         # label-free; PROVISIONAL rule (fires on 1 of 13 tasks)
    prof["rbit"] = {k: v for k, v in rb.items() if k in ("n2", "share2", "minor_median", "row_cv", "row_nval", "fires")}
    if rb["fires"]:
        prof["rules"] = sorted(set(prof["rules"]) | {"R_BIT"}, key=EN.rule_key)
    return prof


def shape_of(prof, n_test=0):
    return dict(n=int(prof["n"]), d=int(prof["d"]), d_enc=int(prof["d_enc"]), U=int(prof["U"]), n_test=int(n_test),
                rules=list(prof.get("rules", [])), ladder=list(LADDER))


# ================================================================================================= cost laws
def _s1():
    with open(S1_COSTMODEL) as f:
        return json.load(f)


def _calib():
    if os.path.exists(COSTMODEL26):
        with open(COSTMODEL26) as f:
            return json.load(f)
    return {}


def make_cost_model(hw="laptop", s1=None, calib=None, online=True, overhead=True):
    """Laptop-reference laws (S1 shapes) x the r26 calibration factor of each family (runs/r26_costfit.py).
    KERNEL law with an EXPLICIT landmark count M (the S1 law used min(U, 4096)). Every law may fail; CostModel26 then
    gives the explicit fallback."""
    from halmodel import sched25 as S
    s1 = _s1() if s1 is None else s1
    cal = (_calib() if calib is None else calib).get("families", {})

    def fam_factor(fam):
        c = cal.get(fam, {})
        return float(c.get("factor", 1.0)), float(c.get("sd_log", np.nan))

    def c_law(p, sh):
        member, M = p["member"], int(p["M"])
        n = int(sh["n"])
        Meff = min(M, int(sh.get("U") or n))
        nested = n <= 20000
        f = S.c_features(n, Meff, int(sh["d_enc"]), nested, member)
        k = s1["c"][member]
        raw = max(1.0, sum(a * b for a, b in zip(f, k))) * math.exp(s1.get("c_bias_log", 0.0))
        fac, sd = fam_factor("KERNEL")
        sd = s1["c_sd_log"] if not np.isfinite(sd) else sd
        if Meff > 4096:                                  # law fails both ways at M 8192 (audit_runtime 3.3)
            sd += 0.5
            if member in ("E4", "E5") and nested:
                raw *= 2.0
        return raw * fac, sd

    def fam_law(law_name, fam):
        def law(p, sh):
            fm = s1["fam"]["fam"][law_name]
            x = S.fam_x(p.get("law_name", law_name), int(sh["n"]), int(sh["d_enc"]), False)
            sec = math.exp(fm["coef"][0] + sum(a * b for a, b in zip(fm["coef"][1:], x)))
            fac, sd = fam_factor(fam)
            return sec * fac, (fm["sd"] if not np.isfinite(sd) else sd)
        return law

    def plus(law, fam):                                  # + child spawn, imports, data load, predict (r26 smoke)
        def f(p, sh):
            sec, sd = law(p, sh)
            return sec + (PROC_OVERHEAD_S.get(fam, 3.0) if overhead else 0.0), sd
        return f

    def routed_law(p, sh):                               # K local kernel fits on about n / K rows each
        K = int(p.get("K") or (p.get("router") or {}).get("k", 4))
        loc = p.get("local") or {}
        n = int(sh["n"])
        shk = dict(sh, n=max(1, n // K), U=max(1, int(sh.get("U") or n) // K))
        sec, sd = c_law(dict(member=loc.get("member", "E4"), M=int(loc.get("M", 2048))), shk)
        return K * sec, sd + 0.3

    laws = dict(KERNEL=c_law, LINEAR=fam_law("E1", "LINEAR"), ADDITIVE=fam_law("E2", "ADDITIVE"),
                HAL=fam_law("HAL", "HAL"), PAIRWISE=fam_law("E3", "PAIRWISE"), PIECEWISE=routed_law)
    return A.CostModel26({k: plus(v, k) for k, v in laws.items()}, online=online)


# per-action wall overhead outside the member fit (child spawn + imports + data pickle + test predict + CUDA init);
# r26 airfoil smoke: wall - t_fit = 2.4-3.4 s (D, HAL), 5.2-5.9 s (C)
PROC_OVERHEAD_S = {"KERNEL": 5.5, "PAIRWISE": 6.0, "LINEAR": 3.0, "ADDITIVE": 3.0, "HAL": 3.0, "PIECEWISE": 8.0}


# ================================================================================================= action lists
def _rung_at_or_below(M, U):
    return int(min(M, U))


def har_actions(prof, regime, cost, shape, prep_s=0.0):
    """Finite, size-adaptive action list of one regime. Label-free except the ladder rule (applied at run time).
    Order = priority; the runner skips an action whose q84 estimate does not fit the time left.
    fast     : E1; E7 E6 E4 E5 at the largest rung M_f in {256 .. 2048} whose four kernel fits (q50) use <= 70 %
               of (300 - 60 - prep) s; E2 when FIRE_E2 fires.
    standard : E1; the 4 kernel members at M_s = largest rung in {1024, 2048, 4096} (<= U) whose four q84 fit 2700 s;
               E2 (FIRE_E2); E3 (d_enc <= 40, n <= 15 000); ladder rungs of E4 / E7 up to min(U, 4096).
    full     : the standard list (same order: a resume continues it) + ladder rungs of E4 / E7 up to
               min(U, 8192). Ends at exhaustion, saturation or the deadline. HAL is NOT in the list (P0: research-only).
    R_BIT (PROVISIONAL): when the rule fires, every E4 / E7 action (also the rungs) has params linear=False.
    The list does not depend on any measured time (prep_s is kept at 0 by the CLI), so a resume rebuilds the
    same list."""
    U, n = int(prof["U"]), int(prof["n"])
    fn = "r26_common:"
    rbit = "R_BIT" in prof.get("rules", [])

    def cp(member, M):                                   # params of a kernel action; R_BIT removes the linear block
        p = dict(member=member, M=M, base=member)
        if rbit and member in RBIT_MEMBERS:
            p.update(linear=False, rbit=True)
        return p

    def c_cost(member, M, q=0.0):
        a = A.Action(f"{member}@{M}", "KERNEL", fn + "act_c", dict(member=member, M=M, base=member))
        return cost.estimate(a, shape).q(q)

    acts = [A.Action("E1", "LINEAR", fn + "act_d", dict(member="E1"), block=1, protected=True)]
    if regime == "fast":
        avail = 0.7 * max(0.0, A.FAST.stop_at - prep_s - 5.0)
        Mf = None
        for M in (2048, 1024, 512, 256):
            Mm = _rung_at_or_below(M, U)
            if sum(c_cost(c, Mm) for c in C_MEMBERS) <= avail:
                Mf = Mm
                break
        Mf = Mf or _rung_at_or_below(256, U)
        cs = sorted(C_MEMBERS, key=lambda c: (c_cost(c, Mf), c))
        acts += [A.Action(f"{c}@{Mf}", "KERNEL", fn + "act_c", cp(c, Mf), block=2) for c in cs]
        if "FIRE_E2" in prof.get("rules", []):
            acts.append(A.Action("E2", "ADDITIVE", fn + "act_d", dict(member="E2"), block=3))
        return acts
    Ms = None
    for M in (4096, 2048, 1024):
        Mm = _rung_at_or_below(M, U)
        if sum(c_cost(c, Mm, 1.0) for c in C_MEMBERS) <= 2700.0 - prep_s:
            Ms = Mm
            break
    Ms = Ms or _rung_at_or_below(1024, U)
    cs = sorted(C_MEMBERS, key=lambda c: (c_cost(c, Ms), c))
    acts += [A.Action(f"{c}@{Ms}", "KERNEL", fn + "act_c", cp(c, Ms), block=2) for c in cs]
    if "FIRE_E2" in prof.get("rules", []):
        acts.append(A.Action("E2", "ADDITIVE", fn + "act_d", dict(member="E2"), block=3))
    if prof["d_enc"] <= E3_MAX_DENC and n <= E3_MAX_N:
        acts.append(A.Action("E3", "PAIRWISE", fn + "act_e3", dict(law_name="E3", comp_maxiter=E3_MAXITER), block=4))
    top_std = min(U, 4096)

    def add_rungs(top, block):
        for base in ("E4", "E7"):
            for M in LADDER:
                Mm = min(M, U)
                if Ms < Mm <= top and all(x.aid != f"{base}@{Mm}" for x in acts):
                    acts.append(A.Action(f"{base}@{Mm}", "KERNEL", fn + "act_c", cp(base, Mm),
                                         block=block, ladder=(base, Mm)))
    add_rungs(top_std, 5)
    if regime == "standard":
        return acts
    # P0: HAL_s1_m1 / HAL_s0_m1 are research-only (weight 0 on all v16 tasks). act_hal stays for research runs.
    add_rungs(min(U, 8192), 7)
    return acts


# ================================================================================================= actions (child side)
def _ind_gap(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _inductive(model, Xt, te):
    k = min(INDUCTIVE_ROWS, len(Xt))
    return _ind_gap(model.predict(Xt.iloc[:k].reset_index(drop=True)), te[:k])


def act_d(data, a):
    from harfinal.members import DMember
    p = a["params"]
    t0 = time.perf_counter()
    mb = DMember(p["member"], seed=0)
    if p["member"] == "E2" and "FIRE_E2" not in (data.get("rules") or ["FIRE_E2"]):
        raise A.NotApplicable("FIRE_E2 does not fire")
    oof = mb.fit(data["X"], data["y"], data["foldid"], "regression", 0)
    t_fit = time.perf_counter() - t0
    t = time.perf_counter()
    te = mb.predict(data["Xt"]) if data.get("Xt") is not None else None
    tp = time.perf_counter() - t
    info = dict(getattr(mb, "info_", {}) or {}, t_fit=round(t_fit, 3), t_predict=round(tp, 3))
    if te is not None:
        info["inductive_gap"] = _inductive(mb, data["Xt"], te)
    return dict(oof=np.asarray(oof, float), te=te, model=mb, info=_jsonable(info))


try:
    from harfinal.members import CMember as _CMember
except Exception:   # pragma: no cover - engine missing
    _CMember = object


class CMember26(_CMember):
    """CMember with a fixed landmark count (rung): M = min(rung, U). No pick_M pilot. Engine unchanged."""

    rung_M = 4096

    def _pick_M(self, X, yfit, foldid, task, classes):
        U = int(len(X.drop_duplicates()))
        return int(min(U, self.rung_M)), dict(rule=f"fixed rung {self.rung_M} (min with U)", n_unique=U)


def act_c(data, a):
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    p = a["params"]
    t0 = time.perf_counter()
    mb = CMember26(p["member"], seed=0)
    mb.rung_M = int(p["M"])
    with linear_block(bool(p.get("linear", True))):
        oof = mb.fit(data["X"], data["y"], data["foldid"], "regression", 0)
    t_fit = time.perf_counter() - t0
    t = time.perf_counter()
    te = mb.predict(data["Xt"]) if data.get("Xt") is not None else None
    tp = time.perf_counter() - t
    info = dict(mb.info_, t_fit=round(t_fit, 3), t_predict=round(tp, 3), linear=bool(p.get("linear", True)),
                linear_engine=bool(getattr(mb.model_, "linear", True)))
    if te is not None:
        info["inductive_gap"] = _inductive(mb, data["Xt"], te)
    return dict(oof=np.asarray(oof, float), te=None if te is None else np.asarray(te, float), model=mb,
                info=_jsonable(info))


class linear_block:
    """Context: every engine model that harfinal.members.CMember builds gets linear = <flag>. linear=False removes the
    linear block Z = [Phi, sqrt(a_lin) Lc, c0 1] -> [Phi, c0 1] (= tau 0 of runs/r23LP_tau.py; report/round26_O3_binary
    section 1.2). The engine file is not changed: the context wraps halmodel.har_nys_port.make_model for this call
    only. CMember.predict reads the folded weights (no linear weight when linear=False), so predict needs no flag."""

    def __init__(self, linear=True):
        self.linear = bool(linear)

    def __enter__(self):
        if self.linear:
            return self
        from halmodel import har_nys_port as H
        self._H, self._orig = H, H.make_model

        def make_model(*a, **k):
            m = self._orig(*a, **k)
            m.linear = False
            return m
        H.make_model = make_model
        return self

    def __exit__(self, *exc):
        if not self.linear:
            self._H.make_model = self._orig
        return False


class CLocal:
    """Local learner of a piecewise (region) member: CMember26 at a fixed rung M (min with the region's unique rows).
    fit(X, y, foldid) returns the member OOF on the region rows (nested OOF, outer fold ids of those rows)."""

    def __init__(self, member="E4", M=2048, linear=True):
        self.member, self.M, self.linear = member, int(M), bool(linear)

    def fit(self, X, y, foldid):
        self.m_ = CMember26(self.member, seed=0)
        self.m_.rung_M = self.M
        with linear_block(self.linear):
            oof = self.m_.fit(X, y, foldid, "regression", 0)
        self.info_ = _jsonable(dict(self.m_.info_, linear=self.linear))
        return oof

    def predict(self, X):
        return np.asarray(self.m_.predict(X), float)


def act_routed(data, a):
    """Piecewise (region) member (halmodel.routed26). params: router (spec: kind centroid | threshold, k, seed, features,
    thresholds), local (member, M, linear), min_rows. ONE local model per row. Not in any regime list (P0)."""
    from halmodel import routed26 as RT
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    p = a["params"]
    loc = p.get("local") or {}
    t0 = time.perf_counter()
    try:
        res = RT.fit_routed(data["X"], data["y"], data["foldid"], p["router"],
                            lambda: CLocal(loc.get("member", "E4"), loc.get("M", 2048), loc.get("linear", True)),
                            data.get("Xt"), int(p.get("min_rows", 20)))
    except ValueError as e:
        raise A.NotApplicable(str(e))
    res["info"] = _jsonable(dict(res["info"], t_fit=round(time.perf_counter() - t0, 3)))
    return res


class FoldMean:
    """Predictor = mean of the outer-fold models (HAL; the r13D rule)."""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([np.asarray(m.predict(X), float) for m in self.models], axis=0)


def act_hal(data, a):
    from halmodel.estimator import release_fast
    from halmodel.hal26 import HALRegressor26
    p = a["params"]
    thr = int(os.environ.get("LEASE_THREADS", "4") or 4)
    oof = np.zeros(len(data["y"]))
    models, notes = [], []
    with release_fast():
        for v in np.unique(data["foldid"]):
            tr = data["foldid"] != v
            est = HALRegressor26(smoothness=int(p["s"]), max_order=1, seed=0, n_threads=thr,
                                 max_basis=int(p.get("max_basis", 20000)), n_lambda=int(p.get("path_cap", 60)))
            est.fit(data["X"][tr].reset_index(drop=True), data["y"][tr])
            oof[~tr] = est.predict(data["X"][~tr].reset_index(drop=True))
            notes.append(dict(stopped=getattr(est, "stopped_reason_", None), p=getattr(est.basis_, "p", None),
                              n_terms=getattr(est, "n_terms_", None), notes=getattr(est, "notes_", None)))
            models.append(est)
    fm = FoldMean(models)
    te = fm.predict(data["Xt"]) if data.get("Xt") is not None else None
    return dict(oof=oof, te=te, model=fm, info=_jsonable(dict(folds=notes)))


def act_e3(data, a):
    from harfinal.members import strat_folds
    from halmodel import comp_fast as CF
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    j_max = int(a["params"].get("comp_maxiter", E3_MAXITER))   # deterministic stage-2 work limit (SIM j = 10)
    vram = float(os.environ.get("LEASE_VRAM_GB", "4") or 4)
    t_pol = time.perf_counter()
    if os.environ.get("R27_E3_LEGACY"):                         # round-26 behaviour (direct_gb 1.0), for comparisons
        pol = dict(solver="direct", direct_gb=1.0, hcache_gb=CF.fast_budget_gb(len(data["y"]), 0, vram), legacy=True)
    else:                                                       # round 27 S1 (P2a): available-memory policy
        import r27_e3policy as VP
        pol = VP.action_policy(data["X"], data["foldid"], vram)
    pol["policy_s"] = round(time.perf_counter() - t_pol, 3)

    def model(n):
        fo = dict(hcache=True, fcache=True, graph_pen=True, pred_chunk=-1, hcache_gb=pol["hcache_gb"])
        kw = dict(device="cuda", cache_gb=0.4, comp_maxiter=j_max, n_probe=0, seed=0, verbose=False,
                  engine_kw=dict(direct_prec="fp64", direct_gb=pol["direct_gb"], solver=pol["solver"]))
        return CF.make_member_fast("har_s1c_pc", "regression", fast_opts=fo, **kw)

    fits = []

    def fit(X, y, tag):
        t0 = time.perf_counter()
        m = model(len(y))
        m.fit(X, y, foldid=strat_folds(y, "regression", 5, seed=0))
        eng = m.model_
        fits.append(dict(fit=tag, n=len(y), P=int(getattr(eng, "P_", -1)), seconds=round(time.perf_counter() - t0, 2),
                         direct_solves=int(getattr(eng, "direct_solves_", 0)),
                         pcg_solves=int(sum(1 for k in getattr(eng, "pcg_its", []) if k)),
                         mixed_fallbacks=int(getattr(eng, "mixed_fallbacks_", 0))))
        return m

    oof = np.zeros(len(data["y"]))
    for v in np.unique(data["foldid"]):
        tr = data["foldid"] != v
        mk = fit(data["X"][tr].reset_index(drop=True), data["y"][tr], f"outer{int(v)}")
        oof[~tr] = np.asarray(mk.decision_function(data["X"][~tr].reset_index(drop=True)), float)
        del mk
        log(f"E3 {fits[-1]}")
    m = fit(data["X"], data["y"], "full")
    log(f"E3 {fits[-1]}")
    try:
        m.model_._gstate = {}
    except Exception:
        pass
    te = np.asarray(m.decision_function(data["Xt"]), float) if data.get("Xt") is not None else None
    return dict(oof=oof, te=te, model=_E3Pred(m), info=dict(comp_maxiter=j_max, work_limit="stage-2 L-BFGS iterations",
                                                            solver_policy=pol, fits=fits))


class _E3Pred:
    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return np.asarray(self.m.decision_function(X), float)


def _jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
