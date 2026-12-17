r"""Round 27 S2 (P2d): first REAL anytime pilot of the complete regression HAR estimator under its scheduler.

Built on halmodel/anytime26.AnytimeRunner (frozen; not edited) and runs/r26_common.py (member actions, cost laws).
New in this file (no frozen engine file is changed):
  - the r27 library: core E1, E2 (FIRE_E2), E4 E5 E6 E7 (R_BIT: E4 / E7 without the linear block),
    conditional piecewise (region) members E10 / E11 (hard 1-feature quartile router), E8 / E9 (<M>) (4-region k-means router, ONE shared
    gamma from the largest region), E13@4096 / E14@4096 (Full only), E3 (runner gate) and the landmark ladder rungs;
  - two scheduling POLICIES over the SAME action set (only the order differs; no member is ever removed):
      a = cheapest-first (sched25 rule: E1, then the core kernel members by predicted cost, then every other action by
          predicted cost);
      b = bounded theory-guided order from label-free training-X properties (see order_actions);
  - HistStore: every commit also writes history/state_<seq>.json + history/test_<seq>.npy (dev-test X predictions
    of the committed model) + one commits.jsonl line;
  - GridLedger: a wall-clock thread records the valid committed model at 1, 3, 5, 15, 30, 60, 120, 240 min
    (where the regime allows), with the actual wall time, peak tree RSS and peak GPU memory so far;
  - post: off-clock latency (batch, single row), explanation latency (score decomposition), exact reconstruction
    (score gap, prediction gap, clipped share) per checkpoint;
  - score: dev-test RMSE per checkpoint (the ONLY place that reads dev-test labels; separate process, after the fit);
  - curves / costfit: accuracy-vs-compute CSV + PNG; recalibrated cost model on measured end-to-end walls.

Leakage contract: the fit process gets a data pickle with training X / y / inner fold ids and the dev-test X only.
No dev-test label exists in the fit process. The stack, the scheduler, the ladder rule, the start gates and the
saturation stop read training values only (inner OOF of the stack). Checkpoint choice = the last commit (by clock).

Subcommands:
  export  --tasks T.. [--split d0_0]   write runs/logs/r27/S2/inputs/<task>_<split>.pkl + split_sha256.json
  plan    --task T --regime R          both policy orders with estimates (no fit)
  fit     --task T --regime R --policy a|b --out DIR [--null] [--hard-s S]
  post    --run DIR                    latency / exactness per checkpoint (GPU, off the budget clock)
  pipeline  (fit, then post, as two child processes; for Modal)
  score   --run DIR..                  dev-test RMSE per checkpoint (laptop; dev labels)
  curves  --runs DIR..                 CSV + PNG
  costfit --runs DIR..                 recalibrated cost model (runs/logs/r27/S2/costmodel27.json)
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from halmodel import anytime26 as A  # noqa: E402
from halmodel import enames as EN  # noqa: E402

OUT = os.path.join(ROOT, "runs", "logs", "r27", "S2")
INPUTS = os.path.join(OUT, "inputs")
GRID_MIN = (1, 3, 5, 15, 30, 60, 120, 240)
NULL_SEED = 20261130
ROUTER_SEED = 20261201
CORE_C = ("E4", "E5", "E6", "E7")
LIB_JSON = os.path.join(ROOT, "runs", "logs", "r27", "S1", "LIBRARY_r27.json")


def log(msg):
    print(f"[r27S2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha_arr(a):
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_frame(X):
    return hashlib.sha256(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes()).hexdigest()


# ================================================================================================= data
def export(tasks, split="d0_0"):
    """Laptop only. Training rows + dev-test X of the round-25 F dev split (no dev-test label)."""
    import r26_common as C
    os.makedirs(INPUTS, exist_ok=True)
    pth = os.path.join(INPUTS, "split_sha256.json")
    shas = json.load(open(pth)) if os.path.exists(pth) else {}
    for t in tasks:
        d = C.load_data(t, f"dev:{split}")
        assert "yt" not in d and "y_test" not in d
        key = f"{t}_{split}"
        shas[key] = dict(y=sha_arr(d["y"]), foldid=sha_arr(d["foldid"]), X=sha_frame(d["X"]), Xt=sha_frame(d["Xt"]),
                         n=len(d["y"]), n_test=len(d["Xt"]), dev_test_rows_sha=d["info"].get("dev_test_rows_sha"))
        with open(os.path.join(INPUTS, key + ".pkl"), "wb") as f:
            pickle.dump(d, f, protocol=4)
        log(f"exported {key}: n {len(d['y'])} n_test {len(d['Xt'])} d {d['X'].shape[1]}")
    json.dump(shas, open(pth, "w"), indent=1)


def load_input(task, split="d0_0"):
    key = f"{task}_{split}"
    d = pickle.load(open(os.path.join(INPUTS, key + ".pkl"), "rb"))
    ref = json.load(open(os.path.join(INPUTS, "split_sha256.json")))[key]
    got = dict(y=sha_arr(d["y"]), foldid=sha_arr(d["foldid"]), X=sha_frame(d["X"]), Xt=sha_frame(d["Xt"]))
    bad = {k: (got[k], ref[k]) for k in got if got[k] != ref[k]}
    if bad:
        print(f"FOLD MISMATCH {key}: {bad}", flush=True)
        sys.exit(1)
    log(f"{key}: split sha256 MATCH (n {len(d['y'])}, n_test {len(d['Xt'])})")
    for k in ("yt", "y_test", "y_dev_test"):
        assert k not in d, f"leakage: {k} in the fit data"
    return d


# ================================================================================================= label-free properties
def data_props(X: pd.DataFrame, prof: dict) -> dict:
    """Training-X statistics for policy b. No label, no task name."""
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    nun = np.array([X[c].nunique() for c in num]) if num else np.zeros(0)
    A_ = X[num].to_numpy(float) if num else np.zeros((len(X), 0))
    binary = float(np.mean(nun <= 2)) if len(nun) else 0.0
    cont = float(np.mean(nun > 32)) if len(nun) else 0.0
    zero = float(np.mean(A_ == 0)) if A_.size else 0.0
    # multivariate structure: share of variance off the first principal axis of the standardized numeric columns
    mv = None
    if A_.shape[1] >= 2:
        Z = (A_ - A_.mean(0)) / np.where(A_.std(0) > 0, A_.std(0), 1.0)
        rows = Z[np.random.default_rng(0).permutation(len(Z))[:4000]]
        ev = np.linalg.svd(rows, compute_uv=False) ** 2
        mv = float(1.0 - ev[0] / ev.sum())
    return dict(n=int(prof["n"]), d=int(prof["d"]), d_enc=int(prof["d_enc"]), U=int(prof["U"]),
                share_binary=round(binary, 4), share_continuous=round(cont, 4), zero_share=round(zero, 4),
                multivariate=None if mv is None else round(mv, 4), rbit=bool("R_BIT" in prof.get("rules", [])))


# policy b thresholds (pre-registered in runs/logs/r27/S2/PREREG.md; not tuned on any result)
B_LARGE_N = 5000          # "large": n >= 5000 training rows
B_CONT_SHARE = 0.5        # "continuous": >= 50 % of numeric columns with > 32 distinct values
B_SPARSE_BIN = 0.5        # "sparse binary": R_BIT fires (label-free rbit26 test) or >= 50 % binary columns and zero share >= 0.5


# ================================================================================================= library
def _c_aid(member, M):
    return f"{member}@{M}"


def library(prof, regime, cost, shape):
    """The r27 action SET of one regime (order = policy a order before sort). Label-free (ladder rule at run time).
    Draft library (S1 manifest pending): core from r26_common.har_actions + piecewise arms + E3 (runner gate)."""
    import r26_common as C
    acts = C.har_actions(prof, regime, cost, shape)
    # E3 = r26_common.act_e3, which uses the round-27 S1 solver policy (runs/r27_e3policy: direct when the direct
    # peak fits 0.85 x (LEASE_VRAM_GB - 0.5), else PCG). act_e3d below is kept only for reference.
    cM = [a.params["M"] for a in acts if a.family == "KERNEL" and a.ladder is None]
    Mc = int(min(cM)) if cM else 1024
    U = int(prof["U"])
    rbit = "R_BIT" in prof.get("rules", [])
    Mr = int(min(Mc, 2048)) if regime == "fast" else 2048
    arms = [("quantile_feature", Mr, "PIECEWISE"), (f"kmeans_shared{Mr}", Mr, "PIECEWISE_SHARED")]
    if regime == "full":
        arms.append(("kmeans_own4096", 4096, "PIECEWISE"))
    for arm, M, fam in arms:
        for member in ("E4", "E7"):
            p = dict(arm=arm, member=member, M=int(min(M, U)), K=4, local=dict(member=member, M=int(min(M, max(1, U // 4)))),
                     linear=not rbit, rbit=rbit)
            acts.append(A.Action(EN.piecewise_aid(arm, member, None if arm == "quantile_feature" else M), fam,
                                 "r27_anytime:act_routed27", p, block=6))
    return acts


def make_cost():
    import r26_common as C
    cost = C.make_cost_model()
    routed = cost.laws["PIECEWISE"]

    def routed_shared(p, sh):            # largest region: full gamma grid; 3 regions: one gamma
        s, sd = routed(p, sh)
        return 0.35 * s, sd
    cost.laws["PIECEWISE_SHARED"] = routed_shared
    cal = os.path.join(OUT, "costmodel27.json")
    if os.environ.get("R27_COST") == "recal" and os.path.exists(cal):
        fac = json.load(open(cal))["families"]
        for fam, law in list(cost.laws.items()):
            if fam in fac:
                f, sdv = float(fac[fam]["factor"]), float(fac[fam]["sd_log"])
                cost.laws[fam] = (lambda law_, f_, s_: (lambda p, sh: (law_(p, sh)[0] * f_, s_)))(law, f, sdv)
    return cost


def order_actions(acts, policy, props, cost, shape):
    """Return (ordered actions, why). Both policies return a PERMUTATION of acts (tested). E1 first in both."""
    est = {a.aid: cost.estimate(a, shape).seconds for a in acts}
    cost.log.clear()
    dlin = [a for a in acts if a.aid == "E1"]
    core = [a for a in acts if a.family == "KERNEL" and a.ladder is None and a.params.get("member") in CORE_C]
    rest = [a for a in acts if a not in dlin and a not in core]
    key = lambda a: (est[a.aid], EN.legacy_key(a.aid))  # noqa: E731
    if policy == "a":
        out = dlin + sorted(core, key=key) + sorted(rest, key=key)
        return out, ["cheapest-first: E1, core kernel members by q50 estimate, then all other actions by q50 estimate"]
    if policy != "b":
        raise ValueError(policy)
    why = []
    core_s = sorted(core, key=key)
    sparse_bin = props["rbit"] or (props["share_binary"] >= B_SPARSE_BIN and props["zero_share"] >= 0.5)
    exact = all(int(a.params["M"]) >= props["U"] for a in core)
    large_cont = (props["n"] >= B_LARGE_N and props["share_continuous"] >= B_CONT_SHARE and not sparse_bin)
    if sparse_bin:                       # R_BIT members (E4 / E7 without the linear block) first among the core
        core_s = sorted(core_s, key=lambda a: (a.params["member"] not in ("E4", "E7"), est[a.aid],
                                                EN.legacy_key(a.aid)))
        why.append("sparse binary (label-free): E4 / E7 (R_BIT form) first among the core kernel members")
    routed = [a for a in rest if a.family in ("PIECEWISE", "PIECEWISE_SHARED")]
    e3 = [a for a in rest if a.family == "PAIRWISE"]
    other = [a for a in rest if a not in routed and a not in e3]

    def arm_rank(a):                     # multivariate rule: E8 / E9 (shared gamma) before E13@4096 / E14@4096; E10 / E11 first
        arm = a.params.get("arm", "")
        return (0 if arm.startswith("quantile_feature") else 1 if arm.startswith("kmeans_shared") else 2, est[a.aid],
                EN.legacy_key(a.aid))
    routed_s = sorted(routed, key=arm_rank)
    if exact:
        why.append(f"exact kernel (U {props['U']} <= core rung M): all core kernel members first, then cheapest-first")
        out = dlin + core_s + sorted(rest, key=key)
    elif large_cont:
        why.append("large continuous data: localization (E10 / E11, then E8 / E9) right after the cheapest core kernel member")
        lad = [a for a in other if a.ladder is not None]
        oth = [a for a in other if a.ladder is None]
        out = dlin + core_s[:1] + routed_s[:4] + core_s[1:] + routed_s[4:] + sorted(oth, key=key) + e3 + \
            sorted(lad, key=key)
        why.append("then E13@4096 / E14@4096 (multivariate rule: after E8 / E9), other members by cost, E3 after the cheap "
                   "piecewise "
                   "members, larger landmark rungs last")
    else:
        why.append("no rule fires: the policy-a order (cheapest-first)")
        out = dlin + core_s + sorted(rest, key=key)
    # a ladder rung must come after its lower rungs (the runner's ladder rule needs them first): stable fix-up
    out = _ladder_fix(out)
    assert sorted(a.aid for a in out) == sorted(a.aid for a in acts), "policy b must be a permutation"
    return out, why


def _ladder_fix(acts):
    out = []
    for a in acts:
        out.append(a)
    for _ in range(len(out)):
        moved = False
        for i, a in enumerate(out):
            if a.ladder is None:
                continue
            base, M = a.ladder
            lower = [j for j, b in enumerate(out) if b.params.get("base") == base and b.family == "KERNEL"
                     and int(b.params.get("M", 0)) < M]
            if lower and max(lower) > i:
                out.insert(max(lower), out.pop(i))
                moved = True
                break
        if not moved:
            break
    return out


# ================================================================================================= routed actions
def _num_cols(X):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def n_min_of(n):
    return max(300, int(0.02 * n))


def k4_router(X, k=4, n_min=300):
    """Label-free k-means centroid router (routed26.CentroidRouter) on the numeric columns; k drops while a region
    has < n_min rows (P1 rule)."""
    from halmodel import routed26 as RT
    kk = k
    while True:
        r = RT.CentroidRouter.fit(X, k=kk, seed=ROUTER_SEED, features=_num_cols(X), n_init=4)
        cnt = np.bincount(r.route(X), minlength=r.K)
        if cnt.min() >= n_min or kk <= 2:
            return r
        kk -= 1


def quantile_feature_router(X, n_min=300):
    """P1 E10 / E11: the numeric feature with the largest depth-2 tree importance for the K4 labels (label-free
    distillation), quartile cuts, small bins merged with a neighbour."""
    from sklearn.tree import DecisionTreeClassifier
    from halmodel import routed26 as RT
    num = _num_cols(X)
    lab = k4_router(X, 4, n_min).route(X)
    E = X[num].to_numpy(float)
    c = DecisionTreeClassifier(max_depth=2, random_state=0).fit(E, lab)
    imp = c.feature_importances_
    f = num[int(np.argmax(imp))]
    x = X[f].to_numpy(float)
    cuts = list(np.unique(np.quantile(x, [0.25, 0.5, 0.75])))
    while True:
        cnt = np.bincount(np.searchsorted(np.asarray(cuts), x, side="left"), minlength=len(cuts) + 1)
        bad = np.flatnonzero(cnt < n_min)
        if not len(bad) or not cuts:
            break
        cuts.pop(min(int(bad[0]), len(cuts) - 1))
    if not cuts:
        raise A.NotApplicable(f"quantile_feature: feature {f} gives one region")
    return RT.ThresholdRouter([f], [cuts])


class CLocalG:
    """Local kernel learner with ONE fixed gamma (E8 / E9 regions other than the largest). Same arithmetic as CLocal."""

    def __init__(self, member, M, linear, gamma):
        self.member, self.M, self.linear, self.gamma = member, int(M), bool(linear), gamma

    def fit(self, X, y, foldid):
        import r26_common as C
        self.m_ = C.CMember26(self.member, seed=0)
        self.m_.rung_M = self.M
        g = tuple(self.gamma) if isinstance(self.gamma, (list, tuple)) else float(self.gamma)
        self.m_.cfg = dict(self.m_.cfg, gammas=(g,))
        with C.linear_block(self.linear):
            oof = self.m_.fit(X, y, foldid, "regression", 0)
        self.info_ = C._jsonable(dict(self.m_.info_, linear=self.linear, gamma_fixed=True))
        return oof

    def predict(self, X):
        return np.asarray(self.m_.predict(X), float)


def act_routed27(data, a):
    """Piecewise (region) member: hard router (label-free, training X) + one local kernel model per region on the raw y of the
    region (outer fold ids of its rows). E8 / E9: the largest region picks gamma; the other regions reuse it."""
    import r26_common as C
    from halmodel import routed26 as RT
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    import torch
    p = a["params"]
    X = data["X"].reset_index(drop=True)
    y = np.asarray(data["y"], float)
    fid = np.asarray(data["foldid"])
    t0 = time.perf_counter()
    nm = n_min_of(len(y))
    arm = p["arm"]
    router = quantile_feature_router(X, nm) if arm.startswith("quantile_feature") else k4_router(X, 4, nm)
    r = router.route(X)
    sizes = np.bincount(r, minlength=router.K)
    t_router = time.perf_counter() - t0
    order = list(np.argsort(-sizes)) if arm.startswith("kmeans_shared") else list(range(router.K))
    models = [None] * router.K
    oof = np.zeros(len(y))
    gamma, infos, peak = None, {}, 0.0
    for k in order:
        i = np.flatnonzero(r == k)
        if len(np.unique(fid[i])) < len(np.unique(fid)):
            raise A.NotApplicable(f"{arm}: region {k} misses an outer fold")
        Mk = int(min(p["M"], len(i)))
        if arm.startswith("kmeans_shared") and gamma is not None:
            m = CLocalG(p["member"], Mk, p.get("linear", True), gamma)
        else:
            m = C.CLocal(p["member"], Mk, p.get("linear", True))
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        oof[i] = np.asarray(m.fit(X.iloc[i].reset_index(drop=True), y[i], fid[i]), float).ravel()
        infos[int(k)] = m.info_
        peak = max(peak, float(m.info_.get("peak_vram_gb") or 0.0))
        if arm.startswith("kmeans_shared") and gamma is None:
            gamma = m.info_.get("g")
        models[k] = m
    model = RT.RoutedPredictor(router, models, columns=list(X.columns))
    t = time.perf_counter()
    te = model.predict(data["Xt"].reset_index(drop=True)) if data.get("Xt") is not None else None
    info = dict(router=model.router_export, region_sizes=sizes.tolist(), local_info=infos, shared_gamma=gamma,
                t_router=round(t_router, 3), t_fit=round(time.perf_counter() - t0, 3),
                t_predict=round(time.perf_counter() - t, 3), peak_vram_gb=round(peak, 3),
                complexity=model.complexity())
    return dict(oof=oof, te=te, model=model, info=C._jsonable(info))


def act_e3d(data, a):
    """r26_common.act_e3 with the direct solve allowed up to half the VRAM budget (R27_VRAM_GB or LEASE_VRAM_GB)."""
    import r26_common as C
    from harfinal.members import strat_folds
    from halmodel import comp_fast as CF
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    vram = float(os.environ.get("R27_VRAM_GB") or os.environ.get("LEASE_VRAM_GB") or 4)
    dgb = round(0.5 * vram, 2)
    j_max = int(a["params"].get("comp_maxiter", C.E3_MAXITER))

    def model(n):
        fo = dict(hcache=True, fcache=True, graph_pen=True, pred_chunk=-1)
        fo["hcache_gb"] = CF.fast_budget_gb(n, 0, vram)
        kw = dict(device="cuda", cache_gb=0.4, comp_maxiter=j_max, n_probe=0, seed=0, verbose=False,
                  engine_kw=dict(direct_prec="fp64", direct_gb=dgb))
        return CF.make_member_fast("har_s1c_pc", "regression", fast_opts=fo, **kw)

    def fit(X, y):
        m = model(len(y))
        m.fit(X, y, foldid=strat_folds(y, "regression", 5, seed=0))
        return m
    import torch
    torch.cuda.reset_peak_memory_stats()
    oof = np.zeros(len(data["y"]))
    for v in np.unique(data["foldid"]):
        tr = data["foldid"] != v
        mk = fit(data["X"][tr].reset_index(drop=True), data["y"][tr])
        oof[~tr] = np.asarray(mk.decision_function(data["X"][~tr].reset_index(drop=True)), float)
        del mk
    m = fit(data["X"], data["y"])
    try:
        m.model_._gstate = {}
    except Exception:
        pass
    te = np.asarray(m.decision_function(data["Xt"]), float) if data.get("Xt") is not None else None
    return dict(oof=oof, te=te, model=C._E3Pred(m),
                info=dict(comp_maxiter=j_max, direct_gb=dgb, peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)))


# ================================================================================================= history + grid
class Monitor:
    """Peak RSS of this process tree (1 s samples) and peak device memory used (nvidia-smi, 5 s samples) minus the
    value at start (laptop WDDM gives no per-process number)."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.rss_peak = 0.0
        self.gpu_base = self._gpu()
        self.gpu_peak = 0.0
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _gpu():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout
            return float(o.strip().splitlines()[0])
        except Exception:
            return None

    def rss_now(self):
        import psutil
        tot = 0
        try:
            for q in [self.p] + self.p.children(recursive=True):
                try:
                    tot += q.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        return tot / 2 ** 30

    def _run(self):
        k = 0
        while not self._stop.is_set():
            self.rss_peak = max(self.rss_peak, self.rss_now())
            if k % 5 == 0 and self.gpu_base is not None:
                g = self._gpu()
                if g is not None:
                    self.gpu_peak = max(self.gpu_peak, (g - self.gpu_base) / 1024)
            k += 1
            time.sleep(1.0)

    def stop(self):
        self._stop.set()


class HistStore(A.CheckpointStore):
    """CheckpointStore + an append-only history of every commit (state copy, dev-test X prediction, one line)."""

    def __init__(self, root, on_commit=None):
        super().__init__(root)
        os.makedirs(os.path.join(root, "history"), exist_ok=True)
        self.on_commit = on_commit

    def commit(self, state, cols):
        st = super().commit(state, cols)
        h = os.path.join(self.root, "history")
        seq = st["seq"]
        A.atomic_write_json(os.path.join(h, f"state_{seq}.json"), {k: v for k, v in st.items() if k != "plan"})
        if "final_test" in cols:
            np.save(os.path.join(h, f"test_{seq}.npy"), np.asarray(cols["final_test"], float))
        if self.on_commit:
            self.on_commit(st)
        return st


class GridLedger:
    """Valid committed model at each grid time (budget clock). tick() records every grid time <= now that is not
    recorded yet: the model = the last commit with clock <= grid time (the prior model before any member)."""

    def __init__(self, path, clock, regime, monitor=None):
        self.path, self.clock, self.regime, self.mon = path, clock, regime, monitor
        self.grid = [60.0 * g for g in GRID_MIN if 60.0 * g <= regime.hard_s + 1e-9]
        self.done = set()
        self.commits = []           # (clock_s, summary)
        self.lock = threading.Lock()
        self.vram_peak_actions = 0.0
        self._stop = threading.Event()

    def on_commit(self, st):
        recs = st.get("records", [])
        for r in recs:
            v = ((r.get("info") or {}).get("peak_vram_gb")) or 0.0
            self.vram_peak_actions = max(self.vram_peak_actions, float(v))
        si = st.get("stack_info") or {}
        summ = dict(seq=st["seq"], commit_clock_s=st["clock_s"], members=list(st.get("stack_members", [])),
                    w=(st.get("stack") or {}).get("w"), oof_rmse_crossfit=si.get("oof_rmse_crossfit"),
                    n_ok=sum(1 for r in recs if r.get("status") == "ok"),
                    statuses={r["aid"]: r["status"] for r in recs}, end_reason=st.get("end_reason"),
                    final=st.get("final", False))
        with self.lock:
            self.commits.append((float(st["clock_s"]), summ))
            with open(self.path.replace("grid.jsonl", "commits.jsonl"), "a") as f:
                f.write(json.dumps(dict(summ, wall_epoch=time.time(),
                                        rss_peak_gb=None if not self.mon else round(self.mon.rss_peak, 3),
                                        gpu_dev_peak_gb=None if not self.mon else round(self.mon.gpu_peak, 3),
                                        vram_peak_actions_gb=round(self.vram_peak_actions, 3)), default=str) + "\n")
        self.tick()

    def tick(self, final=False):
        now = self.clock.now()
        with self.lock:
            for g in self.grid:
                if g in self.done or (g > now and not final):
                    continue
                prior = [s for c, s in self.commits if c <= g]
                s = prior[-1] if prior else None
                row = dict(grid_min=g / 60.0, grid_s=g, recorded_clock_s=round(now, 3), after_end=bool(g > now),
                           model=s, rss_now_gb=None if not self.mon else round(self.mon.rss_now(), 3),
                           rss_peak_gb=None if not self.mon else round(self.mon.rss_peak, 3),
                           gpu_dev_peak_gb=None if not self.mon else round(self.mon.gpu_peak, 3),
                           vram_peak_actions_gb=round(self.vram_peak_actions, 3))
                with open(self.path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                self.done.add(g)

    def start(self):
        def run():
            while not self._stop.is_set():
                self.tick()
                time.sleep(0.5)
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._stop.set()


# ================================================================================================= fit
def build(task, regime_name, policy, split="d0_0", null=False, hard_s=None):
    import r26_common as C
    data = load_input(task, split)
    if null:
        data["y"] = np.random.default_rng(NULL_SEED).permutation(np.asarray(data["y"], float))
    regime = A.REGIMES[regime_name]
    if hard_s:
        regime = dataclasses.replace(regime, hard_s=float(hard_s), reserve_s=min(regime.reserve_s, 0.2 * float(hard_s)))
    prof = C.profile(data)
    data["rules"] = prof["rules"]
    shape = C.shape_of(prof, len(data["Xt"]))
    cost = make_cost()
    acts = library(prof, regime.name, cost, shape)
    props = data_props(data["X"], prof)
    ordered, why = order_actions(acts, policy, props, cost, shape)
    return data, regime, prof, shape, cost, ordered, why, props


def cmd_plan(a):
    for pol in ("a", "b"):
        data, regime, prof, shape, cost, acts, why, props = build(a.task, a.regime, pol)
        print(f"policy {pol}: {why}")
        print("  props", props, "rules", prof["rules"])
        for x in acts:
            e = cost.estimate(x, shape)
            print(f"   {x.aid:16s} {x.family:8s} est {e.seconds:8.1f} s q84 {e.q(1):8.1f} prot {x.protected}")


def cmd_fit(a):
    clock = A.WallClock()                       # process start = 0 (imports and data load are on the clock)
    t = time.perf_counter()
    data, regime, prof, shape, cost, acts, why, props = build(a.task, a.regime, a.policy, a.split, a.null, a.hard_s)
    prep_s = time.perf_counter() - t
    os.makedirs(a.out, exist_ok=True)
    if A.CheckpointStore(a.out).exists():
        raise SystemExit(f"{a.out} already holds a run")
    dpath = os.path.join(a.out, "_data.pkl")
    with open(dpath, "wb") as f:
        pickle.dump(data, f, protocol=4)
    mon = Monitor()
    ledger = GridLedger(os.path.join(a.out, "grid.jsonl"), clock, regime, mon)
    store = HistStore(a.out, on_commit=ledger.on_commit)
    ex = A.ChildExecutor(dpath, a.out, threads=int(os.environ.get("LEASE_THREADS", a.threads)))
    meta = dict(task=a.task, split=a.split, regime=regime.name, regime_def=dataclasses.asdict(regime), policy=a.policy,
                policy_why=why, props=props, null=a.null, profile=prof, order=[x.aid for x in acts],
                prep_s=round(prep_s, 3), prep_clock_s=round(clock.now(), 3), lease_id=os.environ.get("LEASE_ID"),
                host=__import__("platform").node(),
                gpu=Monitor._gpu() is not None, start_epoch=clock.t0, library=_lib_note())
    A.atomic_write_json(os.path.join(a.out, "run_meta.json"), meta)
    log(f"{a.task} {regime.name} policy {a.policy} null {a.null}: n {prof['n']} d_enc {prof['d_enc']} U {prof['U']} "
        f"rules {prof['rules']} props {props}")
    log("order: " + ", ".join(x.aid for x in acts))

    def finish_and_exit(code):
        ledger.tick(final=True)
        A.atomic_write_json(os.path.join(a.out, "DONE.json"), dict(by="watchdog", clock_s=round(clock.now(), 3)))
        os._exit(code)
    runner = A.AnytimeRunner(actions=acts, data=data, store=store, regime=regime, cost=cost, executor=ex, clock=clock,
                             shape=shape, log=log, watchdog=True, exit_fn=finish_and_exit,
                             extra_state=dict(task=a.task, source=f"dev:{a.split}", policy=a.policy, null=a.null))
    ledger.start()
    st = runner.run()
    ledger.stop()
    ledger.tick(final=True)
    mon.stop()
    A.atomic_write_json(os.path.join(a.out, "DONE.json"),
                        dict(by="runner", end_reason=st.get("end_reason"), clock_s=st["clock_s"],
                             rss_peak_gb=round(mon.rss_peak, 3), gpu_dev_peak_gb=round(mon.gpu_peak, 3)))
    log(f"done: end {st.get('end_reason')} clock {st['clock_s']:.1f} s members {st['stack_members']}")
    try:
        os.remove(dpath)
    except OSError:
        pass


def _lib_note():
    if os.path.exists(LIB_JSON):
        return dict(manifest=LIB_JSON, sha256=A.sha256_file(LIB_JSON))
    return dict(manifest=None, note="S1 manifest not present at launch: draft member list of the S2 brief")


# ================================================================================================= post (off clock)
class HistModel(A.Model26):
    def __init__(self, root, state):
        import pickle as pk
        self.root, self.state = root, state
        st = state.get("stack")
        self.members = []
        if st:
            for aid in state["stack_members"]:
                m = state["members"][aid]
                p = os.path.join(root, m["file"])
                if A.sha256_file(p) != m["sha256"]:
                    raise RuntimeError(f"member file {p}: sha256 mismatch")
                with open(p, "rb") as f:
                    self.members.append((aid, pk.load(f)))
        self.stack = st


def _seqs_of(run):
    rows = [json.loads(x) for x in open(os.path.join(run, "grid.jsonl"))]
    seqs = sorted({r["model"]["seq"] for r in rows if r.get("model")})
    st = A.CheckpointStore(run).load_state()
    return sorted(set(seqs) | {st["seq"]})


def cmd_post(a):
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception:
        pass
    for run in a.run:
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        data = load_input(meta["task"], meta["split"])
        Xt = data["Xt"].reset_index(drop=True)
        out = os.path.join(run, "post.jsonl")
        have = set()
        if os.path.exists(out):
            have = {json.loads(x)["seq"] for x in open(out)}
        for seq in _seqs_of(run):
            if seq in have:
                continue
            st = json.load(open(os.path.join(run, "history", f"state_{seq}.json")))
            m = HistModel(run, st)
            rec = dict(seq=seq, members=st.get("stack_members", []))
            if not m.stack:
                rec.update(kind="prior")
            else:
                k = min(1000, len(Xt))
                Xb = Xt.iloc[:k]
                m.predict(Xt.iloc[:8])                                   # warm-up (CUDA init, kernels)
                tb = []
                for _ in range(3):
                    t = time.perf_counter()
                    m.predict(Xb)
                    tb.append(time.perf_counter() - t)
                ts = []
                for i in range(23):
                    t = time.perf_counter()
                    m.predict(Xt.iloc[[i % len(Xt)]])
                    ts.append(time.perf_counter() - t)
                ts = ts[3:]
                t = time.perf_counter()
                dec = m.score_decomposition(Xt.iloc[:256]) if st["stack"]["mode"] == "raw" else dict(gap=None, parts={})
                t_exp = time.perf_counter() - t
                t = time.perf_counter()
                eq = m.export_equation()
                t_eq = time.perf_counter() - t
                rc = m.reconstruct(Xt)
                ref = os.path.join(run, "history", f"test_{seq}.npy")
                vs = float(np.max(np.abs(rc["prediction"] - np.load(ref)))) if os.path.exists(ref) else None
                rec.update(kind="stack", batch_s_per_1k=round(float(np.median(tb)) * 1000.0 / k, 4),
                           single_row_ms_p50=round(1e3 * float(np.median(ts)), 3),
                           single_row_ms_p95=round(1e3 * float(np.quantile(ts, 0.95)), 3),
                           explain_256_s=round(t_exp, 4), export_eq_s=round(t_eq, 4), n_parts=len(dec["parts"]),
                           decomp_gap=dec.get("gap"), score_gap=rc["score_gap"], pred_gap=rc["pred_gap"],
                           clipped_share=rc["clipped_share"], n_clipped_low=rc["n_clipped_low"],
                           n_clipped_high=rc["n_clipped_high"], clip_size_max=rc["clip_size_max"],
                           artifact_vs_run_maxabs=vs, eq_bytes=len(json.dumps(eq, default=str)),
                           model_bytes=sum(st["members"][x]["bytes"] for x in st["stack_members"]))
            with open(out, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            log(f"post {run} seq {seq}: {rec.get('kind')} {rec.get('batch_s_per_1k')} s/1k score_gap {rec.get('score_gap')}")


def cmd_pipeline(a):
    """fit and post as two child processes (the fit process clock starts at its own process start)."""
    py = sys.executable
    args = [py, "-u", os.path.abspath(__file__), "fit", "--task", a.task, "--regime", a.regime, "--policy", a.policy,
            "--out", a.out, "--split", a.split] + (["--null"] if a.null else []) + \
        (["--hard-s", str(a.hard_s)] if a.hard_s else [])
    rc = subprocess.call(args)
    log(f"fit rc {rc}")
    rc2 = subprocess.call([py, "-u", os.path.abspath(__file__), "post", "--run", a.out])
    log(f"post rc {rc2}")
    sys.exit(rc or rc2)


# ================================================================================================= score (dev labels)
def dev_labels(task, split):
    import r26_common as C
    os.makedirs(os.path.join(OUT, "devlabels"), exist_ok=True)       # laptop only; never staged to Modal
    cache = os.path.join(OUT, "devlabels", f"{task}_{split}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    y = C.dev_test_labels(task, f"dev:{split}")
    np.save(cache, y)
    return y


def cmd_score(a):
    rows = []
    for run in a.run:
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        yt = dev_labels(meta["task"], meta["split"])
        mean_rmse = A.rmse(yt, np.full(len(yt), float(np.mean(load_input(meta["task"], meta["split"])["y"]))))
        post = {}
        if os.path.exists(os.path.join(run, "post.jsonl")):
            post = {json.loads(x)["seq"]: json.loads(x) for x in open(os.path.join(run, "post.jsonl"))}
        done = json.load(open(os.path.join(run, "DONE.json"))) if os.path.exists(os.path.join(run, "DONE.json")) else {}
        fin = A.CheckpointStore(run).load_state()
        grid = [json.loads(ln) for ln in open(os.path.join(run, "grid.jsonl"))]
        if fin.get("final"):                       # the end-of-run model as one more checkpoint row
            com = [json.loads(x) for x in open(os.path.join(run, "commits.jsonl"))]
            last = com[-1]
            grid.append(dict(grid_min=round(float(fin["clock_s"]) / 60.0, 3), after_end=False, kind="end",
                             recorded_clock_s=fin["clock_s"], model=last, rss_peak_gb=last.get("rss_peak_gb"),
                             gpu_dev_peak_gb=last.get("gpu_dev_peak_gb"),
                             vram_peak_actions_gb=last.get("vram_peak_actions_gb")))
        com_rows = []
        for ln in open(os.path.join(run, "commits.jsonl")):
            c = json.loads(ln)
            p = os.path.join(run, "history", f"test_{c['seq']}.npy")
            com_rows.append(dict(run=os.path.relpath(run, ROOT), task=meta["task"], split=meta["split"], regime=meta["regime"],
                                 policy=meta["policy"], null=meta["null"], seq=c["seq"], clock_s=c["commit_clock_s"],
                                 n_ok=c["n_ok"], val_oof_rmse=c["oof_rmse_crossfit"],
                                 dev_rmse=A.rmse(yt, np.load(p)) if os.path.exists(p) else mean_rmse))
        pd.DataFrame(com_rows).to_csv(os.path.join(run, "commits_scored.csv"), index=False)
        for g in grid:
            s = g.get("model") or {}
            seq = s.get("seq")
            p = os.path.join(run, "history", f"test_{seq}.npy")
            dev = A.rmse(yt, np.load(p)) if (seq is not None and os.path.exists(p)) else (mean_rmse if seq is not None else None)
            po = post.get(seq, {})
            w = s.get("w") or []
            rows.append(dict(task=meta["task"], split=meta["split"], regime=meta["regime"], policy=meta["policy"], null=meta["null"],
                             run=os.path.relpath(run, ROOT), grid_min=g["grid_min"], after_end=g["after_end"],
                             recorded_clock_s=g["recorded_clock_s"], model_commit_clock_s=s.get("commit_clock_s"),
                             seq=seq, n_members=len(s.get("members") or []),
                             members=" ".join(f"{m}:{x:.3f}" for m, x in zip(s.get("members") or [], w) if x > 0),
                             completed=" ".join(k for k, v in (s.get("statuses") or {}).items() if v == "ok"),
                             val_oof_rmse=s.get("oof_rmse_crossfit"), dev_rmse=dev, dev_rmse_mean_pred=mean_rmse,
                             rss_peak_gb=g.get("rss_peak_gb"), gpu_dev_peak_gb=g.get("gpu_dev_peak_gb"),
                             vram_peak_actions_gb=g.get("vram_peak_actions_gb"),
                             batch_s_per_1k=po.get("batch_s_per_1k"), single_row_ms_p50=po.get("single_row_ms_p50"),
                             explain_256_s=po.get("explain_256_s"), score_gap=po.get("score_gap"),
                             pred_gap=po.get("pred_gap"), clipped_share=po.get("clipped_share"),
                             artifact_vs_run=po.get("artifact_vs_run_maxabs"),
                             kind=g.get("kind", "grid"),
                             stop_reason=(fin.get("end_reason") if (fin.get("final") and (g["after_end"] or g.get("kind") == "end"))
                                          else ("killed:" + done.get("by", "?") if not fin.get("final") else "running")),
                             end_reason=fin.get("end_reason"), end_clock_s=fin.get("clock_s")))
    df = pd.DataFrame(rows)
    dst = a.csv or os.path.join(OUT, "checkpoints.csv")
    if os.path.exists(dst) and a.append:
        old = pd.read_csv(dst)
        old = old[~old["run"].isin(df["run"])]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(dst, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["task", "regime", "policy", "null", "grid_min", "after_end", "n_members", "val_oof_rmse", "dev_rmse",
                  "dev_rmse_mean_pred", "stop_reason"]].to_string(index=False))
    return df


# ================================================================================================= curves + cost fit
def cmd_curves(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    df = pd.read_csv(a.csv or os.path.join(OUT, "checkpoints.csv"))
    df = df[~df["null"].astype(bool)]
    os.makedirs(os.path.join(OUT, "curves"), exist_ok=True)
    if "split" not in df:
        df["split"] = "d0_0"
    for (task, split), d in df.groupby(["task", "split"]):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for (reg, pol, _h), e in d.assign(_h=d["run"].astype(str).str.contains("modal")).groupby(["regime", "policy", "_h"]):
            e = e.sort_values("grid_min")
            ls = "-" if pol == "a" else "--"
            lab = f"{reg} / policy {pol}" + (" (Modal L4)" if "modal" in str(e["run"].iloc[0]) else " (laptop)")
            ax[0].plot(e["grid_min"], e["dev_rmse"], ls, marker="o", label=lab, drawstyle="steps-post")
            ax[1].plot(e["grid_min"], e["val_oof_rmse"], ls, marker="o", label=lab, drawstyle="steps-post")
        for x, t in zip(ax, ("dev-test RMSE (never used for a choice)", "training-only stack OOF RMSE")):
            x.set_xscale("log")
            x.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            x.set_xlabel("wall budget (min, from process start)")
            x.set_title(t, fontsize=9)
            x.grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        fig.suptitle(f"{task} dev {split}: anytime HAR (r27 S2)", fontsize=10)
        fig.tight_layout()
        p = os.path.join(OUT, "curves", f"{task}_{split}.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        log(f"wrote {p}")


def cmd_costfit(a):
    """Measured end-to-end action walls vs the r26 laws (online factor OFF). Factor = geometric mean of
    measured / law per family; sd_log = sd of the log ratio. Writes costmodel27.json + cost_table.csv."""
    import r26_common as C
    rows = []
    for run in a.run:
        st = A.CheckpointStore(run).load_state()
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        shape = st["shape"]
        base = make_cost()
        base.online = False
        plan = {x["aid"]: x for x in st["plan"]}
        for r in st["records"]:
            if r.get("status") not in ("ok", "killed_cap", "killed_deadline", "over_deadline"):
                continue
            x = plan[r["aid"]]
            act = A.Action(x["aid"], x["family"], x["fn"], x["params"], x["block"], tuple(x["regimes"]),
                           x["protected"], None if x["ladder"] is None else tuple(x["ladder"]))
            e = base.estimate(act, shape)
            rows.append(dict(run=os.path.relpath(run, ROOT), task=meta["task"], host="modal" if "modal" in run else "laptop",
                             aid=r["aid"], family=r["family"], status=r["status"], measured_s=r["seconds"],
                             law_s=round(e.seconds, 2), est_used_s=r.get("est_s"), est_source=r.get("est_source"),
                             n=shape["n"], d_enc=shape["d_enc"], M=x["params"].get("M")))
    df = pd.DataFrame(rows)
    ok = df[df.status == "ok"].copy()
    ok["lr"] = np.log(ok["measured_s"] / ok["law_s"])
    fam = {}
    for f, e in ok.groupby("family"):
        fam[f] = dict(factor=float(np.exp(e["lr"].mean())), sd_log=float(e["lr"].std(ddof=1)) if len(e) > 1 else 1.0,
                      n=int(len(e)), median_ratio=float(np.exp(e["lr"].median())))
    json.dump(dict(families=fam, note="r27 S2 end-to-end walls (child spawn + fit + test predict) / r26 law"),
              open(os.path.join(OUT, "costmodel27.json"), "w"), indent=1)
    df.to_csv(os.path.join(OUT, "cost_table.csv"), index=False)
    print(json.dumps(fam, indent=1))
    return fam


# ================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--tasks", nargs="+", required=True)
    e.add_argument("--split", default="d0_0")
    p = sub.add_parser("plan")
    p.add_argument("--task", required=True)
    p.add_argument("--regime", default="standard")
    for nm in ("fit", "pipeline"):
        f = sub.add_parser(nm)
        f.add_argument("--task", required=True)
        f.add_argument("--regime", required=True, choices=list(A.REGIMES))
        f.add_argument("--policy", required=True, choices=["a", "b"])
        f.add_argument("--out", required=True)
        f.add_argument("--split", default="d0_0")
        f.add_argument("--null", action="store_true")
        f.add_argument("--hard-s", type=float, default=None)
        f.add_argument("--threads", type=int, default=4)
    q = sub.add_parser("post")
    q.add_argument("--run", nargs="+", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run", nargs="+", required=True)
    s.add_argument("--csv", default=None)
    s.add_argument("--append", action="store_true")
    c = sub.add_parser("curves")
    c.add_argument("--csv", default=None)
    k = sub.add_parser("costfit")
    k.add_argument("--run", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.tasks, a.split)
    elif a.cmd == "plan":
        cmd_plan(a)
    elif a.cmd == "fit":
        cmd_fit(a)
    elif a.cmd == "pipeline":
        cmd_pipeline(a)
    elif a.cmd == "post":
        cmd_post(a)
    elif a.cmd == "score":
        cmd_score(a)
    elif a.cmd == "curves":
        cmd_curves(a)
    elif a.cmd == "costfit":
        cmd_costfit(a)


if __name__ == "__main__":
    main()
