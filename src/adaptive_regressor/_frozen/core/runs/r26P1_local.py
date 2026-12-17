r"""Round 26 stream P1: localized HAR breadth check (regression only).

Pre-registration: runs/logs/r26/P1/PREREG.md. Report: report/round26_P1_localized.md.
Data rule: dev splits of round 25 F (runs/r25R3_race.load_task; Lite r0_f0 TRAINING rows only; the Lite test
labels stay sealed). No Lite score. No Modal. Members E4 and E7 (runs/r12C_portfolio.CFGS); engine
halmodel/har_nys_port.port_fit (fp64, GPU). PLAIN OOF in every fit (nested=False).

Arms: G<M> (global), kmeans_own<M> (all-feature k-means regions), kmeans_shared2048 (the kmeans_own2048 regions,
one shared gamma from the largest region), quantile_feature (1 numeric feature, quartile cuts), R2k4 (2 numeric features, k-means), T1 / T2 (CART on y, depth 1 / 2).
Every piecewise arm is a hard gate over SEPARATE local fits on the raw y of each region. No residual fit.

Subcommands:
  fit      GPU lease. One npz per (member, arm, region); one JSON line per fit; resumable (skips finished npz).
  post     GPU lease. Routed predictor latency / size / rebuild gap; K4 interval curves; routing stability.
  analyze  CPU. Members, stacks, nulls, gate, ladder (runs/logs/r26/P1/summary.md, *.csv).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
OUT = os.environ.get("P1_OUT") or os.path.join(HERE, "logs", "r26", "P1")
O2 = os.path.join(HERE, "logs", "r26", "O2")
SEED = 20261201
JSONL = os.path.join(OUT, os.environ.get("P1_JSONL", "fits.jsonl"))
REF = "G4096"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jl(o):
    if isinstance(o, dict):
        return {str(k): jl(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jl(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def append_jsonl(path, rec):
    """One write per record (no mixed lines between processes)."""
    with open(path, "a") as fh:
        fh.write(json.dumps(jl(rec)) + "\n")


class RssPeak:
    """Peak RSS of this process (sampled every 50 ms)."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()

    def __enter__(self):
        self.peak = self.p.memory_info().rss
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.05)

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()
        self.peak = max(self.peak, self.p.memory_info().rss)


def parse_arm(a):
    """'G4096' -> ('G', 4096); 'kmeans_own2048' -> ('K', 2048); 'kmeans_shared2048' -> ('Ks', 2048);
    'quantile_feature' / 'R2k4' / 'T1' / 'T2'
    -> (kind, 2048); 'T1@512' -> ('T1', 512) (smoke size)."""
    if "@" in a:
        k_, m_ = a.split("@")
        return parse_arm(k_)[0], int(m_)
    if a[0] == "G":
        return "G", int(a[1:])
    if a.startswith("kmeans_own"):
        return "K", int(a[len("kmeans_own"):])
    if a.startswith("kmeans_shared"):
        return "Ks", int(a[len("kmeans_shared"):])
    return a, 2048


# ================================================================================================ router
class Router:
    """Explicit label-free or tree router. Encoding E(x): numeric columns as float; one 0/1 indicator per dev-train
    level of each categorical column. Kinds:
      none      one region.
      kmeans    z = (E(x)[cols] - mu) / sd; region = argmin_k ||z - c_k||^2 (ties to the lowest k).
      quantile  one encoded column j; region = number of cuts < x_j.
      tree      leaves of a CART tree; node rule x_f <= t goes left.
    The same code gives the training partition, the dev-test gate and the routed predictor."""

    def __init__(self, X):
        self.num, self.cat = [], {}
        for c in X.columns:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                self.num.append(c)
            else:
                self.cat[c] = sorted(s.astype(str).unique().tolist())
        self.names = list(self.num) + [f"{c}={v}" for c, lv in self.cat.items() for v in lv]
        self.orig = list(self.num) + [c for c, lv in self.cat.items() for _ in lv]
        self.kind = "none"
        self.K = 1

    def encode(self, X):
        A = [X[self.num].to_numpy(np.float64)]
        for c, lv in self.cat.items():
            s = X[c].astype(str).to_numpy()
            A.append(np.stack([(s == v).astype(np.float64) for v in lv], 1))
        return np.ascontiguousarray(np.concatenate(A, 1))

    # ---- builders
    def fit_kmeans(self, X, k, cols=None, n_min=0):
        from sklearn.cluster import KMeans
        E = self.encode(X)
        self.cols = np.arange(E.shape[1]) if cols is None else np.asarray(cols)
        Z = E[:, self.cols]
        self.mu = Z.mean(0)
        sd = Z.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = (Z - self.mu) / self.sd
        kk = k
        while True:
            km = KMeans(n_clusters=kk, n_init=4, random_state=SEED).fit(Z)
            self.C = np.asarray(km.cluster_centers_, np.float64)
            self.kind, self.K = "kmeans", kk
            lab = self.assign_E(E)
            cnt = np.bincount(lab, minlength=kk)
            if cnt.min() >= n_min or kk <= 2:
                break
            kk -= 1
        self.k_requested = k
        return lab

    def fit_quantile(self, X, j, n_min=0):
        E = self.encode(X)
        self.j = int(j)
        x = E[:, self.j]
        cuts = list(np.unique(np.quantile(x, [0.25, 0.5, 0.75])))
        while True:
            cnt = np.bincount(np.searchsorted(np.asarray(cuts), x, side="left"), minlength=len(cuts) + 1)
            bad = np.flatnonzero(cnt < n_min)
            if not len(bad) or not cuts:
                break
            b = int(bad[0])
            cuts.pop(min(b, len(cuts) - 1))                     # merge the small bin with a neighbour
        self.cuts = np.asarray(cuts, np.float64)
        self.kind, self.K = "quantile", len(cuts) + 1
        return self.assign_E(E)

    def fit_tree(self, X, y, depth, min_leaf):
        from sklearn.tree import DecisionTreeRegressor
        E = self.encode(X)
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=int(min_leaf), random_state=0).fit(E, y)
        tr = t.tree_
        self.t_feat = tr.feature.astype(np.int64)
        self.t_thr = tr.threshold.astype(np.float64)
        self.t_left = tr.children_left.astype(np.int64)
        self.t_right = tr.children_right.astype(np.int64)
        leaves = [i for i in range(tr.node_count) if self.t_left[i] < 0]
        self.leaf_id = {lf: k for k, lf in enumerate(leaves)}
        self.kind, self.K = "tree", len(leaves)
        return self.assign_E(E)

    # ---- gate
    def assign_E(self, E):
        n = len(E)
        if self.kind == "none":
            return np.zeros(n, np.int64)
        if self.kind == "kmeans":
            Z = (E[:, self.cols] - self.mu) / self.sd
            d2 = ((Z[:, None, :] - self.C[None, :, :]) ** 2).sum(-1)
            return np.argmin(d2, 1).astype(np.int64)
        if self.kind == "quantile":
            return np.searchsorted(self.cuts, E[:, self.j], side="left").astype(np.int64)
        node = np.zeros(n, np.int64)
        for _ in range(64):
            inner = self.t_left[node] >= 0
            if not inner.any():
                break
            ii = np.flatnonzero(inner)
            f = self.t_feat[node[ii]]
            go_left = E[ii, f] <= self.t_thr[node[ii]]
            node[ii] = np.where(go_left, self.t_left[node[ii]], self.t_right[node[ii]])
        return np.array([self.leaf_id[int(v)] for v in node], np.int64)

    def assign(self, X):
        return self.assign_E(self.encode(X))

    # ---- explicit form
    def features_used(self):
        if self.kind == "none":
            return []
        if self.kind == "kmeans":
            return sorted({self.orig[c] for c in self.cols})
        if self.kind == "quantile":
            return [self.orig[self.j]]
        return sorted({self.orig[f] for f in self.t_feat if f >= 0})

    def rules(self):
        """Explicit routing rules (text)."""
        if self.kind == "kmeans":
            L = [f"z = (E(x)[{len(self.cols)} cols] - mu) / sd; cell a iff for all b != a: "
                 "2 (c_b - c_a)^T z <= ||c_b||^2 - ||c_a||^2"]
            for a in range(self.K):
                for b in range(self.K):
                    if b != a:
                        w = 2 * (self.C[b] - self.C[a])
                        L.append(f"  a={a} b={b}: |w|_1={np.abs(w).sum():.4g} rhs={(self.C[b] ** 2).sum() - (self.C[a] ** 2).sum():.6g}")
            return L
        if self.kind == "quantile":
            return [f"region = #{{cuts < {self.names[self.j]}}}; cuts = {self.cuts.tolist()}"]
        if self.kind == "tree":
            L = []

            def walk(i, path):
                if self.t_left[i] < 0:
                    L.append(f"  leaf {self.leaf_id[i]}: " + (" AND ".join(path) or "all"))
                    return
                nm = self.names[self.t_feat[i]]
                walk(self.t_left[i], path + [f"{nm} <= {self.t_thr[i]:.6g}"])
                walk(self.t_right[i], path + [f"{nm} > {self.t_thr[i]:.6g}"])
            walk(0, [])
            return L
        return ["one region"]

    def intervals(self, e0, j, lo, hi):
        """Exact routing intervals along encoded column j (x_j = t, other columns fixed at e0) for t in [lo, hi].
        Returns [(t_lo, t_hi, region)] sorted by t. kmeans: closed form from the pairwise half-spaces."""
        if self.kind == "none":
            return [(lo, hi, 0)]
        if self.kind == "kmeans":
            if j not in set(self.cols.tolist()):
                return [(lo, hi, int(self.assign_E(e0[None])[0]))]
            q = int(np.flatnonzero(self.cols == j)[0])
            z0 = (e0[self.cols] - self.mu) / self.sd
            z0[q] = -self.mu[q] / self.sd[q]                    # z_q(t) = z0[q] + t / sd_q
            sq = (self.C ** 2).sum(1)
            out = []
            for a in range(self.K):
                tl, th = lo, hi
                for b in range(self.K):
                    if b == a:
                        continue
                    w = 2 * (self.C[b] - self.C[a])
                    A = w[q] / self.sd[q]                        # A t <= B
                    B = sq[b] - sq[a] - w @ z0
                    if A > 0:
                        th = min(th, B / A)
                    elif A < 0:
                        tl = max(tl, B / A)
                    elif B < 0:
                        tl, th = 1.0, 0.0
                if tl < th:
                    out.append((tl, th, a))
            return sorted(out)
        if self.kind == "quantile":
            if j != self.j:
                return [(lo, hi, int(self.assign_E(e0[None])[0]))]
            pts = [lo] + [c for c in self.cuts if lo < c < hi] + [hi]
            return [(pts[i], pts[i + 1], int(np.searchsorted(self.cuts, 0.5 * (pts[i] + pts[i + 1]))))
                    for i in range(len(pts) - 1)]
        pts = sorted({lo, hi} | {float(t) for f, t in zip(self.t_feat, self.t_thr) if f == j and lo < t < hi})
        out = []
        for i in range(len(pts) - 1):
            e = e0.copy()
            e[j] = 0.5 * (pts[i] + pts[i + 1])
            out.append((pts[i], pts[i + 1], int(self.assign_E(e[None])[0])))
        return out

    def size_bytes(self):
        if self.kind == "kmeans":
            return 8 * (self.C.size + 2 * len(self.mu))
        if self.kind == "quantile":
            return 8 * (len(self.cuts) + 1)
        if self.kind == "tree":
            return 8 * 4 * len(self.t_feat)
        return 0


def n_min_of(n):
    return max(300, int(0.02 * n))


def build_router(arm, D, k4_labels=None):
    """Router for one arm, built on the dev-train rows of the split only. T arms use the dev-train y."""
    X, n = D["Xtr"], len(D["y"])
    r = Router(X)
    kind, _ = parse_arm(arm)
    t = time.perf_counter()
    info = {}
    if kind == "G":
        lab = np.zeros(n, np.int64)
    elif kind in ("K", "Ks"):
        lab = r.fit_kmeans(X, 4, n_min=n_min_of(n))
    elif kind in ("quantile_feature", "R2k4"):
        from sklearn.tree import DecisionTreeClassifier
        E = r.encode(X)
        c = DecisionTreeClassifier(max_depth=2, random_state=0).fit(E, k4_labels)
        imp = {}
        for col, v in enumerate(c.feature_importances_):
            imp[r.orig[col]] = imp.get(r.orig[col], 0.0) + float(v)
        numimp = sorted([(v, f) for f, v in imp.items() if f in r.num], reverse=True)
        top = [f for v, f in numimp if v > 0] or [f for v, f in numimp]
        info["distill_importance"] = {f: round(v, 4) for v, f in numimp[:5]}
        if kind == "quantile_feature":
            lab = r.fit_quantile(X, r.names.index(top[0]), n_min=n_min_of(n))
        else:
            cols = [r.names.index(f) for f in top[:2]]
            lab = r.fit_kmeans(X, 4, cols=cols, n_min=n_min_of(n))
    elif kind in ("T1", "T2"):
        lab = r.fit_tree(X, D["y"], int(kind[1]), max(n_min_of(n), int(0.10 * n)))
    else:
        raise ValueError(arm)
    info.update(router_s=time.perf_counter() - t, K=r.K, sizes=np.bincount(lab, minlength=r.K).tolist(),
                features=r.features_used())
    return r, lab, info


# ================================================================================================ one fit
def strip_model(m):
    """Remove the instance-bound landmark method (not picklable); keep the deployed state."""
    if "_landmarks" in m.__dict__:
        del m.__dict__["_landmarks"]
    return m


def fit_one(cid, M, Xfit, yfit, fid, Xpred, gamma=None, recon=0):
    """One port_fit with PLAIN OOF. Returns arrays, record, deployable model (CPU-picklable)."""
    import torch
    import r12C_portfolio as P
    import r25R3_race as R
    from halmodel.har_nys_port import make_model, port_fit, _map
    cfg = dict(P.CFGS[cid])
    if gamma is not None:
        cfg["gammas"] = (tuple(gamma) if isinstance(gamma, (list, tuple)) else float(gamma),)
    m = R.nested_landmarks(make_model(cfg, M=int(M), gram_gb=0.8))
    Xp = Xpred.reset_index(drop=True) if len(Xpred) else None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with RssPeak() as rp:
        res = port_fit(m, Xfit.reset_index(drop=True), np.asarray(yfit, float), fid, X_test=Xp,
                       task="regression", k_top=1, smooth_steps=0, nested=False, fold_mean_test=False, fast=None,
                       recon_rows=recon if Xp is not None else 0, recon_slow_s=2.0, neutral_budget=0,
                       keep_curves=True)
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / 2 ** 30
    mb, info = res["members"]["r1"], res["info"]
    g = mb["g_test"]
    oof = mb["oof_plain"][:, 0]
    pred = mb["test"][:, 0] if Xp is not None else np.zeros(0)
    # ---- deployable predictor (final model at the selected gamma / lambda)
    rec = info["rec"][g]
    dev = torch.device("cuda")
    U = m._u(m.prep_.transform(Xfit.reset_index(drop=True)))
    kf = m._weighted_cross(m.L_, m.w_, [g])
    m.gamma_ = g
    m.map_ = _map(kf(m.L_)[0], U - m.mu_, m.linear)
    m.beta_ = rec["beta"][("all", mb["j_test"])].to(dev)
    gap = None
    if Xp is not None:
        chk = m.decision_function(Xp.iloc[:256])[:, 0]
        gap = float(np.abs(chk - pred[:256]).max() / max(np.abs(pred[:256]).max(), 1e-12))
    R_ = getattr(m, "R_", None)
    size = 8 * (m.L_.size + (0 if R_ is None else R_.size + len(R_)) + int(m.beta_.numel()) + len(m.mu_))
    gk = list(g) if isinstance(g, tuple) else float(g)
    r = dict(cfg=cid, M=int(M), n=info["n"], d=info["d"], n_landmarks=int(info["n_landmarks"]), exact=bool(info["exact"]),
             seconds=round(sec, 3), timing=info["timing"], peak_vram_gb=round(vram, 3),
             peak_rss_gb=round(rp.peak / 2 ** 30, 3), oof_kind="plain", g=gk, gamma_fixed=gamma is not None,
             lam=float(mb["lam_test"]), lam_edge=bool(mb["lam_edge"]), g_edge=bool(mb["g_edge"]),
             deff=mb["deff_kernel"], size_mb=round(size / 2 ** 20, 4), n_knots=None if R_ is None else int(len(R_)),
             recon=info.get("recon"), pred_gap_rel=gap,
             finite=bool(np.isfinite(oof).all() and np.isfinite(pred).all()))
    del res
    strip_model(m)
    torch.cuda.empty_cache()
    return dict(oof=oof, pred=pred), r, m


# ================================================================================================ fit driver
def fold_ids(D, ii):
    fid = np.asarray(D["foldid"])[ii]
    if len(np.unique(fid)) < 5:                                  # a small region can miss an inner fold (O2 rule)
        fid = np.arange(len(ii)) % 5
    return fid


# ------------------------------------------------------------------------------------------------ data access
INPUTS = os.path.join(HERE, "logs", "r26", "P1", "inputs")      # split pickles (Modal INPUTS; Lite TRAINING rows only)
SPLITS = ("d0_0", "d0_1", "d0_2")


def sha256_arr(a):
    import hashlib
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def split_sha(ptr, pte, fid, y):
    return dict(ptr=sha256_arr(ptr), pte=sha256_arr(pte), foldid=sha256_arr(fid), y_train=sha256_arr(y[ptr]),
                y_test=sha256_arr(y[pte]))


def get_task(ds):
    """Laptop: r25R3_race.load_task (hash-checked dev splits). Modal (env P1_INPUTS=1): the split pickle; every split
    sha256 is asserted against inputs/split_sha256.json (exit rc 1 on a mismatch, before any fit)."""
    if os.environ.get("P1_INPUTS"):
        T = pickle.load(open(os.path.join(INPUTS, f"{ds}.pkl"), "rb"))
        ref = json.load(open(os.path.join(INPUTS, "split_sha256.json")))[ds]
        for sp, s in T["splits"].items():
            got = split_sha(s["ptr"], s["pte"], s["foldid"], T["y"])
            if got != ref[sp]:
                print(f"FOLD MISMATCH {ds} {sp}: {got} != {ref[sp]}", flush=True)
                sys.exit(1)
        log(ds, "split sha256 MATCH", sorted(T["splits"]))
        return T
    import r25R3_race as R
    T0 = R.load_task(ds)
    sp_ = {}
    for sp in SPLITS:
        s = T0["splits"][sp]
        sp_[sp] = dict(ptr=np.array([T0["pos"][int(r)] for r in s.train]), pte=np.array([T0["pos"][int(r)] for r in s.test]),
                       foldid=np.asarray(s.inner_fold, int))
        assert len(np.intersect1d(s.train, T0["outer"].test)) == 0 and len(np.intersect1d(s.test, T0["outer"].test)) == 0
    return dict(Xtr=T0["Xtr"], y=np.asarray(T0["y"], float), splits=sp_, grouping=T0["grouping"])


def get_split(T, sp, null=False):
    """= r25R3_race.split_data (same rows, fold ids and null permutation, seed 20261130)."""
    s = T["splits"][sp]
    y = T["y"][s["ptr"]].copy()
    if null:
        y = np.random.default_rng(20261130).permutation(y)
    return dict(Xtr=T["Xtr"].iloc[s["ptr"]].reset_index(drop=True), Xte=T["Xtr"].iloc[s["pte"]].reset_index(drop=True),
                y=y, y_test=T["y"][s["pte"]], foldid=np.asarray(s["foldid"], int), tt="regression",
                sha=split_sha(s["ptr"], s["pte"], s["foldid"], T["y"]))


def cmd_export(a):
    """Laptop, CPU: write the split pickles (Lite r0_f0 TRAINING rows only) + split_sha256.json for Modal. Checks that
    get_split equals r25R3_race.split_data on every split (real and null)."""
    import r25R3_race as R
    os.makedirs(INPUTS, exist_ok=True)
    shas = {}
    for ds in a.ds:
        T = get_task(ds)
        T0 = R.load_task(ds)
        for sp in SPLITS:
            for null in (False, True):
                D, D0 = get_split(T, sp, null), R.split_data(T0, sp, null=null)
                assert np.array_equal(D["y"], D0["y"]) and np.array_equal(D["y_test"], D0["y_test"])
                assert np.array_equal(D["foldid"], D0["foldid"]) and D["Xtr"].equals(D0["Xtr"]) and D["Xte"].equals(D0["Xte"])
        pickle.dump(T, open(os.path.join(INPUTS, f"{ds}.pkl"), "wb"))
        shas[ds] = {sp: split_sha(s["ptr"], s["pte"], s["foldid"], T["y"]) for sp, s in T["splits"].items()}
        log(ds, "exported", len(T["y"]), "rows (Lite train only)", {sp: len(s["ptr"]) for sp, s in T["splits"].items()})
    json.dump(shas, open(os.path.join(INPUTS, "split_sha256.json"), "w"), indent=1)


def models_dir(base):
    """Deployable model pickles. Modal: env P1_MODELS (outside runs/logs, so the app does not copy them back)."""
    root = os.environ.get("P1_MODELS")
    return os.path.join(root, os.path.relpath(base, OUT)) if root else os.path.join(base, "models")


def reuse_o2(ds, sp, cid, arm, base, null):
    """Copy an O2 fit only when it is identical (plain OOF: physiochemical G4096 with n > 20 000). Returns True if
    the file now exists."""
    if arm != "G4096" or ds != "physiochemical_protein":
        return False
    src = os.path.join(O2, "fits_null" if null else "fits", ds, sp, f"{cid}_{arm}_p0.npz")
    if not os.path.exists(src):
        return False
    z = np.load(src)
    recs = [json.loads(ln) for p in ("fits_A.jsonl", "fits_B.jsonl", "fits.jsonl")
            if os.path.exists(os.path.join(O2, p)) for ln in open(os.path.join(O2, p))]
    recs = [r for r in recs if r.get("ds") == ds and r.get("split") == sp and r.get("cfg") == cid and r.get("arm") == arm
            and r.get("mode") == ("null" if null else "real") and r.get("status") != "error"]
    if not recs or recs[-1].get("oof_kind") != "plain":
        return False
    r = dict(recs[-1])
    np.savez(os.path.join(base, f"{cid}_{arm}_p0.npz"), idx=z["idx"], oof=z["oof"], test=z["test"],
             test_idx=np.arange(len(z["test"])), g=z["g"])
    r.update(reused_from="O2", part=0, K=1, kind="G", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    append_jsonl(JSONL, r)
    log("reused O2", ds, sp, cid, arm)
    return True


def cmd_fit(a):
    from tqdm import tqdm
    import r25R3_race as R
    try:                                                         # laptop lease (Modal: no lease_guard)
        import lease_guard as lg
        lg.setup_torch()
        guard = lg.ThermalGuard(save_fn=None, checkpoint_minutes=1e9)
    except Exception as exc:  # noqa: BLE001
        log(f"lease_guard skipped: {exc!r}")
        guard = None
    tag = "null" if a.null else "real"
    os.makedirs(OUT, exist_ok=True)
    for ds in a.ds:
        t = time.perf_counter()
        T = get_task(ds)
        log(ds, "train rows", len(T["y"]), f"load {time.perf_counter() - t:.1f}s")
        for sp in a.splits:
            D = get_split(T, sp, null=a.null)
            base = os.path.join(OUT, "fits_null" if a.null else "fits", ds, sp)
            os.makedirs(base, exist_ok=True)
            os.makedirs(models_dir(base), exist_ok=True)
            if not os.path.exists(os.path.join(base, "labels.npz")):
                np.savez(os.path.join(base, "labels.npz"), y=D["y"], y_test=D["y_test"], foldid=D["foldid"])
                json.dump(D["sha"], open(os.path.join(base, "split_sha.json"), "w"))
            n = len(D["y"])
            pth = os.path.join(base, "E1.npz")
            if not os.path.exists(pth):
                src = os.path.join(O2, "fits_null" if a.null else "fits", ds, sp, "E1.npz")
                lab2 = os.path.join(O2, "fits_null" if a.null else "fits", ds, sp, "labels.npz")
                if os.path.exists(src) and np.array_equal(np.load(lab2)["y"], D["y"]):
                    np.savez(pth, **dict(np.load(src)))
                    log(ds, sp, "E1 reused from O2")
                else:
                    arrs, rec = R.fit_dlin(D)
                    np.savez(pth, **arrs)
                    log(ds, sp, "E1", f"{rec['seconds']:.1f}s")
            k4lab = None
            for arm in a.arms:
                kind, M = parse_arm(arm)
                rp = os.path.join(base, f"router_{arm}.pkl")
                if os.path.exists(rp):
                    router, part, rinfo = pickle.load(open(rp, "rb"))
                else:
                    if kind in ("quantile_feature", "R2k4") and k4lab is None:
                        k4lab = build_router("kmeans_own2048", D)[1]
                    router, part, rinfo = build_router(arm, D, k4lab)
                    pickle.dump((router, part, rinfo), open(rp, "wb"))
                gate = router.assign(D["Xte"])
                np.save(os.path.join(base, f"gate_{arm}.npy"), gate)
                log(ds, sp, arm, "regions", rinfo["sizes"], "features", rinfo["features"][:4],
                    f"router {rinfo['router_s']:.2f}s")
                gam = None
                order = list(range(router.K))
                if kind == "Ks":                                  # pilot = largest region, reused from E13@2048 / E14@2048
                    big = int(np.argmax(rinfo["sizes"]))
                    order = [big] + [k for k in order if k != big]
                for cid in a.cfgs:
                    if kind == "Ks":
                        src = os.path.join(base, f"{cid}_kmeans_own{M}_p{order[0]}.npz")
                        if not os.path.exists(src):
                            log("kmeans_shared needs the kmeans_own pilot first:", src)
                            continue
                        gam = json.loads(str(np.load(src)["g"]))
                    for k in tqdm(order, desc=f"{ds}/{sp}/{cid}/{arm}", mininterval=5):
                        path = os.path.join(base, f"{cid}_{arm}_p{k}.npz")
                        if os.path.exists(path):
                            continue
                        if reuse_o2(ds, sp, cid, arm, base, a.null):
                            continue
                        if kind == "Ks" and k == order[0]:        # the pilot fit IS the E13@2048 / E14@2048 region fit
                            z = dict(np.load(os.path.join(base, f"{cid}_kmeans_own{M}_p{k}.npz")))
                            np.savez(path, **z)
                            recs = [json.loads(ln) for f in os.listdir(OUT) if f.startswith("fits") and f.endswith(".jsonl")
                                    for ln in open(os.path.join(OUT, f))]
                            rr = [r for r in recs if r.get("ds") == ds and r.get("split") == sp and r.get("cfg") == cid
                                  and r.get("arm") == f"kmeans_own{M}" and r.get("part") == k and r.get("mode") == tag
                                  and r.get("status") != "error"]
                            r = dict(rr[-1])
                            r.update(arm=arm, kind=kind, reused_from=f"kmeans_own{M}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
                            append_jsonl(JSONL, r)
                            mp = os.path.join(models_dir(base), f"{cid}_kmeans_own{M}_p{k}.pkl")
                            if os.path.exists(mp):
                                import shutil
                                shutil.copyfile(mp, os.path.join(models_dir(base), f"{cid}_{arm}_p{k}.pkl"))
                            continue
                        if guard is not None:
                            guard.step()
                        if os.path.exists(os.path.join(OUT, "STOP")):
                            log("STOP file found: no new fit")
                            return
                        ii = np.flatnonzero(part == k)
                        tt = np.flatnonzero(gate == k)
                        try:
                            arrs, rec, mdl = fit_one(cid, M, D["Xtr"].iloc[ii], D["y"][ii], fold_ids(D, ii),
                                                     D["Xte"].iloc[tt], gamma=gam if kind == "Ks" else None,
                                                     recon=a.recon if (sp == "d0_0" and not a.null) else 0)
                            np.savez(path, idx=ii, oof=arrs["oof"], test=arrs["pred"], test_idx=tt,
                                     g=json.dumps(rec["g"]))
                            if not a.null and sp == "d0_0":       # deployable models: split d0_0 only (disk)
                                pickle.dump(mdl, open(os.path.join(models_dir(base), f"{cid}_{arm}_p{k}.pkl"), "wb"))
                            rec.update(ds=ds, split=sp, arm=arm, part=k, K=router.K, kind=kind, mode=tag,
                                       n_part=len(ii), n_test_part=len(tt), router_s=rinfo["router_s"],
                                       time=time.strftime("%Y-%m-%d %H:%M:%S"))
                            append_jsonl(JSONL, rec)
                            log(ds, sp, cid, arm, f"p{k}", f"n {len(ii)}", f"{rec['seconds']:.1f}s", "vram",
                                rec["peak_vram_gb"], "rss", rec["peak_rss_gb"], "g", rec["g"], "gap", rec["pred_gap_rel"])
                            del mdl
                        except Exception as exc:
                            traceback.print_exc()
                            append_jsonl(JSONL, dict(ds=ds, split=sp, cfg=cid, arm=arm, part=k, mode=tag,
                                                     status="error", error=repr(exc)[:300]))
                            if a.stop_on_error:
                                raise
                            break


# ================================================================================================ routed predictor
class RoutedPredictor:
    """Experimental routed predictor: the router picks ONE region model per row (P0 owns the production Action)."""

    def __init__(self, router, models):
        self.router, self.models = router, models

    def predict(self, X):
        g = self.router.assign(X)
        out = np.empty(len(X))
        for k in np.unique(g):
            ii = np.flatnonzero(g == k)
            out[ii] = self.models[int(k)].decision_function(X.iloc[ii].reset_index(drop=True))[:, 0]
        return out


def load_models(base, cid, arm, K):
    import torch
    ms = []
    for k in range(K):
        p = os.path.join(models_dir(base), f"{cid}_{arm}_p{k}.pkl")
        if not os.path.exists(p):
            return None
        m = pickle.load(open(p, "rb"))
        if hasattr(m, "beta_") and hasattr(m.beta_, "to"):
            m.beta_ = m.beta_.to(torch.device("cuda"))
        ms.append(m)
    return ms


def latency(pred, X):
    import torch
    pred.predict(X.iloc[[0]])
    ts = []
    for i in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        pred.predict(X.iloc[[i]])
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    xb = X.iloc[:1024]
    tb = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        pred.predict(xb)
        torch.cuda.synchronize()
        tb.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.median(tb))


def model_bytes(m):
    R_ = getattr(m, "R_", None)
    return 8 * (m.L_.size + (0 if R_ is None else R_.size + len(R_)) + int(m.beta_.numel()) + len(m.mu_))


def curve_demo(ds, D, base, router, cid, arm, n_rows=2, n_feat=2, grid=200, budget_s=150.0):
    """Exact conditional piecewise response along 1-2 numeric features (others fixed) for n_rows dev-test rows.
    Composed: closed-form routing intervals + the exact component sum (nys_decomp) of each interval's local model.
    Direct: the routed predictor. Returns records."""
    models = load_models(base, cid, arm, router.K)
    if models is None:
        return []
    from halmodel.nys_decomp import NysDecomposition
    from halmodel.nys_decomp_smooth import SmoothNysDecomposition
    decs = []
    for k, m in enumerate(models):
        z = np.load(os.path.join(base, f"{cid}_{arm}_p{k}.npz"))
        Xfit = D["Xtr"].iloc[z["idx"]].reset_index(drop=True)
        Dec = NysDecomposition if getattr(m, "family", "s0") == "s0" else SmoothNysDecomposition
        decs.append(Dec(m, Xfit))
    pred = RoutedPredictor(router, models)
    Etr = router.encode(D["Xtr"])
    # features: numeric columns with the largest spread of the centres (the most routing-relevant)
    numj = [router.names.index(c) for c in router.num if D["Xtr"][c].dtype == np.float64]
    if router.kind == "kmeans":
        spread = {j: float(np.ptp(router.C[:, list(router.cols).index(j)])) for j in numj if j in set(router.cols.tolist())}
        feats = sorted(spread, key=lambda j: -spread[j])[:n_feat]
    else:
        feats = numj[:n_feat]
    rows = np.random.default_rng(0).choice(len(D["Xte"]), n_rows, replace=False)
    out = []
    t_all = time.perf_counter()
    for r in rows:
        if time.perf_counter() - t_all > budget_s:             # time box (s0 decomposition is slow at large d)
            log(ds, cid, arm, f"curve time box {budget_s:.0f} s reached: {len(out)} curves")
            break
        x0 = D["Xte"].iloc[[int(r)]].reset_index(drop=True)
        e0 = router.encode(x0)[0]
        for j in feats:
            if out and time.perf_counter() - t_all > budget_s:
                break
            col = router.names[j]
            lo, hi = float(Etr[:, j].min()), float(Etr[:, j].max())
            ivs = router.intervals(e0, j, lo, hi)
            ts = np.linspace(lo, hi, grid)
            Xg = pd.concat([x0] * grid, ignore_index=True)
            Xg[col] = ts.astype(Xg[col].dtype) if pd.api.types.is_integer_dtype(Xg[col]) else ts
            tg = Xg[col].to_numpy(np.float64)
            reg = np.full(grid, -1)
            for (a, b, k) in ivs:
                reg[(tg >= a) & (tg <= b)] = k                  # boundary points: last interval wins (measure 0)
            comp = np.empty(grid)
            t0 = time.perf_counter()
            for k in np.unique(reg):
                ii = np.flatnonzero(reg == k)
                U = decs[k].inputs(Xg.iloc[ii])
                o, _, _ = decs[k].decompose_u(U)
                comp[ii] = o.sum(1)[:, 0]
            t_comp = time.perf_counter() - t0
            direct = pred.predict(Xg)
            gate_direct = router.assign(Xg)
            gap = float(np.abs(comp - direct).max())
            out.append(dict(ds=ds, cfg=cid, arm=arm, row=int(r), feature=col, n_intervals=len(ivs),
                            intervals=[(round(a, 6), round(b, 6), int(k)) for a, b, k in ivs],
                            gate_mismatch=int((gate_direct != reg).sum()), max_abs_gap=gap,
                            max_rel_gap=gap / max(float(np.abs(direct).max()), 1e-12), grid=grid,
                            compose_s=round(t_comp, 3), y_range=[float(direct.min()), float(direct.max())]))
            log(ds, cid, arm, "curve row", r, col, "intervals", len(ivs), "gap", f"{gap:.2e}",
                "mismatch", out[-1]["gate_mismatch"])
    return out


def complexity(router, D, max_rows=2000):
    """Intervals hit per conditional curve (all numeric features, dev-test rows), inside the dev-train range."""
    Etr = router.encode(D["Xtr"])
    Ete = router.encode(D["Xte"])[:max_rows]
    numj = [router.names.index(c) for c in router.num]
    cnt = []
    for j in numj:
        lo, hi = float(Etr[:, j].min()), float(Etr[:, j].max())
        for e0 in Ete:
            cnt.append(len(router.intervals(e0, j, lo, hi)))
    c = np.asarray(cnt)
    return dict(n_curves=len(c), mean_intervals=float(c.mean()), share_cross=float((c > 1).mean()),
                dist={int(v): int((c == v).sum()) for v in np.unique(c)})


def cmd_post(a):
    import torch
    import r25R3_race as R
    from sklearn.metrics import adjusted_rand_score
    try:
        import lease_guard as lg
        lg.setup_torch()
    except Exception as exc:  # noqa: BLE001
        log(f"lease_guard skipped: {exc!r}")
    res = []
    for ds in a.ds:
        T = get_task(ds)
        for arm in a.arms:
            routers = {}
            for sp in a.splits:
                base = os.path.join(OUT, "fits", ds, sp)
                rp = os.path.join(base, f"router_{arm}.pkl")
                if not os.path.exists(rp):
                    continue
                router, part, rinfo = pickle.load(open(rp, "rb"))
                routers[sp] = router
                D = get_split(T, sp)
                for cid in a.cfgs:
                    ms = load_models(base, cid, arm, router.K)
                    if ms is None:
                        continue
                    pred = RoutedPredictor(router, ms)
                    # rebuild: routed predictor vs the gate-assembled fit outputs on all dev-test rows
                    tst = np.full(len(D["y_test"]), np.nan)
                    for k in range(router.K):
                        z = np.load(os.path.join(base, f"{cid}_{arm}_p{k}.npz"))
                        tst[z["test_idx"]] = z["test"]
                    pr = pred.predict(D["Xte"])
                    gap = float(np.nanmax(np.abs(pr - tst)) / max(np.nanmax(np.abs(tst)), 1e-12))
                    l1, lb = latency(pred, D["Xte"])
                    size = (sum(model_bytes(m) for m in ms) + router.size_bytes()) / 2 ** 20
                    r = dict(kind="post", ds=ds, split=sp, cfg=cid, arm=arm, K=router.K, rebuild_rel=gap,
                             lat_single_ms=l1, lat_batch1024_ms=lb, size_mb=size, router=router.kind,
                             routing_features=len(router.features_used()), sizes=rinfo["sizes"],
                             features=rinfo["features"] if len(rinfo["features"]) <= 4 else f"all {len(rinfo['features'])}",
                             rules=router.rules() if router.kind in ("quantile", "tree") else None,
                             distill=rinfo.get("distill_importance"))
                    res.append(r)
                    log(ds, sp, cid, arm, f"rebuild {gap:.1e}", f"lat {l1:.1f}/{lb:.1f} ms", f"size {size:.2f} MB")
                    del ms, pred
                    torch.cuda.empty_cache()
                if sp == "d0_0" and arm.startswith("kmeans_own") and a.curves:
                    for cid in a.cfgs:
                        for c in curve_demo(ds, D, base, router, cid, arm):
                            res.append(dict(kind="curve", **c))
                    cx = complexity(router, D)
                    res.append(dict(kind="complexity", ds=ds, arm=arm, **cx))
                    log(ds, arm, "complexity", cx)
                    ex = dict(kind="router_export", ds=ds, arm=arm, split=sp, K=router.K, names=router.names,
                              mu=router.mu.tolist(), sd=router.sd.tolist(), centres=router.C.tolist(),
                              halfspaces=[dict(a=a_, b=b_, w=(2 * (router.C[b_] - router.C[a_])).tolist(),
                                               rhs=float((router.C[b_] ** 2).sum() - (router.C[a_] ** 2).sum()))
                                          for a_ in range(router.K) for b_ in range(router.K) if b_ != a_])
                    json.dump(jl(ex), open(os.path.join(OUT, f"router_{ds}_{arm}_d0_0.json"), "w"), indent=0)
            # routing stability: every split router applied to ALL Lite-train X rows (label-free evaluation)
            if len(routers) >= 2:
                labs = {sp: r_.assign(T["Xtr"]) for sp, r_ in routers.items()}
                sps = sorted(labs)
                aris = [adjusted_rand_score(labs[s1], labs[s2]) for i, s1 in enumerate(sps) for s2 in sps[i + 1:]]
                thr = {sp: r_.rules() for sp, r_ in routers.items() if r_.kind in ("quantile", "tree")}
                res.append(dict(kind="stability", ds=ds, arm=arm, ari=aris, ari_mean=float(np.mean(aris)),
                                features={sp: r_.features_used() if len(r_.features_used()) <= 4 else "all"
                                          for sp, r_ in routers.items()}, thresholds=thr))
                log(ds, arm, "ARI", np.round(aris, 3))
    with open(os.path.join(OUT, a.out), "a") as fh:
        for r in res:
            fh.write(json.dumps(jl(r)) + "\n")


# ================================================================================================ analysis
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def md(df, fmt=".4g"):
    f = lambda v: format(v, fmt) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    L = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    L += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join(L)


def records(mode):
    R = {}
    for p in sorted(os.listdir(OUT)):
        if p.startswith("fits") and p.endswith(".jsonl"):
            for ln in open(os.path.join(OUT, p)):
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if r.get("status") == "error" or r.get("mode") != mode:
                    continue
                R[(r["ds"], r["split"], r["cfg"], r["arm"], r["part"])] = r
    return R


def assemble(base, cfg, arm, n, nt):
    """Arm OOF on dev-train rows and arm prediction on dev-test rows (routed: one region per row)."""
    rp = os.path.join(base, f"router_{arm}.pkl")
    if not os.path.exists(rp):
        return None, 0
    K = pickle.load(open(rp, "rb"))[0].K
    oof, test = np.full(n, np.nan), np.full(nt, np.nan)
    for k in range(K):
        p = os.path.join(base, f"{cfg}_{arm}_p{k}.npz")
        if not os.path.exists(p):
            return None, K
        z = np.load(p)
        oof[z["idx"]] = z["oof"]
        test[z["test_idx"]] = z["test"]
    if np.isnan(oof).any() or np.isnan(test).any():
        return None, K
    return (oof, test), K


def stack(cols, y, colst, yt):
    from scipy.optimize import nnls
    w, _ = nnls(np.column_stack(cols), y)
    return rmse(yt, np.column_stack(colst) @ w), w


def run(fits, mode):
    R = records(mode)
    rows, srows = [], []
    root = os.path.join(OUT, fits)
    if not os.path.isdir(root):
        return pd.DataFrame(), pd.DataFrame()
    for ds in sorted(os.listdir(root)):
        for sp in sorted(os.listdir(os.path.join(root, ds))):
            base = os.path.join(root, ds, sp)
            if not os.path.exists(os.path.join(base, "labels.npz")):
                continue
            lab = np.load(os.path.join(base, "labels.npz"))
            y, yt = lab["y"], lab["y_test"]
            zb = np.load(os.path.join(base, "E1.npz"))
            arms = sorted({f[len("router_"):-4] for f in os.listdir(base) if f.startswith("router_")})
            got = {}
            for cfg in ("E4", "E7"):
                for arm in arms:
                    a, K = assemble(base, cfg, arm, len(y), len(yt))
                    if a is None:
                        continue
                    got[(cfg, arm)] = a
                    recs = [R.get((ds, sp, cfg, arm, k)) for k in range(K)]
                    ok = all(r is not None for r in recs)
                    rc = [((r or {}).get("recon") or {}).get("r1", {}) for r in recs]
                    rows.append(dict(task=ds, split=sp, cfg=cfg, arm=arm, kind=parse_arm(arm)[0], K=K,
                                     agg_landmarks=sum(r["n_landmarks"] for r in recs) if ok else np.nan,
                                     oof_rmse=rmse(y, a[0]), test_rmse=rmse(yt, a[1]),
                                     wall_s=(sum(r["seconds"] - (r["timing"] or {}).get("recon", 0.0) for r in recs)
                                             + float(recs[0].get("router_s", 0.0))) if ok else np.nan,
                                     peak_vram_gb=max(r["peak_vram_gb"] for r in recs) if ok else np.nan,
                                     peak_rss_gb=max(r["peak_rss_gb"] for r in recs) if ok else np.nan,
                                     size_mb=sum(r["size_mb"] for r in recs) if ok else np.nan,
                                     recon_err_rel=max([c.get("recon_err_rel", np.nan) for c in rc] + [np.nan]),
                                     pred_gap_rel=max((r.get("pred_gap_rel") or 0.0) for r in recs) if ok else np.nan,
                                     gammas=";".join(str(r["g"]) for r in recs) if ok else "",
                                     n_parts=";".join(str(r["n_part"]) for r in recs) if ok else ""))
            if ("E4", REF) not in got or ("E7", REF) not in got:
                continue
            bo = [zb["oof"], got[("E4", REF)][0], got[("E7", REF)][0]]
            bt = [zb["test"], got[("E4", REF)][1], got[("E7", REF)][1]]
            r_base, _ = stack(bo, y, bt, yt)
            r_ctrl, _ = stack(bo + bo[1:], y, bt + bt[1:], yt)
            for arm in arms:
                if arm == REF or ("E4", arm) not in got or ("E7", arm) not in got:
                    continue
                co = [got[("E4", arm)][0], got[("E7", arm)][0]]
                ct = [got[("E4", arm)][1], got[("E7", arm)][1]]
                r_rep, _ = stack([zb["oof"]] + co, y, [zb["test"]] + ct, yt)
                r_add, w = stack(bo + co, y, bt + ct, yt)
                srows.append(dict(task=ds, split=sp, arm=arm, base_rmse=r_base, replace_rmse=r_rep, add_rmse=r_add,
                                  replace_rel=r_rep / r_base - 1, add_rel=r_add / r_base - 1,
                                  control_rel=r_ctrl / r_base - 1, w_arm=float(w[3:].sum()), w_ref=float(w[1:3].sum())))
    return pd.DataFrame(rows), pd.DataFrame(srows)


def matched(d):
    out = []
    for (ds, sp, cfg), g in d.groupby(["task", "split", "cfg"]):
        gl = g[g.kind == "G"].sort_values("wall_s")
        for idx, r in g.iterrows():
            if len(gl) < 2 or not np.isfinite(r.wall_s):
                out.append((idx, np.nan))
                continue
            out.append((idx, float(np.interp(np.log(r.wall_s), np.log(gl.wall_s.values), gl.test_rmse.values))))
    d = d.copy()
    s = dict(out)
    d["global_at_same_wall"] = [s.get(i, np.nan) for i in d.index]
    d["rel_vs_global_same_wall"] = d.test_rmse / d.global_at_same_wall - 1
    return d


def stability_and_post():
    """Routing stability (every split router applied to ALL Lite-train X rows; label-free evaluation of the router
    function; pairwise adjusted Rand index) + the post records (latency, rebuild, curves, complexity)."""
    from sklearn.metrics import adjusted_rand_score
    m_ = sys.modules["__main__"]
    if not hasattr(m_, "Router"):                                # routers pickled by an older __main__ run
        m_.Router = Router
    L, rows = [], []
    root = os.path.join(OUT, "fits")
    for ds in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        arms = {}
        for sp in SPLITS:
            b = os.path.join(root, ds, sp)
            for f in os.listdir(b) if os.path.isdir(b) else []:
                if f.startswith("router_") and not f.startswith("router_G"):
                    arms.setdefault(f[len("router_"):-4], {})[sp] = pickle.load(open(os.path.join(b, f), "rb"))
        arms = {k: v for k, v in arms.items() if len(v) >= 2}
        if not arms:
            continue
        X = get_task(ds)["Xtr"]
        for arm, rs in sorted(arms.items()):
            labs = {sp: r[0].assign(X) for sp, r in rs.items()}
            sps = sorted(labs)
            ari = [adjusted_rand_score(labs[a_], labs[b_]) for i, a_ in enumerate(sps) for b_ in sps[i + 1:]]
            feats = {sp: (r[0].features_used() if len(r[0].features_used()) <= 4 else f"all {len(r[0].features_used())}")
                     for sp, r in rs.items()}
            rules = {sp: r[0].rules() for sp, r in rs.items() if r[0].kind in ("quantile", "tree")}
            rows.append(dict(task=ds, arm=arm, K=";".join(str(r[0].K) for r in rs.values()), ari_mean=float(np.mean(ari)),
                             ari_min=float(np.min(ari)), features=json.dumps(feats), rules=json.dumps(rules)[:400]))
    if rows:
        st = pd.DataFrame(rows)
        st.to_csv(os.path.join(OUT, "stability.csv"), index=False)
        L += ["\n## Routing stability (routers of the 3 splits applied to all Lite-train X rows; pairwise ARI)",
              md(st[["task", "arm", "K", "ari_mean", "ari_min", "features"]])]
    pps = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT)) if f.startswith("post") and f.endswith(".jsonl")]
    if pps:
        P = [json.loads(x) for pp in pps for x in open(pp)]
        po = pd.DataFrame([r for r in P if r["kind"] == "post"])
        if len(po):
            L += ["\n## Routed predictor (split d0_0): latency, size, rebuild",
                  md(po[["ds", "cfg", "arm", "K", "rebuild_rel", "lat_single_ms", "lat_batch1024_ms", "size_mb",
                         "routing_features"]])]
        cu = pd.DataFrame([r for r in P if r["kind"] == "curve"])
        if len(cu):
            L += ["\n## Exact conditional piecewise response (K4 routed, split d0_0)",
                  md(cu[["ds", "cfg", "arm", "row", "feature", "n_intervals", "gate_mismatch", "max_abs_gap", "max_rel_gap"]],
                     ".3g")]
        cx = pd.DataFrame([dict(ds=r["ds"], arm=r["arm"], n_curves=r["n_curves"], mean_intervals=r["mean_intervals"],
                                share_cross=r["share_cross"], dist=json.dumps(r["dist"])) for r in P if r["kind"] == "complexity"])
        if len(cx):
            L += ["\n## Conditional-curve complexity (all numeric features x dev-test rows, dev-train range)", md(cx)]
    return L


def cmd_analyze(a):
    d, s = run("fits", "real")
    dn, sn = run("fits_null", "null")
    L = []
    if len(d):
        d = matched(d)
        ref = d[d.arm == REF].set_index(["task", "split", "cfg"])
        d["rel_test_vs_G4096"] = [r.test_rmse / ref.test_rmse.get((r.task, r.split, r.cfg), np.nan) - 1 for r in d.itertuples()]
        d["rel_oof_vs_G4096"] = [r.oof_rmse / ref.oof_rmse.get((r.task, r.split, r.cfg), np.nan) - 1 for r in d.itertuples()]
        d["speedup_vs_G4096"] = [ref.wall_s.get((r.task, r.split, r.cfg), np.nan) / r.wall_s for r in d.itertuples()]
        d.to_csv(os.path.join(OUT, "arms.csv"), index=False)
        agg = d.groupby(["task", "cfg", "arm"]).agg(
            splits=("split", "nunique"), K=("K", "max"), wall_s=("wall_s", "mean"), speedup=("speedup_vs_G4096", "mean"),
            vram=("peak_vram_gb", "max"), rss=("peak_rss_gb", "max"), size_mb=("size_mb", "mean"),
            test=("test_rmse", "mean"), d_oof=("rel_oof_vs_G4096", "mean"), d_test=("rel_test_vs_G4096", "mean"),
            wins=("rel_test_vs_G4096", lambda v: f"{int((v < 0).sum())}/{len(v)}"),
            same_wall=("rel_vs_global_same_wall", "mean"), recon=("recon_err_rel", "max"),
            gap=("pred_gap_rel", "max")).reset_index()
        L += ["## Members (mean over dev splits; d_* vs G4096 on the same split; same_wall vs the global ladder)", md(agg)]
    if len(s):
        s.to_csv(os.path.join(OUT, "stacks.csv"), index=False)
        g = s.groupby(["task", "arm"]).agg(
            splits=("split", "nunique"), base=("base_rmse", "mean"), replace=("replace_rel", "mean"),
            replace_wins=("replace_rel", lambda v: f"{int((v < 0).sum())}/{len(v)}"), add=("add_rel", "mean"),
            add_wins=("add_rel", lambda v: f"{int((v < 0).sum())}/{len(v)}"),
            control=("control_rel", lambda v: float(np.abs(v).max())), w_arm=("w_arm", "mean")).reset_index()
        L += ["\n## Stacks (replace = arm instead of G4096; add = arm added to the G4096 stack)", md(g)]
    if len(dn):
        dn.to_csv(os.path.join(OUT, "arms_null.csv"), index=False)
        L += ["\n## Null members (permuted dev-train labels)",
              md(dn.groupby(["task", "cfg", "arm"]).agg(splits=("split", "nunique"), test=("test_rmse", "mean"),
                                                       oof=("oof_rmse", "mean")).reset_index())]
    if len(sn):
        sn.to_csv(os.path.join(OUT, "stacks_null.csv"), index=False)
        L += ["\n## Null stacks (per split)", md(sn[["task", "split", "arm", "replace_rel", "add_rel", "w_arm"]])]
    L += stability_and_post()
    txt = "\n".join(L)
    open(os.path.join(OUT, "summary.md"), "w").write(txt)
    print(txt)


def main():
    global Router
    if __name__ == "__main__":                                   # pickles must name r26P1_local.Router, not __main__
        import r26P1_local as _m
        Router = _m.Router
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--ds", nargs="+", required=True)
    f.add_argument("--splits", nargs="+", default=["d0_0", "d0_1", "d0_2"])
    f.add_argument("--cfgs", nargs="+", default=["E7", "E4"])
    f.add_argument("--arms", nargs="+", default=["G4096", "kmeans_own2048"])
    f.add_argument("--recon", type=int, default=8)
    f.add_argument("--null", action="store_true")
    f.add_argument("--stop-on-error", action="store_true")
    p = sub.add_parser("post")
    p.add_argument("--ds", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=["d0_0", "d0_1", "d0_2"])
    p.add_argument("--cfgs", nargs="+", default=["E7", "E4"])
    p.add_argument("--arms", nargs="+", default=["G4096", "kmeans_own2048"])
    p.add_argument("--curves", action="store_true")
    p.add_argument("--out", default="post.jsonl")
    sub.add_parser("analyze")
    e = sub.add_parser("export")
    e.add_argument("--ds", nargs="+", required=True)
    a = ap.parse_args()
    t = time.perf_counter()
    {"fit": cmd_fit, "post": cmd_post, "analyze": cmd_analyze, "export": cmd_export}[a.cmd](a)
    log("done", a.cmd, f"{time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
