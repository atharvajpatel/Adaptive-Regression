r"""HAR35 engine side: the TabArena fit of HAR (runner v32 + rule member) in child processes. Regression only.

This file runs in the HAR interpreter (the env with the HAR engine, torch CUDA and catboost). The TabArena wrapper
(systems/har35/system.py) starts it as a child process and reads its results. No existing project file is edited:
the production code is imported and called.

Process tree of one fit:
  TabArena process (system.py)  -> waits with a hard timeout; kills the tree on overrun.
    engine.py fit <work>        -> driver: prepare data, start the two children, wait, finalize the stack.
      engine.py har <work>      -> runner v32 (r32D_runner.cmd_run, arm ref, regime fast | standard), h_probe 1.0.
        action children         -> one spawn child per HAR member (r32D / anytime26 ChildExecutor).
      engine.py rules <work>    -> rule member E12 only (r35_rules7.run_call; only when cfg rules is on).

Rules of the fit (TabArena system contract):
  - The budget clock starts at the _fit_system entry (cfg t_entry). anytime26.process_start_epoch is replaced in
    the har child, so the runner clock counts from t_entry and not from the child start.
  - No dataset name, task id or fold reaches the fit. The runner sees the fixed label ANON_TASK / ANON_SPLIT.
    The kcache hook runs with R35_KC_RULE=all (rule: M <= 4096), which reads no task name.
  - Internal folds: 5-fold KFold (harfinal.members.make_folds) seeded with the split seed. No validation split.
  - h_probe is pinned to 1.0 (the probe is measured and recorded as h_probe_measured), as runs/r35_har32.py.
  - Predictions are inductive: each test row goes through fitted row-wise maps only (HAR35Predictor).

Usage (the wrapper calls these; manual use for debugging only):
  python engine.py fit <work_dir>
  python engine.py predict <work_dir> <X.parquet> <out.npy>
  python engine.py audit_predict <work_dir> <X.parquet> <out.json>   (predict + list of fit-only modules loaded)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)                                  # integration/tabarena_har35
DEFAULT_HAR_ROOT = os.path.dirname(os.path.dirname(PKG_ROOT))     # project root (bnb_hal/tabarena)
ANON_TASK = "fit"            # the only task label the runner sees (no dataset name reaches the fit)
ANON_SPLIT = "s0"
INDUCTIVE_ROWS = 32          # dummy "test" rows for the runner = the first training rows (columns are not used)
UNSEEN = "__unseen__"        # level for a categorical value that the training rows do not have
FINALIZE_RESERVE_S = 15.0    # driver time kept for the stack after the children end
EXIT_GRACE_S = 10.0          # extra wait for a child after its own deadline, before the kill


def log(*a):
    print(time.strftime("%H:%M:%S"), "[har35]", *a, flush=True)


def setup_paths(har_root):
    for p in (har_root, os.path.join(har_root, "runs"), os.path.join(har_root, "integration", "tabarena_har_final")):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_cfg(work):
    with open(os.path.join(work, "fit_config.json")) as f:
        return json.load(f)


def atomic_json(path, obj):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jdef)
    os.replace(tmp, path)


def _jdef(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def kill_tree(pid):
    """Kill a process and all its children. Returns the killed pids."""
    import psutil
    try:
        p = psutil.Process(pid)
        procs = [p] + p.children(recursive=True)
    except psutil.Error:
        return []
    for q in reversed(procs):
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=20)
    return [q.pid for q in procs]


def thread_env(env, n):
    n = str(int(n))
    for k in ("LEASE_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
              "TORCH_NUM_THREADS"):
        env[k] = n
    return env


# ================================================================================================= data
def schema_of(X):
    """Column order and kinds of the cleaned training frame. Categories are stored for the predict map."""
    cols = []
    for c in X.columns:
        dt = X[c].dtype
        if str(dt) == "category":
            cols.append(dict(name=c, kind="cat", categories=[str(v) for v in X[c].cat.categories]))
        else:
            cols.append(dict(name=c, kind="other", dtype=str(dt)))
    return dict(columns=cols)


def clean_frame(X, schema=None):
    """harfinal.clean.clean_columns (the production data path). With a schema (predict): the training column order,
    and each categorical column mapped to the training categories; an unseen value becomes UNSEEN. This map is
    row-wise, so a row's encoding does not depend on the other rows (inductive)."""
    import pandas as pd
    from harfinal.clean import clean_columns
    X = X.copy()
    X.columns = [str(c) for c in X.columns]
    if schema is not None:
        names = [c["name"] for c in schema["columns"]]
        missing = [c for c in names if c not in X.columns]
        if missing:
            raise ValueError(f"HAR35 predict: columns missing from X: {missing[:10]}")
        X = X[names]
    X = clean_columns(X)
    if schema is not None:
        for c in schema["columns"]:
            if c["kind"] != "cat":
                continue
            cats = list(c["categories"])
            v = X[c["name"]].astype(object).map(str)
            v = v.where(v.isin(cats), UNSEEN)
            X[c["name"]] = pd.Categorical(v, categories=cats + ([UNSEEN] if UNSEEN not in cats else []))
    return X


def cmd_prepare(work, cfg):
    """Read the raw frame, clean it, make the 5 internal folds, write data.pkl (runner data dict) and schema.json."""
    import pandas as pd
    from harfinal.members import make_folds
    X = pd.read_parquet(os.path.join(work, "X.parquet"))
    y = np.load(os.path.join(work, "y.npy")).astype(float)
    if not np.isfinite(y).all():
        raise ValueError("HAR35: the regression target has non-finite values")
    Xc = clean_frame(X)
    fid = make_folds(y, "regression", K=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    k = min(INDUCTIVE_ROWS, len(Xc))
    data = dict(task=ANON_TASK, X=Xc, y=y, Xt=Xc.iloc[:k].reset_index(drop=True), foldid=np.asarray(fid),
                info=dict(source="tabarena_har35", n_test=k, note="Xt = first training rows (dummy; not used)"),
                cat_cols=[c for c in Xc.columns if str(Xc[c].dtype) in ("category", "object", "bool")])
    with open(os.path.join(work, "data.pkl"), "wb") as f:
        pickle.dump(data, f, protocol=4)
    atomic_json(os.path.join(work, "schema.json"), schema_of(Xc))
    return data


# ================================================================================================= har child
def cmd_har(work):
    """Runner v32, as runs/r35_har32.py (h_probe 1.0), with the clock at t_entry and the budget hard_s."""
    cfg = load_cfg(work)
    har_out = os.path.join(work, "har")
    os.makedirs(os.path.join(har_out, "inputs"), exist_ok=True)
    os.environ["R32D_OUT"] = har_out
    os.environ["R32D_INPUTS"] = os.path.join(har_out, "inputs")
    if cfg["gpu"] and cfg["kcache"]:
        os.environ["R28_SOLVE_HOOK"] = "r35_cact:hook"
        os.environ["R35_KC_RULE"] = "all"          # task-free rule (M <= 4096); never the task whitelist
        os.environ["R35_TASK"] = ""
        os.environ["R35_CACT_LOG"] = os.path.join(har_out, "r35_cact.jsonl")
    else:
        os.environ.pop("R28_SOLVE_HOOK", None)
    setup_paths(cfg["har_root"])
    from halmodel import anytime26 as A
    t_entry = float(cfg["t_entry"])
    A.process_start_epoch = lambda: t_entry       # WallClock() reads this: budget clock = _fit_system entry
    import r32D_runner as D
    assert D.OUT == har_out and D.INPUTS == os.path.join(har_out, "inputs"), "R32D paths not redirected"
    with open(os.path.join(work, "data.pkl"), "rb") as f:
        data = pickle.load(f)
    k = f"{ANON_TASK}_{ANON_SPLIT}"
    with open(os.path.join(D.INPUTS, k + ".pkl"), "wb") as f:
        pickle.dump(data, f, protocol=4)
    atomic_json(os.path.join(D.INPUTS, "meta.json"),
                {k: dict(n=len(data["y"]), n_test=len(data["Xt"]), y=D.sha_arr(data["y"]),
                         foldid=D.sha_arr(data["foldid"]))})
    orig_probe = D.host_probe
    probe_rec = {}

    def host_probe_no_h():
        p = dict(orig_probe())
        probe_rec.update(p)
        p["h_probe_measured"] = p.get("h_probe")
        p["h_probe"] = 1.0
        p["h_probe_removed"] = "R35 Amendment 3 (SPEC_DRAFT O-R1: remove h_probe, keep h_dlin)"
        return p
    D.host_probe = host_probe_no_h
    ns = argparse.Namespace(task=ANON_TASK, split=ANON_SPLIT, arm="ref", regime=cfg["regime"], null=False, tag="",
                            hard_s=float(cfg["har_hard_s"]))
    log("har start", "regime", cfg["regime"], "hard_s", ns.hard_s, "clock now", round(time.time() - t_entry, 2),
        "threads", os.environ.get("LEASE_THREADS"), "gpu", cfg["gpu"], "kcache hook", os.environ.get("R28_SOLVE_HOOK"))
    D.cmd_run(ns)
    atomic_json(os.path.join(work, "har_probe.json"), dict(probe=probe_rec, h_probe_used=1.0))
    log("har done", "clock", round(time.time() - t_entry, 2))


# ================================================================================================= rules child
RULE_IMPLS = ("r35_rules7", "r35_rules")   # r35_rules7 = the R35 Amendment 7 build (exact fit reuse); default
EXPORT_TOL_SD = 1e-9                        # exact-export gate (R35 PREREG): |b0 + sum F_S - prediction| / sd(y)


def cmd_rules(work):
    """Rule member E12 (ridge on CatBoost leaf rules) on the 5 internal folds + the full call. E12 only: no E15.

    Default build = runs/r35_rules7.py `run_call` (the R35 Amendment 7 build; exact fit reuse of the trees and the
    ridge path between calls that fit the same rows). cfg rule_impl = "r35_rules" selects the older build.
    CatBoost is the rule proposer at fit time only: the leaf boxes are parsed, and the predictor never imports or
    calls CatBoost. Input map = the production E7 map (r35_common.InputMap), fitted on the training X only.

    Exact-export gate: the full-call model is evaluated as b0 + sum_S F_S on ALL training rows and compared with
    the solver's prediction. Error above EXPORT_TOL_SD x sd(y) -> no rules.pkl (the stack falls back to the
    runner stack) and rules_failed.json gives the reason."""
    cfg = load_cfg(work)
    setup_paths(cfg["har_root"])
    t0 = time.time()
    impl = cfg.get("rule_impl", "r35_rules7")
    if impl not in RULE_IMPLS:
        raise ValueError(f"HAR35 rule_impl {impl!r} not in {RULE_IMPLS}")
    import importlib

    import r35_common as RC
    import r34b_solvers as V
    RR = importlib.import_module(impl)             # reads LEASE_THREADS / R35_RULE_GPU at import
    if hasattr(RR, "_CACHE"):
        RR._CACHE.clear()                          # r35_rules7 fit reuse: empty at the start of each fit
    try:
        import numba
        numba.set_num_threads(min(RR.THREADS, numba.config.NUMBA_NUM_THREADS))
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(work, "data.pkl"), "rb") as f:
        data = pickle.load(f)
    im = RC.InputMap().fit(data["X"])
    U = im._U
    del im._U
    y, fid = np.asarray(data["y"], float), np.asarray(data["foldid"])
    arms = ("E12",)                                  # E12 only (frozen candidate); E15 is not part of the hook
    vcfg = dict(arms=arms, perm=False, rand=False, name="main")   # "name" = the r35_rules7 fit-cache key
    Ud = dict(X=U, fid=fid)
    n = len(y)
    sd = float(np.std(y)) or 1.0
    oof_E12 = np.full(n, np.nan)
    calls = {}
    full_mods, full_pred = None, None
    for c in [int(v) for v in np.unique(fid)] + ["full"]:
        tc = time.time()
        tim = {k: 0.0 for k in ("cb_inner", "E12_inner", "E12_inner_design", "E15_inner", "E15_inner_design", "cb_final",
                                "E12_final", "E12_final_design", "E15_final", "E15_final_design", "export")}
        if c == "full":
            tr, Xtg = np.arange(n), U              # all training rows: the export gate checks every row
        else:
            tr, Xtg = np.flatnonzero(fid != c), U[fid == c]
        preds, inner, mods, meta = RR.run_call(Ud, y, tr, Xtg, vcfg, tim)
        if c != "full":
            oof_E12[fid == c] = preds["E12"]
        else:
            full_mods, full_pred = mods, np.asarray(preds["E12"], float)
        calls[str(c)] = dict(sec=round(time.time() - tc, 2), sel=meta["sel"], T=meta["T"],
                             export_err_sd=meta["export_err_sd"], tim={k: round(v, 2) for k, v in tim.items() if v},
                             kkt_rel_max=max(meta["tele_final"]["E12"]["kkt_rel"]),
                             fit_cache_hits=len((meta.get("fit_cache") or {}).get("hits", [])))
        log("rules call", c, f"{time.time() - tc:.1f}s", "E12 index", meta["sel"]["E12"]["i"],
            "cache hits", calls[str(c)]["fit_cache_hits"])
    assert np.isfinite(oof_E12).all(), "E12 OOF hole"
    # exact export of the full-call model on all training rows (interval tests only; no CatBoost)
    sm = V.SubsetModel(*full_mods["E12"])
    exp_full = float(np.max(np.abs(sm.b0 + sm.components(U).sum(1) - full_pred)) / sd)
    exp_calls = max(float(v["export_err_sd"]["E12"]) for v in calls.values())
    export = dict(full_all_rows_err_sd=exp_full, calls_max_err_sd=exp_calls, tol_sd=EXPORT_TOL_SD,
                  ok=bool(max(exp_full, exp_calls) <= EXPORT_TOL_SD), n_active=len(sm.rules),
                  n_subsets=len(sm.subsets))
    log("rules export", json.dumps(export))
    if not export["ok"]:
        atomic_json(os.path.join(work, "rules_failed.json"), dict(reason="export gate", export=export))
        log("rules: export gate FAILED; no rule column")
        return
    res = dict(im=im, feats=list(im.names), oof_E12=oof_E12, E12_mod=full_mods["E12"], arms=list(arms),
               E15_calls={}, E15_mods=None, calls=calls, sec=round(time.time() - t0, 2),
               threads=RR.THREADS, gpu=RR.GPU, impl=impl, export=export)
    tmp = os.path.join(work, "rules.pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=4)
    os.replace(tmp, os.path.join(work, "rules.pkl"))
    log("rules done", f"{time.time() - t0:.1f}s")


# ================================================================================================= driver
def _spawn(work, sub, env, logname):
    fh = open(os.path.join(work, logname), "w")
    p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), sub, work], env=env, stdout=fh,
                         stderr=subprocess.STDOUT, cwd=work)
    return p, fh


def _wait(p, deadline_epoch, name, events):
    """Wait for child p until deadline_epoch; then kill its tree. Returns the exit code or None (killed)."""
    while True:
        rc = p.poll()
        if rc is not None:
            return rc
        if time.time() >= deadline_epoch:
            killed = kill_tree(p.pid)
            events.append(dict(event=f"{name}_killed_at_deadline", killed=killed, clock=time.time()))
            log(name, "killed at its deadline")
            return None
        time.sleep(0.25)


def cmd_fit(work):
    cfg = load_cfg(work)
    setup_paths(cfg["har_root"])
    t_entry, t_end = float(cfg["t_entry"]), float(cfg["deadline_epoch"])
    events = []
    res = dict(started=time.time() - t_entry, cfg={k: v for k, v in cfg.items() if k != "har_root"})
    data = cmd_prepare(work, cfg)
    res["n"], res["d"] = len(data["y"]), int(data["X"].shape[1])
    res["prep_clock_s"] = round(time.time() - t_entry, 3)
    log("prepared", "n", res["n"], "d", res["d"], "clock", res["prep_clock_s"])
    del data
    base_env = dict(os.environ)
    base_env["PYTHONUNBUFFERED"] = "1"
    if not cfg["gpu"]:
        base_env["CUDA_VISIBLE_DEVICES"] = "-1"
    if cfg.get("vram_gb"):
        base_env["LEASE_VRAM_GB"] = str(cfg["vram_gb"])
    if cfg.get("ram_gb"):
        base_env["LEASE_RAM_GB"] = str(cfg["ram_gb"])
    rules_env = thread_env(dict(base_env), cfg["threads_rules"])
    if cfg.get("rule_gpu"):                      # sequential mode: the runner is done, the GPU is free
        rules_env["R35_RULE_GPU"] = "1"          # r34d RidgeGPU chol32r (exact; = CPU hybrid to 1e-10)
    else:
        rules_env["R35_RULE_GPU"] = "0"          # CPU solvers (exact); the GPU belongs to the HAR members
        rules_env["CUDA_VISIBLE_DEVICES"] = "-1"
    har_env = thread_env(dict(base_env), cfg["threads_har"])
    rules_p = None
    rule_deadline = t_end - FINALIZE_RESERVE_S
    if cfg["rules"] and cfg["rule_mode"] == "parallel":
        rules_p, rfh = _spawn(work, "rules", rules_env, "rules.log")
        events.append(dict(event="rules_start", mode="parallel", clock=round(time.time() - t_entry, 2)))
    har_p, hfh = _spawn(work, "har", har_env, "har.log")
    events.append(dict(event="har_start", clock=round(time.time() - t_entry, 2)))
    rc = _wait(har_p, min(t_entry + float(cfg["har_hard_s"]) + EXIT_GRACE_S, rule_deadline), "har", events)
    hfh.close()
    res["har_exit"] = rc
    res["har_clock_end_s"] = round(time.time() - t_entry, 2)
    if cfg["rules"] and cfg["rule_mode"] == "sequential":
        left = rule_deadline - time.time()
        if left >= float(cfg["min_rule_s"]):
            rules_p, rfh = _spawn(work, "rules", rules_env, "rules.log")
            events.append(dict(event="rules_start", mode="sequential", clock=round(time.time() - t_entry, 2)))
        else:
            events.append(dict(event="rules_skipped_no_time", left_s=round(left, 1)))
    if rules_p is not None:
        res["rules_exit"] = _wait(rules_p, rule_deadline, "rules", events)
        rfh.close()
        res["rules_clock_end_s"] = round(time.time() - t_entry, 2)
    res["events"] = events
    res["final"] = finalize(work, cfg)
    res["fit_clock_s"] = round(time.time() - t_entry, 3)
    res["deadline_clock_s"] = round(t_end - t_entry, 3)
    atomic_json(os.path.join(work, "fit_result.json"), res)
    log("fit done", "clock", res["fit_clock_s"], "final", res["final"].get("kind"), "columns",
        res["final"].get("names"))


# ================================================================================================= finalize
def _har_state(work):
    from halmodel.anytime26 import CheckpointStore
    root = os.path.join(work, "har", "runs", f"{ANON_TASK}_{ANON_SPLIT}_ref_{load_cfg(work)['regime']}")
    if not os.path.exists(os.path.join(root, "state.json")):
        return root, None, None
    store = CheckpointStore(root)
    st = store.load_state()
    return root, st, store.load_cols(st)


def _select_E15(rules, Zlib, oof_E12, y, fid):
    """Stack-aware choice of the E penalty per call (r35_rules.select, PREREG Amendment 1 item 3), on the training
    rows only. Returns (E OOF column, chosen index of the full call, record)."""
    import r35_rules as RR
    from halmodel.anytime26 import Stack26
    ST = Stack26("raw")
    n = len(y)
    rec = {}
    for c in [int(k) for k in np.unique(fid)] + ["full"]:
        ec = rules["E15_calls"][str(c)]
        rows = np.arange(n) if c == "full" else np.flatnonzero(fid != c)
        col = np.full((RR.NE, n), np.nan)
        for k, v in ec["inner"].items():
            if k.startswith("idx_"):
                col[:, v] = ec["inner"]["P_" + k[4:]]
        Zc = np.column_stack([Zlib[rows], oof_E12[rows]])
        cv = []
        for i in range(RR.NE):
            po = ST.crossfit(np.column_stack([Zc, col[i, rows]]), y[rows], fid[rows])
            cv.append(float(np.sqrt(np.mean((y[rows] - po) ** 2))))
        rec[str(c)] = dict(i=RR.pick_lo(cv), cv=cv)
    oof = np.full(n, np.nan)
    for c in np.unique(fid):
        oof[fid == c] = rules["E15_calls"][str(int(c))]["path"][rec[str(int(c))]["i"]]
    return oof, rec["full"]["i"], rec


def finalize(work, cfg):
    """Final convex stack. HAR library = the runner's stack members (state stack_members). With the R column (and E
    when enabled and finished): Stack26('raw') refit on [library OOF, R OOF (, E OOF)], as runs/r35_score.py.
    Without R: the runner's own committed stack. Without any member: the training mean."""
    from halmodel.anytime26 import Stack26, rmse
    with open(os.path.join(work, "data.pkl"), "rb") as f:
        data = pickle.load(f)
    y, fid = np.asarray(data["y"], float), np.asarray(data["foldid"])
    root, st, cols = _har_state(work)
    lib = list(st.get("stack_members") or []) if (st and st.get("stack")) else []
    rpath = os.path.join(work, "rules.pkl")
    rules = None
    if cfg["rules"] and os.path.exists(rpath):
        with open(rpath, "rb") as f:
            rules = pickle.load(f)
    out = dict(har_root=os.path.relpath(root, work), har_members=lib,
               har_records=[dict(aid=r.get("aid"), status=r.get("status"), seconds=r.get("seconds"))
                            for r in (st or {}).get("records", [])],
               har_end_reason=(st or {}).get("end_reason"), har_final_flag=(st or {}).get("final"),
               har_clock_s=(st or {}).get("clock_s"), rules_used=False, E15_used=False)
    if rules is None and lib:
        out.update(kind="har", names=lib, stack=st["stack"], oof_rmse_crossfit=(st.get("stack_info") or {})
                   .get("oof_rmse_crossfit"))
    elif rules is not None:
        names = [("lib", a) for a in lib] + [("E12", "E12")]
        Z = [cols[f"oof__{a}"] for a in lib] + [rules["oof_E12"]]
        if rules.get("E15_calls"):
            Zlib = np.column_stack([cols[f"oof__{a}"] for a in lib]) if lib else np.zeros((len(y), 0))
            oof_E15, i_full, rec = _select_E15(rules, Zlib, rules["oof_E12"], y, fid)
            names.append(("E15", str(i_full)))
            Z.append(oof_E15)
            out.update(E15_used=True, E15_select=rec)
        Z = np.column_stack(Z)
        S = Stack26("raw")
        stk = S.fit(Z, y)
        cf = S.crossfit(Z, y, fid)
        out.update(kind="stack_rules", names=[f"{k}:{v}" for k, v in names], stack=stk, rules_used=True,
                   oof_rmse_crossfit=rmse(y, cf), rules_sec=rules.get("sec"), rules_calls=rules.get("calls"),
                   rules_impl=rules.get("impl"), rules_export=rules.get("export"))
    else:
        out.update(kind="prior", names=[], prior=float(np.mean(y)))
    if out["kind"] == "stack_rules":
        out["weights"] = dict(zip(out["names"], [float(w) for w in out["stack"]["w"]]))
    elif out["kind"] == "har":
        out["weights"] = dict(zip(lib, [float(w) for w in st["stack"]["w"]]))
    atomic_json(os.path.join(work, "final.json"), out)
    return {k: v for k, v in out.items() if k not in ("stack", "rules_calls", "E15_select")}


# ================================================================================================= predictor
class HAR35Predictor:
    """Inductive predictor from a finished work dir: the cleaned-frame map (schema), the HAR member predictors of
    the stack columns with a non-zero weight (sha256 checked, as anytime26.Model26), the rule member (input map +
    exact F_S model) and the convex stack with the clip to the training y range."""

    def __init__(self, work, har_root=None):
        setup_paths(har_root or DEFAULT_HAR_ROOT)
        from halmodel.anytime26 import sha256_file
        with open(os.path.join(work, "final.json")) as f:
            self.final = json.load(f)
        with open(os.path.join(work, "schema.json")) as f:
            self.schema = json.load(f)
        self.kind = self.final["kind"]
        self.members, self.rule = {}, {}
        if self.kind == "prior":
            return
        root = os.path.join(work, self.final["har_root"])
        if self.kind == "har":
            names = [("lib", a) for a in self.final["names"]]
        else:
            names = [tuple(s.split(":", 1)) for s in self.final["names"]]
        self.names = names
        w = np.asarray(self.final["stack"]["w"], float)
        st = None
        for (kind, aid), wj in zip(names, w):
            if kind != "lib" or wj == 0.0:
                continue
            if st is None:
                with open(os.path.join(root, "state.json")) as f:
                    st = json.load(f)
            m = st["members"][aid]
            p = os.path.join(root, m["file"])
            if sha256_file(p) != m["sha256"]:
                raise RuntimeError(f"member file {p}: sha256 mismatch")
            with open(p, "rb") as f:
                self.members[aid] = pickle.load(f)
        if any(k in ("E12", "E15") for k, _ in names):
            import r34b_solvers as V
            with open(os.path.join(work, "rules.pkl"), "rb") as f:
                rules = pickle.load(f)
            self.rule["im"] = rules["im"]
            self.rule["E12"] = V.SubsetModel(*rules["E12_mod"])
            for k, v in names:
                if k == "E15":
                    self.rule["E15"] = V.SubsetModel(*rules["E15_mods"][int(v)])

    def predict(self, X):
        if self.kind == "prior":
            return np.full(len(X), float(self.final["prior"]))
        from halmodel.anytime26 import Stack26
        Xc = clean_frame(X, self.schema)
        n = len(Xc)
        stk = self.final["stack"]
        w = np.asarray(stk["w"], float)
        U = self.rule["im"].apply(Xc) if self.rule else None
        cols = []
        for (kind, aid), wj in zip(self.names, w):
            if wj == 0.0:
                cols.append(np.zeros(n))         # a zero-weight column adds nothing; it is not computed
            elif kind == "lib":
                cols.append(np.asarray(self.members[aid].predict(Xc), float).ravel())
            else:
                cols.append(np.asarray(self.rule[kind].predict(U), float).ravel())
        Z = np.column_stack(cols) if cols else np.zeros((n, 0))
        return Stack26(stk["mode"], stk.get("q", 0.01)).predict(stk, Z)[0]


def cmd_predict(work, xin, yout):
    import pandas as pd
    cfg = load_cfg(work)
    setup_paths(cfg["har_root"])
    pr = HAR35Predictor(work, cfg["har_root"])
    p = pr.predict(pd.read_parquet(xin))
    np.save(yout, np.asarray(p, float))


def cmd_audit_predict(work, xin, jout):
    """Predict in a fresh process and record which fit-only libraries the predict path loaded (CatBoost must not
    be loaded: it is the rule proposer at fit time only)."""
    import pandas as pd
    cfg = load_cfg(work)
    setup_paths(cfg["har_root"])
    t0 = time.time()
    pr = HAR35Predictor(work, cfg["har_root"])
    p = pr.predict(pd.read_parquet(xin))
    atomic_json(jout, dict(kind=pr.kind, n=len(p), finite=bool(np.isfinite(p).all()), sec=round(time.time() - t0, 3),
                           catboost_loaded="catboost" in sys.modules,
                           fit_only_loaded=sorted(m for m in ("catboost", "r35_rules7", "r35_rules", "r34d_rules_gpu")
                                                  if m in sys.modules)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "har", "rules", "predict", "audit_predict"))
    ap.add_argument("work")
    ap.add_argument("xin", nargs="?")
    ap.add_argument("yout", nargs="?")
    a = ap.parse_args()
    if a.cmd == "fit":
        cmd_fit(a.work)
    elif a.cmd == "har":
        cmd_har(a.work)
    elif a.cmd == "rules":
        cmd_rules(a.work)
    elif a.cmd == "audit_predict":
        cmd_audit_predict(a.work, a.xin, a.yout)
    else:
        cmd_predict(a.work, a.xin, a.yout)


if __name__ == "__main__":
    main()
