r"""Round 30 G: production validation of native HAR (S2) and budget-adaptive Standard (S3, arm "ext").

S2 = the costed follow-up of report/round28_C_fast.md section 15:
  REF only (production Fast / Standard; runs/r28_runner.build, config None), FRESH dev splits d2_0..d2_2 (repeat 2 of
  the round-25 devsplits; Lite training rows only), cost mode "upd30" = the clean factors with the CostModel28 update
  of round28_C_fast.md section 14 (PIECEWISE_SHARED 0.87, PIECEWISE 0.55, new KERNEL@4096 key 0.97). The update lives in THIS file:
  r28_runner.make_cost is wrapped (replaced in this process only). No frozen file is edited.
S3 arm "ext" (Standard only): the current Standard list unchanged, then the Full-only actions of the r28 library
  (E14@4096 / E13@4096, the G8192 ladder rungs E7 / E4 @8192 (min with U)) cheapest-first, each with an admission
  gate: start only when now + est x exp(2 max(sd, 0.5)) <= stop_at (the whole cap fits). E3 keeps its Standard slot
  and its r28 gate. PREREG: runs/logs/r30/G/PREREG_S3.md.

Subcommands:
  export --tasks .. --splits ..          CPU. Data pickle without dev labels (inputs/), dev labels (devlabels/).
  run --task T --split S --arm ref|ext --regime fast|standard     one real runner fit (GPU lease).
  chain --jobs task:split:arm:regime ..  one child process per job; resumable; STOP file; LAUNCH_CUTOFF=HH:MM.
  check [--runs ..]                       CPU. Gates (budget, ratios, kills, oom, solve28, reconstruction, E8 / E9 box).
  score                                   CPU. RMSE per commit / at checkpoints, tables.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

OUT = os.environ.get("R30G_OUT") or os.path.join(HERE, "logs", "r30", "G")
INPUTS = os.environ.get("R30G_INPUTS") or os.path.join(OUT, "inputs")
DEVLAB = os.environ.get("R30G_DEVLAB") or os.path.join(OUT, "devlabels")
RUNS = os.path.join(OUT, "runs")
PY = sys.executable
CLEAN = os.path.join(HERE, "logs", "r28", "C", "costfit_clean.json")
# CostModel28 update (round28_C_fast.md section 14; runs/logs/r28/C/confirm/confirm_ratio_refit.json):
#   (factor, sd_log). kernel keeps the clean sd 0.30 at every M (conservative). KERNEL@M >= 4096: the new KERNEL@4096 key
#   (0.575 x 1.68 = 0.97). M 8192 has no measurement; it uses the 4096 key (EXTRAPOLATION; the cap gate covers it).
UPD = {"PIECEWISE_SHARED": (0.87, 0.20), "PIECEWISE": (0.55, 0.23)}
UPD_C_BIG = 0.97
EXT_CAP_SD_MIN = 0.5
# Full-only actions (S3 ext arm only; never in the S2 lists). Factor relative to the action's family factor above.
# Source: the r27 S2 Modal L4 Full runs (runs/logs/r27/S2/cost_table.csv; measured / base law), as RATIOS:
#   E13 / E14 (own gamma) vs E10 / E11 on L4: 1.58 / 0.57 = 2.8  -> laptop PIECEWISE_OWN factor = 0.55 x 2.8 = 1.5 (sd 0.30)
#   KERNEL@M > 4096 / KERNEL@4096 on L4: E7 0.58 / 1.03 = 0.56, E4 0.34 / 1.03 = 0.33 -> laptop 0.97 x ratio.
# These are EXTRAPOLATIONS from another host (no laptop measurement); the ext cap gate covers the error.
LAPTOP_EXTRA = {"PIECEWISE_OWN": (1.5, 0.30), "KERNEL_big": {"E7": 0.55, "E4": 0.32, "*": 0.55}}
# Modal L4 table (S3 on Modal only; COSTHOST=l4): base law x factor, from the same r27 S2 L4 cost table.
L4 = {"LINEAR": (1.12, 0.20), "ADDITIVE": (0.30, 0.50), "PIECEWISE_SHARED": (1.10, 0.30), "PIECEWISE": (0.57, 0.25),
      "PIECEWISE_OWN": (1.58, 0.25), "KERNEL": {512: 1.0, 1024: 1.0, 2048: 1.0, 4096: 1.03}, "KERNEL_sd": 0.30,
      "KERNEL_big": {"E7": 0.58, "E4": 0.34, "*": 0.58}}
COSTHOST = os.environ.get("R30G_COSTHOST", "laptop")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha_arr(a):
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ================================================================================================= cost mode upd30
def fac_sd(f, p, fam, cbm, host=None):
    """(factor, sd_log) of one action (params p) of family f on the cost host (laptop = upd30; l4 = the L4 table)."""
    host = host or COSTHOST
    M = int(p.get("M", 0) or 0)
    member = str(p.get("member"))
    own = f == "PIECEWISE" and str(p.get("arm", "")).startswith("kmeans_own")
    if host == "l4":
        if f == "KERNEL":
            if M > 4096:
                return L4["KERNEL_big"].get(member, L4["KERNEL_big"]["*"]), L4["KERNEL_sd"]
            return L4["KERNEL"].get(M, 1.0), L4["KERNEL_sd"]
        if own:
            return L4["PIECEWISE_OWN"]
        return L4.get(f, (1.0, 0.5))
    fac, sd = fam[f]["factor"], float(fam[f]["sd_log"])
    if f == "KERNEL":
        if M > 4096:
            fac = UPD_C_BIG * LAPTOP_EXTRA["KERNEL_big"].get(member, LAPTOP_EXTRA["KERNEL_big"]["*"]) / UPD_C_BIG
        elif M == 4096:
            fac = UPD_C_BIG
        elif f"KERNEL@{M}" in cbm:
            fac = cbm[f"KERNEL@{M}"]["factor"]
    elif own:
        fac, sd = LAPTOP_EXTRA["PIECEWISE_OWN"]
    elif f in UPD:
        fac, sd = UPD[f]
    return float(fac), float(sd)


def upd_laws(laws, path=CLEAN):
    cf = json.load(open(path))
    fam, cbm = cf["families"], cf.get("KERNEL_by_M", {})
    out = dict(laws)
    for f, law in laws.items():
        if f not in fam:
            continue

        def mk(law_, f_):
            def g(p, sh):
                s, _sd = law_(p, sh)
                return s * fac_sd(f_, p, fam, cbm)[0], fac_sd(f_, p, fam, cbm)[1]
            return g
        out[f] = mk(law, f)
    return out


def make_cost_upd(host=None, mode=None):
    import r27_anytime as R
    from halmodel import anytime28 as B
    base = R.make_cost()
    if mode in (None, "upd30"):
        return B.CostModel28(upd_laws(base.laws), host=host)
    import r28_runner as RR
    return RR._orig_make_cost(host=host, mode=mode)


def install_cost():
    import r28_runner as RR
    if not hasattr(RR, "_orig_make_cost"):
        RR._orig_make_cost = RR.make_cost
        RR.make_cost = make_cost_upd


# ================================================================================================= export
def cmd_export(a):
    import r26_common as C
    os.makedirs(INPUTS, exist_ok=True)
    os.makedirs(DEVLAB, exist_ok=True)
    mp = os.path.join(INPUTS, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    for t in a.tasks:
        for sp in a.splits:
            k = f"{t}_{sp}"
            if k in meta:
                continue
            d = C.load_data(t, f"dev:{sp}")
            for bad in ("yt", "y_test", "y_dev_test"):
                assert bad not in d, f"leakage: {bad}"
            yt = C.dev_test_labels(t, f"dev:{sp}")
            assert len(yt) == len(d["Xt"])
            np.save(os.path.join(DEVLAB, f"{k}.npy"), yt)
            with open(os.path.join(INPUTS, k + ".pkl"), "wb") as f:
                pickle.dump(d, f, protocol=4)
            meta[k] = dict(n=len(d["y"]), n_test=len(d["Xt"]), y=sha_arr(d["y"]), foldid=sha_arr(d["foldid"]),
                           yt=sha_arr(yt), dev_test_rows_sha=d["info"].get("dev_test_rows_sha"))
            log(k, meta[k]["n"], meta[k]["n_test"])
            json.dump(meta, open(mp, "w"), indent=1)


def load_input(t, sp):
    k = f"{t}_{sp}"
    d = pickle.load(open(os.path.join(INPUTS, k + ".pkl"), "rb"))
    ref = json.load(open(os.path.join(INPUTS, "meta.json")))[k]
    if sha_arr(d["y"]) != ref["y"] or sha_arr(d["foldid"]) != ref["foldid"]:
        print(f"SHA MISMATCH {k}", flush=True)
        sys.exit(1)
    return d


NULL_SEED = 20261130


def run_dir(task, split, arm, regime, null=False):
    return os.path.join(RUNS, f"{task}_{split}_{arm}_{regime}" + ("_null" if null else ""))


# ================================================================================================= ext (S3) list
def cap_fit_gate(runner, a, now, est):
    """Admission of an appended action: the whole cap (est x exp(2 max(sd, 0.5))) must fit before stop_at."""
    from halmodel import anytime28 as B
    cap = est.seconds * math.exp(2.0 * max(est.sd_log, EXT_CAP_SD_MIN))
    left = runner.regime.stop_at - now
    if cap > left:
        return B.GateDecision(False, f"ext cap gate: cap {cap:.0f} s > time left {left:.0f} s")
    return B.GateDecision(True, f"ext cap gate: cap {cap:.0f} s <= time left {left:.0f} s")


def ext_actions(acts, prof, cost, shape):
    """Standard list unchanged + the Full-only actions (cheapest-first by estimate; ladder order fixed)."""
    import r28_runner as RR
    import r27_anytime as R
    full, _ = RR.library28(prof, "full", cost, shape)
    have = {a.aid for a in acts}
    extra = [a for a in full if a.aid not in have and a.family != "PAIRWISE"]
    est = {a.aid: cost.estimate(a, shape).seconds for a in extra}
    cost.log.clear()
    from halmodel import enames as EN
    extra = sorted(extra, key=lambda a: (est[a.aid], EN.legacy_key(a.aid)))
    out = R._ladder_fix(list(acts) + extra)
    assert [a.aid for a in out[:len(acts)]] == [a.aid for a in acts], "ext: the Standard prefix changed"
    return out, [a.aid for a in extra], est


# ================================================================================================= one run
def cmd_run(a):
    install_cost()
    from halmodel import anytime26 as A
    from halmodel import anytime28 as B
    import r27_anytime as R
    import r28_runner as RR
    clock = A.WallClock()                               # process start = 0
    out = run_dir(a.task, a.split, a.arm, a.regime, a.null)
    os.makedirs(out, exist_ok=True)
    if A.CheckpointStore(out).exists():
        raise SystemExit(f"{out} already holds a run")
    data = load_input(a.task, a.split)
    if a.null:                                          # null control: dev-train y permuted (fold ids unchanged)
        data["y"] = np.random.default_rng(NULL_SEED).permutation(np.asarray(data["y"]))
    data, regime, prof, shape, cost, acts, refine, gates, ginfo = RR.build(
        a.task, a.regime, a.split, config=None, cost_mode="upd30", refine_on=True, data=data, probe_e3=True)
    extra, extra_est = [], {}
    if a.arm == "ext":
        assert regime.name == "standard"
        acts, extra, extra_est = ext_actions(acts, prof, cost, shape)
        for x in extra:
            gates[x] = cap_fit_gate
    dpath = os.path.join(out, "_data.pkl")
    with open(dpath, "wb") as f:
        pickle.dump(data, f, protocol=4)
    mon = R.Monitor()
    ledger = R.GridLedger(os.path.join(out, "grid.jsonl"), clock, regime, mon)
    store = R.HistStore(out, on_commit=ledger.on_commit)
    ex = A.ChildExecutor(dpath, out, threads=int(os.environ.get("LEASE_THREADS", 4)))
    plan = [dict(aid=x.aid, family=x.family, est_s=round(cost.estimate(x, shape).seconds, 2),
                 key=B.key_str(cost.key(x, shape))) for x in acts]
    cost.log.clear()
    A.atomic_write_json(os.path.join(out, "run_meta.json"),
                        dict(task=a.task, split=a.split, arm=a.arm, config=None, regime=regime.name,
                             order=[x.aid for x in acts], extra=extra, plan=plan,
                             refine={k: [r.aid for r in v] for k, v in refine.items()},
                             e3_gate=ginfo, host=cost.host, runner="anytime28", cost_mode="upd30",
                             cost_update=dict(UPD=UPD, C_big=UPD_C_BIG), start_epoch=clock.t0,
                             prep_clock_s=round(clock.now(), 3), lease_id=os.environ.get("LEASE_ID")))
    log(a.task, a.split, a.arm, regime.name, "order:", ", ".join(x.aid for x in acts))

    def finish_and_exit(code):
        ledger.tick(final=True)
        A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="watchdog", clock_s=round(clock.now(), 3)))
        os._exit(code)
    runner = B.AnytimeRunner28(actions=acts, data=data, store=store, regime=regime, cost=cost, executor=ex, clock=clock,
                               shape=shape, log=log, watchdog=True, exit_fn=finish_and_exit, refine=refine,
                               revisit=RR.REVISIT[regime.name], gates=gates,
                               extra_state=dict(task=a.task, source=f"dev:{a.split}", policy="a28", arm=a.arm))
    ledger.start()
    st = runner.run()
    ledger.stop()
    ledger.tick(final=True)
    mon.stop()
    A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="runner", end_reason=st.get("end_reason"),
                                                            budget=st.get("budget"), clock_s=round(clock.now(), 3),
                                                            rss_peak_gb=round(mon.rss_peak, 3),
                                                            gpu_dev_peak_gb=round(mon.gpu_peak, 3),
                                                            online=cost.online_table()))
    os.remove(dpath)


# ================================================================================================= chain
def cmd_chain(a):
    cutoff = os.environ.get("LAUNCH_CUTOFF")
    for j in a.jobs:
        t, sp, arm, reg, *flag = j.split(":")
        null = "null" in flag
        out = run_dir(t, sp, arm, reg, null)
        if os.path.exists(os.path.join(out, "DONE.json")):
            continue
        if os.path.exists(os.path.join(OUT, "STOP")):
            log("STOP file: no new run")
            break
        if cutoff and time.strftime("%H:%M") >= cutoff:
            log("launch cutoff", cutoff, "reached: no new run")
            break
        if os.path.exists(out):
            os.replace(out, out + f"_partial_{int(time.time())}")
        lg = os.path.join(OUT, "logs")
        os.makedirs(lg, exist_ok=True)
        log("run", t, sp, arm, reg, "null" if null else "")
        with open(os.path.join(lg, f"{t}_{sp}_{arm}_{reg}{'_null' if null else ''}.log"), "w") as fh:
            rc = subprocess.call([PY, os.path.abspath(__file__), "run", "--task", t, "--split", sp, "--arm", arm,
                                  "--regime", reg] + (["--null"] if null else []), stdout=fh, stderr=subprocess.STDOUT)
        log("done", t, sp, arm, reg, "rc", rc)
    open(os.path.join(OUT, f"CHAIN_DONE_{a.name}"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("export")
    s.add_argument("--tasks", nargs="+", required=True)
    s.add_argument("--splits", nargs="+", required=True)
    s = sub.add_parser("run")
    s.add_argument("--task", required=True)
    s.add_argument("--split", required=True)
    s.add_argument("--arm", choices=["ref", "ext"], default="ref")
    s.add_argument("--regime", default="fast", choices=["fast", "standard"])
    s.add_argument("--null", action="store_true")
    s = sub.add_parser("chain")
    s.add_argument("--jobs", nargs="+", required=True)
    s.add_argument("--name", default="main")
    a = ap.parse_args()
    {"export": cmd_export, "run": cmd_run, "chain": cmd_chain}[a.cmd](a)


if __name__ == "__main__":
    main()
