r"""Round 32 D: production runner v32 (cost-factor fixes) + validation / extended-Standard driver. Regression only.

Runner v32 = runs/r28_runner.build (library, order, rungs, E3 gate; unchanged) with:
  - cost model halmodel/anytime32.CostModel32 (keyed table runs/logs/r32/D/costfit32.json, host factor);
  - runner halmodel/anytime32.AnytimeRunner32 (cap-fit start gate, E1 host factor);
  - a CPU GEMM host probe at process start (before the build: the core M choice reads the cost model).
r28_runner.make_cost is replaced IN THIS PROCESS only. No frozen file is edited.
Arm "ext" (Standard only) = the R30-G S3 ladder: the Standard list unchanged, then the Full-only actions
(E14@4096 / E13@4096, E7 / E4 @8192 (min with U)) cheapest-first; each appended action must fit its whole cap
est x exp(2 max(sd, 0.5)) (gate_sd_min_by_aid 0.5). E3 keeps its Standard slot and its r28 gate.

Subcommands:
  export --tasks .. --splits ..     CPU. Data pickles without dev labels (inputs/), dev labels (devlabels/).
  run --task T --split S --arm ref|ext --regime fast|standard     one real fit (GPU lease).
  cb --task T --split S             bagged CatBoost default (L3_default_es, the R30-V reference) on the same folds; CPU.
  chain --jobs ... --name N         one child process per job; resumable; STOP file; LAUNCH_CUTOFF_EPOCH (unix s); RUN_DONE line.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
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

OUT = os.environ.get("R32D_OUT") or os.path.join(HERE, "logs", "r32", "D")
INPUTS = os.environ.get("R32D_INPUTS") or os.path.join(OUT, "inputs")
DEVLAB = os.path.join(OUT, "devlabels")
RUNS = os.path.join(OUT, "runs")
LEASES = os.path.join(ROOT, "_lease_files")
PY = sys.executable
EXT_SD_MIN = 0.5
NULL_SEED = 20261130


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha_arr(a):
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ================================================================================================= host load sampler
def other_leases():
    out = []
    for p in glob.glob(os.path.join(LEASES, "*.json")):
        try:
            d = json.load(open(p, encoding="utf-8-sig"))
        except Exception:                                   # noqa: BLE001 - a lease file being written
            continue
        if d.get("id") != os.environ.get("LEASE_ID"):
            out.append(dict(id=d.get("id"), name=d.get("name"), cpus=len(d.get("cpus") or []), ram=d.get("ramGB"),
                            vram=d.get("vramGB")))
    return out


def gpu_snapshot():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,power.limit,clocks.sm,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        vals = [x.strip() for x in o.strip().splitlines()[0].split(",")]

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None
        return dict(zip(("gpu_util", "power_w", "power_limit_w", "sm_mhz", "temp_c"), [num(v) for v in vals]))
    except Exception:                                       # noqa: BLE001
        return {}


class LoadSampler:
    """Host load every period s: system CPU %, other leases, GPU util / power / clock. One JSON line per sample."""

    def __init__(self, path, clock, period=15.0):
        import psutil
        self.path, self.clock, self.period, self.psutil = path, clock, period, psutil
        self._stop = threading.Event()
        psutil.cpu_percent(None)
        threading.Thread(target=self._run, daemon=True).start()

    def sample(self):
        ol = other_leases()
        return dict(clock_s=round(self.clock.now(), 1), cpu_pct=self.psutil.cpu_percent(None),
                    ram_avail_gb=round(self.psutil.virtual_memory().available / 2 ** 30, 2),
                    n_other_leases=len(ol), other_gpu_leases=sum(1 for x in ol if (x.get("vram") or 0) > 0),
                    other_lease_threads=sum(x["cpus"] for x in ol), other=[x["name"] for x in ol], **gpu_snapshot())

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                with open(self.path, "a") as f:
                    f.write(json.dumps(self.sample()) + "\n")
            except Exception:                               # noqa: BLE001
                pass

    def stop(self):
        self._stop.set()


# ================================================================================================= cost (v32)
def install_cost32(h_probe):
    """Replace r28_runner.make_cost in this process: CostModel32 on the r27 base laws (no factor)."""
    import r27_anytime as R
    import r28_runner as RR
    from halmodel import anytime32 as N

    def make_cost32(host=None, mode=None):
        return N.CostModel32(R.make_cost().laws, host=host, h_probe=h_probe)
    if not hasattr(RR, "_orig_make_cost"):
        RR._orig_make_cost = RR.make_cost
    RR.make_cost = make_cost32
    return make_cost32


def host_probe():
    from halmodel import anytime32 as N
    p = N.probe_cpu()
    ref = N.probe_ref(p["threads"])
    p.update(ref_gflops=ref, h_probe=N.h_probe_of(ref, p["gflops"]))
    return p


# ================================================================================================= data
def cmd_export(a):
    import r26_common as C
    os.makedirs(INPUTS, exist_ok=True)
    os.makedirs(DEVLAB, exist_ok=True)
    mp = os.path.join(INPUTS, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    g_in = os.path.join(HERE, "logs", "r30", "G", "inputs")
    g_meta = json.load(open(os.path.join(g_in, "meta.json")))
    for t in a.tasks:
        for sp in a.splits:
            k = f"{t}_{sp}"
            if k in meta:
                continue
            if k in g_meta:                              # R30-G export of the same split: copy (sha checked)
                import shutil
                shutil.copyfile(os.path.join(g_in, k + ".pkl"), os.path.join(INPUTS, k + ".pkl"))
                shutil.copyfile(os.path.join(HERE, "logs", "r30", "G", "devlabels", k + ".npy"), os.path.join(DEVLAB, k + ".npy"))
                meta[k] = dict(g_meta[k], copied_from="r30/G")
            else:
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
    for bad in ("yt", "y_test", "y_dev_test"):
        assert bad not in d, f"leakage: {bad}"
    return d


def run_dir(task, split, arm, regime, null=False, tag=""):
    return os.path.join(RUNS, f"{task}_{split}_{arm}_{regime}" + ("_null" if null else "") + (f"_{tag}" if tag else ""))


# ================================================================================================= one run
def cmd_run(a):
    from halmodel import anytime26 as A
    from halmodel import anytime28 as B
    from halmodel import anytime32 as N
    import r27_anytime as R
    import r28_runner as RR
    import r30G_validate as V
    clock = A.WallClock()                               # process start = 0
    out = run_dir(a.task, a.split, a.arm, a.regime, a.null, a.tag)
    os.makedirs(out, exist_ok=True)
    if A.CheckpointStore(out).exists():
        raise SystemExit(f"{out} already holds a run")
    load0 = dict(other_leases=other_leases(), **gpu_snapshot())
    probe = host_probe()
    log("host probe", probe)
    install_cost32(probe["h_probe"])
    data = load_input(a.task, a.split)
    if a.null:
        data["y"] = np.random.default_rng(NULL_SEED).permutation(np.asarray(data["y"]))
    data, regime, prof, shape, cost, acts, refine, gates, ginfo = RR.build(
        a.task, a.regime, a.split, hard_s=a.hard_s, config=None, cost_mode="v32", refine_on=True, data=data,
        probe_e3=True)
    assert isinstance(cost, N.CostModel32)
    extra, sd_by_aid = [], {}
    if a.arm == "ext":
        assert regime.name == "standard"
        acts, extra, _ = V.ext_actions(acts, prof, cost, shape)
        sd_by_aid = {x: EXT_SD_MIN for x in extra}
    dpath = os.path.join(out, "_data.pkl")
    with open(dpath, "wb") as f:
        pickle.dump(data, f, protocol=4)
    mon = R.Monitor()
    sampler = LoadSampler(os.path.join(out, "load.jsonl"), clock)
    ledger = R.GridLedger(os.path.join(out, "grid.jsonl"), clock, regime, mon)
    store = R.HistStore(out, on_commit=ledger.on_commit)
    ex = A.ChildExecutor(dpath, out, threads=int(os.environ.get("LEASE_THREADS", 4)))
    plan = []
    for x in acts + [r for v in refine.values() for r in v]:
        e = cost.estimate(x, shape)
        plan.append(dict(aid=x.aid, family=x.family, est_s=round(e.seconds, 2), sd=round(e.sd_log, 3),
                         capfit_s=round(e.seconds * np.exp(2 * max(e.sd_log, sd_by_aid.get(x.aid, N.GATE_SD_MIN))), 2),
                         key=N.kkey(x.family, x.params), cell=N.lookup(cost.tab, N.kkey(x.family, x.params))[2],
                         listed=x in acts))
    cost.log.clear()
    A.atomic_write_json(os.path.join(out, "run_meta.json"),
                        dict(task=a.task, split=a.split, arm=a.arm, config=None, regime=regime.name,
                             order=[x.aid for x in acts], extra=extra, plan=plan,
                             refine={k: [r.aid for r in v] for k, v in refine.items()},
                             e3_gate=ginfo, host=cost.host, runner="anytime32", cost_mode="v32",
                             cost_table=N.TABLE, probe=probe, load_at_start=load0, start_epoch=clock.t0,
                             prep_clock_s=round(clock.now(), 3), lease_id=os.environ.get("LEASE_ID"),
                             lease_threads=os.environ.get("LEASE_THREADS")))
    log(a.task, a.split, a.arm, regime.name, "order:", ", ".join(x.aid for x in acts))

    def finish_and_exit(code):
        ledger.tick(final=True)
        A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="watchdog", clock_s=round(clock.now(), 3)))
        os._exit(code)
    runner = N.AnytimeRunner32(actions=acts, data=data, store=store, regime=regime, cost=cost, executor=ex, clock=clock,
                               shape=shape, log=log, watchdog=True, exit_fn=finish_and_exit, refine=refine,
                               revisit=RR.REVISIT[regime.name], gates=gates, gate_sd_min_by_aid=sd_by_aid,
                               host_info=probe,
                               extra_state=dict(task=a.task, source=f"dev:{a.split}", policy="a32", arm=a.arm))
    ledger.start()
    st = runner.run()
    ledger.stop()
    ledger.tick(final=True)
    mon.stop()
    sampler.stop()
    A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="runner", end_reason=st.get("end_reason"),
                                                            budget=st.get("budget"), clock_s=round(clock.now(), 3),
                                                            rss_peak_gb=round(mon.rss_peak, 3),
                                                            gpu_dev_peak_gb=round(mon.gpu_peak, 3),
                                                            online=cost.online_table(), runner32=st.get("runner32"),
                                                            load_at_end=dict(other_leases=other_leases(), **gpu_snapshot())))
    os.remove(dpath)


# ================================================================================================= fixed list (Modal)
def cmd_fixed(a):
    """ACCURACY run of a FIXED action list (no deadline-driven plan): the list file holds Action JSON rows (made on
    the laptop by runs/r32D_modal.py plan: the v32 Standard list with h 1 + the EXT appended actions, laptop order).
    Every listed action runs once, in order (hard 14 400 s, no soft stop, no rungs, no revisit, no pre-gates, kill cap
    est x e^3). Each commit is a checkpoint, so CUR (the Standard prefix) and every EXT prefix can be scored offline.
    Same member code and folds as the laptop; only the host (and float round-off) differs."""
    from halmodel import anytime26 as A
    from halmodel import anytime32 as N
    import r27_anytime as R
    import r28_runner as RR
    clock = A.WallClock()
    out = run_dir(a.task, a.split, "fixed", "standard", tag=a.tag)
    os.makedirs(out, exist_ok=True)
    if A.CheckpointStore(out).exists():
        raise SystemExit(f"{out} already holds a run")
    spec = json.load(open(a.list))
    assert spec["task"] == a.task and spec["split"] == a.split, "list file does not match the task / split"
    acts = [A.Action(**{k: (tuple(v) if k in ("regimes", "ladder") and v is not None else v) for k, v in x.items()})
            for x in spec["actions"]]
    install_cost32(1.0)
    data = load_input(a.task, a.split)
    data, _, prof, shape, cost, _, _, _, _ = RR.build(a.task, "standard", a.split, config=None, cost_mode="v32",
                                                     refine_on=False, data=data, probe_e3=False)
    assert shape == spec["shape"] or all(shape[k] == spec["shape"][k] for k in ("n", "d_enc", "U")), "shape differs"
    regime = A.Regime("fixed", 14400.0, 60.0, 1.0, 1.0, None)
    dpath = os.path.join(out, "_data.pkl")
    with open(dpath, "wb") as f:
        pickle.dump(data, f, protocol=4)
    mon = R.Monitor()
    ledger = R.GridLedger(os.path.join(out, "grid.jsonl"), clock, regime, mon)
    store = R.HistStore(out, on_commit=ledger.on_commit)
    ex = A.ChildExecutor(dpath, out, threads=int(os.environ.get("LEASE_THREADS", 2)))
    A.atomic_write_json(os.path.join(out, "run_meta.json"),
                        dict(task=a.task, split=a.split, arm="fixed", regime="fixed", order=[x.aid for x in acts],
                             extra=spec.get("extra", []), cur=spec.get("cur", []), list_file=os.path.basename(a.list),
                             runner="anytime32-fixed", host=cost.host, start_epoch=clock.t0))

    def finish_and_exit(code):
        ledger.tick(final=True)
        A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="watchdog", clock_s=round(clock.now(), 3)))
        os._exit(code)
    runner = N.AnytimeRunner32(actions=acts, data=data, store=store, regime=regime, cost=cost, executor=ex, clock=clock,
                               shape=shape, log=log, watchdog=True, exit_fn=finish_and_exit, refine={}, revisit=False,
                               gates={}, gate_sd_min=0.0, cap_sd_min=1.5,
                               extra_state=dict(task=a.task, source=f"dev:{a.split}", policy="fixed", arm="fixed"))
    ledger.start()
    st = runner.run()
    ledger.stop()
    ledger.tick(final=True)
    mon.stop()
    A.atomic_write_json(os.path.join(out, "DONE.json"), dict(by="runner", end_reason=st.get("end_reason"),
                                                            budget=st.get("budget"), clock_s=round(clock.now(), 3),
                                                            rss_peak_gb=round(mon.rss_peak, 3),
                                                            gpu_dev_peak_gb=round(mon.gpu_peak, 3)))
    os.remove(dpath)


# ================================================================================================= CatBoost reference
def cmd_cb(a):
    """Bagged CatBoost default (R30-V L3_default_es: iterations 10000, lr 0.05, early stop 50 on the bag fold) on the
    SAME inner folds as HAR; test prediction = mean of the fold models. Writes cb/<task>_<split>.json (no score)."""
    import r29P_pilot as P
    od = os.path.join(OUT, "cb")
    os.makedirs(od, exist_ok=True)
    op = os.path.join(od, f"{a.task}_{a.split}.npz")
    if os.path.exists(op):
        return
    t0 = time.perf_counter()
    d = load_input(a.task, a.split)
    X, y, Xt = d["X"].copy(), np.asarray(d["y"], float), d["Xt"].copy()
    cat = list(d.get("cat_cols", []))
    for c in cat:
        X[c], Xt[c] = X[c].astype(str), Xt[c].astype(str)
    fold = np.asarray(d["foldid"])
    oof, te, its = np.zeros(len(y)), [], []
    thr = int(os.environ.get("LEASE_THREADS", 4))
    for v in np.unique(fold):
        tr, va = fold != v, fold == v
        po, pt, it = P.fit_fold("CatBoost", dict(iterations=10000, learning_rate=0.05), X[tr], y[tr], X[va], y[va], Xt,
                                cat, thr, 0)
        oof[va] = po
        te.append(pt)
        its.append(it)
    np.savez(op, oof=oof, test=np.mean(te, axis=0), iters=np.array(its), wall=time.perf_counter() - t0)
    log("cb", a.task, a.split, f"{time.perf_counter() - t0:.1f} s", "iters", its)


# ================================================================================================= probe reference
def cmd_probe_ref(a):
    """Reference of the CPU GEMM probe INSIDE the run lease (pinned threads, as every run). Once per chain file."""
    import r28_e3gate as G
    from halmodel import anytime32 as N
    d = json.load(open(N.HOSTBENCH)) if os.path.exists(N.HOSTBENCH) else {}
    if "cpu4_unpinned_2226" in d:
        return
    v = [max(G._bench("cpu") for _ in range(3)) for _ in range(7)]
    if "cpu4" in d:
        d["cpu4_unpinned_2226"] = d.pop("cpu4")
    d["cpu4"] = dict(gflops=round(sorted(v)[3], 2), values=[round(x, 1) for x in v], time=time.strftime("%Y-%m-%d %H:%M:%S"),
                     lease_id=os.environ.get("LEASE_ID"), other_leases=other_leases(),
                     note="reference INSIDE the 4-thread run lease (pinned threads); median of 7 x best-of-3 "
                          "r28_e3gate._bench('cpu'); measured at chain start")
    json.dump(d, open(N.HOSTBENCH, "w"), indent=1)
    log("probe reference", d["cpu4"])


# ================================================================================================= chain
def cmd_chain(a):
    cutoff = float(os.environ.get("LAUNCH_CUTOFF_EPOCH") or 0)
    lg = os.path.join(OUT, "logs")
    os.makedirs(lg, exist_ok=True)
    for j in a.jobs:
        parts = j.split(":")
        if parts[0] == "probe_ref":
            cmd_probe_ref(a)
            continue
        if parts[0] == "cb":
            _, t, sp = parts
            if os.path.exists(os.path.join(OUT, "cb", f"{t}_{sp}.npz")):
                continue
            cmd, name, out = ["cb", "--task", t, "--split", sp], f"cb_{t}_{sp}", None
        else:
            t, sp, arm, reg, *flag = parts
            null = "null" in flag
            out = run_dir(t, sp, arm, reg, null)
            if os.path.exists(os.path.join(out, "DONE.json")):
                continue
            cmd = ["run", "--task", t, "--split", sp, "--arm", arm, "--regime", reg] + (["--null"] if null else [])
            name = f"{t}_{sp}_{arm}_{reg}{'_null' if null else ''}"
        if os.path.exists(os.path.join(OUT, "STOP")):
            log("STOP file: no new run")
            break
        cut = float(os.environ.get("LAUNCH_CUTOFF_FAST_EPOCH") or cutoff) if ":fast" in j else cutoff
        if cut and time.time() >= cut:
            log("launch cutoff", time.strftime("%H:%M", time.localtime(cut)), "reached: skip", j)
            continue
        if False:
            log("launch cutoff", time.strftime("%H:%M", time.localtime(cutoff)), "reached: no new run")
            break
        if out and os.path.exists(out):
            os.replace(out, out + f"_partial_{int(time.time())}")
        log("run", name)
        with open(os.path.join(lg, name + ".log"), "w") as fh:
            rc = subprocess.call([PY, os.path.abspath(__file__)] + cmd, stdout=fh, stderr=subprocess.STDOUT)
        log("done", name, "rc", rc)
    open(os.path.join(OUT, f"CHAIN_DONE_{a.name}"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"RUN_DONE chain {a.name}")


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
    s.add_argument("--hard-s", type=float, default=None)
    s.add_argument("--tag", default="")
    s = sub.add_parser("fixed")
    s.add_argument("--task", required=True)
    s.add_argument("--split", required=True)
    s.add_argument("--list", required=True)
    s.add_argument("--tag", default="")
    s = sub.add_parser("cb")
    s.add_argument("--task", required=True)
    s.add_argument("--split", required=True)
    s = sub.add_parser("chain")
    s.add_argument("--jobs", nargs="+", required=True)
    s.add_argument("--name", default="main")
    a = ap.parse_args()
    {"export": cmd_export, "run": cmd_run, "fixed": cmd_fixed, "cb": cmd_cb, "chain": cmd_chain}[a.cmd](a)


if __name__ == "__main__":
    main()
