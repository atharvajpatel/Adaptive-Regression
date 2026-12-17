r"""Round 28 A: production regression HAR runner (library r27 final + r28 corrections). Built on halmodel/anytime28.

Library (runs/logs/r27/S1/LIBRARY_r27.json, cheapest-first, policy a; piecewise arms only when FIRE_E8_E11 fires and n >= 6000):
  core      E1 (protected), E7 E6 E4 E5 at the regime rung (r26_common.har_actions), E2 (FIRE_E2), R_BIT flag;
  piecewise E8@2048 / E9@2048 (r28_actions.act_kmeans_box28; global fallback = the committed core E<k>@M),
            E10 / E11 (r27_anytime.act_routed27, hard regions);  Full: E13@4096 / E14@4096;
  E3        Standard / Full, r28_e3gate (route by predicted wall on this host, q84 start gate);
  rungs     landmark ladder rungs of E4 / E7 (r26 ladder rule).
Order: E1, the core kernel by q50 estimate, then every other action by q50 estimate; E3 waits for the piecewise arms
(gate rule). The piecewise arm M is min(core M, 2048) in Fast and 2048 otherwise (r27 rule).
Refinement ladder (PREDEFINED; at most MAX_RUNGS per slot; a rung runs only when its slot action fails the q84 gate):
  E<k>@M (core, Fast)      -> E<k>@(M / 2)
  E8@2048 / E9@2048         -> E8@1024 / E9@1024
  E10 / E11 (M 2048)       -> E10@1024 / E11@1024
  E13@4096 / E14@4096, E3, ladder rungs, E1, E2: no rung.
Revisit pass: on in Fast and Standard (each gated slot is checked once more after the list); off in Full.
Cost: CostModel28 (keyed online factor) x the offline keyed table runs/logs/r28/A/costcal28.json when R28_COST=cal.
Full stops at action exhaustion, saturation or the deadline. No fill.

Subcommands:
  plan --task T --regime R [--split S]     action list, rungs, estimates, keys, E3 gate decision (no fit; CPU)
  fit  --task T --regime R --out DIR        real fit (ChildExecutor; needs the GPU lease; not run in round 28 A)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from halmodel import anytime26 as A  # noqa: E402
from halmodel import anytime28 as B  # noqa: E402
from halmodel import enames as EN  # noqa: E402

REVISIT = {"fast": True, "standard": True, "full": False}


def log(msg):
    print(f"[r28 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


CLEAN_COST = os.path.join(HERE, "logs", "r28", "C", "costfit_clean.json")


def clean_laws(laws, path=CLEAN_COST):
    """R28-C clean factors (unshared laptop GPU): law x factor(family; C: by landmark count when listed), sd_log =
    the clean sd. The factors multiply the CURRENT law (r27_anytime.make_cost). Static: no online leak."""
    cf = json.load(open(path))
    fam = cf["families"]
    cbm = cf.get("KERNEL_by_M", {})
    out = dict(laws)
    for f, law in laws.items():
        if f not in fam:
            continue

        def mk(law_, f_):
            def g(p, sh):
                s, sd = law_(p, sh)
                fac = fam[f_]["factor"]
                if f_ == "KERNEL" and f"KERNEL@{int(p.get('M', 0))}" in cbm:
                    fac = cbm[f"KERNEL@{int(p['M'])}"]["factor"]
                return s * fac, float(fam[f_]["sd_log"])
            return g
        out[f] = mk(law, f)
    return out


def make_cost(host=None, mode=None):
    """mode (or env R28_COST): None = r27 laws; "clean" = R28-C clean factors (runs/logs/r28/C/costfit_clean.json);
    "cal" = the r28 offline keyed table (runs/logs/r28/A/costcal28.json; shared-GPU S2 walls)."""
    import r27_anytime as R
    import r28_costcal as CC
    mode = mode or os.environ.get("R28_COST")
    base = R.make_cost()                       # r26 laws + PIECEWISE_SHARED law (no r27 recal factors)
    laws = clean_laws(base.laws) if mode == "clean" else base.laws
    off = CC.load() if mode == "cal" else None
    return B.CostModel28(laws, host=host, offline=off)


PIECEWISE_MIN_N = 6000


def c_with_precheck(acts):
    """Every kernel action (core + ladder rungs) runs r28_actions.act_c28: stream B precheck, solve28 when at risk.
    R28_PRECHECK=0 switches the precheck off; R28_SOLVE_HOOK="module:factory" adds an extra fit context."""
    hook = os.environ.get("R28_SOLVE_HOOK")
    pre = os.environ.get("R28_PRECHECK", "1") != "0"
    out = []
    for a in acts:
        if a.fn.endswith(":act_c"):
            prm = dict(a.params, precheck=pre)
            if hook:
                prm["solve_hook"] = hook
            a = dataclasses.replace(a, fn="r28_actions:act_c28", params=prm)
        out.append(a)
    return out


def routed_eligible(prof) -> bool:
    """LIBRARY_r27 eligibility of the piecewise members E8 / E9, E10 / E11, E13 / E14 (label-free): FIRE_E8_E11
    fires and n >= 6000."""
    return "FIRE_E8_E11" in prof.get("rules", []) and int(prof["n"]) >= PIECEWISE_MIN_N


CONFIGS = {
    # frozen Fast candidate (DECISIONS_user "Round 28 finish directive" item 5): global KERNEL@M 1024 + E8@2048 / E9@2048 +
    # E10@2048 / E11@2048 + E1 + E2 (FIRE_E2). Piecewise arms only where LIBRARY_r27 eligibility holds.
    "fast_candidate": dict(regime="fast", core_M=1024, routed_M=2048),
}


def library28(prof, regime, cost, shape, core_M=None, routed_M=None):
    """(actions, refine). Label-free (the ladder rule acts at run time). core_M / routed_M fix the core kernel landmark
    count and the piecewise arm M (config "fast_candidate"); None = the runner rules (r26 M_f / M_s, r27 Mr rule)."""
    import r26_common as C
    import r28_actions as RA
    acts = [a for a in C.har_actions(prof, regime, cost, shape) if a.family != "PAIRWISE"]
    U = int(prof["U"])
    if core_M is not None:                               # fixed core rung (min with U)
        Mx = int(min(core_M, U))
        acts = [dataclasses.replace(a, aid=f"{a.params['member']}@{Mx}", params=dict(a.params, M=Mx))
                if (a.family == "KERNEL" and a.ladder is None) else a for a in acts]
    acts = c_with_precheck(acts)
    cM = [a.params["M"] for a in acts if a.family == "KERNEL" and a.ladder is None]
    Mc = int(min(cM)) if cM else 1024
    rbit = "R_BIT" in prof.get("rules", [])
    refine = {}
    if regime == "fast":                                 # core kernel: one rung at half the landmark count
        for a in [x for x in acts if x.family == "KERNEL" and x.ladder is None]:
            M2 = int(a.params["M"]) // 2
            if M2 >= 256:
                refine[a.aid] = [dataclasses.replace(a, aid=f"{a.params['member']}@{M2}", params=dict(a.params, M=M2))]
    Mr = int(min(Mc, 2048)) if regime == "fast" else 2048
    if routed_M is not None:
        Mr = int(routed_M)
    if not routed_eligible(prof):                        # LIBRARY_r27: FIRE_E8_E11 fires AND n >= 6000
        if regime != "fast" and prof["d_enc"] <= 40 and prof["n"] <= 15000:
            acts.append(A.Action("E3", "PAIRWISE", "r28_e3gate:act_e3_28", dict(law_name="E3", comp_maxiter=10), block=4))
        return acts, refine
    k4, kref = RA.kmeans_box_actions(core_M=Mc, U=U, rbit=rbit, M=Mr, refine_M=(Mr // 2,) if Mr > 512 else ())
    acts += k4
    refine.update(kref)
    for member in ("E4", "E7"):
        def r1(M):
            return dict(arm="quantile_feature", member=member, M=int(min(M, U)), K=4,
                        local=dict(member=member, M=int(min(M, max(1, U // 4)))), linear=not rbit, rbit=rbit)
        aid = EN.piecewise_aid("quantile_feature", member)
        acts.append(A.Action(aid, "PIECEWISE", "r27_anytime:act_routed27", r1(Mr), block=6))
        if Mr > 512:
            refine[aid] = [A.Action(EN.piecewise_aid("quantile_feature", member, Mr // 2), "PIECEWISE",
                                    "r27_anytime:act_routed27", r1(Mr // 2), block=6)]
        if regime == "full":
            p = dict(arm="kmeans_own4096", member=member, M=int(min(4096, U)), K=4,
                     local=dict(member=member, M=int(min(4096, max(1, U // 4)))), linear=not rbit, rbit=rbit)
            acts.append(A.Action(EN.piecewise_aid("kmeans_own4096", member, 4096), "PIECEWISE", "r27_anytime:act_routed27",
                                 p, block=6))
    if regime != "fast" and prof["d_enc"] <= 40 and prof["n"] <= 15000:
        acts.append(A.Action("E3", "PAIRWISE", "r28_e3gate:act_e3_28", dict(law_name="E3", comp_maxiter=10), block=4))
    return acts, refine


def order28(acts, cost, shape):
    est = {a.aid: cost.estimate(a, shape).seconds for a in acts}
    cost.log.clear()
    dlin = [a for a in acts if a.aid == "E1"]
    core = [a for a in acts if a.family == "KERNEL" and a.ladder is None]
    rest = [a for a in acts if a not in dlin and a not in core]
    key = lambda a: (est[a.aid], EN.legacy_key(a.aid))  # noqa: E731
    import r27_anytime as R
    return R._ladder_fix(dlin + sorted(core, key=key) + sorted(rest, key=key))


def e3_gate_for(data, prof, vram_gb=None, gflops=None, host_key=None, routed_ids=()):
    """Runner gate of the E3 action: probes P (CPU, label-free), reads the host bench and the available RAM."""
    import psutil
    import r27_e3policy as VP
    import r28_e3gate as G
    vram = float(vram_gb if vram_gb is not None else (os.environ.get("LEASE_VRAM_GB") or 4))
    if gflops is None:
        try:
            gflops = G.hostbench("cuda")
        except Exception:                                # no GPU or GPU locked: the laptop prior (conservative)
            gflops = G.ref_gflops("laptop_rtx5070")[0]
    Ps = [VP.probe_basis_P(data["X"])]
    for v in np.unique(data["foldid"]):
        Ps.append(VP.probe_basis_P(data["X"][np.asarray(data["foldid"]) != v].reset_index(drop=True)))
    ram = psutil.virtual_memory().available / 2 ** 30
    if os.environ.get("LEASE_RAM_GB"):
        ram = min(ram, float(os.environ["LEASE_RAM_GB"]))
    gate = G.make_runner_gate(P=max(Ps), d_enc=prof["d_enc"], n=prof["n"], vram_gb=vram, ram_avail_gb=ram,
                              gflops=gflops, routed_ids=routed_ids, host_key=host_key)
    return gate, dict(P=max(Ps), P_fits=Ps, vram_gb=vram, ram_avail_gb=round(ram, 2), gflops=gflops, host_key=host_key)


def build(task, regime_name, split="d0_0", hard_s=None, probe_e3=True, host_key=None, gflops=None, config=None,
          cost_mode=None, refine_on=True, data=None):
    """Production build. data: a runner data dict (X, y, foldid, Xt; no dev label) -> used as is (fresh dev splits);
    else the r27 S2 input pickle of (task, split). config: None or a CONFIGS key (sets the regime, core_M, routed_M).
    cost_mode: None / "clean" / "cal" (see make_cost). refine_on=False: no refinement rungs."""
    import r26_common as C
    import r27_anytime as R
    cfg = CONFIGS.get(config, {}) if config else {}
    if config and not cfg:
        raise ValueError(f"unknown config {config!r}")
    regime_name = cfg.get("regime", regime_name)
    data = R.load_input(task, split) if data is None else data
    regime = A.REGIMES[regime_name]
    if hard_s:
        regime = dataclasses.replace(regime, hard_s=float(hard_s), reserve_s=min(regime.reserve_s, 0.2 * float(hard_s)))
    prof = C.profile(data)
    data["rules"] = prof["rules"]
    shape = C.shape_of(prof, len(data["Xt"]))
    cost = make_cost(mode=cost_mode)
    acts, refine = library28(prof, regime.name, cost, shape, core_M=cfg.get("core_M"), routed_M=cfg.get("routed_M"))
    if not refine_on:
        refine = {}
    acts = order28(acts, cost, shape)
    gates, ginfo = {}, None
    if probe_e3 and any(a.aid == "E3" for a in acts):
        routed = [a.aid for a in acts if a.family.startswith("PIECEWISE") and EN.base(a.aid) not in ("E13", "E14")]
        gates["E3"], ginfo = e3_gate_for(data, prof, host_key=host_key, gflops=gflops, routed_ids=routed)
    return data, regime, prof, shape, cost, acts, refine, gates, ginfo


def cmd_plan(a):
    data, regime, prof, shape, cost, acts, refine, gates, ginfo = build(a.task, a.regime, a.split, probe_e3=not a.no_e3,
                                                                        host_key=a.host_key, gflops=a.gflops,
                                                                        config=a.config, cost_mode=a.cost,
                                                                        refine_on=not a.no_refine)
    out = dict(task=a.task, regime=regime.name, rules=prof["rules"], shape=shape, e3_gate=ginfo, actions=[])
    for x in acts:
        e = cost.estimate(x, shape)
        row = dict(aid=x.aid, family=x.family, est_s=round(e.seconds, 1), q84_s=round(e.q(1), 1),
                   key=B.key_str(cost.key(x, shape)), rungs=[r.aid for r in refine.get(x.aid, [])])
        if x.aid in gates:
            class _R:                                       # gate preview at clock 0, piecewise arms taken as done
                pass
            _R.state = dict(records=[dict(aid=y.aid) for y in acts if y.family.startswith("PIECEWISE")])
            _R.regime = regime
            d = gates[x.aid](_R, x, 0.0, e)
            row["e3_gate"] = dict(admit=d.admit, reason=d.reason, est_s=None if d.est is None else round(d.est.seconds, 1),
                                  route=(d.params or {}).get("solver"))
        out["actions"].append(row)
        print(json.dumps(row))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=str)


def cmd_fit(a):
    import r27_anytime as R
    clock = A.WallClock()
    data, regime, prof, shape, cost, acts, refine, gates, ginfo = build(a.task, a.regime, a.split, a.hard_s,
                                                                        config=a.config, cost_mode=a.cost,
                                                                        refine_on=not a.no_refine)
    os.makedirs(a.out, exist_ok=True)
    if A.CheckpointStore(a.out).exists():
        raise SystemExit(f"{a.out} already holds a run")
    dpath = os.path.join(a.out, "_data.pkl")
    with open(dpath, "wb") as f:
        pickle.dump(data, f, protocol=4)
    mon = R.Monitor()
    ledger = R.GridLedger(os.path.join(a.out, "grid.jsonl"), clock, regime, mon)
    store = R.HistStore(a.out, on_commit=ledger.on_commit)
    ex = A.ChildExecutor(dpath, a.out, threads=int(os.environ.get("LEASE_THREADS", 4)))
    A.atomic_write_json(os.path.join(a.out, "run_meta.json"),
                        dict(task=a.task, split=a.split, regime=regime.name, order=[x.aid for x in acts],
                             refine={k: [r.aid for r in v] for k, v in refine.items()}, e3_gate=ginfo,
                             host=cost.host, runner="anytime28", start_epoch=clock.t0))

    def finish_and_exit(code):
        ledger.tick(final=True)
        os._exit(code)
    runner = B.AnytimeRunner28(actions=acts, data=data, store=store, regime=regime, cost=cost, executor=ex, clock=clock,
                               shape=shape, log=log, watchdog=True, exit_fn=finish_and_exit, refine=refine,
                               revisit=REVISIT[regime.name], gates=gates,
                               extra_state=dict(task=a.task, source=f"dev:{a.split}", policy="a28"))
    ledger.start()
    st = runner.run()
    ledger.stop()
    ledger.tick(final=True)
    mon.stop()
    A.atomic_write_json(os.path.join(a.out, "DONE.json"), dict(by="runner", end_reason=st.get("end_reason"),
                                                              budget=st.get("budget")))
    os.remove(dpath)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("plan", "fit"):
        f = sub.add_parser(nm)
        f.add_argument("--task", required=True)
        f.add_argument("--regime", default="fast", choices=list(A.REGIMES))
        f.add_argument("--split", default="d0_0")
        f.add_argument("--out", default=None)
        f.add_argument("--hard-s", type=float, default=None)
        f.add_argument("--no-e3", action="store_true")
        f.add_argument("--host-key", default=None)
        f.add_argument("--gflops", type=float, default=None)
        f.add_argument("--config", default=None, choices=[None] + list(CONFIGS))
        f.add_argument("--cost", default=None, choices=[None, "clean", "cal"])
        f.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()
    (cmd_plan if a.cmd == "plan" else cmd_fit)(a)


if __name__ == "__main__":
    main()
