r"""Round 28 A: production corrections of the anytime runner (regression only). Wraps halmodel/anytime26.py.

anytime26 is frozen and is NOT changed. This module adds:
  - cost_key / CostModel28: cost calibration keyed by (family, kernel, landmark size bucket, solver, linear flag,
    host). The online factor of one key never changes the estimate of another key (no cross-member leak).
    An optional OFFLINE table (runs/r28_costcal.py) gives a static factor per key with a fixed back-off order.
  - AnytimeRunner28: the anytime26 loop with
      * keyed online observation (CostModel28.observe_action);
      * deadline accounting (state["budget"]): time per status, loop overhead, unused budget and why;
      * a bounded, PREDEFINED refinement ladder: refine = {aid: [Action, ...]} (at most MAX_RUNGS per aid). When an
        action fails the q84 start gate, the runner tries its listed rungs in order and runs the first one that
        passes the gate. No search: only listed actions run. One slot gives at most one column.
      * an optional bounded revisit pass (revisit=True): after the list, each slot that failed the gate is
        checked ONCE more (estimates may have changed). Never a new action.
      * no fill: the run ends at action exhaustion, saturation or the deadline (FULL included);
      * gates = {aid: fn(runner, action, now, est) -> GateDecision}: label-free pre-gate hook (E3 route gate).
      * needs = params["global_aid"]: the runner passes the committed member file of that aid (path + sha256) to
        the action (E8@2048 / E9@2048 global fallback); the child verifies the sha256.
  - model_from_dir: Model26 alias (prediction / export of a committed checkpoint).

API (stable for stream C):
  CostModel28(laws, host, online=True, offline=None)       .estimate(action, shape) .observe_action(a, shape, s, est)
  AnytimeRunner28(actions=..., data=..., store=..., regime=..., cost=CostModel28, executor=..., clock=..., shape=...,
                  refine=None, revisit=False, gates=None, **anytime26 kwargs).run() -> state
  state["budget"] (see _budget) and state["records"][i]["slot"] / ["rung"] / ["gate"].

Tests: runs/test_r28_runner.py. Report: report/round28_AD_runner.md.
"""
from __future__ import annotations

import dataclasses
import math
import os
import platform
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from halmodel import anytime26 as A

MAX_RUNGS = 3                     # refinement ladder: at most this many listed rungs per slot
CAP_SD_MIN = 0.5                  # cap = est x exp(2 max(sd, CAP_SD_MIN)): a tight clean sd (0.3) gave a 1.8x cap,
                                  # and one slow (shared-GPU) kernel fit was killed at 1.9x its estimate (r28 smoke)
ONLINE_CLIP = (0.25, 4.0)


# ================================================================================================= cost keys
def m_bucket(M, U=None) -> Optional[int]:
    """Landmark size bucket: nearest power of two (log2) of the effective landmark count min(M, U)."""
    if M is None:
        return None
    Me = int(M) if not U else min(int(M), int(U))
    return int(round(math.log2(max(1, Me))))


def host_id() -> str:
    """Host tag of the calibration key: R28_HOST env, else 'modal' inside Modal, else the node name."""
    if os.environ.get("R28_HOST"):
        return os.environ["R28_HOST"]
    if os.environ.get("MODAL_TASK_ID"):
        return "modal"
    return platform.node().lower() or "host"


def arm_type(arm) -> str:
    """Region type of a piecewise arm id without its landmark count: kmeans_shared2048_box -> kmeans_shared_box,
    kmeans_own4096 -> kmeans_own, quantile_feature -> quantile_feature."""
    import re
    a = str(arm)
    m = re.match(r"(kmeans_shared|kmeans_own)\d*(.*)$", a)
    return (m.group(1) + m.group(2)) if m else a


def cost_key(action: A.Action, shape: dict, host: str) -> tuple:
    """(family, kernel, M bucket, solver, linear flag, host). Label-free; reads the action params and the shape.
    kernel: the kernel member config id (each id is one kernel configuration); piecewise: region kind:member; E1 / E2 / E3: the member."""
    p = action.params or {}
    fam = action.family
    U = shape.get("U") or shape.get("n")
    if fam == "KERNEL":
        kernel = str(p.get("member"))
        M = p.get("M")
    elif fam.startswith("PIECEWISE"):
        kernel = f"{arm_type(p.get('arm', 'routed'))}:{p.get('member')}"
        M = (p.get("local") or {}).get("M", p.get("M"))
        U = None
    else:
        kernel = str(p.get("member") or p.get("law_name") or fam)
        M = p.get("M")
    solver = str(p.get("solver") or ("direct/pcg" if fam == "PAIRWISE" else "nys" if fam in (
        "KERNEL", "PIECEWISE", "PIECEWISE_SHARED") else "glm" if fam in ("LINEAR", "ADDITIVE") else "-"))
    linear = bool(p.get("linear", True))
    return (fam, kernel, m_bucket(M, U), solver, linear, host)


def key_str(k: tuple) -> str:
    return "|".join("-" if v is None else str(v) for v in k)


# ================================================================================================= cost model
class CostModel28(A.CostModel26):
    """CostModel26 with KEYED calibration.

    estimate = law x offline(key) x online(key)
      offline(key): static factor of the most specific cell in the offline table, back-off order
                    (fam, kernel, bucket, solver, linear, host) -> (fam, kernel, solver, linear, host) ->
                    (fam, solver, linear, host) -> (fam, host) -> 1. Fit off the clock (runs/r28_costcal.py).
      online(key):  geometric mean of measured / predicted of the FINISHED actions with the SAME full key,
                    clipped to [1/4, 4]. No other key contributes.
    observe(family, ...) of the base class is a no-op here: the family-level online factor is the r27 leak."""

    def __init__(self, laws: Dict[str, Callable], host: Optional[str] = None, online: bool = True,
                 offline: Optional[dict] = None):
        super().__init__(laws, online=online)
        self.host = host or host_id()
        self.offline = offline or {}
        self.kratios: Dict[str, List[float]] = {}

    def key(self, action, shape):
        return cost_key(action, shape, self.host)

    def offline_factor(self, k: tuple):
        fam, kernel, b, solver, lin, host = k
        for kk in ((fam, kernel, b, solver, lin, host), (fam, kernel, None, solver, lin, host),
                   (fam, None, None, solver, lin, host), (fam, None, None, None, None, host)):
            c = self.offline.get(key_str(kk))
            if c is not None:
                return float(c["factor"]), c.get("sd_log"), key_str(kk)
        return 1.0, None, None

    def estimate(self, action: A.Action, shape: dict) -> A.Estimate:
        saved, self.online = self.online, False        # base estimate: law (or fallback), no family factor
        try:
            e = A.CostModel26.estimate(self, action, shape)
        finally:
            self.online = saved
        self.log.pop()
        k = self.key(action, shape)
        ks = key_str(k)
        notes = []
        if e.source == "law":
            f, sd, cell = self.offline_factor(k)
            if cell is not None:
                e = A.Estimate(e.seconds * f, max(e.sd_log, float(sd)) if sd is not None else e.sd_log, "law",
                               f"offline {f:.3f} ({cell})")
                notes.append(e.reason)
            e.law_seconds = e.seconds                    # the online ratio compares with law x offline
            r = self.kratios.get(ks)
            if self.online and r:
                fo = float(np.clip(math.exp(float(np.mean(np.log(r)))), *ONLINE_CLIP))
                notes.append(f"online {fo:.3f} from {len(r)} action(s) of key {ks}")
                e = A.Estimate(e.law_seconds * fo, e.sd_log, "law*online", "; ".join(notes), law_seconds=e.law_seconds)
        self.log.append(dict(aid=action.aid, family=action.family, key=ks, seconds=round(e.seconds, 3), sd=e.sd_log,
                             source=e.source, reason=e.reason))
        return e

    def observe(self, family, measured, predicted, source):   # noqa: D401 - family level is disabled
        return None

    def observe_action(self, action: A.Action, shape: dict, measured: float, est: A.Estimate):
        if est.source.startswith("law") and A.valid_seconds(measured) and A.valid_seconds(est.law_seconds):
            self.kratios.setdefault(key_str(self.key(action, shape)), []).append(float(measured) / float(est.law_seconds))

    def online_table(self):
        return {k: dict(n=len(v), factor=float(np.clip(math.exp(float(np.mean(np.log(v)))), *ONLINE_CLIP)))
                for k, v in self.kratios.items()}


# ================================================================================================= gates
@dataclasses.dataclass
class GateDecision:
    admit: bool
    reason: str
    est: Optional[A.Estimate] = None        # replaces the cost-model estimate (e.g. E3 route law)
    params: Optional[dict] = None           # merged into the action params (e.g. E3 solver route)


# ================================================================================================= runner
class AnytimeRunner28(A.AnytimeRunner):
    """anytime26.AnytimeRunner with keyed cost observation, refinement ladder, revisit pass, gates, member
    dependencies and deadline accounting. Same commit / checkpoint / watchdog code (inherited)."""

    def __init__(self, *, refine: Optional[Dict[str, List[A.Action]]] = None, revisit: bool = False,
                 gates: Optional[Dict[str, Callable]] = None, max_rungs: int = MAX_RUNGS,
                 cap_sd_min: float = CAP_SD_MIN, **kw):
        super().__init__(**kw)
        self.cap_sd_min = float(cap_sd_min)
        self.refine = {k: list(v)[:max_rungs] for k, v in (refine or {}).items()}
        self.revisit = bool(revisit)
        self.gates = dict(gates or {})
        ids = [a.aid for a in self.actions] + [r.aid for v in self.refine.values() for r in v]
        if len(ids) != len(set(ids)):
            raise ValueError("action ids (list + refinement rungs) must be unique")
        self.state["refine"] = {k: [r.to_json() for r in v] for k, v in self.refine.items()}
        self.state["revisit"] = self.revisit

    # ------------------------------------------------------------------ one gate check
    def _gate(self, a: A.Action, now: float):
        """Returns (go, est, q, status, reason, action). status: None (go), skipped_soft, skipped_estimate,
        skipped_gate, skipped_ladder."""
        r = self.regime
        if a.ladder is not None:
            go, why = self._ladder_ok(a)
            if not go:
                return False, None, None, "skipped_ladder", why, a
        est = self.cost.estimate(a, self.shape)
        g = self.gates.get(a.aid)
        if g is not None:
            d = g(self, a, now, est)
            if d.params:
                a = dataclasses.replace(a, params=dict(a.params, **d.params))
            if d.est is not None:
                est = d.est
            if not d.admit:
                return False, est, est.q(r.z), "skipped_gate", d.reason, a
        q = est.q(r.z)
        if not a.protected:
            if now >= r.soft_at:
                return False, est, q, "skipped_soft", "after soft_at", a
            if now + q > r.stop_at:
                return False, est, q, "skipped_estimate", f"q84 {q:.1f} s > time left {r.stop_at - now:.1f} s", a
        return True, est, q, None, None, a

    def _resolve_needs(self, a: A.Action) -> A.Action:
        gid = (a.params or {}).get("global_aid")
        if gid and gid in self.state["members"]:
            m = self.state["members"][gid]
            p = dict(a.params, global_file=os.path.join(os.path.abspath(self.store.root), m["file"]),
                     global_sha256=m["sha256"])
            return dataclasses.replace(a, params=p)
        return a

    # ------------------------------------------------------------------ run one admitted action
    def _execute(self, a: A.Action, est, q, now, slot, rung, last_rmse, quiet, pass_no=1):
        r = self.regime
        cap = max(1.0, min(max(A.CAP_MIN_S, est.seconds * math.exp(2.0 * max(est.sd_log, self.cap_sd_min))),
                           r.stop_at - now))
        if a.protected:
            cap = max(1.0, r.stop_at - now)
        a_run = self._resolve_needs(a)
        self._wd_state["phase"] = f"run {a.aid}"
        res = self.ex.run(a_run, cap, self.clock)
        end = self.clock.now()
        rec = dict(aid=a.aid, family=a.family, slot=slot, rung=rung, pass_no=pass_no, status=res["status"], start_clock_s=round(now, 3),
                   end_clock_s=round(end, 3), seconds=round(res["seconds"], 3), est_s=round(est.seconds, 3),
                   q_s=round(q, 3), est_source=est.source, est_reason=est.reason, cap_s=round(cap, 3),
                   cost_key=key_str(self.cost.key(a, self.shape)) if hasattr(self.cost, "key") else a.family,
                   params=a_run.params)
        if res["status"] in ("killed_cap", "killed_deadline"):
            rec["kill"] = res.get("kill")
        if res["status"] == "error":
            rec["error"] = res.get("error")
        if res["status"] == "ok":
            bad = self._validate(res)
            if bad:
                rec.update(status="rejected", reason=bad)
            elif end > r.stop_at:
                rec.update(status="over_deadline")
            else:
                self._wd_state["phase"] = f"commit {a.aid}"
                t = time.perf_counter()
                rec["member"] = self.store.write_member(a.aid, res["model_bytes"])
                self.timers["member_write_s"] += time.perf_counter() - t
                self.state["members"][a.aid] = rec["member"]
                self.cols[f"oof__{a.aid}"] = res["oof"]
                if self.has_test and res.get("te") is not None:
                    self.cols[f"test__{a.aid}"] = res["te"]
                self.state["stack_members"].append(a.aid)
                rec["info"] = res.get("info", {})
                mp = (rec["info"] or {}).get("m_policy") or {}
                if (rec["info"] or {}).get("oom_halved") or (isinstance(mp, dict) and mp.get("oom_halved")):
                    rec["oom_halved"] = True             # the fitted M is below the listed rung (CUDA OOM halving)
                    rec["M_fit"] = (rec["info"] or {}).get("M")
                    self.log(f"[r28] WARNING {a.aid}: CUDA OOM halving, fitted M {rec['M_fit']}")
                rec["oof_member_rmse"] = A.rmse(self.y, res["oof"])
                si = self._refit_stack()
                rec["stack"] = dict(si, w=self.state["stack"]["w"])
                gain = None if last_rmse is None else (last_rmse - si["oof_rmse_crossfit"]) / last_rmse
                rec["stack_gain_rel"] = gain
                last_rmse = si["oof_rmse_crossfit"]
                self.state["arc"].append(dict(aid=a.aid, clock_s=round(self.clock.now(), 3),
                                              oof_rmse_crossfit=si["oof_rmse_crossfit"], gain=gain))
                quiet = quiet + 1 if (gain is not None and gain < (r.saturation or (0, 0))[1]) else 0
        # keyed online factor: every measured action wall (ok, or a cap kill as a lower bound is NOT used)
        if res["status"] == "ok" and hasattr(self.cost, "observe_action"):
            self.cost.observe_action(a, self.shape, res["seconds"], est)
        self._rec(**rec)
        self._wd_state["phase"] = f"commit-state {a.aid}"
        self._commit()
        self.log(f"[r28 {r.name}] {a.aid}: {rec['status']} {rec['seconds']:.1f} s (est {est.seconds:.0f}, "
                 f"{est.source}) clock {self.clock.now():.0f} s")
        return rec, last_rmse, quiet

    # ------------------------------------------------------------------ one slot (main action + its rungs)
    def _slot(self, a: A.Action, last_rmse, quiet, pass_no: int):
        """Try the slot action, then its listed rungs, in order. Returns (outcome, last_rmse, quiet).
        outcome: 'ran' (an action ran; any status), 'gated' (all failed the start gate), 'deadline'."""
        now = self.clock.now()
        if now >= self.regime.stop_at:
            self._rec(aid=a.aid, slot=a.aid, status="skipped_deadline", start_clock_s=round(now, 3), pass_no=pass_no)
            return "deadline", last_rmse, quiet
        for rung, cand in enumerate([a] + self.refine.get(a.aid, [])):
            now = self.clock.now()
            self._wd_state["phase"] = f"gate {cand.aid}"
            go, est, q, status, why, cand2 = self._gate(cand, now)
            if not go:
                rec = dict(aid=cand.aid, slot=a.aid, rung=rung, status=status, reason=why, start_clock_s=round(now, 3),
                           pass_no=pass_no, time_left_s=round(self.regime.stop_at - now, 3))
                if est is not None:
                    rec.update(est_s=round(est.seconds, 3), q_s=round(q, 3), est_source=est.source,
                               est_reason=est.reason)
                self._rec(**rec)
                if status in ("skipped_soft",):
                    return "gated", last_rmse, quiet           # late: no rung either (soft stop)
                continue
            rec, last_rmse, quiet = self._execute(cand2, est, q, now, a.aid, rung, last_rmse, quiet, pass_no)
            return "ran", last_rmse, quiet
        return "gated", last_rmse, quiet

    def _slot_done(self, a: A.Action) -> bool:
        ids = {a.aid} | {r.aid for r in self.refine.get(a.aid, [])}
        return any(x.get("aid") in ids and x["status"] in ("ok", "not_applicable") for x in self.state["records"]) \
            or any(x.get("slot") == a.aid and x.get("status") in ("ok", "not_applicable", "killed_cap", "error",
                                                                  "rejected", "over_deadline", "killed_deadline")
                   for x in self.state["records"])

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        import threading
        r = self.regime
        if self.use_watchdog:
            threading.Thread(target=self._watchdog, daemon=True).start()
        if self.state["seq"] < 0:
            self._commit()
        end_reason, quiet = "exhausted", 0
        last_rmse = self.state.get("stack_info", {}).get("oof_rmse_crossfit") if self.state.get("stack_info") else None
        gated: List[A.Action] = []
        stop = False
        for a in self.actions:
            if self._slot_done(a):
                continue
            out, last_rmse, quiet = self._slot(a, last_rmse, quiet, 1)
            if out == "deadline":
                end_reason = "deadline"
            elif out == "gated":
                gated.append(a)
            if r.saturation and quiet >= r.saturation[0]:
                end_reason, stop = "saturated", True
                break
        if self.revisit and not stop and end_reason != "deadline":
            for a in gated:                                  # bounded: each gated slot once, list order
                if self._slot_done(a) or self.clock.now() >= r.soft_at:
                    continue
                out, last_rmse, quiet = self._slot(a, last_rmse, quiet, 2)
                if out == "deadline":
                    end_reason = "deadline"
                    break
                if r.saturation and quiet >= r.saturation[0]:
                    end_reason = "saturated"
                    break
        self.state["budget"] = self._budget(end_reason)
        self._wd_state["phase"] = "final"
        self._commit(final=True, end_reason=end_reason)
        self._done_flag.set()
        return self.state

    # ------------------------------------------------------------------ deadline accounting
    def _budget(self, end_reason) -> dict:
        r = self.regime
        end = self.clock.now()
        by = {}
        for x in self.state["records"]:
            if "seconds" in x:
                by[x["status"]] = round(by.get(x["status"], 0.0) + float(x["seconds"]), 3)
        act = sum(by.values())
        gated = [x for x in self.state["records"] if str(x.get("status", "")).startswith("skipped")]
        unused = max(0.0, r.stop_at - end)
        if end_reason == "exhausted":
            why = ("list exhausted; " + (f"{len(gated)} gate skip(s) (estimate / soft / gate / ladder)" if gated
                                         else "every listed action ran")) + "; no fill (by design)"
        else:
            why = end_reason
        return dict(hard_s=r.hard_s, stop_at_s=r.stop_at, soft_at_s=r.soft_at, end_clock_s=round(end, 3),
                    used_s=round(end, 3), action_s_by_status=by, action_s=round(act, 3),
                    overhead_s=round(end - act, 3), unused_to_stop_s=round(unused, 3),
                    unused_share=round(unused / max(r.stop_at, 1e-9), 4), end_reason=end_reason, unused_reason=why,
                    n_gate_skips=len(gated), n_rungs_run=sum(1 for x in self.state["records"]
                                                             if x.get("rung") and "seconds" in x),
                    fill=False)


def model_from_dir(root: str) -> A.Model26:
    return A.Model26(root)


__all__ = ["CostModel28", "AnytimeRunner28", "GateDecision", "cost_key", "key_str", "m_bucket", "host_id",
           "MAX_RUNGS", "model_from_dir"]
