r"""Round 32 D: runner cost-factor fixes (regression only). Wraps halmodel/anytime28.py (frozen; not changed).

Changes against anytime28 + the R30-G cost mode upd30:
  1. CostModel32: estimate = base law (r27_anytime.make_cost, no factor) x key factor x host factor x online(key).
     Key factor table: runs/logs/r32/D/costfit32.json (runs/r32D_costfit.py; logged laptop walls of R28-C + R30-G).
     Keys: LINEAR (E1), ADDITIVE (E2), KERNEL@M (512..4096), KERNEL@big:<member> (M > 4096),
     PIECEWISE_SHARED@M (E8 / E9), PIECEWISE_FEATURE@M (E10 / E11; family PIECEWISE), PIECEWISE_OWN (E13 / E14).
     So the E10 / E11 factor is keyed by M (PIECEWISE_FEATURE@1024 0.46, @2048 0.68) and E1 uses its measured
     factor.
     A key with fewer than MIN_N rows backs off to its family pool (same rule as the LOO fit).
  2. Host-speed factor h (GPU families KERNEL / PIECEWISE / PIECEWISE_SHARED):
       h_dlin  = exp(HOST_BETA x clip(log(E1 wall / E1 estimate), HOST_CLIP)), set when E1 ends. E1
                 always runs first; its wall is mostly process spawn + imports, so it follows the host load.
                 HOST_BETA is fitted on the logged runs (regression of the run mean GPU residual on the E1
                 residual; leave-one-run-out tested).
       h_probe = clip((ref / probe) / PROBE_DEADBAND, 1, PROBE_MAX): CPU fp64 GEMM microbench at process start
                 (r28_e3gate._bench, the hostbench code) against a quiet-host reference for the same thread count
                 (runs/logs/r32/D/hostbench32.json). One-sided guard with a dead band: it is NOT fitted (no logged
                 run has a probe value); it acts only when the host is clearly slower than the reference.
     h = h_dlin x h_probe for GPU families; h_probe only for the other families.
  3. AnytimeRunner32: cap-fit start gate. A non-protected action starts only when
       now + est x exp(2 x max(sd, gate_sd_min)) <= stop_at,
     in addition to the anytime28 q84 / soft / ladder / pre-gates. Status "skipped_capfit" (then the slot tries its
     listed rungs, as for the q84 gate). gate_sd_min: GATE_SD_MIN (0.25) for list actions; per-aid override
     (gate_sd_min_by_aid; e.g. 0.5 for the extended-Standard appended actions = the R30-G S3 rule). The kill cap
     stays the anytime28 rule min(est x exp(2 max(sd, 0.5)), time left).
     The gate value 0.25 was chosen by an offline replay of the 24 logged Fast runs (runs/r32D_replay.py; rule fixed
     before the replay: 0 replay kills, then the most planned-M actions).

Tests: runs/test_r32D.py. Report: report/round32_D_standard.md.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Optional

from halmodel import anytime26 as A
from halmodel import anytime28 as B

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(HERE, "runs", "logs", "r32", "D", "costfit32.json")
HOSTBENCH = os.path.join(HERE, "runs", "logs", "r32", "D", "hostbench32.json")
GPU_FAMILIES = ("KERNEL", "PIECEWISE", "PIECEWISE_SHARED")
HOST_BETA = 0.197                 # runs/r32D_costfit.py host analysis (LOO beta 0.197 +- 0.008)
HOST_CLIP = (-0.5, 0.7)
PROBE_DEADBAND = 1.15
PROBE_MAX = 1.5
GATE_SD_MIN = 0.25
SD_DEFAULT = 0.5


def kkey(family: str, p: dict) -> str:
    """r32 cost key (label-free). Same rule as runs/r32D_costfit.kkey."""
    M = int(p.get("M", 0) or 0)
    if family == "KERNEL":
        return f"KERNEL@{M}" if M <= 4096 else f"KERNEL@big:{p.get('member')}"
    if family == "PIECEWISE_SHARED":
        return f"PIECEWISE_SHARED@{M}"
    if family == "PIECEWISE":
        return "PIECEWISE_OWN" if str(p.get("arm", "")).startswith("kmeans_own") else f"PIECEWISE_FEATURE@{M}"
    return family


def family_of_key(k: str) -> str:
    return k.split("@")[0].split(":")[0]


def load_table(path: str = TABLE) -> dict:
    t = json.load(open(path))
    return dict(table=t["table"], min_n=int(t.get("min_n", 3)), overrides=t.get("overrides", {}))


def lookup(tab: dict, key: str):
    """(factor, sd_log, source cell). overrides (explicit, documented) > key with n >= min_n > family pool > 1."""
    ov = tab.get("overrides", {}).get(key)
    if ov is not None:
        return float(ov["factor"]), float(ov["sd_log"]), f"override:{key}"
    t, mn = tab["table"], tab["min_n"]
    c = t.get(key)
    if c is not None and c["n"] >= mn:
        return float(c["factor"]), float(c["sd_log"]), key
    fk = f"{family_of_key(key)}:*"
    c2 = t.get(fk)
    if c2 is not None:
        return float(c2["factor"]), float(max(c2["sd_log"], c["sd_log"] if c else 0.0)), fk
    return 1.0, SD_DEFAULT, None


# ================================================================================================= host probe
def probe_cpu(reps: int = 3) -> dict:
    """CPU fp64 GEMM GFLOP/s (r28_e3gate._bench, best of reps) + wall of the probe. Parent process; < 2 s."""
    import r28_e3gate as G
    t = time.perf_counter()
    g = max(G._bench("cpu") for _ in range(reps))
    return dict(gflops=round(float(g), 2), probe_s=round(time.perf_counter() - t, 3),
                threads=int(os.environ.get("OMP_NUM_THREADS") or os.environ.get("LEASE_THREADS") or 0))


def probe_ref(threads: int, path: str = HOSTBENCH) -> Optional[float]:
    if not os.path.exists(path):
        return None
    c = json.load(open(path)).get(f"cpu{threads}")
    return None if c is None else float(c["gflops"])


def h_probe_of(ref: Optional[float], meas: Optional[float]) -> float:
    if not ref or not meas or meas <= 0:
        return 1.0
    return float(min(PROBE_MAX, max(1.0, (ref / meas) / PROBE_DEADBAND)))


def h_dlin_of(measured: float, est: float) -> float:
    if not A.valid_seconds(measured) or not A.valid_seconds(est):
        return 1.0
    r = min(HOST_CLIP[1], max(HOST_CLIP[0], math.log(measured / est)))
    return float(math.exp(HOST_BETA * r))


# ================================================================================================= cost model
class CostModel32(B.CostModel28):
    """CostModel28 (keyed online factor, no cross-key leak) on base laws x r32 key factor x host factor."""

    def __init__(self, base_laws: Dict, table: Optional[dict] = None, host: Optional[str] = None, online: bool = True,
                 h_probe: float = 1.0):
        self.tab = table or load_table()
        self.base_laws = dict(base_laws)
        self.h_probe = float(h_probe)
        self.h_dlin = 1.0
        laws = {f: self._mk(f) for f in base_laws}
        super().__init__(laws, host=host, online=online, offline=None)

    def host_factor(self, family: str) -> float:
        return self.h_probe * (self.h_dlin if family in GPU_FAMILIES else 1.0)

    def static(self, family: str, p: dict, sh: dict):
        """(seconds without host factor, sd_log, cell) of one action."""
        f, sd, cell = lookup(self.tab, kkey(family, p))
        return self.base_laws[family](p, sh)[0] * f, sd, cell

    def _mk(self, fam):
        def g(p, sh):
            s, sd, _ = self.static(fam, p, sh)
            return s * self.host_factor(fam), sd
        return g

    def set_dlin(self, measured: float, est_static: float) -> float:
        self.h_dlin = h_dlin_of(measured, est_static)
        return self.h_dlin

    def describe(self) -> dict:
        return dict(h_probe=self.h_probe, h_dlin=self.h_dlin, host_beta=HOST_BETA, host_clip=HOST_CLIP,
                    probe_deadband=PROBE_DEADBAND, probe_max=PROBE_MAX)


# ================================================================================================= runner
class AnytimeRunner32(B.AnytimeRunner28):
    """AnytimeRunner28 + cap-fit start gate + E1 host factor update. Same commit / checkpoint / watchdog code."""

    def __init__(self, *, gate_sd_min: float = GATE_SD_MIN, gate_sd_min_by_aid: Optional[Dict[str, float]] = None,
                 host_info: Optional[dict] = None, **kw):
        super().__init__(**kw)
        self.gate_sd_min = float(gate_sd_min)
        self.gate_sd_min_by_aid = dict(gate_sd_min_by_aid or {})
        self.state["runner32"] = dict(gate_sd_min=self.gate_sd_min, gate_sd_min_by_aid=self.gate_sd_min_by_aid,
                                      host=dict(host_info or {}), cost=self.cost.describe()
                                      if hasattr(self.cost, "describe") else None)

    def capfit_bound(self, a: A.Action, est: A.Estimate) -> float:
        m = self.gate_sd_min_by_aid.get(a.aid, self.gate_sd_min)
        return est.seconds * math.exp(2.0 * max(est.sd_log, m))

    def _gate(self, a: A.Action, now: float):
        go, est, q, status, why, a2 = super()._gate(a, now)
        if not go or a2.protected or est is None:
            return go, est, q, status, why, a2
        bound = self.capfit_bound(a2, est)
        left = self.regime.stop_at - now
        if bound > left:
            return False, est, q, "skipped_capfit", f"cap-fit: {bound:.1f} s > time left {left:.1f} s", a2
        return go, est, q, status, why, a2

    def _execute(self, a, est, q, now, slot, rung, last_rmse, quiet, pass_no=1):
        rec, last_rmse, quiet = super()._execute(a, est, q, now, slot, rung, last_rmse, quiet, pass_no)
        if a.aid == "E1" and rec.get("status") == "ok" and isinstance(self.cost, CostModel32):
            try:                                         # the law can fail (estimate then used the fallback): keep h 1
                s_static, _, _ = self.cost.static("LINEAR", a.params, self.shape)
            except Exception as ex:                      # noqa: BLE001
                self.log(f"[r32] E1 static estimate failed ({ex!r}): h_dlin stays {self.cost.h_dlin:.3f}")
                return rec, last_rmse, quiet
            h = self.cost.set_dlin(float(rec["seconds"]), s_static)
            self.state["runner32"]["cost"] = self.cost.describe()
            self.state["runner32"]["dlin"] = dict(wall=rec["seconds"], est_static=round(s_static, 3), h_dlin=round(h, 4))
            self.log(f"[r32] host factor from E1: wall {rec['seconds']:.2f} s / est {s_static:.2f} s -> h_dlin {h:.3f}"
                     f" (h_probe {self.cost.h_probe:.3f})")
        return rec, last_rmse, quiet


__all__ = ["CostModel32", "AnytimeRunner32", "kkey", "lookup", "load_table", "probe_cpu", "probe_ref",
           "h_probe_of", "h_dlin_of", "GATE_SD_MIN", "HOST_BETA"]
