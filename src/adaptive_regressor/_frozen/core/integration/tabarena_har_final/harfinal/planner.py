"""Deadline guard for the HAR Final fit (the hook that the round-25 S1 anytime scheduler replaces later).

Contract of a planner (any object with these methods works; HARFinalPipeline(planner=...) takes it):
  order(shape)                     -> list of member names, in stack-column order (fixed; never completion order)
  admit(name, shape, elapsed)      -> (bool, dict): start this member now? The dict is logged.
  record(name, seconds, shape)     -> None: a member finished; the planner may recalibrate.
The planner sees only the task shape (n, d, classes, problem type, device) and the clock. It never sees labels,
scores, column names or a dataset name.

DeadlinePlanner (this file) is the simple guard of P6:
- Budget: time_limit x (1 - margin) minus a reserve for the stack fit and the TabArena overhead.
- Order: E1 first (cheap fallback; always runs when it fits), then the kernel core in v16 weight-per-GPU-hour order
  (E7, E6, E4, E5; halmodel/sched25.CORE_ORDER), then E2 (only when d_clean <= 40, the v16 rule).
- Admission: a member starts only when elapsed + safety x estimate <= budget. The estimate is the S1 cost law
  (snapshot below), times a running calibration factor (geometric mean of measured / predicted of the members that
  finished in this fit). Before any member of a family finished, safety = exp(sd_log) (about 2.4 for C).
- A member that started is not stopped (members run in this process). The S1 executor (child processes, cancel at
  the hard deadline) is the planned replacement.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------------------------- cost snapshot
# Snapshot of runs/logs/r25/S1/costmodel.json (round 25 S1, fitted on the laptop RTX 5070 records; read 2026-11-30).
# KERNEL law (laptop GPU seconds): T = sum_i k_i * f_i, f = [1, G n M d, G n p^2, G P p^3, G M^3] / 1e9, p = M + d + 1,
# G = gamma count, P = 15 nested / 5 plain; then x exp(c_bias_log). Log sd 0.87.
C_LAW = {
    "E4": [13.255264970993546, 1.6188735599475255, 0.0004901852929892922, 1.6060953416681927e-14, 0.3957964988465147],
    "E5": [13.042619607699217, 1.7620225030995298, 0.0019491544730868293, 0.005645385588206175, 0.31463942563023717],
    "E6": [17.51732208699321, 0.2989590117040271, 0.01116328626099512, 0.012305725271866292, 0.029386416676550287],
    "E7": [15.592239600496187, 0.1986773442331343, 0.0070864585085613566, 0.007141441400901221, 0.18131245747160593],
}
C_BIAS_LOG = -0.31029083275273206
C_SD_LOG = 0.8703470970316621
C_GAMMAS = {"E4": 11, "E5": 11, "E6": 9, "E7": 9}
# Log-linear law (4-thread CPU seconds): log T = c0 + c . [log n, log d, order, multiclass, s, log-loss flag].
FAM_LAW = {
    "E2": ([-3.539359474297411, 0.8090950917099781, 0.3696282152668979, 0.6814426488909332, 3.0555721120769523,
               -0.416001681642319, -0.37997799173152796], 1.1488079249564547),
    "E1": ([-5.166583506008196, 0.5969401732552239, 0.5470305240397235, 0.6814426488909332, 1.4727169317406774,
               -0.416001681642319, -0.37997799173152796], 0.7850532751566435),
}
M_CAP = 4096
NESTED_MAX_N = 20000
PILOT_FACTOR = 1.25          # pick_M pilot fit (plain, M 1024) on top of the member fit; measured share, round 12
GPU_ON_CPU = 4.0             # not used for C (no CPU path); kept for the S1 hook
CORE_C = ("E7", "E6", "E4", "E5")


@dataclasses.dataclass(frozen=True)
class TaskShape:
    """What the planner may see: sizes and the problem type only (no labels, no names)."""
    n: int
    d_enc: int
    d_clean: int
    n_classes: int
    problem_type: str
    gpu: bool

    @property
    def nested(self) -> bool:
        return self.n <= NESTED_MAX_N


def c_seconds(name: str, s: TaskShape) -> float:
    M = min(s.n, M_CAP)
    d = s.d_enc
    p = M + d + 1
    G = C_GAMMAS[name]
    P = 15 if s.nested else 5
    f = [1.0, G * s.n * M * d / 1e9, G * s.n * p * p / 1e9, G * P * p ** 3 / 1e9, G * M ** 3 / 1e9]
    raw = max(1.0, sum(a * b for a, b in zip(f, C_LAW[name])))
    k = max(1, s.n_classes) if s.problem_type == "multiclass" else 1
    # multiclass: the Gram blocks carry K right-hand sides; the select phase does not grow with K (one eigh).
    return raw * math.exp(C_BIAS_LOG) * PILOT_FACTOR * (1.0 + 0.05 * (k - 1))


def fam_seconds(name: str, s: TaskShape) -> Tuple[float, float]:
    c, sd = FAM_LAW[name]
    x = [math.log(max(2, s.n)), math.log(max(1, s.d_enc)), 0.0, 1.0 if s.problem_type == "multiclass" else 0.0,
         0.0, 0.0]
    return math.exp(c[0] + sum(a * b for a, b in zip(c[1:], x))), sd


def estimate(name: str, s: TaskShape) -> Tuple[float, float]:
    """(seconds, log sd) of one member on this shape (laptop reference hardware)."""
    if name in C_LAW:
        return c_seconds(name, s), C_SD_LOG
    return fam_seconds(name, s)


class DeadlinePlanner:
    def __init__(self, time_limit: Optional[float], margin: float = 0.08, reserve_s: float = 20.0,
                 calibrated_safety: float = 1.5, members: Optional[List[str]] = None):
        self.time_limit = None if time_limit is None else float(time_limit)
        self.margin, self.reserve_s, self.calibrated_safety = margin, reserve_s, calibrated_safety
        self.members = members
        self.ratio: Dict[str, List[float]] = {}       # family -> measured / predicted

    @property
    def budget(self) -> float:
        if self.time_limit is None:
            return math.inf
        # reserve: stack fit + TabArena overhead; at most 10 % of a short budget (quickstart: 30 s)
        return self.time_limit * (1.0 - self.margin) - min(self.reserve_s, 0.1 * self.time_limit)

    def order(self, s: TaskShape) -> List[str]:
        names = list(self.members) if self.members is not None else ["E1", *CORE_C, "E2"]
        out = []
        for nm in names:
            if nm in C_LAW and not s.gpu:
                continue                                # no CPU path for the Nystrom kernel members
            if nm == "E2" and s.d_clean > 40:
                continue                                # v16 size rule
            out.append(nm)
        return out

    @staticmethod
    def _fam(name: str) -> str:
        return "KERNEL" if name in C_LAW else name

    def admit(self, name: str, s: TaskShape, elapsed: float) -> Tuple[bool, dict]:
        est, sd = estimate(name, s)
        r = self.ratio.get(self._fam(name))
        if r:
            f = math.exp(sum(math.log(x) for x in r) / len(r))
            est_c, safety = est * f, self.calibrated_safety
        else:
            est_c, safety = est, math.exp(sd)
        need = elapsed + safety * est_c
        ok = need <= self.budget
        return ok, dict(estimate_s=round(est_c, 2), safety=round(safety, 2), need_s=round(need, 2),
                        budget_s=None if math.isinf(self.budget) else round(self.budget, 2),
                        elapsed_s=round(elapsed, 2))

    def record(self, name: str, seconds: float, s: TaskShape) -> None:
        est0, _ = estimate(name, s)
        if est0 > 0 and seconds > 0:
            self.ratio.setdefault(self._fam(name), []).append(seconds / est0)
