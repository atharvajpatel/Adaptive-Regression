"""Round 25 S1: a time-aware, parallel scheduler for the HAR Final fit under the TabArena fit budget.

The TabArena runner gives a system num_cpus, num_gpus, memory_limit (GB) and time_limit (s; 3600 by default,
benchmark/experiment/bundle.py DEFAULT_TIME_LIMIT). A fit that runs past time_limit scores as RF (default).
This module makes sure that a valid HAR Final stack exists before the deadline.

Parts.
1. Cost model (`CostModel`). It predicts the seconds, VRAM and RAM of each member from the task shape
   (n, d_enc, classes, problem type) and the hardware class. kernel members (Nystrom HAR E4 E5 E6 E7) use the
   operation-count law T = T0 + G [a n M d + b n p^2 + c P p^3 + e M^3]; the other families use a log-linear law
   in n, d_enc and the interaction order. Constants: runs/logs/r25/S1/costmodel.json (runs/r25S1_costfit.py).
2. DAG (`build_dag`). preprocess -> landmarks -> one node per member (nested OOF + refit inside) -> stack.
3. Planner (`plan`). Tiers (user spec, DECISIONS_user.md Round 25): core {E4 E5 E6 E7 E1} is mandatory;
   adaptive {E2, TAN, EQ, kernel-only *_t0}, then expensive {component HAR, HAL, HAR2, sparse ANOVA, fANOVA}.
   Inside a tier the order is gain / predicted cost. The gain comes from training-only pilots (gain_fn); without
   it all gains are 1 (cheapest first). A member is admitted while the simulated makespan, with a safety quantile
   on each cost, stays <= the target (2700 s of 3600 s). The hard deadline keeps a reserve for the final refit and
   the serialization. The plan is a pure function of (shape, hardware class, time_limit, candidate names, pilot
   gains). It never reads test data, task names, Lite results or the clock.
4. Simulator (`simulate`) and executor (`Executor`). Both use one start policy: nodes start in plan order when
   their resources are free (CPU threads, GPU job slots, VRAM, RAM). Each member has a fixed thread count from the
   plan, so the packing does not change its numerics. At the hard deadline the executor cancels the running
   members and stacks the members that finished. The stack columns always follow the plan order, never the
   completion order. Anytime: the executor re-stacks after each finished member, so a completed valid model
   always exists. Public API for the TabArena wrapper (P6) and the eligibility stream (A): `fit_anytime`,
   `MemberSpec`, `Budget`, `TaskShape`, `probe`; curves: `completion_curve`.

Equivalence.
- Tier 1 (same outputs): the order and the parallel packing of the members that run. A member gets the same
  inputs and the same thread count in every schedule, and the stack sees its columns in the plan order.
- Estimator change (deterministic): a budget skip in the plan. It depends only on (n, d_enc, n_unique, classes,
  problem type, hardware class, time_limit) and, when pilots are used, on the training-only pilot gains.
- Estimator change (not deterministic, safety net only): a runtime drop of a planned member at the deadline, or
  a late start that the soft gate refuses. The record marks each one. The safety margin keeps them rare.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

GB = 2.0 ** 30
HERE = os.path.dirname(os.path.abspath(__file__))
COSTMODEL_JSON = os.path.join(os.path.dirname(HERE), "runs", "logs", "r25", "S1", "costmodel.json")

NESTED_MAX_N = 20000           # plain CV above this n (v12 runner rule --plain-above 20000)
M_CAP = 4096                   # kernel member landmark cap used by the rule (v13 policy cap on <= 12 GB cards)
C_GAMMAS = {"E4": 11, "E5": 11, "E6": 9, "E7": 9}
C_S0 = {"E4": True, "E5": True, "E6": False, "E7": False}
CORE = ("E1", "E4", "E5", "E6", "E7")   # user spec (DECISIONS_user.md, Round 25): the core tier
CORE_ORDER = CORE                               # kept for callers; the start order is E1, then C by predicted cost
TARGET_S = 2700.0              # user spec: target 2700 s on L4-class hardware; hard limit = time_limit (3600)
FINALIZE_S = 60.0              # reserve for the final refit of the stack + serialization (user spec)
# Tiers (user spec). Inside the adaptive and expensive tiers the order is gain / cost, high first. The gain comes
# from training-only pilots or structural diagnostics (gain_fn); without them every member has gain 1.0, so the
# order is cheapest first. No task name and no Lite result enters the order.
TIER_RANK = {"core": 0, "adaptive": 1, "expensive": 2}

# Peak memory per member process (GB), from report/round24_audit_runtime.md section 2 (p95 or max of the records).
RSS_GB = {"KERNEL": 2.7, "E1": 4.1, "E2": 3.8, "E3": 1.9, "HAL": 4.6, "HAL_fm": 4.6, "HO_hal": 2.0, "HAR2": 2.9,
          "N_sanova3": 3.0, "N_s0_lin": 3.0, "fanova": 2.0, "T": 3.0}
VRAM_GB = {"E3": 3.3, "HAR2": 1.5, "fanova": 2.0}       # E3: direct solve <= 4 GB cap, PCG above (48 P^2 rule)
CUDA_CTX_GB = 0.4
PROC_START_S = 3.3             # child start per member (round 12 S4)
CUDA_INIT_S = 5.0
CPU_THREADS = 4                # every CPU member runs with 4 threads (the reference lease of all records)
GPU_HOST_THREADS = 2
GPU_ON_CPU = {"KERNEL": 4.0, "E3": 5.0, "HAR2": 5.0, "fanova": 5.0, "HAL": 5.0}  # 4-thread CPU / laptop GPU (audit 3.1)
THREAD_EXP = 0.85              # time ~ threads^-0.85 (round 12 S4: 2 -> 4 cores = 1.8x)


# ----------------------------------------------------------------------------------------------- names and laws
def family_of(name: str) -> str:
    if name in C_GAMMAS:
        return "KERNEL"
    if name in ("E1", "E2", "N_sanova3", "N_s0_lin"):
        return name
    if name in ("har_s1c_pc", "bs3_psc_pc"):
        return "E3"
    if name.startswith("HO_hal"):
        return "HO_hal"
    if name.startswith("HAL_hal"):
        return "HAL_fm"
    if name.startswith("hal_") or name == "monohal_free":
        return "HAL"
    if name.startswith("fanova"):
        return "fanova"
    if name.startswith("T_"):
        return "T"
    return "HAR2"              # HO_ HAR2, s0_lin / s0_wide / mix_tf nested, sanovaG_s0lin, sum1arbf


def tier_of(name: str) -> str:
    """core {E4 E5 E6 E7 E1}; adaptive {E2, TAN, EQ, kernel-only variants (*_t0)}; expensive {component
    HAR, HAL, HAR2, sparse ANOVA, fANOVA, and every other legacy member}."""
    if name in CORE:
        return "core"
    if name in ("E2", "TAN", "T_TAN", "EQ", "EQ2") or name.endswith("_t0"):
        return "adaptive"
    return "expensive"


def base_of(name: str) -> str:
    """Cost-law alias of a variant: E<k>_t0 -> E<k> (tau-0 refit, 0.86x), EQ / EQ2 -> E4 (+40-60 % of a kernel fit)."""
    if name.endswith("_t0") and name[:-3] in C_GAMMAS:
        return name[:-3]
    if name in ("EQ", "EQ2"):
        return "E4"
    if name == "TAN":
        return "T_TAN"
    return name


ALIAS_FACTOR = {"_t0": 0.86, "EQ": 1.0, "EQ2": 1.0}    # round24_audit_runtime.md section 6


def order_of(name: str) -> int:
    """Interaction order in a HAL / fanova name (m1 -> 1, m3 -> 3, mfull / full -> 4); 0 for other members."""
    for tok in name.replace("-", "_").split("_"):
        if tok in ("mfull", "full"):
            return 4
        if len(tok) == 2 and tok[0] == "m" and tok[1].isdigit():
            return int(tok[1])
        if tok.isdigit() and name.startswith("fanova"):
            return int(tok)
    return 0


def law_of(name: str) -> str:
    """Cost-law key: the family, with HAR2 split by member type (their costs differ by 10-50x)."""
    fam = family_of(name)
    if fam != "HAR2":
        return fam
    for tag in ("mix_tf", "s0_wide", "s0_lin", "sanovaG", "sum1arbf"):
        if tag in name:
            return "HAR2_" + tag
    return "HAR2"


def fam_x(name: str, n: int, d_enc: int, multiclass: bool):
    """Covariates of the log-linear law: log n, log d_enc, order, multiclass, smoothness s, log loss."""
    s_lvl = 0.0
    for tok in name.split("_"):
        if len(tok) == 2 and tok[0] == "s" and tok[1].isdigit():
            s_lvl = float(tok[1])
    return [math.log(n), math.log(max(1, d_enc)), float(order_of(name)), 1.0 if multiclass else 0.0, s_lvl,
            1.0 if name.endswith("_log") else 0.0]


def m_rule(n: int, cap: int = M_CAP) -> int:
    """Label-free landmark count for the cost rule: the upper bound of the v13 policy (exact up to the cap)."""
    return int(min(n, cap))


def c_features(n, M, d, nested, member):
    """Design row of the KERNEL law: [1, G n M d, G n p^2, G P p^3, G M^3] / 1e9."""
    p = M + d + 1
    G = C_GAMMAS[member]
    P = 15 if nested else 5
    return [1.0, G * n * M * d / 1e9, G * n * p * p / 1e9, G * P * p ** 3 / 1e9, G * M ** 3 / 1e9]


def vram13(M, d, s0=True, margin=0.75):
    """Peak VRAM (GB) of one kernel fit: halmodel/nys_mpolicy13.vram13 (copied; fit to 204 measured peaks)."""
    p = M + d + 1
    w = math.ceil(d / 64) if (s0 and d > 64) else 0
    var = (6.26 * 8 * p * p + 1.63 * 8 * M * M * w + 8.47 * 8 * 2048 * M) / GB
    if M > 4096 or (w and M > 1800):
        var *= 1.5
    return var + 0.41 + margin


# ----------------------------------------------------------------------------------------------- task and hardware
@dataclasses.dataclass(frozen=True)
class TaskShape:
    """What the rule may see: sizes and the problem type only (no labels, no name)."""
    n: int
    d_enc: int
    n_classes: int = 1
    problem_type: str = "regression"
    n_unique: Optional[int] = None   # unique training rows of X (label-free); D1: Nystrom = exact KRR at M >= U

    @property
    def m(self):
        """Landmark count of the cost rule: min(U, cap); U = n when n_unique is unknown."""
        return m_rule(self.n_unique if self.n_unique else self.n)

    @property
    def nested(self):
        return self.n <= NESTED_MAX_N

    @property
    def multiclass(self):
        return self.problem_type == "multiclass"


@dataclasses.dataclass(frozen=True)
class Hardware:
    """A hardware class. All fields are fixed per class, so the plan is deterministic on one class."""
    name: str
    n_gpu: int
    vram_gb: float               # usable per GPU
    num_cpus: int                # logical CPUs the runner grants
    ram_gb: float                # memory_limit
    gpu_factor: float = 1.0      # GPU member time / laptop RTX 5070 time (fp64-bound)
    cpu_thread_speed: float = 1.0  # speed of one thread vs one laptop thread (4-thread lease = reference)
    gpu_max_jobs: int = 2
    gpu_share2: float = 1.19     # total GPU throughput with 2 jobs (laptop measured 1.19-1.55x; 1.19 used)

    def cpu_slots(self, gpu_jobs: int) -> int:
        free = self.num_cpus - GPU_HOST_THREADS * gpu_jobs
        return max(1, free // CPU_THREADS)


PRESETS = {
    # laptop: RTX 5070 Laptop 12 GB (lease max 11.5 GB), Ryzen AI 9 465; TabArena-like grant of 8 threads
    "laptop5070": Hardware("laptop5070", 1, 10.5, 8, 22.0, gpu_factor=1.0, cpu_thread_speed=1.0, gpu_max_jobs=2),
    # L4 24 GB: fp64 at laptop speed (audit: wine E7 L4 121 s vs laptop 142 s); 8 vCPU host
    "l4": Hardware("l4", 1, 22.0, 8, 32.0, gpu_factor=1.0, cpu_thread_speed=1.0, gpu_max_jobs=2),
    # CPU-only 8 vCPU node (TabArena CPU class); GPU-type members run on the CPU
    "cpu8": Hardware("cpu8", 0, 0.0, 8, 32.0, cpu_thread_speed=1.0),
}
GPU_CLASSES = (("5070", "laptop5070"), ("L4", "l4"))


def probe(num_cpus=None, num_gpus=None, memory_limit=None, device_name=None, total_vram_gb=None) -> Hardware:
    """Map the runner budget and the device name to a hardware class. No timing: the class is deterministic.
    An unknown GPU gets the L4 constants (fp64 1:64 class) with its own VRAM."""
    cpus = int(num_cpus) if num_cpus else (os.cpu_count() or 8)
    ram = float(memory_limit) if memory_limit else 32.0
    if num_gpus is not None and int(num_gpus) == 0:
        return dataclasses.replace(PRESETS["cpu8"], name=f"cpu{cpus}", num_cpus=cpus, ram_gb=ram)
    if device_name is None:
        try:
            import torch
            if torch.cuda.is_available():
                device_name = torch.cuda.get_device_name(0)
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / GB
        except Exception:      # pragma: no cover - no torch
            device_name = None
    if not device_name:
        return dataclasses.replace(PRESETS["cpu8"], name=f"cpu{cpus}", num_cpus=cpus, ram_gb=ram)
    base = next((PRESETS[k] for tag, k in GPU_CLASSES if tag in device_name), PRESETS["l4"])
    vram = base.vram_gb if total_vram_gb is None else max(1.0, math.floor(total_vram_gb * 0.92 * 2) / 2)
    return dataclasses.replace(base, num_cpus=cpus, ram_gb=ram, vram_gb=vram)


# ----------------------------------------------------------------------------------------------- cost model
@dataclasses.dataclass
class MemberCost:
    name: str
    family: str
    device: str                  # "gpu" or "cpu" on this hardware
    threads: int
    seconds: float               # point prediction on this hardware (incl. process start)
    sd_log: float
    vram_gb: float
    ram_gb: float

    def q(self, z: float) -> float:
        """Planning cost: the point prediction times exp(z sd)."""
        return self.seconds * math.exp(z * self.sd_log)


class CostModel:
    def __init__(self, path: str = COSTMODEL_JSON, data: Optional[dict] = None):
        if data is None:
            with open(path) as f:
                data = json.load(f)
        self.d = data

    def ref_seconds(self, name: str, t: TaskShape):
        """Laptop-reference seconds (GPU members: laptop GPU; CPU members: 4-thread lease) and log sd."""
        b = base_of(name)
        if b != name:
            sec, sd = self.ref_seconds(b, t)
            f = ALIAS_FACTOR["_t0"] if name.endswith("_t0") else ALIAS_FACTOR.get(name, 1.0)
            return sec * f, sd
        fam = family_of(name)
        if fam == "KERNEL":
            k = self.d["c"][name]
            f = c_features(t.n, t.m, t.d_enc, t.nested, name)
            raw = max(1.0, sum(a * b for a, b in zip(f, k)))
            return raw * math.exp(self.d.get("c_bias_log", 0.0)), self.d["c_sd_log"]   # median-calibrated
        fm = self.d["fam"]["fam"].get(law_of(name)) or self.d["fam"]["fam"].get(fam)
        if fm is None:
            raise KeyError(f"no cost law for family {fam} ({name})")
        x = fam_x(name, t.n, t.d_enc, t.multiclass)
        c = fm["coef"]
        return math.exp(c[0] + sum(a * b for a, b in zip(c[1:], x))), fm["sd"]

    def device_of(self, name: str) -> str:
        name = base_of(name)
        fam = family_of(name)
        if fam == "KERNEL":
            return "gpu"
        if name == "monohal_free" or (fam == "HAR2" and not name.startswith("N_")):
            return "gpu"
        fm = self.d["fam"]["fam"].get(law_of(name)) or self.d["fam"]["fam"].get(fam, {})
        return fm.get("device", "cpu")

    def predict(self, name: str, t: TaskShape, hw: Hardware) -> MemberCost:
        fam = family_of(base_of(name))
        sec, sd = self.ref_seconds(name, t)
        dev = self.device_of(name)
        if dev == "gpu" and hw.n_gpu > 0:
            sec = sec * hw.gpu_factor + CUDA_INIT_S
            threads = GPU_HOST_THREADS
            if fam == "KERNEL":
                vram = vram13(t.m, t.d_enc, C_S0[base_of(name)])
            else:
                vram = VRAM_GB.get(fam, 1.0)
            vram += CUDA_CTX_GB
        else:
            if dev == "gpu":                       # GPU-type member on a CPU-only node
                sec = sec * GPU_ON_CPU.get(fam, 5.0)
            sec = sec / hw.cpu_thread_speed
            dev, threads, vram = "cpu", CPU_THREADS, 0.0
        ram = RSS_GB.get(fam, 3.0) + 8.0 * t.n * t.d_enc / GB
        return MemberCost(name, fam, dev, threads, sec + PROC_START_S, sd, vram, ram)


# ----------------------------------------------------------------------------------------------- DAG
@dataclasses.dataclass
class Node:
    name: str
    kind: str                    # prep | landmarks | member | stack
    deps: tuple
    cost: Optional[MemberCost] = None
    mandatory: bool = False
    phases: Optional[dict] = None


def prep_seconds(t: TaskShape) -> float:
    return 1.0 + 2e-7 * t.n * t.d_enc


def build_dag(t: TaskShape, members: Sequence[str], costs: Dict[str, MemberCost], phase_share=None) -> List[Node]:
    """preprocess -> landmarks (label-free unique rows / landmark rows, shared by the kernel members) -> members -> stack.
    The member node holds its nested OOF, inner grids and its refit (or fold mean); its phases are for the record."""
    nodes = [Node("prep", "prep", ()), Node("landmarks", "landmarks", ("prep",))]
    for m in members:
        fam = family_of(m)
        deps = ("landmarks",) if fam == "KERNEL" else ("prep",)
        ph = None
        if fam == "KERNEL" and phase_share:
            sh = phase_share["nested" if t.nested else "plain_cv"]
            ph = {k: round(v * costs[m].seconds, 2) for k, v in sh.items()}
        nodes.append(Node(m, "member", deps, costs[m], m in CORE, ph))
    nodes.append(Node("stack", "stack", tuple(members)))
    return nodes


# ----------------------------------------------------------------------------------------------- start policy + sim
class Pool:
    """Resource state shared by the simulator and the executor."""

    def __init__(self, hw: Hardware):
        self.hw = hw
        self.gpu_jobs = 0
        self.vram = 0.0
        self.cpu_jobs = 0
        self.ram = 0.0
        self.base_ram = 1.5

    def fits(self, c: MemberCost) -> bool:
        if self.ram + c.ram_gb + self.base_ram > self.hw.ram_gb + 1e-9 and (self.gpu_jobs + self.cpu_jobs) > 0:
            return False
        if c.device == "gpu":
            if self.gpu_jobs >= self.hw.gpu_max_jobs:
                return False
            if self.gpu_jobs > 0 and self.vram + c.vram_gb > self.hw.vram_gb + 1e-9:
                return False
            # the CPU slots must still hold the running CPU members
            return self.cpu_jobs <= self.hw.cpu_slots(self.gpu_jobs + 1)
        return self.cpu_jobs < self.hw.cpu_slots(self.gpu_jobs)

    def take(self, c: MemberCost, sign=1):
        if c.device == "gpu":
            self.gpu_jobs += sign
            self.vram += sign * c.vram_gb
        else:
            self.cpu_jobs += sign
        self.ram += sign * c.ram_gb

    def gpu_rate(self) -> float:
        """Progress rate of each running GPU job (processor sharing with a small total gain)."""
        k = self.gpu_jobs
        if k <= 1:
            return 1.0
        return min(self.hw.gpu_share2, 1.0 + 0.19 * (k - 1)) / k


def feasible_alone(c: MemberCost, hw: Hardware) -> bool:
    if c.ram_gb + 1.5 > hw.ram_gb:
        return False
    return c.device != "gpu" or c.vram_gb <= hw.vram_gb


def simulate(order: Sequence[str], costs: Dict[str, MemberCost], hw: Hardware, t_start: float = 0.0,
             durations: Optional[Dict[str, float]] = None, hard_deadline: Optional[float] = None,
             soft_gate_z: Optional[float] = None, mandatory=frozenset(), start_cutoff: Optional[float] = None):
    """Discrete-event run of the start policy. durations: true seconds (default = the costs' point values).
    soft_gate_z: an optional member does not start when now + its planning cost > hard_deadline.
    Returns dict name -> (start, end, status) with status done | cancelled | gated, and the makespan."""
    dur = {m: (durations or {}).get(m, costs[m].seconds) for m in order}
    pool = Pool(hw)
    now, pending, running, out = t_start, list(order), {}, {}
    while pending or running:
        # start nodes in plan order when they fit (first fit; the order is fixed by the plan)
        started = True
        while started:
            started = False
            for m in list(pending):
                c = costs[m]
                late = (start_cutoff is not None and now > start_cutoff) if start_cutoff is not None else (
                    soft_gate_z is not None and hard_deadline is not None and now + c.q(soft_gate_z) > hard_deadline)
                if m not in mandatory and late:
                    pending.remove(m)
                    out[m] = (now, now, "gated")
                    continue
                if pool.fits(c) or (not running and feasible_alone(c, hw)):
                    pool.take(c)
                    running[m] = [now, dur[m]]       # [start, remaining work in device-seconds]
                    pending.remove(m)
                    started = True
                    break
            if not running and pending and not started:   # nothing fits even alone: drop (memory)
                m = pending.pop(0)
                out[m] = (now, now, "memory")
                started = True
        if not running:
            break
        rate = {m: (pool.gpu_rate() if costs[m].device == "gpu" else 1.0) for m in running}
        dt, first = min((running[m][1] / rate[m], m) for m in running)
        if hard_deadline is not None and now + dt > hard_deadline:
            for m in running:
                out[m] = (running[m][0], hard_deadline, "cancelled")
            for m in pending:
                out[m] = (hard_deadline, hard_deadline, "gated")
            return out, hard_deadline
        now += dt
        for m in list(running):
            running[m][1] -= dt * rate[m]
            if running[m][1] <= 1e-9 or m == first:
                out[m] = (running[m][0], now, "done")
                pool.take(costs[m], -1)
                del running[m]
    makespan = max([e for _, e, s in out.values() if s == "done"] or [t_start])
    return out, makespan


# ----------------------------------------------------------------------------------------------- planner
@dataclasses.dataclass
class Plan:
    shape: TaskShape
    hw: Hardware
    time_limit: float
    budget: float                # seconds available for the member phase
    hard_deadline: float         # cancel point (from fit start)
    order: List[str]             # start order: core, then admitted optional members
    stack_order: List[str]       # stack column order (= order)
    skipped: Dict[str, str]      # name -> reason
    costs: Dict[str, MemberCost]
    makespan_q: float            # simulated makespan with planning costs
    makespan_point: float
    z: float
    agg: str = "member"
    args: dict = dataclasses.field(default_factory=dict, repr=False)
    gains: Dict[str, float] = dataclasses.field(default_factory=dict)
    mode: str = "plan"

    def to_json(self):
        return dict(shape=dataclasses.asdict(self.shape), hw=dataclasses.asdict(self.hw), time_limit=self.time_limit,
                    agg=self.agg,
                    budget=self.budget, hard_deadline=self.hard_deadline, order=self.order, skipped=self.skipped,
                    makespan_q=self.makespan_q, makespan_point=self.makespan_point, z=self.z, gains=self.gains,
                    mode=self.mode,
                    tiers={m: tier_of(m) for m in self.costs},
                    costs={k: dataclasses.asdict(v) for k, v in self.costs.items()})


def priority_key(name: str, cost: MemberCost, gain: float = 1.0):
    """Order of the non-core members: tier (adaptive before expensive), then gain / cost (high first), then name."""
    return (TIER_RANK[tier_of(name)], -gain / max(cost.seconds, 1e-9), name)


def rel_sd(costs: Sequence[MemberCost], rho: float = 0.5) -> float:
    """Relative sd of a sum of log-normal member costs with pairwise correlation rho (one task: errors share a
    task-level part). s_i = sqrt(exp(sd_i^2) - 1) is the relative sd of one member."""
    a = [c.seconds * math.sqrt(math.expm1(c.sd_log ** 2)) for c in costs]
    tot = sum(c.seconds for c in costs)
    if tot <= 0:
        return 0.0
    var = rho * sum(a) ** 2 + (1.0 - rho) * sum(x * x for x in a)
    return math.sqrt(var) / tot


def plan(shape: TaskShape, hw: Hardware, time_limit: float, candidates: Sequence[str], model: CostModel,
         z: float = 1.0, target_frac: float = TARGET_S / 3600.0, finalize_s: float = FINALIZE_S,
         agg: str = "member", rho: float = 0.5, gains: Optional[Dict[str, float]] = None,
         mode: str = "plan") -> Plan:
    """Deterministic plan. Inputs: task shape, hardware class, time limit, candidate names and (optional) gains
    from training-only pilots. No test data, no task name, no clock.
    Budget: the simulated makespan of the admitted members (each cost at its quantile exp(z sd) for agg "member";
    point makespan x (1 + z rel_sd) for agg "corr") must stay <= target_frac x time_limit (2700 s of 3600 s).
    Hard deadline: time_limit - finalize_s - stack time (cancel point; the reserve pays the final refit and the
    serialization).
    mode "plan": the deterministic budget admission above. mode "online" (stream D3 recommendation): every feasible
    member is admitted in the same order; at run time no non-core member starts after the target time and the hard
    deadline stops the running ones (the guard). Online skips depend on the clock: they are NOT deterministic."""
    cand = list(dict.fromkeys(candidates))
    gains = dict(gains or {})
    costs = {m: model.predict(m, shape, hw) for m in cand}
    t0 = prep_seconds(shape)
    stack_s = 2.0 + 0.5 * len(cand)
    budget = min(target_frac * time_limit, time_limit - finalize_s - stack_s)
    hard = time_limit - finalize_s - stack_s
    core = ["E1"] if "E1" in cand else []
    core += sorted((m for m in cand if m in CORE and m != "E1"), key=lambda m: (round(costs[m].seconds, 3), m))
    skipped = {}
    opt = [m for m in cand if m not in core]
    for m in list(opt):
        if not feasible_alone(costs[m], hw):
            skipped[m] = "memory"
            opt.remove(m)
        elif gains.get(m, 1.0) <= 0.0:
            skipped[m] = "no_gain"
            opt.remove(m)
    opt.sort(key=lambda m: priority_key(m, costs[m], gains.get(m, 1.0)))
    qcost = {m: dataclasses.replace(costs[m], seconds=costs[m].q(z)) for m in cand}

    def mk_q(order_):
        if agg == "member":
            return simulate(order_, qcost, hw, t_start=t0)[1]
        mk0 = simulate(order_, costs, hw, t_start=t0)[1]
        return t0 + (mk0 - t0) * (1.0 + z * rel_sd([costs[m] for m in order_], rho))
    order = list(core)
    mk = mk_q(order)
    for m in opt:
        trial = order + [m]
        mk2 = mk_q(trial)
        if mode == "online" or mk2 <= budget:
            order, mk = trial, mk2
        else:
            skipped[m] = "budget"
    _, mk_point = simulate(order, costs, hw, t_start=t0)
    p = Plan(shape, hw, float(time_limit), budget, hard, order, list(order), skipped, costs, mk, mk_point, z, agg)
    p.mode = mode
    p.args = dict(candidates=cand, model=model, z=z, target_frac=target_frac, finalize_s=finalize_s, agg=agg, rho=rho,
                  mode=mode)
    p.gains = gains
    return p


def replan(p: Plan, gains: Dict[str, float]) -> Plan:
    """The same plan with gains from the pilots (deterministic: a function of the training-only pilot results)."""
    a = dict(p.args)
    return plan(p.shape, p.hw, p.time_limit, a.pop("candidates"), a.pop("model"), gains=gains, **a)


# ----------------------------------------------------------------------------------------------- default pool
def default_pool(shape: TaskShape) -> List[str]:
    """A dataset-agnostic candidate list (no task name). The budget then prunes it. The legacy members follow
    the shape gates of the earlier rounds: E3 not on multiclass; N_ / HAL only at d_enc <= 40 (round 12 D rule)."""
    pool = list(CORE) + ["E2"]
    if shape.multiclass:
        return pool
    pool += ["har_s1c_pc", "bs3_psc_pc"]
    if shape.d_enc <= 40:
        pool += ["N_sanova3"]
        pool += ["HO_hal_s0_m1", "HO_hal_s1_m1", "HO_hal_s1_m2", "HO_hal_s0_m2",
                 "HO_mix_tf", "HO_s0_lin", "HO_s0_wide", "HO_sanovaG_s0lin"]
        pool += ["hal_s1_m2_squ" if shape.problem_type == "regression" else "hal_s1_m2_log"]
    else:
        pool += ["HAL_hal_s0_m2", "HAL_hal_s1_m2"]
    return pool


# ----------------------------------------------------------------------------------------------- executor
class Ctx:
    """What a member function gets: its fixed threads and device, and a cancel flag to poll."""

    def __init__(self, name, threads, device, cancel: threading.Event):
        self.name, self.threads, self.device, self.cancel = name, threads, device, cancel


class ThreadRunner:
    """Runs member functions in threads (tests and light members). Cancel sets the member's flag."""

    def __init__(self):
        self.jobs = {}

    def start(self, name, fn, ctx):
        box = {}

        def run():
            try:
                box["out"] = fn(ctx)
            except BaseException as e:   # noqa: BLE001 - a failed member is dropped, never fatal
                box["err"] = repr(e)
        th = threading.Thread(target=run, name=f"m_{name}", daemon=True)
        self.jobs[name] = (th, box, ctx)
        th.start()

    def poll(self, name):
        th, box, _ = self.jobs[name]
        if th.is_alive():
            return None
        return ("err", box["err"]) if "err" in box else ("ok", box.get("out"))

    def cancel(self, name):
        self.jobs[name][2].cancel.set()


def _proc_main(fn, payload, threads, q):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
        os.environ[k] = str(threads)
    try:
        try:
            import threadpoolctl
            threadpoolctl.threadpool_limits(threads)
        except Exception:
            pass
        q.put(("ok", fn(payload, threads)))
    except BaseException as e:   # noqa: BLE001
        q.put(("err", repr(e)))


class ProcessRunner:
    """Runs each member in its own spawned process with fixed threads (the real path). fn(payload, threads) must
    be a module-level function. Cancel terminates the process."""

    def __init__(self, payloads: Dict[str, object]):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.payloads = payloads
        self.jobs = {}

    def start(self, name, fn, ctx):
        q = self.ctx.Queue()
        p = self.ctx.Process(target=_proc_main, args=(fn, self.payloads.get(name), ctx.threads, q), daemon=True)
        p.start()
        self.jobs[name] = (p, q, [None])

    def poll(self, name):
        p, q, box = self.jobs[name]
        if box[0] is None:
            try:
                box[0] = q.get_nowait()
            except Exception:
                if not p.is_alive():
                    box[0] = ("err", f"exit {p.exitcode}")
        return box[0]

    def cancel(self, name):
        p = self.jobs[name][0]
        if p.is_alive():
            p.terminate()
            p.join(5)


@dataclasses.dataclass
class RunRecord:
    plan: dict
    events: Dict[str, dict]
    finished: List[str]
    dropped_runtime: List[str]   # planned members that did not finish (cancel / gate / error): non-deterministic
    stack_members: List[str]
    stack_fallback: bool
    wall_s: float
    checkpoints: List[dict] = dataclasses.field(default_factory=list)   # (time, members) of each kept model
    gains: Optional[Dict[str, float]] = None
    replanned: bool = False


class Executor:
    """Runs a plan in real time.

    stack_fn(cols: dict name -> member output, in plan order) -> model; fallback_fn() -> model (prior only).
    Anytime: after each finished member the executor re-stacks (checkpoint=True), so a completed valid model
    always exists. finalize_fn(model) (final refit + serialization) runs once at the end, inside the reserve.
    Pilots: when gain_fn is given, no non-core member starts before the pilot members (default: E1) finish;
    then gain_fn(pilot results) -> {name: gain} and the plan is re-made with these gains (replan). The barrier
    keeps the admission a function of the training data only, never of the clock."""

    def __init__(self, p: Plan, runner, clock: Callable[[], float] = time.monotonic, poll_s: float = 0.02,
                 soft_gate_z: Optional[float] = None, gain_fn: Optional[Callable] = None,
                 pilots: Sequence[str] = ("E1",), checkpoint: bool = True, keep_models: bool = False):
        self.p, self.runner, self.clock, self.poll_s = p, runner, clock, poll_s
        self.soft_gate_z = p.z if soft_gate_z is None else soft_gate_z
        self.gain_fn, self.pilots, self.checkpoint = gain_fn, tuple(m for m in pilots if m in p.order), checkpoint
        self.keep_models = keep_models     # quality-vs-compute curves: keep every checkpoint model

    def run(self, fns: Dict[str, Callable], stack_fn: Callable, fallback_fn: Callable, t_start=None,
            finalize_fn: Optional[Callable] = None):
        p, pool = self.p, Pool(self.p.hw)
        t0 = self.clock() if t_start is None else t_start
        hard = t0 + p.hard_deadline
        pending, running, ev, results = list(p.order), {}, {}, {}
        barrier = self.gain_fn is not None and bool(self.pilots)
        replanned, gains = False, None
        state = {"best": None, "n": -1}
        cps = []

        def restack():
            fin = [m for m in p.stack_order if m in results]
            if fin and len(fin) != state["n"]:
                state["best"], state["n"] = stack_fn({m: results[m] for m in fin}), len(fin)
                cps.append(dict(t=self.clock() - t0, members=fin, **({"model": state["best"]} if self.keep_models else {})))
        while pending or running:
            now = self.clock()
            changed = False
            for m in list(running):
                r = self.runner.poll(m)
                if r is not None:
                    pool.take(p.costs[m], -1)
                    del running[m]
                    ev[m].update(end=now - t0, status="done" if r[0] == "ok" else "error")
                    if r[0] == "ok":
                        results[m] = r[1]
                        changed = True
                    else:
                        ev[m]["error"] = r[1]
            if changed and self.checkpoint:
                restack()
            if barrier and all(m in ev and ev[m].get("status") for m in self.pilots):
                gains = dict(self.gain_fn({m: results[m] for m in self.pilots if m in results}) or {})
                fixed = [m for m in p.order if m in ev]
                q = replan(p, gains)
                q.order = fixed + [m for m in q.order if m not in fixed]
                q.stack_order = list(q.order)
                p, barrier, replanned = q, False, True
                pending = [m for m in p.order if m not in ev]
            if now >= hard:
                for m in list(running):
                    self.runner.cancel(m)
                    pool.take(p.costs[m], -1)
                    ev[m].update(end=now - t0, status="cancelled")
                    del running[m]
                for m in pending:
                    ev[m] = dict(start=None, end=None, status="gated")
                pending = []
                break
            started = True
            while started:
                started = False
                for m in list(pending):
                    c = p.costs[m]
                    if barrier and m not in CORE:
                        continue
                    late = ((now - t0) > p.budget) if p.mode == "online" else (
                        (now - t0) + c.q(self.soft_gate_z) > p.hard_deadline)
                    if m not in CORE and late:
                        pending.remove(m)
                        ev[m] = dict(start=None, end=None, status="gated")
                        continue
                    if pool.fits(c) or (not running and feasible_alone(c, p.hw)):
                        pool.take(c)
                        ctx = Ctx(m, c.threads, c.device, threading.Event())
                        self.runner.start(m, fns[m], ctx)
                        running[m] = ctx
                        ev[m] = dict(start=now - t0, device=c.device, threads=c.threads, pred_s=c.seconds)
                        pending.remove(m)
                        started = True
                        break
            if running:
                time.sleep(self.poll_s)
        finished = [m for m in p.stack_order if m in results]
        if state["n"] != len(finished):
            restack()
        fb = not finished
        model = fallback_fn() if fb else state["best"]
        if finalize_fn is not None:
            model = finalize_fn(model)
        rec = RunRecord(p.to_json(), ev, finished, [m for m in p.order if m not in results], finished, fb,
                        self.clock() - t0, cps, gains, replanned)
        return model, rec


# ----------------------------------------------------------------------------------------------- public API
@dataclasses.dataclass
class Budget:
    """The TabArena fit budget (ExternalSystemModel._fit_system arguments)."""
    time_limit: float = 3600.0
    num_cpus: Optional[int] = None
    num_gpus: Optional[int] = None
    memory_limit: Optional[float] = None      # GB


@dataclasses.dataclass
class MemberSpec:
    """One candidate member. fn(ctx) -> output (ThreadRunner) or fn(payload, threads) (ProcessRunner; module-level).
    Stream A (recipe25 eligibility) builds the list; the scheduler never adds or renames members."""
    name: str
    fn: Callable
    payload: object = None


def fit_anytime(specs: Sequence[MemberSpec], shape: TaskShape, budget: Budget, stack_fn: Callable,
                fallback_fn: Callable, finalize_fn: Optional[Callable] = None, hw: Optional[Hardware] = None,
                model: Optional[CostModel] = None, runner: str = "process", gain_fn: Optional[Callable] = None,
                z: float = 1.0, target_frac: float = TARGET_S / 3600.0, finalize_s: float = FINALIZE_S,
                t_start: Optional[float] = None, mode: str = "online"):
    """One call for the TabArena wrapper (P6): plan, run, checkpoint, finalize. Returns (model, RunRecord, Plan).
    t_start: the monotonic time when the timed fit began (pass it so preprocessing time counts)."""
    hw = hw or probe(budget.num_cpus, budget.num_gpus, budget.memory_limit)
    model = model or CostModel()
    p = plan(shape, hw, budget.time_limit, [s.name for s in specs], model, z=z, target_frac=target_frac,
             finalize_s=finalize_s, mode=mode)
    by = {s.name: s for s in specs}
    r = ProcessRunner({k: v.payload for k, v in by.items()}) if runner == "process" else ThreadRunner()
    ex = Executor(p, r, gain_fn=gain_fn)
    out, rec = ex.run({k: v.fn for k, v in by.items()}, stack_fn, fallback_fn, t_start=t_start,
                      finalize_fn=finalize_fn)
    return out, rec, p


def completion_curve(p: Plan, durations: Optional[Dict[str, float]] = None,
                     checkpoints: Sequence[float] = (300, 900, 1800, 2700, 3600)) -> Dict[float, List[str]]:
    """Members finished by each checkpoint (seconds) under the start policy: the x axis of the quality-versus-
    compute curve. With true durations it is the realized curve; without, the predicted one."""
    out, _ = simulate(p.order, p.costs, p.hw, t_start=prep_seconds(p.shape), durations=durations,
                      hard_deadline=p.hard_deadline, soft_gate_z=p.z, mandatory=frozenset(CORE),
                      start_cutoff=p.budget if p.mode == "online" else None)
    return {c: [m for m in p.stack_order if out[m][2] == "done" and out[m][1] <= c] for c in checkpoints}


# ----------------------------------------------------------------------------------------------- demo member
def demo_member(payload, threads):
    """Module-level member for ProcessRunner tests: a deterministic ridge fit (numpy) plus an optional sleep."""
    import numpy as np
    X, y, lam, sleep_s = payload
    if sleep_s:
        time.sleep(sleep_s)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return X @ np.linalg.solve(A, X.T @ y)
