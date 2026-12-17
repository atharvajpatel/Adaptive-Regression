r"""Round 28 D1: hardware-specific E3 runtime + memory gate (runner layer; no E3 fit in this round).

Inputs (label-free): n (rows), P (max basis size over the 6 fits; r27_e3policy.action_policy probe), d_enc, the
VRAM lease, the available host RAM, the measured FP64 throughput of the device (hostbench, cached per host), and the
time left on the regime clock.

Laws (W = n P^2 + P^3; F = measured FP64 GEMM GFLOP/s of the device that runs E3):
  direct:  t50 = k_d W / F + 30 s.                        k_d fit on 2 points (houses d0_0, n 9 173, P 7 874):
             laptop RTX 5070 4 142 s (S1, GPU shared)  and  Modal L4 974 s (S2 Full, commit gap)
           k_d = geometric mean of the two point values; sd_log = max(0.8, spread) (wide: 2 points, one shared GPU).
  pcg:     t50 = 4.42 x E3 fam law (S1 PCG factor) x (F_laptop / F)^0.5.
           Points: laptop 2 788 s (P1b) and 2 485 s under a 1.5 GB lease (S2). sd_log 1.0 (wide; host scaling assumed).
Route: among the FEASIBLE routes, the one with the smaller predicted q50 wall (not "fits in memory, so direct"):
  direct feasible: direct_peak_gb(n, P) <= 0.85 (VRAM lease - 0.5) and the X'WX design fits host RAM;
  pcg feasible:    P <= 10 000.
Admission: d_enc <= 40 and n <= 15 000 (size gate), cheap piecewise arms done (order rule), and q84 of the chosen route
<= time left. Otherwise E3 is skipped with the reason.
Throughput: hostbench() runs a ~1 s FP64 GEMM microbench on the device and caches GFLOP/s in
runs/logs/r28/A/hostbench.json under "<host>|<device name>". Reference values of the calibration hosts are fixed
below (L4: datasheet-class prior, not measured here; laptop GPU: measured when the GPU is free, prior before).
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BENCH_JSON = os.path.join(HERE, "logs", "r28", "A", "hostbench.json")
E3_MAX_DENC, E3_MAX_N, PCG_MAX_P = 40, 15000, 10000
RESERVE_GB, MARGIN = 0.5, 0.85
B_S = 30.0
PCG_FACTOR = 4.42
# calibration points (houses d0_0, E3 har_s1c_pc, comp_maxiter 10)
N_REF, P_REF = 9173, 7874
POINTS_DIRECT = [dict(host="laptop_rtx5070", wall_s=4142.35, note="S1 P2a, GPU shared with S2/S3 (upper bound)"),
                 dict(host="modal_l4", wall_s=974.0, note="S2 Full houses commit gap seq 12->13 (approximate)")]
POINTS_PCG = [dict(host="laptop_rtx5070", wall_s=2788.0, note="P1b PCG"),
              dict(host="laptop_rtx5070", wall_s=2485.0, note="S2 houses Standard b, 1.5 GB lease")]
# FP64 GEMM GFLOP/s priors of the calibration hosts. L4: AD104 FP64 = FP32 / 64 ~ 0.47 TFLOPS (datasheet class, not
# measured). Laptop: replaced by the cached measurement of this host when it exists (key "laptop_rtx5070").
F_PRIOR = {"modal_l4": 470.0, "laptop_rtx5070": 300.0, "cpu": 200.0}
SD_DIRECT_MIN, SD_PCG = 0.8, 1.0


# ================================================================================================= microbench
def device_name(device):
    if device == "cpu":
        return f"cpu:{platform.processor() or 'cpu'}"
    import torch
    return f"cuda:{torch.cuda.get_device_name(0)}"


def _bench(device, n=1536, reps=5):
    if device == "cpu":
        import numpy as np
        a = np.random.default_rng(0).standard_normal((n, n))
        a @ a
        t = time.perf_counter()
        for _ in range(reps):
            a @ a
        dt = (time.perf_counter() - t) / reps
    else:
        import torch
        a = torch.randn(n, n, dtype=torch.float64, device="cuda")
        a @ a
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            a @ a
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / reps
    return 2.0 * n ** 3 / dt / 1e9


def hostbench(device="cuda", host=None, path=BENCH_JSON, refresh=False, alias=None):
    """FP64 GEMM GFLOP/s of the device, cached per host and device. alias: also store under this calibration key."""
    host = host or platform.node().lower()
    key = f"{host}|{device_name(device)}"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if key in cache and not refresh:
        return cache[key]["gflops"]
    if device != "cpu" and os.path.exists(os.path.join(HERE, "logs", "r28", "GPU_TIMING.lock")):
        raise RuntimeError("GPU_TIMING.lock present: no CUDA microbench")
    g = max(_bench(device) for _ in range(3))
    cache[key] = dict(gflops=round(g, 2), time=time.strftime("%Y-%m-%d %H:%M:%S"), device=device)
    if alias:
        cache[alias] = dict(cache[key], alias_of=key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(cache, open(path, "w"), indent=1)
    return g


def ref_gflops(host_key, path=BENCH_JSON):
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if host_key in cache:
        return float(cache[host_key]["gflops"]), "measured"
    return float(F_PRIOR[host_key]), "prior"


# ================================================================================================= laws
def W_of(n, P):
    return float(n) * P * P + float(P) ** 3


def direct_coef(path=BENCH_JSON):
    """k_d per point = (wall - b) F / W; geometric mean; sd_log = max(SD_DIRECT_MIN, |log k1 - log k2|)."""
    ks, src = [], []
    for p in POINTS_DIRECT:
        F, s = ref_gflops(p["host"], path)
        ks.append((p["wall_s"] - B_S) * F / W_of(N_REF, P_REF))
        src.append(f"{p['host']} F {F:.0f} ({s})")
    lk = [math.log(k) for k in ks]
    k = math.exp(sum(lk) / len(lk))
    sd = max(SD_DIRECT_MIN, abs(lk[0] - lk[1]))
    return dict(k=k, sd_log=sd, k_points=ks, sources=src)


def predict_direct(n, P, F, path=BENCH_JSON, host_key=None):
    """host_key = a calibration host ("laptop_rtx5070", "modal_l4"): that host's own point k is used (hardware-
    specific); any other host: the pooled k. F is the measured throughput of the device that runs E3."""
    c = direct_coef(path)
    k = c["k"]
    for p, kp in zip(POINTS_DIRECT, c["k_points"]):
        if host_key == p["host"]:
            k = kp
    return k * W_of(n, P) / F + B_S, c["sd_log"]


def predict_pcg(law_q50_s, F, path=BENCH_JSON):
    F_lap, _ = ref_gflops("laptop_rtx5070", path)
    return PCG_FACTOR * float(law_q50_s) * (F_lap / F) ** 0.5, SD_PCG


def host_ram_ok(n, P, ram_avail_gb):
    """Dense design n x P fp64 (+ one copy) must fit in the available host RAM."""
    return 2 * 8.0 * n * P / 2 ** 30 <= 0.8 * ram_avail_gb


# ================================================================================================= gate
def e3_gate28(n, d_enc, P, vram_gb, ram_avail_gb, gflops, time_left_s, law_q50_s, routed_pending=False, z=1.0,
              path=BENCH_JSON, host_key=None):
    """Pure function. Returns dict(admit, route, q50_s, q84_s, sd_log, candidates, reason, policy)."""
    from halmodel import comp_fast as CF
    out = dict(admit=False, route=None, q50_s=None, q84_s=None, sd_log=None, candidates={}, n=int(n), P=int(P),
               d_enc=int(d_enc), vram_gb=float(vram_gb), ram_avail_gb=float(ram_avail_gb), gflops=float(gflops),
               time_left_s=float(time_left_s), host_key=host_key)
    if d_enc > E3_MAX_DENC or n > E3_MAX_N:
        return dict(out, reason="size gate (d_enc > 40 or n > 15 000)")
    if routed_pending:
        return dict(out, reason="wait: cheap piecewise members first")
    mem = max(0.0, float(vram_gb) - RESERVE_GB)
    cand = {}
    peak = CF.direct_peak_gb(int(n), int(P))
    if peak <= MARGIN * mem and host_ram_ok(n, P, ram_avail_gb):
        q50, sd = predict_direct(n, P, gflops, path, host_key)
        cand["direct"] = dict(q50_s=q50, sd_log=sd, q84_s=q50 * math.exp(z * sd), peak_gb=peak)
    if P <= PCG_MAX_P:
        q50, sd = predict_pcg(law_q50_s, gflops, path)
        cand["pcg"] = dict(q50_s=q50, sd_log=sd, q84_s=q50 * math.exp(z * sd))
    out["candidates"] = cand
    if not cand:
        return dict(out, reason=f"no feasible route (direct peak {peak:.2f} GB > {MARGIN} x {mem:.2f} GB, P > {PCG_MAX_P})")
    route = min(cand, key=lambda r: (cand[r]["q50_s"], r))
    c = cand[route]
    ok = c["q84_s"] <= time_left_s
    pol = dict(solver=route)
    if route == "direct":
        s, dgb, hc = CF.choose_solver(int(n), int(P), mem, margin=MARGIN)
        pol.update(direct_gb=float(dgb), hcache_gb=float(hc))
    else:
        pol.update(direct_gb=0.0, hcache_gb=CF.fast_budget_gb(int(n), int(P), float(vram_gb)) if mem > 0 else 0.0)
    pol.update(mem_gb=mem, peak_gb=float(peak), n=int(n), P=int(P), vram_gb=float(vram_gb), margin=MARGIN,
               reserve_gb=RESERVE_GB, gate="r28")
    return dict(out, admit=ok, route=route, q50_s=c["q50_s"], q84_s=c["q84_s"], sd_log=c["sd_log"], policy=pol,
                reason=f"{route}: smaller predicted wall" + ("" if ok else "; q84 does not fit the time left"))


def make_runner_gate(P, d_enc, n, vram_gb, ram_avail_gb, gflops, routed_ids=(), host_key=None):
    """anytime28 gate hook for the E3 action: (runner, action, now, est) -> GateDecision. est = the E3 fam law
    estimate (its seconds are the law q50). The piecewise arms in routed_ids must be finished or skipped first."""
    from halmodel import anytime26 as A
    from halmodel import anytime28 as B

    def gate(runner, a, now, est):
        recs = runner.state["records"]
        pending = [r for r in routed_ids if not any(x.get("aid") == r or x.get("slot") == r for x in recs)]
        d = e3_gate28(n, d_enc, P, vram_gb, ram_avail_gb, gflops, runner.regime.stop_at - now,
                      est.law_seconds or est.seconds, routed_pending=bool(pending), z=runner.regime.z,
                      host_key=host_key)
        if d["route"] is None:
            return B.GateDecision(False, d["reason"])
        e = A.Estimate(d["q50_s"], d["sd_log"], "law", f"r28 E3 gate route {d['route']}", law_seconds=d["q50_s"])
        return B.GateDecision(bool(d["admit"]), d["reason"], est=e, params=dict(solver=d["route"], e3_policy=d["policy"]))
    return gate


def act_e3_28(data, a):
    """r26_common.act_e3 with the route fixed by the r28 gate (params e3_policy). The frozen act_e3 calls
    r27_e3policy.action_policy; here that call returns the gate policy (no file is changed)."""
    import r26_common as C
    import r27_e3policy as VP
    pol = dict(a["params"]["e3_policy"])
    orig = VP.action_policy
    VP.action_policy = lambda X, foldid, vram_gb=None: dict(pol)
    try:
        return C.act_e3(data, a)
    finally:
        VP.action_policy = orig


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    alias = sys.argv[2] if len(sys.argv) > 2 else None
    print(dev, hostbench(dev, alias=alias, refresh=True), "GFLOP/s fp64")
    print(json.dumps(direct_coef(), indent=1))
