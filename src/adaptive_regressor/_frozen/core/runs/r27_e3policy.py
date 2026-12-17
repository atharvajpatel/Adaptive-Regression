r"""Round 27 S1 (P2a): E3 (comp_fast har_s1c_pc) solver policy, basis-size probe and E3 cost gate. Runner layer only.

Why: runs/r26_common.act_e3 passed engine_kw direct_gb = 1.0. The engine need test (8 (n P + 3 P^2) bytes <= direct_gb)
then sent every E3 fit with P above about 2 800 to the PCG. On houses (P 7 874) the PCG took 1 713-2 788 s, and on
a 2 000-row smoke it differed from the exact direct solve by 0.04 SD of y (report/round26_P1b_validation.md, 8.3).

Policy (e3_solver_policy):
  mem = LEASE_VRAM_GB - RESERVE_GB (CUDA context and allocator reserve).
  route = comp_fast.choose_solver(n, P, mem, margin 0.85): direct when direct_peak_gb(n, P) <= 0.85 mem.
  direct: engine_kw solver "direct", direct_gb = need x 1.01 (choose_solver value); hcache_gb = the cache budget that
          choose_solver leaves inside the margin (k whole P^2 entries, k <= 6).
  pcg:    engine_kw solver "pcg", direct_gb 0; hcache_gb = comp_fast.fast_budget_gb (the old rule).
  n = the rows of the largest fit (the full dev-train X); P = the MAXIMUM basis size over the 6 fits of the action
  (5 outer folds + full). P is not monotone in n (measured: diamonds full X P 5 488, outer fold 6 215), so every
  fit is probed (about 1 s each). One route serves the whole action (action_policy).

Gate (e3_gate): label-free; see the docstring. Pure function (unit tests: runs/test_r27S1.py).
No frozen engine file is changed (halmodel/comp_fast.py, comp_wrapper.py, primal_ga2m_core.py are only called).
"""
from __future__ import annotations

import json
import math
import os

RESERVE_GB = 0.5
MARGIN = 0.85
E3_MAX_DENC, E3_MAX_N = 40, 15000
PCG_MAX_P = 10000
PCG_FACTOR = 4.42                 # houses calibration of the old S1 E3 law (P1b v1_cost_recal.json; P <= about 8 000)
PCG_SD_LOG = 1.14                 # q84 = q50 x exp(sd)
DIRECT_LAW_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "r27", "S1", "e3_direct_law.json")
# direct-route law: t = a * (n P^2 + P^3) / 1e12 + b (6 fits of one action are inside a; the json overrides it)
DIRECT_LAW_PRIOR = dict(a=None, b=30.0, sd_log=0.7, note="prior: no calibration (gate uses the PCG law x 1)")


def lease_vram_gb(default=4.0):
    try:
        return float(os.environ.get("LEASE_VRAM_GB", default) or default)
    except ValueError:
        return float(default)


def e3_solver_policy(n, P, vram_gb, reserve_gb=RESERVE_GB, margin=MARGIN):
    """Route and engine options of one E3 action. n, P: rows and basis size of the largest fit. vram_gb: the lease."""
    from halmodel import comp_fast as CF
    mem = max(0.0, float(vram_gb) - float(reserve_gb))
    peak = CF.direct_peak_gb(int(n), int(P))
    solver, direct_gb, hc = CF.choose_solver(int(n), int(P), mem, margin=margin) if mem > 0 else ("pcg", 0.0, 0.0)
    if solver == "direct":
        hcache = float(hc)
    else:
        hcache = CF.fast_budget_gb(int(n), int(P), float(vram_gb)) if mem > 0 else 0.0
    return dict(solver=solver, direct_gb=float(direct_gb), hcache_gb=float(hcache), mem_gb=mem, peak_gb=float(peak),
                need_gb=8.0 * (n * P + 3.0 * P * P) / 2 ** 30, n=int(n), P=int(P), vram_gb=float(vram_gb),
                margin=margin, reserve_gb=reserve_gb)


def probe_basis_P(X, config="har_s1c_pc", device="cpu"):
    """Basis size P of the E3 engine on the training X (label-free): the engine steps before the CV search
    (prep, marginals, components, setup). Seconds; no solve."""
    import numpy as np
    from halmodel import comp_fast as CF
    m = CF.make_member_fast(config, "regression", device=device, cache_gb=0.4, comp_maxiter=1, n_probe=0, seed=0,
                            verbose=False)
    Xp = m._prep_fit(X)
    eng = CF.build_engine_fast(config, len(Xp), fast_opts={}, seed=0, device=device, cache_gb=0.4, comp_maxiter=1,
                               n_probe=0, verbose=False, schedule=m.schedule)
    eng.task_ = "regression"
    eng._build_marginals(Xp.reset_index(drop=True))
    comps = eng._components(eng.triples if isinstance(eng.triples, (list, tuple)) else None)
    eng._setup(comps)
    P = int(eng.P_)
    del eng, m, np
    return P


def action_policy(X, foldid, vram_gb=None):
    """One route for the 6 fits of a E3 action: n = all rows, P = max over the outer-fold fits and the full fit."""
    import numpy as np
    vram_gb = lease_vram_gb() if vram_gb is None else vram_gb
    Ps = [probe_basis_P(X)]
    for v in np.unique(foldid):
        Ps.append(probe_basis_P(X[np.asarray(foldid) != v].reset_index(drop=True)))
    pol = e3_solver_policy(len(X), max(Ps), vram_gb)
    pol["P_fits"] = [int(p) for p in Ps]
    return pol


def load_direct_law(path=DIRECT_LAW_JSON):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return dict(DIRECT_LAW_PRIOR)


def direct_q50_s(n, P, law=None):
    law = law or load_direct_law()
    if law.get("a") is None:
        return None
    return float(law["a"]) * (float(n) * P * P + float(P) ** 3) / 1e12 + float(law.get("b", 0.0))


def e3_gate(n, d_enc, P, vram_gb, time_left_s, law_q50_s, routed_pending=False, direct_law=None):
    """E3 admission (label-free). Returns dict(admit, route, q84_s, reason).
    1. size gate: d_enc <= 40 and n <= 15 000 (else not eligible);
    2. order: E3 waits while a cheap piecewise (region) member (E10 / E11, E8@2048 / E9@2048) of the same regime is still pending;
    3. route by e3_solver_policy;
       direct: q84 = direct law q50 x exp(sd) (no calibrated law yet: the PCG estimate, i.e. no speedup assumed);
       pcg:    only when P <= 10 000; q84 = 4.42 x law_q50_s x exp(1.14) (law_q50_s = the old S1 E3 law estimate);
    4. admit when q84 <= time_left_s."""
    if d_enc > E3_MAX_DENC or n > E3_MAX_N:
        return dict(admit=False, route=None, q84_s=None, reason="size gate (d_enc > 40 or n > 15 000)")
    if routed_pending:
        return dict(admit=False, route=None, q84_s=None, reason="wait: cheap piecewise members first")
    pol = e3_solver_policy(n, P, vram_gb)
    pcg_q84 = PCG_FACTOR * float(law_q50_s) * math.exp(PCG_SD_LOG)
    if pol["solver"] == "direct":
        law = direct_law or load_direct_law()
        q50 = direct_q50_s(n, P, law)
        q84 = pcg_q84 if q50 is None else q50 * math.exp(float(law.get("sd_log", 0.7)))
        ok = q84 <= time_left_s
        return dict(admit=ok, route="direct", q84_s=q84, policy=pol,
                    reason="direct fits the lease" + ("" if ok else "; q84 does not fit the time left"))
    if P > PCG_MAX_P:
        return dict(admit=False, route="pcg", q84_s=pcg_q84, policy=pol, reason="pcg route and P > 10 000")
    ok = pcg_q84 <= time_left_s
    return dict(admit=ok, route="pcg", q84_s=pcg_q84, policy=pol,
                reason="pcg, P <= 10 000" + ("" if ok else "; q84 does not fit the time left"))
