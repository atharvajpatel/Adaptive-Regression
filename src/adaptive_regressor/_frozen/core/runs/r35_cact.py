r"""R35: fit hook of the production kernel action (kcache path + reserved-VRAM gate). No engine file is edited.

How it plugs in. The production kernel action is r28_actions.act_c28. When the env var R28_SOLVE_HOOK is set at build
time, act_c28 wraps the fit in the context hook(params). runs/r35_har.py sets R28_SOLVE_HOOK = "r35_cact:hook" and
R35_TASK = <task>. The context replaces halmodel.har_nys_port.port_fit in the child process for this fit only.

kcache (exact; PREREG section 3: "allowed only because it is bitwise equal; record it").
  For a (task, member, rung M) in the WHITELIST only, port_fit -> r34d_gpu_ab.port_fit_gpu with the t1 options
  (kcache_gb 2.0, kcache_device "auto", nosync, prune). The whitelist = the gpu_ab rows (runs/logs/r34d/gpu_ab/
  std*.jsonl) with the same choices and OOF / wk / wl / wc max relative difference 0.0 at these settings
  (frozen file runs/logs/r35/kcache_whitelist.json; r35_har.py whitelist). Other fits use the engine port_fit.
  When solve28 is installed for the fit (precheck risk), the engine port_fit runs (that pair is not checked).
Reserved-VRAM gate for KERNEL@8192 (rungs M > 4096). Predicted reserved peak = 1.53 x (vram_peak_gb(M, d, gg) + kcache
  device terms) (gpu_ab tables.md section 4). Above 0.9 x LEASE_VRAM_GB the rung is SKIPPED (NotApplicable, exit 3).
  It is never halved: a CUDA OOM at M > 4096 also gives NotApplicable, so the CMember OOM-halving loop does not run
  for these rungs. d = the raw column count (lower bound of the encoded width; recorded). The Standard list has no
  rung > 4096, so the gate is armed but is not expected to fire in R35.
Every decision is written to the child log (one "r35_cact" JSON line per port_fit call).
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WHITELIST = os.path.join(HERE, "logs", "r35", "kcache_whitelist.json")
KC_OPTS = dict(kcache_gb=2.0, kcache_device="cpu", nosync=True, prune=True)    # gpu_ab "t1", cache in host RAM
KC_MAX_M = 4096              # lead 2026-12-04 ~19:40: t1 path for every kernel fit with M <= 4096 (no t1g)
GATE_FACTOR = 1.53            # measured reserved / (estimate + kcache terms), gpu_ab tables.md section 4
GATE_FRAC = 0.9
BIG_M = 4096


def whitelist():
    if not os.path.exists(WHITELIST):
        return set()
    return {(r["task"], r["member"], int(r["M"])) for r in json.load(open(WHITELIST))["rows"]}


def vram_gate(n, d, M, kcache):
    """Admission of a rung M > 4096. Returns a dict with the decision and the numbers."""
    from halmodel.har_nys_port import vram_peak_gb
    from harfinal.members import C_GRAM_GB
    cap = float(os.environ.get("LEASE_VRAM_GB") or 0)
    p = M + d + 1
    gg = max(1, min(16, int(C_GRAM_GB * 2 ** 30 // (5 * p * p * 8))))
    est = vram_peak_gb(M, d, gg=gg)
    extra = 0.0                   # the kcache is in host RAM: no device term (lead rule: 1.53 x vram_peak_gb)
    pred = GATE_FACTOR * (est + extra)
    admit = cap > 0 and pred <= GATE_FRAC * cap
    return dict(M=M, d_raw=d, n=n, gg=gg, est_gb=round(est, 3), kcache_terms_gb=round(extra, 3),
                pred_reserved_gb=round(pred, 3), cap_gb=cap, limit_gb=round(GATE_FRAC * cap, 3), admit=bool(admit))


def _record(r):
    """One JSON line per port_fit call: child log + R35_CACT_LOG (the run directory, set by r35_har.py)."""
    line = json.dumps(dict(r, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid()), default=str)
    print("r35_cact", line, flush=True)
    p = os.environ.get("R35_CACT_LOG")
    if p:
        with open(p, "a") as fh:
            fh.write(line + chr(10))


@contextlib.contextmanager
def hook(params):
    """Context for one kernel fit (act_c28 enters it around r26_common.act_c)."""
    from halmodel import anytime26 as A
    from halmodel import har_nys_port as H
    task = os.environ.get("R35_TASK", "")
    member, M = params.get("member"), int(params.get("M", 0))
    # Lead directive (2026-12-04 ~19:40, from gpu_ab tables.md): t1 is bitwise exact in every gpu_ab row, so the
    # t1 path is used for every kernel fit with M <= 4096. The whitelist file keeps the evidence rows; r35_check.py adds a
    # bitwise check of this hook on a d3 subsample of each task that has no gpu_ab row.
    if os.environ.get("R35_KC_RULE", "all") == "whitelist":
        wl = (task, member, M) in whitelist()
    else:
        wl = M <= KC_MAX_M
    orig, solve0 = H.port_fit, H._solve
    rec = dict(task=task, member=member, M_rung=M, whitelisted=wl)

    def port_fit_r35(m, X, y, foldid, **kw):
        import torch
        s28 = H._solve is not solve0                      # solve28 installed for this fit
        use_kc = wl and not s28
        r = dict(rec, kcache=use_kc, solve28=s28, M_fit=int(getattr(m, "M", 0) or 0), n=len(y))
        if M > BIG_M:
            g = vram_gate(len(y), int(X.shape[1]), int(getattr(m, "M", M) or M), use_kc)
            r["gate"] = g
            if not g["admit"]:
                _record(r)
                raise A.NotApplicable(f"reserved-VRAM gate: skip {member}@{M} (pred {g['pred_reserved_gb']} GB > "
                                      f"{g['limit_gb']} GB); not halved")
        t0 = time.perf_counter()
        try:
            if use_kc:
                import r34d_gpu_ab as RG
                res = RG.port_fit_gpu(m, X, y, foldid, **kw, **KC_OPTS)
                m.__dict__.pop("_r34d_maps", None)        # cached maps are not part of the frozen predict state
                r["kcache_info"] = res["info"].get("r34d")
            else:
                res = orig(m, X, y, foldid, **kw)
        except torch.cuda.OutOfMemoryError:
            if M > BIG_M:                                 # skip the rung; never the OOM-halving loop
                r["oom"] = True
                _record(r)
                raise A.NotApplicable(f"CUDA OOM at {member}@{M}: rung skipped, not halved")
            raise
        r["port_fit_s"] = round(time.perf_counter() - t0, 3)
        r["timing"] = res["info"].get("timing")
        _record(r)
        return res

    H.port_fit = port_fit_r35
    try:
        yield rec
    finally:
        H.port_fit = orig
