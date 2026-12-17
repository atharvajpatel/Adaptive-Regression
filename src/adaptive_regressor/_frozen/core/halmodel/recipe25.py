r"""Round 25 stream A: one name-free candidate-generation and eligibility recipe for HAR Final.

Mandate: runs/logs/r10/DECISIONS_user.md "Round 25 direction" (stream A). Report: report/round25_A.md.

What this module does.
- profile(X, meta): a label-free profile of the TRAINING rows (X and the dtypes only). No y. No task name.
- candidates(prof, ...): the candidate list for one task. Each entry has a rule id, a mode (add / replace / rung),
  a mechanistic reason, the predicted cost (halmodel/sched25.py cost model) and the budget admission (sched25.plan).
- Selection rules (they use training labels, training rows only): ladder_next (landmark ladder), accept_replace
  (discrete replace rule), edge_rule (E7 bandwidth-edge extension with a permuted-label guard), grouped_folds
  (inner folds grouped by the exact X row).
A rule makes a candidate ELIGIBLE. It does not adopt it. "add" candidates go to the existing nested-OOF stack
(fit_stack_v14 / fit_stack_mk; not changed). "replace" and "rung" candidates are adopted only by accept_replace on
the nested training OOF. The v16 members stay in the pool as controls.

Rules (constants in CONST; fixed on 2026-11-30 BEFORE the 51-task table and BEFORE any replay; see the overfit note).
  R_PRES  presence-bit block -> TAN, S0LOG (add; regression and classification).
          All of: >= PRES_MIN columns are numeric-dtype two-valued columns (not nominal dtype); they are >= PRES_SHARE of
          the non-constant columns; median minority share <= PRES_DENS; coefficient of variation of the per-row count
          of minority bits >= PRES_ROWCV.
          Mechanism: Tanimoto and the S0 log-kernel divide by the bit count of the rows. They differ from the match
          kernels E4 / E7 / EQ only when the bit count varies over rows. If every column is one-hot nominal, the
          bit count is constant and E7 = EQ already (report/round25_D1.md X5), so nothing new is added.
  R_EQ    lossy code of a high-cardinality nominal -> EQ (add).
          A nominal-dtype column with > HC_LEVELS training levels, and the production C preprocessing
          (Preprocessor(high_card="frequency")) codes it with a lossy code: (a) it reads the levels as numbers
          (an arbitrary order; D1 X9), or (b) its frequency share code merges levels (levels / distinct shares
          > COLLIDE; D1 X8). Mechanism: then EQ is not in the span of the kernel members on that column.
          This replaces the v17 T1 share threshold 0.5 (it acted as a name rule: it selected Amazon only).
  R_LOWD  low-d full-ANOVA structure -> fanova_2..full, N_sanova3, sanovaG (expensive tier, gain prior LOWD_GAIN).
          d_enc <= LOWD_D (all triples enumerable: C(10, 3) = 120, the sparse-ANOVA triple cap). Not on multiclass.
          The budget planner still decides if they fit (runtime-aware eligibility).
  FIRE_E2  additive smooth main effects -> E2 (add; regression only).
          >= 1 numeric column with > 10 distinct training values (E2 on two-valued columns is an unpenalized
          affine part only, D1 X4) and the number of such columns <= DADD_DCONT (round 12 D rule d <= 40).
          Binary E2 stays rejected (B6 credit_card; do-not-reopen).
  FIRE_E8_E11  landmark ladder for E4 / E7 -> rung candidates E<k>@M (rung; replace if accepted).
          Rungs LADDER = 512 .. 8192 (16384 dropped: fp64 memory wall). Label-free part: a rung above the v16 M is
          eligible only if U (unique preprocessed training rows) > the v16 M (else Nystrom = exact KRR, D1 X1: a
          no-op), M <= U, the rung fits the VRAM of the hardware class, and the planner admits its cost.
          Label part (ladder_next): climb one rung only if the last measured doubling gained >= R_MIN in nested
          training-OOF loss AND the predicted next gain (RHO x last gain) is >= R_MIN (so the last gain must be
          >= R_MIN / RHO = 1 %) AND that predicted gain per 1000 predicted seconds is >= KAPPA (as coded at freeze).
          A rung with failed numerics is rejected and the ladder stops at the last good rung.
  R_EDGE  E7 bandwidth edge -> E7W (replace if accepted).
          (EG1) the E7 choice is at an h or c edge with CV slope >= EDGE_SLOPE on the production RANDOM inner folds;
          (EG2) the real slope > the slope of each of N_NULL permuted-label fits (same grid, same folds); (EG3) the T5
          numeric guard (d_eff >= 2, lambda interior). Then accept_replace on the nested OOF decides.
          Duplicate-row policy (b) (DECISIONS_user.md, 2026-11-30 ~18:00; received during this build): random folds
          inside HAR as TabArena does; grouped-by-exact-X folds are a DIAGNOSTIC only (grouped_folds, copy_rows), never
          a selection input; every gain is reported with its exact-X copy-row share.
  Inherited from v17 (runs/r24V17_triggers.py; not duplicated here): T3 HYB, T4 SEL_t0 (own T4 gate), T7 N_wnb2.
  Rejected (do-not-reopen): T6 K_codes (B5), T7 E2 on binary (B6), global kernel-only, broad pruning.

Invariances (unit tests in runs/r25A_recipe.py test): label-free rules give the same output under a shuffled y;
the output does not change under a row permutation, a column permutation, a within-class bijection of nominal
levels (string -> string, numeric -> numeric) and a 0 <-> 1 swap of two-valued numeric columns.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from halmodel import sched25 as S  # noqa: E402

# ------------------------------------------------------------------------------------------------ constants
CONST = dict(
    PRES_MIN=20, PRES_SHARE=0.95, PRES_DENS=0.25, PRES_ROWCV=0.25,
    HC_LEVELS=20, COLLIDE=1.05,
    LOWD_D=10, LOWD_GAIN=2.0,
    DADD_DCONT=40, CONT_K=10,
    LADDER=(512, 1024, 2048, 4096, 8192), M_V16=4096, R_MIN=0.005, RHO=0.5, KAPPA=0.0025,
    EDGE_SLOPE=0.005, N_NULL=3, DEFF_MIN=2.0,
    HW="l4", TIME_LIMIT=3600.0, Z=1.0,
)
FROZEN_AT = "2026-11-30 ~16:40 (written before the first table run at 16:43 and before any replay); amendment A1 at ~16:55"


def const_sha():
    return hashlib.sha256(json.dumps(CONST, sort_keys=True).encode()).hexdigest()[:16]


LOWD_MEMBERS = ("fanova_2", "fanova_3", "fanova_4", "fanova_full")
# Amendment A1 (2026-11-30 ~16:55, AFTER the first runtime replay): N_sanova3 / sanovaG were first in R_LOWD. The
# replay showed that this removes N_sanova3 where sched25 admits it today (d_enc <= 40; weight 0.18 on one task).
# Scope corrected: R_LOWD gates only the full-order fANOVA family; sparse ANOVA keeps its own triple gate (P4).
RULES = {
    "R_PRES": dict(cands=("T_TAN", "T_S0LOG"), mode="add", label_free=True, select="stack"),
    "R_EQ": dict(cands=("EQ",), mode="add", label_free=True, select="stack"),
    "R_LOWD": dict(cands=LOWD_MEMBERS, mode="add", label_free=True, select="stack"),
    "FIRE_E2": dict(cands=("E2",), mode="add", label_free=True, select="stack"),
    "FIRE_E8_E11": dict(cands=("E4@M", "E7@M"), mode="rung", label_free=False, select="ladder_next + accept_replace"),
    "R_EDGE": dict(cands=("E7W",), mode="replace", label_free=False, select="edge_rule + accept_replace"),
}


# ------------------------------------------------------------------------------------------------ profile
def _is_nominal(s, cat_cols, c):
    import pandas as pd
    return (c in cat_cols or isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
            or pd.api.types.is_string_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype))


def row_keys(X):
    """Exact-X key of each training row (the row as the member receives it). Missing = its own token."""
    import pandas as pd
    h = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy()
    return h


def profile(X, meta, y=None, timer=None):
    """Label-free profile of the training rows. y is accepted and IGNORED (tests pass a shuffled y).
    meta: dict with problem_type (or task_type) and cat_cols (the OpenML categorical mask). No task name is read."""
    import pandas as pd
    from halmodel.preprocess import Preprocessor
    t0 = time.perf_counter()
    tt = meta.get("problem_type", meta.get("task_type"))
    cat = set(meta.get("cat_cols") or ())
    n = len(X)
    cols = {}
    pre = Preprocessor(high_card="frequency")
    for c in X.columns:
        s = X[c]
        nom = _is_nominal(s, cat, c)
        if nom:
            v = s.astype(object).where(s.notna(), None).dropna().astype(str)
            vc = v.value_counts()
            k = int(len(vc))
            numcoded = bool(len(v) and not pre._is_cat(X, c))   # production C path reads the levels as numbers
            # frequency share code (production C preprocessing) on the training rows; missing = its own level
            sv = s.astype(object).where(s.notna(), "<missing>").astype(str)
            sh = sv.value_counts() / n
            collide = float(len(sh) / max(1, sh.round(15).nunique()))
            cols[str(c)] = dict(nom=True, k=k, numcoded=numcoded, collide=collide, two=False, dens=None)
        else:
            w = pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
            fin = w[np.isfinite(w)]
            u, cnt = np.unique(fin, return_counts=True)
            k = int(len(u))
            two = k == 2
            dens = float(cnt.min() / cnt.sum()) if two else None
            isint = bool(k and np.all(u == np.round(u)))
            cols[str(c)] = dict(nom=False, k=k, two=two, dens=dens, cont=bool(k > CONST["CONT_K"] or (k > 2 and not isint)),
                                numcoded=False, collide=1.0)
    nc = [c for c, v in cols.items() if v["k"] > 1]
    p = max(1, len(nc))
    # presence block: numeric two-valued columns, minority coded
    pb = [c for c in nc if (not cols[c]["nom"]) and cols[c]["two"]]
    pres = dict(n_cols=len(pb), share=len(pb) / p, median_dens=None, rowcv=None)
    if pb:
        pres["median_dens"] = round(float(np.median([cols[c]["dens"] for c in pb])), 12)
        B = np.zeros((n, len(pb)), dtype=np.uint8)
        for j, c in enumerate(pb):
            w = pd.to_numeric(X[c], errors="coerce").astype(float).to_numpy()
            u, cnt = np.unique(w[np.isfinite(w)], return_counts=True)
            # Tie (equal counts): there is no minority value. The column gives no minority bit. A choice by value
            # (for example the larger value) changes under the 0 <-> 1 swap.
            if cnt[0] != cnt[1]:
                B[:, j] = (w == u[np.argmin(cnt)])
        rc = B.sum(1).astype(np.int64)
        s1, s2 = int(rc.sum()), int((rc * rc).sum())          # exact integer sums: row-order free
        mu = s1 / n
        pres["rowcv"] = round(math.sqrt(max(0.0, s2 / n - mu * mu)) / mu, 9) if s1 > 0 else 0.0
    hc = [c for c in nc if cols[c]["nom"] and cols[c]["k"] > CONST["HC_LEVELS"]]
    hc_lossy = [c for c in hc if cols[c]["numcoded"] or cols[c]["collide"] > CONST["COLLIDE"]]
    cont = [c for c in nc if (not cols[c]["nom"]) and cols[c].get("cont")]
    # production preprocessing: d_enc and U (unique preprocessed rows); exact-X duplicates on the raw rows
    Z = pre.fit_transform(X, np.zeros(n)) + 0.0     # + 0.0 sets -0.0 to 0.0 (the byte view below sees them as two rows)
    d_enc = int(Z.shape[1])
    U = int(len(np.unique(np.ascontiguousarray(Z).view(np.dtype((np.void, Z.dtype.itemsize * Z.shape[1])))))) \
        if d_enc else int(n > 0)                    # no non-constant column: one unique row
    keys = row_keys(X)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    dup_share = float((cnt[inv] > 1).mean())
    out = dict(problem_type=tt, n=int(n), d=int(X.shape[1]), p_nonconst=len(nc), d_enc=d_enc, U=U,
               U_raw=int(len(cnt)), dup_row_share=round(dup_share, 6),
               presence=pres, presence_cols=len(pb),
               hc=len(hc), hc_lossy=len(hc_lossy), hc_lossy_cols=sorted(hc_lossy), hc_numcoded=sum(cols[c]["numcoded"] for c in hc),
               hc_collide_max=round(max([cols[c]["collide"] for c in hc] or [1.0]), 3),
               hc_levels_max=max([cols[c]["k"] for c in hc] or [0]),
               n_cont=len(cont), all_two_valued=bool(all(cols[c]["two"] or (cols[c]["nom"] and cols[c]["k"] == 2) for c in nc)),
               seconds=round(time.perf_counter() - t0, 3))
    return out


# ------------------------------------------------------------------------------------------------ label-free rules
def fire_rules(prof):
    """Label-free rule firing. Returns {rule: reason}. FIRE_E8_E11 here is only the label-free gate of the ladder."""
    C = CONST
    f = {}
    pr = prof["presence"]
    if (pr["n_cols"] >= C["PRES_MIN"] and pr["share"] >= C["PRES_SHARE"] and pr["median_dens"] is not None
            and pr["median_dens"] <= C["PRES_DENS"] and (pr["rowcv"] or 0) >= C["PRES_ROWCV"]):
        f["R_PRES"] = (f"{pr['n_cols']} numeric presence bits ({pr['share']:.2f} of columns), median minority share "
                       f"{pr['median_dens']:.3f}, row bit-count CV {pr['rowcv']:.2f}")
    if prof["hc_lossy"] > 0:
        f["R_EQ"] = (f"{prof['hc_lossy']} nominal column(s) with > {C['HC_LEVELS']} levels and a lossy C code "
                     f"(numeric reading {prof['hc_numcoded']}; share collision max {prof['hc_collide_max']})")
    if prof["problem_type"] != "multiclass" and prof["d_enc"] <= C["LOWD_D"]:
        f["R_LOWD"] = f"d_enc {prof['d_enc']} <= {C['LOWD_D']}: all ANOVA triples enumerable"
    if prof["problem_type"] == "regression" and 1 <= prof["n_cont"] <= C["DADD_DCONT"]:
        f["FIRE_E2"] = f"{prof['n_cont']} multi-valued numeric column(s) (1..{C['DADD_DCONT']})"
    if prof["U"] > C["M_V16"]:
        f["FIRE_E8_E11"] = f"U {prof['U']} > v16 M {C['M_V16']}: Nystrom is not exact; rungs up to min(U, {max(C['LADDER'])})"
    return f


# ------------------------------------------------------------------------------------------------ costs
class RecipeCost(S.CostModel):
    """sched25 cost model + kernel rungs at a given M ("E4@M8192") and the TID-type members (T_TAN, T_S0LOG)."""

    def ref_seconds(self, name, t):
        if "@M" in name:
            base, M = name.split("@M")
            M = int(M)
            k = self.d["c"][base]
            f = S.c_features(t.n, M, t.d_enc, t.nested, base)
            raw = max(1.0, sum(a * b for a, b in zip(f, k)))
            return raw * math.exp(self.d.get("c_bias_log", 0.0)), self.d["c_sd_log"]
        return super().ref_seconds(name, t)

    def device_of(self, name):
        if "@M" in name:
            return "gpu"
        return super().device_of(name)

    def predict(self, name, t, hw):
        if "@M" not in name:
            return super().predict(name, t, hw)
        base, M = name.split("@M")
        c = super().predict(base, t, hw)            # device, threads, RAM of the base member
        sec, sd = self.ref_seconds(name, t)
        if c.device == "gpu":
            sec = sec * hw.gpu_factor + S.CUDA_INIT_S
            vram = S.vram13(int(M), t.d_enc, S.C_S0[base]) + S.CUDA_CTX_GB
        else:
            sec = sec * S.GPU_ON_CPU["KERNEL"] / hw.cpu_thread_speed
            vram = 0.0
        return dataclasses.replace(c, name=name, seconds=sec + S.PROC_START_S, sd_log=sd, vram_gb=vram)


def shape_of(prof):
    nc = 1
    return S.TaskShape(n=prof["n"], d_enc=prof["d_enc"], n_classes=nc, problem_type=prof["problem_type"],
                       n_unique=prof["U"])


def rungs(prof, hw, base="E4"):
    """Label-free rung list above the v16 M for one kernel member: M in LADDER, M_V16 < M <= U, VRAM fits.
    The VRAM uses the s0 flag of the base member (sched25.C_S0), as RecipeCost.predict does."""
    C = CONST
    s0 = S.C_S0[base]
    out = []
    for M in C["LADDER"]:
        if M <= C["M_V16"] or M > prof["U"]:
            continue
        need = S.vram13(M, prof["d_enc"], s0) + S.CUDA_CTX_GB
        out.append(dict(M=M, vram_gb=round(need, 2), vram_ok=bool(hw.n_gpu == 0 or need <= hw.vram_gb)))
    U = prof["U"]
    if C["M_V16"] < U < max(C["LADDER"]):         # top rung M = U: exact KRR (D1 X1)
        need = S.vram13(U, prof["d_enc"], s0) + S.CUDA_CTX_GB
        out.append(dict(M=int(U), vram_gb=round(need, 2), vram_ok=bool(hw.n_gpu == 0 or need <= hw.vram_gb)))
    return out


# ------------------------------------------------------------------------------------------------ candidates
CORE = ("E1", "E4", "E5", "E6", "E7")


def candidates(prof, hw_name=None, time_limit=None, extra=(), model=None):
    """Candidate list for one task from its label-free profile. Returns (rows, plan_json).
    extra: names from label-using rules that already passed on the training rows (for example 'E7W').
    The planner admits candidates in sched25 order (core, adaptive, expensive; gain / cost)."""
    C = CONST
    hw = S.PRESETS[hw_name or C["HW"]]
    tl = float(time_limit or C["TIME_LIMIT"])
    model = model or RecipeCost()
    fired = fire_rules(prof)
    shape = shape_of(prof)
    rows = []
    gains = {}
    for r, reason in fired.items():
        spec = RULES[r]
        if r == "FIRE_E8_E11":
            for base in ("E4", "E7"):
                for rg in rungs(prof, hw, base):
                    nm = f"{base}@M{rg['M']}"
                    rows.append(dict(name=nm, rule=r, mode=spec["mode"], reason=reason, label_free=False,
                                     select=spec["select"], vram_ok=rg["vram_ok"]))
            continue
        for nm in spec["cands"]:
            rows.append(dict(name=nm, rule=r, mode=spec["mode"], reason=reason, label_free=spec["label_free"],
                             select=spec["select"], vram_ok=True))
            if r == "R_LOWD":
                gains[nm] = C["LOWD_GAIN"]
    for nm in extra:
        rows.append(dict(name=nm, rule="R_EDGE" if nm == "E7W" else "extra", mode="replace", reason="label rule passed",
                         label_free=False, select="accept_replace", vram_ok=True))
    names = list(CORE) + [x["name"] for x in rows if x["vram_ok"]]
    names = [m for m in dict.fromkeys(names) if m != "E7W"]       # E7W costs as E7 (same law, wider grid)
    pl = S.plan(shape, hw, tl, names, model, z=C["Z"], gains=gains)
    for x in rows:
        nm = x["name"] if x["name"] != "E7W" else "E7"
        c = pl.costs.get(nm) or model.predict(nm, shape, hw)
        x["cost_s"] = round(c.seconds, 1)
        x["cost_q_s"] = round(c.q(C["Z"]), 1)
        x["vram_gb"] = round(c.vram_gb, 2)
        x["admitted"] = bool(x["vram_ok"] and nm in pl.order)      # E7W: admitted when its E7 slot is admitted
        x["skip_reason"] = pl.skipped.get(x["name"], "" if x["vram_ok"] else "vram")
    return rows, dict(order=pl.order, skipped=pl.skipped, budget=round(pl.budget, 1),
                      makespan_q=round(pl.makespan_q, 1), makespan_point=round(pl.makespan_point, 1),
                      core_s=round(sum(pl.costs[m].seconds for m in CORE if m in pl.costs), 1))


# ------------------------------------------------------------------------------------------------ selection rules
def accept_replace(base_loss, cand_loss, ok=True, r_min=None):
    """Discrete replace rule on the nested training-OOF loss (lower is better). Adopt the candidate only if its
    numerics are ok and it is better by >= r_min (relative). Returns (adopt, rel)."""
    r_min = CONST["R_MIN"] if r_min is None else r_min
    if not (ok and np.isfinite(base_loss) and np.isfinite(cand_loss)) or base_loss <= 0:
        return False, None
    rel = cand_loss / base_loss - 1.0
    return bool(rel <= -r_min), float(rel)


def ladder_next(hist, U, cost_of, budget_left, rungs_=None):
    """One decision of the landmark ladder. hist: list of dict(M, loss, seconds, ok) in climb order (loss = nested
    training-OOF loss of the member at that M). cost_of(M) -> predicted seconds of a rung. Returns (next_M or None,
    reason, best_M). The ladder never climbs past U (exact KRR) or the last LADDER point."""
    C = CONST
    good = [h for h in hist if h["ok"] and np.isfinite(h["loss"])]
    if not good:
        return None, "no good rung", None
    best = min(good, key=lambda h: (h["loss"], h["M"]))
    last = hist[-1]
    if not last["ok"]:
        return None, f"numerics failed at M {last['M']}: stop at the last good rung", best["M"]
    lad = [M for M in (rungs_ or C["LADDER"]) if M > last["M"]]
    if not lad:
        return None, "top of the ladder", best["M"]
    if last["M"] >= U:
        return None, "M >= U: exact KRR", best["M"]
    nxt = lad[0] if lad[0] <= U else int(U)          # above U the top rung is M = U (exact KRR)
    dt = float(cost_of(nxt))
    if not dt <= budget_left:                        # also stops on a NaN cost
        return None, f"rung M {nxt} cost {dt:.0f} s > budget left {budget_left:.0f} s", best["M"]
    if len(good) < 2:
        return nxt, "first doubling (no slope yet)", best["M"]
    a, b = good[-2], good[-1]
    if a["loss"] <= 0:
        return None, f"loss {a['loss']} <= 0 at M {a['M']}: no relative gain", best["M"]
    gain = (a["loss"] - b["loss"]) / a["loss"]
    if gain < C["R_MIN"]:
        return None, f"last doubling gained {gain:.4f} < R_MIN {C['R_MIN']}", best["M"]
    pred = C["RHO"] * gain
    rate = pred / (max(dt, 1e-9) / 1000.0)
    if pred < C["R_MIN"] or rate < C["KAPPA"]:
        return None, f"predicted gain {pred:.4f} ({rate:.4f} per 1000 s) below R_MIN / KAPPA", best["M"]
    return nxt, f"last gain {gain:.4f}; predicted {pred:.4f} at {dt:.0f} s ({rate:.4f} per 1000 s)", best["M"]


def edge_rule(real, nulls, deff=None, lam_edge=None):
    """E7 bandwidth-edge extension (R_EDGE). real / nulls: lists of (axis, end, slope) edge hits of the CV-best grid
    point (grouped folds), real labels and each permuted-label fit. Fires if (EG1) a real h / c edge has slope >=
    EDGE_SLOPE, (EG2) that slope > every null slope on any edge (a null without an edge hit counts as slope 0) and
    (EG3) d_eff >= DEFF_MIN and lambda interior. Returns (fire, reason)."""
    C = CONST
    strong = [e for e in real if e[0] in ("h", "c") and e[2] is not None and e[2] >= C["EDGE_SLOPE"]]
    if not strong:
        return False, "EG1: no strong h / c edge"
    s = max(e[2] for e in strong)
    nmax = [max([e[2] for e in nl if e[2] is not None] or [0.0]) for nl in nulls]
    if len(nulls) < C["N_NULL"]:
        return False, f"EG2: {len(nulls)} null fits < N_NULL {C['N_NULL']}"
    if not all(s > v for v in nmax):
        return False, f"EG2: real slope {s:.4f} <= a null slope (max {max(nmax):.4f})"
    if (deff is not None and deff < C["DEFF_MIN"]) or bool(lam_edge):
        return False, f"EG3: d_eff {deff} or lambda at an edge ({lam_edge})"
    e3 = "EG3 ok" if deff is not None else "EG3 lambda ok, d_eff not given"
    return True, f"EG1 slope {s:.4f}; EG2 > nulls {[round(v, 4) for v in nmax]}; {e3}"


def random_folds(y, F=5, seed=0, problem_type="regression"):
    """The production inner folds (runs/r11_lite_bench.task_folds): KFold (regression) / StratifiedKFold, shuffle."""
    from sklearn.model_selection import KFold, StratifiedKFold
    n = len(y)
    fid = np.empty(n, int)
    cv = KFold(F, shuffle=True, random_state=seed) if problem_type == "regression" else         StratifiedKFold(F, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(n), np.asarray(y))):
        fid[te] = k
    return fid


def copy_rows(X, foldid):
    """DIAGNOSTIC (policy b): True for a row whose exact X row also occurs in ANOTHER fold (a lookup is possible)."""
    import pandas as pd
    keys = row_keys(X)
    nf = pd.Series(foldid).groupby(keys).nunique()
    return nf.reindex(keys).to_numpy() > 1


def grouped_folds(X, y, F=5, seed=0, problem_type="regression"):
    """DIAGNOSTIC ONLY under policy (b). Inner folds grouped by the exact X row. Stratified on y for
    classification and on y quantile bins (5) for regression. Deterministic for (X, y, F, seed)."""
    from sklearn.model_selection import StratifiedGroupKFold
    keys = row_keys(X)
    _, grp = np.unique(keys, return_inverse=True)
    yy = np.asarray(y)
    if problem_type == "regression":
        qs = np.quantile(yy.astype(float), np.linspace(0, 1, 6)[1:-1])
        strat = np.searchsorted(qs, yy.astype(float))
    else:
        _, strat = np.unique(yy, return_inverse=True)
    fid = np.empty(len(yy), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(F, shuffle=True, random_state=seed).split(np.zeros(len(yy)), strat, grp)):
        fid[te] = k
    return fid


def groups_ok(X, fid):
    keys = row_keys(X)
    import pandas as pd
    return bool(pd.Series(fid).groupby(keys).nunique().max() == 1)
