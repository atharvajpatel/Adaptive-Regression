r"""E names of the HAR members (the E rename, freeze E, 2026-12-07) and their legacy sort rank.

Member ids. A landmark variant carries its landmark count M after "@" (E4@2048, E8@1024, E10@1024).
  E1        Linear (ridge on one-hot + standardized numerics)
  E2        Additive splines
  E3        Pairwise interactions (hinge splines, main effects and all pairs)
  E4 - E7   Kernel members: E4 step kernel, all orders; E5 step kernel, pairs; E6 spline kernel, pairs;
            E7 smooth kernel, all orders. Ladder and refinement rungs keep the E number with their M.
  E8, E9    Piecewise by clusters (k-means regions, one shared gamma, box fallback): E8 step kernel, E9 smooth kernel
  E10, E11  Piecewise by one feature (quartile regions): E10 step kernel, E11 smooth kernel
  E12       Rules (ridge on CatBoost leaf rules)
  E13, E14  Piecewise by clusters, own gamma per region (Full regime only; not reachable in HAR_Fast or
            HAR_StandardR): E13 step kernel, E14 smooth kernel
  E15       Rule ensemble (elastic net on the leaf rules; not reachable in HAR_Fast or HAR_StandardR)

Cost families (CostModel laws): LINEAR (E1), ADDITIVE (E2), PAIRWISE (E3), KERNEL (E4 - E7),
PIECEWISE_SHARED (E8, E9), PIECEWISE (E10, E11, E13, E14), HAL (the research HAL law; no HAR entry lists it).

Legacy sort rank. Before the rename the scheduler sorted and broke ties on the member id strings. The new strings
sort differently ("E10" < "E2"). legacy_key(aid) returns the id string of the member before the rename, so every sort
and tie-break that uses it gives the SAME order as before. LEGACY is the only place that keeps the old names.
rule_key does the same for the profile rule names (FIRE_E2, FIRE_E8_E11).
"""
from __future__ import annotations

# old base name of each E member (the old names appear only here, for the legacy sort rank)
LEGACY = {"E1": "D_lin", "E2": "D_add", "E3": "V1", "E4": "C01", "E5": "C02", "E6": "C05", "E7": "C07"}
KERNEL_MEMBERS = ("E4", "E5", "E6", "E7")
# piecewise members: region kind -> (id with the E4 local kernel, id with the E7 local kernel)
PIECEWISE = {"quantile_feature": ("E10", "E11"), "kmeans_shared": ("E8", "E9"), "kmeans_own": ("E13", "E14")}
# old prefix of each piecewise id (legacy sort rank only)
_LEGACY_PW = {"E8": ("K4s", "_box:", "E4"), "E9": ("K4s", "_box:", "E7"), "E13": ("K4x", ":", "E4"),
              "E14": ("K4x", ":", "E7"), "E10": ("R1q4", ":", "E4"), "E11": ("R1q4", ":", "E7")}
# profile rules renamed with the members (legacy sort rank only)
_LEGACY_RULE = {"FIRE_E2": "R_DADD", "FIRE_E8_E11": "R_MLAD"}


def base(aid: str) -> str:
    """Member id without its landmark variant: 'E4@2048' -> 'E4'."""
    return str(aid).split("@", 1)[0]


def region_kind(arm: str) -> str:
    """Region kind of a piecewise arm id ('kmeans_shared2048_box' -> 'kmeans_shared')."""
    for k in PIECEWISE:
        if str(arm).startswith(k):
            return k
    raise ValueError(f"not a piecewise arm: {arm!r}")


def piecewise_aid(arm: str, member: str, M=None) -> str:
    """Member id of a piecewise action: region kind of the arm + local kernel member (E4 or E7) [+ '@M']."""
    e = PIECEWISE[region_kind(arm)][("E4", "E7").index(member)]
    return e if M is None else f"{e}@{int(M)}"


def legacy_name(aid: str) -> str:
    """The member id string before the rename (sort rank only). Ids that are not E ids are returned unchanged."""
    b, sep, var = str(aid).partition("@")
    if b in LEGACY:
        return LEGACY[b] + sep + var
    if b in _LEGACY_PW:
        pre, mid, loc = _LEGACY_PW[b]
        if pre == "R1q4":
            return f"{pre}@{var}{mid}{LEGACY[loc]}" if sep else f"{pre}{mid}{LEGACY[loc]}"
        return f"{pre}{var}{mid}{LEGACY[loc]}"
    return str(aid)


def legacy_key(aid: str) -> str:
    """Sort key of a member id that gives the order of the ids before the rename."""
    return legacy_name(aid)


def rule_key(rule: str):
    """Sort key of a profile rule name that gives the order of the names before the rename."""
    return _LEGACY_RULE.get(rule, rule)
