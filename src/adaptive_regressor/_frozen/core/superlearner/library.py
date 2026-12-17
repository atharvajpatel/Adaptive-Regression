"""The HAL library: a list of member configs ("different initializations").

Each config is a dict. The keys follow the SPEC estimator arguments:
  smoothness (0/1/2), max_order (m = 1/2/3), knots ("auto" | "lattice" | int K),
  lambda_rule ("cv_min" | "1se" | "max_terms:N"), seed (internal fold seed).
Extra keys:
  name  a short label.
  bag   None, or {"kind": "bootstrap"|"subsample", "frac": 0.8, "seed": k}.
        The member is fit on one resample of the data it gets.
"""
from __future__ import annotations


def member(s, m, K, rule="cv_min", seed=0, bag=None):
    bag_tag = "" if bag is None else f"_{bag['kind'][:4]}{bag['seed']}"
    name = f"s{s}_m{m}_K{K}_{rule.replace('max_terms:', 'mt')}_seed{seed}{bag_tag}"
    return dict(name=name, smoothness=s, max_order=m, knots=K, lambda_rule=rule, seed=seed, bag=bag)


# Default library: 17 members.
# Rows 1-8 cover smoothness x order. Rows 9-14 vary the knot grid and the lambda rule.
# Rows 15-17 vary the fold seed and add two resample bags.
DEFAULT_LIBRARY = [
    member(0, 1, 16), member(0, 2, 16), member(0, 3, 8),
    member(1, 1, 32), member(1, 2, 16), member(1, 3, 8),
    member(2, 1, 32), member(2, 2, 16),
    member(1, 2, "lattice"),
    member(1, 2, 16, "1se"), member(0, 2, 32, "1se"),
    member(1, 2, 16, "max_terms:25"), member(1, 2, 16, "max_terms:50"), member(0, 2, 16, "max_terms:100"),
    member(1, 2, 16, seed=1),
    member(1, 2, 16, bag=dict(kind="subsample", frac=0.8, seed=2)),
    member(0, 2, 16, bag=dict(kind="bootstrap", seed=3)),
]

# A small library for unit tests (fast with the mock).
SMALL_LIBRARY = [
    member(0, 1, 8), member(1, 1, 8), member(1, 2, 8, "max_terms:25"),
    member(2, 1, 8, "1se"), member(0, 2, 8, bag=dict(kind="subsample", frac=0.8, seed=1)),
]


def full_grid(knots=(8, 16, 32, "lattice"), rules=("cv_min", "1se", "max_terms:25", "max_terms:50",
                                                   "max_terms:100")):
    """Make the full cross product. It is large (180 members). Use it only for searches."""
    return [member(s, m, K, r) for s in (0, 1, 2) for m in (1, 2, 3) for K in knots for r in rules]
