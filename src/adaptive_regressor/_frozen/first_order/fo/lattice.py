"""Knot sets, basis columns and the explicit (brute-force) matrix.

A column is a key: a tuple of (coordinate, knot value) pairs, sorted by coordinate.
deg = 1: column = prod_j (x_j - u_j)_+ (first order, Ki-Fang-Guntuboyina lattice).
deg = 0: column = prod_j 1[x_j >= u_j] (zeroth order HAL).
"""
import itertools

import numpy as np


def lattice_knots(Xs, deg):
    """Exact per-coordinate lattice, in descending order.

    deg 1: {0} and every observed value, less the largest value (its hinge is zero).
    deg 0: every observed value, less the smallest value (its indicator is constant).
    """
    out = []
    for j in range(Xs.shape[1]):
        u = np.unique(Xs[:, j])
        if deg == 1:
            k = np.union1d(u, [0.0])
            k = k[k < u[-1]]
        else:
            k = u[u > u[0]]
        out.append(np.ascontiguousarray(k[::-1], dtype=np.float64))
    return out


def gpuhal_knots(Xs, K=16):
    """gpuhal first-order dictionary, rebuilt from its stated definition (not from its code).

    Per covariate: observed values at the quantile levels 0, 1/K, ..., (K-1)/K (inverted CDF),
    or every distinct value when there are at most K+1. The largest value is left out.
    The smallest value is a knot, so the linear term is in the dictionary.
    """
    out = []
    for j in range(Xs.shape[1]):
        x = Xs[:, j]
        u = np.unique(x)
        if u.size <= K + 1:
            k = u
        else:
            k = np.unique(np.quantile(x, np.arange(K) / float(K), method="inverted_cdf"))
        k = k[k < u[-1]]
        out.append(np.ascontiguousarray(k[::-1], dtype=np.float64))
    return out


def column(Xs, key, deg):
    c = np.ones(Xs.shape[0])
    for j, u in key:
        if deg == 1:
            c *= np.maximum(Xs[:, j] - u, 0.0)
        else:
            c *= (Xs[:, j] >= u)
    return c


def columns(Xs, keys, deg):
    H = np.empty((Xs.shape[0], len(keys)))
    for i, k in enumerate(keys):
        H[:, i] = column(Xs, k, deg)
    return H


def all_keys(knots, m):
    """Every key of order 1..m over the knot sets (brute force; small cases only)."""
    d = len(knots)
    keys = []
    for q in range(1, m + 1):
        for S in itertools.combinations(range(d), q):
            for us in itertools.product(*[knots[j] for j in S]):
                keys.append(tuple(zip(S, us)))
    return keys


def n_columns(knots, m):
    """Dictionary size: sum of elementary symmetric polynomials of the knot counts."""
    e = np.zeros(m + 1)
    e[0] = 1.0
    for k in knots:
        for q in range(m, 0, -1):
            e[q] += len(k) * e[q - 1]
    return float(e[1:].sum())


def is_pure_linear(key):
    """True when every knot of the key is 0: a product of linear terms (Ki's unpenalized part)."""
    return all(u == 0.0 for _, u in key)


def predict(Xs, keys, beta, b0, deg):
    out = np.full(Xs.shape[0], b0)
    for k, b in zip(keys, beta):
        if b != 0.0:
            out += b * column(Xs, k, deg)
    return out
