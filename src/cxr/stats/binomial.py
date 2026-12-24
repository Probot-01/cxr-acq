"""Exact (Clopper–Pearson) binomial confidence bounds, without SciPy.

The bound is found by bisection on the binomial CDF, computed in log space, so it is exact
to ``tol`` for any n. Used by E2.2 and E2.4 (false-change rate per stratum).
"""

from __future__ import annotations

import math

import numpy as np


def _log_binom_pmf(n: int, p: float) -> np.ndarray:
    """log P(X = k) for k = 0..n under Binomial(n, p), 0 < p < 1."""
    k = np.arange(n + 1)
    lgam = np.vectorize(math.lgamma)
    logc = math.lgamma(n + 1) - lgam(k + 1) - lgam(n - k + 1)
    return logc + k * math.log(p) + (n - k) * math.log1p(-p)


def binom_cdf(x: int, n: int, p: float) -> float:
    """P(X <= x) for X ~ Binomial(n, p)."""
    if x < 0:
        return 0.0
    if x >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp = _log_binom_pmf(n, p)[: x + 1]
    m = lp.max()
    return float(min(1.0, math.exp(m) * np.exp(lp - m).sum()))


def _bisect(f, lo: float, hi: float, tol: float) -> float:
    """Root of a function that is decreasing in p: f(lo) > 0 > f(hi)."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cp_upper(x: int, n: int, confidence: float = 0.95, tol: float = 1e-10) -> float:
    """One-sided upper Clopper–Pearson bound for a proportion.

    Inputs: x events out of n trials; confidence level (e.g. 0.95).
    Output: the largest p with P(X <= x | n, p) >= 1 - confidence; 1.0 when x == n, nan when n == 0.
    """
    _check(x, n, confidence)
    if n == 0:
        return float("nan")
    if x == n:
        return 1.0
    a = 1.0 - confidence
    return _bisect(lambda p: binom_cdf(x, n, p) - a, 0.0, 1.0, tol)


def cp_lower(x: int, n: int, confidence: float = 0.95, tol: float = 1e-10) -> float:
    """One-sided lower Clopper–Pearson bound: smallest p with P(X >= x | n, p) >= 1 - confidence."""
    _check(x, n, confidence)
    if n == 0:
        return float("nan")
    if x == 0:
        return 0.0
    a = 1.0 - confidence
    # P(X >= x) = 1 - cdf(x - 1) is increasing in p; use g(p) = a - P(X >= x), decreasing
    return _bisect(lambda p: a - (1.0 - binom_cdf(x - 1, n, p)), 0.0, 1.0, tol)


def _check(x: int, n: int, confidence: float) -> None:
    if not (0 <= x <= n):
        raise ValueError(f"need 0 <= x <= n, got x={x}, n={n}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
