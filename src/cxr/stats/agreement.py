"""Wilson score interval and Cohen's kappa (T2.A2 N2 precision audit)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.stats import norm


def wilson_ci(x: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Wilson score interval for a proportion x / n.

    Inputs: successes ``x``, trials ``n``, confidence level. Output: (lo, hi); (nan, nan) if n == 0.
    """
    if not 0 <= x <= n:
        raise ValueError(f"need 0 <= x <= n, got x={x}, n={n}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n == 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(0.5 + confidence / 2))
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters' labels on the same items (any hashable labels).

    Output: kappa; 1.0 when both raters give one identical constant label (no disagreement
    possible to correct for chance), nan for no items.
    """
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    if pe == 1.0:
        return 1.0 if po == 1.0 else float("nan")
    return (po - pe) / (1 - pe)
