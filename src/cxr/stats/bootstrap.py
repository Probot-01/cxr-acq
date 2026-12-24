"""Patient-cluster bootstrap and within-cluster permutation (reusable; first used by T3.A2).

Rows that share a cluster id (a patient) are resampled together, so confidence intervals
account for several pairs coming from the same patient. Every function takes an explicit
``seed`` and builds its own ``numpy.random.Generator``; nothing touches global random state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootResult:
    """Point estimate, percentile CI and the number of replicates that gave a finite value."""

    estimate: float
    lo: float
    hi: float
    n_valid: int


def cluster_index(clusters: Sequence) -> list[np.ndarray]:
    """Row positions of each cluster, in order of first appearance.

    Input: one cluster id per row. Output: list of integer arrays (one per distinct cluster).
    """
    codes, _ = _factorize(clusters)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds) if len(order) else []


def _factorize(values: Sequence) -> tuple[np.ndarray, np.ndarray]:
    uniq, codes = np.unique(np.asarray(values, dtype=object).astype(str), return_inverse=True)
    return codes.astype(np.int64), uniq


def resample_rows(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One cluster-bootstrap draw: sample len(groups) clusters with replacement, return their rows."""
    pick = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in pick])


class _Resampler:
    """Vectorised cluster resampling: same draws as :func:`resample_rows`, without a Python loop."""

    def __init__(self, groups: list[np.ndarray]):
        self.n = len(groups)
        self.rows = np.concatenate(groups) if groups else np.array([], dtype=np.int64)
        self.lens = np.array([len(g) for g in groups], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        pick = rng.integers(0, self.n, size=self.n)
        lens = self.lens[pick]
        offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        return self.rows[np.repeat(self.starts[pick], lens) + offs]


def cluster_bootstrap(clusters: Sequence, stat: Callable[[np.ndarray], float], n_boot: int, seed: int,
                      ci: float = 0.95) -> BootResult:
    """Percentile CI of ``stat`` under the patient-cluster bootstrap.

    Inputs: ``clusters`` (one id per row); ``stat(idx)`` computes the statistic on the rows
    ``idx`` (an integer array that may repeat rows; it may return nan, e.g. when a resample
    has no row of one group); ``n_boot`` replicates; ``seed``; two-sided ``ci`` level.
    Output: estimate on all rows, CI bounds (nan if fewer than 2 finite replicates), and the
    count of finite replicates.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    groups = cluster_index(clusters)
    if not groups:
        return BootResult(float("nan"), float("nan"), float("nan"), 0)
    est = float(stat(np.arange(sum(len(g) for g in groups))))
    rng = np.random.default_rng(seed)
    rs = _Resampler(groups)
    reps = np.array([stat(rs.draw(rng)) for _ in range(n_boot)], dtype=float)
    reps = reps[np.isfinite(reps)]
    if len(reps) < 2:
        return BootResult(est, float("nan"), float("nan"), len(reps))
    a = (1 - ci) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return BootResult(est, float(lo), float(hi), len(reps))


def permute_within_clusters(labels: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Shuffle ``labels`` among the rows of each cluster; rows never move between clusters."""
    out = labels.copy()
    for g in groups:
        if len(g) > 1:
            out[g] = labels[rng.permutation(g)]
    return out


class _Permuter:
    """Vectorised within-cluster shuffle: one lexsort per permutation instead of a loop over clusters."""

    def __init__(self, clusters: Sequence):
        self.codes, _ = _factorize(clusters)
        self.base = np.argsort(self.codes, kind="stable")

    def draw(self, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        order = np.lexsort((rng.random(len(self.codes)), self.codes))
        out = np.empty_like(labels)
        out[self.base] = labels[order]
        return out


def permutation_pvalue(labels: Sequence, clusters: Sequence, stat: Callable[[np.ndarray], float],
                       n_perm: int, seed: int) -> tuple[float, float]:
    """Within-cluster permutation test of ``stat(labels)``; larger statistic = stronger effect.

    Output: (observed statistic, p-value) with p = (1 + #{T_perm >= T_obs}) / (1 + n_perm).
    Clusters with a single row (or a single label) cannot change; they still enter the statistic.
    Returns (nan, nan) when the observed statistic is not finite.
    """
    labels = np.asarray(labels, dtype=object)
    t_obs = float(stat(labels))
    if not np.isfinite(t_obs):
        return float("nan"), float("nan")
    perm = _Permuter(clusters)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        t = stat(perm.draw(labels, rng))
        ge += bool(np.isfinite(t) and t >= t_obs - 1e-12)
    return t_obs, (1 + ge) / (1 + n_perm)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values; nan inputs stay nan and do not count as tests."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out
