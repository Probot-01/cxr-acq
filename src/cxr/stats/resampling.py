"""Patient-cluster bootstrap weights and Holm adjustment.

A cluster bootstrap replicate draws patients with replacement; every row of a drawn patient is
kept with a weight equal to the number of times the patient was drawn. Statistics are then
computed as weighted sums, which avoids copying tables for every replicate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_weights(clusters: pd.Series | np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap weights per row.

    Inputs: cluster id per row (patient id); number of replicates; seed.
    Output: int array of shape (n_boot, n_rows); row weight = times its cluster was drawn.
    """
    codes, uniq = pd.factorize(pd.Series(clusters), sort=True)
    if (codes < 0).any():
        raise ValueError("cluster ids must not be null")
    rng = np.random.default_rng(seed)
    k = len(uniq)
    draws = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)  # (n_boot, k) counts per cluster
    return draws[:, codes]


def holm(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control). NaN entries are kept as NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out
