"""Cluster bootstrap, within-cluster permutation and Holm (src/cxr/stats/bootstrap.py)."""

import numpy as np
import pytest

from cxr.stats.bootstrap import (
    _Resampler,
    cluster_bootstrap,
    cluster_index,
    holm,
    permutation_pvalue,
    permute_within_clusters,
    resample_rows,
)


def test_cluster_index_groups_rows():
    g = cluster_index(["b", "a", "b", "c"])
    assert sorted(map(list, g)) == [[0, 2], [1], [3]]


def test_vectorised_resampler_matches_loop():
    groups = cluster_index(list("aabbbcd"))
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    rs = _Resampler(groups)
    for _ in range(20):
        assert np.array_equal(rs.draw(r1), resample_rows(groups, r2))


def test_bootstrap_keeps_clusters_together():
    clusters = np.repeat(np.arange(5), 4)
    seen = []
    cluster_bootstrap(clusters, lambda i: seen.append(np.bincount(clusters[i], minlength=5)) or 0.0, 50, 0)
    assert all((c % 4 == 0).all() for c in seen)


def test_bootstrap_reproducible_and_covers_estimate():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(60), 3)
    x = rng.normal(size=60).repeat(3) + rng.normal(scale=0.1, size=180)
    a = cluster_bootstrap(clusters, lambda i: np.median(x[i]), 500, 1)
    b = cluster_bootstrap(clusters, lambda i: np.median(x[i]), 500, 1)
    assert a == b and a.lo <= a.estimate <= a.hi and a.n_valid == 500


def test_cluster_ci_wider_than_naive_with_correlated_rows():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 10)
    x = rng.normal(size=40).repeat(10)  # rows within a patient are identical
    clus = cluster_bootstrap(clusters, lambda i: x[i].mean(), 500, 0)
    naive = cluster_bootstrap(np.arange(400), lambda i: x[i].mean(), 500, 0)
    assert (clus.hi - clus.lo) > 2 * (naive.hi - naive.lo)


def test_permutation_stays_within_clusters():
    labels = np.array(list("aabbab"), dtype=object)
    groups = cluster_index([0, 0, 1, 1, 2, 2])
    out = permute_within_clusters(labels, groups, np.random.default_rng(0))
    for g in groups:
        assert sorted(out[g]) == sorted(labels[g])


def test_permutation_pvalue_detects_and_ignores():
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(50), 2)
    labels = np.tile(np.array(["m", "x"], dtype=object), 50)
    x_eff = rng.normal(size=100) + (labels == "x") * 2.0
    x_null = rng.normal(size=100)

    def stat_for(x):
        return lambda lab: abs(x[lab == "x"].mean() - x[lab == "m"].mean())

    _, p_eff = permutation_pvalue(labels, clusters, stat_for(x_eff), 199, 0)
    _, p_null = permutation_pvalue(labels, clusters, stat_for(x_null), 199, 0)
    assert p_eff <= 0.01 and p_null > 0.05


def test_holm():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_bad_n_boot():
    with pytest.raises(ValueError):
        cluster_bootstrap([1], lambda i: 0.0, 0, 0)


def test_vectorised_permuter_stays_within_clusters():
    from cxr.stats.bootstrap import _Permuter

    clusters = np.array([3, 1, 3, 2, 1, 3, 2])
    labels = np.array(list("abcdefg"), dtype=object)
    p = _Permuter(clusters)
    rng = np.random.default_rng(0)
    changed = False
    for _ in range(20):
        out = p.draw(labels, rng)
        for c in np.unique(clusters):
            assert sorted(out[clusters == c]) == sorted(labels[clusters == c])
        changed |= not np.array_equal(out, labels)
    assert changed
