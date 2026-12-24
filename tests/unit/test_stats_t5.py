"""Clopper-Pearson bounds, Holm adjustment and cluster-bootstrap weights (T5.A1, T5.A2)."""

import numpy as np
import pytest

from cxr.stats.binomial import binom_cdf, cp_lower, cp_upper
from cxr.stats.resampling import cluster_weights, holm


@pytest.mark.parametrize("x,n,conf,expected", [
    (5, 20, 0.95, 0.4555824040017489),     # Beta(0.95; x+1, n-x), computed with SciPy
    (12, 100, 0.975, 0.20023568361996882),
    (0, 10, 0.95, 1 - 0.05 ** 0.1),         # closed form for x = 0
])
def test_cp_upper_matches_beta_quantile(x, n, conf, expected):
    assert cp_upper(x, n, conf) == pytest.approx(expected, abs=1e-8)


def test_cp_lower_and_edges():
    assert cp_lower(5, 20, 0.95) == pytest.approx(0.10408083591013609, abs=1e-8)
    assert cp_lower(0, 10) == 0.0 and cp_upper(10, 10) == 1.0
    assert cp_lower(10, 10, 0.95) == pytest.approx(0.05 ** 0.1, abs=1e-8)
    assert np.isnan(cp_upper(0, 0))
    with pytest.raises(ValueError):
        cp_upper(3, 2)


def test_cp_bound_is_exact():
    # at the upper bound, P(X <= x) equals 1 - confidence
    u = cp_upper(7, 50, 0.95)
    assert binom_cdf(7, 50, u) == pytest.approx(0.05, abs=1e-8)


def test_holm_known_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    out = holm([0.2, np.nan])
    assert out[0] == pytest.approx(0.2) and np.isnan(out[1])


def test_cluster_weights_resample_patients():
    clusters = np.array(["a", "a", "b", "c", "c", "c"])
    w = cluster_weights(clusters, 50, seed=1)
    assert w.shape == (50, 6)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 5]).all()  # rows of a patient move together
    per_cluster = w[:, [0, 2, 3]]
    assert (per_cluster.sum(axis=1) == 3).all()  # three patients drawn per replicate
    assert (cluster_weights(clusters, 50, seed=1) == w).all()
