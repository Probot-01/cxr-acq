"""T4.A2: Mondrian conformal calibration, directional p-values and Benjamini-Hochberg."""

import math

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from cxr.paper2.conformal import (
    MondrianConformal,
    bh_reject,
    conformal_pvalue,
    conformal_quantile,
    conformity,
    one_per_patient,
    stratum_labels,
)
from cxr.paper2.reference import QuantileReference
from tests.synthetic_t4 import pair_rows

ALPHA = 0.1
VIEWS = [("PA", "PA"), ("AP", "AP"), ("PA", "AP"), ("AP", "PA")]
POST = {"PA": "erect", "AP": "recumbent"}


def test_conformity_scores():
    e, ep, em = conformity([0.5, -2.0, 0.0], [-1, -1, -1], [1, 1, 1])
    assert list(ep) == [-0.5, -3.0, -1.0] and list(em) == [-1.5, 1.0, -1.0]
    assert list(e) == [-0.5, 1.0, -1.0]


def test_conformal_quantile_rank():
    s = np.arange(1, 10, dtype=float)  # n = 9: rank ceil(10 * 0.9) = 9
    assert conformal_quantile(s, ALPHA) == 9.0
    assert math.isinf(conformal_quantile(s[:8], ALPHA))  # n = 8: rank 9 > 8
    assert conformal_quantile(np.arange(1, 101, dtype=float), ALPHA) == 91.0  # ceil(101 * 0.9) = 91


def test_pvalue_formula():
    cal = np.sort(np.array([0.1, 0.2, 0.3, 0.4]))
    assert list(conformal_pvalue(cal, [0.25, 0.4, 1.0, -5.0])) == [3 / 5, 2 / 5, 1 / 5, 5 / 5]


@pytest.mark.parametrize("seed", range(5))
def test_bh_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(0, 1, 30), rng.uniform(0, 0.01, 10), [0.05, 0.05, 0.05]])
    rng.shuffle(p)
    for q in (0.05, 0.1, 0.2):
        assert (bh_reject(p, q) == multipletests(p, alpha=q, method="fdr_bh")[0]).all()


def test_bh_ignores_nan():
    p = np.array([0.001, np.nan, 0.04, 0.9])
    expect = multipletests(p[~np.isnan(p)], alpha=0.1, method="fdr_bh")[0]
    got = bh_reject(p, 0.1)
    assert not got[1] and (got[~np.isnan(p)] == expect).all()
    assert not bh_reject(np.array([np.nan]), 0.1).any()


def _strata_rows(rng, n_patients, rows_per_patient=3, small_fine=False):
    """Exchangeable stable rows; four view strata with different noise, a patient random effect,
    and (optionally) a rare posture so one fine stratum is small."""
    pid = np.repeat(np.arange(n_patients), rows_per_patient)
    v = np.array(VIEWS)[rng.integers(0, 4, n_patients)][pid]
    o0 = np.array([POST[x] for x in v[:, 0]], dtype=object)
    if small_fine:
        o0[(v[:, 0] == "AP") & (rng.random(len(pid)) < 0.05)] = "erect"
    sd = {"PA>PA": 0.5, "AP>AP": 1.0, "PA>AP": 2.0, "AP>PA": 3.0}
    k = pd.Series(v[:, 0]) + ">" + pd.Series(v[:, 1])
    effect = rng.normal(0, 0.5, n_patients)[pid]
    y = effect + k.map(sd).to_numpy() * rng.normal(size=len(pid))
    return pd.DataFrame({"subject_id": [f"s{i}" for i in pid], "v0": v[:, 0], "v1": v[:, 1], "o0": o0,
                         "o1": [POST[x] for x in v[:, 1]], "finding": "pleural_effusion", "delta_s": y})


def _iv(t):  # a deliberately poor reference: same interval for every stratum
    return pd.DataFrame({"q_lo": -np.ones(len(t)), "q_hi": np.ones(len(t))}, index=t.index)


def test_coverage_at_least_1_minus_alpha_in_every_stratum_over_200_repetitions():
    """Acceptance: exchangeable data, coverage >= 1 - alpha in each stratum (mean over 200 repetitions)."""
    rng = np.random.default_rng(0)
    covs = []
    for rep in range(200):
        cal, test = _strata_rows(rng, 1200), _strata_rows(rng, 2000)
        mc = MondrianConformal(ALPHA, n_min=200, mode="view_posture", seed=rep).calibrate(cal, _iv(cal))
        o = mc.apply(test, _iv(test))
        assert not o["small"].any()
        inside = (test["delta_s"] >= o["lo"]) & (test["delta_s"] <= o["hi"])
        covs.append(inside.groupby(o["stratum"]).mean())
    cov = pd.concat(covs, axis=1)
    assert len(cov) == 4
    se = cov.std(axis=1) / np.sqrt(cov.shape[1])
    assert (cov.mean(axis=1) >= 1 - ALPHA - 2 * se).all(), cov.mean(axis=1)
    # the uncalibrated interval misses badly in the noisy strata, so calibration did the work
    raw = pd.concat([((t["delta_s"].abs() <= 1).groupby(stratum_labels(t, "view")[1]).mean())
                     for t in [_strata_rows(rng, 2000)]], axis=1)
    assert raw.loc["AP>PA"].iloc[0] < 0.5


def test_pvalues_valid_under_null():
    rng = np.random.default_rng(1)
    rej_p, rej_m = [], []
    for rep in range(100):
        cal, test = _strata_rows(rng, 800), _strata_rows(rng, 500)
        o = MondrianConformal(ALPHA, 100, "view", seed=rep).calibrate(cal, _iv(cal)).apply(test, _iv(test))
        rej_p.append((o["p_plus"] <= ALPHA).mean())
        rej_m.append((o["p_minus"] <= ALPHA).mean())
    for r in (rej_p, rej_m):
        assert np.mean(r) <= ALPHA + 2 * np.std(r) / np.sqrt(len(r))


def test_fine_strata_only_when_large_enough_and_strata_partition():
    rng = np.random.default_rng(2)
    cal = _strata_rows(rng, 1600, small_fine=True)
    mc = MondrianConformal(ALPHA, n_min=200, mode="view_posture").calibrate(cal, _iv(cal))
    fine, coarse = stratum_labels(cal, "view_posture")
    n_pat = cal.groupby(fine)["subject_id"].nunique()
    assert mc.kept_fine_ == set(n_pat.index[n_pat >= 200])
    assert "AP>AP|erect>recumbent" not in mc.kept_fine_  # the rare posture falls back
    k = mc.assign(cal)
    assert k[fine == "AP>AP|erect>recumbent"].eq("AP>AP").all()
    # one calibration row per patient per stratum
    assert not mc.cal_rows_.duplicated(["subject_id", "stratum"]).any()
    assert mc.counts()["n_k"].sum() == len(mc.cal_rows_)


def test_small_stratum_flagged_and_uses_pooled_for_display():
    rng = np.random.default_rng(3)
    cal = _strata_rows(rng, 400)
    mc = MondrianConformal(ALPHA, n_min=150, mode="view").calibrate(cal, _iv(cal))
    test = _strata_rows(rng, 50)
    test.loc[test.index[:5], ["v0", "v1"]] = ["LATERAL", "PA"]  # never seen in calibration
    o = mc.apply(test, _iv(test))
    small = o["n_k"] < 150
    assert (o["small"] == small).all() and o.loc[test.index[:5], "n_k"].eq(0).all()
    assert np.allclose(o.loc[small, "Q_k"], mc.pooled_.Q)
    assert o[["p_plus", "p_minus"]].notna().all().all()


def test_one_per_patient_keeps_one_row_per_key():
    df = pd.DataFrame({"subject_id": list("aaabbc"), "k": list("xxyxxx"), "v": range(6)})
    out = one_per_patient(df, "k", np.random.default_rng(0))
    assert sorted(zip(out["subject_id"], out["k"], strict=True)) == [("a", "x"), ("a", "y"), ("b", "x"), ("c", "x")]


def test_conformal_corrects_raw_lightgbm_undercoverage():
    rng = np.random.default_rng(4)
    fit, cal, test = pair_rows(5000, rng), pair_rows(3000, rng), pair_rows(20000, rng)
    ref = QuantileReference(ALPHA, "lgbm", {"n_estimators": 200, "num_leaves": 15, "min_data_in_leaf": 50}).fit(fit)
    raw = ref.interval(test)
    raw_cov = ((test["delta_s"] >= raw["q_lo"]) & (test["delta_s"] <= raw["q_hi"])).mean()
    o = MondrianConformal(ALPHA, 200, "view_posture").calibrate(cal, ref.interval(cal)).apply(test, raw)
    inside = (test["delta_s"] >= o["lo"]) & (test["delta_s"] <= o["hi"])
    per = inside.groupby(o["stratum"]).mean()
    assert raw_cov < 1 - ALPHA
    assert (per >= 1 - ALPHA - 0.015).all(), per
