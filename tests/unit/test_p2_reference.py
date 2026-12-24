"""T4.A1: Paper 2 input table, quantile reference, baselines B2.0-B2.3 and the shared evaluation."""

import numpy as np
import pandas as pd
import pytest

from cxr.paper2.baselines import GaussianZ, GlobalThreshold, Unconditional, ViewOnly, view_transition
from cxr.paper2.inputs import build_pair_table
from cxr.paper2.reference import QuantileReference, evaluate, pinball, tune_lgbm
from tests.synthetic_t4 import pair_rows

ALPHA = 0.1
FAST = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 50}
# shallow trees: with deeper trees raw LightGBM quantiles under-cover by 2-3 points at n = 5,000
# (0.87-0.88 at 90%); the conformal step (T4.A2) corrects that, see test_p2_conformal.py
SHALLOW = {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 3, "min_data_in_leaf": 100}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return pair_rows(5000, rng), pair_rows(2000, rng), pair_rows(20000, rng)


@pytest.fixture(scope="module")
def fitted(data):
    fit, val, _ = data
    return {
        "reference_lgbm": QuantileReference(ALPHA, "lgbm", SHALLOW).fit(fit),
        "reference_linear": QuantileReference(ALPHA, "linear").fit(fit),
        "B2.0": GlobalThreshold(ALPHA).fit(val),
        "B2.1": Unconditional(ALPHA).fit(fit),
        "B2.2": ViewOnly(ALPHA).fit(fit),
        "B2.3": GaussianZ(ALPHA, FAST).fit(fit),
    }


def test_pinball_known_values():
    assert pinball([1.0], [0.0], 0.9) == pytest.approx(0.9)
    assert pinball([-1.0], [0.0], 0.9) == pytest.approx(0.1)
    assert pinball([0.0, 2.0], [1.0, 1.0], 0.5) == pytest.approx(0.5)


def test_all_methods_share_interface_and_cover_within_two_points(fitted, data):
    """Acceptance: n = 5,000 fit rows, true quantiles known; coverage within 2 points of 90%."""
    test = data[2]
    for name, m in fitted.items():
        iv = m.interval(test)
        assert list(iv.columns) == ["q_lo", "q_hi"] and iv.index.equals(test.index), name
        assert (iv["q_lo"] <= iv["q_hi"]).all(), name
        ev = evaluate(name, test["delta_s"], iv["q_lo"], iv["q_hi"], view_transition(test), ALPHA)
        cov = ev.set_index("stratum").loc["ALL", "coverage"]
        assert abs(cov - (1 - ALPHA)) <= 0.02, (name, cov)


def test_conditional_methods_track_true_quantiles(fitted, data):
    """The LightGBM reference and B2.3 recover the true conditional bounds (Gaussian truth)."""
    test = data[2]
    sd = (test["true_hi"] - test["true_lo"]).mean()
    for name in ("reference_lgbm", "B2.3"):
        iv = fitted[name].interval(test)
        err = 0.5 * ((iv["q_lo"] - test["true_lo"]).abs().mean() + (iv["q_hi"] - test["true_hi"]).abs().mean())
        assert err < 0.15 * sd, (name, err, sd)
    # and they beat the unconditional baseline on pinball loss
    y = test["delta_s"]
    loss = {n: evaluate(n, y, *fitted[n].interval(test).T.to_numpy(), "all").loc[0, "pinball"]
            for n in ("reference_lgbm", "B2.1")}
    assert loss["reference_lgbm"] < loss["B2.1"]


def test_view_only_is_per_transition(fitted, data):
    test = data[2]
    iv = fitted["B2.2"].interval(test)
    k = view_transition(test)
    assert iv.groupby(k)["q_hi"].nunique().eq(1).all()
    assert iv.groupby(k)["q_hi"].first().nunique() == 4


def test_global_threshold_is_symmetric_per_finding(fitted, data):
    iv = fitted["B2.0"].interval(data[2])
    assert np.allclose(iv["q_lo"], -iv["q_hi"])
    assert set(fitted["B2.0"].thresholds_) == {"pleural_effusion", "consolidation"}


def test_evaluate_reports_every_stratum_and_all():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    ev = evaluate("m", y, y - 1, y + 1, ["a", "a", "b", "b"], ALPHA)
    assert list(ev["stratum"]) == ["ALL", "a", "b"] and (ev["coverage"] == 1).all()
    assert list(ev.columns) == ["method", "stratum", "n", "coverage", "mean_width", "pinball_lo",
                                "pinball_hi", "pinball"]


def test_unknown_method_raises(data):
    with pytest.raises(ValueError):
        QuantileReference(method="forest").fit(data[0])


def test_tune_lgbm_picks_grid_minimum(data):
    fit, val, _ = data
    best, res = tune_lgbm(fit.iloc[:1500], val.iloc[:800], {"num_leaves": [3, 7]}, ALPHA,
                          {"n_estimators": 100, "min_data_in_leaf": 50})
    assert len(res) == 2 and best["num_leaves"] == res.loc[0, "num_leaves"]
    assert res["val_pinball"].is_monotonic_increasing


def test_linear_reference_handles_missing_descriptor(data):
    fit, _, test = data
    m = QuantileReference(ALPHA, "linear").fit(fit)
    t = test.iloc[:10].copy()
    t.loc[t.index[0], "dg_g_rot"] = np.nan
    assert np.isfinite(m.interval(t).to_numpy()).all()


def test_build_pair_table_on_fixtures(fixtures_dir):
    r = lambda n: pd.read_parquet(fixtures_dir / f"{n}.parquet")  # noqa: E731
    t = build_pair_table(r("C03_pairs"), r("C05_split"), r("C09_scores"), r("C10_acq"), r("C07_zones"),
                         r("C06_labels_n1"), r("C11_stable_pairs"))
    split = r("C05_split").set_index("subject_id")["split"]
    assert len(t) > 0 and not (t["subject_id"].map(split) == "test").any()
    assert np.allclose(t["delta_s"], t["s1"] - t["s0"])
    assert set(t["prior_state"]) <= {"POS", "NEG", "UNC", "UNM"}
    lab = r("C06_labels_n1").set_index(["study_id", "finding", "zone"])["state"]
    for row in t.itertuples():  # a missing label is UNM, never NEG
        key = (row.prior_study, row.finding, row.zone)
        assert row.prior_state == (lab[key] if key in lab.index else "UNM")
    st = r("C11_stable_pairs")
    stable_keys = set(zip(st["pair_id"], st["finding"], st["zone"], strict=True))
    assert t["stable"].tolist() == [k in stable_keys for k in zip(t["pair_id"], t["finding"], t["zone"],
                                                                     strict=True)]
    assert {"g0_g_rot", "dg_g_rot", "log_dt", "mask_ok", "ood"} <= set(t.columns)
