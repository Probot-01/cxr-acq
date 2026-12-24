"""T4.A2: six-way decision rule, C13 output and the val checks."""

import numpy as np
import pandas as pd
import pytest

from cxr.paper2.conformal import MondrianConformal
from cxr.paper2.decide import (
    decide,
    decision_distribution,
    descriptor_bounds,
    false_change_rate,
    known_absent,
    suggest_w_max,
    to_c13,
)
from cxr.paper2.inputs import descriptor_columns
from cxr.paper2.reference import QuantileReference
from cxr.shared.contracts import get_contract, validate
from tests.synthetic_t4 import pair_rows

ALPHA = 0.1
DCOLS = descriptor_columns()
THR = {"pleural_effusion": 0.3, "consolidation": 0.3}


def _cal_out(n, p_plus, p_minus, small=False, width=1.0, stratum="PA>PA"):
    return pd.DataFrame({"stratum": stratum, "n_k": 50 if small else 500, "small": small, "Q_k": 0.1,
                         "lo": -width / 2, "hi": width / 2, "width": width,
                         "p_plus": p_plus, "p_minus": p_minus}, index=range(n))


def _rows(n, pair_ids=None, **kw):
    t = pair_rows(n, np.random.default_rng(0)).reset_index(drop=True)
    if pair_ids is not None:
        t["pair_id"] = pair_ids
    for k, v in kw.items():
        t[k] = v
    return t


@pytest.fixture
def bounds():
    return descriptor_bounds(pair_rows(5000, np.random.default_rng(9)), DCOLS, 0.0, 100.0)


def _decide(t, co, bounds, w_max=None):
    iv = pd.DataFrame({"q_lo": -0.1, "q_hi": 0.1}, index=t.index)
    return decide(t, iv, co, bounds.assign(**{c: [-1e9, 1e9] for c in DCOLS}), w_max or {}, THR, 0.1)


def test_indeterminate_reasons(bounds):
    t = _rows(6, mask_ok=[True, False, True, True, True, True], ood=[False, False, True, False, False, False])
    co = _cal_out(6, 0.001, 0.9)
    co.loc[3, "small"] = True
    co.loc[4, "width"] = 5.0
    real_bounds = descriptor_bounds(pair_rows(5000, np.random.default_rng(9)), DCOLS, 1.0, 99.0)
    t.loc[5, "dg_g_rot"] = 50.0  # far outside the calibration range
    iv = pd.DataFrame({"q_lo": -0.1, "q_hi": 0.1}, index=t.index)
    d = decide(t, iv, co, real_bounds, {"pleural_effusion": 2.0, "consolidation": 2.0}, THR, 0.1)
    assert d.loc[1, "reason"] == "mask_failure"
    assert d.loc[2, "reason"] == "ood_descriptor"
    assert d.loc[3, "reason"] == "small_stratum"
    assert d.loc[4, "reason"] == "width_above_wmax"
    assert d.loc[5, "reason"] == "ood_descriptor"
    assert (d.loc[1:, "decision"] == "indeterminate").all()
    assert d.loc[0, "decision"] in ("worse", "new") and pd.isna(d.loc[0, "reason"])


def test_every_indeterminate_row_has_a_reason_and_only_those(bounds):
    rng = np.random.default_rng(5)
    n = 300
    t = _rows(n, pair_ids=[f"p{i // 6}" for i in range(n)], mask_ok=rng.random(n) > 0.1, ood=rng.random(n) < 0.05)
    co = _cal_out(n, rng.uniform(0, 1, n), rng.uniform(0, 1, n))
    co["small"] = rng.random(n) < 0.1
    d = _decide(t, co, bounds)
    ind = d["decision"] == "indeterminate"
    assert ind.any() and d.loc[ind, "reason"].notna().all() and d.loc[~ind, "reason"].isna().all()


@pytest.mark.parametrize("state,s0,expect", [
    ("NEG", 0.9, "new"),        # report says absent
    ("UNM", 0.1, "new"),        # not mentioned, score below the absent threshold
    ("UNM", 0.5, "worse"),      # not mentioned and the image is ambiguous: never new
    ("POS", 0.1, "worse"),      # reported present
    ("UNC", 0.1, "worse"),
])
def test_new_only_if_prior_known_absent(bounds, state, s0, expect):
    t = _rows(1, prior_state=state, s0=s0, finding="pleural_effusion")
    d = _decide(t, _cal_out(1, 0.001, 0.99), bounds)
    assert d.loc[0, "decision"] == expect


@pytest.mark.parametrize("state,s1,expect", [("NEG", 0.9, "resolved"), ("UNM", 0.1, "resolved"),
                                             ("UNM", 0.5, "improved"), ("POS", 0.1, "improved")])
def test_resolved_only_if_current_known_absent(bounds, state, s1, expect):
    t = _rows(1, current_state=state, s1=s1, finding="pleural_effusion")
    d = _decide(t, _cal_out(1, 0.99, 0.001), bounds)
    assert d.loc[0, "decision"] == expect


def test_no_absent_threshold_means_unm_is_never_absent():
    st, sc, f = pd.Series(["UNM", "NEG"]), pd.Series([0.0, 0.9]), pd.Series(["pneumothorax"] * 2)
    assert list(known_absent(st, sc, f, {})) == [False, True]


def test_bh_runs_within_each_study_pair(bounds):
    # pair A: one test at p = 0.02 among 5 null rows (12 tests): BH threshold 0.1/12 -> not rejected
    # pair B: the same p-value alone (2 tests): 0.02 <= 0.1/2 -> rejected
    t = _rows(7, pair_ids=["A"] * 6 + ["B"])
    co = _cal_out(7, [0.02, 0.9, 0.9, 0.9, 0.9, 0.9, 0.02], 0.95)
    d = _decide(t, co, bounds)
    assert d.loc[0, "decision"] == "stable" and d.loc[6, "decision"] in ("worse", "new")


def test_indeterminate_rows_do_not_enter_bh(bounds):
    t = _rows(3, pair_ids=["A"] * 3, mask_ok=[True, False, False])
    d = _decide(t, _cal_out(3, [0.04, 0.001, 0.001], 0.95), bounds)
    assert d.loc[0, "decision"] in ("worse", "new")  # 0.04 <= 0.1 * 1/2 with only its own two tests


def test_c13_output_is_valid(bounds):
    t = _rows(20, pair_ids=[f"p{i // 4}" for i in range(20)], mask_ok=[True, False] * 10,
              finding=["pleural_effusion", "consolidation"] * 10, zone=(["RLZ"] * 2 + ["LLZ"] * 2) * 5)
    iv = pd.DataFrame({"q_lo": -0.1, "q_hi": 0.1}, index=t.index)
    d = _decide(t, _cal_out(20, np.linspace(0, 1, 20), 0.9), bounds)
    c13 = to_c13(t, iv, d, "p2-T4.A2-test")
    validate(c13, get_contract("p2_decisions"))
    dist = decision_distribution(d)
    assert dist.set_index("stratum").loc["ALL", "n"] == 20
    assert dist.set_index("stratum").loc["ALL", "reason_mask_failure"] == 10


def test_suggest_w_max():
    ch = pd.DataFrame({"finding": ["a", "a", "a", "b"], "delta_s": [0.1, -0.2, 0.3, 0.5]})
    assert suggest_w_max(ch, 2.0).to_dict() == pytest.approx({"a": 0.4, "b": 1.0})


def test_false_change_rate_at_or_below_alpha_on_stable_pairs():
    """Acceptance (on synthetic val): false-change rate <= alpha within binomial error per stratum."""
    rng = np.random.default_rng(6)

    def rows(n_pairs):  # six (finding, zone) rows per pair, one pair per patient
        t = pair_rows(n_pairs * 6, rng)
        t["pair_id"] = [f"pp{i // 6}" for i in range(len(t))]
        t["subject_id"] = [f"pt{i // 6}" for i in range(len(t))]
        for c in ("v0", "v1", "o0", "o1", "log_dt") + tuple(c for c in t if c.startswith(("g0_", "dg_"))):
            t[c] = t.groupby("pair_id")[c].transform("first")
        return t

    fit, cal, val = pair_rows(5000, rng), rows(1500), rows(1500)
    ref = QuantileReference(ALPHA, "lgbm", {"n_estimators": 200, "num_leaves": 7, "min_data_in_leaf": 50}).fit(fit)
    mc = MondrianConformal(ALPHA, 200, "view_posture").calibrate(cal, ref.interval(cal))
    iv = ref.interval(val)
    d = decide(val, iv, mc.apply(val, iv), descriptor_bounds(cal, DCOLS), {}, THR, 0.1)
    fcr = false_change_rate(d, val["stable"], ALPHA, 200)
    checked = fcr[fcr["checked"] & (fcr["stratum"] != "ALL")]
    assert len(checked) == 4 and checked["ok"].all(), fcr
    assert fcr.set_index("stratum").loc["ALL", "rate"] <= ALPHA
