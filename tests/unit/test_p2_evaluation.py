"""Paper 2 evaluation metrics (E2.2-E2.4) on hand-made tables and on the repository fixtures."""

import numpy as np
import pandas as pd
import pytest

from cxr.paper2.evaluation import (
    EvaluationInputError,
    calls_at,
    detection_metrics,
    directional_scores,
    false_change_by_stratum,
    finding_level,
    join_stable,
    match_labels,
    matched_comparison,
    matched_threshold,
    pair_strata,
    risk_coverage,
    select_run,
    weighted_fcr,
    worst_stratum,
)
from cxr.shared.io import read_table

STRATA = ["PA>PA", "AP>AP", "PA>AP", "AP>PA"]


def _pairs(rows):
    return pd.DataFrame(rows, columns=["pair_id", "subject_id", "v0", "v1", "o0", "o1"])


def test_pair_strata_views_other_and_posture():
    p = _pairs([("a", "s1", "PA", "AP", "erect", "recumbent"), ("b", "s1", "LATERAL", "PA", "erect", "erect")])
    s = pair_strata(p, STRATA, cross_posture=False)
    assert s["a"] == "PA>AP" and s["b"] == "other"
    s2 = pair_strata(p, STRATA, cross_posture=True)
    assert s2["a"] == "PA>AP|erect>recumbent" and s2["b"] == "other"


def test_false_change_rate_on_repository_fixtures(fixtures_dir, current_hash, split_df):
    """The fixture C13 holds one of each decision on the six C11 stable rows (fit patients)."""
    pairs = read_table("pairs", fixtures_dir / "C03_pairs.parquet")
    stable = read_table("stable_pairs", fixtures_dir / "C11_stable_pairs.parquet", current_split_hash=current_hash)
    dec = select_run(read_table("p2_decisions", fixtures_dir / "C13_p2_decisions.parquet",
                                current_split_hash=current_hash), None)
    j = join_stable(stable, dec, pair_strata(pairs, STRATA, False))
    for den, expected in (("all", 4 / 6), ("decided", 4 / 5)):
        per = false_change_by_stratum(j, ["C2"], STRATA, den, 0.95)
        tot = per[per["n_rows"] > 0]
        assert tot["n_false_change"].sum() == 4 and tot["n_indeterminate"].sum() == 1
        pooled = tot["n_false_change"].sum() / tot["n_denominator"].sum()
        assert pooled == pytest.approx(expected)


def _joined(decisions, strata, pops=None):
    n = len(decisions)
    return pd.DataFrame({"pair_id": [f"p{i}" for i in range(n)], "finding": "consolidation", "zone": "RLZ",
                         "population": pops or ["C2"] * n, "decision": decisions, "stratum": strata})


def test_worst_stratum_ignores_other_and_checks_bound():
    j = _joined(["worse", "stable", "stable", "stable", "new", "new", "worse"],
                ["PA>PA", "PA>PA", "AP>AP", "AP>AP", "other", "other", "other"])
    per = false_change_by_stratum(j, ["C2"], STRATA, "all", 0.95)
    assert set(per["stratum"]) == set(STRATA) | {"other"}
    w = worst_stratum(per, alpha=0.1, max_upper_bound=0.12).iloc[0]
    assert w["worst_stratum"] == "PA>PA" and w["worst_fcr"] == 0.5
    assert w["n_strata"] == 2 and not w["all_strata_within_bound"] and w["exceeds_alpha"]


def test_populations_c1_c2_and_pooled():
    j = _joined(["worse", "stable", "stable", "stable"], ["AP>AP"] * 4, pops=["C1", "C1", "C2", "C2"])
    per = false_change_by_stratum(j, ["C1", "C2", "C1+C2"], STRATA, "all", 0.95).set_index(["population", "stratum"])
    assert per.loc[("C1", "AP>AP"), "fcr"] == 0.5
    assert per.loc[("C2", "AP>AP"), "fcr"] == 0.0
    assert per.loc[("C1+C2", "AP>AP"), "fcr"] == 0.25


def test_join_stable_needs_every_decision():
    stable = pd.DataFrame({"pair_id": ["a", "b"], "finding": "consolidation", "zone": "RLZ", "population": "C2"})
    dec = pd.DataFrame({"pair_id": ["a"], "finding": "consolidation", "zone": "RLZ", "decision": "stable"})
    with pytest.raises(EvaluationInputError, match="no decision"):
        join_stable(stable, dec, pd.Series({"a": "PA>PA", "b": "PA>PA"}))


def test_select_run_requires_run_id_when_several():
    d = pd.DataFrame({"pair_id": ["a", "a"], "finding": "x", "zone": "RLZ", "run_id": ["r1", "r2"]})
    with pytest.raises(EvaluationInputError):
        select_run(d, None)
    assert len(select_run(d, "r2")) == 1


def _dec(rows):
    return pd.DataFrame(rows, columns=["pair_id", "finding", "zone", "decision", "delta_s", "q_lo", "q_hi", "Q_k"])


def test_finding_level_rules():
    d = _dec([
        ("p1", "f", "RLZ", "worse", 3, -1, 1, 0), ("p1", "f", "LLZ", "stable", 0, -1, 1, 0),   # worse
        ("p2", "f", "RLZ", "new", 3, -1, 1, 0), ("p2", "f", "LLZ", "resolved", -3, -1, 1, 0),  # conflict
        ("p3", "f", "RLZ", "stable", 0, -1, 1, 0), ("p3", "f", "LLZ", "indeterminate", 0, -1, 1, 0),
        ("p4", "f", "RLZ", "stable", 0.5, -1, 1, 0), ("p4", "f", "LLZ", "stable", -0.2, -1, 1, 0),
        ("p5", "f", "RLZ", "resolved", -2, -1, 1, 0.5),
    ])
    sp, sm = directional_scores(d, "margin")
    fl = finding_level(d, sp, sm).set_index("pair_id")
    assert fl["call"].to_dict() == {"p1": "worse", "p2": "indeterminate", "p3": "indeterminate", "p4": "stable",
                                    "p5": "improved"}
    # recomputing calls at threshold 0 reproduces the decisions made by "outside the band"
    assert list(calls_at(fl["a"].to_numpy(), fl["b"].to_numpy(), fl["any_ind"].to_numpy(), 0.0)) == list(fl["call"])
    assert fl.loc["p5", "b"] == pytest.approx(0.5)  # (q_lo - Q_k) - delta = -1.5 + 2
    assert np.isneginf(sp[5]) and np.isneginf(sm[5])  # indeterminate never re-called


def test_matched_threshold_smallest_within_target():
    s = np.array([5.0, 4.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0])
    ind = np.zeros(10, bool)
    t = matched_threshold(s, ind, 0.3, "all")
    assert t == 3.0 and weighted_fcr(s, ind, t, "all") == pytest.approx(0.3)
    t = matched_threshold(s, ind, 0.2, "all")  # the tie at 4.0 cannot be split: stays at 0.1, never above
    assert t == 4.0 and weighted_fcr(s, ind, t, "all") == pytest.approx(0.1)
    assert matched_threshold(s, ind, 1.0, "all") == -np.inf
    # weights act like duplicated rows
    w = np.array([2, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    dup = np.concatenate([[5.0], s])
    assert matched_threshold(s, ind, 0.25, "all", w) == matched_threshold(dup, np.zeros(11, bool), 0.25, "all")


def test_matched_threshold_indeterminate_denominator():
    s = np.array([3.0, 2.0, 1.0, 0.0])
    ind = np.array([False, False, False, True])
    assert matched_threshold(s, ind, 1 / 3, "decided") == 2.0
    assert matched_threshold(s, ind, 0.25, "all") == 2.0


def test_detection_metrics_with_abstention():
    label = np.array(["worse", "worse", "stable", "improved", "improved"])
    call = np.array(["worse", "indeterminate", "stable", "improved", "stable"])
    m = detection_metrics(label, call)
    assert m["recall_worse"] == 0.5 and m["recall_worse_decided"] == 1.0
    assert m["recall_improved"] == 0.5 and m["indeterminate_rate"] == pytest.approx(0.2)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert m["macro_f1"] == pytest.approx(2 / 3)  # F1 = 2/3 for each class here


def test_risk_coverage_orders_by_confidence():
    label = np.array(["worse", "stable", "stable", "improved"])
    call = np.array(["worse", "worse", "stable", "indeterminate"])
    conf = np.array([3.0, 0.1, 2.0, 9.0])
    curve, aurc = risk_coverage(label, call, conf, points=3)
    assert curve["coverage"].iloc[-1] == pytest.approx(0.75)
    assert list(curve["risk"]) == pytest.approx([0.0, 0.0, 1 / 3])
    assert aurc == pytest.approx((0 + 0 + 1 / 3) / 3)


def test_match_labels_checks():
    pairs = pd.DataFrame({"pair_id": ["p1"], "subject_id": ["s1"]})
    fl = pd.DataFrame({"pair_id": ["p1"], "finding": ["f"], "call": ["worse"]})
    lab = pd.DataFrame({"benchmark": ["b"], "pair_id": ["p1"], "finding": ["f"], "label": ["worse"]})
    assert match_labels(lab, fl, pairs)["subject_id"].iloc[0] == "s1"
    with pytest.raises(EvaluationInputError):
        match_labels(lab.assign(label="new"), fl, pairs)
    with pytest.raises(EvaluationInputError):
        match_labels(lab.assign(finding="g"), fl, pairs)


def test_matched_comparison_against_itself_is_zero():
    rng = np.random.default_rng(0)
    n = 200
    ds = rng.normal(0, 1, n)
    stab = _dec([(f"s{i}", "f", "RLZ", "worse" if ds[i] > 1.64 else ("improved" if ds[i] < -1.64 else "stable"),
                  ds[i], -1.64, 1.64, 0.0) for i in range(n)])
    lab_ds = np.r_[rng.normal(3, 1, 30), rng.normal(-3, 1, 30)]
    labd = _dec([(f"l{i}", "f", "RLZ", "worse" if v > 1.64 else ("improved" if v < -1.64 else "stable"),
                  v, -1.64, 1.64, 0.0) for i, v in enumerate(lab_ds)])
    sp, sm = directional_scores(labd, "margin")
    fl = finding_level(labd, sp, sm)
    truth = {f"l{i}": ("worse" if v > 0 else "improved") for i, v in enumerate(lab_ds)}
    labels = pd.DataFrame({"benchmark": "b", "pair_id": fl["pair_id"], "finding": "f",
                           "label": fl["pair_id"].map(truth)})
    pairs = pd.DataFrame({"pair_id": list(fl["pair_id"]), "subject_id": [f"u{i % 20}" for i in range(60)]})
    ml = match_labels(labels, fl, pairs)
    sps, sms = directional_scores(stab, "margin")
    res = matched_comparison(stab["decision"], ml, np.maximum(sps, sms), np.zeros(n, bool), ml,
                             np.array([f"v{i % 50}" for i in range(n)]), "all", 0.03, 200, 0, 0.95)
    assert (res["diff"] == 0).all()
    assert (res["comparator_fcr"] <= res["target_fcr"] + 1e-12).all()
    assert (res["p_holm"] < 0.05).all()  # identical methods are non-inferior at margin 0.03
