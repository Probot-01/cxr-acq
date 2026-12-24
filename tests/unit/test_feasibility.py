"""T3.A1: counts, quality metrics and the mechanical GO / NARROW / STOP-reframe rule."""

import pandas as pd
import pytest

from cxr.paper2.feasibility import (
    FeasibilityThresholds,
    check_benchmark,
    counts_table,
    decide,
    decision_markdown,
    quality_table,
)
from cxr.paper2.pairs import c1_frame, c2_frame, transition
from cxr.shared.contracts import get_contract, validate
from tests.synthetic_p2 import build

TH = FeasibilityThresholds(c2_matched_min=2000, c2_mismatched_min=500, mscxrt_mismatched_min=100,
                           c2_overall_min=2000, n2_precision_min=0.8)


def counts_with(c2: dict, ms: dict | None) -> pd.DataFrame:
    rows = [{"source": "C2", "transition": k, "posture": "all", "n_pairs": v, "n_patients": 1, "n_labels": v}
            for k, v in c2.items()]
    rows.append({"source": "C2", "transition": "ALL", "posture": "all", "n_pairs": sum(c2.values()),
                 "n_patients": 1, "n_labels": 1})
    for k, v in (ms or {}).items():
        rows.append({"source": "MS-CXR-T", "transition": k, "posture": "all", "n_pairs": v, "n_patients": 1,
                     "n_labels": v})
    return pd.DataFrame(rows)


GOOD_C2 = {"PA>PA": 3000, "AP>AP": 4000, "PA>AP": 600, "AP>PA": 700}
GOOD_MS = {"PA>AP": 120, "AP>PA": 150}


def test_synthetic_tables_follow_contracts():
    t = build(40)
    for name in ("split", "images", "pairs", "retakes", "stable_pairs", "scores", "zones"):
        validate(t[name], get_contract(name))


def test_transition_labels():
    v0 = pd.Series(["PA", "AP", "LATERAL", "UNKNOWN"])
    v1 = pd.Series(["AP", "AP", "PA", "PA"])
    assert list(transition(v0, v1)) == ["PA>AP", "AP>AP", "other", "unknown"]


def test_go():
    d = decide(counts_with(GOOD_C2, GOOD_MS), TH, 0.9)
    assert d.outcome == "GO" and not d.provisional


def test_narrow_when_one_mismatched_stratum_low():
    d = decide(counts_with({**GOOD_C2, "AP>PA": 499}, GOOD_MS), TH, 0.9)
    assert d.outcome == "NARROW" and "AP>PA=499" in d.reasons[-1]


def test_stop_when_c2_overall_low():
    d = decide(counts_with({"PA>PA": 900, "AP>AP": 900, "PA>AP": 50, "AP>PA": 50}, GOOD_MS), TH, 0.9)
    assert d.outcome == "STOP-reframe"


def test_stop_when_precision_low_even_if_counts_good():
    assert decide(counts_with(GOOD_C2, GOOD_MS), TH, 0.79).outcome == "STOP-reframe"


def test_missing_precision_is_provisional():
    d = decide(counts_with(GOOD_C2, GOOD_MS), TH, None)
    assert d.outcome == "GO" and d.provisional


def test_case_outside_the_rules_is_unresolved_not_guessed():
    # matched stratum too small and MS-CXR-T missing: neither GO, NARROW nor STOP applies
    d = decide(counts_with({**GOOD_C2, "PA>PA": 1500}, None), TH, 0.9)
    assert d.outcome == "UNRESOLVED"
    assert "PA>PA=1500" in d.reasons[-1] and "MS-CXR-T PA>AP=missing" in d.reasons[-1]


def test_boundaries_are_inclusive():
    c2 = {"PA>PA": 2000, "AP>AP": 2000, "PA>AP": 500, "AP>PA": 500}
    assert decide(counts_with(c2, {"PA>AP": 100, "AP>PA": 100}), TH, 0.8).outcome == "GO"


def test_counts_on_synthetic_tables_exclude_test_and_count_distinct_pairs():
    t = build(40)
    c1 = c1_frame(t["retakes"], t["images"], t["split"])
    c2 = c2_frame(t["stable_pairs"], t["pairs"], t["split"])
    assert "test" not in set(c1["split"]) | set(c2["split"])
    counts = counts_table(c1, c2, check_benchmark(t["benchmark_pairs"]))
    allc2 = counts[(counts.source == "C2") & (counts.transition == "ALL")].iloc[0]
    assert allc2.n_pairs == c2["pair_id"].nunique() and allc2.n_labels == len(c2)
    # four transitions plus ALL always present per source, and missing ImaGenome gold is NA, not 0
    for src in ("C1", "C2", "MS-CXR-T", "ImaGenome-gold"):
        assert set(counts[(counts.source == src) & (counts.posture == "all")].transition) == {
            "PA>PA", "AP>AP", "PA>AP", "AP>PA", "ALL"}
    assert counts[counts.source == "ImaGenome-gold"]["n_pairs"].isna().all()
    ms = counts[(counts.source == "MS-CXR-T") & (counts.posture == "all")].set_index("transition")["n_pairs"]
    assert ms["PA>AP"] == 5 and ms["AP>AP"] == 5 and ms["PA>PA"] == 0
    # posture strata appear where posture is known
    assert ((counts.source == "C2") & (counts.posture == "erect>recumbent")).any()


def test_quality_mask_pass_rate():
    t = build(40)
    c1 = c1_frame(t["retakes"], t["images"], t["split"])
    c2 = c2_frame(t["stable_pairs"], t["pairs"], t["split"])
    q = quality_table(c1, c2, t["zones"], ["RCP", "LCP"]).set_index(["population", "metric"])
    assert q.loc[("C1", "mask_pass"), "rate"] == 1.0
    assert 0 < q.loc[("C2", "mask_pass"), "rate"] < 1  # patients with i % 10 == 9 fail LCP
    assert q.loc[("C2", "view_unknown"), "numerator"] == 0
    no_zones = quality_table(c1, c2, None, ["RCP"]).set_index(["population", "metric"])
    assert pd.isna(no_zones.loc[("C2", "mask_pass"), "rate"])


def test_benchmark_table_checked():
    with pytest.raises(ValueError, match="lacks columns"):
        check_benchmark(pd.DataFrame({"source": ["MS-CXR-T"]}))
    with pytest.raises(ValueError, match="unknown benchmark"):
        check_benchmark(pd.DataFrame({"source": ["x"], "pair_key": ["a"], "v0": ["PA"], "v1": ["AP"]}))


def test_test_split_refused():
    t = build(8)
    with pytest.raises(ValueError, match="test is locked"):
        c2_frame(t["stable_pairs"], t["pairs"], t["split"], splits=["fit", "test"])


def test_decision_markdown_contains_counts():
    counts = counts_with(GOOD_C2, GOOD_MS)
    text = decision_markdown(decide(counts, TH, 0.9), counts, TH, "run-x", 0.9, "2027-01-01")
    assert "GO" in text and "| PA>AP | 600 | 120 |" in text and "run-x" in text
