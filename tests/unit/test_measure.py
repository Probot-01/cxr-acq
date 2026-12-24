"""T3.A2: delta_s, per-stratum summaries, comparisons, permutation test, reframing rule, E2.0b."""

import numpy as np
import pandas as pd
import pytest

from cxr.paper2.measure import (
    MeasureSettings,
    compare,
    delta_table,
    permutation_tests,
    reframing_rule,
    spearman,
    summarise,
    taix_check,
)
from cxr.paper2.pairs import c1_frame, c2_frame
from tests.synthetic_p2 import build

ST = MeasureSettings(logit_clip=(-8.0, 8.0), n_boot=200, n_perm=99, ci=0.95, min_n=20, band=(0.1, 0.9),
                     width_quantiles=(0.05, 0.95), width_ratio_max=1.5, taix_rho_min=0.3)


def deltas(shift=0.0, widen=0.0, n=200):
    t = build(n, shift=shift, widen=widen)
    rows = pd.concat([c1_frame(t["retakes"], t["images"], t["split"]),
                      c2_frame(t["stable_pairs"], t["pairs"], t["split"])], ignore_index=True)
    return delta_table(rows, t["scores"], ST.logit_clip, "s4-fixture"), t


def test_delta_s_is_clipped_difference():
    t = build(8)
    rows = c2_frame(t["stable_pairs"], t["pairs"], t["split"])
    d = delta_table(rows, t["scores"], (-0.5, 0.5), "s4-fixture")
    assert len(d) == len(rows)
    exp = d["logit1"].clip(-0.5, 0.5) - d["logit0"].clip(-0.5, 0.5)
    assert np.allclose(d["delta_s"], exp) and d["delta_s"].abs().max() <= 1.0


def test_c1_expands_to_every_scored_finding_zone():
    d, t = deltas(n=16)
    c1 = d[d.population == "C1"]
    assert len(c1) == c1["pair_id"].nunique() * 4  # 2 findings x 2 zones
    assert set(c1["transition"]) <= {"PA>PA", "AP>AP"}


def test_wrong_scorer_version_refused():
    t = build(8)
    rows = c2_frame(t["stable_pairs"], t["pairs"], t["split"])
    with pytest.raises(ValueError, match="expected only"):
        delta_table(rows, t["scores"], (-8, 8), "s4-v1.0")


def test_summary_has_quantiles_with_ordered_cis():
    d, _ = deltas()
    s = summarise(d, ST, 0)
    full = s[s["n"] >= ST.min_n]
    assert len(full) and (full["p5"] <= full["median"]).all() and (full["median"] <= full["p95"]).all()
    assert (full["median_lo"] <= full["median_hi"]).all()
    small = s[s["n"] < ST.min_n]
    assert small["median"].isna().all()


def test_null_effect_gives_reframe():
    d, _ = deltas(shift=0.0, widen=0.0)
    comp = compare(d[d.population == "C2"], ST, 0)
    assert comp["evaluable"].all()
    assert reframing_rule(comp) == "not_justified_reframe"


def test_planted_shift_is_detected():
    d, _ = deltas(shift=2.5)
    comp = compare(d[d.population == "C2"], ST, 0)
    assert reframing_rule(comp) == "conditioning_justified"
    assert (comp["shift"] > 0.5).any() and (comp["shift_lo"] > 0).any()


def test_planted_widening_alone_triggers_ratio():
    d, _ = deltas(shift=0.0, widen=2.0)
    comp = compare(d[d.population == "C2"], ST, 0)
    assert (comp["width_ratio"] >= 1.5).any() and reframing_rule(comp) == "conditioning_justified"


def test_comparison_uses_matched_stratum_with_same_current_view():
    d, _ = deltas()
    comp = compare(d[d.population == "C2"], ST, 0)
    assert dict(zip(comp.transition, comp.reference, strict=True)) == {"PA>AP": "AP>AP", "AP>PA": "PA>PA"}


def test_insufficient_data():
    d, _ = deltas(n=16)
    comp = compare(d[d.population == "C2"], ST, 0)
    assert reframing_rule(comp) == "insufficient_data" and not comp["justifies"].any()


def test_permutation_and_holm():
    d, _ = deltas(shift=2.5)
    p = permutation_tests(d[d.population == "C2"], ST, 0)
    assert set(p["finding"]) == {"pleural_effusion", "consolidation"}
    assert (p["p_holm"] >= p["p_perm"]).all() and (p["p_perm"] < 0.05).all()
    assert (p["n_patients_permutable"] > 0).all()


def test_spearman():
    assert spearman(np.arange(5), np.arange(5) ** 2) == pytest.approx(1.0)
    assert np.isnan(spearman(np.arange(2), np.arange(2)))


def test_taix_exclusion():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(30):
        for k in range(3):
            g = int(rng.integers(0, 4))
            rows.append({"subject_id": f"taix:{s}", "study_order": k, "finding": "pleural_effusion",
                         "probe_score": g + rng.normal(scale=0.3), "scorer_logit": g + rng.normal(scale=0.3),
                         "grade": g})
            rows.append({"subject_id": f"taix:{s}", "study_order": k, "finding": "consolidation",
                         "probe_score": rng.normal(), "scorer_logit": rng.normal(), "grade": g})
    out = taix_check(pd.DataFrame(rows), ST).set_index("finding")
    assert not out.loc["pleural_effusion", "excluded"] and out.loc["consolidation", "excluded"]
    assert out.loc["pleural_effusion", "rho_delta_s_delta_grade"] > 0.5
    with pytest.raises(ValueError, match="lacks columns"):
        taix_check(pd.DataFrame({"finding": ["x"]}), ST)
