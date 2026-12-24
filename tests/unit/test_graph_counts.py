"""T3.A3: relation mapping, graph counts and the G0 rule."""

import pandas as pd
import pytest

from cxr.paper2.graph_counts import G0Thresholds, g0_decision, graph_counts, paragraph, relation_frame
from cxr.paper2.pairs import c2_frame
from tests.synthetic_p2 import build


def tables(n=80):
    t = build(n)
    rel, dropped = relation_frame(t["relations"], t["pairs"], t["split"], ["fit", "val"])
    c2 = c2_frame(t["stable_pairs"], t["pairs"], t["split"], ["fit", "val"])
    return t, rel, dropped, c2


def test_relations_mapped_and_limited_to_fit_val():
    t, rel, dropped, _ = tables()
    assert set(rel["split"]) <= {"fit", "val"} and len(rel)
    assert dropped["unmapped_zone"] == int(t["relations"]["zone"].isna().sum()) > 0
    assert dropped["no_c03_pair"] == 0


def test_counts_totals_consistent():
    _, rel, _, c2 = tables()
    c = graph_counts(rel, c2, None)
    tot = c[(c.table == "relations") & (c.finding == "ALL") & (c.transition == "ALL")]
    for (sp, cls), g in rel.groupby(["split", "relation"]):
        assert tot[(tot.split == sp) & (tot["class"] == cls)]["n_labels"].item() == len(g)
    per_f = c[(c.table == "relations") & (c.finding != "ALL") & (c.transition == "ALL")]
    assert per_f["n_labels"].sum() == len(rel)
    nodes = c[(c.table == "stable_nodes") & (c.zone != "ALL")]
    assert nodes["n_labels"].sum() == len(c2)
    assert c["frac_valid_mask"].isna().all()


def test_mask_fraction():
    t, rel, _, c2 = tables()
    c = graph_counts(rel, c2, t["zones"])
    mk = c[c.table == "mask"]
    assert len(mk) and ((mk.frac_valid_mask > 0) & (mk.frac_valid_mask <= 1)).all()
    assert (mk.frac_valid_mask < 1).any()  # some LCP masks fail in the synthetic data


def test_g0_rule_boundaries():
    _, rel, _, c2 = tables()
    c = graph_counts(rel, c2, None)
    _, n = g0_decision(c, G0Thresholds(min_worsened=0, min_improved=0))
    assert n["worsened"] > 0 and n["improved"] > 0
    ok = G0Thresholds(min_worsened=n["worsened"], min_improved=n["improved"])
    assert g0_decision(c, ok)[0] == "proceed"
    short = G0Thresholds(min_worsened=n["worsened"] + 1, min_improved=0)
    assert g0_decision(c, short)[0] == "reduce_to_model_B_or_drop"
    assert g0_decision(c, G0Thresholds(min_worsened=500, min_improved=500))[0] == "reduce_to_model_B_or_drop"


def test_paragraph_states_outcome():
    t, rel, dropped, c2 = tables()
    c = graph_counts(rel, c2, t["zones"])
    th = G0Thresholds(min_worsened=500, min_improved=500)
    out, n = g0_decision(c, th)
    text = paragraph(out, n, th, c, dropped, "run-x", 123)
    assert "reduce_to_model_B_or_drop" in text and "123 C2 pairs" in text and "valid mask" in text


def test_bad_relation_values_refused():
    t = build(8)
    bad = t["relations"].assign(relation="worse")
    with pytest.raises(ValueError, match="unknown relation"):
        relation_frame(bad, t["pairs"], t["split"], ["fit"])
    with pytest.raises(ValueError, match="lacks columns"):
        relation_frame(pd.DataFrame({"finding": ["x"]}), t["pairs"], t["split"], ["fit"])
