"""N3 cue lexicon and N5 claim extraction / check on made-up sentences."""

import numpy as np
import pandas as pd
import pytest
import yaml

from cxr.paper2.n3 import CueTest, N3Lexicon, cue_aurocs, find_cues
from cxr.paper2.n5 import ClaimExtractor, N5Lexicon, audit_sheet, check_claims, enrichment, flag_rate, odds_ratio
from cxr.paper2.stable_n2 import N2Config, make_reader

LEX = N3Lexicon(cues={"rotated": ["rotated", "rotation"], "low_volumes": ["low lung volumes"],
                      "ap": ["ap"]})


def test_n3_cues_sections_and_negation():
    r = "TECHNIQUE: Portable AP. Patient is rotated.\nFINDINGS: Low lung volumes.\nIMPRESSION: rotation noted."
    c = find_cues(r, LEX)
    assert c == {"rotated": True, "low_volumes": True, "ap": True}
    assert find_cues("TECHNIQUE: No rotation.\nIMPRESSION: rotated", LEX)["rotated"] is False
    assert find_cues("Not rotated. Low lung volumes", LEX) == {"rotated": False, "low_volumes": True, "ap": False}
    assert find_cues("Gap in the map", LEX)["ap"] is False   # word boundaries


def test_n3_auroc_with_bootstrap():
    rng = np.random.default_rng(0)
    n = 300
    g = rng.normal(0, 1, n)
    cues = pd.DataFrame({"study_id": [f"s{i}" for i in range(n)], "subject_id": [f"p{i // 3}" for i in range(n)],
                         "rotated": np.abs(g) > 1})
    desc = pd.DataFrame({"study_id": cues["study_id"], "g_rot": g})
    t = cue_aurocs(cues, desc, [CueTest(cue="rotated", descriptor="g_rot", transform="abs"),
                                CueTest(cue="rotated", descriptor="g_rot", transform="identity")], 100, 0)
    assert t.loc[0, "auroc"] == pytest.approx(1.0) and t.loc[0, "passes"]
    assert 0.3 < t.loc[1, "auroc"] < 0.7 and t.loc[1, "ci_low"] <= t.loc[1, "auroc"] <= t.loc[1, "ci_high"]


@pytest.fixture(scope="module")
def ex():
    n2 = N2Config.model_validate(yaml.safe_load(open("configs/paper2/n2.yaml")))
    cfg = yaml.safe_load(open("configs/paper2/t6a1_e25.yaml"))
    return ClaimExtractor(N5Lexicon.model_validate(cfg["n5"]), make_reader(n2.settings))


def test_n5_claims(ex):
    rep = ("FINDINGS: Increased right pleural effusion. No new consolidation. "
           "Bibasilar atelectasis has improved; new left upper lobe opacity. Unchanged heart size.\n"
           "IMPRESSION: Interval increase in cardiomegaly.")
    c = pd.DataFrame(ex.claims("s1", rep))
    got = {(r.finding, r.direction, r.zones) for r in c.itertuples()}
    assert ("pleural_effusion", "worse", "RCP;RLZ;RMZ;RUZ") in got
    assert ("atelectasis", "improved", "LLZ;RLZ") in got
    assert ("lung_opacity", "worse", "LUZ") in got
    assert ("enlarged_cardiac_silhouette", "worse", "CS") in got
    assert "consolidation" not in set(c["finding"])        # "no new consolidation" is negated
    assert c.loc[c["finding"] == "lung_opacity", "subtype"].iloc[0] == "new"
    assert {"char_start", "char_end", "sentence_idx"} <= set(c.columns) and "text" not in c.columns


def _c13(rows):
    return pd.DataFrame(rows, columns=["pair_id", "finding", "zone", "delta_s", "q_lo", "q_hi", "Q_k", "decision"])


def test_n5_check_and_zone_rule():
    pairs = pd.DataFrame({"pair_id": ["p1"], "subject_id": ["a"], "current_study": ["s1"]})
    claims = pd.DataFrame([
        {"study_id": "s1", "finding": "pleural_effusion", "direction": "worse", "zones": None},
        {"study_id": "s1", "finding": "pleural_effusion", "direction": "worse", "zones": "LLZ"},
        {"study_id": "s1", "finding": "consolidation", "direction": "improved", "zones": None},
        {"study_id": "s1", "finding": "atelectasis", "direction": "worse", "zones": None}])
    c13 = _c13([("p1", "pleural_effusion", "RLZ", 2.0, -1, 1, 0.1, "worse"),
                ("p1", "pleural_effusion", "LLZ", 0.2, -1, 1, 0.1, "stable"),
                ("p1", "consolidation", "RLZ", 1.5, -1, 1, 0.1, "worse")])
    out = check_claims(claims, pairs, c13, "all")
    assert out["status"].tolist() == ["supported", "flagged", "opposite", "not_evaluable"]
    assert check_claims(claims, pairs, c13, "any")["status"].tolist()[0] == "flagged"
    # an indeterminate row without interval is not evaluable
    c13b = c13.assign(q_lo=np.nan)
    assert set(check_claims(claims, pairs, c13b)["status"]) == {"not_evaluable"}


def test_flag_rate_and_odds_ratio():
    ch = pd.DataFrame({"pair_id": [f"p{i}" for i in range(10)], "finding": "x",
                       "subject_id": [f"s{i // 2}" for i in range(10)],
                       "direction": ["worse"] * 6 + ["improved"] * 4,
                       "status": ["flagged"] * 3 + ["supported"] * 5 + ["opposite", "not_evaluable"]})
    r = flag_rate(ch, 200, 0, by="direction").set_index("group")
    assert r.loc["all", "n_claims"] == 9 and r.loc["all", "flag_rate"] == pytest.approx(3 / 9)
    assert r.loc["all", "ci_low"] <= 3 / 9 <= r.loc["all", "ci_high"]
    o = odds_ratio(8, 2, 2, 8)
    assert o["odds_ratio"] == pytest.approx(16.0) and o["ci_low"] > 1 and not o["corrected"]
    assert odds_ratio(5, 0, 1, 5)["corrected"]
    labels = pd.DataFrame({"benchmark": "ms_cxr_t", "pair_id": ch["pair_id"], "finding": "x",
                           "label": ["stable"] * 3 + ["worse"] * 7})
    e = enrichment(ch, labels, "ms_cxr_t")
    assert (e["flagged_stable"], e["flagged_change"], e["unflagged_stable"], e["unflagged_change"]) == (3, 0, 0, 6)


def test_audit_sheet_has_no_text():
    cl = pd.DataFrame({"study_id": [f"s{i}" for i in range(30)], "sentence_idx": 0, "clause_idx": 0, "char_start": 0,
                       "char_end": 10, "finding": "x", "direction": ["worse", "mixed", "improved"] * 10,
                       "subtype": "worse", "zones": None})
    s = audit_sheet(cl, 100, 0, ["saad", "kvs"])
    assert len(s) == 20 and "mixed" not in set(s["direction"])
    assert {"mark_saad", "mark_kvs", "adjudicated"} <= set(s.columns)
