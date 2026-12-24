"""T2.A2 N2 miner on made-up reports and stand-in C06 labels (tests/synthetic_t2.py)."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cxr.paper2.stable_n2 import (
    Matcher,
    N2Settings,
    audit_metrics,
    audit_sheet,
    builtin_reader,
    c1_rows,
    counts_by_transition,
    make_reader,
    mine_c2,
    report_cues,
)
from cxr.shared.contracts import get_contract, validate
from cxr.stats.agreement import cohen_kappa, wilson_ci
from tests.synthetic_t2 import n2_world

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings() -> N2Settings:
    return N2Settings.model_validate(yaml.safe_load((ROOT / "configs/paper2/n2.yaml").read_text())["settings"])


@pytest.fixture(scope="module")
def mined(settings):
    w = n2_world()
    pairs = w["pairs"][w["pairs"]["subject_id"] != "syn:pt"]  # the script drops test rows on read
    c2, cand = mine_c2(pairs, w["studies"], w["labels"], w["texts"].__getitem__, settings, w["imagenome"])
    return w, c2, cand


def _cues(settings, text):
    return report_cues(text, builtin_reader(settings), Matcher(settings))


def _outcome(cand, case_idx, finding="pleural_effusion"):
    r = cand[(cand["pair_id"] == f"syn:s{case_idx}a>syn:s{case_idx}b") & (cand["finding"] == finding)]
    if r.empty:
        return None
    reason = r["reason"].iloc[0]
    return r["outcome"].iloc[0], None if pd.isna(reason) else reason, r["scope"].iloc[0]


def test_phrases_and_negation(settings):
    c = _cues(settings, "FINDINGS: Small right effusion is unchanged.")
    assert c.stable == {"pleural_effusion": [0]} and not c.changed
    c = _cues(settings, "FINDINGS: Right effusion is no longer stable.")
    assert not c.stable and c.changed == {"pleural_effusion"}  # negated no-change is a change cue
    c = _cues(settings, "FINDINGS: No new consolidation.")
    assert not c.stable and not c.changed and c.mentioned == {"consolidation"}  # negated change: neither
    c = _cues(settings, "IMPRESSION: No interval change.")
    assert c.study_stable == [0] and not c.study_change  # "change" inside the no-change phrase is masked
    c = _cues(settings, "FINDINGS: Lines and tubes are unchanged.")
    assert not c.study_stable and not c.stable  # other structures are not findings, nor the whole study
    c = _cues(settings, "FINDINGS: The effusion has increased but the opacity is unchanged.")
    assert c.changed == {"pleural_effusion"} and c.stable == {"lung_opacity": [0]}  # clause split


def test_sections_only_findings_and_impression(settings):
    c = _cues(settings, "INDICATION: Effusion, unchanged?\nFINDINGS: Small effusion.\nIMPRESSION: Small effusion.")
    assert not c.stable  # the indication section is not read


def test_cases(mined):
    w, c2, cand = mined
    idx = {c: i for i, c in enumerate(w["cases"])}
    assert _outcome(cand, idx["stable_finding"]) == ("C2", None, "finding")
    assert _outcome(cand, idx["study_wide"]) == ("C2", None, "study")
    assert _outcome(cand, idx["study_wide"], "enlarged_cardiac_silhouette") == ("C2", None, "study")
    assert _outcome(cand, idx["silent"]) is None                      # silence is never stability
    assert _outcome(cand, idx["changed"])[:2] == ("excluded", "change phrase for finding")
    assert _outcome(cand, idx["negated_change"]) == ("C2", None, "finding")
    assert _outcome(cand, idx["negated_stable"]) is None             # "no longer stable" is not evidence
    assert _outcome(cand, idx["other_subject"]) is None
    assert _outcome(cand, idx["imagenome_worse"])[:2] == ("excluded", "ImaGenome worsened/improved")


def test_c2_zones_and_evidence(mined):
    w, c2, _ = mined
    validate(c2, get_contract("stable_pairs"))
    r = c2[c2["pair_id"] == "syn:s0a>syn:s0b"]
    assert sorted(r["zone"]) == ["RCP", "RLZ"]                          # only zones where C06 has a mention
    assert all(list(e) == ["syn:s0b#0", "syn:s0b#2"] for e in r["evidence_text_ids"])
    # study-scoped phrase never covers a finding the report does not mention (C06 UNM)
    unm = w["labels"][(w["labels"]["state"] == "UNM")][["study_id", "finding", "zone"]]
    joined = c2.assign(study_id=c2["pair_id"].str.split(">").str[1]).merge(unm)
    assert joined.empty
    assert not c2["pair_id"].str.contains("sT").any()


def test_study_scope_without_mention_switch(settings):
    w = n2_world()
    s = settings.model_copy(update={"study_scope_requires_mention": False})
    pairs = w["pairs"][w["pairs"]["pair_id"] == "syn:s1a>syn:s1b"]
    _, cand = mine_c2(pairs, w["studies"], w["labels"], w["texts"].__getitem__, s)
    # every finding now has study-scoped evidence; those without C06 zones are excluded, not kept
    kept = set(cand.loc[cand["outcome"] == "C2", "finding"])
    assert kept == {"pleural_effusion", "enlarged_cardiac_silhouette"}
    assert (cand.loc[cand["outcome"] == "excluded", "reason"] == "no mentioned zone in C06").all()


def test_c1_rows_and_counts(settings, mined):
    w, c2, _ = mined
    c1 = c1_rows(w["retakes"], settings.c1_valid_zones)
    assert set(c1["pair_id"]) == {"syn:r0"}                             # only the accepted retake
    assert len(c1) == sum(len(z) for z in settings.c1_valid_zones.values())
    c11 = pd.concat([c1, c2], ignore_index=True)
    validate(c11, get_contract("stable_pairs"))
    images = pd.DataFrame({"dicom_id": ["syn:d0b", "syn:d0b2"], "view": ["AP", "AP"]})
    counts = counts_by_transition(c11, w["pairs"], w["retakes"], images)
    assert counts.loc[counts["population"] == "C1", "transition"].tolist() == ["AP>AP"]
    assert counts["n_pairs"].sum() == c11["pair_id"].nunique()


def test_n1_adapter(settings, monkeypatch):
    fake = types.ModuleType("cxr.shared.reports_n1")
    fake.sentences = lambda text: [s for s in text.split(". ") if s]
    fake.label_sentence = lambda s: {"pleural_effusion": "POS" if "fluid" in s else "UNM"}
    monkeypatch.setitem(sys.modules, "cxr.shared.reports_n1", fake)
    r = make_reader(settings.model_copy(update={"reader": "n1"}))
    c = report_cues("Pleural fluid unchanged. Heart normal", r, Matcher(settings))
    assert c.stable == {"pleural_effusion": [0]}
    del fake.label_sentence
    with pytest.raises(AttributeError):
        make_reader(settings.model_copy(update={"reader": "n1"}))


def test_audit_sheet_is_reproducible_and_text_free(mined):
    _, c2, cand = mined
    a = audit_sheet(cand, c2, 3, 0, ["saad", "kvs"])
    b = audit_sheet(cand, c2, 3, 0, ["saad", "kvs"])
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 3 and set(a["finding"]) <= set(cand.loc[cand["outcome"] == "C2", "finding"])
    assert list(a.columns) == ["audit_id", "pair_id", "finding", "transition", "scope", "evidence_text_ids",
                               "mark_saad", "mark_kvs", "adjudicated", "note"]
    assert a["evidence_text_ids"].str.match(r"^(syn:s\d+b#\d+;?)+$").all()


def test_wilson_and_kappa():
    lo, hi = wilson_ci(81, 100)
    assert lo == pytest.approx(0.7222, abs=1e-3) and hi == pytest.approx(0.8749, abs=1e-3)
    assert wilson_ci(0, 0) != wilson_ci(0, 0)  # nan
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    # po = 0.7, pe = 0.5 -> kappa 0.4
    assert cohen_kappa([1] * 35 + [0] * 15 + [0] * 35 + [1] * 15, [1] * 50 + [0] * 50) == pytest.approx(0.4)


def test_audit_metrics():
    n = 20
    sheet = pd.DataFrame({"transition": ["AP>AP"] * 10 + ["PA>AP"] * 10,
                          "mark_saad": ["correct"] * 18 + ["incorrect"] * 2,
                          "mark_kvs": ["correct"] * 17 + ["incorrect"] * 3,
                          "adjudicated": [""] * n})
    s, per = audit_metrics(sheet, ["saad", "kvs"])
    assert s["n_unresolved"] == 1 and not s["complete"] and s["stop_rule"] is None
    sheet.loc[17, "adjudicated"] = "incorrect"
    s, per = audit_metrics(sheet, ["saad", "kvs"])
    assert s["complete"] and s["precision"] == pytest.approx(17 / 20) and s["stop_rule"] is False
    assert s["precision_saad"] == pytest.approx(0.9) and 0 < s["kappa"] < 1
    assert per.set_index("transition").loc["PA>AP", "precision"] == pytest.approx(0.7)
    sheet["adjudicated"] = ""
    sheet["mark_saad"] = sheet["mark_kvs"] = ["correct"] * 15 + ["incorrect"] * 5
    s, _ = audit_metrics(sheet, ["saad", "kvs"])
    assert s["stop_rule"] is True and s["kappa"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        audit_metrics(sheet.assign(mark_kvs="maybe"), ["saad", "kvs"])
    assert np.isnan(wilson_ci(0, 0)[0])
