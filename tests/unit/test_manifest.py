import pandas as pd
import pytest

from cxr.shared import manifest as mf
from cxr.shared.contracts import get_contract, validate
from tests.synthetic_mimic import metadata, posture

PMAP = {"erect": "erect", "semi-erect": "erect", "recumbent": "recumbent"}


@pytest.fixture
def built():
    images = mf.build_images(metadata(), "mimic", posture(), PMAP)
    studies = mf.build_studies(images)
    pairs = mf.build_pairs(images, studies)
    retakes = mf.build_retakes(images, 60)
    return images, studies, pairs, retakes


def test_tables_match_contracts(built):
    images, studies, pairs, retakes = built
    validate(images.drop(columns="_secs"), get_contract("images"))
    validate(studies, get_contract("studies"))
    validate(pairs, get_contract("pairs"))
    validate(retakes, get_contract("retakes"))


def test_ids_prefixed_and_counts(built):
    images, studies, _, _ = built
    assert images["dicom_id"].str.startswith("mimic:").all()
    assert len(images) == 14 and len(studies) == 10


def test_views_and_posture(built):
    images, _, _, _ = built
    v = images.set_index("dicom_id")
    assert v.loc["mimic:d1b", "view"] == "LATERAL" and not v.loc["mimic:d1b", "is_frontal"]
    assert v.loc["mimic:d9a", "view"] == "UNKNOWN"
    assert v.loc["mimic:d4a", "posture"] == "erect"
    assert v.loc["mimic:d8b", "posture"] == "unknown"   # unmapped code
    assert pd.isna(v.loc["mimic:d8a", "study_time"])     # missing time


def test_time_parsing():
    s = mf.parse_time_seconds(pd.Series([81500.0, 93000.531, 5.0, 999999.0, None]))
    assert s.iloc[0] == 8 * 3600 + 15 * 60
    assert s.iloc[1] == pytest.approx(9 * 3600 + 30 * 60 + 0.531)
    assert s.iloc[2] == 5.0
    assert pd.isna(s.iloc[3]) and pd.isna(s.iloc[4])


def test_single_study_patient_has_no_pair(built):
    _, _, pairs, _ = built
    assert "mimic:10000002" not in set(pairs["subject_id"])


def test_tie_in_datetime_not_paired(built):
    _, _, pairs, _ = built
    p3 = pairs[pairs["subject_id"] == "mimic:10000003"]
    assert len(p3) == 1 and (p3["dt_days"] > 0).all()


def test_pairs_are_consecutive_distinct_studies(built):
    _, studies, pairs, _ = built
    assert (pairs["prior_study"] != pairs["current_study"]).all()
    assert (pairs["dt_days"] > 0).all()
    p1 = pairs[pairs["subject_id"] == "mimic:10000001"]
    assert list(p1["pair_id"]) == ["mimic:50000001>mimic:50000002", "mimic:50000002>mimic:50000003"]
    assert set(p1["v0"]) <= {"PA", "AP"}


def test_study_without_frontal_is_skipped_in_pairs(built):
    _, _, pairs, _ = built
    p4 = pairs[pairs["subject_id"] == "mimic:10000004"]
    assert "mimic:50000009" not in set(p4["prior_study"]) | set(p4["current_study"])
    assert list(p4["pair_id"]) == ["mimic:50000008>mimic:50000010"]


def test_representative_frontal_prefers_common_view_then_earliest(built):
    images, _, pairs, _ = built
    first = pairs.set_index("pair_id").loc["mimic:50000001>mimic:50000002"]
    assert first["prior_dicom"] == "mimic:d1a"


def test_retakes(built):
    _, _, _, retakes = built
    r = retakes.set_index("retake_id")
    assert r.loc["mimic:d1a~mimic:d1c", "dt_minutes"] == 20 and r.loc["mimic:d1a~mimic:d1c", "accepted_c1"]
    assert not r.loc["mimic:d8b~mimic:d8c", "accepted_c1"]             # 3 hours apart
    assert pd.isna(r.loc["mimic:d8a~mimic:d8b", "dt_minutes"])          # missing time
    assert not r.loc["mimic:d8a~mimic:d8b", "accepted_c1"]
    assert "mimic:d1a~mimic:d1b" not in r.index                          # lateral is not a retake


def test_order_in_patient(built):
    _, studies, _, _ = built
    s = studies.set_index("study_id")
    assert list(s.loc[["mimic:50000001", "mimic:50000002", "mimic:50000003"], "order_in_patient"]) == [1, 2, 3]
    assert s.loc["mimic:50000001", "report_path"] == "files/p10/p10000001/s50000001.txt"


def test_counts_table(built):
    c = mf.counts(*built).set_index("quantity")["count"]
    assert c["images"] == 14 and c["retakes accepted for C1"] == 1
