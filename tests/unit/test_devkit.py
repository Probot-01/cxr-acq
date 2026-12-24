"""Unit tests for T0.B1 open-data devkit conversion, subsetting, and synthetic reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr.shared.devkit import (
    REPORT_STATES,
    build_nih_tables,
    build_synthetic_reports,
    build_taix_tables,
    fill_nih_geometry,
    sample_patient_subset,
)


def _sample_nih_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Image Index": "00000001_000.png", "Patient ID": 1, "Follow-up #": 0, "View Position": "PA"},
            {"Image Index": "00000001_001.png", "Patient ID": 1, "Follow-up #": 1, "View Position": "AP"},
            {"Image Index": "00000002_000.png", "Patient ID": 2, "Follow-up #": 0, "View Position": "PA"},
        ]
    )


def _sample_taix_df() -> pd.DataFrame:
    """Real TAIX-Ray metadata columns: UID (unique image) and PatientID; no view column."""
    return pd.DataFrame(
        [
            {"UID": "uid_a", "PatientID": "pat1", "StudyDate": "2013-05-25"},
            {"UID": "uid_b", "PatientID": "pat1", "StudyDate": "2013-06-01"},
            {"UID": "uid_c", "PatientID": "pat2", "StudyDate": "2014-01-02"},
        ]
    )


def test_build_nih_tables_prefixes_and_pairs() -> None:
    images, studies, pairs = build_nih_tables(_sample_nih_df())
    assert all(images["dicom_id"].str.startswith("nih:"))
    assert all(images["subject_id"].str.startswith("nih:"))
    assert all(studies["study_id"].str.startswith("nih:"))
    assert len(pairs) == 1
    assert pairs["dt_days"].isna().all()
    assert (pairs["prior_study"] != pairs["current_study"]).all()


def test_build_taix_tables_uses_uid_and_patient_id() -> None:
    images, studies, pairs = build_taix_tables(_sample_taix_df())
    assert images["dicom_id"].tolist() == ["taix:uid_a", "taix:uid_b", "taix:uid_c"]
    assert images["subject_id"].tolist() == ["taix:pat1", "taix:pat1", "taix:pat2"]
    assert images["subject_id"].nunique() == 2
    assert (images["view"] == "UNKNOWN").all() and not images["is_frontal"].any()
    # one study per image for now; no pairs and no study dates in this task
    assert studies["study_id"].tolist() == ["taix:uid_a", "taix:uid_b", "taix:uid_c"]
    assert studies["subject_id"].tolist() == ["taix:pat1", "taix:pat1", "taix:pat2"]
    assert len(pairs) == 0
    assert images["study_date"].isna().all()


def test_taix_subset_keeps_whole_patients_and_is_reproducible() -> None:
    images, _, _ = build_taix_tables(_sample_taix_df())
    sub = sample_patient_subset(images, 2, seed=0)
    again = sample_patient_subset(images, 2, seed=0)
    assert sub.equals(again)
    assert len(sub) <= 2
    full = images.groupby("subject_id").size()
    kept = sub.groupby("subject_id").size()
    assert (kept == full.loc[kept.index]).all()  # no patient is partially included

def test_sample_patient_subset_is_reproducible() -> None:
    df = pd.DataFrame(
        [{"dicom_id": f"nih:{p}_{i}", "subject_id": f"nih:{p}"} for p in range(20) for i in range(3)]
    )
    sub1 = sample_patient_subset(df, max_images=10, seed=42)
    sub2 = sample_patient_subset(df, max_images=10, seed=42)
    assert len(sub1) <= 10
    assert sub1["dicom_id"].tolist() == sub2["dicom_id"].tolist()


def test_synthetic_reports_exist_and_cover_categories() -> None:
    reports_dir = Path("tests/fixtures/reports")
    files = sorted(reports_dir.glob("*.txt"))
    assert len(files) == 100
    texts = [f.read_text(encoding="utf-8").lower() for f in files]
    joined = "\n".join(texts)
    for phrase in ["unchanged", "ap portable", "right", "left", "uncertain", "no "]:
        assert phrase in joined


def test_synthetic_reports_generator_balanced_and_deterministic() -> None:
    rows = build_synthetic_reports()
    assert len(rows) == 100
    assert rows == build_synthetic_reports()
    counts = pd.Series([r["state"] for r in rows]).value_counts().to_dict()
    assert counts == {s: 25 for s in REPORT_STATES}
    assert len({r["text"] for r in rows}) == 100


def test_unm_reports_are_distinct_from_neg() -> None:
    for r in build_synthetic_reports():
        text = r["text"].lower()
        if r["state"] == "UNM":
            assert r["finding"] not in text, r["report_id"]
            assert "no " not in text and " not " not in text, r["report_id"]
        if r["state"] == "NEG" and r["phrase_type"] == "standard" and r["laterality"] != "none":
            assert f"no {r['laterality']} {r['finding']}" in text, r["report_id"]


def test_report_files_match_category_mapping() -> None:
    reports_dir = Path("tests/fixtures/reports")
    mapping = pd.read_csv(reports_dir / "categories.csv")
    files = sorted(p.name for p in reports_dir.glob("*.txt"))
    assert sorted(mapping["file"]) == files and len(files) == 100
    assert set(mapping["state"]) == set(REPORT_STATES)
    assert mapping["report_id"].is_unique
    expected = {r["file"]: r for r in build_synthetic_reports()}
    for _, row in mapping.iterrows():
        exp = expected[row["file"]]
        text = (reports_dir / row["file"]).read_text(encoding="utf-8").strip()
        assert text == exp["text"]
        assert row["state"] == exp["state"]
        assert row["has_unchanged"] == ("unchanged" in text.lower())
        assert (row["view_phrase"].lower() in text.lower())
    joined = "\n".join((reports_dir / f).read_text(encoding="utf-8").lower() for f in files)
    for phrase in ["unchanged", "ap portable", "right", "left", "bilateral", "uncertain"]:
        assert phrase in joined


def test_required_report_cases_exist_with_mapping() -> None:
    reports_dir = Path("tests/fixtures/reports")
    mapping = pd.read_csv(reports_dir / "categories.csv").set_index("file")

    def row_for(phrase: str) -> pd.Series:
        hits = [
            f for f in mapping.index
            if phrase in (reports_dir / f).read_text(encoding="utf-8")
        ]
        assert len(hits) == 1, (phrase, hits)
        return mapping.loc[hits[0]]

    r = row_for("No pleural effusion.")
    assert (r["state"], r["finding"], r["phrase_type"]) == ("NEG", "pleural effusion", "standard")
    r = row_for("Effusions have resolved.")
    assert (r["state"], r["finding"], r["phrase_type"]) == ("NEG", "pleural effusion", "resolved")
    r = row_for("Possible small left effusion.")
    assert (r["state"], r["laterality"], r["finding"]) == ("UNC", "left", "pleural effusion")
    cardiac = mapping[mapping["finding"] == "cardiac silhouette"]
    assert len(cardiac) == 1 and cardiac["state"].iloc[0] == "UNM"
    text = (reports_dir / cardiac.index[0]).read_text(encoding="utf-8").lower()
    assert not any(w in text for w in ("heart", "cardiac", "cardiomegaly", "mediastin", "no "))
    assert mapping["state"].value_counts().to_dict() == {s: 25 for s in REPORT_STATES}
    assert set(mapping["phrase_type"]) == {"standard", "resolved"}


def test_fill_nih_geometry_sets_size_and_pixel_aspect() -> None:
    nih = _sample_nih_df().assign(
        **{
            "OriginalImage[Width": [2500, 3056, 2048],
            "Height]": [2048, 2544, 2048],
            "OriginalImagePixelSpacing[x": [0.168, 0.139, 0.143],
            "y]": [0.168, 0.139, 0.143],
        }
    )
    images, _, _ = build_nih_tables(nih)
    taix, _, _ = build_taix_tables(_sample_taix_df())
    chexmask = pd.DataFrame(
        {"Image Index": ["00000001_000.png", "00000001_001.png"], "Height": [1024, 1024], "Width": [1024, 1024]}
    )
    out = fill_nih_geometry(pd.concat([images, taix], ignore_index=True), chexmask, nih)
    a = out.set_index("dicom_id")
    assert a.loc["nih:00000001_000", ["rows", "cols"]].tolist() == [1024, 1024]
    assert abs(a.loc["nih:00000001_000", "pixel_aspect"] - 2048 / 2500) < 1e-9
    # no CheXmask row: size stays 0 and aspect is unknown
    assert a.loc["nih:00000002_000", "rows"] == 0
    assert pd.isna(a.loc["nih:00000002_000", "pixel_aspect"])
    # other sources untouched, aspect NaN (read as square pixels downstream)
    assert (a.loc[a.index.str.startswith("taix:"), "rows"] == 0).all()
    assert a.loc[a.index.str.startswith("taix:"), "pixel_aspect"].isna().all()
