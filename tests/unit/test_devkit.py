"""Unit tests for T0.B1 open-data devkit conversion, subsetting, and synthetic reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr.shared.devkit import (
    build_nih_tables,
    build_taix_tables,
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
    return pd.DataFrame(
        [
            {"image_id": "img_a", "patient_id": "p10", "study_id": "s1", "view": "PA"},
            {"image_id": "img_b", "patient_id": "p11", "study_id": "s2", "view": None},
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


def test_build_taix_tables_prefixes_and_unknown_view() -> None:
    images, studies, pairs = build_taix_tables(_sample_taix_df())
    assert all(images["dicom_id"].str.startswith("taix:"))
    assert all(images["subject_id"].str.startswith("taix:"))
    assert images.loc[images["dicom_id"] == "taix:img_b", "view"].iloc[0] == "UNKNOWN"
    assert len(pairs) == 0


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

