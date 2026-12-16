"""Invented MIMIC-CXR-JPG-style metadata for tests (no real records)."""

import pandas as pd

COLS = ["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime", "Rows", "Columns"]


def metadata() -> pd.DataFrame:
    rows = [
        # patient 10000001: three studies; study 1 has a PA, a lateral and a PA retake 20 min later
        ("d1a", "10000001", "50000001", "PA", 21500101, 81500.0, 3000, 2500),
        ("d1b", "10000001", "50000001", "LATERAL", 21500101, 81600.0, 3000, 2500),
        ("d1c", "10000001", "50000001", "PA", 21500101, 83500.0, 3000, 2500),
        ("d2a", "10000001", "50000002", "AP", 21500201, 120000.0, 2500, 3000),
        ("d3a", "10000001", "50000003", "PA", 21500301, 93000.531, 3000, 2500),
        # patient 10000002: one study only (no pair)
        ("d4a", "10000002", "50000004", "AP", 21510101, 100000.0, 2500, 3000),
        # patient 10000003: two studies with identical date and time (tie: not paired), then a later one
        ("d5a", "10000003", "50000005", "AP", 21520101, 100000.0, 2500, 3000),
        ("d6a", "10000003", "50000006", "AP", 21520101, 100000.0, 2500, 3000),
        ("d7a", "10000003", "50000007", "AP", 21520105, 70000.0, 2500, 3000),
        # patient 10000004: missing time; AP retake 3 hours later (not accepted for C1); missing view image
        ("d8a", "10000004", "50000008", "AP", 21530101, None, 2500, 3000),
        ("d8b", "10000004", "50000008", "AP", 21530101, 150000.0, 2500, 3000),
        ("d8c", "10000004", "50000008", "AP", 21530101, 180000.0, 2500, 3000),
        ("d9a", "10000004", "50000009", None, 21530201, 90000.0, 2500, 3000),
        ("d10a", "10000004", "50000010", "PA", 21530301, 90000.0, 3000, 2500),
    ]
    return pd.DataFrame(rows, columns=COLS)


def posture() -> pd.DataFrame:
    return pd.DataFrame({"dicom_id": ["d1a", "d1c", "d2a", "d3a", "d4a", "d8b"],
                         "posture_raw": ["ERECT", "erect", "recumbent", "Erect", "SEMI-ERECT", "weird code"]})
