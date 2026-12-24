"""T1.A1 step 2: posture read from DICOM headers (PatientOrientationCodeSequence), headers only."""

import logging
from pathlib import Path

import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom")

from cxr.shared import manifest as mf  # noqa: E402
from tests.synthetic_dicom import write_dicom  # noqa: E402


def test_reads_code_meaning(tmp_path):
    p = write_dicom(tmp_path / "a.dcm", meaning="ERECT")
    assert mf.read_posture_raw(p) == "ERECT"


def test_falls_back_to_code_value_when_meaning_missing(tmp_path):
    p = write_dicom(tmp_path / "a.dcm", meaning=None, value="F-10450")
    assert mf.read_posture_raw(p) == "F-10450"


def test_missing_sequence_gives_empty_string(tmp_path):
    p = write_dicom(tmp_path / "a.dcm", meaning=None, value=None)
    assert mf.read_posture_raw(p) == ""


def test_empty_sequence_gives_empty_string(tmp_path):
    p = write_dicom(tmp_path / "a.dcm", meaning=None, value=None, empty_sequence=True)
    assert mf.read_posture_raw(p) == ""


def test_pixels_are_not_read(tmp_path, monkeypatch):
    """The reader must ask pydicom to stop before the pixel data."""
    p = write_dicom(tmp_path / "a.dcm", meaning="RECUMBENT")
    seen = {}
    real = pydicom.dcmread

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", spy)
    mf.read_posture_raw(p)
    assert seen.get("stop_before_pixels") is True


def test_list_dicom_files_uses_file_stem_as_dicom_id(tmp_path):
    root = tmp_path / "files"
    write_dicom(root / "p10" / "p10000001" / "s50000001" / "d1a.dcm", meaning="ERECT")
    write_dicom(root / "p10" / "p10000001" / "s50000001" / "d1b.dcm", meaning="ERECT")
    (root / "p10" / "notes.txt").write_text("not a dicom")
    files = mf.list_dicom_files(root)
    assert list(files["dicom_id"]) == ["d1a", "d1b"]
    assert all(Path(x).suffix == ".dcm" for x in files["path"])


def test_posture_table_logs_unreadable_and_keeps_row(tmp_path, caplog):
    good = write_dicom(tmp_path / "good.dcm", meaning="Erect")
    bad = tmp_path / "bad.dcm"
    bad.write_bytes(b"not a dicom file at all")
    files = pd.DataFrame({"dicom_id": ["good", "bad"], "path": [str(good), str(bad)]})
    with caplog.at_level(logging.WARNING):
        out, n_failed = mf.posture_table(files)
    assert list(out.columns) == ["dicom_id", "posture_raw"]
    assert out.set_index("dicom_id").loc["good", "posture_raw"] == "Erect"
    assert out.set_index("dicom_id").loc["bad", "posture_raw"] == ""
    assert n_failed == 1
    assert "bad" in caplog.text


def test_header_codes_flow_into_c01_posture(tmp_path):
    """Header text -> posture table -> build_images maps it to erect/recumbent/unknown."""
    from tests.synthetic_mimic import metadata

    root = tmp_path / "files"
    for did, meaning in (("d1a", "ERECT"), ("d2a", "RECUMBENT"), ("d4a", "something odd")):
        write_dicom(root / f"{did}.dcm", meaning=meaning)
    table, _ = mf.posture_table(mf.list_dicom_files(root))
    images = mf.build_images(metadata(), "mimic", table, {"erect": "erect", "recumbent": "recumbent"})
    v = images.set_index("dicom_id")["posture"]
    assert v["mimic:d1a"] == "erect" and v["mimic:d2a"] == "recumbent"
    assert v["mimic:d4a"] == "unknown" and v["mimic:d3a"] == "unknown"


def test_unmapped_codes_are_counted():
    raw = pd.Series(["ERECT", "weird", "weird", "", None, "other"])
    c = mf.unmapped_posture_codes(raw, {"erect": "erect"})
    assert c.to_dict() == {"weird": 2, "other": 1}
