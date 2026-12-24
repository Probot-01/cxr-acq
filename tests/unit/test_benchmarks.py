"""Benchmark patient lists for T1.A2: subject ids pulled from MS-CXR, MS-CXR-T, ImaGenome gold, Lunguage.

All files here are invented and only imitate the published layouts (no real records).
"""

import json

import pandas as pd
import pytest

from cxr.shared import benchmarks as bm

RULES = {"subject_columns": ["subject_id", "patient_id"], "path_columns": ["path", "file_name"],
         "dicom_columns": ["dicom_id"]}


def test_subject_column_csv(tmp_path):
    f = tmp_path / "mscxrt.csv"
    pd.DataFrame({"study_id": ["50000001", "50000002"], "previous_study_id": ["5", "6"],
                  "subject_id": ["10000001", "10000002"], "dicom_id": ["a", "b"]}).to_csv(f, index=False)
    ids, unresolved = bm.subjects_from_file(f, **RULES)
    assert ids == {"10000001", "10000002"} and unresolved == 0


def test_patient_id_column_tab_separated(tmp_path):
    """Chest ImaGenome renames subject_id to patient_id; gold files are tab-separated .txt."""
    f = tmp_path / "gold_all_sentences.txt"
    f.write_text("patient_id\tstudy_id\tsection\tsentence\n10000003\t50000003\tfinalreport\tinvented\n"
                 "10000003\t50000004\tfinalreport\tinvented\n10000004\t50000005\thistory\tinvented\n")
    ids, _ = bm.subjects_from_file(f, **RULES)
    assert ids == {"10000003", "10000004"}


def test_ids_normalised(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("subject_id\n10000005.0\np10000006\n 10000007 \n")
    ids, _ = bm.subjects_from_file(f, **RULES)
    assert ids == {"10000005", "10000006", "10000007"}


def test_bad_id_raises(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("subject_id\nabc\n")
    with pytest.raises(ValueError, match="not a MIMIC subject_id"):
        bm.subjects_from_file(f, **RULES)


def test_path_column_when_no_subject_column(tmp_path):
    f = tmp_path / "mscxr.csv"
    pd.DataFrame({"category_name": ["Pneumonia", "Edema"],
                  "path": ["files/p10/p10000008/s50000008/aaa.jpg", "files/p10/p10000009/s50000009/bbb.jpg"]}
                 ).to_csv(f, index=False)
    ids, _ = bm.subjects_from_file(f, **RULES)
    assert ids == {"10000008", "10000009"}


def test_coco_json_uses_image_paths(tmp_path):
    """MS-CXR JSON is MS-COCO: images[].path / file_name; annotations[].image_id is a COCO int, not a dicom."""
    f = tmp_path / "mscxr.json"
    f.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "files/p10/p10000010/s50000010/ccc.jpg", "width": 4, "height": 4},
                   {"id": 2, "path": "files/p11/p11000011/s50000011/ddd.jpg", "width": 4, "height": 4}],
        "annotations": [{"id": 1, "image_id": 1}, {"id": 2, "image_id": 2}]}))
    ids, unresolved = bm.subjects_from_file(f, **RULES)
    assert ids == {"10000010", "11000011"} and unresolved == 0


def test_dicom_fallback_via_metadata(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame({"dicom_id": ["d1", "d2", "zz"]}).to_csv(f, index=False)
    meta = pd.DataFrame({"dicom_id": ["d1", "d2"], "subject_id": ["10000012", "10000013"]})
    ids, unresolved = bm.subjects_from_file(f, **RULES, dicom_to_subject=bm.dicom_map(meta))
    assert ids == {"10000012", "10000013"} and unresolved == 1


def test_unresolvable_file_raises(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame({"sentence_1": ["a"], "sentence_2": ["b"]}).to_csv(f, index=False)
    with pytest.raises(ValueError, match="no subject, path or dicom column"):
        bm.subjects_from_file(f, **RULES)


def test_extract_benchmark_unions_files(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("subject_id\n10000001\n10000002\n")
    b.write_text("patient_id\n10000002\n10000003\n")
    ids, unresolved = bm.extract_benchmark([a, b], RULES)
    assert ids == {"10000001", "10000002", "10000003"} and unresolved == 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        bm.extract_benchmark([tmp_path / "nope.csv"], RULES)


def test_write_list_sorted_one_per_line(tmp_path):
    out = tmp_path / "sub" / "list.txt"
    bm.write_list({"10000003", "10000001"}, out)
    assert out.read_text() == "10000001\n10000003\n"
