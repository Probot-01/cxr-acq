"""Runs the T1.A1 and T1.A2 scripts on invented MIMIC-format metadata in a temporary folder."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

from cxr.shared.io import read_table
from tests.synthetic_mimic import metadata, posture

ROOT = Path(__file__).resolve().parents[2]


def test_manifest_then_split(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    metadata().to_csv(raw / "meta.csv", index=False)
    posture().to_csv(raw / "posture.csv", index=False)
    mcfg = yaml.safe_load((ROOT / "configs/shared/manifest.yaml").read_text())
    mcfg.update(metadata_csv=str(raw / "meta.csv"), posture_csv=str(raw / "posture.csv"), out_dir="manifest")
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(mcfg))
    bdir = tmp_path / "bench"
    bdir.mkdir()
    lists = {}
    for name, ids in {"ms_cxr": ["10000002"], "ms_cxr_t": ["10000003"], "imagenome_gold": [], "lunguage": []}.items():
        (bdir / f"{name}.txt").write_text("\n".join(ids))
        lists[name] = str(bdir / f"{name}.txt")
    scfg = {"split_config": str(ROOT / "configs/shared/split.yaml"), "images": "manifest/images.parquet",
            "studies": "manifest/studies.parquet", "pairs": "manifest/pairs.parquet",
            "retakes": "manifest/retakes.parquet", "source": "mimic", "benchmark_lists": lists,
            "out": "split/split.parquet"}
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(scfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    for script, cfg in (("t1a1_build_manifest.py", "m.yaml"), ("t1a2_build_split.py", "s.yaml")):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", cfg], cwd=tmp_path,
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
    split = read_table("split", tmp_path / "split/split.parquet")
    s = split.set_index("subject_id")
    assert s.loc["mimic:10000002", "split"] == "test" and s.loc["mimic:10000003", "held_out_benchmark"]
    assert (tmp_path / "split/split.sha256").exists()
    assert (tmp_path / "reports/tables/p1_counts.csv").exists()
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "T1.A1" in reg and "T1.A2" in reg


def test_read_posture_script_feeds_manifest(tmp_path):
    """t1a1_read_posture.py writes the posture table that t1a1_build_manifest.py reads."""
    import pytest

    pytest.importorskip("pydicom")
    from tests.synthetic_dicom import write_dicom

    raw = tmp_path / "raw"
    for subject, study, did, meaning in (("10000001", "50000001", "d1a", "ERECT"),
                                         ("10000001", "50000002", "d2a", "RECUMBENT"),
                                         ("10000002", "50000004", "d4a", "odd code")):
        write_dicom(raw / "files" / f"p{subject[:2]}" / f"p{subject}" / f"s{study}" / f"{did}.dcm", meaning=meaning)
    (raw / "files" / "broken.dcm").write_bytes(b"not dicom")
    metadata().to_csv(raw / "meta.csv", index=False)
    mcfg = yaml.safe_load((ROOT / "configs/shared/manifest.yaml").read_text())
    mcfg.update(metadata_csv=str(raw / "meta.csv"), dicom_root=str(raw / "files"),
                posture_csv=str(tmp_path / "interim/posture.csv"), out_dir="manifest")
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(mcfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    for script in ("t1a1_read_posture.py", "t1a1_build_manifest.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", "m.yaml"], cwd=tmp_path,
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
    images = read_table("images", tmp_path / "manifest/images.parquet").set_index("dicom_id")
    assert images.loc["mimic:d1a", "posture"] == "erect"
    assert images.loc["mimic:d2a", "posture"] == "recumbent"
    assert images.loc["mimic:d4a", "posture"] == "unknown"
    codes = (tmp_path / "reports/tables/p1_posture_codes.csv").read_text()
    assert "odd code" in codes
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "T1.A1-posture" in reg


def test_benchmark_lists_feed_split(tmp_path):
    """t1a2_extract_benchmarks.py writes the four lists that t1a2_build_split.py reads."""
    import json

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "mscxr.json").write_text(json.dumps({"images": [
        {"id": 1, "path": "files/p10/p10000002/s50000004/d4a.jpg"}], "annotations": []}))
    (raw / "mscxrt.csv").write_text("study_id,previous_study_id,dicom_id,previous_dicom_id,subject_id\n"
                                    "50000007,50000006,d7a,d6a,10000003\n")
    (raw / "gold.txt").write_text("patient_id\tstudy_id\tsentence\n10000004\t50000008\tinvented\n")
    (raw / "lunguage.csv").write_text("subject_id,study_id,ent\n10000004,50000010,invented\n")
    lists = {n: f"bench/{n}.txt" for n in ("ms_cxr", "ms_cxr_t", "imagenome_gold", "lunguage")}
    sbuild = {"benchmark_lists": lists}
    (tmp_path / "sb.yaml").write_text(yaml.safe_dump(sbuild))
    bcfg = yaml.safe_load((ROOT / "configs/shared/benchmarks.yaml").read_text())
    bcfg.update(split_build="sb.yaml", metadata_csv=None)
    bcfg["sources"] = {"ms_cxr": {"files": [str(raw / "mscxr.json")]},
                       "ms_cxr_t": {"files": [str(raw / "mscxrt.csv")]},
                       "imagenome_gold": {"files": [str(raw / "gold.txt")], "expected_patients": 1},
                       "lunguage": {"files": [str(raw / "lunguage.csv")]}}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(bcfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts/t1a2_extract_benchmarks.py"), "--config", "b.yaml"],
                       cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "bench/ms_cxr.txt").read_text() == "10000002\n"
    assert (tmp_path / "bench/ms_cxr_t.txt").read_text() == "10000003\n"
    assert (tmp_path / "bench/lunguage.txt").read_text() == "10000004\n"
    counts = (tmp_path / "reports/tables/p1_benchmark_patients.csv").read_text()
    assert "imagenome_gold" in counts
    assert "T1.A2-benchmarks" in (tmp_path / "runs/registry.csv").read_text()


def test_benchmark_script_fails_on_expected_count_mismatch(tmp_path):
    (tmp_path / "gold.txt").write_text("patient_id\tstudy_id\n10000004\t1\n")
    (tmp_path / "sb.yaml").write_text(yaml.safe_dump({"benchmark_lists": {"imagenome_gold": "g.txt"}}))
    bcfg = yaml.safe_load((ROOT / "configs/shared/benchmarks.yaml").read_text())
    bcfg.update(split_build="sb.yaml", metadata_csv=None,
                sources={"imagenome_gold": {"files": [str(tmp_path / "gold.txt")], "expected_patients": 500}})
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(bcfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts/t1a2_extract_benchmarks.py"), "--config", "b.yaml"],
                       cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "expected 500" in r.stderr
    assert not (tmp_path / "g.txt").exists()
