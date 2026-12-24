"""Runs the T2.A1 and T2.A2 scripts end to end on invented contract tables (tests/synthetic_t2.py).

These stand in for T2.B1 zones (C07) and T1.B1 labels (C06), which do not exist yet."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cxr.shared.io import read_table, split_hash, write_table
from tests.synthetic_t2 import acquisition_world, n2_world

ROOT = Path(__file__).resolve().parents[2]


def _run(script, cfg, cwd, env_extra=None, ok=True):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT), **(env_extra or {})}
    if not env_extra:
        env.pop("CXR_UNLOCK_TEST", None)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", cfg], cwd=cwd,
                       capture_output=True, text=True, env=env)
    if ok:
        assert r.returncode == 0, r.stderr[-3000:]
    return r


def test_t2a1_acquisition(tmp_path):
    w = acquisition_world()
    d = tmp_path / "in"
    write_table("split", w["split"], d / "split.parquet")
    write_table("images", w["images"], d / "images.parquet")
    write_table("zones", w["zones"], d / "zones.parquet")
    cfg = yaml.safe_load((ROOT / "configs/shared/acquisition.yaml").read_text())
    cfg.update(images=str(d / "images.parquet"), zones=str(d / "zones.parquet"), split=str(d / "split.parquet"),
               labels=None, stable_pairs=None)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    r = _run("t2a1_acquisition.py", "c.yaml", tmp_path)
    acq = read_table("acq", tmp_path / cfg["out"])
    test_ids = set(w["images"].loc[w["images"]["subject_id"].isin(
        w["split"].loc[w["split"]["split"] == "test", "subject_id"]), "dicom_id"])
    assert not set(acq["dicom_id"]) & test_ids                     # test films not read without the unlock
    assert len(acq) == len(w["images"]) - len(test_ids)
    a = acq.set_index("dicom_id")
    assert a.loc["syn:d0000", "ood_flag"] and pd.isna(a.loc["syn:d0000", "g_insp"])   # quality failure
    assert a.loc["syn:d0010", "ood_flag"]                                             # no zones
    assert 0.01 < acq["ood_flag"].mean() < 0.15
    assert acq.groupby("view")["g_insp"].mean()["AP"] < acq.groupby("view")["g_insp"].mean()["PA"]
    for k in ("out_bounds", "out_distribution", "out_reasons"):
        assert (tmp_path / cfg[k]).exists(), k
    if importlib.util.find_spec("matplotlib"):
        assert (tmp_path / cfg["fig"]).exists()
    reasons = pd.read_csv(tmp_path / cfg["out_reasons"]).set_index("reason")["n_images"]
    assert reasons["mask quality"] == 1 and reasons["no zones"] == 1
    assert "'ap_lower': True" in r.stdout
    # include_test without the unlock must refuse
    cfg["include_test"] = True
    (tmp_path / "c2.yaml").write_text(yaml.safe_dump(cfg))
    r = _run("t2a1_acquisition.py", "c2.yaml", tmp_path, ok=False)
    assert r.returncode != 0 and "locked" in r.stderr


@pytest.fixture
def n2_inputs(tmp_path):
    w = n2_world()
    d = tmp_path / "in"
    split = w["split"]
    h = split_hash(split)
    write_table("split", split, d / "split.parquet")
    write_table("pairs", w["pairs"], d / "pairs.parquet")
    write_table("studies", w["studies"], d / "studies.parquet")
    write_table("labels_n1", w["labels"], d / "labels.parquet", split_hash=h)
    write_table("retakes", w["retakes"], d / "retakes.parquet")
    for p, text in w["texts"].items():
        (d / "root" / p).parent.mkdir(parents=True, exist_ok=True)
        (d / "root" / p).write_text(text)
    w["imagenome"].to_csv(d / "ig.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/paper2/n2.yaml").read_text())
    cfg.update(split=str(d / "split.parquet"), pairs=str(d / "pairs.parquet"), studies=str(d / "studies.parquet"),
               labels=str(d / "labels.parquet"), retakes=str(d / "retakes.parquet"), images=None,
               report_root=str(d / "root"), imagenome_relations=str(d / "ig.csv"))
    cfg["audit"]["n"] = 4
    (tmp_path / "n2.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path, cfg, h


def test_t2a2_mine_then_audit(n2_inputs):
    tmp, cfg, h = n2_inputs
    _run("t2a2_stable_pairs.py", "n2.yaml", tmp)
    c11 = read_table("stable_pairs", tmp / cfg["out"], current_split_hash=h)
    assert set(c11["population"]) == {"C1", "C2"}
    assert not c11["pair_id"].str.contains("sT").any()            # test patient never read
    c2 = c11[c11["population"] == "C2"]
    assert c2["pair_id"].nunique() == 3                            # stable_finding, study_wide, negated_change
    sheet = pd.read_csv(tmp / cfg["out_audit_sheet"], dtype=str, keep_default_na=False)
    assert len(sheet) == 4
    # no report text in any output table: only identifiers and labels
    for k in ("out_candidates", "out_counts", "out_audit_sheet"):
        text = (tmp / cfg[k]).read_text().lower()
        assert "effusion is" not in text and "unchanged" not in text, k
    # the sheet is never redrawn once it exists
    sheet["mark_saad"] = "correct"
    sheet["mark_kvs"] = ["correct", "correct", "correct", "incorrect"]
    sheet.loc[3, "adjudicated"] = "correct"
    sheet.to_csv(tmp / cfg["out_audit_sheet"], index=False)
    r = _run("t2a2_stable_pairs.py", "n2.yaml", tmp)
    assert "NOT redrawn" in r.stderr
    again = pd.read_csv(tmp / cfg["out_audit_sheet"], dtype=str, keep_default_na=False)
    assert (again["mark_saad"] == "correct").all()
    _run("t2a2_audit.py", "n2.yaml", tmp)
    m = pd.read_csv(tmp / cfg["out_audit_metrics"]).iloc[0]
    assert m["precision"] == 1.0 and bool(m["complete"]) and not bool(m["stop_rule"])
    assert (tmp / cfg["out_audit_by_transition"]).exists()
    reg = pd.read_csv(tmp / "runs/registry.csv")
    assert {"T2.A2", "T2.A2-audit"} <= set(reg["experiment"]) and (reg["status"] == "ok").all()
