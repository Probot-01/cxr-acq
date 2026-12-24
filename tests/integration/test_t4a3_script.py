"""T4.A3 B2.4 script end to end on invented contract tables and feature shards."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from cxr.shared.io import read_table, split_hash
from tests.synthetic_t4 import write_contract_tables
from tests.synthetic_t4a3 import write_features, write_relations

ROOT = Path(__file__).resolve().parents[2]


def _run(cfg, cwd, unlock=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
           "CXR_UNLOCK_LOG": str(Path(cwd) / "unlock.log")}
    env.pop("CXR_UNLOCK_TEST", None)
    if unlock:
        env["CXR_UNLOCK_TEST"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "scripts/t4a3_b24.py"), "--config", str(cfg)], cwd=cwd,
                          capture_output=True, text=True, env=env)


def _setup(tmp_path, **over):
    paths = {k: str(v) for k, v in write_contract_tables(tmp_path / "in", {"fit": 200, "val": 100, "test": 30},
                                                         change_share=0.3).items()}
    feats = write_features(tmp_path / "feat", paths, encoder_id="microsoft/rad-dino")
    cfg = yaml.safe_load((ROOT / "configs/paper2/t4a3_b24.yaml").read_text())
    cfg["inputs"].update(split=paths["split"], pairs=paths["pairs"], scores=paths["scores"], acq=paths["acq"],
                         zones=paths["zones"], labels=paths["labels_n1"], stable_pairs=paths["stable_pairs"])
    cfg.update(relations=write_relations(tmp_path, paths), features=feats, decision_config=None,
               model_out="models/b24.pkl", decisions_out="out/b2_4_{split}.parquet")
    cfg["encoder"].update(licence="MIT (fixture)", weights_source="fixture")
    cfg.update(over)
    (tmp_path / "b24.yaml").write_text(yaml.safe_dump(cfg))
    return paths


def test_b24_end_to_end_on_val(tmp_path):
    paths = _setup(tmp_path)
    r = _run(tmp_path / "b24.yaml", tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    h = split_hash(read_table("split", paths["split"]))
    c13 = read_table("p2_decisions", tmp_path / "out/b2_4_val.parquet", current_split_hash=h)
    assert c13["q_lo"].isna().all() and c13["decision"].isin(["worse", "improved", "new", "resolved"]).any()
    m = pd.read_csv(tmp_path / "reports/tables/t4a3_val_metrics.csv")
    assert m["macro_f1"].iloc[0] > 0.6
    enc = (tmp_path / "reports/tables/t4a3_encoder.json").read_text()
    assert "MIT (fixture)" in enc and "fx123" in enc
    assert not (tmp_path / "unlock.log").exists()


def test_b24_refuses_without_licence_and_test_without_unlock(tmp_path):
    _setup(tmp_path)
    cfg = yaml.safe_load((tmp_path / "b24.yaml").read_text())
    cfg["encoder"]["licence"] = None
    (tmp_path / "nolic.yaml").write_text(yaml.safe_dump(cfg))
    r = _run(tmp_path / "nolic.yaml", tmp_path)
    assert r.returncode != 0 and "licence" in r.stderr
    cfg["encoder"]["licence"] = "MIT"
    cfg["predict_splits"] = ["val", "test"]
    (tmp_path / "test.yaml").write_text(yaml.safe_dump(cfg))
    r = _run(tmp_path / "test.yaml", tmp_path)
    assert r.returncode != 0 and "TestLockError" in r.stderr
    r = _run(tmp_path / "test.yaml", tmp_path, unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (tmp_path / "out/b2_4_test.parquet").exists() and (tmp_path / "unlock.log").exists()


def test_b24_refuses_feature_header_of_another_encoder(tmp_path):
    _setup(tmp_path)
    cfg = yaml.safe_load((tmp_path / "b24.yaml").read_text())
    cfg["encoder"]["id"] = "microsoft/BiomedVLP-BioViL-T"
    cfg["encoder"]["role"] = "biovil_t"
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(cfg))
    r = _run(tmp_path / "x.yaml", tmp_path)
    assert r.returncode != 0 and "feature header encoder" in r.stderr
