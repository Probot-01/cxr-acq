"""Runs the T4.A1 and T4.A2 scripts end to end on invented contract tables (tests.synthetic_t4.py)."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from cxr.shared.io import read_metadata, read_table, split_hash
from tests.synthetic_t4 import write_contract_tables

ROOT = Path(__file__).resolve().parents[2]


def _run(script, cfg, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", cfg], cwd=cwd,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


def test_reference_then_decision(tmp_path):
    paths = write_contract_tables(tmp_path / "in", {"fit": 800, "val": 400, "cal_p2": 400, "test": 20})
    inputs = {"split": str(paths["split"]), "pairs": str(paths["pairs"]), "scores": str(paths["scores"]),
              "acq": str(paths["acq"]), "zones": str(paths["zones"]), "labels": str(paths["labels_n1"]),
              "stable_pairs": str(paths["stable_pairs"]), "score_col": "prob"}
    a1 = yaml.safe_load((ROOT / "configs/paper2/t4a1_reference.yaml").read_text())
    a1.update(inputs=inputs, lgbm_fixed={"n_estimators": 150}, lgbm_grid={"num_leaves": [3, 7]},
              model_out="models/ref.pkl", table_out="out/pair_table.parquet")
    (tmp_path / "a1.yaml").write_text(yaml.safe_dump(a1))
    a2 = yaml.safe_load((ROOT / "configs/paper2/t4a2_decision.yaml").read_text())
    a2.update(inputs=inputs, reference_model="models/ref.pkl", n_min=50, decisions_out="out/c13_val.parquet",
              also_decide={"fit": "out/c13_fit.parquet"})
    a2["w_max"]["pleural_effusion"] = 10.0
    (tmp_path / "a2.yaml").write_text(yaml.safe_dump(a2))

    _run("t4a1_reference.py", "a1.yaml", tmp_path)
    ev = pd.read_csv(tmp_path / "reports/tables/t4a1_val_eval.csv")
    assert set(ev["method"]) == {"reference_lgbm", "reference_linear", "B2.0", "B2.1", "B2.2", "B2.3"}
    assert {"ALL", "PA>PA", "AP>AP", "PA>AP", "AP>PA"} <= set(ev["stratum"])
    table = pd.read_parquet(tmp_path / "out/pair_table.parquet")
    assert not table["split"].eq("test").any()

    _run("t4a2_decision.py", "a2.yaml", tmp_path)
    split = read_table("split", paths["split"])
    h = split_hash(split)
    c13 = read_table("p2_decisions", tmp_path / "out/c13_val.parquet", current_split_hash=h)
    assert read_metadata(tmp_path / "out/c13_val.parquet")["cxr.contract"] == "C13"
    val_pairs = set(table.loc[table["split"] == "val", "pair_id"])
    assert set(c13["pair_id"]) == val_pairs
    c13_fit = read_table("p2_decisions", tmp_path / "out/c13_fit.parquet", current_split_hash=h)
    assert set(c13_fit["pair_id"]) == set(table.loc[table["split"] == "fit", "pair_id"])
    assert c13.loc[c13["decision"] == "indeterminate", "reason"].notna().all()
    assert c13["decision"].isin(["worse", "new", "improved", "resolved"]).any()
    fcr = pd.read_csv(tmp_path / "reports/tables/t4a2_false_change_rate.csv")
    checked = fcr[fcr["checked"] & (fcr["stratum"] != "ALL")]
    assert len(checked) >= 4 and checked["ok"].all()
    cov = pd.read_csv(tmp_path / "reports/tables/t4a2_val_calibrated_coverage.csv")
    assert set(cov["method"]) == {"reference_lgbm+mondrian", "B2.1+conformal", "B2.2+conformal"}
    for f in ("t4a2_decision_distribution.csv", "t4a2_w_max.csv", "t4a2_calibration_strata.csv"):
        assert (tmp_path / "reports/tables" / f).exists()
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "T4.A1" in reg and "T4.A2" in reg and ",failed," not in reg
