"""Test-split C13 for ours and B2.0-B2.3 at each prereg alpha, then E2.2 reads them (stand-in data)."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cxr.shared.io import read_table, split_hash
from tests.p2_eval_synth import METHODS, prereg_dict
from tests.synthetic_t4 import FINDINGS, write_contract_tables

ROOT = Path(__file__).resolve().parents[2]


def _run(script, cfg, cwd, *args, unlock=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
           "CXR_UNLOCK_LOG": str(Path(cwd) / "unlock.log")}
    env.pop("CXR_UNLOCK_TEST", None)
    if unlock:
        env["CXR_UNLOCK_TEST"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", cfg, *args], cwd=cwd,
                          capture_output=True, text=True, env=env)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dec")
    paths = write_contract_tables(tmp / "in", {"fit": 600, "val": 300, "cal_p2": 400, "test": 300})
    h = split_hash(read_table("split", paths["split"]))
    inputs = {"split": str(paths["split"]), "pairs": str(paths["pairs"]), "scores": str(paths["scores"]),
              "acq": str(paths["acq"]), "zones": str(paths["zones"]), "labels": str(paths["labels_n1"]),
              "stable_pairs": str(paths["stable_pairs"]), "score_col": "prob"}
    a1 = yaml.safe_load((ROOT / "configs/paper2/t4a1_reference.yaml").read_text())
    a1.update(inputs=inputs, lgbm_fixed={"n_estimators": 100}, lgbm_grid={"num_leaves": [7]},
              model_out="models/ref.pkl", table_out="out/pair_table.parquet")
    (tmp / "a1.yaml").write_text(yaml.safe_dump(a1))
    r = _run("t4a1_reference.py", "a1.yaml", tmp)
    assert r.returncode == 0, r.stderr[-3000:]
    a2 = yaml.safe_load((ROOT / "configs/paper2/t4a2_decision.yaml").read_text())
    a2.update(inputs=inputs, reference_model="models/ref.pkl", n_min=30, decisions_out="out/c13_val.parquet",
              also_decide={},
              # set but inactive: the test run refuses unset values (no width check, no score-based absence)
              w_max={f: 1e6 for f in FINDINGS}, absent_threshold={f: -1e6 for f in FINDINGS})
    (tmp / "a2.yaml").write_text(yaml.safe_dump(a2))
    pre = prereg_dict("nogit", h)
    pre["paper2"]["methods"] = [{"id": m, "score": s} for m, s in METHODS if m != "B2.4"]
    (tmp / "prereg.yaml").write_text(yaml.safe_dump(pre))
    cfg = yaml.safe_load((ROOT / "configs/paper2/t4_decide_test.yaml").read_text())
    cfg.update(prereg="prereg.yaml", decision_config="a2.yaml")
    (tmp / "dec.yaml").write_text(yaml.safe_dump(cfg))
    return tmp, paths, h


def test_rehearsal_on_val_and_lock(setup):
    tmp, paths, h = setup
    r = _run("t4_decide_test.py", "dec.yaml", tmp, "--split", "val")
    assert r.returncode == 0, r.stderr[-3000:]
    s = pd.read_csv(tmp / "reports/tables/t4_test_decisions_rehearsal_val.csv")
    assert len(s) == 10 and set(s["alpha"]) == {0.1, 0.05}
    assert not s.loc[s["alpha"] == 0.1, "refitted"].any() and s.loc[s["alpha"] == 0.05, "refitted"].all()
    split = read_table("split", paths["split"])
    val_subj = set(split.loc[split["split"] == "val", "subject_id"])
    pairs = read_table("pairs", paths["pairs"])
    val_pairs = set(pairs.loc[pairs["subject_id"].isin(val_subj), "pair_id"])
    for m in ("ours", "b2_0", "b2_1", "b2_2", "b2_3"):
        for a in (0.1, 0.05):
            c = read_table("p2_decisions", tmp / f"data/processed/paper2/decisions/{m}_a{a}_rehearsal_val.parquet",
                           current_split_hash=h)
            assert set(c["pair_id"]) == val_pairs
    # ours at 0.1 equals the T4.A2 val decisions (same frozen path)
    r = _run("t4a2_decision.py", "a2.yaml", tmp)
    assert r.returncode == 0, r.stderr[-3000:]
    a = read_table("p2_decisions", tmp / "out/c13_val.parquet", current_split_hash=h)
    b = read_table("p2_decisions", tmp / "data/processed/paper2/decisions/ours_a0.1_rehearsal_val.parquet",
                   current_split_hash=h)
    key = ["pair_id", "finding", "zone"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    assert len(m) == len(a) and (m["decision_a"] == m["decision_b"]).all()
    # stricter level: fewer changes for ours; B2.0 / B2.3 have no p-values and Q_k = 0
    ch = s.assign(chg=s[["worse", "new", "improved", "resolved"]].sum(axis=1)).set_index(["method", "alpha"])["chg"]
    assert ch[("ours", 0.05)] <= ch[("ours", 0.1)]
    b0 = read_table("p2_decisions", tmp / "data/processed/paper2/decisions/b2_0_a0.1_rehearsal_val.parquet",
                    current_split_hash=h)
    assert b0["p_plus"].isna().all() and (b0["Q_k"] == 0).all()
    # test without the unlock is refused
    r = _run("t4_decide_test.py", "dec.yaml", tmp)
    assert r.returncode != 0
    assert not (tmp / "data/processed/paper2/decisions/ours_a0.1.parquet").exists()


def test_test_run_refuses_unset_thresholds(setup):
    tmp, _, _ = setup
    good = (tmp / "a2.yaml").read_text()
    a2 = yaml.safe_load(good)
    a2.update(w_max={f: None for f in a2["w_max"]})
    (tmp / "a2.yaml").write_text(yaml.safe_dump(a2))
    try:
        r = _run("t4_decide_test.py", "dec.yaml", tmp, unlock=True)
    finally:
        (tmp / "a2.yaml").write_text(good)
    assert r.returncode != 0 and "w_max not set" in r.stderr


def test_confirmatory_test_run_feeds_e22(setup):
    tmp, paths, h = setup
    r = _run("t4_decide_test.py", "dec.yaml", tmp, unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    r2 = _run("t4_decide_test.py", "dec.yaml", tmp, unlock=True)
    assert r2.returncode != 0 and "already has a confirmatory run" in r2.stderr
    decs = [{"method": m, "alpha": a,
             "path": f"data/processed/paper2/decisions/{m.lower().replace('.', '_')}_a{a}.parquet"}
            for m, _ in METHODS if m != "B2.4" for a in (0.1, 0.05)]
    e22 = {"prereg": "prereg.yaml", "split": str(paths["split"]), "split_hash": "split.sha256",
           "pairs": str(paths["pairs"]), "stable_pairs": str(paths["stable_pairs"]), "decisions": decs}
    (tmp / "split.sha256").write_text(h + "\n")
    (tmp / "e22.yaml").write_text(yaml.safe_dump(e22))
    r = _run("t5a1_e22.py", "e22.yaml", tmp, unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    worst = pd.read_csv(tmp / "reports/tables/e2_2_worst.csv")
    assert set(worst["method"]) == {"ours", "B2.0", "B2.1", "B2.2", "B2.3"}
