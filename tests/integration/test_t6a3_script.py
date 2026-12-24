"""T6.A3 / E2.6 robustness end to end on invented contract tables (tests/synthetic_t4.py)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cxr.shared.io import read_table, split_hash, write_table
from tests.p2_eval_synth import prereg_dict
from tests.synthetic_t4 import write_contract_tables

ROOT = Path(__file__).resolve().parents[2]
KEY = ["pair_id", "finding", "zone"]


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
    tmp = tmp_path_factory.mktemp("e26")
    paths = write_contract_tables(tmp / "in", {"fit": 700, "val": 300, "cal_p2": 500, "test": 300}, change_share=0.15)
    split = read_table("split", paths["split"])
    h = split_hash(split)
    pairs = read_table("pairs", paths["pairs"])
    stable = read_table("stable_pairs", paths["stable_pairs"], current_split_hash=h)
    sp = pairs.assign(split=pairs["subject_id"].map(split.set_index("subject_id")["split"]))
    # half of the cal_p2 AP>AP stable rows become C1 (stand-in for same-session retakes)
    apap = set(sp.loc[(sp["split"] == "cal_p2") & (sp["v0"] == "AP") & (sp["v1"] == "AP"), "pair_id"])
    c1 = stable["pair_id"].isin(sorted(apap)[: len(apap) // 2])
    stable.loc[c1, "population"] = "C1"
    write_table("stable_pairs", stable, paths["stable_pairs"], split_hash=h)
    # expert labels on val and test pairs: stable if every row is stable, else the sign of the change
    sc = pd.read_parquet(paths["scores"])
    s0 = sc.rename(columns={"dicom_id": "prior_dicom", "prob": "s0"})[["prior_dicom", "finding", "zone", "s0"]]
    s1 = sc.rename(columns={"dicom_id": "current_dicom", "prob": "s1"})[["current_dicom", "finding", "zone", "s1"]]
    d = pairs.merge(s0, on="prior_dicom").merge(s1, on=["current_dicom", "finding", "zone"])
    d["delta"] = d["s1"] - d["s0"]
    d = d.merge(stable[KEY].assign(st=True), on=KEY, how="left").fillna({"st": False})
    lab = []
    for (pid, f), g in d[d["pair_id"].isin(sp.loc[sp["split"].isin(["val", "test"]), "pair_id"])].groupby(
            ["pair_id", "finding"]):
        ch = g[~g["st"].astype(bool)]
        lab.append({"benchmark": "ms_cxr_t" if hash(pid) % 2 else "imagenome_gold", "pair_id": pid, "finding": f,
                    "label": "stable" if ch.empty else ("worse" if ch["delta"].mean() > 0 else "improved"),
                    "zone": None})
    pd.DataFrame(lab).to_parquet(tmp / "labels.parquet", index=False)
    cal_pairs = set(sp.loc[sp["split"] == "cal_p2", "pair_id"])
    changed = d[d["pair_id"].isin(cal_pairs) & ~d["st"].astype(bool)][KEY]
    changed.to_parquet(tmp / "changed.parquet", index=False)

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
              also_decide={})
    (tmp / "a2.yaml").write_text(yaml.safe_dump(a2))
    (tmp / "prereg.yaml").write_text(yaml.safe_dump(prereg_dict("nogit", h)))
    pdir = tmp / "perturb"
    pdir.mkdir()
    files = []
    for name in ("descriptor_noise", "changed_injection", "cal_subsample", "scorer_swap_logit", "c1_only_apap",
                 "e2_7_mask_prior"):
        p = yaml.safe_load((ROOT / f"configs/paper2/e2_6/{name}.yaml").read_text())
        p["repeats"] = min(p.get("repeats", 1), 2)
        if name == "changed_injection":
            p["changed_rows"] = str(tmp / "changed.parquet")
        if name == "scorer_swap_logit":
            p["scores"] = str(paths["scores"])
        (pdir / f"{name}.yaml").write_text(yaml.safe_dump(p))
        files.append(str(pdir / f"{name}.yaml"))
    cfg = {"prereg": str(tmp / "prereg.yaml"), "decision_config": "a2.yaml", "labels": str(tmp / "labels.parquet"),
           "perturbations": files, "out_table": "reports/tables/e2_6.tex", "out_figure": "reports/figures/e2_6.pdf",
           "numbers": "NUMBERS.md", "runs_dir": "runs"}
    (tmp / "e26.yaml").write_text(yaml.safe_dump(cfg))
    return tmp


def test_e26_rehearsal_on_val(setup):
    tmp = setup
    r = _run("t6a3_e26.py", "e26.yaml", tmp, "--split", "val")
    assert r.returncode == 0, r.stderr[-3000:]
    rel = pd.read_csv(tmp / "reports/tables/e2_6_rehearsal_val.csv")
    names = set(rel["perturbation"])
    assert {"baseline", "descriptor_noise_eval", "changed_injection", "cal_subsample", "scorer_swap_s0_logit",
            "c1_only_apap", "e2_7_mask_prior"} == names
    base = rel[rel["perturbation"] == "baseline"].iloc[0]
    assert base["d_worst_fcr"] == pytest.approx(0.0)
    inj = rel[rel["perturbation"] == "changed_injection"].sort_values("level")
    # changed rows in the calibration set widen the intervals: fewer false changes, lower recall
    assert inj["worst_fcr"].iloc[-1] <= base["worst_fcr"] + 1e-9
    assert inj["ms_cxr_t.recall_worse"].iloc[-1] <= base["ms_cxr_t.recall_worse"] + 1e-9
    runs = pd.read_csv(tmp / "reports/tables/e2_6_rehearsal_val_runs.csv")
    assert (runs.loc[runs["kind"] == "changed_injection", "n_injected"] > 0).all()
    sub = runs[runs["kind"] == "cal_subsample"]
    assert sub["n_cal_patients"].min() < runs.loc[runs["kind"] == "none", "n_cal_patients"].iloc[0]
    assert (tmp / "reports/figures/e2_6_rehearsal_val.pdf").exists()
    assert np.isfinite(rel["worst_fcr"]).all()
    assert not (tmp / "NUMBERS.md").exists()


def test_e26_test_split_needs_unlock_then_confirmatory(setup):
    tmp = setup
    r = _run("t6a3_e26.py", "e26.yaml", tmp)
    assert r.returncode != 0
    r = _run("t6a3_e26.py", "e26.yaml", tmp, unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "<!-- BEGIN E2.6 -->" in (tmp / "NUMBERS.md").read_text()
    assert (tmp / "reports/tables/e2_6.tex").exists()
