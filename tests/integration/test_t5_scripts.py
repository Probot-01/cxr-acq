"""End-to-end runs of the T5.A1 / T5.A2 evaluation scripts on invented data (tests/p2_eval_synth.py)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cxr.shared.io import write_table
from tests.p2_eval_synth import build, e22_config, prereg_dict

ROOT = Path(__file__).resolve().parents[2]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run(script, cfg, tmp_path, *args, unlock=True):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
           "CXR_UNLOCK_LOG": str(tmp_path / "unlock.log")}
    env.pop("CXR_UNLOCK_TEST", None)
    if unlock:
        env["CXR_UNLOCK_TEST"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *args],
                          cwd=tmp_path, capture_output=True, text=True, env=env)


@pytest.fixture
def synth(tmp_path):
    paths = build(tmp_path / "in")
    cfg = e22_config(paths, tmp_path)
    (tmp_path / "e22.yaml").write_text(yaml.safe_dump(cfg))
    return paths, cfg


def test_e22_confirmatory_run_then_refuses_second(tmp_path, synth):
    r = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path)
    assert r.returncode == 0, r.stderr
    tex = (tmp_path / "reports/tables/e2_2.tex").read_text()
    assert r"\begin{tabular}" in tex and "confirmatory" in tex
    assert (tmp_path / "reports/figures/e2_2.pdf").exists()
    worst = pd.read_csv(tmp_path / "reports/tables/e2_2_worst.csv")
    w = worst[(worst["alpha_block"] == 0.1) & (worst["population"] == "C1+C2")].set_index("method")
    # invented data: B2.0 ignores the view shift and fails in a mismatched stratum; ours stays near alpha
    assert w.loc["B2.0", "worst_stratum"] in ("PA>AP", "AP>PA") and w.loc["B2.0", "worst_fcr"] > 0.2
    assert w.loc["ours", "worst_fcr"] < 0.15
    per = pd.read_csv(tmp_path / "reports/tables/e2_2.csv")
    assert set(per["population"]) == {"C1", "C2", "C1+C2"} and set(per["alpha_block"]) == {0.1, 0.05}
    numbers = (tmp_path / "NUMBERS.md").read_text()
    assert "<!-- BEGIN E2.2 -->" in numbers and "e2_2.ours.a0.1.C1+C2.worst_fcr" in numbers
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "E2.2" in reg and ",ok," in reg
    r2 = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path)
    assert r2.returncode != 0 and "already has a confirmatory run" in r2.stderr
    r3 = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path, "--rerun-reason", "test of the deviation log")
    assert r3.returncode == 0, r3.stderr
    assert "test of the deviation log" in (tmp_path / "reports/deviations.md").read_text()


def test_e22_refuses_test_without_unlock(tmp_path, synth):
    r = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path, unlock=False)
    assert r.returncode != 0 and "TestLockError" in r.stderr
    assert not (tmp_path / "reports/tables/e2_2.tex").exists()


def test_e22_rehearsal_on_val_needs_no_unlock_and_writes_no_numbers(tmp_path, synth):
    r = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path, "--split", "val", unlock=False)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "reports/tables/e2_2_rehearsal_val.tex").exists()
    assert not (tmp_path / "reports/tables/e2_2.tex").exists() and not (tmp_path / "NUMBERS.md").exists()


def test_e22_wrong_commit_is_refused(tmp_path, synth):
    paths, _ = synth
    Path(paths["prereg"]).write_text(yaml.safe_dump(prereg_dict("deadbeef", paths["split_hash"])))
    r = _run("t5a1_e22.py", tmp_path / "e22.yaml", tmp_path)
    assert r.returncode != 0 and "pre-registered commit" in r.stderr


def test_e22_thresholds_come_from_prereg(tmp_path, synth, monkeypatch):
    """The same inputs give a different H2.2 verdict only when prereg.yaml changes."""
    paths, _ = synth
    monkeypatch.chdir(tmp_path)
    mod = _script("t5a1_e22")
    verdicts = {}
    for bound in (0.12, 0.99):
        d = prereg_dict("nogit", paths["split_hash"])
        d["paper2"]["e2_2"]["bounds"][0]["max_upper_bound"] = bound
        Path(paths["prereg"]).write_text(yaml.safe_dump(d))
        w = mod.main(str(tmp_path / "e22.yaml"), "val")["worst"]
        verdicts[bound] = bool(w[(w["method"] == "ours") & (w["alpha_block"] == 0.1)
                                 & (w["population"] == "C1+C2")]["all_strata_within_bound"].iloc[0])
    assert verdicts == {0.12: False, 0.99: True}


def test_e23_end_to_end(tmp_path, synth, monkeypatch):
    paths, cfg = synth
    c = {k: v for k, v in cfg.items() if k not in ("out_table", "out_figure")}
    c["labels"] = paths["labels"]
    c["decisions"] = [d for d in paths["decisions"] if d["alpha"] in (0.1, None)]
    c["out_table"] = str(tmp_path / "reports/tables/e2_3.tex")
    c["out_matched"] = str(tmp_path / "reports/tables/e2_3_matched.tex")
    c["out_figure"] = str(tmp_path / "reports/figures/e2_3_risk_coverage.pdf")
    (tmp_path / "e23.yaml").write_text(yaml.safe_dump(c))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CXR_UNLOCK_TEST", "1")
    res = _script("t5a2_e23").main(str(tmp_path / "e23.yaml"), "test")
    m = res["metrics"]
    assert set(m["benchmark"]) == {"ms_cxr_t", "imagenome_gold"} and len(m) == 12
    assert m["macro_f1"].between(0, 1).all() and m.loc[m["method"] == "B2.4", "aurc"].isna().all()
    mt = res["matched"]
    assert set(mt["comparator"]) == {"B2.0", "B2.3"} and set(mt["direction"]) == {"worse", "improved"}
    assert (mt["comparator_fcr"] <= mt["target_fcr"] + 1e-12).all()
    for f in ("e2_3.tex", "e2_3_matched.tex", "e2_3_matched.csv", "e2_3_risk_coverage.csv"):
        assert (tmp_path / "reports/tables" / f).exists(), f
    assert (tmp_path / "reports/figures/e2_3_risk_coverage.pdf").exists()
    assert "e2_3.ms_cxr_t.ours_vs_B2.0.worse.p_holm" in (tmp_path / "NUMBERS.md").read_text()


def _padchest_csv(path, rng):
    rows = []
    projs = ["PA", "AP", "AP_horizontal", "L"]
    for p in range(60):
        for k in range(4):
            date = 20150101 + 100 * k + (0 if k < 3 else 0)
            lab = "['unchanged', 'cardiomegaly']" if rng.random() < 0.6 else "['normal']"
            rows.append({"ImageID": f"img{p}_{k}.png", "StudyID": f"st{p}_{k}", "PatientID": f"pt{p}",
                         "StudyDate_DICOM": date if k < 3 else 20150101 + 200,  # k=3 same day as k=2
                         "Projection": projs[rng.integers(3)] if k else "PA", "Labels": lab,
                         "MethodLabel": "Physician" if p % 3 == 0 else "RNN_model"})
        rows.append({"ImageID": f"lat{p}.png", "StudyID": f"st{p}_0", "PatientID": f"pt{p}",
                     "StudyDate_DICOM": 20150101, "Projection": "L", "Labels": "['normal']",
                     "MethodLabel": "RNN_model"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_padchest_preparation_and_e24(tmp_path, synth, monkeypatch):
    paths, _ = synth
    rng = np.random.default_rng(3)
    _padchest_csv(tmp_path / "padchest.csv", rng)
    pcfg = {"csv": str(tmp_path / "padchest.csv"), "salt": "fx-salt", "recal_fraction": 0.5,
            "projection_map": {"PA": "PA", "AP": "AP_erect", "AP_horizontal": "AP_supine"},
            "out": str(tmp_path / "padchest_pairs.parquet"), "counts_out": str(tmp_path / "counts.csv")}
    (tmp_path / "pc.yaml").write_text(yaml.safe_dump(pcfg))
    r = _run("t5a2_prepare_padchest.py", tmp_path / "pc.yaml", tmp_path, unlock=False)
    assert r.returncode == 0, r.stderr
    pp = pd.read_parquet(tmp_path / "padchest_pairs.parquet")
    assert len(pp) == 60 * 2  # 3 dated studies per patient -> 2 pairs; the same-day 4th study is skipped
    assert pp["pair_id"].str.startswith("padchest:").all() and pp["unchanged"].any() and (~pp["unchanged"]).any()
    assert not set(pp.loc[pp.role == "eval", "subject_id"]) & set(pp.loc[pp.role == "recal", "subject_id"])
    names = ("PA", "AP_erect", "AP_supine")
    assert set(pp["stratum"]) <= {f"{a}>{b}" for a in names for b in names}

    # decisions without and with recalibration: the uncalibrated rule ignores a supine shift
    h = paths["split_hash"]
    shift = pp["stratum"].map(lambda s: 1.5 if s.endswith("AP_supine") and not s.startswith("AP_supine") else 0.0)
    dfs = {}
    for cond in ("no", "yes"):
        rows = []
        for pid, sh in zip(pp["pair_id"], shift, strict=True):
            for z in ("RLZ", "LLZ"):
                ds = float(rng.normal(sh, 1.0))
                centre = sh if cond == "yes" else 0.0
                dec = "worse" if ds > centre + 1.645 else ("improved" if ds < centre - 1.645 else "stable")
                rows.append({"pair_id": pid, "finding": "pleural_effusion", "zone": z, "delta_s": ds,
                             "q_lo": centre - 1.645, "q_hi": centre + 1.645, "Q_k": 0.0, "p_plus": np.nan,
                             "p_minus": np.nan, "decision": dec, "reason": None, "stratum": "x",
                             "run_id": f"pc-{cond}"})
        dfs[cond] = write_table("p2_decisions", pd.DataFrame(rows), tmp_path / f"pc_{cond}.parquet", split_hash=h)
    ecfg = {"prereg": paths["prereg"], "split_hash": paths["split_hash_file"],
            "cohorts": [{"name": "padchest", "pairs": str(tmp_path / "padchest_pairs.parquet"),
                         "without_recal": {"path": str(dfs["no"])}, "with_recal": {"path": str(dfs["yes"])}}],
            "out_table": str(tmp_path / "reports/tables/e2_4.tex"), "numbers": str(tmp_path / "NUMBERS.md"),
            "runs_dir": str(tmp_path / "runs")}
    (tmp_path / "e24.yaml").write_text(yaml.safe_dump(ecfg))
    monkeypatch.chdir(tmp_path)
    res = _script("t5a2_e24").main(str(tmp_path / "e24.yaml"))
    w = res["worst"].set_index("condition")
    assert w.loc["without_recal", "worst_fcr"] > w.loc["with_recal", "worst_fcr"]
    assert w.loc["without_recal", "limit"] == pytest.approx(0.15) and w.loc["with_recal", "limit"] == pytest.approx(0.1)
    per = res["per"]
    evaluated = per.groupby("condition")["n_rows"].sum()
    n_eval = int(((pp.role == "eval") & pp.unchanged).sum()) * 2
    assert (evaluated == n_eval).all()  # only evaluation-part unchanged pairs are counted
    assert (tmp_path / "reports/tables/e2_4.tex").exists()
    assert "e2_4.padchest.with_recal.worst_fcr" in (tmp_path / "NUMBERS.md").read_text()

    # a patient in both parts is refused
    first = pp.iloc[[0]]
    other_role = "recal" if first["role"].iloc[0] == "eval" else "eval"
    bad = pd.concat([pp, first.assign(pair_id="padchest:dup", role=other_role)])
    bad.to_parquet(tmp_path / "bad.parquet", index=False)
    from cxr.paper2.evaluation import EvaluationInputError
    with pytest.raises(EvaluationInputError, match="both"):
        sys.modules["t5a2_e24"].load_cohort_pairs(str(tmp_path / "bad.parquet"), ["PA>PA"])
