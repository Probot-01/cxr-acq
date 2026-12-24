"""T6.A1 / E2.5 script end to end on invented reports and decisions (tests/synthetic_t6.py)."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.synthetic_t6 import build_t6, e25_config

ROOT = Path(__file__).resolve().parents[2]


def _run(cfg, tmp_path, *args, unlock=True):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
           "CXR_UNLOCK_LOG": str(tmp_path / "unlock.log")}
    env.pop("CXR_UNLOCK_TEST", None)
    if unlock:
        env["CXR_UNLOCK_TEST"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "scripts/t6a1_e25.py"), "--config", str(cfg), *args],
                          cwd=tmp_path, capture_output=True, text=True, env=env)


@pytest.fixture
def cfg(tmp_path):
    paths = build_t6(tmp_path)
    c = e25_config(paths, tmp_path, ROOT)
    (tmp_path / "e25.yaml").write_text(yaml.safe_dump(c))
    return tmp_path / "e25.yaml"


def test_e25_confirmatory_then_refuses_second(tmp_path, cfg):
    r = _run(cfg, tmp_path)
    assert r.returncode == 0, r.stderr
    n3 = pd.read_csv(tmp_path / "reports/tables/e2_5_n3.csv").set_index("cue")
    assert n3.loc["rotated", "auroc"] > 0.7 and n3.loc["low_volumes", "auroc"] > 0.7
    rates = pd.read_csv(tmp_path / "reports/tables/e2_5_n5_flag_rate.csv").set_index("group")
    assert 0 < rates.loc["all", "flag_rate"] < 1
    enr = pd.read_csv(tmp_path / "reports/tables/e2_5_n5_enrichment.csv").iloc[0]
    assert enr["odds_ratio"] > 1      # spurious claims on expert-stable pairs are the flagged ones
    claims = pd.read_csv(tmp_path / "reports/tables/e2_5_claims.csv")
    assert "subject_id" not in claims.columns and not any("text" in c for c in claims.columns)
    assert "<!-- BEGIN E2.5 -->" in (tmp_path / "NUMBERS.md").read_text()
    r2 = _run(cfg, tmp_path)
    assert r2.returncode != 0 and "already has a confirmatory run" in r2.stderr


def test_e25_rehearsal_and_test_lock(tmp_path, cfg):
    r = _run(cfg, tmp_path, "--split", "val", unlock=False)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "reports/tables/e2_5_rehearsal_val.tex").exists()
    assert not (tmp_path / "NUMBERS.md").exists()
    r = _run(cfg, tmp_path, unlock=False)
    assert r.returncode != 0


def test_e25_audit_sheet_and_score(tmp_path, cfg):
    r = _run(cfg, tmp_path, "--audit-sheet", unlock=False)
    assert r.returncode == 0, r.stderr
    p = tmp_path / "reports/tables/n5_audit.csv"
    s = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert 0 < len(s) <= 100
    r = _run(cfg, tmp_path, "--audit-sheet", unlock=False)
    assert r.returncode != 0 and "never overwritten" in r.stderr
    s["mark_saad"] = "correct"
    s["mark_kvs"] = ["correct"] * (len(s) - 1) + ["incorrect"]
    s.loc[len(s) - 1, "adjudicated"] = "incorrect"
    s.to_csv(p, index=False)
    r = _run(cfg, tmp_path, "--audit-score", unlock=False)
    assert r.returncode == 0, r.stderr
    m = pd.read_csv(tmp_path / "reports/tables/n5_audit_metrics.csv").iloc[0]
    assert m["precision"] == pytest.approx((len(s) - 1) / len(s)) and bool(m["complete"])
