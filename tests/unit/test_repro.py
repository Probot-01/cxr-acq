"""T7.A1 reproduction pipeline and number audit on made-up NUMBERS.md files and runs."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cxr.reporting import update_numbers
from cxr.repro import (
    Pipeline,
    audit_manuscript,
    audit_registry,
    check_scripts,
    compare_numbers,
    parse_numbers,
)
from cxr.runs import end_run, start_run

ROOT = Path(__file__).resolve().parents[2]


def _numbers(tmp, vals, exp="E2.2", run_id="r1", name="NUMBERS.md"):
    p = tmp / name
    update_numbers(p, exp, vals, run_id, "scripts/x.py", "abc123")
    return p


def test_parse_numbers_round_trip(tmp_path):
    p = _numbers(tmp_path, {"e2_2.a": 0.08312, "e2_2.ok": True, "e2_2.s": "PA>AP", "e2_2.n": float("nan")})
    _numbers(tmp_path, {"e2_3.b": 0.5}, exp="E2.3", run_id="r2")
    df = parse_numbers(p).set_index("key")
    assert df.loc["e2_2.a", "value"] == pytest.approx(0.0831) and df.loc["e2_2.ok", "value"] is True
    assert df.loc["e2_2.s", "value"] == "PA>AP" and df.loc["e2_2.n", "value"] is None
    assert df.loc["e2_3.b", "run_id"] == "r2" and df.loc["e2_2.a", "experiment"] == "E2.2"


def test_audit_registry(tmp_path):
    runs = tmp_path / "runs"
    r = start_run({"x": 1}, "p2", "E2.2", 0, runs_dir=runs)
    end_run(r, {"e2_2.a": 0.08312, "e2_2.b": 0.5})
    p = _numbers(tmp_path, {"e2_2.a": 0.08312, "e2_2.b": 0.6, "e2_2.c": 1.0}, run_id=r.run_id)
    res = audit_registry(parse_numbers(p), runs).set_index("key")
    assert res.loc["e2_2.a", "ok"] and res.loc["e2_2.c", "ok"]          # c not recorded in metrics: not contradicted
    assert not res.loc["e2_2.b", "ok"] and "metrics.json" in res.loc["e2_2.b", "problem"]
    q = _numbers(tmp_path, {"e2_2.a": 0.1}, run_id="nope", name="N2.md")
    assert audit_registry(parse_numbers(q), runs)["problem"].iloc[0] == "run not in registry"


def test_compare_numbers_with_tolerance(tmp_path):
    a = parse_numbers(_numbers(tmp_path, {"e2_2.a": 0.1, "e2_8.f1": 0.5, "e2_2.gone": 1.0}, name="a.md"))
    b = parse_numbers(_numbers(tmp_path, {"e2_2.a": 0.1, "e2_8.f1": 0.501, "e2_2.new": 2.0}, name="b.md"))
    res = compare_numbers(a, b, {"e2_8.*": 0.002}).set_index("key")["status"]
    assert res["e2_2.a"] == "same" and res["e2_8.f1"] == "within_tolerance"
    assert res["e2_2.gone"] == "missing_in_rerun" and res["e2_2.new"] == "new_in_rerun"
    assert compare_numbers(a, b).set_index("key").loc["e2_8.f1", "status"] == "different"


def test_audit_manuscript(tmp_path):
    n = parse_numbers(_numbers(tmp_path, {"e2_2.a": 0.08312, "e2_2.ok": True, "e2_3.r": 0.71}))
    tex = tmp_path / "main.tex"
    tex.write_text("FCR was \\nb{e2_2.a}{0.083} (bound met: \\nb{e2_2.ok}{yes}), recall \\nb{e2_3.r}{71\\%}.\n"
                   "Wrong: \\nb{e2_2.a}{0.09}; unknown \\nb{e2_9.x}{1.0}. Untagged 0.42 and 12.5% here.\n"
                   "% 0.99 in a comment is ignored\n")
    checked, unchecked = audit_manuscript([tex], n)
    assert checked["ok"].tolist() == [True, True, True, False, False]
    assert "key not in NUMBERS.md" in checked["problem"].iloc[-1]
    assert set(unchecked["text"]) == {"0.42", "12.5%"}


def test_pipeline_files_are_valid_and_refuse_record():
    for f in ("paper1.yaml", "paper2.yaml"):
        pl = Pipeline.model_validate(yaml.safe_load((ROOT / "configs/reproduce" / f).read_text()))
        assert check_scripts(pl, ROOT) == []
        confirmatory = {"t5a1_e22", "t5a2_e23", "t5a2_e24", "t5a3_e28", "t6a1_e25", "t6a3_e26"}
        assert all(s.test for s in pl.steps if s.id in confirmatory)
    with pytest.raises(ValueError, match="record"):
        Pipeline.model_validate({"paper": "p2", "steps": [{"id": "a", "script": "s.py", "args": ["--record"]}]})


def test_reproduce_runs_steps_and_passes_unlock_only_to_test_steps(tmp_path):
    (tmp_path / "s").mkdir()
    probe = tmp_path / "s" / "probe.py"
    probe.write_text("import os, sys, pathlib\n"
                     "out = sys.argv[sys.argv.index('--config') + 1]\n"
                     "pathlib.Path(out).write_text(os.environ.get('CXR_UNLOCK_TEST', 'locked'))\n")
    pl = {"paper": "p2", "steps": [
        {"id": "a", "script": str(probe), "config": str(tmp_path / "a.txt"), "outputs": [str(tmp_path / "a.txt")]},
        {"id": "b", "script": str(probe), "config": str(tmp_path / "b.txt"), "test": True},
        {"id": "c", "script": "nothing.py", "status": "pending"}]}
    (tmp_path / "a.txt").write_text("")
    (tmp_path / "b.txt").write_text("")
    (tmp_path / "pl.yaml").write_text(yaml.safe_dump(pl))
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "src")}
    cmd = [sys.executable, str(ROOT / "scripts/reproduce.py"), "--paper", "p2", "--pipeline", str(tmp_path / "pl.yaml"),
           "--log-dir", str(tmp_path / "logs")]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a.txt").read_text() == "locked" and (tmp_path / "b.txt").read_text() == ""
    assert "SKIP b (needs --unlock-test)" in r.stdout and "SKIP c (pending" in r.stdout
    r = subprocess.run(cmd + ["--unlock-test"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 2                                   # needs CXR_UNLOCK_TEST=1 set by the user
    r = subprocess.run(cmd + ["--unlock-test"], capture_output=True, text=True, cwd=tmp_path,
                       env={**env, "CXR_UNLOCK_TEST": "1"})
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a.txt").read_text() == "locked" and (tmp_path / "b.txt").read_text() == "1"
    log = sorted((tmp_path / "logs").glob("p2_*.log"))[-1].read_text()
    assert "OK a" in log and "OK b" in log


def test_number_audit_cli(tmp_path):
    runs = tmp_path / "runs"
    r = start_run({}, "p2", "E2.2", 0, runs_dir=runs)
    end_run(r, {"e2_2.a": 0.5})
    _numbers(tmp_path, {"e2_2.a": 0.5}, run_id=r.run_id)
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, str(ROOT / "scripts/number_audit.py"), "registry", "--numbers",
                          str(tmp_path / "NUMBERS.md"), "--runs", str(runs), "--out-dir", str(tmp_path / "a")],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert pd.read_csv(tmp_path / "a/number_audit_registry.csv")["ok"].all()
    assert json.loads((runs / r.run_id / "metrics.json").read_text())["e2_2.a"] == 0.5
