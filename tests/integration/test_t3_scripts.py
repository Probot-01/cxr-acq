"""Runs the T3.A1, T3.A2 and T3.A3 scripts end to end: on the contract fixtures (C03-C11) and on a
larger invented data set with a planted acquisition effect."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from cxr.shared.io import split_hash, write_table
from tests.synthetic_p2 import build

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures"


def run(script: str, cfg: dict, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    (cwd / f"{script}.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--config", f"{script}.yaml", *args],
                       cwd=cwd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r


def configs(paths: dict, extra: dict) -> tuple[dict, dict, dict]:
    base = yaml.safe_load((ROOT / "configs/paper2/feasibility.yaml").read_text())
    base.update({k: paths[k] for k in ("images", "pairs", "retakes", "split", "stable_pairs", "zones")},
                benchmark_pairs=extra.get("bench"), n2_precision=0.85)
    meas = yaml.safe_load((ROOT / "configs/paper2/measure.yaml").read_text())
    meas.update({k: paths[k] for k in ("images", "pairs", "retakes", "split", "stable_pairs", "scores")},
                scorer_version="s4-fixture", taix=extra.get("taix"))
    meas["settings"].update(n_boot=100, n_perm=49, min_n=20)
    graph = yaml.safe_load((ROOT / "configs/paper2/graph_counts.yaml").read_text())
    graph.update({k: paths[k] for k in ("pairs", "split", "stable_pairs", "zones")}, relations=extra["relations"])
    return base, meas, graph


def test_t3_on_contract_fixtures(tmp_path):
    paths = {n: str(FIX / f) for n, f in {
        "images": "C01_images.parquet", "pairs": "C03_pairs.parquet", "retakes": "C04_retakes.parquet",
        "split": "C05_split.parquet", "stable_pairs": "C11_stable_pairs.parquet", "zones": "C07_zones.parquet",
        "scores": "C09_scores.parquet"}.items()}
    rel = pd.DataFrame({"prior_study": ["fx:s000", "fx:s010", "fx:s080"],
                        "current_study": ["fx:s001", "fx:s011", "fx:s081"],
                        "finding": ["pleural_effusion"] * 3, "zone": ["RCP", None, "RCP"],
                        "relation": ["worsened", "improved", "worsened"]})
    rel.to_csv(tmp_path / "rel.csv", index=False)
    a1, a2, a3 = configs(paths, {"relations": "rel.csv"})
    out = run("t3a1_feasibility", a1, tmp_path).stdout
    counts = pd.read_csv(tmp_path / "reports/tables/e2_0_counts.csv")
    c2 = counts[(counts.source == "C2") & (counts.posture == "all")].set_index("transition")["n_pairs"]
    # fixture C11 has 6 C2 pairs, all of fit patients p00-p02, alternating PA>AP / AP>PA
    assert c2["ALL"] == 6 and c2["PA>AP"] == 3 and c2["AP>PA"] == 3 and c2["PA>PA"] == 0
    assert "STOP-reframe" in out and (tmp_path / "reports/tables/e2_0_decision.md").exists()
    assert "D-P3-E2.0" not in (ROOT / "DECISIONS.md").read_text()  # nothing recorded without --record
    out = run("t3a2_measure", a2, tmp_path).stdout
    assert "insufficient_data" in out
    assert (tmp_path / "reports/tables/e2_1_measurement.csv").exists()
    out = run("t3a3_graph_counts", a3, tmp_path).stdout
    g = pd.read_csv(tmp_path / "reports/tables/graph_counts.csv")
    tot = g[(g.table == "relations") & (g.finding == "ALL") & (g.transition == "ALL")]
    # fx:p08 is a test patient and fx:s010 has no zone: only one worsened label in fit
    assert tot["n_labels"].sum() == 1 and "reduce_to_model_B_or_drop" in out
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "E2.0" in reg and "E2.1" in reg and "G0" in reg


def test_t3_on_synthetic_with_planted_effect(tmp_path):
    t = build(200, shift=2.5)
    h = split_hash(t["split"])
    paths = {}
    for name in ("split", "images", "pairs", "retakes", "stable_pairs", "zones", "scores"):
        paths[name] = str(write_table(name, t[name], tmp_path / f"{name}.parquet", split_hash=h))
    t["benchmark_pairs"].to_csv(tmp_path / "bench.csv", index=False)
    t["relations"].to_csv(tmp_path / "rel.csv", index=False)
    taix = pd.DataFrame([{"subject_id": f"taix:{s}", "study_order": k, "finding": "pleural_effusion",
                          "probe_score": (s + k) % 4, "scorer_logit": float((s + k) % 4), "grade": (s + k) % 4}
                         for s in range(10) for k in range(3)])
    taix.to_csv(tmp_path / "taix.csv", index=False)
    a1, a2, a3 = configs(paths, {"relations": "rel.csv", "bench": "bench.csv", "taix": "taix.csv"})
    a2["fig_dir"] = "figs"
    decisions = tmp_path / "DECISIONS.md"
    run("t3a1_feasibility", a1, tmp_path)
    counts = pd.read_csv(tmp_path / "reports/tables/e2_0_counts.csv")
    assert counts[(counts.source == "MS-CXR-T") & (counts.transition == "PA>AP") & (counts.posture == "all")
                  ]["n_pairs"].item() == 5
    out = run("t3a2_measure", a2, tmp_path).stdout
    assert "conditioning_justified" in out
    comp = pd.read_csv(tmp_path / "reports/tables/e2_1_comparisons.csv")
    assert {"shift", "width_ratio", "p_perm", "p_holm", "justifies"} <= set(comp.columns)
    assert (comp.loc[comp.population == "C2", "p_holm"] < 0.05).all()
    taix_out = pd.read_csv(tmp_path / "reports/tables/e2_0b_taix.csv")
    assert not taix_out["excluded"].any()
    if importlib.util.find_spec("matplotlib"):  # in environment.yml, not in the CI install
        assert len(list((tmp_path / "figs").glob("*.png"))) == 4  # C2 x 2 findings, C1 x 2 findings
    run("t3a3_graph_counts", a3, tmp_path)
    assert (tmp_path / "reports/tables/graph_g0.md").read_text().startswith("Graph gate G0")
    assert not decisions.exists()


def test_t3a1_record_appends_decision(tmp_path):
    t = build(40)
    h = split_hash(t["split"])
    paths = {n: str(write_table(n, t[n], tmp_path / f"{n}.parquet", split_hash=h))
             for n in ("split", "images", "pairs", "retakes", "stable_pairs", "zones", "scores")}
    a1, _, _ = configs(paths, {"relations": None})
    (tmp_path / "DECISIONS.md").write_text("# Decisions\n")
    run("t3a1_feasibility", a1, tmp_path, "--record")
    text = (tmp_path / "DECISIONS.md").read_text()
    assert "## D-P3-E2.0" in text and "STOP-reframe" in text
