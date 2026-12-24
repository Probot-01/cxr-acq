"""T4.A4, T5.A3 and T6.A4 scripts end to end on invented contract tables (tests/synthetic_graph.py)."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")

from cxr.shared.io import read_table  # noqa: E402
from tests.synthetic_graph import pipeline_inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FAST = {"hidden_grid": [16], "max_epochs": 8, "patience": 3, "batch_pairs": 32, "lr": 0.01}


def _run(script, cfg, cwd, *args, unlock=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
           "CXR_UNLOCK_LOG": str(Path(cwd) / "unlock.log")}
    env.pop("CXR_UNLOCK_TEST", None)
    if unlock:
        env["CXR_UNLOCK_TEST"] = "1"
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *args], cwd=cwd,
                          capture_output=True, text=True, env=env)


def graph_config(tmp_path, p):
    models = []
    for name in ("A", "B", "C", "D", "control"):
        m = yaml.safe_load((ROOT / f"configs/paper2/graph_models/{name}.yaml").read_text())
        m.update(FAST)
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(m))
        models.append(str(tmp_path / f"{name}.yaml"))
    cfg = yaml.safe_load((ROOT / "configs/paper2/t4a4_graph.yaml").read_text())
    cfg["inputs"].update(split=p["split"], pairs=p["pairs"], scores=p["scores"], labels=p["labels"], zones=p["zones"],
                         stable_pairs=p["stable"], relations=p["relations"],
                         decisions={"fit": p["c13"], "val": p["c13"]})
    cfg.update(decision_config=str(ROOT / "configs/paper2/t4a2_decision.yaml"),
               graph=str(ROOT / "configs/paper2/graph.yaml"),
               models=models, seeds=[0, 1], bootstrap_n=60, graph_out="out/graph", models_out="models/graph",
               decisions_out="out/graph_dec")
    (tmp_path / "t4a4.yaml").write_text(yaml.safe_dump(cfg))
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("graph")
    p = pipeline_inputs(tmp / "in", n_subjects=160)
    graph_config(tmp, p)
    r = _run("t4a4_graph.py", tmp / "t4a4.yaml", tmp)
    assert r.returncode == 0, r.stderr[-3000:]
    return tmp, p


def test_t4a4_writes_c16_checkpoints_tables_and_never_reads_test(trained):
    tmp, p = trained
    h = p["hash"]
    for sp in ("fit", "val"):
        n = read_table("change_graph_nodes", tmp / f"out/graph/{sp}/nodes.parquet", current_split_hash=h)
        e = read_table("change_graph_edges", tmp / f"out/graph/{sp}/edges.parquet", current_split_hash=h)
        assert len(n) and len(e) and (e["src"] != e["dst"]).all()
    split = read_table("split", p["split"])
    test_subj = set(split.loc[split["split"] == "test", "subject_id"])
    for sp in ("fit", "val"):
        n = pd.read_parquet(tmp / f"out/graph/{sp}/nodes.parquet")
        assert not set(n["subject_id"]) & test_subj
    for m in ("A", "B", "C", "D", "control"):
        for s in (0, 1):
            assert (tmp / f"models/graph/{m}/s{s}.pt").exists()
        gd = read_table("p2_decisions", tmp / f"out/graph_dec/{m}_mean.parquet", current_split_hash=h)
        c13 = pd.read_parquet(p["c13"])
        ind = gd.merge(c13[["pair_id", "finding", "zone", "decision"]], on=["pair_id", "finding", "zone"],
                       suffixes=("", "_rule"))
        assert (ind.loc[ind["decision_rule"] == "indeterminate", "decision"] == "indeterminate").all()
    t = pd.read_csv(tmp / "reports/tables/t4a4_graph_val.csv")
    assert set(t["model"]) == {"rule", "A", "B", "C", "D", "control"}
    assert t["macro_f1"].between(0, 1).all()
    comp = pd.read_csv(tmp / "reports/tables/t4a4_graph_val_comparisons.csv")
    assert {("C", "A"), ("D", "control")} <= set(zip(comp["a"], comp["b"], strict=True))
    assert (tmp / "reports/tables/t4a4_graph_val.tex").exists()
    pre = yaml.safe_load((tmp / "reports/tables/t4a4_prereg_graph.yaml").read_text())
    assert pre["paper2"]["e2_8"]["models"] == ["A", "B", "C", "D", "control"]
    assert not (tmp / "unlock.log").exists()
    reg = (tmp / "runs/registry.csv").read_text()
    assert "T4.A4" in reg and ",failed," not in reg


def test_t4a4_refuses_test_decisions(tmp_path):
    p = pipeline_inputs(tmp_path / "in", n_subjects=24)
    cfg = graph_config(tmp_path, p)
    cfg["inputs"]["decisions"]["test"] = p["c13"]
    (tmp_path / "t4a4.yaml").write_text(yaml.safe_dump(cfg))
    r = _run("t4a4_graph.py", tmp_path / "t4a4.yaml", tmp_path)
    assert r.returncode != 0 and "fit and val only" in r.stderr


def e28_setup(tmp, p, *, test_labels=True):
    """prereg.yaml with an e2_8 block pointing at the T4.A4 checkpoints, expert labels on test pairs."""
    import hashlib

    from tests.p2_eval_synth import prereg_dict

    pre = prereg_dict("nogit", p["hash"])
    pre["paper2"]["e2_8"] = {
        "models": ["A", "B", "C", "D", "control"], "candidates": ["C", "D"], "base": "A", "rule_model": "B",
        "control": "control", "seeds": [0, 1], "seed_aggregation": "mean_prob",
        "benchmarks": ["ms_cxr_t", "imagenome_gold"], "keep_rule_labels": "pooled", "recall_tolerance": 0.03,
        "beat_b": "ci", "gain_metrics": ["fpr", "macro_f1"], "bootstrap_n": 100, "ci_level": 0.95,
        "graph_config_sha256": hashlib.sha256((ROOT / "configs/paper2/graph.yaml").read_bytes()).hexdigest(),
        "checkpoints_dir": str(tmp / "models/graph"), "edge_types": ["bilateral", "neighbour", "finding"],
        "temporal": True}
    (tmp / "prereg.yaml").write_text(yaml.safe_dump(pre))
    pairs = pd.read_parquet(p["pairs"])
    split = pd.read_parquet(p["split"]).set_index("subject_id")["split"]
    tp = pairs[pairs["subject_id"].map(split).eq("test")]
    rows = [{"benchmark": "ms_cxr_t" if i % 2 else "imagenome_gold", "pair_id": pid, "finding": f,
             "label": ["improved", "stable", "worse"][(i + j) % 3], "zone": None}
            for i, pid in enumerate(tp["pair_id"]) for j, f in enumerate(["pleural_effusion", "lung_opacity"])]
    pd.DataFrame(rows if test_labels else rows[:0]).to_parquet(tmp / "gold.parquet", index=False)
    cfg = yaml.safe_load((ROOT / "configs/paper2/t5a3_e28.yaml").read_text())
    cfg.update(prereg=str(tmp / "prereg.yaml"), split=p["split"], split_hash=p["split_hash_file"], pairs=p["pairs"],
               scores=p["scores"], labels_n1=p["labels"], zones=p["zones"], stable_pairs=p["stable"],
               expert_labels=str(tmp / "gold.parquet"), relations=p["relations"],
               decisions={"method": "ours", "alpha": 0.1, "path": p["c13"]},
               graph=str(ROOT / "configs/paper2/graph.yaml"),
               decision_config=str(ROOT / "configs/paper2/t4a2_decision.yaml"))
    (tmp / "e28.yaml").write_text(yaml.safe_dump(cfg))
    return cfg


def test_t5a3_rehearsal_then_confirmatory_keep_rule(trained):
    tmp, p = trained
    e28_setup(tmp, p)
    r = _run("t5a3_e28.py", tmp / "e28.yaml", tmp, "--split", "val")
    assert r.returncode == 0, r.stderr[-3000:]
    assert (tmp / "reports/tables/e2_8_rehearsal_val.tex").exists()
    assert not (tmp / "NUMBERS.md").exists()
    r = _run("t5a3_e28.py", tmp / "e28.yaml", tmp, unlock=False)
    assert r.returncode != 0 and "TestLockError" in r.stderr
    r = _run("t5a3_e28.py", tmp / "e28.yaml", tmp, unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    t = pd.read_csv(tmp / "reports/tables/e2_8.csv")
    assert {"rule", "A", "B", "C", "D", "control"} == set(t["model"])
    assert {"ms_cxr_t", "imagenome_gold", "pooled"} == set(t["labels"])
    rec = __import__("json").loads((tmp / "reports/tables/e2_8_keep.json").read_text())
    assert rec["mode"] == "confirmatory" and isinstance(rec["keep"], bool)
    assert "E2.8 change-graph keep rule" in (tmp / "reports/phase_reviews/P5.md").read_text()
    assert "<!-- BEGIN E2.8 -->" in (tmp / "NUMBERS.md").read_text()
    r = _run("t5a3_e28.py", tmp / "e28.yaml", tmp, unlock=True)
    assert r.returncode != 0 and "already has a confirmatory run" in r.stderr


def test_t5a3_refuses_changed_graph_config(trained, tmp_path):
    tmp, p = trained
    cfg = e28_setup(tmp_path, p)
    other = tmp_path / "graph.yaml"
    other.write_text((ROOT / "configs/paper2/graph.yaml").read_text() + "\n# edited\n")
    cfg["graph"] = str(other)
    (tmp_path / "e28.yaml").write_text(yaml.safe_dump(cfg))
    r = _run("t5a3_e28.py", tmp_path / "e28.yaml", tmp_path, "--split", "val")
    assert r.returncode != 0 and "pre-registered graph config" in r.stderr


def t6a4_setup(tmp, p, keep_record):
    cfg = yaml.safe_load((ROOT / "configs/paper2/t6a4_graph_ablation.yaml").read_text())
    (tmp / "keep.json").write_text(__import__("json").dumps(keep_record))
    abls = []
    for d in ("bilateral", "temporal"):
        abls.append(str(ROOT / f"configs/paper2/e2_8_ablation/no_{d}.yaml"))
    cfg.update(prereg=str(tmp / "prereg.yaml"), e28_config=str(tmp / "e28.yaml"), keep_record=str(tmp / "keep.json"),
               acq=None, ablations=abls, models_out=str(tmp / "models/abl"), n_review=10,
               mismatch={"rotation_quantile": 0.75, "inspiration_quantile": 0.75, "min_rows": 5})
    cfg["train_inputs"].update(split=p["split"], pairs=p["pairs"], scores=p["scores"], labels=p["labels"],
                               zones=p["zones"], stable_pairs=p["stable"], relations=p["relations"],
                               decisions={"fit": p["c13"], "val": p["c13"]})
    (tmp / "t6a4.yaml").write_text(yaml.safe_dump(cfg))


def test_t6a4_ablation_rehearsal_retrains_without_each_relation(trained, tmp_path):
    tmp, p = trained
    e28_setup(tmp_path, p)
    pre = yaml.safe_load((tmp_path / "prereg.yaml").read_text())
    pre["paper2"]["e2_8"]["checkpoints_dir"] = str(tmp / "models/graph")
    (tmp_path / "prereg.yaml").write_text(yaml.safe_dump(pre))
    t6a4_setup(tmp_path, p, {"mode": "rehearsal", "keep": True, "kept_model": "C", "run_id": "fx-e28"})
    r = _run("t6a4_graph_ablation.py", tmp_path / "t6a4.yaml", tmp_path, "--split", "val", "--record")
    assert r.returncode == 0, r.stderr[-3000:]
    ab = pd.read_csv(tmp_path / "reports/tables/e2_8_ablation_rehearsal_val.csv")
    assert set(ab["ablation"]) == {"no_bilateral", "no_temporal"} and {"fpr", "macro_f1"} <= set(ab["metric"])
    for name in ("no_bilateral", "no_temporal"):
        assert (tmp_path / f"models/abl/{name}/s0.pt").exists()
    import torch
    ck = torch.load(tmp_path / "models/abl/no_bilateral/s0.pt", weights_only=False)
    assert "bilateral" not in ck["edge_types"] and ck["temporal"]
    ck = torch.load(tmp_path / "models/abl/no_temporal/s0.pt", weights_only=False)
    assert not ck["temporal"]
    sg = pd.read_csv(tmp_path / "reports/tables/e2_8_subgroups_rehearsal_val.csv")
    assert {"transition PA>PA", "posture mismatch"} <= set(sg["subgroup"])
    rv = pd.read_csv(tmp_path / "reports/tables/e2_8_review_disagreements_rehearsal_val.csv")
    assert len(rv) <= 10 and (rv["decision_A"] != rv["decision_graph"]).all()
    assert not (tmp_path / "DECISIONS.md").exists()  # --record only on the confirmatory run


def test_t6a4_after_drop_does_review_only(trained, tmp_path):
    tmp, p = trained
    e28_setup(tmp_path, p)
    pre = yaml.safe_load((tmp_path / "prereg.yaml").read_text())
    pre["paper2"]["e2_8"]["checkpoints_dir"] = str(tmp / "models/graph")
    (tmp_path / "prereg.yaml").write_text(yaml.safe_dump(pre))
    t6a4_setup(tmp_path, p, {"mode": "confirmatory", "keep": False, "kept_model": None, "run_id": "fx-e28"})
    r = _run("t6a4_graph_ablation.py", tmp_path / "t6a4.yaml", tmp_path, "--record", unlock=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert not (tmp_path / "reports/tables/e2_8_ablation.csv").exists()
    assert (tmp_path / "reports/tables/e2_8_review_disagreements.csv").exists()
    assert "Change graph: DROP" in (tmp_path / "DECISIONS.md").read_text()
