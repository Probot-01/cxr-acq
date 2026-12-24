"""T4.A4 change graph: edge construction, models, constraints, keep rule (invented data only)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from cxr.paper2.graph_build import EdgeSpec, build_edges, build_nodes  # noqa: E402
from cxr.paper2.graph_eval import keep_rule, paired_bootstrap, three_class  # noqa: E402
from cxr.paper2.graph_models import (  # noqa: E402
    CLASSES,
    ChangeGraphModel,
    Standardiser,
    drop_edges,
    n_parameters,
    to_graph_data,
)
from cxr.paper2.graph_train import (  # noqa: E402
    MAX_PARAMS,
    ModelSpec,
    apply_constraints,
    check_constraints,
    graph_decisions,
    predict_proba,
    train,
)
from cxr.shared.contracts import get_contract, validate  # noqa: E402
from tests.synthetic_graph import SPEC, graph_task, pipeline_inputs  # noqa: E402


def _nodes(zones, findings=("pleural_effusion",), pid="fx:p"):
    rows = [{"pair_id": pid, "finding": f, "zone": z} for f in findings for z in zones]
    n = pd.DataFrame(rows)
    n["node_id"] = range(len(n))
    return n


def test_bilateral_and_neighbour_edges_both_directions_no_self_loops():
    n = _nodes(["RLZ", "RCP", "LLZ", "LCP"])
    e = build_edges(n, SPEC, ("bilateral", "neighbour"))
    z = dict(zip(n["node_id"], n["zone"], strict=True))
    got = {(z[s], z[d], t) for s, d, t in e[["src", "dst", "edge_type"]].itertuples(index=False)}
    assert got == {("RLZ", "LLZ", "bilateral"), ("LLZ", "RLZ", "bilateral"), ("RCP", "LCP", "bilateral"),
                   ("LCP", "RCP", "bilateral"), ("RLZ", "RCP", "neighbour"), ("RCP", "RLZ", "neighbour"),
                   ("LLZ", "LCP", "neighbour"), ("LCP", "LLZ", "neighbour")}
    assert (e["src"] != e["dst"]).all()
    validate(e, get_contract("change_graph_edges"))


def test_missing_node_drops_its_edges():
    n = _nodes(["RLZ", "RCP", "LCP"])  # LLZ dropped (failed mask)
    e = build_edges(n, SPEC, ("bilateral", "neighbour"))
    z = dict(zip(n["node_id"], n["zone"], strict=True))
    pairs = {(z[s], z[d]) for s, d in e[["src", "dst"]].itertuples(index=False)}
    assert ("RLZ", "LLZ") not in pairs and ("RCP", "LCP") in pairs and ("RLZ", "RCP") in pairs
    assert not any("LLZ" in p for p in pairs)


def test_finding_relation_edges_same_zone_and_any_zone():
    spec = EdgeSpec(finding_same_zone=[("lung_opacity", "pleural_effusion")],
                    finding_any_zone=[("pulmonary_oedema", "enlarged_cardiac_silhouette")])
    rows = [("lung_opacity", "RLZ"), ("pleural_effusion", "RLZ"), ("pleural_effusion", "LLZ"),
            ("pulmonary_oedema", "RMZ"), ("enlarged_cardiac_silhouette", "CS")]
    n = pd.DataFrame([{"pair_id": "p", "finding": f, "zone": z} for f, z in rows])
    n["node_id"] = range(len(n))
    e = build_edges(n, spec, ("finding",))
    got = {(s, d) for s, d in e[["src", "dst"]].itertuples(index=False)}
    assert got == {(0, 1), (1, 0), (3, 4), (4, 3)}
    assert set(e["edge_type"]) == {"finding"}


def test_edges_stay_within_their_pair():
    n = pd.concat([_nodes(["RLZ", "LLZ"], pid="a"), _nodes(["RLZ", "LLZ"], pid="b")], ignore_index=True)
    e = build_edges(n, SPEC, ("bilateral",))
    assert len(e) == 4 and set(e["pair_id"]) == {"a", "b"}


def test_edge_spec_rejects_unknown_keys(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("bilateral: [[RLZ, LLZ]]\ntemporal_edges: true\n")
    with pytest.raises(ValueError, match="unknown keys"):
        EdgeSpec.from_yaml(p)


def test_build_nodes_labels_masks_and_contract(tmp_path):
    p = pipeline_inputs(tmp_path, n_subjects=24)
    c13 = pd.read_parquet(p["c13"])
    nodes, counts = build_nodes(c13, pd.read_parquet(p["pairs"]), pd.read_parquet(p["scores"]),
                                labels_n1=pd.read_parquet(p["labels"]), zones=pd.read_parquet(p["zones"]),
                                relations=pd.read_csv(p["relations"]), stable=pd.read_parquet(p["stable"]))
    validate(nodes, get_contract("change_graph_nodes"))
    assert counts["dropped_mask"] > 0 and counts["nodes"] == len(nodes)
    assert set(nodes["label_source"].dropna()) <= {"imagenome", "c2_stable"}
    assert (nodes.loc[nodes["label_source"] == "c2_stable", "label"] == "stable").all()
    # prior state: missing C06 row is UNM, never NEG
    assert set(nodes.loc[nodes["zone"] != "RLZ", "prior_state"]) == {"UNM"}
    assert (nodes.groupby("pair_id")["node_id"].apply(lambda s: list(s) == list(range(len(s))))).all()


def _acc(model, g, no_edges=False):
    pred = predict_proba(model, g, no_edges).argmax(1)
    m = g.y >= 0
    return float((pred[m] == g.y[m]).mean())


@pytest.fixture(scope="module")
def neighbour_task():
    fit_n, fit_e = graph_task(500, 0, "neighbour", "f")
    val_n, val_e = graph_task(200, 1, "neighbour", "v")
    std = Standardiser.fit(fit_n)
    return to_graph_data(fit_n, fit_e, std), to_graph_data(val_n, val_e, std)


def test_gnn_and_gat_beat_independent_when_label_depends_on_neighbour(neighbour_task):
    fit, val = neighbour_task
    acc = {}
    for kind in ("independent", "gnn", "gat"):
        spec = ModelSpec(name=kind, kind=kind, lr=1e-2, max_epochs=60, patience=10, batch_pairs=64, dropout=0.0)
        acc[kind] = _acc(train(spec, 32, fit, val, seed=0).model, val)
    assert acc["gnn"] > acc["independent"] + 0.15, acc
    assert acc["gat"] > acc["independent"] + 0.15, acc


def test_independent_matches_neighbour_mean_without_neighbour_signal():
    fit_n, fit_e = graph_task(500, 2, "own", "f")
    val_n, val_e = graph_task(200, 3, "own", "v")
    std = Standardiser.fit(fit_n)
    fit, val = to_graph_data(fit_n, fit_e, std), to_graph_data(val_n, val_e, std)
    acc = {}
    for kind in ("independent", "neighbour_mean"):
        spec = ModelSpec(name=kind, kind=kind, lr=1e-2, max_epochs=40, patience=8, batch_pairs=64, dropout=0.0)
        acc[kind] = _acc(train(spec, 32, fit, val, seed=0).model, val)
    assert abs(acc["independent"] - acc["neighbour_mean"]) <= 0.03, acc
    assert acc["independent"] > 0.9, acc


def test_control_has_same_parameters_and_ignores_edges(neighbour_task):
    fit, val = neighbour_task
    spec = ModelSpec(name="control", kind="gnn", no_edges=True, lr=1e-2, max_epochs=5, batch_pairs=64)
    res = train(spec, 32, fit, val, seed=0)
    assert n_parameters(res.model) == n_parameters(ChangeGraphModel("gnn", fit.n_features, 32))
    p1 = predict_proba(res.model, val, no_edges=True)
    p2 = predict_proba(res.model, drop_edges(val))
    assert np.allclose(p1, p2)


@pytest.mark.parametrize("kind", ["independent", "neighbour_mean", "gnn", "gat"])
def test_models_are_small(kind):
    assert n_parameters(ChangeGraphModel(kind, 15, 64)) <= MAX_PARAMS


def test_training_is_seeded(neighbour_task):
    fit, val = neighbour_task
    spec = ModelSpec(name="c", kind="gnn", lr=1e-2, max_epochs=3, batch_pairs=64)
    a = predict_proba(train(spec, 16, fit, val, seed=1).model, val)
    b = predict_proba(train(spec, 16, fit, val, seed=1).model, val)
    assert np.allclose(a, b)


def test_constraints_keep_indeterminate_and_block_unsupported_new():
    nodes = pd.DataFrame({
        "pair_id": ["p"] * 4, "finding": ["pleural_effusion"] * 4, "zone": ["RLZ", "RCP", "LLZ", "LCP"],
        "prior_state": ["NEG", "UNM", "POS", "UNM"], "current_state": ["UNM", "NEG", "UNM", "UNM"],
        "s0": [0.1, 0.1, 0.9, 0.1], "s1": [0.5, 0.05, 0.9, 0.1],
        "decision": ["stable", "stable", "indeterminate", "stable"]})
    worse, improved = CLASSES.index("worse"), CLASSES.index("improved")
    dec = apply_constraints(nodes, np.array([worse, improved, worse, worse]), absent_threshold={})
    assert list(dec) == ["new", "resolved", "indeterminate", "worse"]  # UNM prior without threshold: not absent
    check_constraints(nodes, dec, {})
    with pytest.raises(AssertionError, match="new"):
        check_constraints(nodes, np.array(["new", "stable", "indeterminate", "new"], dtype=object), {})
    with pytest.raises(AssertionError, match="indeterminate"):
        check_constraints(nodes, np.array(["worse", "stable", "worse", "stable"], dtype=object), {})
    # with an absent threshold, a low UNM prior score is known absent
    dec2 = apply_constraints(nodes, np.array([worse] * 4), absent_threshold={"pleural_effusion": 0.2})
    assert dec2[3] == "new"


def test_graph_decisions_keep_c13_columns_and_untouched_rows():
    c13 = pd.DataFrame({"pair_id": ["p", "p"], "finding": ["pleural_effusion"] * 2, "zone": ["RLZ", "LCP"],
                        "delta_s": [0.1, 0.2], "q_lo": [-1.0, -1.0], "q_hi": [1.0, 1.0], "Q_k": [0.1, 0.1],
                        "p_plus": [0.5, 0.5], "p_minus": [0.5, 0.5], "decision": ["stable", "indeterminate"],
                        "reason": [None, "mask_failure"], "stratum": ["PA>PA"] * 2, "run_id": ["r"] * 2})
    nodes = c13.iloc[[0]]
    out = graph_decisions(c13, nodes, np.array(["worse"]), "graph-run")
    validate(out, get_contract("p2_decisions"))
    assert list(out["decision"]) == ["worse", "indeterminate"] and set(out["run_id"]) == {"graph-run"}


def test_three_class_and_paired_bootstrap_and_keep_rule():
    rng = np.random.default_rng(0)
    n = 300
    label = rng.choice(np.array(CLASSES), n)
    good = label.copy()
    bad = np.where(rng.random(n) < 0.4, rng.choice(np.array(CLASSES), n), label)
    st = pd.DataFrame({"decision": ["stable"] * 200, "stratum": ["PA>PA"] * 200})
    st_bad = st.assign(decision=np.where(rng.random(200) < 0.2, "worse", "stable"))
    models = {"A": {"stable": st_bad, "call": bad}, "B": {"stable": st_bad, "call": bad},
              "C": {"stable": st, "call": good}, "control": {"stable": st_bad, "call": bad},
              "D": {"stable": st_bad, "call": bad}}
    m = three_class(label, good)
    assert m["macro_f1"] == pytest.approx(1.0) and m["worse_as_improved"] == 0
    subj_s = np.array([f"s{i % 100}" for i in range(200)])
    subj_l = np.array([f"s{i % 100}" for i in range(n)])
    comps = [(c, b) for c in ("C", "D") for b in ("A", "B", "control")]
    comp = paired_bootstrap(models, comps, subj_s, subj_l, label, "all", 200, 0)
    keep, kept, table = keep_rule(comp, ["C", "D"])
    assert keep and kept == "C"
    assert not table.set_index("candidate").loc["D", "passes"]
    # if C loses worse recall by more than the tolerance, it is not kept
    worse_lost = np.where(label == "worse", "stable", good)
    models["C"]["call"] = worse_lost
    comp2 = paired_bootstrap(models, comps, subj_s, subj_l, label, "all", 100, 0)
    assert not keep_rule(comp2, ["C", "D"])[0]
