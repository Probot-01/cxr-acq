"""T4.A3 B2.4 probe: feature store, pair features, thresholds, C13 rows (invented data only)."""

import numpy as np
import pandas as pd
import pytest

from cxr.paper2.settings import Inputs, load_inputs
from cxr.paper2.temporal_probe import (
    CLASSES,
    FeatureStore,
    ProbeHead,
    calls,
    choose_thresholds,
    decisions,
    pair_features,
    relation_targets,
)
from cxr.shared.contracts import get_contract, validate
from cxr.shared.io import TestLockError
from tests.synthetic_t4 import write_contract_tables
from tests.synthetic_t4a3 import write_features, write_relations


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("b24")
    paths = write_contract_tables(root / "in", {"fit": 300, "val": 150, "test": 20}, change_share=0.3)
    paths = {k: str(v) for k, v in paths.items()}
    feats = write_features(root / "feat", paths)
    rel = write_relations(root, paths)
    inp = Inputs(split=paths["split"], pairs=paths["pairs"], scores=paths["scores"], acq=paths["acq"],
                 stable_pairs=paths["stable_pairs"], zones=paths["zones"], labels=paths["labels_n1"])
    table, _, _ = load_inputs(inp)
    return root, paths, feats, rel, table, inp


def test_feature_store_reads_rows_and_flags_missing(data, tmp_path):
    root, paths, feats, _, table, _ = data
    store = FeatureStore(pd.read_parquet(feats["index"]), feats["shard_dir"])
    X, found = store.get(table["prior_dicom"].head(5), table["zone"].head(5))
    assert X.shape == (5, 12) and X.dtype == np.float32 and found.all()
    X, found = store.get(["nope"], ["RLZ"])
    assert not found[0] and (X == 0).all()
    f2 = write_features(tmp_path / "f2", paths, drop=3)
    s2 = FeatureStore(pd.read_parquet(f2["index"]), f2["shard_dir"])
    _, ok = pair_features(s2, table)
    assert 0 < (~ok).sum() < len(table)


def test_feature_store_needs_header_fields(data, tmp_path):
    _, paths, _, _, _, _ = data
    f = write_features(tmp_path / "f", paths)
    (tmp_path / "f/shards/header.json").write_text('{"encoder_id": "x"}')
    with pytest.raises(ValueError, match="checkpoint_hash"):
        FeatureStore(pd.read_parquet(f["index"]), f["shard_dir"])


def test_image_level_features_give_same_vector_to_every_zone(data, tmp_path):
    _, paths, _, _, table, _ = data
    f = write_features(tmp_path / "img", paths, image_level=True)
    store = FeatureStore(pd.read_parquet(f["index"]), f["shard_dir"])
    d = table["prior_dicom"].iloc[0]
    X, ok = store.get([d, d], ["RLZ", "LLZ"])
    assert ok.all() and np.allclose(X[0], X[1])


def test_pair_features_are_prior_current_difference(data):
    _, _, feats, _, table, _ = data
    store = FeatureStore(pd.read_parquet(feats["index"]), feats["shard_dir"])
    X, ok = pair_features(store, table.head(4))
    d = store.dim
    assert X.shape[1] == 3 * d and np.allclose(X[:, 2 * d:], X[:, d:2 * d] - X[:, :d])


def test_relation_targets_conflicts_unlabelled(data):
    _, _, _, rel, table, _ = data
    r = pd.read_csv(rel)
    y = relation_targets(table, r)
    assert set(y.dropna()) <= set(CLASSES) and y.notna().all()
    first = table.iloc[0]
    clash = pd.DataFrame([{"prior_study": first["prior_study"], "current_study": first["current_study"],
                           "finding": first["finding"], "zone": first["zone"], "relation": x}
                          for x in ("worsened", "improved")])
    y2 = relation_targets(table, clash)
    assert y2.isna().all()


def test_head_learns_change_and_thresholds(data):
    _, _, feats, rel, table, _ = data
    store = FeatureStore(pd.read_parquet(feats["index"]), feats["shard_dir"])
    fit, val = (table[table["split"] == s].reset_index(drop=True) for s in ("fit", "val"))
    r = pd.read_csv(rel)
    Xf, _ = pair_features(store, fit)
    head = ProbeHead(C=1.0).fit(Xf, fit, relation_targets(fit, r))
    Xv, okv = pair_features(store, val)
    P = head.predict_proba(Xv, val)
    yv = relation_targets(val, r)
    th = choose_thresholds(P, val["finding"], yv, val["stable"].to_numpy(), [0.4, 0.6, 0.8])
    assert set(th["finding"]) == {"pleural_effusion", "consolidation"} and (th["val_macro_f1"] > 0.7).all()
    th2 = choose_thresholds(P, val["finding"], yv, val["stable"].to_numpy(), [0.4, 0.6, 0.8], "stable_fcr", 0.05)
    assert (th2["val_stable_fcr"] <= 0.05).all()
    c13 = decisions(val, P, okv, th, {}, "fx-run")
    validate(c13, get_contract("p2_decisions"))
    assert c13["q_lo"].isna().all() and c13["decision"].isin(["worse", "improved"]).any()


def test_calls_and_decisions_rules():
    P = np.array([[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.45, 0.1, 0.45]])
    c = calls(P, np.full(4, 0.5), np.full(4, 0.5))
    assert list(c) == ["worse", "improved", "stable", "stable"]
    t = pd.DataFrame({"pair_id": list("abcd"), "finding": ["pleural_effusion"] * 4, "zone": ["RLZ"] * 4,
                      "delta_s": [0.3, -0.3, 0.0, 0.0], "prior_state": ["NEG", "UNM", "UNM", "UNM"],
                      "current_state": ["UNM", "NEG", "UNM", "UNM"], "s0": [0.1] * 4, "s1": [0.1] * 4,
                      "mask_ok": [True, True, False, True], "v0": ["PA"] * 4, "v1": ["AP"] * 4})
    th = pd.DataFrame({"finding": ["pleural_effusion"], "t_worse": [0.5], "t_improved": [0.5]})
    d = decisions(t, P, np.array([True, True, True, False]), th, {}, "r")
    assert list(d["decision"]) == ["new", "resolved", "indeterminate", "indeterminate"]
    assert d.loc[2, "reason"] == "mask_failure" and d.loc[3, "reason"] == "missing_features"
    assert set(d["stratum"]) == {"PA>AP"}


def test_load_inputs_with_test_needs_unlock(data):
    *_, inp = data
    with pytest.raises(TestLockError):
        load_inputs(inp, include_test=True)
