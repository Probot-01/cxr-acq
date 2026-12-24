import pandas as pd
import pytest

from cxr.shared.contracts import SchemaError, all_contracts, get_contract, validate
from cxr.shared.io import read_table

EXPECTED = {f"C{i:02d}" for i in range(1, 15)} | {"C16"}  # C15 is prereg.yaml (YAML, no schema)


def test_all_contracts_present():
    assert {c.cid for c in all_contracts().values()} == EXPECTED


@pytest.mark.parametrize("name", [n for n in all_contracts() if n != "run_registry"])
def test_every_fixture_is_valid(name, fixtures_dir, current_hash):
    c = get_contract(name)
    df = read_table(name, fixtures_dir / f"{c.cid}_{name}.parquet", current_split_hash=current_hash)
    assert 0 < len(df) <= 50


def test_missing_column_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C01_images.parquet").drop(columns=["view"])
    with pytest.raises(SchemaError, match="missing columns"):
        validate(df, get_contract("images"))


def test_disallowed_value_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C06_labels_n1.parquet")
    df.loc[0, "state"] = "NEGATIVE"
    with pytest.raises(SchemaError, match="not allowed"):
        validate(df, get_contract("labels_n1"))


def test_null_in_required_column_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C05_split.parquet")
    df.loc[0, "split"] = None
    with pytest.raises(SchemaError, match="null"):
        validate(df, get_contract("split"))


def test_duplicate_primary_key_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C05_split.parquet")
    df = pd.concat([df, df.iloc[[0]]])
    with pytest.raises(SchemaError, match="duplicate"):
        validate(df, get_contract("split"))


def test_pair_with_same_study_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C03_pairs.parquet")
    df.loc[0, "current_study"] = df.loc[0, "prior_study"]
    with pytest.raises(SchemaError, match="retakes"):
        validate(df, get_contract("pairs"))


def test_unm_citing_sentences_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C06_labels_n1.parquet")
    df.loc[0, "state"] = "UNM"
    df.at[0, "sentence_ids"] = [3]
    with pytest.raises(SchemaError, match="UNM"):
        validate(df, get_contract("labels_n1"))


def test_indeterminate_needs_reason(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C13_p2_decisions.parquet")
    i = df.index[df["decision"] == "indeterminate"][0]
    df.loc[i, "reason"] = None
    with pytest.raises(SchemaError, match="reason"):
        validate(df, get_contract("p2_decisions"))


def test_graph_edge_self_loop_rejected(fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C16_change_graph_edges.parquet")
    df.loc[0, "dst"] = df.loc[0, "src"]
    with pytest.raises(SchemaError, match="self-loop"):
        validate(df, get_contract("change_graph_edges"))
