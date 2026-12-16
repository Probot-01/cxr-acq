import pandas as pd
import pytest

from cxr.shared.contracts import SchemaError
from cxr.shared.io import TestLockError, read_metadata, read_table, split_hash, subjects_in, write_table


def test_split_hash_ignores_row_order(split_df):
    assert split_hash(split_df) == split_hash(split_df.sample(frac=1, random_state=1))


def test_split_hash_changes_when_a_patient_moves(split_df):
    moved = split_df.copy()
    moved.loc[0, "split"] = "val"
    assert split_hash(moved) != split_hash(split_df)


def test_roundtrip_keeps_metadata(tmp_path, fixtures_dir, current_hash):
    df = pd.read_parquet(fixtures_dir / "C11_stable_pairs.parquet")
    p = write_table("stable_pairs", df, tmp_path / "s.parquet", split_hash=current_hash)
    meta = read_metadata(p)
    assert meta["cxr.contract"] == "C11" and meta["cxr.split_hash"] == current_hash
    assert len(read_table("stable_pairs", p, current_split_hash=current_hash)) == len(df)


def test_wrong_split_hash_rejected(fixtures_dir):
    with pytest.raises(SchemaError, match="does not match"):
        read_table("labels_n1", fixtures_dir / "C06_labels_n1.parquet", current_split_hash="0" * 64)


def test_split_dependent_write_needs_hash(tmp_path, fixtures_dir):
    df = pd.read_parquet(fixtures_dir / "C06_labels_n1.parquet")
    with pytest.raises(SchemaError, match="split_hash"):
        write_table("labels_n1", df, tmp_path / "x.parquet")


def test_wrong_contract_file_rejected(fixtures_dir, current_hash):
    with pytest.raises(SchemaError):
        read_table("studies", fixtures_dir / "C03_pairs.parquet")


def test_test_lock_raises_on_test_read(split_df):
    with pytest.raises(TestLockError):
        subjects_in(split_df, "test")


def test_test_rows_dropped_by_default(fixtures_dir, split_df, current_hash):
    df = read_table("pairs", fixtures_dir / "C03_pairs.parquet", current_split_hash=current_hash, split_df=split_df)
    test_ids = set(split_df.loc[split_df["split"] == "test", "subject_id"])
    assert len(df) and not set(df["subject_id"]) & test_ids


def test_allow_test_needs_unlock(fixtures_dir, split_df, current_hash):
    with pytest.raises(TestLockError):
        read_table("pairs", fixtures_dir / "C03_pairs.parquet", current_split_hash=current_hash,
                   split_df=split_df, allow_test=True)


def test_unlock_is_logged(monkeypatch, split_df):
    import cxr.shared.io as io

    monkeypatch.setenv("CXR_UNLOCK_TEST", "1")
    assert subjects_in(split_df, "test")
    assert "subjects_in(test)" in io.UNLOCK_LOG.read_text()
