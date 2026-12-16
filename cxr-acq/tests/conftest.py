from pathlib import Path

import pandas as pd
import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIX


@pytest.fixture
def split_df() -> pd.DataFrame:
    return pd.read_parquet(FIX / "C05_split.parquet")


@pytest.fixture
def current_hash() -> str:
    return (FIX / "split.sha256").read_text().strip()


@pytest.fixture(autouse=True)
def _locked(monkeypatch, tmp_path):
    """Every test starts with the test split locked and the unlock log in a temp folder."""
    monkeypatch.delenv("CXR_UNLOCK_TEST", raising=False)
    import cxr.shared.io as io

    monkeypatch.setattr(io, "UNLOCK_LOG", tmp_path / "unlock.log")
