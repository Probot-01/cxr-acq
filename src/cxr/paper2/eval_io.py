"""Input loading shared by the P5 evaluation scripts (T5.A1, T5.A2).

Script configs name files only; every threshold comes from prereg.yaml (cxr.paper2.prereg).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from cxr.paper2.evaluation import select_run
from cxr.shared.io import read_table, subjects_in


class DecisionInput(BaseModel):
    """One C13 file of one method; ``alpha`` null = the method has no level (e.g. B2.4)."""

    model_config = ConfigDict(extra="forbid")
    method: str
    alpha: float | None = None
    path: str
    run_id: str | None = None


def load_split(split_path: str | Path, hash_path: str | Path) -> tuple[pd.DataFrame, str]:
    split = read_table("split", split_path)
    return split, Path(hash_path).read_text().strip()


def eval_pairs(pairs_path: str | Path, split: pd.DataFrame, eval_split: str) -> pd.DataFrame:
    """C03 pairs of the evaluation split. Asking for ``test`` goes through the test lock."""
    pairs = read_table("pairs", pairs_path)
    subj = subjects_in(split, eval_split)
    return pairs[pairs["subject_id"].isin(subj)].reset_index(drop=True)


def load_decisions(d: DecisionInput, split_hash: str, pair_ids: set[str]) -> pd.DataFrame:
    """C13 rows of one run, restricted to ``pair_ids`` (pairs of the evaluation split)."""
    dec = read_table("p2_decisions", d.path, current_split_hash=split_hash)
    dec = dec[dec["pair_id"].isin(pair_ids)]
    return select_run(dec, d.run_id)


def load_stable(path: str | Path, split_hash: str, pair_ids: set[str]) -> pd.DataFrame:
    st = read_table("stable_pairs", path, current_split_hash=split_hash)
    return st[st["pair_id"].isin(pair_ids)].reset_index(drop=True)
