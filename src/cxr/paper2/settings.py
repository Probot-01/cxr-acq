"""Config models for the Paper 2 T4.A1 and T4.A2 scripts (YAML validated with pydantic, D-P0-1).

All thresholds (alpha, n_min, BH level, w_max, absent thresholds, OOD percentiles) live in
``configs/paper2/*.yaml``; none are hard-coded (agent brief, rule 7).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.inputs import DEFAULT_DESCRIPTORS, build_pair_table, retakes_as_pairs
from cxr.shared.io import read_table, split_hash


class Inputs(BaseModel):
    """Paths of the contract tables the Paper 2 input table is built from."""

    model_config = ConfigDict(extra="forbid")
    split: str
    pairs: str
    scores: str
    acq: str
    stable_pairs: str
    zones: str | None = None
    labels: str | None = None
    retakes: str | None = None
    images: str | None = None  # needed only with retakes (subject of each retake)
    score_col: str = Field("prob", pattern="^(prob|logit)$")
    descriptors: list[str] = list(DEFAULT_DESCRIPTORS)


class ReferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "T4.A1"
    inputs: Inputs
    alpha: float = Field(0.1, gt=0, lt=1)
    lgbm_fixed: dict = {}
    lgbm_grid: dict[str, list] = {}
    model_out: str
    table_out: str
    reports_dir: str = "reports/tables"


class DecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "T4.A2"
    inputs: Inputs
    reference_model: str
    alpha: float = Field(0.1, gt=0, lt=1)
    n_min: int = Field(200, ge=1)
    strata_mode: str = Field("view_posture", pattern="^(none|view|view_posture)$")
    strata_by_finding: bool = False
    q_bh: float = Field(0.1, gt=0, lt=1)
    ood_percentiles: tuple[float, float] = (1.0, 99.0)
    w_max: dict[str, float | None] = {}
    absent_threshold: dict[str, float] = {}
    w_max_factor: float = Field(2.0, gt=0)
    val_change_labels: str | None = None  # CSV pair_id, finding, zone, label (worsened/improved/no_change)
    decisions_out: str
    # C13 for further non-test splits, e.g. {fit: path} for the change graph (T4.A4). Fit rows were used
    # to fit the reference, so their intervals are in-sample (see KNOWN_ISSUES).
    also_decide: dict[str, str] = {}
    reports_dir: str = "reports/tables"


def load_inputs(inp: Inputs, include_test: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Read the contract tables and build the Paper 2 input table. Test patients are dropped unless
    ``include_test`` (then the test lock applies: it raises unless CXR_UNLOCK_TEST is set, and logs).
    Returns (table, split table, split hash)."""
    split = read_table("split", inp.split)
    h = split_hash(split)
    pairs = read_table("pairs", inp.pairs, split_df=split, allow_test=include_test)
    scores = read_table("scores", inp.scores, current_split_hash=h)
    acq = read_table("acq", inp.acq)
    stable = read_table("stable_pairs", inp.stable_pairs, current_split_hash=h)
    zones = read_table("zones", inp.zones) if inp.zones else None
    labels = read_table("labels_n1", inp.labels, current_split_hash=h) if inp.labels else None
    if inp.retakes:
        if not inp.images:
            raise ValueError("inputs.retakes needs inputs.images (subject of each retake)")
        rp = retakes_as_pairs(read_table("retakes", inp.retakes), read_table("images", inp.images), acq)
        pairs = pd.concat([pairs, rp], ignore_index=True)
    table = build_pair_table(pairs, split, scores, acq, zones, labels, stable, inp.score_col,
                             tuple(inp.descriptors), drop_test=not include_test)
    return table, split, h


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
