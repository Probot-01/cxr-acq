"""Stable-pair populations with view transition, posture transition and split (shared by T3.A1-A3).

Populations (Document 2, Section 6.2):
* C1: accepted same-study retakes (C04 ``accepted_c1``), prior = ``dicom_a``, current = ``dicom_b``.
  The retake carries no finding: it is an acquisition-only control for every finding.
* C2: explicit-stable pairs from C11 (``population == "C2"``), one row per (pair, finding, zone).

All functions take already-loaded contract tables and return new DataFrames.
Rows of patients outside ``splits`` (and always the ``test`` split) are dropped.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd

FRONTAL = ("PA", "AP")
TRANSITIONS = ("PA>PA", "AP>AP", "PA>AP", "AP>PA")
MATCHED = ("PA>PA", "AP>AP")
MISMATCHED = ("PA>AP", "AP>PA")
ANALYSIS_SPLITS = ("fit", "val", "cal_p1", "cal_p2")
log = logging.getLogger(__name__)


def transition(v0: pd.Series, v1: pd.Series) -> pd.Series:
    """'PA>AP' style label when both views are PA or AP, else 'other' (lateral, OTHER) or 'unknown'."""
    v0, v1 = v0.astype(str), v1.astype(str)
    lab = v0 + ">" + v1
    unknown = v0.eq("UNKNOWN") | v1.eq("UNKNOWN")
    frontal = v0.isin(FRONTAL) & v1.isin(FRONTAL)
    return lab.where(frontal, "other").where(~unknown, "unknown")


def posture_transition(o0: pd.Series, o1: pd.Series) -> pd.Series:
    """'erect>recumbent' style label, or 'unknown' if either posture is unknown."""
    o0, o1 = o0.astype(str), o1.astype(str)
    known = o0.ne("unknown") & o1.ne("unknown")
    return (o0 + ">" + o1).where(known, "unknown")


def _check_splits(splits: Iterable[str]) -> list[str]:
    splits = list(splits)
    if "test" in splits:
        raise ValueError("feasibility and measurement use fit, val and cal only; test is locked")
    return splits


def attach_split(df: pd.DataFrame, split_df: pd.DataFrame, splits: Iterable[str]) -> pd.DataFrame:
    """Add the ``split`` column by subject_id and keep only rows in ``splits``."""
    splits = _check_splits(splits)
    out = df.merge(split_df[["subject_id", "split"]], on="subject_id", how="left")
    return out[out["split"].isin(splits)].reset_index(drop=True)


def pair_frame(pairs: pd.DataFrame, split_df: pd.DataFrame, splits: Iterable[str] = ANALYSIS_SPLITS) -> pd.DataFrame:
    """C03 pairs with ``transition``, ``posture`` and ``split``; one row per pair."""
    out = pairs.copy()
    out["transition"] = transition(out["v0"], out["v1"])
    out["posture"] = posture_transition(out["o0"], out["o1"])
    return attach_split(out, split_df, splits)


def c2_frame(stable: pd.DataFrame, pairs: pd.DataFrame, split_df: pd.DataFrame,
             splits: Iterable[str] = ANALYSIS_SPLITS) -> pd.DataFrame:
    """C2 labels joined to their pairs: one row per (pair_id, finding, zone).

    Columns: pair_id, subject_id, prior_dicom, current_dicom, v0, v1, o0, o1, transition,
    posture, split, finding, zone, population. ``pairs`` is usually read with the test rows
    already removed, so C11 rows whose pair is absent from it are dropped with a warning.
    """
    c2 = stable[stable["population"] == "C2"][["pair_id", "finding", "zone", "population"]]
    pf = pair_frame(pairs, split_df, splits)
    missing = set(c2["pair_id"]) - set(pairs["pair_id"])
    if missing:
        log.warning("%d C11 pair_id(s) not in the C03 rows given (test patients or a stale C11); dropped",
                    len(missing))
    cols = ["pair_id", "subject_id", "prior_dicom", "current_dicom", "v0", "v1", "o0", "o1",
            "transition", "posture", "split"]
    return c2.merge(pf[cols], on="pair_id", how="inner").reset_index(drop=True)


def c1_frame(retakes: pd.DataFrame, images: pd.DataFrame, split_df: pd.DataFrame,
             splits: Iterable[str] = ANALYSIS_SPLITS) -> pd.DataFrame:
    """Accepted retakes as pairs: one row per retake (no finding or zone).

    Columns: pair_id (= retake_id), subject_id, prior_dicom, current_dicom, v0, v1, o0, o1,
    transition, posture, split, population ("C1").
    """
    r = retakes[retakes["accepted_c1"]].copy()
    img = images.set_index("dicom_id")
    for side, col in (("0", "dicom_a"), ("1", "dicom_b")):
        missing = set(r[col]) - set(img.index)
        if missing:
            raise ValueError(f"retake {col} not in C01 images, e.g. {sorted(missing)[:3]}")
        r[f"v{side}"] = img.loc[r[col], "view"].to_numpy()
        r[f"o{side}"] = img.loc[r[col], "posture"].to_numpy()
    r["subject_id"] = img.loc[r["dicom_a"], "subject_id"].to_numpy()
    r = r.rename(columns={"retake_id": "pair_id", "dicom_a": "prior_dicom", "dicom_b": "current_dicom"})
    r["transition"] = transition(r["v0"], r["v1"])
    r["posture"] = posture_transition(r["o0"], r["o1"])
    r["population"] = "C1"
    cols = ["pair_id", "subject_id", "prior_dicom", "current_dicom", "v0", "v1", "o0", "o1",
            "transition", "posture", "population"]
    return attach_split(r[cols], split_df, splits)


def mask_ok(df: pd.DataFrame, zones: pd.DataFrame) -> pd.Series:
    """True where both films of the row have a C07 mask for ``zone`` with ``quality_ok``.

    Input: rows with prior_dicom, current_dicom, zone. A missing C07 row counts as a failure.
    """
    ok = set(map(tuple, zones.loc[zones["quality_ok"], ["dicom_id", "zone"]].to_numpy()))
    a = [(d, z) in ok for d, z in zip(df["prior_dicom"], df["zone"], strict=True)]
    b = [(d, z) in ok for d, z in zip(df["current_dicom"], df["zone"], strict=True)]
    return pd.Series([x and y for x, y in zip(a, b, strict=True)], index=df.index, dtype=bool)
