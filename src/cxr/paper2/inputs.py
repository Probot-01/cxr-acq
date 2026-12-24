"""Paper 2 input table (T4.A1): one row per (study pair, finding, zone) with everything the
reference, the baselines, the conformal calibration and the decision rule need.

Built from contracts C03 pairs (and optionally C04 retakes as C1 pairs), C05 split, C06 report
states, C07 zone masks, C09 region scores, C10 acquisition descriptors and C11 stable pairs.
Every method (reference, B2.0-B2.3, conformal) reads this one table, so all of them see the same
rows (T4.A1 acceptance: "all five methods share one input table").

Columns of the output (units in brackets):
* keys: ``pair_id, subject_id, split, finding, zone``
* acquisition: ``v0, v1, o0, o1`` (view and posture of prior / current film)
* ``g0_<d>`` and ``dg_<d>`` for each descriptor d (prior value; current minus prior)
* ``s0, s1`` region scores of prior and current (score column chosen in the config, e.g. prob),
  ``delta_s = s1 - s0``, ``log_dt = log(1 + dt_days)`` (dt in days)
* ``mask_ok`` (both films' zone mask passed quality), ``ood`` (either film flagged OOD in C10)
* ``prior_state, current_state`` report states (POS / NEG / UNC / UNM; missing label = UNM,
  never NEG)
* ``stable`` (row is in C11), ``population`` (C1 / C2 / None)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_DESCRIPTORS = ("g_insp", "g_rot", "lung_ratio", "lung_area", "rca")
KEY = ["pair_id", "finding", "zone"]


def retakes_as_pairs(retakes: pd.DataFrame, images: pd.DataFrame, acq: pd.DataFrame) -> pd.DataFrame:
    """Turn accepted C04 retakes into C03-shaped rows (population C1).

    Inputs: C04 retakes, C01 images (for subject_id), C10 acq (for view and posture).
    Output: columns of C03; ``pair_id`` is the retake_id, prior/current study are the same
    study, ``dt_days = dt_minutes / 1440``.
    """
    r = retakes[retakes["accepted_c1"]].copy()
    if r.empty:
        return pd.DataFrame(columns=["pair_id", "subject_id", "prior_study", "current_study", "prior_dicom",
                                     "current_dicom", "dt_days", "v0", "v1", "o0", "o1"])
    subj = images.set_index("dicom_id")["subject_id"]
    a = acq.set_index("dicom_id")
    return pd.DataFrame({
        "pair_id": r["retake_id"].values,
        "subject_id": r["dicom_a"].map(subj).values,
        "prior_study": r["study_id"].values, "current_study": r["study_id"].values,
        "prior_dicom": r["dicom_a"].values, "current_dicom": r["dicom_b"].values,
        "dt_days": (r["dt_minutes"] / 1440.0).values,
        "v0": r["dicom_a"].map(a["view"]).values, "v1": r["dicom_b"].map(a["view"]).values,
        "o0": r["dicom_a"].map(a["posture"]).values, "o1": r["dicom_b"].map(a["posture"]).values,
    })


def build_pair_table(pairs: pd.DataFrame, split: pd.DataFrame, scores: pd.DataFrame, acq: pd.DataFrame,
                     zones: pd.DataFrame | None = None, labels: pd.DataFrame | None = None,
                     stable: pd.DataFrame | None = None, score_col: str = "prob",
                     descriptors: tuple[str, ...] | list[str] = DEFAULT_DESCRIPTORS,
                     drop_test: bool = True) -> pd.DataFrame:
    """Join the contract tables into the Paper 2 input table (see module docstring).

    Only (pair, finding, zone) rows with a score on both films are kept. Patients of the
    ``test`` split are dropped unless ``drop_test=False`` (callers must then pass the test lock).
    ``zones`` missing: mask_ok is True everywhere. ``labels`` missing: states are UNM.
    """
    sp = split.set_index("subject_id")["split"]
    p = pairs.copy()
    p["split"] = p["subject_id"].map(sp)
    if drop_test:
        p = p[p["split"] != "test"]
    p = p[p["split"].notna()]
    sc = scores[["dicom_id", "finding", "zone", score_col]]
    t = (p.merge(sc.rename(columns={"dicom_id": "prior_dicom", score_col: "s0"}), on="prior_dicom")
          .merge(sc.rename(columns={"dicom_id": "current_dicom", score_col: "s1"}),
                 on=["current_dicom", "finding", "zone"]))
    t["delta_s"] = t["s1"] - t["s0"]
    t["log_dt"] = np.log1p(t["dt_days"].astype(float).clip(lower=0))
    a = acq.set_index("dicom_id")
    for d in descriptors:
        g0 = t["prior_dicom"].map(a[d]).astype(float)
        g1 = t["current_dicom"].map(a[d]).astype(float)
        t[f"g0_{d}"] = g0
        t[f"dg_{d}"] = g1 - g0
    t["ood"] = (t["prior_dicom"].map(a["ood_flag"]).fillna(False).astype(bool)
                | t["current_dicom"].map(a["ood_flag"]).fillna(False).astype(bool))
    if zones is not None:
        q = zones.set_index(["dicom_id", "zone"])["quality_ok"]
        ok0 = pd.Series(list(zip(t["prior_dicom"], t["zone"], strict=True))).map(q)
        ok1 = pd.Series(list(zip(t["current_dicom"], t["zone"], strict=True))).map(q)
        t["mask_ok"] = (ok0.fillna(False).astype(bool) & ok1.fillna(False).astype(bool)).values
    else:
        t["mask_ok"] = True
    if labels is not None:
        st = labels.set_index(["study_id", "finding", "zone"])["state"]
        t["prior_state"] = pd.Series(list(zip(t["prior_study"], t["finding"], t["zone"], strict=True))).map(st).values
        t["current_state"] = pd.Series(
            list(zip(t["current_study"], t["finding"], t["zone"], strict=True))).map(st).values
    else:
        t["prior_state"] = np.nan
        t["current_state"] = np.nan
    # a missing label means "not mentioned", never "negative" (agent brief rule 6)
    t["prior_state"] = t["prior_state"].fillna("UNM")
    t["current_state"] = t["current_state"].fillna("UNM")
    if stable is not None and len(stable):
        s = stable.drop_duplicates(KEY).set_index(KEY)["population"]
        t["population"] = pd.Series(list(zip(t["pair_id"], t["finding"], t["zone"], strict=True))).map(s).values
    else:
        t["population"] = None
    t["stable"] = t["population"].notna()
    return t.sort_values(KEY).reset_index(drop=True)


def descriptor_columns(descriptors: tuple[str, ...] | list[str] = DEFAULT_DESCRIPTORS) -> list[str]:
    """Names of the geometric covariate columns: g0_<d> and dg_<d> for each descriptor."""
    return [f"g0_{d}" for d in descriptors] + [f"dg_{d}" for d in descriptors]
