"""Open-data devkit conversion, longitudinal pair ordering, and whole-patient subsetting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cxr.utils import set_seed


def _norm_view(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "UNKNOWN"
    s = str(val).strip().upper()
    if s in ("PA", "AP", "LATERAL", "LL"):
        return "LATERAL" if s == "LL" else s
    return "UNKNOWN"


def build_nih_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert NIH Data_Entry_2017.csv into C01 (images), C02 (studies), and C03 (pairs).

    NIH has no study_id, posture, or dates: study_id is deterministic from patient + follow-up,
    posture is 'unknown', dates/times and dt_days are null.
    """
    img_rows, study_rows, pair_rows = [], [], []
    work = df.copy()
    work["_pid"] = work["Patient ID"].astype(str).str.zfill(8)
    work["_fu"] = work["Follow-up #"].astype(int)
    work = work.sort_values(["_pid", "_fu", "Image Index"]).reset_index(drop=True)

    for _, row in work.iterrows():
        stem = str(row["Image Index"]).removesuffix(".png")
        dicom_id = f"nih:{stem}"
        subject_id = f"nih:{row['_pid']}"
        study_id = f"nih:{row['_pid']}_fu{row['_fu']}"
        view = _norm_view(row.get("View Position"))
        img_rows.append(
            {
                "dicom_id": dicom_id,
                "subject_id": subject_id,
                "study_id": study_id,
                "source": "nih",
                "view": view,
                "posture": "unknown",
                "study_date": None,
                "study_time": None,
                "rows": 0,
                "cols": 0,
                "path": str(row["Image Index"]),
                "is_frontal": view in ("PA", "AP"),
            }
        )
        study_rows.append(
            {
                "study_id": study_id,
                "subject_id": subject_id,
                "study_datetime": None,
                "order_in_patient": int(row["_fu"]),
                "n_frontal": 1 if view in ("PA", "AP") else 0,
                "report_path": None,
            }
        )

    for pid, grp in work.groupby("_pid", sort=True):
        grp_sorted = grp.sort_values("_fu")
        records = grp_sorted.to_dict("records")
        for i in range(len(records) - 1):
            r0, r1 = records[i], records[i + 1]
            fu0, fu1 = int(r0["_fu"]), int(r1["_fu"])
            if fu0 == fu1:
                continue
            s0 = f"nih:{pid}_fu{fu0}"
            s1 = f"nih:{pid}_fu{fu1}"
            d0 = f"nih:{str(r0['Image Index']).removesuffix('.png')}"
            d1 = f"nih:{str(r1['Image Index']).removesuffix('.png')}"
            v0 = _norm_view(r0.get("View Position"))
            v1 = _norm_view(r1.get("View Position"))
            pair_rows.append(
                {
                    "pair_id": f"{s0}__{s1}",
                    "subject_id": f"nih:{pid}",
                    "prior_study": s0,
                    "current_study": s1,
                    "prior_dicom": d0,
                    "current_dicom": d1,
                    "dt_days": None,
                    "v0": v0,
                    "v1": v1,
                    "o0": "unknown",
                    "o1": "unknown",
                }
            )

    images = pd.DataFrame(img_rows)
    studies = pd.DataFrame(study_rows).drop_duplicates(subset=["study_id"]).reset_index(drop=True)
    pairs = pd.DataFrame(
        pair_rows,
        columns=[
            "pair_id", "subject_id", "prior_study", "current_study",
            "prior_dicom", "current_dicom", "dt_days", "v0", "v1", "o0", "o1",
        ],
    )
    pairs["dt_days"] = pairs["dt_days"].astype("float64")
    return images, studies, pairs


def build_taix_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert TAIX-Ray metadata into C01 (images), C02 (studies), and empty C03 (pairs)."""
    img_rows, study_rows = [], []
    for idx, row in df.iterrows():
        img_id = str(row.get("image_id", idx))
        pid = str(row.get("patient_id", img_id))
        sid = str(row.get("study_id", img_id))
        dicom_id = f"taix:{img_id}"
        subject_id = f"taix:{pid}"
        study_id = f"taix:{sid}"
        view = _norm_view(row.get("view"))
        img_rows.append(
            {
                "dicom_id": dicom_id,
                "subject_id": subject_id,
                "study_id": study_id,
                "source": "taix",
                "view": view,
                "posture": "unknown",
                "study_date": None,
                "study_time": None,
                "rows": 0,
                "cols": 0,
                "path": str(row.get("path", "")),
                "is_frontal": view in ("PA", "AP"),
            }
        )
        study_rows.append(
            {
                "study_id": study_id,
                "subject_id": subject_id,
                "study_datetime": None,
                "order_in_patient": 0,
                "n_frontal": 1 if view in ("PA", "AP") else 0,
                "report_path": None,
            }
        )

    images = pd.DataFrame(img_rows)
    studies = pd.DataFrame(study_rows).drop_duplicates(subset=["study_id"]).reset_index(drop=True)
    pairs = pd.DataFrame(
        columns=[
            "pair_id", "subject_id", "prior_study", "current_study",
            "prior_dicom", "current_dicom", "dt_days", "v0", "v1", "o0", "o1",
        ]
    )
    return images, studies, pairs


def sample_patient_subset(images_df: pd.DataFrame, max_images: int, seed: int) -> pd.DataFrame:
    """Reproducibly sample whole patients up to max_images."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    subjects = np.array(sorted(images_df["subject_id"].unique()))
    rng.shuffle(subjects)
    chosen: list[str] = []
    total = 0
    counts = images_df.groupby("subject_id").size().to_dict()
    for subj in subjects:
        n = int(counts[subj])
        if total + n <= max_images:
            chosen.append(str(subj))
            total += n
        if total >= max_images:
            break
    return images_df[images_df["subject_id"].isin(chosen)].reset_index(drop=True)


def compute_counts(
    images: pd.DataFrame,
    studies: pd.DataFrame,
    pairs: pd.DataFrame,
    zones: pd.DataFrame,
    nih_subset: pd.DataFrame,
    taix_subset: pd.DataFrame,
) -> dict[str, int]:
    """Compute summary counts for devkit_counts.json."""
    return {
        "images_total": int(len(images)),
        "studies_total": int(len(studies)),
        "patients_total": int(images["subject_id"].nunique()) if len(images) else 0,
        "pairs_total": int(len(pairs)),
        "zones_rows_total": int(len(zones)),
        "nih_subset_images": int(len(nih_subset)),
        "taix_subset_images": int(len(taix_subset)),
    }

