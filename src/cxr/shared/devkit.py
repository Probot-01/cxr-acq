"""Open-data devkit conversion, longitudinal pair ordering, and whole-patient subsetting."""

from __future__ import annotations

from pathlib import Path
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


def fill_nih_geometry(
    images: pd.DataFrame, chexmask: pd.DataFrame, nih_meta: pd.DataFrame
) -> pd.DataFrame:
    """Fill C01 ``rows``/``cols`` for NIH images and add ``pixel_aspect``.

    Inputs: images (C01 rows; only ``nih:`` rows are changed), chexmask (CheXmask
    ``Image Index``, ``Height``, ``Width``: the size the masks are coded at), nih_meta
    (Data_Entry_2017 with ``OriginalImage[Width``, ``Height]``, ``OriginalImagePixelSpacing[x``,
    ``y]``).
    ``pixel_aspect`` = physical height / width of one pixel of the stored image. NIH resized every
    film to 1024 x 1024, so pixels are not square; T2.A1 ``g_insp`` needs this. Other sources get
    NaN (read as 1.0, square pixels, by ``cxr.shared.acquisition``). Images without a CheXmask row
    keep rows = cols = 0. Without the original-size columns, ``pixel_aspect`` is NaN.
    """
    out = images.copy()
    is_nih = out["dicom_id"].str.startswith("nih:")
    hw = chexmask.assign(
        dicom_id="nih:" + chexmask["Image Index"].astype(str).str.removesuffix(".png")
    ).drop_duplicates("dicom_id").set_index("dicom_id")
    ids = out.loc[is_nih, "dicom_id"]
    out.loc[is_nih, "rows"] = ids.map(hw["Height"]).fillna(0).astype(int).to_numpy()
    out.loc[is_nih, "cols"] = ids.map(hw["Width"]).fillna(0).astype(int).to_numpy()
    out["rows"] = out["rows"].astype(int)
    out["cols"] = out["cols"].astype(int)

    out["pixel_aspect"] = np.nan
    size_cols = ["OriginalImage[Width", "Height]", "OriginalImagePixelSpacing[x", "y]"]
    if not set(size_cols).issubset(nih_meta.columns):
        return out  # original film size unknown: aspect stays NaN
    m = nih_meta.assign(
        dicom_id="nih:" + nih_meta["Image Index"].astype(str).str.removesuffix(".png")
    ).set_index("dicom_id")
    film = (m["Height]"] * m["y]"]) / (m["OriginalImage[Width"] * m["OriginalImagePixelSpacing[x"])
    rows = out.loc[is_nih, "rows"].astype(float).replace(0, np.nan)
    cols = out.loc[is_nih, "cols"].astype(float)
    out.loc[is_nih, "pixel_aspect"] = (ids.map(film).astype(float) * cols / rows).to_numpy()
    return out


def build_taix_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert TAIX-Ray metadata into C01 (images), C02 (studies), and empty C03 (pairs).

    Inputs: DataFrame with the real TAIX columns `UID` (unique per image) and `PatientID`.
    There is no view column, so view is UNKNOWN (C01 allows it), and no study id, so each image
    is its own study (`taix:<UID>`). No study dates and no pairs yet.
    """
    img_rows, study_rows = [], []
    for _, row in df.iterrows():
        img_id = str(row["UID"])
        pid = str(row["PatientID"])
        dicom_id = f"taix:{img_id}"
        subject_id = f"taix:{pid}"
        study_id = f"taix:{img_id}"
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



REPORT_STATES = ("POS", "NEG", "UNC", "UNM")  # same vocabulary as C06 `state`
_REPORT_FINDINGS = ("pleural effusion", "consolidation", "pneumothorax", "opacity")
_REPORT_SIDES = ("right", "left", "bilateral")
_REPORT_VIEWS = ("AP portable chest radiograph.", "PA and lateral chest.")
# UNM reports say nothing about the target finding: no finding word, no negation.
_UNM_BODY = (
    "Heart size is normal. Mediastinal contours are unremarkable.",
    "The visualized bones are intact. Cardiac silhouette is within normal limits.",
)


# Fixed reports that replace the last standard ones (same state, so the 25-per-state balance holds).
# phrase_type "resolved" is state NEG (current absence with a historical-resolution qualifier);
# C06 has no separate state for it.
_SPECIAL_REPORTS = {
    97: ("NEG", "pleural effusion", "none", "No pleural effusion.", "standard"),
    93: ("NEG", "pleural effusion", "none", "Effusions have resolved.", "resolved"),
    98: ("UNC", "pleural effusion", "left", "Possible small left effusion.", "standard"),
    # UNM for the cardiac silhouette: the text never mentions the heart.
    99: ("UNM", "cardiac silhouette", "none", "The lungs are clear. The visualized bones are intact.", "standard"),
}


def build_synthetic_reports(n: int = 100) -> list[dict[str, Any]]:
    """Build n invented reports (no real patient data), balanced over C06 states.

    Inputs: n (total reports, a multiple of 4 for an even split).
    Output: list of dicts with report_id, file, text, state (POS/NEG/UNC/UNM), finding,
    laterality (right/left/bilateral/none), has_unchanged (bool), view_phrase, phrase_type
    ("standard" or "resolved"; "resolved" is NEG, see _SPECIAL_REPORTS).
    Deterministic: no randomness. `state` is the state of `finding` in that report; for UNM
    the finding is not mentioned at all, which is different from NEG ("No ...").
    """
    rows: list[dict[str, Any]] = []
    for i in range(n):
        state = REPORT_STATES[i % 4]
        finding = _REPORT_FINDINGS[(i // 4) % 4]
        side = _REPORT_SIDES[(i // 16) % 3]
        view = _REPORT_VIEWS[(i // 2) % 2]
        unchanged = (i // 3) % 2 == 0
        phrase = f"{side.capitalize()} {finding}"
        if state == "POS":
            body = f"{phrase} is present."
        elif state == "NEG":
            body = f"No {side} {finding}."
        elif state == "UNC":
            body = f"Uncertain {side} {finding}."
        else:
            body = _UNM_BODY[(i // 4) % 2]
        tail = " Appearance is unchanged compared with prior." if unchanged else ""
        report_id = f"report_{i:03d}"
        phrase_type = "standard"
        if n == 100 and i in _SPECIAL_REPORTS:
            state, finding, side, body, phrase_type = _SPECIAL_REPORTS[i]
            tail = ""
            unchanged = False
        rows.append(
            {
                "report_id": report_id,
                "file": f"{report_id}.txt",
                "text": f"{view} {body}{tail} [synthetic #{i}]",
                "state": state,
                "finding": finding,
                "laterality": side,
                "has_unchanged": unchanged,
                "view_phrase": view.rstrip("."),
                "phrase_type": phrase_type,
            }
        )
    return rows


def write_synthetic_reports(out_dir: str | Path, n: int = 100) -> pd.DataFrame:
    """Write n report .txt files plus categories.csv (report-to-category mapping).

    Inputs: out_dir (created if missing), n (report count).
    Output: the mapping DataFrame (all columns except `text`), also saved as categories.csv.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("report_*.txt"):
        old.unlink()
    rows = build_synthetic_reports(n)
    for r in rows:
        (out / r["file"]).write_text(r["text"] + "\n", encoding="utf-8")
    mapping = pd.DataFrame(rows).drop(columns=["text"])
    mapping.to_csv(out / "categories.csv", index=False, lineterminator="\n")
    return mapping
