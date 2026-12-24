"""S1 data model (task T1.A1): images, studies, consecutive pairs and same-study retakes.

All functions are pure: DataFrames in, DataFrames out. Input is MIMIC-CXR-JPG metadata
(``dicom_id, subject_id, study_id, ViewPosition, StudyDate, StudyTime, Rows, Columns``);
other sources are mapped to the same columns first (dev kit: NIH, TAIX-Ray).

Rules (implementation plan, T1.A1):
* frontal = view PA or AP;
* pairs = consecutive distinct studies of a patient, each with at least one frontal image,
  with dt > 0 when both dates are known (studies with equal datetimes are not paired);
* within a study, one frontal image represents the study (the patient's most common frontal
  view, then the earliest time, then the smallest id); every pair of frontal images in a study
  is a retake, accepted as an acquisition-only control (C1) if |dt| <= ``retake_max_minutes``.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FRONTAL = {"PA", "AP"}
KNOWN_VIEWS = {"PA", "AP", "LATERAL", "LL"}


def _prefix(source: str, values: pd.Series) -> pd.Series:
    s = values.astype(str)
    if s.str.contains(":", regex=False).any():
        raise ValueError("identifiers already contain ':'; pass raw dataset ids")
    return source + ":" + s


def map_view(raw: pd.Series) -> pd.Series:
    """Map ViewPosition to PA/AP/LATERAL/LL/OTHER/UNKNOWN."""
    v = raw.fillna("").astype(str).str.strip().str.upper()
    return v.where(v.isin(KNOWN_VIEWS), np.where(v == "", "UNKNOWN", "OTHER"))


def map_posture(raw: pd.Series, posture_map: dict[str, str]) -> pd.Series:
    """Map raw DICOM posture text to erect/recumbent/unknown; unmapped non-empty values are logged."""
    r = raw.fillna("").astype(str).str.strip().str.lower()
    out = r.map(posture_map).fillna("unknown")
    unmapped = sorted(set(r[(out == "unknown") & (r != "")]))
    if unmapped:
        log.warning("unmapped posture codes (set to unknown): %s", unmapped[:20])
    return out


def unmapped_posture_codes(raw: pd.Series, posture_map: dict[str, str]) -> pd.Series:
    """Count of each non-empty raw posture value that ``posture_map`` does not cover (as written, most common first)."""
    r = raw.fillna("").astype(str).str.strip()
    keep = (r != "") & ~r.str.lower().isin(posture_map)
    return r[keep].value_counts().rename("n")


# --- DICOM headers (T1.A1 step 2). Headers only: pixel data is never read. -------------------------------------

POSTURE_TAG = (0x0054, 0x0410)  # PatientOrientationCodeSequence


def read_posture_raw(path: str | Path) -> str:
    """Raw posture text of one DICOM file: CodeMeaning of the first PatientOrientationCodeSequence item, else
    its CodeValue; ``""`` when the sequence is absent or empty. Reads the header only (stop_before_pixels)."""
    import pydicom

    ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=[POSTURE_TAG])
    seq = ds.get("PatientOrientationCodeSequence")
    if not seq:
        return ""
    item = seq[0]
    return str(item.get("CodeMeaning", "") or item.get("CodeValue", "") or "").strip()


def list_dicom_files(root: str | Path) -> pd.DataFrame:
    """All ``*.dcm`` files under ``root`` as ``dicom_id`` (file stem, raw dataset id) and ``path``, sorted."""
    files = sorted(Path(root).rglob("*.dcm"))
    return pd.DataFrame({"dicom_id": [f.stem for f in files], "path": [str(f) for f in files]},
                        columns=["dicom_id", "path"])


def posture_table(files: pd.DataFrame, log_every: int = 10000) -> tuple[pd.DataFrame, int]:
    """Read posture text for every file in ``files`` (``dicom_id, path``).

    Returns the table ``dicom_id, posture_raw`` (one row per file; ``""`` when unreadable or absent; this is the
    ``posture_csv`` input of :func:`build_images`) and the number of files that could not be read (each logged).
    """
    out, failed = [], 0
    for i, (did, path) in enumerate(zip(files["dicom_id"], files["path"], strict=True), start=1):
        try:
            out.append(read_posture_raw(path))
        except Exception as e:  # unreadable file: keep the row, posture becomes unknown downstream
            failed += 1
            out.append("")
            log.warning("could not read DICOM header %s (%s): %s", did, path, e)
        if log_every and i % log_every == 0:
            log.info("read %d / %d headers", i, len(files))
    return pd.DataFrame({"dicom_id": files["dicom_id"].astype(str).values, "posture_raw": out}), failed


def parse_date(raw: pd.Series) -> pd.Series:
    """MIMIC StudyDate (YYYYMMDD int/str) -> datetime64; invalid -> NaT."""
    return pd.to_datetime(raw.astype("string").str.slice(0, 8), format="%Y%m%d", errors="coerce")


def parse_time_seconds(raw: pd.Series) -> pd.Series:
    """MIMIC StudyTime (HHMMSS[.fff], may have lost leading zeros) -> seconds after midnight; invalid -> NaN."""
    num = pd.to_numeric(raw, errors="coerce")
    hh, rem = np.floor(num / 10000), num % 10000
    mm, ss = np.floor(rem / 100), rem % 100
    secs = hh * 3600 + mm * 60 + ss
    bad = (hh > 23) | (mm > 59) | (ss >= 60)
    return secs.mask(bad)


def _fmt_time(secs: pd.Series) -> pd.Series:
    def f(x):
        if pd.isna(x):
            return None
        x = int(x)
        return f"{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}"
    return secs.map(f)


def mimic_image_path(subject: str, study: str, dicom: str) -> str:
    return f"files/p{subject[:2]}/p{subject}/s{study}/{dicom}.jpg"


def build_images(meta: pd.DataFrame, source: str = "mimic", posture: pd.DataFrame | None = None,
                 posture_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Contract C01. ``posture``: optional table ``dicom_id, posture_raw`` with raw dataset ids."""
    m = meta.copy()
    for c in ("dicom_id", "subject_id", "study_id"):
        m[c] = m[c].astype(str)
    if posture is not None:
        p = posture.assign(dicom_id=posture["dicom_id"].astype(str))[["dicom_id", "posture_raw"]]
        m = m.merge(p, on="dicom_id", how="left")
        post = map_posture(m["posture_raw"], posture_map or {})
    else:
        post = pd.Series("unknown", index=m.index)
    secs = parse_time_seconds(m["StudyTime"]) if "StudyTime" in m else pd.Series(np.nan, index=m.index)
    view = map_view(m["ViewPosition"])
    out = pd.DataFrame({
        "dicom_id": _prefix(source, m["dicom_id"]),
        "subject_id": _prefix(source, m["subject_id"]),
        "study_id": _prefix(source, m["study_id"]),
        "source": source,
        "view": view,
        "posture": post.values,
        "study_date": parse_date(m["StudyDate"]) if "StudyDate" in m else pd.NaT,
        "study_time": _fmt_time(secs),
        "rows": pd.to_numeric(m["Rows"]).astype("int64"),
        "cols": pd.to_numeric(m["Columns"]).astype("int64"),
        "path": [mimic_image_path(a, b, c) for a, b, c in zip(m["subject_id"], m["study_id"], m["dicom_id"],
                                                                strict=True)],
        "is_frontal": view.isin(FRONTAL).values,
    })
    out["_secs"] = secs.values  # helper column, dropped by callers that write C01
    return out


def _datetime(images: pd.DataFrame) -> pd.Series:
    return images["study_date"] + pd.to_timedelta(images["_secs"].fillna(0), unit="s")


def build_studies(images: pd.DataFrame, report_root: str | None = "files") -> pd.DataFrame:
    """Contract C02: one row per study; order_in_patient by datetime (unknown last), then study_id."""
    im = images.assign(_dt=_datetime(images))
    g = im.groupby("study_id", sort=False)
    st = pd.DataFrame({
        "subject_id": g["subject_id"].first(),
        "study_datetime": g["_dt"].min(),
        "n_frontal": g["is_frontal"].sum().astype("int64"),
    }).reset_index()
    st = st.sort_values(["subject_id", "study_datetime", "study_id"], na_position="last", kind="mergesort")
    st["order_in_patient"] = st.groupby("subject_id").cumcount().astype("int64") + 1

    def rpath(subject: str, study: str) -> str | None:
        if report_root is None:
            return None
        s, t = subject.split(":", 1)[1], study.split(":", 1)[1]
        return f"{report_root}/p{s[:2]}/p{s}/s{t}.txt"

    st["report_path"] = [rpath(a, b) for a, b in zip(st["subject_id"], st["study_id"], strict=True)]
    return st[["study_id", "subject_id", "study_datetime", "order_in_patient", "n_frontal", "report_path"]] \
        .reset_index(drop=True)


def representative_frontal(images: pd.DataFrame) -> pd.DataFrame:
    """One frontal image per study: the patient's most common frontal view, then earliest time, then id."""
    fr = images[images["is_frontal"]].copy()
    common = (fr.groupby(["subject_id", "view"]).size().rename("n").reset_index()
              .sort_values(["subject_id", "n", "view"], ascending=[True, False, True])
              .drop_duplicates("subject_id").set_index("subject_id")["view"])
    fr["_pref"] = (fr["view"] != fr["subject_id"].map(common)).astype(int)
    fr = fr.sort_values(["study_id", "_pref", "_secs", "dicom_id"], na_position="last")
    return fr.drop_duplicates("study_id").drop(columns="_pref")


def build_pairs(images: pd.DataFrame, studies: pd.DataFrame) -> pd.DataFrame:
    """Contract C03: consecutive distinct studies of a patient that both have a frontal image."""
    rep = representative_frontal(images).set_index("study_id")
    st = studies[studies["study_id"].isin(rep.index)].sort_values(["subject_id", "order_in_patient"])
    rows, skipped = [], 0
    for subj, g in st.groupby("subject_id", sort=False):
        ids, dts = list(g["study_id"]), list(g["study_datetime"])
        for (a, ta), (b, tb) in itertools.pairwise(zip(ids, dts, strict=True)):
            known = pd.notna(ta) and pd.notna(tb)
            dt_days = (tb - ta).total_seconds() / 86400 if known else None
            if known and dt_days <= 0:
                skipped += 1
                continue
            ra, rb = rep.loc[a], rep.loc[b]
            rows.append({"pair_id": f"{a}>{b}", "subject_id": subj, "prior_study": a, "current_study": b,
                         "prior_dicom": ra["dicom_id"], "current_dicom": rb["dicom_id"], "dt_days": dt_days,
                         "v0": ra["view"], "v1": rb["view"], "o0": ra["posture"], "o1": rb["posture"]})
    if skipped:
        log.warning("%d consecutive study pairs skipped because dt <= 0 (equal datetimes)", skipped)
    cols = ["pair_id", "subject_id", "prior_study", "current_study", "prior_dicom", "current_dicom", "dt_days",
            "v0", "v1", "o0", "o1"]
    out = pd.DataFrame(rows, columns=cols)
    out["dt_days"] = out["dt_days"].astype("float64")
    return out


def build_retakes(images: pd.DataFrame, max_minutes: float) -> pd.DataFrame:
    """Contract C04: every pair of frontal images within one study."""
    fr = images[images["is_frontal"]].sort_values(["study_id", "dicom_id"])
    rows = []
    for study, g in fr.groupby("study_id", sort=False):
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            dt = abs(b["_secs"] - a["_secs"]) / 60 if pd.notna(a["_secs"]) and pd.notna(b["_secs"]) else None
            rows.append({"retake_id": f"{a['dicom_id']}~{b['dicom_id']}", "study_id": study,
                         "dicom_a": a["dicom_id"], "dicom_b": b["dicom_id"], "dt_minutes": dt,
                         "accepted_c1": bool(dt is not None and dt <= max_minutes)})
    out = pd.DataFrame(rows, columns=["retake_id", "study_id", "dicom_a", "dicom_b", "dt_minutes", "accepted_c1"])
    out["dt_minutes"] = out["dt_minutes"].astype("float64")
    out["accepted_c1"] = out["accepted_c1"].astype(bool)
    return out


def counts(images: pd.DataFrame, studies: pd.DataFrame, pairs: pd.DataFrame, retakes: pd.DataFrame) -> pd.DataFrame:
    """The T1.A1 counts table (one row per quantity)."""
    rows = [
        ("images", len(images)), ("frontal images", int(images["is_frontal"].sum())),
        ("studies", len(studies)), ("patients", images["subject_id"].nunique()),
        ("studies with a frontal image", int((studies["n_frontal"] > 0).sum())),
        ("pairs", len(pairs)), ("retake pairs", len(retakes)),
        ("retakes accepted for C1", int(retakes["accepted_c1"].sum()) if len(retakes) else 0),
        ("images with view UNKNOWN", int((images["view"] == "UNKNOWN").sum())),
        ("images with posture unknown", int((images["posture"] == "unknown").sum())),
        ("images with missing time", int(images["study_time"].isna().sum())),
    ]
    for (v0, v1), n in pairs.groupby(["v0", "v1"]).size().items():
        rows.append((f"pairs {v0}->{v1}", int(n)))
    return pd.DataFrame(rows, columns=["quantity", "count"])
