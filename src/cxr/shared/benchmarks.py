"""Benchmark patient lists for the master split (T1.A2): every patient of MS-CXR, MS-CXR-T, Chest ImaGenome gold
and Lunguage is moved to test, so their raw MIMIC ``subject_id`` values are pulled from the benchmark files.

A file gives its patients in the first way that works, in this order:
1. a subject column (``subject_id``; Chest ImaGenome calls it ``patient_id``);
2. a MIMIC path column (``.../p<subject_id>/s<study_id>/...``), e.g. MS-CXR image paths;
3. a dicom column mapped to subjects through MIMIC-CXR-JPG metadata.
``.json`` files are read as MS-COCO (``images[].path`` / ``images[].file_name``). Other files are delimited text;
the delimiter is detected (the ImaGenome gold files are tab-separated).
Output ids are raw (no ``mimic:`` prefix): eight digits, as in MIMIC.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

SUBJECT_RE = re.compile(r"^\d{8}$")
PATH_RE = re.compile(r"(?:^|[/\\])p(\d{8})(?:[/\\]|$)")


def normalise_subject(raw: object) -> str:
    """'10000032', '10000032.0', 'p10000032', ' 10000032 ' -> '10000032'; anything else raises ValueError."""
    s = str(raw).strip()
    if s.lower().startswith("p"):
        s = s[1:]
    if s.endswith(".0"):
        s = s[:-2]
    if not SUBJECT_RE.match(s):
        raise ValueError(f"{raw!r} is not a MIMIC subject_id (expected 8 digits)")
    return s


def subject_from_path(path: object) -> str | None:
    m = PATH_RE.search(str(path))
    return m.group(1) if m else None


def dicom_map(metadata: pd.DataFrame) -> dict[str, str]:
    """dicom_id -> raw subject_id, from MIMIC-CXR-JPG metadata."""
    return dict(zip(metadata["dicom_id"].astype(str), metadata["subject_id"].map(normalise_subject), strict=True))


def read_benchmark_file(path: str | Path) -> pd.DataFrame:
    """A benchmark file as strings. JSON is MS-COCO: one row per entry of ``images``."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        images = json.loads(p.read_text()).get("images", [])
        return pd.DataFrame({"path": [str(im.get("path") or im.get("file_name") or "") for im in images]})
    with p.open(newline="") as f:
        header = f.readline()
    sep = "\t" if "\t" in header else ","
    return pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False)


def subjects_from_file(path: str | Path, subject_columns: Iterable[str], path_columns: Iterable[str],
                       dicom_columns: Iterable[str], dicom_to_subject: Mapping[str, str] | None = None
                       ) -> tuple[set[str], int]:
    """Raw subject ids in one file, and the number of non-empty rows whose subject could not be found."""
    df = read_benchmark_file(path)
    cols = {c.strip().lower(): c for c in df.columns}
    for c in subject_columns:
        if c.lower() in cols:
            vals = df[cols[c.lower()]].str.strip()
            vals = vals[vals != ""]
            return {normalise_subject(v) for v in vals}, 0
    for c in path_columns:
        if c.lower() in cols:
            vals = df[cols[c.lower()]].str.strip()
            vals = vals[vals != ""]
            found = vals.map(subject_from_path)
            return set(found.dropna()), int(found.isna().sum())
    if dicom_to_subject is not None:
        for c in dicom_columns:
            if c.lower() in cols:
                vals = df[cols[c.lower()]].str.strip()
                vals = vals[vals != ""]
                found = vals.map(dicom_to_subject)
                return set(found.dropna()), int(found.isna().sum())
    raise ValueError(f"{path}: no subject, path or dicom column found (columns: {list(df.columns)[:20]})")


def extract_benchmark(files: Iterable[str | Path], rules: Mapping, dicom_to_subject: Mapping[str, str] | None = None
                      ) -> tuple[set[str], int]:
    """Union of the subject ids of several files of one benchmark, and the total of unresolved rows."""
    ids, unresolved = set(), 0
    for f in files:
        if not Path(f).exists():
            raise FileNotFoundError(f"benchmark file missing: {f}")
        s, u = subjects_from_file(f, rules["subject_columns"], rules["path_columns"], rules["dicom_columns"],
                                  dicom_to_subject)
        if u:
            log.warning("%s: %d rows with no resolvable subject", f, u)
        ids |= s
        unresolved += u
    return ids, unresolved


def write_list(ids: Iterable[str], path: str | Path) -> None:
    """One raw subject_id per line, sorted (the format t1a2_build_split.py reads)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(f"{i}\n" for i in sorted(ids)))
