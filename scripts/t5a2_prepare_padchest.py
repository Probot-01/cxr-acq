"""T5.A2: prepare PadChest consecutive-study pairs for E2.4 (documented in docs/datasets.md).

Reads the PadChest label CSV (column names set in the config), keeps frontal images with a
known projection, orders each patient's studies by StudyDate, and forms consecutive pairs.
A pair is "unchanged" when the current study's label list contains the label "unchanged".
Patients are split by a salted hash into a recalibration part (label-free recalibration,
the only thing ever fitted on PadChest) and an evaluation part; no patient is in both.

Nothing is fitted here. Output Parquet columns: pair_id, subject_id, prior_study, current_study,
prior_image, current_image, dt_days, p0, p1, stratum, unchanged, method_label, role.

Usage: python scripts/t5a2_prepare_padchest.py --config configs/paper2/t5a2_padchest.yaml
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import logging
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.runs import end_run, start_run


class Columns(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str = "ImageID"
    study: str = "StudyID"
    patient: str = "PatientID"
    date: str = "StudyDate_DICOM"
    projection: str = "Projection"
    labels: str = "Labels"
    method_label: str = "MethodLabel"


class PadChestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    csv: str
    columns: Columns = Columns()
    projection_map: dict[str, str]  # PadChest projection value -> stratum name; others are dropped
    unchanged_label: str = "unchanged"
    recal_fraction: float = Field(ge=0, le=1)
    salt: str
    out: str = "data/processed/padchest_pairs.parquet"
    counts_out: str = "reports/tables/padchest_pair_counts.csv"


def parse_labels(x) -> set[str]:
    """PadChest stores labels as a Python-list string, e.g. "['unchanged', 'cardiomegaly']"."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return set()
    if isinstance(x, list | tuple | set):
        items = x
    else:
        try:
            items = ast.literal_eval(str(x))
        except (ValueError, SyntaxError):
            items = str(x).strip("[]").split(",")
        if isinstance(items, str):
            items = [items]
    return {str(i).strip().strip("'\"").strip().lower() for i in items if str(i).strip()}


def role_of(patient: str, salt: str, recal_fraction: float) -> str:
    b = int(hashlib.sha256((salt + str(patient)).encode()).hexdigest(), 16) % 10_000
    return "recal" if b < round(recal_fraction * 10_000) else "eval"


def build_pairs(df: pd.DataFrame, cfg: PadChestConfig) -> pd.DataFrame:
    """Consecutive frontal-study pairs per patient (one image per study: first ImageID in sort order)."""
    c = cfg.columns
    d = df[[c.image, c.study, c.patient, c.date, c.projection, c.labels]
           + ([c.method_label] if c.method_label in df.columns else [])].copy()
    d = d[d[c.projection].isin(cfg.projection_map)]
    d["date"] = pd.to_datetime(d[c.date].astype(str), format="%Y%m%d", errors="coerce")
    d = d.dropna(subset=["date"])
    d = d.sort_values([c.patient, "date", c.study, c.image]).drop_duplicates(c.study, keep="first")
    rows = []
    for pat, g in d.groupby(c.patient, sort=True):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            a, b = g.iloc[i - 1], g.iloc[i]
            if a["date"] == b["date"]:
                continue  # same-day studies have no order; not a temporal pair
            p0, p1 = cfg.projection_map[a[c.projection]], cfg.projection_map[b[c.projection]]
            rows.append({
                "pair_id": f"padchest:{a[c.study]}>{b[c.study]}", "subject_id": f"padchest:{pat}",
                "prior_study": f"padchest:{a[c.study]}", "current_study": f"padchest:{b[c.study]}",
                "prior_image": f"padchest:{a[c.image]}", "current_image": f"padchest:{b[c.image]}",
                "dt_days": float((b["date"] - a["date"]).days), "p0": p0, "p1": p1, "stratum": f"{p0}>{p1}",
                "unchanged": cfg.unchanged_label in parse_labels(b[c.labels]),
                "method_label": str(b[c.method_label]) if c.method_label in g.columns else None,
                "role": role_of(pat, cfg.salt, cfg.recal_fraction),
            })
    cols = ["pair_id", "subject_id", "prior_study", "current_study", "prior_image", "current_image", "dt_days",
            "p0", "p1", "stratum", "unchanged", "method_label", "role"]
    return pd.DataFrame(rows, columns=cols)


def main(config: str) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = PadChestConfig.model_validate(yaml.safe_load(Path(config).read_text()))
    run = start_run(cfg.model_dump(), "p2", "T5.A2-padchest", 0)
    try:
        pairs = build_pairs(pd.read_csv(cfg.csv, low_memory=False), cfg)
        Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(cfg.out, index=False)
        counts = (pairs.groupby(["role", "stratum", "unchanged"]).size().rename("pairs").reset_index())
        Path(cfg.counts_out).parent.mkdir(parents=True, exist_ok=True)
        counts.to_csv(cfg.counts_out, index=False)
        end_run(run, {"pairs": len(pairs), "unchanged_pairs": int(pairs["unchanged"].sum()),
                      "patients": int(pairs["subject_id"].nunique())})
        print(counts.to_string(index=False))
        return pairs
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t5a2_padchest.yaml")
    main(ap.parse_args().config)
