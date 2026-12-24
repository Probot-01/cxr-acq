"""T1.A1 step 2: read patient posture from MIMIC-CXR DICOM headers (headers only, no pixels).

Usage: python scripts/t1a1_read_posture.py [--config configs/shared/manifest.yaml]
Reads every ``*.dcm`` under ``dicom_root`` (MIMIC-CXR layout files/pXX/p<subject>/s<study>/<dicom_id>.dcm) and
writes ``posture_csv`` (dicom_id, posture_raw), the input of t1a1_build_manifest.py. Also writes
reports/tables/p1_posture_codes.csv (every raw code, its count and its mapping) and a run record.
Run this on the approved machine only; nothing it writes goes into git.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from cxr.runs import end_run, start_run
from cxr.shared import manifest as mf


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(config).read_text())
    run = start_run(cfg, "shared", "T1.A1-posture", 0)
    try:
        files = mf.list_dicom_files(cfg["dicom_root"])
        if files.empty:
            raise FileNotFoundError(f"no .dcm files under {cfg['dicom_root']}")
        dup = files["dicom_id"].duplicated()
        if dup.any():
            raise ValueError(f"{int(dup.sum())} dicom_id values appear in more than one file")
        table, n_failed = mf.posture_table(files)
        out = Path(cfg["posture_csv"])
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        pmap = cfg.get("posture_map") or {}
        raw = table["posture_raw"].str.strip()
        codes = raw[raw != ""].value_counts().rename_axis("posture_raw").reset_index(name="n")
        codes["maps_to"] = codes["posture_raw"].str.lower().map(pmap).fillna("unknown (unmapped)")
        tables = Path("reports/tables")
        tables.mkdir(parents=True, exist_ok=True)
        codes.to_csv(tables / "p1_posture_codes.csv", index=False)
        unmapped = mf.unmapped_posture_codes(table["posture_raw"], pmap)
        if len(unmapped):
            logging.warning("unmapped posture codes (become unknown): %s", unmapped.head(20).to_dict())
        metrics = {"dicom files": len(table), "unreadable files": n_failed,
                   "files without posture code": int((raw == "").sum()) - n_failed,
                   "distinct posture codes": len(codes), "files with unmapped code": int(unmapped.sum())}
        end_run(run, metrics)
        print(pd.Series(metrics).to_string())
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/manifest.yaml")
    main(ap.parse_args().config)
