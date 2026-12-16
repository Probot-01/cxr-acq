"""T1.A1: build C01-C04 from MIMIC-CXR-JPG metadata (or a dev-kit table in the same format).

Usage: python scripts/t1a1_build_manifest.py [--config configs/shared/manifest.yaml]
Writes data/processed/manifest/{images,studies,pairs,retakes}.parquet, reports/tables/p1_counts.csv,
reports/tables/retake_minutes_hist.csv (+ .png if matplotlib is installed) and a run record.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.runs import end_run, start_run
from cxr.shared import manifest as mf
from cxr.shared.io import write_table


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(config).read_text())
    run = start_run(cfg, "shared", "T1.A1", 0)
    try:
        meta = pd.read_csv(cfg["metadata_csv"], dtype={"dicom_id": str, "subject_id": str, "study_id": str})
        post_path = cfg.get("posture_csv")
        posture = pd.read_csv(post_path, dtype=str) if post_path and Path(post_path).exists() else None
        if posture is None:
            logging.warning("no posture table found; posture set to unknown for all images")
        images = mf.build_images(meta, cfg["source"], posture, cfg.get("posture_map"))
        studies = mf.build_studies(images, cfg.get("report_root"))
        pairs = mf.build_pairs(images, studies)
        retakes = mf.build_retakes(images, cfg["retake_max_minutes"])
        out = Path(cfg["out_dir"])
        write_table("images", images.drop(columns="_secs"), out / "images.parquet")
        write_table("studies", studies, out / "studies.parquet")
        write_table("pairs", pairs, out / "pairs.parquet")
        write_table("retakes", retakes, out / "retakes.parquet")
        tables = Path("reports/tables")
        tables.mkdir(parents=True, exist_ok=True)
        cnt = mf.counts(images, studies, pairs, retakes)
        cnt.to_csv(tables / "p1_counts.csv", index=False)
        # within-study time differences: is 60 minutes a natural cut? (decision goes to DECISIONS.md)
        dm = retakes["dt_minutes"].dropna()
        edges = np.arange(0, 24 * 60 + 15, 15)
        hist, _ = np.histogram(dm.clip(upper=edges[-1] - 1), bins=edges)
        pd.DataFrame({"from_min": edges[:-1], "to_min": edges[1:], "n": hist}).to_csv(
            tables / "retake_minutes_hist.csv", index=False)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(dm.clip(upper=480), bins=64)
            ax.axvline(cfg["retake_max_minutes"], ls="--")
            ax.set_xlabel("minutes between frontal images in one study (clipped at 480)")
            ax.set_ylabel("retake pairs")
            fig.tight_layout()
            Path("reports/figures").mkdir(parents=True, exist_ok=True)
            fig.savefig("reports/figures/retake_minutes.png", dpi=150)
        except ImportError:
            logging.info("matplotlib not installed; histogram written as CSV only")
        end_run(run, dict(zip(cnt["quantity"], cnt["count"], strict=True)))
        print(cnt.to_string(index=False))
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/manifest.yaml")
    main(ap.parse_args().config)
