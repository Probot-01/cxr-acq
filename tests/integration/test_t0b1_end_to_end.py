"""Integration test for scripts/t0b1_devkit.py on synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.shared.io import read_table
from cxr.shared.zones import encode_rle
from scripts.t0b1_devkit import run_devkit


def _write_inputs(tmp_path: Path, taix_rows: list[dict]) -> Path:
    nih_csv = tmp_path / "Data_Entry_2017.csv"
    pd.DataFrame(
        [
            {"Image Index": "00000001_000.png", "Patient ID": 1, "Follow-up #": 0, "View Position": "PA"},
            {"Image Index": "00000001_001.png", "Patient ID": 1, "Follow-up #": 1, "View Position": "AP"},
        ]
    ).to_csv(nih_csv, index=False)

    taix_csv = tmp_path / "taix_meta.csv"
    pd.DataFrame(taix_rows).to_csv(taix_csv, index=False)

    shape = (40, 40)
    rl = np.zeros(shape, dtype=np.uint8)
    rl[5:35, 5:15] = 1
    ll = np.zeros(shape, dtype=np.uint8)
    ll[5:35, 25:35] = 1
    ht = np.zeros(shape, dtype=np.uint8)
    ht[15:30, 15:25] = 1

    chexmask_csv = tmp_path / "ChestX-Ray8.csv"
    pd.DataFrame(
        [
            {
                "Image Index": "00000001_000.png",
                "Height": 40,
                "Width": 40,
                "Right Lung": encode_rle(rl),
                "Left Lung": encode_rle(ll),
                "Heart": encode_rle(ht),
                "Dice RCA (Mean)": 0.85,
            }
        ]
    ).to_csv(chexmask_csv, index=False)

    out_dir = tmp_path / "processed" / "devkit"
    counts_path = tmp_path / "reports" / "tables" / "devkit_counts.json"
    fig_path = tmp_path / "reports" / "figures" / "devkit_masks.png"
    runs_dir = tmp_path / "runs"

    cfg_path = tmp_path / "devkit.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "seed": 0,
                "nih_metadata_csv": str(nih_csv),
                "taix_metadata_csv": str(taix_csv),
                "chexmask_csv": str(chexmask_csv),
                "output_dir": str(out_dir),
                "counts_path": str(counts_path),
                "figure_path": str(fig_path),
                "runs_dir": str(runs_dir),
                "subset_size": 2,
                "rca_dice_threshold": 0.7,
                "figure_n_images": 1,
            }
        ),
        encoding="utf-8",
    )

    return cfg_path


def test_t0b1_end_to_end_synthetic(tmp_path: Path) -> None:
    cfg_path = _write_inputs(tmp_path, [{"UID": "tx1", "PatientID": "p1", "StudyDate": "2013-05-25"}])
    out_dir = tmp_path / "processed" / "devkit"
    counts_path = tmp_path / "reports" / "tables" / "devkit_counts.json"
    fig_path = tmp_path / "reports" / "figures" / "devkit_masks.png"
    runs_dir = tmp_path / "runs"
    run_devkit(cfg_path)

    images = read_table("images", out_dir / "images.parquet")
    studies = read_table("studies", out_dir / "studies.parquet")
    pairs = read_table("pairs", out_dir / "pairs.parquet")
    zones = read_table("zones", out_dir / "zones.parquet")

    assert len(images) == 3
    assert len(studies) == 3
    assert len(pairs) == 1
    assert len(zones) == 9
    assert counts_path.exists()
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    assert counts["images_total"] == 3
    assert fig_path.exists()
    assert (runs_dir / "registry.csv").exists()


def test_t0b1_taix_only_refresh_leaves_nih_and_zones_untouched(tmp_path: Path) -> None:
    cfg_path = _write_inputs(tmp_path, [{"UID": "tx1", "PatientID": "p1", "StudyDate": "2013-05-25"}])
    out_dir = tmp_path / "processed" / "devkit"
    counts_path = tmp_path / "reports" / "tables" / "devkit_counts.json"
    fig_path = tmp_path / "reports" / "figures" / "devkit_masks.png"
    run_devkit(cfg_path)

    nih_before = read_table("images", out_dir / "images.parquet")
    nih_before = nih_before[nih_before["dicom_id"].str.startswith("nih:")].reset_index(drop=True)
    zones_bytes = (out_dir / "zones.parquet").read_bytes()
    fig_bytes = fig_path.read_bytes()

    # the TAIX CSV now has three images of two patients
    pd.DataFrame(
        [
            {"UID": "tx1", "PatientID": "p1", "StudyDate": "2013-05-25"},
            {"UID": "tx2", "PatientID": "p1", "StudyDate": "2013-06-01"},
            {"UID": "tx3", "PatientID": "p2", "StudyDate": "2014-01-02"},
        ]
    ).to_csv(tmp_path / "taix_meta.csv", index=False)
    counts = run_devkit(cfg_path, taix_only=True)

    images = read_table("images", out_dir / "images.parquet")
    studies = read_table("studies", out_dir / "studies.parquet")
    taix = images[images["dicom_id"].str.startswith("taix:")]
    assert len(taix) == 3 and taix["subject_id"].nunique() == 2
    assert studies["study_id"].str.startswith("taix:").sum() == 3
    nih_after = images[images["dicom_id"].str.startswith("nih:")].reset_index(drop=True)
    assert nih_after.equals(nih_before)
    assert (out_dir / "zones.parquet").read_bytes() == zones_bytes
    assert fig_path.read_bytes() == fig_bytes
    assert counts["images_total"] == 5 and counts["patients_total"] == 3  # 1 NIH + 2 TAIX
    assert counts["zones_rows_total"] == 9
    assert json.loads(counts_path.read_text(encoding="utf-8")) == counts
    sub = read_table("images", out_dir / "taix_subset_images.parquet")
    assert counts["taix_subset_images"] == len(sub)
