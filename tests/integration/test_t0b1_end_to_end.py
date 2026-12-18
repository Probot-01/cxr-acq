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


def test_t0b1_end_to_end_synthetic(tmp_path: Path) -> None:
    nih_csv = tmp_path / "Data_Entry_2017.csv"
    pd.DataFrame(
        [
            {"Image Index": "00000001_000.png", "Patient ID": 1, "Follow-up #": 0, "View Position": "PA"},
            {"Image Index": "00000001_001.png", "Patient ID": 1, "Follow-up #": 1, "View Position": "AP"},
        ]
    ).to_csv(nih_csv, index=False)

    taix_csv = tmp_path / "taix_meta.csv"
    pd.DataFrame(
        [{"image_id": "tx1", "patient_id": "p1", "study_id": "s1", "view": "PA"}]
    ).to_csv(taix_csv, index=False)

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

