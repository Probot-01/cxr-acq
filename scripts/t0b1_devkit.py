"""T0.B1 Open-data development kit CLI: converts NIH, CheXmask, and TAIX-Ray into C01-C03 & C07."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.runs import end_run, start_run
from cxr.shared.devkit import (
    build_nih_tables,
    build_taix_tables,
    compute_counts,
    sample_patient_subset,
)
from cxr.shared.io import write_table
from cxr.shared.zones import decode_rle, structures_to_zones
from cxr.utils import set_seed


def _render_mask_figure(zone_rows: list[dict], chexmask_df: pd.DataFrame, out_path: Path, n_images: int) -> None:
    """Save a visual grid of decoded CheXmask overlays to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        sample_df = chexmask_df.head(n_images)
        n = max(1, len(sample_df))
        cols = min(5, n)
        rows_n = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(3 * cols, 3 * rows_n))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax in axes_arr:
            ax.axis("off")
        for idx, (_, row) in enumerate(sample_df.iterrows()):
            h, w = int(row["Height"]), int(row["Width"])
            rl = decode_rle(str(row["Right Lung"]), (h, w))
            ll = decode_rle(str(row["Left Lung"]), (h, w))
            ht = decode_rle(str(row["Heart"]), (h, w))
            rgb = np.zeros((h, w, 3), dtype=np.float32)
            rgb[..., 0] = rl
            rgb[..., 1] = ll
            rgb[..., 2] = ht
            axes_arr[idx].imshow(rgb)
            axes_arr[idx].set_title(str(row["Image Index"])[:14], fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
    except ImportError:
        # Minimal valid 1x1 PNG fallback if matplotlib is not installed
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )


def run_devkit(config_path: str | Path) -> dict[str, int]:
    """Run the T0.B1 devkit pipeline from a YAML config file."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    run = start_run(
        cfg=cfg,
        paper="shared",
        experiment="T0.B1-devkit",
        seed=seed,
        runs_dir=cfg.get("runs_dir", "runs"),
    )

    nih_df = pd.read_csv(cfg["nih_metadata_csv"])
    taix_df = pd.read_csv(cfg["taix_metadata_csv"])
    chexmask_df = pd.read_csv(cfg["chexmask_csv"])

    nih_img, nih_stu, nih_pairs = build_nih_tables(nih_df)
    taix_img, taix_stu, taix_pairs = build_taix_tables(taix_df)

    images = pd.concat([nih_img, taix_img], ignore_index=True)
    studies = pd.concat([nih_stu, taix_stu], ignore_index=True)
    pairs = pd.concat([nih_pairs, taix_pairs], ignore_index=True)
    pairs["dt_days"] = pairs["dt_days"].astype("float64")

    zone_rows: list[dict] = []
    thresh = float(cfg["rca_dice_threshold"])
    for _, row in chexmask_df.iterrows():
        h, w = int(row["Height"]), int(row["Width"])
        stem = str(row["Image Index"]).removesuffix(".png")
        rl = decode_rle(str(row["Right Lung"]), (h, w))
        ll = decode_rle(str(row["Left Lung"]), (h, w))
        ht = decode_rle(str(row["Heart"]), (h, w))
        dice = float(row["Dice RCA (Mean)"]) if pd.notna(row.get("Dice RCA (Mean)")) else None
        zone_rows.extend(structures_to_zones(f"nih:{stem}", rl, ll, ht, dice, thresh))
    zones = pd.DataFrame(zone_rows)

    subset_size = int(cfg["subset_size"])
    nih_subset = sample_patient_subset(nih_img, subset_size, seed)
    taix_subset = sample_patient_subset(taix_img, subset_size, seed)

    out_dir = Path(cfg["output_dir"])
    write_table("images", images, out_dir / "images.parquet")
    write_table("studies", studies, out_dir / "studies.parquet")
    write_table("pairs", pairs, out_dir / "pairs.parquet")
    write_table("zones", zones, out_dir / "zones.parquet")
    write_table("images", nih_subset, out_dir / "nih_subset_images.parquet")
    write_table("images", taix_subset, out_dir / "taix_subset_images.parquet")

    counts = compute_counts(images, studies, pairs, zones, nih_subset, taix_subset)
    counts_path = Path(cfg["counts_path"])
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    _render_mask_figure(zone_rows, chexmask_df, Path(cfg["figure_path"]), int(cfg["figure_n_images"]))
    end_run(run, counts)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="T0.B1 Open-data development kit")
    parser.add_argument("--config", default="configs/shared/devkit.yaml", help="Path to devkit YAML config")
    args = parser.parse_args()
    run_devkit(args.config)


if __name__ == "__main__":
    main()

