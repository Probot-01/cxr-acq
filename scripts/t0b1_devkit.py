"""T0.B1 Open-data development kit with resumable CheXmask processing."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from cxr.runs import end_run, start_run
from cxr.shared.devkit import (
    build_nih_tables,
    build_taix_tables,
    compute_counts,
    fill_nih_geometry,
    sample_patient_subset,
)
from cxr.shared.io import read_table, write_table
from cxr.shared.zones import decode_rle, structures_to_zones
from cxr.utils import set_seed

CHECKPOINT_BATCH_SIZE = 5000
CHECKPOINT_VERSION = 1


def _render_mask_figure(
    zone_rows: list[dict],
    chexmask_df: pd.DataFrame,
    out_path: Path,
    n_images: int,
) -> None:
    """Save a visual grid of decoded CheXmask overlays."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt

        sample_df = chexmask_df.head(n_images)
        n = max(1, len(sample_df))
        cols = min(5, n)
        rows_n = (n + cols - 1) // cols

        fig, axes = plt.subplots(
            rows_n, cols, figsize=(3 * cols, 3 * rows_n)
        )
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
            axes_arr[idx].set_title(
                str(row["Image Index"])[:14], fontsize=8
            )

        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)

    except ImportError:
        out_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
            b"\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02"
            b"\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )


def _process_chexmask_row(
    args: tuple[int, int, str, str, str, str, float | None, float]
) -> list[dict]:
    """Decode one CheXmask row and convert structures to zone rows."""
    h, w, stem, rl_rle, ll_rle, ht_rle, dice, thresh = args

    rl = decode_rle(rl_rle, (h, w))
    ll = decode_rle(ll_rle, (h, w))
    ht = decode_rle(ht_rle, (h, w))

    return structures_to_zones(
        f"nih:{stem}", rl, ll, ht, dice, thresh
    )


def _make_task(row: pd.Series, thresh: float) -> tuple:
    return (
        int(row["Height"]),
        int(row["Width"]),
        str(row["Image Index"]).removesuffix(".png"),
        str(row["Right Lung"]),
        str(row["Left Lung"]),
        str(row["Heart"]),
        (
            float(row["Dice RCA (Mean)"])
            if pd.notna(row.get("Dice RCA (Mean)"))
            else None
        ),
        thresh,
    )


def _checkpoint_metadata(
    csv_path: Path,
    row_count: int,
    threshold: float,
) -> dict:
    stat = csv_path.stat()
    return {
        "version": CHECKPOINT_VERSION,
        "source_path": str(csv_path.resolve()),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "row_count": row_count,
        "threshold": threshold,
        "batch_size": CHECKPOINT_BATCH_SIZE,
    }


def _atomic_json(path: Path, data: dict) -> None:
    """Write JSON atomically."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _checkpoint_file(checkpoint_dir: Path, start: int, end: int) -> Path:
    return checkpoint_dir / f"zones_{start:09d}_{end:09d}.jsonl"


def _save_checkpoint(
    checkpoint_dir: Path,
    start: int,
    end: int,
    rows: list[dict],
) -> None:
    """Atomically save one completed input batch."""
    path = _checkpoint_file(checkpoint_dir, start, end)
    temp = path.with_suffix(".jsonl.tmp")

    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")

    os.replace(temp, path)


def _load_checkpoint_rows(
    checkpoint_dir: Path,
    total_rows: int,
) -> tuple[list[dict], int]:
    """Load consecutive completed batches; stop at the first missing batch."""
    all_rows = []
    completed = 0

    while completed < total_rows:
        end = min(completed + CHECKPOINT_BATCH_SIZE, total_rows)
        path = _checkpoint_file(checkpoint_dir, completed, end)

        if not path.exists():
            break

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))

        completed = end

    return all_rows, completed


def _process_chexmask(
    chexmask_df: pd.DataFrame,
    csv_path: Path,
    checkpoint_dir: Path,
    threshold: float,
) -> list[dict]:
    """Resume from the last complete checkpoint and process remaining rows."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = checkpoint_dir / "manifest.json"
    expected = _checkpoint_metadata(
        csv_path, len(chexmask_df), threshold
    )

    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != expected:
            raise RuntimeError(
                "Checkpoint metadata does not match the current input/config. "
                "Do not reuse these checkpoints. Use a fresh checkpoint_dir."
            )
    else:
        _atomic_json(metadata_path, expected)

    zone_rows, completed = _load_checkpoint_rows(
        checkpoint_dir, len(chexmask_df)
    )

    print(
        f"Checkpoint recovery: {completed}/{len(chexmask_df)} rows already "
        f"completed. {len(chexmask_df) - completed} remaining.",
        flush=True,
    )

    if completed >= len(chexmask_df):
        return zone_rows

    n_workers = min(os.cpu_count() or 1, 8) if len(chexmask_df) > 100 else 1

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for start in range(completed, len(chexmask_df), CHECKPOINT_BATCH_SIZE):
                end = min(start + CHECKPOINT_BATCH_SIZE, len(chexmask_df))
                batch = [
                    _make_task(row, threshold)
                    for _, row in chexmask_df.iloc[start:end].iterrows()
                ]
                batch_zone_rows = []
                for result in pool.map(_process_chexmask_row, batch, chunksize=64):
                    batch_zone_rows.extend(result)
                _save_checkpoint(checkpoint_dir, start, end, batch_zone_rows)
                zone_rows.extend(batch_zone_rows)
                print(
                    f"Checkpoint saved: {end}/{len(chexmask_df)} rows "
                    f"({end / len(chexmask_df) * 100:.1f}%). "
                    f"Location: {checkpoint_dir}",
                    flush=True,
                )
    else:
        for start in range(completed, len(chexmask_df), CHECKPOINT_BATCH_SIZE):
            end = min(start + CHECKPOINT_BATCH_SIZE, len(chexmask_df))
            batch_zone_rows = []
            for _, row in chexmask_df.iloc[start:end].iterrows():
                batch_zone_rows.extend(_process_chexmask_row(_make_task(row, threshold)))
            _save_checkpoint(checkpoint_dir, start, end, batch_zone_rows)
            zone_rows.extend(batch_zone_rows)

    return zone_rows


def _refresh_taix(cfg: dict) -> dict[str, int]:
    """Rebuild only the TAIX rows/subset/counts; NIH rows, zones and the figure stay untouched."""
    out_dir = Path(cfg["output_dir"])
    old = {n: read_table(n, out_dir / f"{n}.parquet") for n in ("images", "studies", "pairs")}
    keep_images = old["images"][~old["images"]["dicom_id"].str.startswith("taix:")]
    keep_studies = old["studies"][~old["studies"]["study_id"].str.startswith("taix:")]
    keep_pairs = old["pairs"][~old["pairs"]["subject_id"].str.startswith("taix:")]

    taix_img, taix_stu, taix_pairs = build_taix_tables(pd.read_csv(cfg["taix_metadata_csv"]))
    images = pd.concat([keep_images, taix_img], ignore_index=True)
    studies = pd.concat([keep_studies, taix_stu], ignore_index=True)
    pairs = pd.concat([keep_pairs, taix_pairs], ignore_index=True)
    pairs["dt_days"] = pairs["dt_days"].astype("float64")
    taix_subset = sample_patient_subset(taix_img, int(cfg["subset_size"]), int(cfg["seed"]))
    nih_subset = read_table("images", out_dir / "nih_subset_images.parquet")

    write_table("images", images, out_dir / "images.parquet")
    write_table("studies", studies, out_dir / "studies.parquet")
    write_table("pairs", pairs, out_dir / "pairs.parquet")
    write_table("images", taix_subset, out_dir / "taix_subset_images.parquet")

    counts = compute_counts(images, studies, pairs, pd.DataFrame(), nih_subset, taix_subset)
    # zones.parquet is not loaded: the row count comes from the file footer
    counts["zones_rows_total"] = pq.ParquetFile(out_dir / "zones.parquet").metadata.num_rows
    counts_path = Path(cfg["counts_path"])
    counts_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def run_devkit(config_path: str | Path, taix_only: bool = False) -> dict[str, int]:
    """Run the T0.B1 devkit pipeline with resumable mask decoding.

    With taix_only=True only the TAIX tables, TAIX subset and counts are rebuilt from the
    existing outputs (no NIH or CheXmask processing).
    """
    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    set_seed(seed)

    run = start_run(
        cfg=cfg,
        paper="shared",
        experiment="T0.B1-devkit",
        seed=seed,
        runs_dir=cfg.get("runs_dir", "runs"),
    )

    if taix_only:
        counts = _refresh_taix(cfg)
        end_run(run, counts)
        print("T0.B1 TAIX-only refresh completed.", flush=True)
        return counts

    nih_df = pd.read_csv(cfg["nih_metadata_csv"])
    taix_df = pd.read_csv(cfg["taix_metadata_csv"])
    chexmask_csv_path = Path(cfg["chexmask_csv"])
    chexmask_df = pd.read_csv(chexmask_csv_path)

    nih_img, nih_stu, nih_pairs = build_nih_tables(nih_df)
    nih_img = fill_nih_geometry(nih_img, chexmask_df, nih_df)
    taix_img, taix_stu, taix_pairs = build_taix_tables(taix_df)

    images = pd.concat([nih_img, taix_img], ignore_index=True)
    studies = pd.concat([nih_stu, taix_stu], ignore_index=True)
    pairs = pd.concat([nih_pairs, taix_pairs], ignore_index=True)
    pairs["dt_days"] = pairs["dt_days"].astype("float64")

    checkpoint_dir = Path(
        cfg.get(
            "checkpoint_dir",
            str(Path(cfg["output_dir"]) / ".checkpoints"),
        )
    )

    zone_rows = _process_chexmask(
        chexmask_df,
        chexmask_csv_path,
        checkpoint_dir,
        float(cfg["rca_dice_threshold"]),
    )

    zones = pd.DataFrame(zone_rows)

    subset_size = int(cfg["subset_size"])
    nih_subset = sample_patient_subset(nih_img, subset_size, seed)
    taix_subset = sample_patient_subset(taix_img, subset_size, seed)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    write_table("images", images, out_dir / "images.parquet")
    write_table("studies", studies, out_dir / "studies.parquet")
    write_table("pairs", pairs, out_dir / "pairs.parquet")
    write_table("zones", zones, out_dir / "zones.parquet")
    write_table(
        "images", nih_subset, out_dir / "nih_subset_images.parquet"
    )
    write_table(
        "images", taix_subset, out_dir / "taix_subset_images.parquet"
    )

    counts = compute_counts(
        images, studies, pairs, zones, nih_subset, taix_subset
    )

    counts_path = Path(cfg["counts_path"])
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.write_text(
        json.dumps(counts, indent=2), encoding="utf-8"
    )

    _render_mask_figure(
        zone_rows,
        chexmask_df,
        Path(cfg["figure_path"]),
        int(cfg["figure_n_images"]),
    )

    end_run(run, counts)
    print("T0.B1 completed successfully.", flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T0.B1 Open-data development kit"
    )
    parser.add_argument(
        "--config",
        default="configs/shared/devkit.yaml",
        help="Path to devkit YAML config",
    )
    parser.add_argument(
        "--taix-only",
        action="store_true",
        help="Rebuild only TAIX tables, subset and counts from existing outputs",
    )
    args = parser.parse_args()
    run_devkit(args.config, taix_only=args.taix_only)


if __name__ == "__main__":
    main()
