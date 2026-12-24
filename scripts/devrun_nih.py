"""Open-data first run on real NIH ChestX-ray14 pixels (dev kit, CPU).

Uses KVS's T0.B1 converters (``devkit.py``, ``zones.py`` on branch t0-b1-devkit, loaded by file path
from a checkout given with --devkit-src) and this branch's contracts, split and T2.A1 code.

  1. C01-C03 for all of NIH from Data_Entry_2017_v2020.csv (build_nih_tables).
  2. A 2,000-image whole-patient subset among patients whose images are all in images_001.zip
     (the first of 12 NIH archives; it holds 4,999 images), seed 0. Its PNGs are extracted.
  3. CheXmask v1.0.0 rows of the subset -> C07 zones (rca_dice threshold 0.7).
  4. C05 split of the subset patients with configs/shared/split.yaml (no benchmark moves).
  5. Overlay of the CheXmask lungs and heart on 20 real X-rays: reports/figures/devrun_nih_overlay.png.
Then run T2.A1 on it:  py -3.13 scripts/t2a1_acquisition.py --config configs/devrun/nih_acquisition.yaml

Usage: py -3.13 scripts/devrun_nih.py [--devkit-src ../xray-devkit/src]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.shared.io import write_table
from cxr.shared.split import assign_split

RAW = Path("data/raw")
OUT = Path("data/interim/nih")
DEV = Path("data/processed/devrun_nih")
ZIP = RAW / "nih/images_001.zip"
META = RAW / "nih/Data_Entry_2017_v2020.csv"
CHEXMASK = RAW / "chexmask_v1/ChestX-Ray8.csv"  # HF mirror ming0100/chexmask of PhysioNet v1.0.0
SEED, N_SUBSET, RCA_MIN, N_FIG = 0, 2000, 0.7, 20


def load(name: str, src: Path):
    spec = importlib.util.spec_from_file_location(f"kvs_{name}", src / "cxr/shared" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def overlay(zones_src: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for ax, (stem, rl, ll, ht) in zip(axes.ravel(), zones_src, strict=False):
        img = np.asarray(Image.open(OUT / "images" / f"{stem}.png").convert("L"))
        ax.imshow(img, cmap="gray")
        for m, c in ((rl, "tab:red"), (ll, "tab:blue"), (ht, "tab:green")):
            ax.contour(m, levels=[0.5], colors=c, linewidths=1)
        ax.set_title(stem, fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(zones_src):]:
        ax.axis("off")
    fig.suptitle("CheXmask v1.0.0 on NIH ChestX-ray14 (red right lung, blue left lung, green heart)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devkit-src", default="../xray-devkit/src", type=Path)
    a = ap.parse_args()
    devkit, zones = load("devkit", a.devkit_src), load("zones", a.devkit_src)
    OUT.mkdir(parents=True, exist_ok=True)
    DEV.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(META)
    img, stu, pairs = devkit.build_nih_tables(meta)
    pairs["dt_days"] = pairs["dt_days"].astype("float64")

    z = zipfile.ZipFile(ZIP)
    members = {Path(n).stem: n for n in z.namelist() if n.startswith("images/") and n.endswith(".png")}
    stem = img["dicom_id"].str.removeprefix("nih:")
    full = img.assign(_in=stem.isin(members)).groupby("subject_id")["_in"].all()
    cand = img[img["subject_id"].isin(full[full].index)]
    sub = devkit.sample_patient_subset(cand, N_SUBSET, SEED)
    keep = set(sub["dicom_id"])
    stems = sorted(s.removeprefix("nih:") for s in keep)
    (OUT / "images").mkdir(exist_ok=True)
    for s in stems:
        dst = OUT / "images" / f"{s}.png"
        if not dst.exists():
            dst.write_bytes(z.read(members[s]))

    cols = ["Image Index", "Height", "Width", "Right Lung", "Left Lung", "Heart", "Dice RCA (Mean)"]
    cm = pd.concat(c[c["Image Index"].str.removesuffix(".png").isin(stems)]
                   for c in pd.read_csv(CHEXMASK, usecols=cols, chunksize=5000))
    rows, fig_src = [], []
    for _, r in cm.iterrows():
        h, w, s = int(r["Height"]), int(r["Width"]), r["Image Index"].removesuffix(".png")
        rl, ll, ht = (zones.decode_rle(str(r[k]), (h, w)) for k in ("Right Lung", "Left Lung", "Heart"))
        dice = float(r["Dice RCA (Mean)"]) if pd.notna(r["Dice RCA (Mean)"]) else None
        rows += zones.structures_to_zones(f"nih:{s}", rl, ll, ht, dice, RCA_MIN)
        if len(fig_src) < N_FIG:
            fig_src.append((s, rl, ll, ht))
    zt = pd.DataFrame(rows)

    # KVS's C01 leaves rows = cols = 0 for NIH; T2.A1 needs the image size the masks are coded at.
    hw = cm.assign(dicom_id="nih:" + cm["Image Index"].str.removesuffix(".png")).set_index("dicom_id")
    sub_img = img[img["dicom_id"].isin(keep)].copy()
    sub_img["rows"] = sub_img["dicom_id"].map(hw["Height"]).astype(sub_img["rows"].dtype)
    sub_img["cols"] = sub_img["dicom_id"].map(hw["Width"]).astype(sub_img["cols"].dtype)
    # NIH resized every original to 1024 x 1024, so a pixel is no longer square (AP originals are
    # mostly landscape, width/height about 1.22). pixel_aspect = physical pixel height / width.
    m = meta.assign(dicom_id="nih:" + meta["Image Index"].str.removesuffix(".png")).set_index("dicom_id")
    # physical height / width of the whole original film, then per pixel of the resized image
    film = (m["Height]"] * m["y]"]) / (m["OriginalImage[Width"] * m["OriginalImagePixelSpacing[x"])
    sub_img["pixel_aspect"] = sub_img["dicom_id"].map(film).astype(float) * (
        sub_img["cols"] / sub_img["rows"]).astype(float)
    sub_stu = stu[stu["study_id"].isin(sub_img["study_id"])]
    sub_pairs = pairs[pairs["subject_id"].isin(sub_img["subject_id"])]
    split_cfg = yaml.safe_load(Path("configs/shared/split.yaml").read_text())
    split = assign_split(sub_img["subject_id"], split_cfg["salt"],
                         {k: tuple(v) for k, v in split_cfg["buckets"].items()})
    write_table("images", sub_img, DEV / "images.parquet")
    write_table("studies", sub_stu, DEV / "studies.parquet")
    write_table("pairs", sub_pairs, DEV / "pairs.parquet")
    write_table("zones", zt, DEV / "zones.parquet")
    write_table("split", split, DEV / "split.parquet")
    overlay(fig_src, Path("reports/figures/devrun_nih_overlay.png"))

    counts = {"nih_images_all": len(img), "archive_images": len(members), "subset_images": len(sub_img),
              "subset_patients": int(sub_img["subject_id"].nunique()), "subset_pairs": len(sub_pairs),
              "chexmask_rows_found": len(cm), "zone_rows": len(zt),
              "quality_ok_images": int(zt.groupby("dicom_id")["quality_ok"].all().sum()),
              "views": sub_img["view"].value_counts().to_dict(),
              "split": split["split"].value_counts().to_dict()}
    Path("reports/tables/devrun_nih_counts.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
