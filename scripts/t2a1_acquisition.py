"""T2.A1: acquisition descriptors S5 for every frontal image -> C10.

Usage: python scripts/t2a1_acquisition.py [--config configs/shared/acquisition.yaml]

Reads C01 images and C07 zones (T2.B1), computes g_insp, g_rot, lung_ratio, lung_area and rca per
image, fits the OOD bounds on fit images, writes C10, a distribution table and figure by view and
posture, the count of images without descriptors by reason, and (if C06 exists) the AUROC of each
descriptor for each finding's label. Prints the AP-vs-PA inspiration check of the acceptance criteria.
Test patients are left out unless ``include_test: true`` and CXR_UNLOCK_TEST is set.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.acquisition import (
    DESCRIPTORS,
    AcqSettings,
    ap_vs_pa_inspiration,
    apply_ood,
    descriptors_from_zones,
    distribution_table,
    fit_ood_bounds,
    label_auroc,
    to_c10,
)
from cxr.shared.io import read_table, split_hash, write_table
from cxr.utils import set_seed

log = logging.getLogger("t2a1")


class AcqConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("shared", pattern="^(p1|p2|shared)$")
    experiment: str = "T2.A1"
    images: str
    zones: str
    split: str
    labels: str | None = None
    stable_pairs: str | None = None
    pairs: str | None = None
    retakes: str | None = None
    frontal_only: bool = True
    include_test: bool = False
    settings: AcqSettings = AcqSettings()
    label_auc_min_per_class: int = Field(20, ge=1)
    label_auc_warn: float = Field(0.65, gt=0.5, le=1)
    out: str
    out_bounds: str
    out_distribution: str
    out_reasons: str
    out_label_auroc: str
    fig: str | None = None


def figure(acq: pd.DataFrame, path: str) -> Path | None:
    """Box plots of each descriptor by view and posture (one panel per descriptor)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: figure skipped")
        return None
    a = acq.assign(group=acq["view"] + "/" + acq["posture"])
    groups = sorted(a["group"].unique())
    fig, axes = plt.subplots(1, len(DESCRIPTORS), figsize=(3.2 * len(DESCRIPTORS), 3.4), squeeze=False)
    for ax, c in zip(axes[0], DESCRIPTORS, strict=True):
        data = [pd.to_numeric(a.loc[a["group"] == g, c], errors="coerce").dropna() for g in groups]
        keep = [i for i, d in enumerate(data) if len(d)]
        if keep:
            ax.boxplot([data[i] for i in keep], showfliers=False)
            ax.set_xticks(range(1, len(keep) + 1), [groups[i] for i in keep], rotation=45, ha="right")
        ax.set_title(c)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def stable_films(cfg: AcqConfig, split_df: pd.DataFrame, h: str) -> set[str] | None:
    """dicom_ids of the films of C11 pairs (C2 via C03, C1 via C04), or None if not configured."""
    if not cfg.stable_pairs:
        return None
    stable = read_table("stable_pairs", cfg.stable_pairs, current_split_hash=h)
    ids: set[str] = set()
    if cfg.pairs:
        p = read_table("pairs", cfg.pairs, split_df=split_df)
        p = p[p["pair_id"].isin(set(stable.loc[stable["population"] == "C2", "pair_id"]))]
        ids |= set(p["prior_dicom"]) | set(p["current_dicom"])
    if cfg.retakes:
        r = read_table("retakes", cfg.retakes)
        r = r[r["retake_id"].isin(set(stable.loc[stable["population"] == "C1", "pair_id"]))]
        ids |= set(r["dicom_a"]) | set(r["dicom_b"])
    return ids


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, AcqConfig)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h)
    try:
        images = read_table("images", cfg.images, split_df=split_df, allow_test=cfg.include_test)
        if cfg.frontal_only:
            images = images[images["is_frontal"]].reset_index(drop=True)
        zones = read_table("zones", cfg.zones)
        zones = zones[zones["dicom_id"].isin(set(images["dicom_id"]))]
        desc = descriptors_from_zones(zones, images, cfg.settings)
        fit_subj = set(split_df.loc[split_df["split"] == "fit", "subject_id"])
        fit_ids = images.loc[images["subject_id"].isin(fit_subj), "dicom_id"]
        bounds = fit_ood_bounds(desc, fit_ids, cfg.settings)
        desc = apply_ood(desc, bounds)
        acq = to_c10(desc)
        write_table("acq", acq, cfg.out)
        for p in (cfg.out_bounds, cfg.out_distribution, cfg.out_reasons, cfg.out_label_auroc):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"descriptor": c, "lo": lo, "hi": hi} for c, (lo, hi) in bounds.items()]).to_csv(
            cfg.out_bounds, index=False)
        distribution_table(acq).to_csv(cfg.out_distribution, index=False)
        reasons = desc["reason"].fillna("ok").value_counts().rename_axis("reason").reset_index(name="n_images")
        reasons.to_csv(cfg.out_reasons, index=False)
        check = ap_vs_pa_inspiration(acq)
        if check["ap_lower"] is False:
            log.warning("AP films do NOT show lower mean g_insp than PA (%s): investigate before use", check)
        metrics = {"n_images": len(acq), "n_with_descriptors": int(desc["reason"].isna().sum()),
                   "ood_rate": float(acq["ood_flag"].mean()) if len(acq) else None,
                   "ood_bounds": bounds, **check}
        if cfg.labels and Path(cfg.labels).exists():
            labels = read_table("labels_n1", cfg.labels, current_split_hash=h)
            films = stable_films(cfg, split_df, h)
            auc = label_auroc(acq, images, labels, films, min_per_class=cfg.label_auc_min_per_class)
            auc["strong"] = (auc["auroc"] - 0.5).abs() > (cfg.label_auc_warn - 0.5)
            auc.to_csv(cfg.out_label_auroc, index=False)
            metrics["n_strong_label_associations"] = int(auc["strong"].sum())
            metrics["label_auroc_restricted_to_stable_films"] = films is not None
        else:
            log.warning("C06 labels not found (%s): descriptor-vs-label AUROC skipped", cfg.labels)
        if cfg.fig:
            p = figure(acq, cfg.fig)
            metrics["figure"] = str(p) if p else None
        end_run(run, metrics)
        print(reasons.to_string(index=False))
        print(check)
        return metrics
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/acquisition.yaml")
    main(ap.parse_args().config)
