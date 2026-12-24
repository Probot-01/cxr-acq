"""Acquisition descriptors S5 (T2.A1, contract C10).

Per frontal image, from the CheXmask zone masks of C07 (T2.B1) and the view and posture of C01:

* ``g_insp``: mean lung height divided by thoracic width at mid-height (inspiration proxy);
* ``g_rot``: horizontal offset of the heart-mask centroid from the midpoint between the two lungs'
  medial boundaries at mid-height, divided by thoracic width (rotation proxy). Positive means the
  heart centroid lies towards larger image columns (image right);
* ``lung_ratio``: right/left lung width at mid-height (patient right = union of the R* zones);
* ``lung_area``: area of both lungs divided by image area;
* ``rca``: CheXmask reverse-classification-accuracy Dice of the image (C07 ``rca_dice``);
* ``ood_flag``: any descriptor outside the [1st, 99th] percentile of the fit split, or not computable.

Heart size is deliberately not a descriptor (Document 2, S5: it is disease-affected).

Geometry convention. Masks are handled as horizontal segments ``(row, c0, c1)`` with ``c1``
exclusive, so a lung occupying columns 20..79 spans ``[20, 80)`` and has width 60. Working on
segments (straight from the run-length code) avoids decoding full-resolution masks: one image costs
a few thousand segments instead of millions of pixels. The two lungs are told apart by C07 zone
names, not by image side; which boundary is medial is decided from the lungs' centroids, so a
horizontally flipped film gives the same values apart from the sign of ``g_rot``.

Definitions that the plan leaves open (recorded in KNOWN_ISSUES.md):
* mid-height is the middle row of the union of both lungs; widths are averaged over a band of
  ``midband_frac`` of that height, using only rows where both lungs are present;
* lung height is the vertical extent of each lung (bottom row - top row + 1), averaged over the two.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

RIGHT_ZONES = ("RUZ", "RMZ", "RLZ", "RCP")
LEFT_ZONES = ("LUZ", "LMZ", "LLZ", "LCP")
HEART_ZONE = "CS"
DESCRIPTORS = ("g_insp", "g_rot", "lung_ratio", "lung_area", "rca")


class AcqSettings(BaseModel):
    """Thresholds and conventions for the descriptors (configs/shared/acquisition.yaml, ``settings``)."""

    model_config = ConfigDict(extra="forbid")
    rle_base: int = Field(1, ge=0, le=1)          # CheXmask RLE starts are 1-based (get_mask_from_RLE)
    midband_frac: float = Field(0.05, gt=0, le=1)  # band around mid-height, fraction of lung-field height
    require_quality_ok: bool = True                # images with any zone failing quality get no descriptors
    ood_percentiles: tuple[float, float] = (1.0, 99.0)
    ood_columns: list[str] = Field(default_factory=lambda: list(DESCRIPTORS))
    min_fit_images: int = Field(100, ge=1)          # fewer fit images: OOD bounds are not fitted (error)


# ---------------------------------------------------------------------------------------------
# masks as horizontal segments
# ---------------------------------------------------------------------------------------------

def segments_from_rle(rle: str, height: int, width: int, base: int = 1) -> np.ndarray:
    """Decode a row-major run-length code into horizontal segments.

    Inputs: ``rle`` = "start length start length ..." (CheXmask style, starts ``base``-indexed in the
    flattened row-major image); image ``height`` and ``width`` in pixels.
    Output: int64 array (n, 3) of ``(row, c0, c1)`` with ``c1`` exclusive, sorted by row then c0.
    Runs that wrap past the end of a row are split. Raises ValueError on a malformed code or a run
    outside the image.
    """
    vals = np.array(rle.split(), dtype=np.int64) if rle and rle.strip() else np.zeros(0, dtype=np.int64)
    if len(vals) % 2:
        raise ValueError("RLE must have an even number of values (start, length pairs)")
    starts, lengths = vals[0::2] - base, vals[1::2]
    if len(starts) and (starts.min() < 0 or lengths.min() < 0 or (starts + lengths).max() > height * width):
        raise ValueError("RLE run outside the image")
    keep = lengths > 0
    s, e = starts[keep], starts[keep] + lengths[keep]  # [s, e) in flat index
    rows_out, c0_out, c1_out = [], [], []
    while len(s):
        r = s // width
        row_end = (r + 1) * width
        cut = np.minimum(e, row_end)
        rows_out.append(r)
        c0_out.append(s - r * width)
        c1_out.append(cut - r * width)
        more = e > row_end
        s, e = row_end[more], e[more]
    if not rows_out:
        return np.zeros((0, 3), dtype=np.int64)
    seg = np.column_stack([np.concatenate(rows_out), np.concatenate(c0_out), np.concatenate(c1_out)])
    return seg[np.lexsort((seg[:, 1], seg[:, 0]))]


def segments_from_mask(mask: np.ndarray) -> np.ndarray:
    """Horizontal segments ``(row, c0, c1)`` of a 2-D boolean (or 0/non-zero) mask."""
    m = np.asarray(mask) != 0
    pad = np.zeros((m.shape[0], 1), dtype=bool)
    d = np.diff(np.hstack([pad, m, pad]).astype(np.int8), axis=1)
    r0, c0 = np.nonzero(d == 1)
    r1, c1 = np.nonzero(d == -1)  # same row order as starts: both scan row-major
    return np.column_stack([r0, c0, c1]).astype(np.int64).reshape(-1, 3)


def rle_from_mask(mask: np.ndarray, base: int = 1) -> str:
    """Inverse of :func:`segments_from_rle` (row-major, ``base``-indexed starts). Used by tests and fixtures."""
    flat = np.concatenate([[0], (np.asarray(mask) != 0).ravel().astype(np.int8), [0]])
    runs = np.nonzero(flat[1:] != flat[:-1])[0]
    starts, ends = runs[0::2], runs[1::2]
    return " ".join(f"{a + base} {b - a}" for a, b in zip(starts, ends, strict=True))


def _union(segs: Iterable[np.ndarray]) -> np.ndarray:
    """Concatenate segment arrays (zones of one lung do not overlap, so no merging is needed for
    area and extents; per-row min/max are taken later)."""
    parts = [s for s in segs if len(s)]
    return np.concatenate(parts) if parts else np.zeros((0, 3), dtype=np.int64)


def _area(seg: np.ndarray) -> int:
    return int((seg[:, 2] - seg[:, 1]).sum())


def _centroid_col(seg: np.ndarray) -> float:
    """Mean column coordinate (pixel centres at c + 0.5) of the pixels in ``seg``."""
    n = seg[:, 2] - seg[:, 1]
    tot = n.sum()
    if tot == 0:
        return float("nan")
    # sum of (c + 0.5) for c in [c0, c1) = n * (c0 + c1) / 2
    return float((n * (seg[:, 1] + seg[:, 2]) / 2.0).sum() / tot)


def _row_extent(seg: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Per row: leftmost column and rightmost exclusive column."""
    df = pd.DataFrame(seg, columns=["row", "c0", "c1"])
    g = df.groupby("row")
    return g["c0"].min(), g["c1"].max()


# ---------------------------------------------------------------------------------------------
# descriptors of one image
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    """Descriptors of one image (floats; NaN when not computable) and why, if not."""

    g_insp: float
    g_rot: float
    lung_ratio: float
    lung_area: float
    reason: str | None = None


_NAN = float("nan")


def image_geometry(right: np.ndarray, left: np.ndarray, heart: np.ndarray, height: int, width: int,
                   midband_frac: float = 0.05, pixel_aspect: float = 1.0) -> Geometry:
    """Descriptors from the segments of the right lung, left lung and heart of one image.

    Inputs: segment arrays ``(row, c0, c1)`` (see module docstring); image size in pixels;
    ``midband_frac``: height of the mid-height band as a fraction of the lung-field height;
    ``pixel_aspect``: physical height of one pixel divided by its physical width (1 for native
    images; not 1 when an image was resized to a new aspect ratio, as NIH ChestX-ray14 was resized
    to 1024 x 1024). Only ``g_insp`` mixes rows and columns, so only it uses ``pixel_aspect``.
    Output: :class:`Geometry`; all ratios are dimensionless. A missing structure gives NaN for the
    descriptors that need it and a ``reason``.
    """
    if not len(right) or not len(left):
        return Geometry(_NAN, _NAN, _NAN, _NAN, "a lung mask is empty")
    lung_area = (_area(right) + _area(left)) / float(height * width)
    top = min(right[:, 0].min(), left[:, 0].min())
    bottom = max(right[:, 0].max(), left[:, 0].max())
    field_h = bottom - top + 1
    mid = (top + bottom) / 2.0
    half = max(midband_frac * field_h / 2.0, 0.5)
    lo_r, hi_r = int(np.ceil(mid - half)), int(np.floor(mid + half))
    rmin, rmax = _row_extent(right)
    lmin, lmax = _row_extent(left)
    rows = [r for r in range(lo_r, hi_r + 1) if r in rmin.index and r in lmin.index]
    if not rows:
        return Geometry(_NAN, _NAN, _NAN, lung_area, "no mid-height row with both lungs")
    # which side is medial: the lung whose centroid is at smaller columns has its medial edge on its right
    right_is_image_left = _centroid_col(right) < _centroid_col(left)
    rmin, rmax, lmin, lmax = (s.loc[rows].to_numpy(float) for s in (rmin, rmax, lmin, lmax))
    if right_is_image_left:
        outer = lmax - rmin
        med_r, med_l = rmax, lmin
    else:
        outer = rmax - lmin
        med_r, med_l = rmin, lmax
    thor_w = float(outer.mean())
    w_right, w_left = float((rmax - rmin).mean()), float((lmax - lmin).mean())
    h_right = right[:, 0].max() - right[:, 0].min() + 1
    h_left = left[:, 0].max() - left[:, 0].min() + 1
    g_insp = pixel_aspect * ((h_right + h_left) / 2.0) / thor_w
    lung_ratio = w_right / w_left if w_left > 0 else _NAN
    if not len(heart):
        return Geometry(g_insp, _NAN, lung_ratio, lung_area, "heart mask is empty")
    midpoint = float(((med_r + med_l) / 2.0).mean())
    g_rot = (_centroid_col(heart) - midpoint) / thor_w
    return Geometry(float(g_insp), float(g_rot), float(lung_ratio), float(lung_area))


def descriptors_from_zones(zones: pd.DataFrame, images: pd.DataFrame,
                           settings: AcqSettings | None = None) -> pd.DataFrame:
    """Descriptors for every image in ``images`` from its C07 rows.

    Inputs: C07 ``zones`` (dicom_id, zone, rca_dice, quality_ok, mask_rle); C01 ``images``
    (dicom_id, view, posture, rows, cols, and optionally ``pixel_aspect``, see
    :func:`image_geometry`; missing means 1). Masks are at image size (T2.B1 resamples them).
    Output: one row per image with dicom_id, view, posture, the five descriptors and ``reason``
    (null when all descriptors were computed). Images without C07 rows get NaN descriptors and
    reason "no zones"; with ``require_quality_ok`` an image with any zone failing quality gets
    reason "mask quality". ``ood_flag`` is added later by :func:`apply_ood`.
    """
    st = settings or AcqSettings()
    by_img = {k: g for k, g in zones.groupby("dicom_id", sort=False)}
    out = []
    images = images if "pixel_aspect" in images else images.assign(pixel_aspect=1.0)
    cols = ["dicom_id", "view", "posture", "rows", "cols", "pixel_aspect"]
    for row in images[cols].itertuples(index=False):
        rec = {"dicom_id": row.dicom_id, "view": row.view, "posture": row.posture,
               "g_insp": _NAN, "g_rot": _NAN, "lung_ratio": _NAN, "lung_area": _NAN, "rca": _NAN,
               "reason": None}
        g = by_img.get(row.dicom_id)
        if g is None:
            rec["reason"] = "no zones"
            out.append(rec)
            continue
        rca = pd.to_numeric(g["rca_dice"], errors="coerce").dropna()
        rec["rca"] = float(rca.mean()) if len(rca) else _NAN
        if st.require_quality_ok and not bool(g["quality_ok"].all()):
            rec["reason"] = "mask quality"
            out.append(rec)
            continue
        h, w = int(row.rows), int(row.cols)
        seg = {z: segments_from_rle(r, h, w, st.rle_base) for z, r in zip(g["zone"], g["mask_rle"], strict=True)}
        right = _union(seg[z] for z in RIGHT_ZONES if z in seg)
        left = _union(seg[z] for z in LEFT_ZONES if z in seg)
        heart = seg.get(HEART_ZONE, np.zeros((0, 3), dtype=np.int64))
        aspect = float(row.pixel_aspect) if pd.notna(row.pixel_aspect) else 1.0
        geo = image_geometry(right, left, heart, h, w, st.midband_frac, aspect)
        rec.update(g_insp=geo.g_insp, g_rot=geo.g_rot, lung_ratio=geo.lung_ratio, lung_area=geo.lung_area,
                   reason=geo.reason)
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# out-of-distribution flag
# ---------------------------------------------------------------------------------------------

def fit_ood_bounds(desc: pd.DataFrame, fit_ids: Iterable[str], settings: AcqSettings | None = None
                   ) -> dict[str, tuple[float, float]]:
    """Per descriptor, the [p_lo, p_hi] percentiles over images of the fit split.

    Inputs: descriptor table (dicom_id + descriptor columns); dicom_ids of fit images.
    Output: ``{column: (lo, hi)}``. Raises ValueError if fewer than ``min_fit_images`` fit images
    have the column.
    """
    st = settings or AcqSettings()
    fit = desc[desc["dicom_id"].isin(set(fit_ids))]
    lo_p, hi_p = st.ood_percentiles
    bounds = {}
    for c in st.ood_columns:
        v = pd.to_numeric(fit[c], errors="coerce").dropna()
        if len(v) < st.min_fit_images:
            raise ValueError(f"OOD bounds for {c}: only {len(v)} fit images (< min_fit_images={st.min_fit_images})")
        bounds[c] = (float(np.percentile(v, lo_p)), float(np.percentile(v, hi_p)))
    return bounds


def apply_ood(desc: pd.DataFrame, bounds: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """Add ``ood_flag``: True if any bounded descriptor is outside its bounds or missing.

    A missing descriptor counts as OOD, because the image cannot be shown to be in distribution.
    """
    out = desc.copy()
    flag = pd.Series(False, index=out.index)
    for c, (lo, hi) in bounds.items():
        v = pd.to_numeric(out[c], errors="coerce")
        flag |= v.isna() | (v < lo) | (v > hi)
    out["ood_flag"] = flag.astype(bool)
    return out


# ---------------------------------------------------------------------------------------------
# validation summaries
# ---------------------------------------------------------------------------------------------

def distribution_table(acq: pd.DataFrame, columns: Iterable[str] = DESCRIPTORS) -> pd.DataFrame:
    """Mean, SD and quartiles of each descriptor per (view, posture), plus counts."""
    rows = []
    for (v, o), g in acq.groupby(["view", "posture"], sort=True):
        for c in columns:
            x = pd.to_numeric(g[c], errors="coerce").dropna()
            rows.append({"view": v, "posture": o, "descriptor": c, "n": len(x),
                         "mean": x.mean() if len(x) else np.nan, "sd": x.std() if len(x) > 1 else np.nan,
                         "q25": x.quantile(0.25) if len(x) else np.nan, "median": x.median() if len(x) else np.nan,
                         "q75": x.quantile(0.75) if len(x) else np.nan,
                         "ood_rate": float(g["ood_flag"].mean()) if "ood_flag" in g else np.nan})
    return pd.DataFrame(rows)


def ap_vs_pa_inspiration(acq: pd.DataFrame) -> dict:
    """Acceptance check of T2.A1: AP films should show lower mean g_insp than PA films.

    Output: dict with the two means, their counts and ``ap_lower`` (None if either view has no value).
    """
    m = {}
    for v in ("AP", "PA"):
        x = pd.to_numeric(acq.loc[acq["view"] == v, "g_insp"], errors="coerce").dropna()
        m[v] = (float(x.mean()) if len(x) else None, len(x))
    ap, pa = m["AP"][0], m["PA"][0]
    return {"g_insp_mean_ap": ap, "n_ap": m["AP"][1], "g_insp_mean_pa": pa, "n_pa": m["PA"][1],
            "ap_lower": None if ap is None or pa is None else bool(ap < pa)}


def _auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC with ties counted half; NaN if one class is empty."""
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def label_auroc(acq: pd.DataFrame, images: pd.DataFrame, labels: pd.DataFrame,
                dicom_ids: Iterable[str] | None = None, columns: Iterable[str] = DESCRIPTORS,
                min_per_class: int = 20) -> pd.DataFrame:
    """How well each descriptor predicts each finding's study label (should be weak: S5 is about
    acquisition, not disease).

    Inputs: C10 ``acq``; C01 ``images`` (dicom_id -> study_id); C06 ``labels``; optional
    ``dicom_ids`` to restrict to (e.g. the films of stable pairs).
    The study label per finding is POS if any zone is POS, NEG if no zone is POS or UNC and at
    least one zone is NEG; studies with only UNC/UNM are left out (UNM is never NEG).
    Output: finding, descriptor, n_pos, n_neg, auroc (NaN below ``min_per_class`` per class).
    """
    st = labels.groupby(["study_id", "finding"])["state"].agg(set).reset_index()
    st["y"] = st["state"].map(lambda s: 1 if "POS" in s else (0 if "NEG" in s and "UNC" not in s else -1))
    st = st[st["y"] >= 0]
    a = acq.merge(images[["dicom_id", "study_id"]], on="dicom_id")
    if dicom_ids is not None:
        a = a[a["dicom_id"].isin(set(dicom_ids))]
    d = a.merge(st[["study_id", "finding", "y"]], on="study_id")
    rows = []
    columns = list(columns)
    for f, gf in d.groupby("finding", sort=True):
        for c in columns:
            rows.append(_auroc_row(f, c, gf, min_per_class))
    return pd.DataFrame(rows, columns=["finding", "descriptor", "n_pos", "n_neg", "auroc"])


def _auroc_row(f: str, c: str, gf: pd.DataFrame, min_per_class: int) -> dict:
    x = pd.to_numeric(gf[c], errors="coerce")
    ok = x.notna()
    y, xv = gf.loc[ok, "y"].to_numpy(), x[ok].to_numpy()
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    auc = _auroc(xv, y) if min(n_pos, n_neg) >= min_per_class else float("nan")
    return {"finding": f, "descriptor": c, "n_pos": n_pos, "n_neg": n_neg, "auroc": auc}


def to_c10(desc: pd.DataFrame) -> pd.DataFrame:
    """Columns of contract C10 (drops ``reason``; keeps extra columns out of the contract file)."""
    cols = ["dicom_id", "view", "posture", *DESCRIPTORS, "ood_flag"]
    out = desc[cols].copy()
    for c in DESCRIPTORS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out.reset_index(drop=True)
