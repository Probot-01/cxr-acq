"""Anatomical zone splitting and CheXmask RLE encoding/decoding (shared by T0.B1 and T2.B1)."""

from __future__ import annotations

import numpy as np

RIGHT_ZONES = ("RUZ", "RMZ", "RLZ", "RCP")
LEFT_ZONES = ("LUZ", "LMZ", "LLZ", "LCP")
ALL_ZONES = (*RIGHT_ZONES, *LEFT_ZONES, "CS")
MIN_LUNG_ROWS = 3                        # with 1 or 2 rows the thirds and the CP zone count pixels twice


class LungTooSmallError(ValueError):
    """A lung that cannot be split into four zones without counting pixels twice. The message holds no id."""


def encode_rle(mask: np.ndarray) -> str:
    """Encode a 2D binary mask into CheXmask-style row-major 1-indexed RLE.

    Inputs: mask (2D uint8/bool array, shape (H, W)).
    Output: space-separated 'start length ...' string.
    """
    pixels = (mask > 0).astype(np.uint8).flatten(order="C")
    padded = np.concatenate(([0], pixels, [0]))
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def decode_rle(rle: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode a CheXmask-style row-major 1-indexed RLE string into a 2D binary mask.

    Inputs: rle (str), shape ((H, W) in pixels).
    Output: 2D uint8 array of shape (H, W) with values in {0, 1}.
    """
    h, w = shape
    flat = np.zeros(h * w, dtype=np.uint8)
    if not rle or not isinstance(rle, str) or not rle.strip():
        return flat.reshape(shape, order="C")
    parts = [int(x) for x in rle.strip().split()]
    starts = np.asarray(parts[0::2], dtype=np.int64) - 1
    lengths = np.asarray(parts[1::2], dtype=np.int64)
    for start, length in zip(starts, lengths, strict=True):
        flat[start : start + length] = 1
    return flat.reshape(shape, order="C")


def _bbox_from_mask(mask: np.ndarray) -> list[int]:
    """Return [x0, y0, x1, y1] bounding box in pixels, or [0, 0, 0, 0] if empty."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def zone_bbox(mask: np.ndarray) -> list[int]:
    """Box of one zone mask.

    Input: mask (2D array, above 0 means inside).
    Output: [x0, y0, x1, y1] in pixels, x to the right and y down, both from 0, the last pixel included.
    [0, 0, 0, 0] if the mask is empty; ``area_px`` tells this apart from a single pixel in the corner.
    """
    return _bbox_from_mask(mask)


def split_lung_zones(lung_mask: np.ndarray, side: str, cp_fraction: float = 0.15) -> dict[str, np.ndarray]:
    """Split a single lung mask into upper, middle, lower thirds and costophrenic (CP) zone.

    Rule (T2.B1): split lung by height into thirds; CP is the lowest 15% of lung height (``cp_fraction``)
    in the lateral half of that lung and is removed from the lower third.
    In standard frontal CXR, patient's right lung is on image left (lateral = x < x_mid),
    and patient's left lung is on image right (lateral = x >= x_mid).
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    prefix = "R" if side == "right" else "L"
    names = (f"{prefix}UZ", f"{prefix}MZ", f"{prefix}LZ", f"{prefix}CP")
    mask = (lung_mask > 0).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return {name: np.zeros_like(mask) for name in names}

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    height = y_max - y_min + 1
    y_t1 = y_min + height / 3.0
    y_t2 = y_min + 2.0 * height / 3.0
    y_cp = y_max - cp_fraction * height
    x_mid = (x_min + x_max) / 2.0

    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    lateral = (xx < x_mid) if side == "right" else (xx >= x_mid)

    cp = (mask > 0) & (yy > y_cp) & lateral
    uz = (mask > 0) & (yy < y_t1)
    mz = (mask > 0) & (yy >= y_t1) & (yy < y_t2)
    lz = (mask > 0) & (yy >= y_t2) & (~cp)

    return {
        f"{prefix}UZ": uz.astype(np.uint8),
        f"{prefix}MZ": mz.astype(np.uint8),
        f"{prefix}LZ": lz.astype(np.uint8),
        f"{prefix}CP": cp.astype(np.uint8),
    }


def structures_to_zones(
    dicom_id: str,
    right_lung: np.ndarray,
    left_lung: np.ndarray,
    heart: np.ndarray,
    rca_dice: float | None,
    rca_dice_threshold: float,
    cp_fraction: float = 0.15,
) -> list[dict]:
    """Convert right lung, left lung, and heart masks into 9 C07 zone records."""
    quality_ok = bool(rca_dice is not None and rca_dice >= rca_dice_threshold)
    zone_masks: dict[str, np.ndarray] = {}
    zone_masks.update(split_lung_zones(right_lung, "right", cp_fraction))
    zone_masks.update(split_lung_zones(left_lung, "left", cp_fraction))
    zone_masks["CS"] = (heart > 0).astype(np.uint8)

    rows = []
    for zone_name in ALL_ZONES:
        zmask = zone_masks[zone_name]
        rows.append(
            {
                "dicom_id": dicom_id,
                "zone": zone_name,
                "area_px": int(zmask.sum()),
                "bbox": _bbox_from_mask(zmask),
                "rca_dice": float(rca_dice) if rca_dice is not None else None,
                "quality_ok": quality_ok,
                "mask_rle": encode_rle(zmask),
            }
        )
    return rows


def check_lung_height(lung: np.ndarray) -> None:
    """Raise LungTooSmallError for a lung mask (2D, above 0 means inside) with 1 or 2 rows. Empty is allowed."""
    rows = np.flatnonzero((lung > 0).any(axis=1))
    if len(rows) and rows[-1] - rows[0] + 1 < MIN_LUNG_ROWS:
        raise LungTooSmallError(f"a lung mask has fewer than {MIN_LUNG_ROWS} rows")


def _cut_out(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """A 2D mask cut to its own box, with the first row and column of the box. An empty mask gives a 0 x 0 part."""
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return mask[:0, :0], 0, 0
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(mask[y0:y1].any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return mask[y0:y1, x0:x1], y0, x0


def _encode_part(part: np.ndarray, y0: int, x0: int, width: int) -> str:
    """The text of encode_rle for the whole image, made from a part of it.

    Inputs: part (2D 0/1 mask, a cut-out without anything outside it); y0, x0 (its first row and column in the
    image); width (columns of the image).
    """
    wide = np.zeros((part.shape[0], part.shape[1] + 1), dtype=np.int8)     # an empty last column ends every run there
    wide[:, :-1] = part
    edges = np.flatnonzero(np.diff(wide.ravel(), prepend=np.int8(0), append=np.int8(0)))
    if len(edges) == 0:
        return ""
    first, length = edges[0::2], edges[1::2] - edges[0::2]
    y, x = np.divmod(first, wide.shape[1])
    starts = (y + y0) * width + x + x0 + 1
    ends = starts + length
    new = np.concatenate(([True], starts[1:] != ends[:-1]))        # a run that goes on in the next row is one run
    starts, ends = starts[new], ends[np.append(new[1:], True)]
    return " ".join(map(str, np.column_stack((starts, ends - starts)).ravel().tolist()))


def make_zones(
    dicom_id: str,
    right_lung: np.ndarray,
    left_lung: np.ndarray,
    heart: np.ndarray,
    rca_dice: float | None,
    rca_dice_threshold: float,
    cp_fraction: float,
) -> list[dict]:
    """The nine C07 rows of one film, in the order of ALL_ZONES (T2.B1).

    Inputs: dicom_id (with prefix); masks of the patient's right lung, left lung and heart (2D, all of the same
    shape (image rows, image columns), above 0 means inside); rca_dice (mask quality 0 to 1, or None);
    rca_dice_threshold (quality_ok from this value on); cp_fraction (height of the CP zone as a share of the lung
    height, above 0 and below 1/3).
    Output: rows with area_px (pixels), bbox (see zone_bbox) and mask_rle (1-based, row-major).
    Raises LungTooSmallError for a lung with 1 or 2 rows, or if the four zones of a lung do not add up to it, and
    ValueError if the shapes differ. An empty lung is allowed and gives zones with area_px 0.

    The rows are those of structures_to_zones. Each structure is cut to its own box first, split_lung_zones works on
    that part only, and boxes and RLE starts are moved back to the whole image.
    """
    if right_lung.ndim != 2 or not right_lung.shape == left_lung.shape == heart.shape:
        raise ValueError("the three masks must be 2D and have the same shape")
    quality_ok = bool(rca_dice is not None and rca_dice >= rca_dice_threshold)
    parts: dict[str, tuple[np.ndarray, int, int]] = {}
    for lung, side in ((right_lung, "right"), (left_lung, "left")):
        check_lung_height(lung)
        part, y0, x0 = _cut_out(lung > 0)
        split = split_lung_zones(part, side, cp_fraction)
        if sum(int(m.sum()) for m in split.values()) != np.count_nonzero(part):
            raise LungTooSmallError("the four zones of a lung do not add up to it")
        parts |= {zone: (m, y0, x0) for zone, m in split.items()}
    parts["CS"] = _cut_out(heart > 0)

    rows = []
    for zone in ALL_ZONES:
        part, y0, x0 = parts[zone]
        area = int(np.count_nonzero(part))
        box = zone_bbox(part)
        rows.append(
            {
                "dicom_id": dicom_id,
                "zone": zone,
                "area_px": area,
                "bbox": [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0] if area else box,
                "rca_dice": float(rca_dice) if rca_dice is not None else None,
                "quality_ok": quality_ok,
                "mask_rle": _encode_part(part, y0, x0, heart.shape[1]),
            }
        )
    return rows
