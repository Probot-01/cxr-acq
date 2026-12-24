"""Unit tests for RLE decoding/encoding and T2.B1 anatomical zone splitting."""

from __future__ import annotations

import numpy as np
import pytest

from cxr.shared.zones import (
    ALL_ZONES,
    decode_rle,
    encode_rle,
    split_lung_zones,
    structures_to_zones,
)


def test_rle_roundtrip_nonsquare() -> None:
    """Hand-made RLE on a non-square (12x8) image decodes to the exact array."""
    # 12 rows x 8 cols, row-major (C order, CheXmask style)
    # 1-indexed pixel positions: col 0 has rows 1..3 (indices 2,3,4), col 2 has rows 0..1 (indices 25,26)
    shape = (12, 8)
    expected = np.zeros(shape, dtype=np.uint8)
    expected[1:4, 0] = 1
    expected[0:2, 2] = 1

    rle = encode_rle(expected)
    decoded = decode_rle(rle, shape)
    assert decoded.shape == shape
    assert np.array_equal(decoded, expected)


def test_decode_rle_odd_length_raises_value_error() -> None:
    """An RLE with an unpaired trailing value is malformed and must not be truncated."""
    with pytest.raises(ValueError):
        decode_rle("1 3 10", (12, 8))


def test_split_lung_zones_and_cp_removed_from_lower_third() -> None:
    """Lung is split into upper/middle/lower thirds; lateral lowest 15% is CP."""
    # 20 rows x 10 cols lung mask covering rows 0..19, cols 0..9
    lung = np.ones((20, 10), dtype=np.uint8)
    zones = split_lung_zones(lung, side="right")
    assert set(zones.keys()) == {"RUZ", "RMZ", "RLZ", "RCP"}

    # Total pixels across the 4 zones must equal the original lung mask (disjoint partition)
    total = zones["RUZ"] + zones["RMZ"] + zones["RLZ"] + zones["RCP"]
    assert np.array_equal(total, lung)
    assert zones["RCP"].sum() > 0
    # RCP must not overlap with RLZ
    assert np.logical_and(zones["RCP"], zones["RLZ"]).sum() == 0


def test_structures_to_zones_contract_fields() -> None:
    """structures_to_zones produces valid C07 rows with quality_ok = rca_dice >= threshold."""
    shape = (40, 40)
    right_lung = np.zeros(shape, dtype=np.uint8)
    right_lung[5:35, 5:15] = 1
    left_lung = np.zeros(shape, dtype=np.uint8)
    left_lung[5:35, 25:35] = 1
    heart = np.zeros(shape, dtype=np.uint8)
    heart[15:30, 15:25] = 1

    rows = structures_to_zones(
        dicom_id="nih:00000001_000",
        right_lung=right_lung,
        left_lung=left_lung,
        heart=heart,
        rca_dice=0.75,
        rca_dice_threshold=0.7,
    )
    assert len(rows) == 9
    assert {r["zone"] for r in rows} == set(ALL_ZONES)
    assert all(r["quality_ok"] is True for r in rows)
    assert all(len(r["bbox"]) == 4 for r in rows)

    rows_low = structures_to_zones(
        dicom_id="nih:00000001_000",
        right_lung=right_lung,
        left_lung=left_lung,
        heart=heart,
        rca_dice=0.65,
        rca_dice_threshold=0.7,
    )
    assert all(r["quality_ok"] is False for r in rows_low)

