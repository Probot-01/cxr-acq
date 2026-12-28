"""make_zones and zone_bbox of src/cxr/shared/zones.py (T2.B1). Invented masks only."""

from __future__ import annotations

import ast
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cxr.shared.zones as zones
from cxr.shared.contracts import get_contract, validate
from cxr.shared.zones import LungTooSmallError, make_zones, split_lung_zones, structures_to_zones, zone_bbox
from tests.synthetic_zones import (
    FORMS,
    HAND_SHAPE,
    HAND_ZONES,
    ZONES,
    expected_rows,
    hand_masks,
    make_masks,
    rect,
    rle,
    zones_by_pixel,
)

OLD = Path(__file__).resolve().parents[1] / "fixtures/zones/old_rows.json"
EXTRA = [int(s) for s in os.environ.get("ZONE_TEST_SEEDS", "").replace(",", " ").split()]
SHAPE = (20, 24)
EMPTY = np.zeros(SHAPE, dtype=np.uint8)


def run(m, rca=0.9, cp=0.15, dicom_id="syn:zq000001"):
    return make_zones(dicom_id, m["right"], m["left"], m["heart"], rca, 0.7, cp)


def one_lung(side: str, lung: np.ndarray) -> dict[str, np.ndarray]:
    return {"right": EMPTY, "left": EMPTY, "heart": EMPTY} | {side: lung}


# --- values worked out by hand -----------------------------------------------------------------------------------

def test_a_film_worked_out_by_hand():
    rows = run(hand_masks())
    assert [r["zone"] for r in rows] == list(ZONES)
    assert {r["zone"]: (r["area_px"], r["bbox"]) for r in rows} == HAND_ZONES
    assert HAND_SHAPE == (150, 130) and all(r["dicom_id"] == "syn:zq000001" and r["rca_dice"] == 0.9 for r in rows)


def test_the_cp_zone_lies_on_the_outer_side_of_each_lung():
    box = {r["zone"]: r["bbox"] for r in run(hand_masks())}
    assert box["RCP"][0] == box["RLZ"][0] and box["RCP"][2] < box["RLZ"][2]       # right lung: outer = image left
    assert box["LCP"][2] == box["LLZ"][2] and box["LCP"][0] > box["LLZ"][0]       # left lung: outer = image right


def test_boxes_hold_the_last_pixel():
    m = np.zeros((9, 7), dtype=np.uint8)
    assert zone_bbox(m) == [0, 0, 0, 0]
    m[2:5, 1:6] = 1
    assert zone_bbox(m) == [1, 2, 5, 4]                                           # x to the right, y down
    m[:] = 0
    m[8, 6] = 1
    assert zone_bbox(m) == [6, 8, 6, 8] and all(type(v) is int for v in zone_bbox(m))


def test_masks_are_written_row_by_row_with_starts_from_1():
    heart = np.zeros(SHAPE, dtype=np.uint8)
    heart[0, 0:3] = heart[2, 5] = 1
    assert run(one_lung("right", EMPTY) | {"heart": heart})[8]["mask_rle"] == "1 3 54 1"
    assert np.array_equal(zones.decode_rle("1 3 54 1", SHAPE), heart)


# --- lungs that are too small ------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("width", [1, 2, 3, 9])
@pytest.mark.parametrize("height", [1, 2, 3, 4])
def test_small_lungs(side, width, height):
    lung = rect(SHAPE, 5, 5 + height, 4, 4 + width)
    if height < 3:
        with pytest.raises(LungTooSmallError) as e:
            run(one_lung(side, lung))
        assert "zq000001" not in str(e.value)
    else:
        rows = run(one_lung(side, lung))
        assert sum(r["area_px"] for r in rows) == height * width


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_lung_whose_zones_do_not_add_up_is_refused(side):
    lung = rect(SHAPE, 5, 10, 4, 12)                                              # 5 rows
    assert len(run(one_lung(side, lung), cp=0.15)) == 9
    with pytest.raises(LungTooSmallError) as e:
        run(one_lung(side, lung), cp=0.25)
    assert "zq000001" not in str(e.value)


def test_an_empty_lung_is_allowed():
    rows = run(one_lung("left", rect(SHAPE, 3, 15, 14, 20)))
    empty = [r for r in rows if r["zone"].startswith("R") or r["zone"] == "CS"]
    assert len(empty) == 5
    assert all(r["area_px"] == 0 and r["bbox"] == [0, 0, 0, 0] and r["mask_rle"] == "" for r in empty)


def test_masks_of_different_shapes_are_refused():
    with pytest.raises(ValueError, match="same shape") as e:
        make_zones("syn:zq000001", EMPTY, EMPTY, np.zeros((24, 20), dtype=np.uint8), 0.9, 0.7, 0.15)
    assert "zq000001" not in str(e.value) and not isinstance(e.value, LungTooSmallError)


# --- random masks against the second version of the rule ----------------------------------------------------------

@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("seed", [6106, *EXTRA])
@pytest.mark.parametrize("cp,cp_exact", [(0.15, Fraction(3, 20)), (0.10, Fraction(1, 10)), (0.25, Fraction(1, 4))])
def test_random_masks_give_the_zones_of_the_task_card(form, seed, cp, cp_exact):
    rng = np.random.default_rng(seed)
    for _ in range(4):
        shape = (int(rng.integers(40, 90)), int(rng.integers(40, 90)))
        m = make_masks(rng, shape, form)
        rows = {r["zone"]: r for r in run(m, cp=cp)}
        want = zones_by_pixel(m["right"], m["left"], m["heart"], cp_exact)
        got = {z: zones.decode_rle(rows[z]["mask_rle"], shape) for z in ZONES}
        for z in ZONES:
            assert rows[z]["mask_rle"] == rle(want[z]) and rows[z]["area_px"] == want[z].sum()
        for side, lung in (("R", m["right"]), ("L", m["left"])):
            assert np.array_equal(sum(got[z] for z in ZONES if z[0] == side), lung)     # no pixel twice, none lost


@pytest.mark.parametrize("seed", [6106, *EXTRA])
def test_rows_pass_the_contract(seed):
    rng = np.random.default_rng(seed)
    shape, frames = (60, 50), []
    for i, form in enumerate(FORMS):
        m = make_masks(rng, shape, form)
        rows = run(m, rca=0.8, dicom_id=f"syn:zq{i}")
        assert rows == expected_rows(f"syn:zq{i}", m, shape, 0.8)
        frames += rows
    validate(pd.DataFrame(frames), get_contract("zones"))


@pytest.mark.parametrize("rca,ok", [(0.7, True), (0.6999999, False), (1.0, True), (0.0, False), (None, False)])
def test_quality_starts_at_the_threshold(rca, ok):
    rows = run(hand_masks(), rca=rca)
    assert all(r["quality_ok"] is ok and r["rca_dice"] == rca for r in rows)


# --- old callers -------------------------------------------------------------------------------------------------

def test_old_callers_get_the_stored_results():
    old = json.loads(OLD.read_text())
    refused = 0
    for film in old["films"]:
        m = {k: zones.decode_rle(film[k], tuple(film["shape"])) for k in ("right", "left", "heart")}
        name = film["rows"][0]["dicom_id"]
        assert structures_to_zones(name, m["right"], m["left"], m["heart"], film["rca"], 0.7) == film["rows"]
        parts = split_lung_zones(m["right"], "right") | split_lung_zones(m["left"], "left")
        assert {k: int(v.sum()) for k, v in parts.items()} == {r["zone"]: r["area_px"] for r in film["rows"][:8]}
        try:
            assert make_zones(name, m["right"], m["left"], m["heart"], film["rca"], 0.7, 0.15) == film["rows"]
        except LungTooSmallError:
            refused += 1
    assert len(old["films"]) == 12 and refused == 1                               # one stored lung has 2 rows


def test_zones_imports_only_numpy():
    """scripts/devrun_nih.py loads this file by its path, outside the package."""
    tree = ast.parse(Path(zones.__file__).read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names == {"__future__", "numpy"}


# --- second round: new variations (step 1.14) ---------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6131, *EXTRA])
def test_round2_wide_films_and_every_lung_height(seed):
    """Films wider than tall, and lungs of 3 to 60 rows with uneven outlines on both sides."""
    rng = np.random.default_rng(seed)
    for height in range(3, 61):
        shape = (height + int(rng.integers(0, 9)), 90)
        m = {}
        for side, x0 in (("right", 5), ("left", 50)):
            m[side] = np.zeros(shape, dtype=np.uint8)
            for y in range(height):
                m[side][y, x0 + int(rng.integers(0, 12)): x0 + int(rng.integers(13, 30))] = 1
        m["heart"] = rect(shape, height // 2, height, 30, 60)
        assert run(m) == expected_rows("syn:zq000001", m, shape, 0.9)


# --- the faster make_zones gives the rows of structures_to_zones (approved 2026-12-27) ----------------------------

def blob(rng, shape, r0, r1, c0, c1):
    """A structure with a ragged outline that touches all four sides of its box."""
    m = np.zeros(shape, dtype=np.uint8)
    for r in range(r0, r1):
        a, b = sorted(rng.integers(c0, c1, 2).tolist())
        m[r, a: b + 1] = 1
    m[int(rng.integers(r0, r1)), c0] = m[int(rng.integers(r0, r1)), c1 - 1] = 1
    return m


def random_part(rng, shape, kind):
    """One structure of the wanted kind, at a random place. Lungs get at least 6 rows."""
    h, w = shape
    if kind == "empty":
        return np.zeros(shape, dtype=np.uint8)
    height, width = int(rng.integers(6, h + 1)), int(rng.integers(2, w + 1))
    r0, c0 = int(rng.integers(0, h - height + 1)), int(rng.integers(0, w - width + 1))
    if kind == "one column":
        return rect(shape, r0, r0 + height, c0, c0 + 1)
    if kind == "whole image":
        return np.ones(shape, dtype=np.uint8)
    if kind == "full-width rows":                            # these runs go on over the end of the row
        m = blob(rng, shape, r0, r0 + height, 0, w)
        m[r0 + 1: r0 + 1 + int(rng.integers(1, height))] = 1
        return m
    if kind == "noise":
        m = np.zeros(shape, dtype=np.uint8)
        m[r0: r0 + height] = rng.random((height, w)) < 0.4
        m[r0, 0] = m[r0 + height - 1, w - 1] = 1
        return m
    r0, c0 = {"top": (0, c0), "bottom": (h - height, c0), "left": (r0, 0), "right": (r0, w - width)}.get(kind, (r0, c0))
    m = blob(rng, shape, r0, r0 + height, c0, c0 + width)
    if kind == "pieces":
        m[r0 + 1: r0 + height - 1][rng.random(height - 2) < 0.5] = 0
        m[:, c0 + 1: c0 + width - 1][:, rng.random(max(width - 2, 0)) < 0.3] = 0
        m[r0, c0] = m[r0 + height - 1, c0] = 1
    return m


KINDS = ("plain", "top", "bottom", "left", "right", "pieces", "one column", "full-width rows", "whole image", "noise",
         "empty")


def same_as_the_reference(m, cp, rca=0.9):
    want = structures_to_zones("syn:zq000001", m["right"], m["left"], m["heart"], rca, 0.7, cp)
    got = make_zones("syn:zq000001", m["right"], m["left"], m["heart"], rca, 0.7, cp)
    assert got == want
    assert [[type(v) for v in r.values()] for r in got] == [[type(v) for v in r.values()] for r in want]


@pytest.mark.parametrize("seed", [6161, 6162, 6163, *EXTRA])
@pytest.mark.parametrize("cp", [0.15, 0.25])
def test_faster_rows_equal_the_reference_on_random_films(seed, cp):
    """121 films for each seed and fraction, so 726 in all: every kind of right lung with every kind of left lung."""
    rng = np.random.default_rng(seed)
    for right in KINDS:
        for left in KINDS:
            shape = (int(rng.integers(6, 50)), int(rng.integers(2, 50)))
            kinds = {"right": right, "left": left, "heart": KINDS[int(rng.integers(0, len(KINDS)))]}
            same_as_the_reference({k: random_part(rng, shape, v) for k, v in kinds.items()}, cp)


@pytest.mark.parametrize("seed", [6164, *EXTRA[:1]])
def test_faster_rows_equal_the_reference_on_large_films(seed):
    rng = np.random.default_rng(seed)
    for i, cp in enumerate((0.15, 0.25, 0.15)):
        m = make_masks(rng, (3000, 2500), ("uneven", "edge", "heart_over_lung")[i])
        if i == 1:
            m["heart"][1500:1504] = 1                        # rows over the whole width
        same_as_the_reference(m, cp)


def test_faster_joins_runs_that_touch_at_the_image_edge():
    """Worked out by hand on 4 x 5 pixels: a run may end in the last column and go on in the first one."""
    heart = np.zeros((4, 5), dtype=np.uint8)
    heart[0, 3:] = heart[1, :2] = 1                          # pixels 4 5 | 6 7
    heart[2, 4] = heart[3, 1] = 1                            # pixel 15, then 17: they do not touch
    none = np.zeros((4, 5), dtype=np.uint8)
    assert make_zones("syn:zq1", none, none, heart, 0.9, 0.7, 0.15)[8]["mask_rle"] == "4 4 15 1 17 1"
    assert make_zones("syn:zq1", none, none, np.ones((4, 5)), 0.9, 0.7, 0.15)[8]["mask_rle"] == "1 20"


def test_faster_takes_every_kind_of_mask_that_the_reference_takes():
    m = hand_masks()
    for change in (lambda x: x.astype(bool), lambda x: x * 255, lambda x: x.astype(float) * 0.5,
                   lambda x: x.astype(np.int64) - 1 + x, lambda x: np.asfortranarray(x)):
        same_as_the_reference({k: change(v) for k, v in m.items()}, 0.15)
    same_as_the_reference(m, 0.15, rca=None)


def test_faster_zones_are_split_on_the_cut_out_lungs_only(monkeypatch):
    """The rule is still the one of split_lung_zones, but it never gets the whole image."""
    shapes, real = [], zones.split_lung_zones
    monkeypatch.setattr(zones, "structures_to_zones", None)
    monkeypatch.setattr(zones, "split_lung_zones",
                        lambda lung, *a: (shapes.append((*lung.shape, a[0])), real(lung, *a))[1])
    rows = run(hand_masks())
    assert {r["zone"]: (r["area_px"], r["bbox"]) for r in rows} == HAND_ZONES
    assert shapes == [(120, 50, "right"), (60, 40, "left")]
