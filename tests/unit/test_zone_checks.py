"""src/cxr/shared/zone_checks.py: boxes, IoU table, overlay figure and comparison (T2.B1). Invented data only."""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import cxr.shared.io as io
import cxr.shared.zone_checks as zc
from cxr.shared.contracts import SchemaError
from cxr.shared.io import TestLockError, read_table
from cxr.shared.zones import make_zones
from tests.synthetic_zones import (
    GOLD_COLUMNS,
    HAND_SHAPE,
    REGIONS,
    ZONES,
    add_boxes,
    add_xrays,
    build_world,
    expected_iou,
    expected_rows,
    hand_masks,
)

EXTRA = [int(s) for s in os.environ.get("ZONE_TEST_SEEDS", "").replace(",", " ").split()]
ZONES_YAML = Path(__file__).resolve().parents[2] / "configs/shared/zones.yaml"
ID = re.compile(r"z[qps]\d")
PLAN = {"usable": 24, "low_quality": 9, "heart_empty_or_not_given": 3, "lung_empty_or_not_given": 4,
        "rle_malformed": 2}
_opened: list[str] | None = None


def _hook(event, args):
    if event == "open" and _opened is not None and isinstance(args[0], (str, bytes, Path)):
        _opened.append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    """Every file that Python opens during the test."""
    global _opened
    _opened = []
    yield _opened
    _opened = None


@pytest.fixture(scope="module", params=[6117, *EXTRA])
def world(request, tmp_path_factory):
    w = build_world(tmp_path_factory.mktemp("world"), request.param, PLAN)
    add_xrays(w, request.param)
    add_boxes(w, request.param)
    return w


def c07(films, prefix="syn:"):
    return pd.DataFrame([r for f in films for r in expected_rows(prefix + f.raw, f.masks, f.shape, f.rca)])


def raw_films(films):
    return [(f.raw, *f.shape) for f in films]


# --- invented X-rays and boxes (step 2.1) ------------------------------------------------------------------------

def test_invented_xrays_have_the_size_of_c01(world):
    images = read_table("images", world.images)
    for path, rows, cols in zip(images["path"], images["rows"], images["cols"], strict=True):
        with Image.open(world.xrays / path) as im:
            assert im.size == (cols, rows) and im.mode == "L"


def test_invented_box_files_have_the_expected_names_and_content(world):
    names = sorted(p.name for p in world.silver.iterdir())
    assert names and all(n.endswith("_SceneGraph.json") for n in names)
    test = {f.raw for f in world.films if f.split == "test"}
    assert {f"{t}_SceneGraph.json" for t in test if (world.silver / f"{t}_SceneGraph.json").exists()}
    for t in test:                                                       # reading one of them would fail
        path = world.silver / f"{t}_SceneGraph.json"
        if path.exists():
            with pytest.raises(json.JSONDecodeError):
                json.loads(path.read_text())
    gold = pd.read_csv(world.gold)
    assert list(gold.columns[:2]) == ["image_id", "bbox_name"] and set(gold["image_id"]) <= test
    assert gold["image_id"].nunique() == 4


def test_invented_files_are_the_same_for_the_same_seed(tmp_path):
    made = []
    for name in ("a", "b"):
        w = build_world(tmp_path / name, 6117, {"usable": 3, "low_quality": 1})
        add_xrays(w, 6117)
        add_boxes(w, 6117)
        made.append({p.relative_to(w.folder): p.read_bytes() for p in w.folder.rglob("*") if p.is_file()})
    assert made[0] == made[1] and len(made[0]) > 10


# --- IoU and the table (step 2.2), worked out by hand ------------------------------------------------------------

@pytest.mark.parametrize("a,b,want", [
    ([0, 0, 10, 10], [0, 0, 10, 10], 1.0),
    ([0, 0, 10, 10], [5, 0, 15, 10], 50 / 150),
    ([0, 0, 10, 10], [2, 2, 8, 8], 36 / 100),                            # one inside the other
    ([0, 0, 10, 10], [5, 5, 15, 15], 25 / 175),
    ([0, 0, 10, 10], [10, 0, 20, 10], 0.0),                              # they only touch
    ([0, 0, 10, 10], [30, 30, 40, 40], 0.0),
])
def test_iou_worked_out_by_hand(a, b, want):
    assert zc.iou(np.array(a, float), np.array(b, float)) == pytest.approx(want, abs=1e-12)
    assert zc.iou(np.array(b, float), np.array(a, float)) == pytest.approx(want, abs=1e-12)


def test_iou_needs_both_boxes_in_one_convention():
    ours, theirs = zc.half_open([0, 0, 9, 9], inclusive=True), zc.half_open([0, 0, 10, 10], inclusive=False)
    assert ours.tolist() == theirs.tolist() == [0, 0, 10, 10] and zc.iou(ours, theirs) == 1.0
    assert zc.iou(np.array([0, 0, 9, 9.0]), theirs) == pytest.approx(0.81)            # without the conversion


def test_iou_of_a_missing_box_is_missing():
    got = zc.iou(np.array([[0, 0, 4, 4], [0, 0, 4, 4.0]]), np.array([[np.nan] * 4, [0, 0, 4, 2.0]]))
    assert np.isnan(got[0]) and got[1] == 0.5


@pytest.mark.parametrize("seed", [6116, *EXTRA])
def test_iou_equals_counted_pixels_on_random_boxes(seed):
    rng = np.random.default_rng(seed)
    for _ in range(300):
        a, b = (np.sort(rng.integers(0, 25, (2, 2)), axis=0).ravel() for _ in range(2))
        grid = np.zeros((2, 26, 26), dtype=bool)
        for g, (x0, y0, x1, y1) in zip(grid, (a, b), strict=True):
            g[y0:y1, x0:x1] = True
        union = int((grid[0] | grid[1]).sum())
        assert zc.iou(a.astype(float), b.astype(float)) == pytest.approx(
            int((grid[0] & grid[1]).sum()) / union if union else 0.0, abs=1e-12)


def hand_table(quality=(True, True, True, True, True, False), bar=0.5):
    """Six films with zones of 10 x 10 pixels. The RMZ boxes are cut from the right, so that the IoU is known."""
    n = len(quality)
    area, box = np.full((n, 9), 100), np.tile([0, 0, 10, 10.0], (n, 9, 1))
    regions = zc.region_names(ZONES_YAML)
    boxes = np.full((n, len(regions), 4), np.nan)
    boxes[:, list(regions).index("right mid lung zone")] = [[0, 0, w, 10] for w in (10, 5, 4, 8, 2, 1)][:n]
    boxes[:3, list(regions).index("cardiac silhouette")] = [0, 0, 10, 10]
    area[0, 8] = 0
    zones = zc.ZoneBoxes([f"syn:zq{i}" for i in range(n)], area, box, np.array(quality))
    return zc.iou_table("silver", zones, boxes, regions, bar)


def test_iou_table_worked_out_by_hand():
    table = hand_table().set_index("zone")
    rmz, cs, llz = table.loc["RMZ"], table.loc["CS"], table.loc["LLZ"]
    assert rmz["median_iou"] == 0.5 and rmz["n_images"] == 5                          # 1.0 0.5 0.4 0.8 0.2
    assert not rmz["below_bar"] and rmz["below_bar"] is not None                      # exactly at the bar: no flag
    assert rmz["median_iou_all"] == pytest.approx(0.45) and rmz["n_images_all"] == 6  # and 0.1
    assert (cs["median_iou"], cs["n_images"], cs["n_empty_zone"], cs["n_missing_box"]) == (1.0, 2, 1, 3)
    assert pd.isna(llz["median_iou"]) and llz["n_images"] == 0 and llz["n_missing_box"] == 6
    assert llz["below_bar"] is None and "no image" in llz["reason"] and rmz["reason"] == ""


def test_iou_table_flag_below_the_bar_only():
    row = hand_table(quality=(False, True, True, False, True, False)).set_index("zone").loc["RMZ"]
    assert row["median_iou"] == 0.4 and row["below_bar"] is True and row["n_images"] == 3
    row = hand_table(quality=(False,) * 6).set_index("zone").loc["RMZ"]
    assert pd.isna(row["median_iou"]) and row["below_bar"] is None and row["median_iou_all"] == pytest.approx(0.45)
    assert "good mask quality" in row["reason"]
    assert hand_table(bar=0.51).set_index("zone").loc["RMZ", "below_bar"] is True


def test_iou_table_has_the_agreed_rows_and_columns():
    table = pd.concat([zc.iou_table("gold", None, None, zc.region_names(ZONES_YAML), 0.5,
                                    reason="not computed, decision pending"), hand_table()], ignore_index=True)
    assert list(table.columns) == ["box_set", "zone", "row_type", "regions", "median_iou", "n_images",
                                   "median_iou_all", "n_images_all", "n_empty_zone", "n_missing_box", "iou_bar",
                                   "below_bar", "reason"]
    assert len(table) == 26 and (table["box_set"].value_counts() == 13).all()
    for _, part in table.groupby("box_set"):
        assert list(part.loc[part["row_type"] == "zone", "zone"]) == list(ZONES)
        info = part[part["row_type"] == "info"]
        assert sorted(info["regions"]) == ["left apical zone", "left upper lung zone", "right apical zone",
                                           "right upper lung zone"] and list(info["zone"].unique()) == ["RUZ", "LUZ"]
        assert info["below_bar"].isna().all()
        both = part[(part["zone"] == "RUZ") & (part["row_type"] == "zone")]["regions"].item()
        assert both == "right upper lung zone + right apical zone"
    gold = table[table["box_set"] == "gold"]
    assert (gold["reason"] == "not computed, decision pending").all()
    assert gold[["median_iou", "n_images", "below_bar", "n_missing_box"]].isna().all().all()


# --- box readers (step 2.3) --------------------------------------------------------------------------------------

def test_boxes_the_regions_are_those_of_zones_yaml():
    names = zc.region_names(ZONES_YAML)
    assert {z: [r for r in names if names[r] == z] for z in ZONES} == {z: list(r) for z, r in REGIONS.items()}


def test_boxes_silver_gives_the_table_that_was_planted(world, opened):
    films = world.with_rows
    regions = zc.region_names(ZONES_YAML)
    files = zc.silver_files(world.silver, "_SceneGraph.json", {f.raw for f in films})
    boxes = zc.read_silver(files, raw_films(films), list(regions), end_included=False)
    closed = {f.raw for f in world.films if f.masks is None}
    read = {Path(p).name.split("_")[0] for p in opened if "SceneGraph" in p}
    assert len(read) > 25 and not read & closed                      # nothing of test films or films without rows
    got = zc.iou_table("silver", zc.zone_boxes(c07(films)), boxes, regions, 0.5)
    pd.testing.assert_frame_equal(got, expected_iou(films, world.boxes, "silver"), check_dtype=False, atol=1e-9)
    assert got.loc[got["row_type"] == "zone", "n_missing_box"].min() > 0


def test_boxes_whose_last_pixel_is_included_give_the_same_table(tmp_path):
    w = build_world(tmp_path, 6117, {"usable": 6, "low_quality": 2})
    add_boxes(w, 6117)
    films = raw_films(w.with_rows)
    names = list(zc.region_names(ZONES_YAML))
    files = zc.silver_files(w.silver, "_SceneGraph.json", {f[0] for f in films})
    want = zc.read_silver(files, films, names, end_included=False)
    add_boxes(w, 6117, end_included=True)
    np.testing.assert_array_equal(zc.read_silver(files, films, names, end_included=True), want)
    assert (~np.isnan(want)).sum() > 100


def silver_of(folder, objects, image_id="zq1", name="zq1_SceneGraph.json", shape=(100, 80)):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps({"image_id": image_id, "objects": objects}))
    files = zc.silver_files(folder, "_SceneGraph.json", {"zq1"})
    return zc.read_silver(files, [("zq1", *shape)], list(zc.region_names(ZONES_YAML)), end_included=False)[0]


def thing(region, x0, y0, x1, y1, **more):
    return {"bbox_name": region, "x1": 1, "y1": 1, "x2": 2, "y2": 2, "original_x1": x0, "original_y1": y0,
            "original_x2": x1, "original_y2": y1, **more}


def test_boxes_are_cut_at_the_image_edge_and_need_an_area(tmp_path):
    names = list(zc.region_names(ZONES_YAML))
    got = silver_of(tmp_path / "a", [
        thing("cardiac silhouette", -5, 10, 90, 120), thing("right mid lung zone", 80, 10, 95, 30),
        thing("left mid lung zone", 30, 10, 30, 40), thing("right lower lung zone", 40, 50, 20, 70),
        thing("right costophrenic angle", None, 1, 2, 3), thing("left costophrenic angle", 1.5, 2, 9.5, 8),
        thing("trachea", 1, 2, 3, 4)])
    boxes = dict(zip(names, got.tolist(), strict=True))
    assert boxes["cardiac silhouette"] == [0, 10, 80, 100] and boxes["left costophrenic angle"] == [1.5, 2, 9.5, 8]
    for name in ("right mid lung zone", "left mid lung zone", "right lower lung zone", "right costophrenic angle",
                 "left apical zone"):
        assert np.isnan(boxes[name]).all()


def test_boxes_of_one_region_that_differ_count_as_missing(tmp_path):
    names = list(zc.region_names(ZONES_YAML))
    same, a, b = thing("cardiac silhouette", 1, 2, 30, 40), *(thing("left apical zone", 1, 2, 30, y) for y in (40, 41))
    boxes = dict(zip(names, silver_of(tmp_path / "a", [same, same, a, b, a]).tolist(), strict=True))
    assert boxes["cardiac silhouette"] == [1, 2, 30, 40] and np.isnan(boxes["left apical zone"]).all()


def test_boxes_upper_zones_need_both_regions():
    regions = zc.region_names(ZONES_YAML)
    names = list(regions)
    zones = zc.ZoneBoxes(["syn:zq1", "syn:zq2"], np.full((2, 9), 100), np.tile([0, 0, 10, 10.0], (2, 9, 1)),
                         np.array([True, True]))
    boxes = np.full((2, len(names), 4), np.nan)
    boxes[:, names.index("right apical zone")] = [2, 0, 6, 4]
    boxes[0, names.index("right upper lung zone")] = [0, 3, 10, 10]               # the box around both is the zone
    table = zc.iou_table("silver", zones, boxes, regions, 0.5).set_index(["zone", "regions"])
    row = table.loc[("RUZ", "right upper lung zone + right apical zone")]
    assert (row["median_iou"], row["n_images"], row["n_missing_box"]) == (1.0, 1, 1)
    assert table.loc[("RUZ", "right apical zone"), "median_iou"] == 0.16
    assert table.loc[("RUZ", "right upper lung zone"), "median_iou"] == 0.7


@pytest.mark.parametrize("name", ["zq1.json", "_SceneGraph.json", "zq1_SceneGraph.txt", "zq1_scenegraph.json"])
def test_boxes_names_without_an_id_stop(tmp_path, name):
    with pytest.raises(zc.BoxError, match="1 of 2 files") as e:
        (tmp_path / "zq2_SceneGraph.json").write_text("{}")
        (tmp_path / name).write_text("{}")
        zc.silver_files(tmp_path, "_SceneGraph.json", {"zq1", "zq2"})
    assert not ID.search(str(e.value))


def test_boxes_names_that_are_no_image_ids_stop(tmp_path):
    (tmp_path / "zs77_SceneGraph.json").write_text("{}")                              # for example a study id
    with pytest.raises(zc.BoxError, match="no file") as e:
        zc.silver_files(tmp_path, "_SceneGraph.json", {"zq1", "zq2"})
    assert not ID.search(str(e.value))


@pytest.mark.parametrize("text", ['{"image_id": "zq2", "objects": []}', '{"objects": []}', '{"image_id": "zq1"}',
                                  "[]", "not json", ""])
def test_boxes_a_file_with_another_id_or_form_stops(tmp_path, text):
    (tmp_path / "zq1_SceneGraph.json").write_text(text)
    files = zc.silver_files(tmp_path, "_SceneGraph.json", {"zq1"})
    with pytest.raises(zc.BoxError) as e:
        zc.read_silver(files, [("zq1", 10, 10)], ["cardiac silhouette"], end_included=False)
    assert not ID.search(str(e.value)) and (e.value.__suppress_context__ or e.value.__context__ is None)


def test_boxes_gold_needs_the_lock(world, monkeypatch, opened):
    films = [f for f in world.films if f.hidden is not None]
    regions = zc.region_names(ZONES_YAML)
    args = (world.gold, GOLD_COLUMNS, raw_films(films), list(regions), False)
    with pytest.raises(TestLockError):
        zc.read_gold(*args)
    assert not [p for p in opened if p.endswith("gold.csv")]
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    boxes = zc.read_gold(*args)
    assert "gold boxes" in io.UNLOCK_LOG.read_text()
    table = pd.DataFrame([r for f in films for r in expected_rows("syn:" + f.raw, f.hidden, f.shape, 0.9)])
    got = zc.iou_table("gold", zc.zone_boxes(table), boxes, regions, 0.5)
    pd.testing.assert_frame_equal(got, expected_iou(films, world.boxes, "gold"), check_dtype=False, atol=1e-9)


def test_boxes_gold_with_other_columns_names_them(world, monkeypatch):
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    with pytest.raises(zc.BoxError, match="left_edge"):
        zc.read_gold(world.gold, GOLD_COLUMNS | {"x0": "left_edge"}, [("zq1", 5, 5)], ["cardiac silhouette"], False)


def with_gold_ids(world, path, change):
    """A copy of the invented gold file in which ``change`` was applied to every image id."""
    gold = pd.read_csv(world.gold)
    gold.assign(image_id=gold["image_id"].map(change)).to_csv(path, index=False)
    return path


def test_boxes_gold_ids_that_match_no_film_stop(world, monkeypatch, tmp_path):
    """Otherwise every gold row would only say that no image has this zone and a box."""
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    films = raw_films([f for f in world.films if f.hidden is not None])
    path = with_gold_ids(world, tmp_path / "gold.csv", lambda name: name + ".dcm")
    with pytest.raises(zc.BoxError, match="none of the 4 image ids in the gold file .* 4 films") as e:
        zc.read_gold(path, GOLD_COLUMNS, films, list(zc.region_names(ZONES_YAML)), False)
    assert not ID.search(str(e.value))


@pytest.mark.parametrize("n_match", [1, 3])
@pytest.mark.parametrize("seed", [6176, *EXTRA])
def test_boxes_gold_ids_that_match_in_part_still_work(world, monkeypatch, tmp_path, seed, n_match):
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    films = raw_films([f for f in world.films if f.hidden is not None])
    regions = list(zc.region_names(ZONES_YAML))
    keep = np.isin(np.arange(4), np.random.default_rng(seed).permutation(4)[:n_match])
    good = {name for (name, *_), k in zip(films, keep, strict=True) if k}
    path = with_gold_ids(world, tmp_path / "gold.csv", lambda name: name if name in good else name + ".dcm")
    got = zc.read_gold(path, GOLD_COLUMNS, films, regions, False)
    np.testing.assert_array_equal(got[keep], zc.read_gold(world.gold, GOLD_COLUMNS, films, regions, False)[keep])
    assert not np.isnan(got[keep]).all() and np.isnan(got[~keep]).all()


def test_boxes_need_the_nine_zones_of_every_film(world):
    table = c07(world.with_rows[:3])
    assert zc.zone_boxes(table).box.shape == (3, 9, 4)
    for wrong in (table.iloc[1:], table.iloc[::-1], table.assign(dicom_id=np.roll(table["dicom_id"], 1))):
        with pytest.raises(ValueError, match="nine zones"):
            zc.zone_boxes(wrong)


# --- overlay figure (step 2.4) -----------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6114, *EXTRA])
def test_overlay_the_seed_decides_the_films(seed):
    ids = [f"syn:zq{i:04d}" for i in range(400)]
    got = zc.pick_films(ids, 25, seed)
    assert len(got) == len(set(got)) == 25 and set(got) <= set(ids)
    assert zc.pick_films(ids[::-1], 25, seed) == got and zc.pick_films(ids, 25, seed + 1) != got
    assert sorted(zc.pick_films(ids[:7], 25, seed)) == ids[:7]


def panels(world, n, seed=6115):
    """The arguments of draw_overlay for ``n`` films."""
    films = {f"syn:{f.raw}": f for f in world.with_rows}
    order = zc.pick_films(list(films), n, seed)
    return order, {k: (*films[k].shape, world.xrays / f"invented/{films[k].raw}.png") for k in order}, c07(
        [films[k] for k in sorted(order)])


def texts(fig):
    return [t.get_text() for ax in fig.axes for t in (*ax.texts, ax.title)] + [t.get_text() for t in fig.texts]


def test_overlay_draws_only_the_picked_films_without_ids(world, tmp_path, opened, monkeypatch):
    drawn = []
    real = zc.save_figure
    monkeypatch.setattr(zc, "save_figure", lambda fig, path: (drawn.append(texts(fig)), real(fig, path)))
    order, films, rows = panels(world, 25)
    counts = zc.draw_overlay(order, films, rows, tmp_path / "a/overlay.png", "invented films")
    read = {Path(p).stem for p in opened if "xrays" in p}
    assert read == {k.removeprefix("syn:") for k in order} and len(read) == 25
    assert counts == {"n_overlay_films": 25, "n_overlay_images_missing": 0, "n_overlay_images_unusable": 0}
    words = drawn[0]
    assert not ID.search(" ".join(words)) and {f"{i}" for i in range(1, 26)} == {
        t.split(":")[0] for t in words if re.match(r"\d+: ", t)}
    ok = rows.drop_duplicates("dicom_id")["quality_ok"]
    assert sum("low quality" in t for t in words) == int((~ok).sum()) > 0
    assert {z: words.count(z) for z in ZONES} == {z: int((rows["zone"].eq(z) & rows["area_px"].gt(0)).sum())
                                                  for z in ZONES}
    with Image.open(tmp_path / "a/overlay.png") as im:
        assert min(im.size) > 1500


@pytest.mark.parametrize("n", [1, 7])
def test_overlay_with_fewer_films_leaves_the_other_panels_empty(world, tmp_path, n):
    order, films, rows = panels(world, n)
    assert zc.draw_overlay(order, films, rows, tmp_path / "o.png", "invented films")["n_overlay_films"] == n
    assert (tmp_path / "o.png").exists()


@pytest.mark.parametrize("seed", [6122, *EXTRA])
def test_overlay_missing_and_unusable_images_are_named_and_not_replaced(tmp_path, opened, monkeypatch, seed):
    w = build_world(tmp_path / "in", seed, {"usable": 9, "low_quality": 3})
    add_xrays(w, seed)
    order, films, rows = panels(w, 8)
    gone, broken, other = (films[k][2] for k in order[:3])
    gone.unlink()
    broken.write_bytes(b"no image")
    Image.new("L", (40, 40)).save(other)
    drawn, real = [], zc.save_figure
    monkeypatch.setattr(zc, "save_figure", lambda fig, path: (drawn.append(fig), real(fig, path)))
    opened.clear()
    counts = zc.draw_overlay(order, films, rows, tmp_path / "o.png", "invented films")
    assert counts == {"n_overlay_films": 8, "n_overlay_images_missing": 1, "n_overlay_images_unusable": 2}
    assert {Path(p).stem for p in opened if "xrays" in p} <= {k.removeprefix("syn:") for k in order}
    shown = [bool(ax.images) for ax in drawn[0].axes[:25]]
    assert shown == [False] * 3 + [True] * 5 + [False] * 17
    words = texts(drawn[0])
    assert words.count("image file missing") == 1 and sum("1 image file missing" in t for t in words) == 1
    assert sum("cannot be used" in t for t in words) >= 2 and not ID.search(" ".join(words))


def test_overlay_list_links_numbers_and_ids(tmp_path):
    zc.write_ids(["syn:zq5", "syn:zq2"], tmp_path / "b/ids.csv")
    assert list(csv.reader((tmp_path / "b/ids.csv").open())) == [["number", "dicom_id"], ["1", "syn:zq5"],
                                                                 ["2", "syn:zq2"]]


def test_overlay_colours_lie_where_the_zones_are(tmp_path, monkeypatch):
    """The hand-worked film on a black image: the colour inside each zone, and CP on the outer side of both lungs."""
    Image.new("L", HAND_SHAPE[::-1]).save(tmp_path / "x.png")
    rows = pd.DataFrame(expected_rows("syn:zq1", hand_masks(), HAND_SHAPE, 0.9))
    drawn, real = [], zc.save_figure
    monkeypatch.setattr(zc, "save_figure", lambda fig, path: (drawn.append(fig), real(fig, path)))
    zc.draw_overlay(["syn:zq1"], {"syn:zq1": (*HAND_SHAPE, tmp_path / "x.png")}, rows, tmp_path / "o.png", "one film")
    ax = drawn[0].axes[0]
    picture = np.asarray(ax.images[0].get_array())
    k = picture.shape[0] / HAND_SHAPE[0]
    at = {z: picture[int(y * k), int(x * k)].tolist() for z, (y, x) in {
        "RUZ": (20, 20), "RMZ": (70, 20), "RLZ": (100, 20), "RCP": (120, 20), "RLZ inner": (120, 45),
        "LUZ": (40, 100), "LMZ": (60, 100), "LLZ": (75, 110), "LCP": (85, 110), "LLZ inner": (85, 90),
        "outside": (5, 70)}.items()}
    assert at["outside"] == [0, 0, 0]
    for level in ("UZ", "MZ", "LZ", "CP"):
        assert at["R" + level] == at["L" + level] != [0, 0, 0]                        # one colour for both sides
    assert len({tuple(at["R" + z]) for z in ("UZ", "MZ", "LZ", "CP")}) == 4
    assert at["RLZ inner"] == at["RLZ"] and at["LLZ inner"] == at["LLZ"]
    names = {t.get_text(): t.get_position()[0] / k for t in ax.texts}
    assert names["RCP"] < 33 and names["LCP"] > 100 and set(names) == set(ZONES)      # outer halves, in image pixels


# --- closing round: new variations (step 2.11) -------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6141, *EXTRA])
def test_round2_overlay_of_large_films_with_odd_sizes(tmp_path, monkeypatch, seed):
    """The hand-worked film, larger and cut to an odd size. Large films are drawn smaller; every colour stays at its
    place, and the picture still fits the masks."""
    rng, drawn, real = np.random.default_rng(seed), [], zc.save_figure
    monkeypatch.setattr(zc, "save_figure", lambda fig, path: (drawn.append(fig), real(fig, path)))
    films, rows = {}, []
    for i in range(3):
        k, less = int(rng.integers(5, 13)), [2 * int(v) + 1 for v in rng.integers(0, 9, 2)]
        masks = {n: m.repeat(k, axis=0).repeat(k, axis=1)[: -less[0], : -less[1]] for n, m in hand_masks().items()}
        shape = masks["heart"].shape
        assert shape[0] % 2 == shape[1] % 2 == 1                         # 150 k and 130 k are even
        Image.new("L", shape[::-1]).save(tmp_path / f"{i}.png")
        films[f"syn:zq{i}"] = (*shape, tmp_path / f"{i}.png", k)
        rows += zc_rows(f"syn:zq{i}", masks)
    zc.draw_overlay(list(films), {n: f[:3] for n, f in films.items()}, pd.DataFrame(rows), tmp_path / "o.png", "odd")
    for ax, (h, w, _, k) in zip(drawn[0].axes, films.values(), strict=False):
        picture = np.asarray(ax.images[0].get_array())
        scale = picture.shape[0] / h
        assert max(picture.shape) <= zc.PANEL_PIXELS + 1 and abs(picture.shape[1] / w - scale) < 0.002
        at = {z: tuple(picture[int(y * k * scale), int(x * k * scale)]) for z, (y, x) in {
            "RUZ": (20, 20), "RCP": (120, 20), "RLZ": (120, 45), "LUZ": (40, 100), "LCP": (85, 110), "LLZ": (85, 90),
            "outside": (5, 70)}.items()}
        assert at["outside"] == (0, 0, 0) and at["RUZ"] == at["LUZ"]
        assert at["RCP"] == at["LCP"] != at["RLZ"] == at["LLZ"]


def zc_rows(name, masks):
    """C07 rows of a large film; make_zones was compared with a second version of the rule in test_make_zones.py."""
    return make_zones(name, masks["right"], masks["left"], masks["heart"], 0.9, 0.7, 0.15)


@pytest.mark.parametrize("seed", [6142, *EXTRA])
def test_round2_boxes_partly_outside_the_image(tmp_path, seed):
    """Random boxes around an image with an odd size: cut at the edge, they give the IoU of counted pixels."""
    rng = np.random.default_rng(seed)
    regions = zc.region_names(ZONES_YAML)
    one = [r for r in regions if sum(z == regions[r] for z in regions.values()) == 1]
    for n in range(25):
        rows, cols = (2 * int(v) + 1 for v in rng.integers(5, 25, 2))
        ref = {r: np.sort(rng.integers(-15, 65, (2, 2)), axis=0).ravel().tolist() for r in one}
        boxes = silver_of(tmp_path / str(n), [thing(r, *b) for r, b in ref.items()], shape=(rows, cols))
        x, y = np.sort(rng.integers(0, cols, 2)), np.sort(rng.integers(0, rows, 2))
        ours = np.array([x[0], y[0], x[1], y[1]])                        # last pixel included, as in C07
        got = zc.iou(zc.half_open(ours, inclusive=True), boxes)
        for j, r in enumerate(regions):
            image = np.zeros((2, rows, cols), dtype=bool)
            image[0, y[0]: y[1] + 1, x[0]: x[1] + 1] = True
            if r in ref:
                x0, y0, x1, y1 = (max(v, 0) for v in ref[r])
                image[1, y0:y1, x0:x1] = True
            if not image[1].any():
                assert np.isnan(got[j])
            else:
                assert got[j] == pytest.approx(image.all(axis=0).sum() / image.any(axis=0).sum(), abs=1e-12)


# --- comparison of two tables (step 2.7) -------------------------------------------------------------------------

def same(world):
    films = world.with_rows[:12]
    return c07(films), c07(films)


def test_comparison_of_equal_tables(world):
    ours, theirs = same(world)
    got = zc.compare_zones(ours, theirs.sample(frac=1, random_state=6119).reset_index(drop=True))
    assert got == {"n_films_both": 12, "n_films_only_ours": 0, "n_films_only_reference": 0, "n_rows_both": 108,
                   "n_rows_equal": 108, "different": dict.fromkeys(zc.COMPARED, 0), "largest_rca_difference": 0.0}
    empty = ours.assign(rca_dice=np.nan)
    both = zc.compare_zones(empty, empty.copy())                                      # two empty values are equal
    assert both["n_rows_equal"] == 108 and both["largest_rca_difference"] is None     # there is nothing to subtract
    one = zc.compare_zones(empty, empty.assign(rca_dice=[0.9, *[np.nan] * 107]))      # an empty and a given one are not
    assert one["n_rows_equal"] == 107 and one["different"]["rca_dice"] == 1


@pytest.mark.parametrize("column", ["area_px", "bbox", "rca_dice", "quality_ok", "mask_rle"])
@pytest.mark.parametrize("seed", [6119, *EXTRA])
def test_comparison_finds_one_changed_value_in_each_column(world, column, seed):
    ours, theirs = same(world)
    i = int(np.random.default_rng(seed).integers(0, len(ours)))
    old = theirs.at[i, column]
    theirs[column] = theirs[column].astype(object)
    theirs.at[i, column] = {"area_px": lambda: old + 1, "bbox": lambda: [*old[:3], old[3] + 1],
                            "rca_dice": lambda: 0.5 if pd.isna(old) else old + 1e-6,
                            "quality_ok": lambda: not old,
                            "mask_rle": lambda: old + " 1 1"}[column]()
    got = zc.compare_zones(ours, theirs)
    assert got["n_rows_equal"] == 107 and got["different"] == dict.fromkeys(zc.COMPARED, 0) | {column: 1}


@pytest.mark.parametrize("step,n_equal", [(1.2e-16, 108), (9e-13, 108), (1.1e-12, 99), (1e-6, 99)])
@pytest.mark.parametrize("seed", [6175, *EXTRA])
def test_comparison_the_rca_may_differ_by_rounding_only(world, seed, step, n_equal):
    ours, theirs = same(world)
    ours["rca_dice"] = ours["rca_dice"].fillna(0.5)
    theirs["rca_dice"] = ours["rca_dice"].to_numpy()
    film = theirs["dicom_id"] == np.random.default_rng(seed).choice(theirs["dicom_id"].unique())
    ours.loc[film.to_numpy(), "rca_dice"], theirs.loc[film, "rca_dice"] = 0.75, 0.75 + step
    assert (ours["rca_dice"] != theirs["rca_dice"]).sum() == 9                        # one film, before the tolerance
    got = zc.compare_zones(ours, theirs)
    assert got["n_rows_equal"] == n_equal and got["different"]["rca_dice"] == 108 - n_equal
    assert got["largest_rca_difference"] == 0.75 + step - 0.75


def test_comparison_counts_films_that_are_in_one_table_only(world):
    ours, theirs = same(world)
    ids = ours["dicom_id"].unique()
    got = zc.compare_zones(ours[~ours["dicom_id"].isin(ids[:2])], theirs[~theirs["dicom_id"].isin(ids[5:6])])
    assert (got["n_films_both"], got["n_films_only_ours"], got["n_films_only_reference"]) == (9, 1, 2)
    assert got["n_rows_both"] == got["n_rows_equal"] == 81
    lost = zc.compare_zones(ours.iloc[1:], theirs)                                    # one row of a film is missing
    assert lost["n_films_both"] == 12 and lost["n_rows_both"] == 107 and lost["n_rows_equal"] == 107


def test_comparison_refuses_a_key_that_occurs_twice(world):
    ours, theirs = same(world)
    with pytest.raises((ValueError, SchemaError)):
        zc.compare_zones(pd.concat([ours, ours.iloc[:1]]), theirs)
