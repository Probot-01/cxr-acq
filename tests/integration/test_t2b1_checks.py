"""Figure, IoU table, benchmark, NIH comparison and guide of T2.B1, from start to end on invented data."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.chexmask as cm
import cxr.shared.io as io
import cxr.shared.zone_checks as zc
from cxr.shared.io import TestLockError, read_table, write_table
from tests.synthetic_zones import (
    ZONES,
    add_boxes,
    add_xrays,
    build_world,
    expected_iou,
    expected_rows,
    hand_world,
    make_masks,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t2b1_open_checks as checks  # noqa: E402
import t2b1_zones as job  # noqa: E402

NIH_CONFIG = ROOT / "configs/devrun/nih_zones.yaml"
GUIDE = ROOT / "docs/t2b1_runs.md"
EXTRA = [int(s) for s in os.environ.get("ZONE_TEST_SEEDS", "").replace(",", " ").split()]
ID = re.compile(r"z[qps]\d")
PLAN = {"usable": 24, "low_quality": 9, "heart_empty_or_not_given": 3, "lung_empty_or_not_given": 4,
        "rle_malformed": 2, "no_chexmask_row": 1}
PENDING = "not computed, decision pending"
_opened: list[str] | None = None


def _hook(event, args):
    if event == "open" and _opened is not None and isinstance(args[0], (str, bytes, Path)):
        _opened.append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    global _opened
    _opened = []
    yield _opened
    _opened = None


@pytest.fixture(scope="module", params=[6115, *EXTRA])
def world(request, tmp_path_factory):
    w = build_world(tmp_path_factory.mktemp("world"), request.param, PLAN)
    add_xrays(w, request.param)
    add_boxes(w, request.param)
    return w


@pytest.fixture
def go(tmp_path, monkeypatch, capsys, caplog):
    """go(world, parts, **changes) runs the script -> (metrics, printed text), or (message, text) with ``error``.
    ``parts`` changes single keys of the parts overlay and iou. Nothing printed or recorded may hold an id."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO)

    def _go(world, parts=None, error=None, **changes):
        made = world.checks(tmp_path / "out")
        for name, some in (parts or {}).items():
            made[name] = None if some is None else made[name] | some
        cfg = world.config(tmp_path / "run.yaml", tmp_path / "out", **(made | changes))
        if error is None:
            result = job.main(cfg)
        else:
            with pytest.raises(error) as e:
                job.main(cfg)
            result = str(e.value)
        text = capsys.readouterr()
        records = [p.read_text() for p in (tmp_path / "out/runs").rglob("*") if p.is_file()]
        table = tmp_path / "out/zone_iou.csv"
        records += [table.read_text()] if table.exists() else []
        for t in (text.out, text.err, caplog.text, str(result), *records):
            assert not ID.search(t)
        return result, text.out
    return _go


def picked(world, n=25, seed=0):
    whole = [f"{world.prefix}{f.raw}" for f in world.with_rows if all(m.any() for m in f.masks.values())]
    return zc.pick_films(whole, n, seed)


def ids_file(tmp_path):
    return pd.read_csv(tmp_path / "out/overlay_ids.csv")


def table_file(tmp_path):
    return pd.read_csv(tmp_path / "out/zone_iou.csv", keep_default_na=False, na_values={"median_iou": ""})


# --- figure and table in the script (step 2.5) -------------------------------------------------------------------

def test_script_writes_the_figure_the_list_and_the_table(go, world, tmp_path, opened):
    m, text = go(world)
    assert (tmp_path / "out/overlay.png").stat().st_size > 50_000
    films = ids_file(tmp_path)
    assert list(films["dicom_id"]) == picked(world) and list(films["number"]) == list(range(1, 26))
    assert {Path(p).stem for p in opened if "xrays" in p} == {k.removeprefix("syn:") for k in films["dicom_id"]}
    assert m["overlay"] == {"n_overlay_films": 25, "n_overlay_images_missing": 0, "n_overlay_images_unusable": 0}
    table = pd.read_csv(tmp_path / "out/zone_iou.csv")
    assert len(table) == 26 and list(table["box_set"].unique()) == ["gold", "silver"]
    want = expected_iou(world.with_rows, world.boxes, "silver")
    got = table[table["box_set"] == "silver"].reset_index(drop=True).assign(reason="")
    pd.testing.assert_frame_equal(got.drop(columns="below_bar"), want.drop(columns="below_bar"), check_dtype=False)
    n_below = int(want["below_bar"].eq(True).sum())
    assert [None if pd.isna(x) else bool(x) for x in got["below_bar"]] == list(want["below_bar"])
    assert m["iou"]["n_zones_below_bar"] == n_below and f"n_zones_below_bar: {n_below}" in text
    assert "compares two automatic methods" in text and "n_overlay_films: 25" in text
    gold = table[table["box_set"] == "gold"]
    assert (gold["reason"] == PENDING).all() and gold["median_iou"].isna().all() and PENDING in text
    for z in ZONES:
        assert f"  {z}: {want.set_index(['row_type', 'zone']).loc[('zone', z), 'median_iou'].round(3)} (" in text


# Boxes for the hand-worked film (image 150 x 130), end not included, and the IoU worked out by hand.
# Zones, as boxes: RUZ 8 10 58 50, RMZ 8 50 58 90, RLZ 8 90 58 130, RCP 8 112 33 130, LUZ 80 30 120 50,
# LMZ 80 50 120 70, LLZ 80 70 120 90, LCP 100 81 120 90, CS 50 70 90 110.
HAND_BOXES = {
    "right apical zone": [18, 10, 48, 25], "right upper lung zone": [8, 20, 58, 50],
    "right mid lung zone": [8, 50, 58, 70], "right lower lung zone": [33, 90, 83, 130],
    "right costophrenic angle": [8, 117, 33, 135], "left apical zone": [80, 30, 120, 40],
    "left upper lung zone": [80, 40, 120, 60], "left mid lung zone": [80, 50, 140, 70],
    "left lower lung zone": [0, 0, 10, 10], "cardiac silhouette": [40, 60, 100, 120]}
HAND_IOU = {
    ("zone", "RUZ"): 1.0,                                                # the box around both regions is the zone
    ("zone", "RMZ"): 1000 / 2000,                                        # exactly at the bar: no flag
    ("zone", "RLZ"): 1000 / 3000, ("zone", "RCP"): 325 / 575, ("zone", "LUZ"): 800 / 1200,
    ("zone", "LMZ"): 800 / 1000,                                         # the box is cut at column 130
    ("zone", "LLZ"): 0.0, ("zone", "CS"): 1600 / 3600,
    ("right upper lung zone", "RUZ"): 1500 / 2000, ("right apical zone", "RUZ"): 450 / 2000,
    ("left upper lung zone", "LUZ"): 400 / 1200, ("left apical zone", "LUZ"): 400 / 800}


@pytest.mark.parametrize("end_included", [False, True])
def test_script_table_of_the_hand_worked_film(go, tmp_path, end_included):
    w, name = hand_world(tmp_path / "in")
    w.silver.mkdir()
    keys = ("original_x1", "original_y1", "original_x2", "original_y2")
    things = [{"bbox_name": r} | dict(zip(keys, (x0, y0, x1 - end_included, y1 - end_included), strict=True))
              for r, (x0, y0, x1, y1) in HAND_BOXES.items()]
    raw = name.removeprefix("syn:")
    (w.silver / f"{raw}_SceneGraph.json").write_text(json.dumps({"image_id": raw, "objects": things}))
    m, text = go(w, {"overlay": None, "iou": {"box_end_included": end_included}})
    silver = table_file(tmp_path).iloc[13:]
    keys = [(r.row_type if r.row_type == "zone" else r.regions, r.zone) for r in silver.itertuples()]
    got = dict(zip(keys, silver["median_iou"], strict=True))
    assert np.isnan(got.pop(("zone", "LCP"))) and got == pytest.approx(HAND_IOU, abs=1e-12)
    flags = {k[1]: f for k, f in zip(keys, silver["below_bar"], strict=True) if k[0] == "zone"}
    assert {z for z, f in flags.items() if str(f) == "True"} == {"RLZ", "LLZ", "CS"} and flags["LCP"] == ""
    assert m["iou"]["n_zones_below_bar"] == 3 and "  RMZ: 0.5 (1 images)" in text
    assert "  LCP: no image has this zone and a box" in text and "  LLZ: 0 (1 images, below the bar)" in text


def test_script_without_images_or_boxes_says_skipped(go, world, tmp_path):
    m, text = go(world, {"overlay": None, "iou": None})
    assert "overlay: skipped" in text and "iou: skipped" in text and m["overlay"] == m["iou"] == "skipped"
    assert not list((tmp_path / "out").glob("overlay*")) and not (tmp_path / "out/zone_iou.csv").exists()
    m, text = go(world, {"overlay": None, "iou": {"silver": None}})
    assert set(table_file(tmp_path).loc[13:, "reason"]) == {"no silver boxes in the config"}


def test_script_without_a_film_for_the_figure_goes_on(go, tmp_path):
    """Every film lacks a lung or the heart: there is nothing to draw, but C07 and the table are still made."""
    w = build_world(tmp_path / "in", 6168, {"heart_empty_or_not_given": 3, "lung_empty_or_not_given": 2})
    add_xrays(w, 6168)
    add_boxes(w, 6168)
    m, text = go(w)
    assert m["overlay"]["n_overlay_films"] == 0 and "n_overlay_films: 0" in text
    assert not (tmp_path / "out/overlay.png").exists() and len(table_file(tmp_path)) == 26


def test_script_other_figure_settings_keep_the_shards(go, world, tmp_path):
    m, _ = go(world, shard_size=10)
    first = list(ids_file(tmp_path)["dicom_id"])
    again, _ = go(world, {"overlay": {"n_films": 6}, "iou": {"bar": 0.9}}, shard_size=10)
    assert again["n_shards_reused"] == m["n_shards"] == 5 and list(ids_file(tmp_path)["dicom_id"]) == first[:6]
    assert table_file(tmp_path)["iou_bar"].eq(0.9).all()


@pytest.mark.parametrize("part,key,word", [("overlay", "images_root", "overlay.images_root"),
                                           ("iou", "silver", "iou.silver"), ("iou", "regions", "iou.regions")])
def test_script_a_missing_folder_stops_before_a_mask_is_read(go, world, tmp_path, monkeypatch, part, key, word):
    """Otherwise the real run would stop after hours."""
    monkeypatch.setattr(cm, "read_row", None)
    message, _ = go(world, {part: {key: str(tmp_path / "nowhere")}}, error=FileNotFoundError)
    assert word in message and "nowhere" not in message


def test_script_silver_names_are_checked_before_a_mask_is_read(go, world, tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "read_row", None)
    (tmp_path / "silver").mkdir()
    (tmp_path / "silver/zq1.json").write_text("{}")
    message, _ = go(world, {"iou": {"silver": str(tmp_path / "silver")}}, error=zc.BoxError)
    assert "1 of 1 files" in message


@pytest.mark.parametrize("flag,lock", [(False, False), (False, True), (True, False), (True, True)])
def test_script_gold_needs_its_flag_and_the_lock(go, world, tmp_path, monkeypatch, opened, flag, lock):
    if lock:
        monkeypatch.setenv(io.UNLOCK_ENV, "1")
    if flag and not lock:
        go(world, {"iou": {"open_gold": True}}, error=TestLockError)
        assert not [p for p in opened if str(world.folder) in p]
        return
    if flag:                                                             # C07 holds no test films, so no id can match
        message, _ = go(world, {"iou": {"open_gold": True}}, error=zc.BoxError)
        assert "none of the 4 image ids in the gold file" in message
        assert [p for p in opened if p.endswith("gold.csv")]
        return
    go(world, {"iou": {"open_gold": False}})
    assert not [p for p in opened if p.endswith("gold.csv")]
    assert set(table_file(tmp_path).iloc[:13]["reason"]) == {PENDING}


def test_script_after_the_unlock_only_gold_uses_test_films(go, world, tmp_path, monkeypatch, opened):
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    m, _ = go(world, {"iou": {"open_gold": True}}, include_test=True)
    assert m["n_usable"] == PLAN["usable"] + 4
    test = {f.raw for f in world.films if f.split == "test"}
    assert not test & {Path(p).name.split("_")[0].removesuffix(".png") for p in opened if "xrays" in p or "silver" in p}
    assert list(ids_file(tmp_path)["dicom_id"]) == picked(world)
    films = sorted((f for f in world.films if f.hidden is not None), key=lambda f: f.raw)
    table, want = table_file(tmp_path), expected_iou(films, world.boxes, "gold")
    np.testing.assert_allclose(table["median_iou"][:13], want["median_iou"], atol=1e-9)
    silver = expected_iou(world.with_rows, world.boxes, "silver")
    np.testing.assert_allclose(table["median_iou"][13:], silver["median_iou"], atol=1e-9)
    assert (table["n_images"][13:].astype(int).to_numpy() == silver["n_images"].to_numpy()).all()


@pytest.mark.parametrize("key", ["fig", "ids"])
@pytest.mark.parametrize("run_type,prefix", [("real", "mimic:"), ("open", "nih:")])
def test_script_figures_of_real_runs_stay_in_interim(go, tmp_path, key, run_type, prefix):
    w = build_world(tmp_path / "in", 6115, {"usable": 3}, prefix=prefix)
    sha = hashlib.sha256(w.chexmask.read_bytes()).hexdigest()
    good = {"fig": "data/interim/a/o.png", "ids": "data/interim/a/o.csv"}
    message, _ = go(w, {"overlay": good | {key: "reports/figures/o.png"}, "iou": None}, error=ValueError,
                    run_type=run_type, chexmask_sha256=sha)
    assert f"overlay.{key}" in message and "data/interim" in message


@pytest.mark.parametrize("part,key", [("overlay", "fig"), ("overlay", "ids"), ("iou", "out")])
def test_script_outputs_do_not_replace_inputs(go, world, tmp_path, part, key):
    message, _ = go(world, {part: {key: str(world.images)}}, error=ValueError)
    assert f"{part}.{key}" in message
    message, _ = go(world, {part: {key: "data/processed/x.png"}}, error=ValueError)
    assert f"{part}.{key}" in message and "synthetic" in message


@pytest.mark.parametrize("part,change", [("overlay", {"n_films": 26}), ("overlay", {"n_films": 0}),
                                         ("iou", {"bar": 1.5}), ("iou", {"unknown": 1}),
                                         ("iou", {"open_gold": True, "gold": None})])
def test_script_refuses_settings_that_make_no_sense(go, world, part, change):
    go(world, {part: change}, error=ValidationError)


# --- closing round: new variations (step 2.11) -------------------------------------------------------------------

@pytest.mark.parametrize("seed,shard_size", [(6143, 7), (6144, 13), *((s, 9) for s in EXTRA)])
def test_round2_wide_films_other_shards_and_two_workers(go, tmp_path, seed, shard_size):
    """Films that are wider than high, a file with Windows line endings, films at half and double mask size."""
    w = build_world(tmp_path / "in", seed, {"usable": 27, "low_quality": 5, "rca_missing_or_invalid": 3},
                    landscape=True, nl="\r\n")
    add_xrays(w, seed)
    add_boxes(w, seed, end_included=True)
    m, text = go(w, {"iou": {"box_end_included": True, "bar": 0.45}, "overlay": {"n_films": 24}}, seed=seed,
                 shard_size=shard_size, workers=2)
    assert m["notes"]["n_resampled"] > 0
    assert list(ids_file(tmp_path)["dicom_id"]) == picked(w, 24, seed) and m["overlay"]["n_overlay_films"] == 24
    want, got = expected_iou(w.with_rows, w.boxes, "silver", 0.45), table_file(tmp_path).iloc[13:]
    np.testing.assert_allclose(got["median_iou"], want["median_iou"], atol=1e-9)
    np.testing.assert_allclose(got["median_iou_all"].astype(float), want["median_iou_all"], atol=1e-9)
    assert [x == "True" if x != "" else None for x in got["below_bar"].astype(str)] == list(want["below_bar"])


# --- benchmark (step 2.6) ----------------------------------------------------------------------------------------

def bench(tmp_path, runs="runs", **changes):
    cfg = yaml.safe_load((ROOT / "configs/shared/chexmask_zones_synthetic.yaml").read_text(encoding="ascii"))
    cfg["runs_dir"] = str(tmp_path / runs)
    cfg["benchmark"] |= {"films": 4, "shape": [300, 250], "workers": [1, 2]} | changes
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_benchmark_prints_time_memory_size_and_the_projection(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    m = checks.benchmark(bench(tmp_path))
    text = capsys.readouterr().out
    assert m["films"] == 4 and [w["workers"] for w in m["runs"]] == [1, 2]
    for run in m["runs"]:
        assert run["seconds_per_film"] > 0 and 30 < run["peak_mb_per_worker"] < 1000
    assert m["disk_kb_per_film"] > 0 and m["memory_kb_per_film"] > 0
    assert m["projected_memory_gb"] == pytest.approx(240_000 * m["memory_kb_per_film"] / 2**20, abs=0.06)
    last = m["runs"][-1]
    hours = 240_000 * (last["seconds_per_film"] / 8 + m["build_seconds_per_film"]) / 3600
    assert m["projected_hours"] == pytest.approx(hours, rel=0.01)
    assert m["result"] == "within the limit" and "result: within the limit" in text and "limit_hours: 12" in text
    assert not ID.search(text) and not list(tmp_path.glob("data"))
    record = pd.read_csv(tmp_path / "runs/registry.csv").iloc[-1]
    assert record["experiment"] == "T2.B1-synthetic-benchmark" and record["status"] == "ok"
    assert json.loads(Path(record["metrics_path"]).read_text())["projected_hours"] == m["projected_hours"]


def test_benchmark_says_when_the_limit_is_missed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = checks.benchmark(bench(tmp_path, workers=[1], limit_hours=0.0001), films=2)
    assert m["films"] == 2 and m["result"] == "above the limit"


def test_benchmark_uses_the_faster_make_zones(tmp_path, monkeypatch):
    """The benchmark runs make_shard, which is what a real run does. Nothing else may be measured."""
    calls = []
    monkeypatch.setattr(cm, "make_shard", lambda x: (calls.append(len(x.films)), {"n_usable": len(x.films)})[1])
    seconds, peak, n = checks.measured(cm.Job([1, 2, 3], "", None, None, "", ""))
    assert calls == [3] and n == 3 and seconds >= 0 and peak > 30


def test_benchmark_takes_invented_data_only(tmp_path):
    with pytest.raises(ValueError, match="synthetic"):
        checks.benchmark(str(ROOT / "configs/shared/chexmask_zones.yaml"))


# --- comparison with devrun_nih.py (step 2.7) --------------------------------------------------------------------

@pytest.fixture
def nih(tmp_path, monkeypatch, capsys):
    """An invented copy of what scripts/devrun_nih.py leaves behind, and a run of our script with the NIH config."""
    monkeypatch.chdir(tmp_path)
    w = build_world(tmp_path / "in", 6119, {"usable": 18, "low_quality": 4}, prefix="nih:", suffix=".png", square=True)
    folder = tmp_path / "data/processed/devrun_nih"
    folder.mkdir(parents=True)
    add_xrays(w, 6119)
    rng = np.random.default_rng(6119)
    films = [f for f in w.films if f.frontal]
    masks = {f.raw: f.masks or f.hidden or make_masks(rng, f.shape) for f in films}
    rows = [r for f in films for r in expected_rows(f"nih:{f.raw}", masks[f.raw], f.shape,
                                                    0.9 if f.rca is None else f.rca)]
    reference = pd.DataFrame(rows).sample(frac=1, random_state=6119)
    write_table("zones", reference, folder / "zones.parquet")            # no split hash, as devrun_nih.py writes it
    images = read_table("images", w.images)
    write_table("images", images[images["is_frontal"]].assign(pixel_aspect=1.22), folder / "images.parquet")
    write_table("split", read_table("split", w.split), folder / "split.parquet")
    cfg = yaml.safe_load(NIH_CONFIG.read_text(encoding="ascii"))
    (tmp_path / "data/interim/nih").mkdir(parents=True)
    w.xrays.rename(tmp_path / cfg["overlay"]["images_root"])
    (tmp_path / cfg["chexmask"]).parent.mkdir(parents=True)
    text = w.chexmask.read_text().replace("dicom_id", cfg["columns"]["id"], 1)
    (tmp_path / cfg["chexmask"]).write_text(text, newline="\n")
    cfg["chexmask_sha256"] = hashlib.sha256((tmp_path / cfg["chexmask"]).read_bytes()).hexdigest()
    path = tmp_path / "nih.yaml"
    path.write_text(yaml.safe_dump(cfg | {"workers": 1}))
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    m = job.main(str(path))
    assert m["size_check"]["result"] == "no information" and m["iou"] == "skipped"
    assert m["overlay"]["n_overlay_films"] == 22 and m["overlay"]["n_overlay_images_missing"] == 0
    capsys.readouterr()
    changed: dict[str, bytes] = {}                                       # what the test itself writes there
    yield str(path), folder, changed
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before | changed


def test_comparison_nih_equal(nih, capsys):
    m = checks.nih(nih[0])
    text = capsys.readouterr().out
    assert m["result"] == "equal" and "result: equal" in text and not ID.search(text)
    assert (m["n_test_films"], m["n_left_out"], m["n_films_both"], m["n_rows_equal"]) == (8, 8, 22, 198)
    record = pd.read_csv("data/interim/t2b1/runs/registry.csv").iloc[-1]
    assert record["experiment"] == "T2.B1-devrun-nih-comparison" and record["status"] == "ok"


def test_comparison_nih_reads_no_rows_of_test_films(nih, monkeypatch):
    seen, real = [], zc.compare_zones
    monkeypatch.setattr(checks.zc, "compare_zones", lambda a, b: (seen.append(set(b["dicom_id"])), real(a, b))[1])
    checks.nih(nih[0])
    split = read_table("split", nih[1] / "split.parquet")
    images = pd.read_parquet(nih[1] / "images.parquet")
    test = set(images.loc[images["subject_id"].isin(split.loc[split["split"] == "test", "subject_id"]), "dicom_id"])
    assert len(test) == 8 and len(seen[0]) == 22 and not seen[0] & test


@pytest.mark.parametrize("seed", [6175, *EXTRA])
def test_comparison_nih_rca_texts_with_17_decimals_are_equal(nih, capsys, seed):
    """devrun_nih.py reads the RCA with pd.read_csv, we read it with float(). Before version 3.1, pandas reads many
    such texts a little differently (up to 2.2e-16). Newer versions read them like float(); then the test itself moves
    every second value of the reference by one step."""
    cfg = yaml.safe_load(Path(nih[0]).read_text())
    name, rca = cfg["columns"]["id"], cfg["columns"]["rca"]
    source, rng = Path(cfg["chexmask"]), np.random.default_rng(seed)
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = {row[name]: f"{rng.uniform(0.71, 0.99):.2f}" + "".join(map(str, rng.integers(0, 10, 15))) for row in rows}
    for row in rows:                                                     # also the rows that nobody needs, so that
        row[rca] = texts[row[name]]                                      # pandas sees a column of numbers
    with source.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    path = Path("nih17.yaml")
    path.write_text(yaml.safe_dump(cfg | {"chexmask_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                          "shard_dir": "data/interim/t2b1/shards17"}))
    job.main(str(path))
    ours = pd.read_parquet(cfg["out"]).drop_duplicates("dicom_id").set_index("dicom_id")["rca_dice"]
    read = pd.concat(pd.read_csv(source, usecols=[name, rca], chunksize=5000))       # as in devrun_nih.py
    read = read.drop_duplicates()                                        # two films stand in the file more than once
    assert read[rca].dtype == float
    theirs = pd.Series(read[rca].to_numpy(), index="nih:" + read[name].str.removesuffix(".png"))
    if (theirs[ours.index] == ours).all():
        theirs[ours.index[::2]] = np.nextafter(ours.iloc[::2], 0)
    gap = (theirs[ours.index] - ours).abs()
    assert len(ours) == 22 and (gap > 0).any()                           # without the tolerance they are different
    target = nih[1] / "zones.parquet"
    df = pd.read_parquet(target)
    df["rca_dice"], df["quality_ok"] = df["dicom_id"].map(theirs), True
    write_table("zones", df, target)
    nih[2]["zones.parquet"] = target.read_bytes()
    capsys.readouterr()
    m = checks.nih(str(path))
    assert m["result"] == "equal" and m["n_rows_equal"] == 198 and not any(m["different"].values())
    assert m["largest_rca_difference"] == gap.max() < 1e-15
    assert f"largest_rca_difference: {gap.max()}" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["one value", "the RCA of one film", "a film is missing", "a row is missing"])
def test_comparison_nih_different(nih, capsys, change):
    path = nih[1] / "zones.parquet"
    df = pd.read_parquet(path)
    split, images = read_table("split", nih[1] / "split.parquet"), pd.read_parquet(nih[1] / "images.parquet")
    ours = images.loc[~images["subject_id"].isin(split.loc[split["split"] == "test", "subject_id"]), "dicom_id"]
    i = df.index[df["dicom_id"] == ours.iloc[0]][0]
    df = {"one value": lambda: df.assign(area_px=df["area_px"] + (df.index == i)),
          "the RCA of one film": lambda: df.assign(
              rca_dice=(df["rca_dice"] - 1e-6 * (df["dicom_id"] == ours.iloc[0])).abs()),
          "a film is missing": lambda: df[df["dicom_id"] != ours.iloc[0]],
          "a row is missing": lambda: df.drop(index=i)}[change]()
    write_table("zones", df.reset_index(drop=True), path)
    nih[2]["zones.parquet"] = path.read_bytes()
    m = checks.nih(nih[0])
    assert m["result"] == "different" and "result: different" in capsys.readouterr().out
    assert m["different"]["area_px"] == int(change == "one value")
    assert m["different"]["rca_dice"] == 9 * (change == "the RCA of one film")
    assert m["largest_rca_difference"] == pytest.approx(1e-6 * (change == "the RCA of one film"), abs=1e-12)


def test_comparison_nih_takes_open_runs_only(tmp_path):
    with pytest.raises(ValueError, match="open"):
        checks.nih(str(ROOT / "configs/shared/chexmask_zones_synthetic.yaml"))


def test_comparison_nih_config_values():
    cfg = job.load_config(NIH_CONFIG, job.ZoneConfig)
    assert (cfg.run_type, cfg.id_prefix, cfg.id_suffix, cfg.include_test) == ("open", "nih:", ".png", False)
    assert cfg.chexmask_sha256 == "48766ab0268235d63666bb2bacbd9f642b33fce7c1be40b9e1ecb381605545fa"
    assert "MIMIC" not in cfg.chexmask and cfg.columns.id == "Image Index" and cfg.iou is None
    real = job.load_config(ROOT / "configs/shared/chexmask_zones.yaml", job.ZoneConfig)
    assert cfg.settings == real.settings and cfg.seed == real.seed


# --- guide and git-ignore (step 2.8) -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["shared/chexmask_zones", "shared/chexmask_zones_synthetic", "devrun/nih_zones"])
def test_guide_every_output_is_git_ignored(name):
    cfg = job.load_config(ROOT / f"configs/{name}.yaml", job.ZoneConfig)
    paths = [cfg.out, f"{cfg.shard_dir}/shard_00000.parquet", f"{cfg.shard_dir}/{job.LIST}",
             f"{cfg.runs_dir}/registry.csv", cfg.overlay.fig, cfg.overlay.ids, *([cfg.iou.out] if cfg.iou else [])]
    for path in paths:
        assert subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0, path


def guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def test_guide_names_only_files_that_exist():
    folders = "configs|scripts|src|tests|docs|GUIDE_docs"
    names = set(re.findall(rf"(?<![\w/.-])(?:{folders})/[\w./-]+\.(?:yaml|py|md)", guide()))
    assert len(names) >= 6
    missing = [n for n in names if not (ROOT / n).exists()]
    assert not missing


def test_guide_names_only_config_keys_that_exist():
    cfg = job.load_config(ROOT / "configs/shared/chexmask_zones.yaml", job.ZoneConfig).model_dump()
    keys = set(re.findall(r"`((?:overlay|iou|settings|columns|dataset)\.\w+)`", guide()))
    assert len(keys) >= 4
    for key in keys:
        part, name = key.split(".")
        assert name in cfg[part], key
    for key in ("shard_dir", "chexmask_sha256", "include_test", "runs_dir", "workers"):
        assert key in cfg


def test_guide_has_the_sha_of_the_nih_config_and_no_mimic_download():
    cfg = job.load_config(NIH_CONFIG, job.ZoneConfig)
    kaggle = guide().split("## Part 2")[0]
    assert cfg.chexmask_sha256 in kaggle and set(re.findall(r"\b[0-9a-f]{64}\b", kaggle)) == {cfg.chexmask_sha256}
    for cell in re.findall(r"```(?:python|bash)\n(.*?)```", kaggle, re.S):
        assert "MIMIC" not in cell.upper() and not ID.search(cell)
    assert "ZONE_TEST_SEEDS" in kaggle and all(str(s) in kaggle for s in (6151, 6152, 6153, 6154))


def test_guide_opens_no_silver_file_of_a_test_patient():
    """The commands that look into silver files take the image ids from read_table, which leaves test patients out."""
    cells = [c for c in re.findall(r"```bash\n(.*?)```", guide(), re.S) if "json.loads" in c]
    assert len(cells) == 1 and "split_df=split" in cells[0] and "iterdir" not in cells[0] and "glob" not in cells[0]


@pytest.mark.parametrize("end_included", [False, True])
def test_guide_silver_commands_tell_the_two_conventions_apart(tmp_path, end_included):
    """The Python part of section 2.2, run on invented files at the paths of the guide."""
    code = re.search(r"python - <<'END'\n(.*?)\nEND\n", guide(), re.S).group(1)
    w = build_world(tmp_path / "in", 6117, {"usable": 9, "low_quality": 3}, prefix="mimic:")
    add_boxes(w, 6117, end_included)
    for source, target in ((w.silver, "data/raw/chest-imagenome/silver_dataset/scene_graph"),
                           (w.split, "data/processed/split/split.parquet"),
                           (w.images, "data/processed/manifest/images.parquet")):
        (tmp_path / target).parent.mkdir(parents=True, exist_ok=True)
        source.rename(tmp_path / target)
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stderr                            # a file of a test patient would stop it
    want = rf"Counter\({{'width - \(x2 - x1\) = {int(end_included)}': \d+, 'files': \d+}}\)"
    assert re.fullmatch(want, done.stdout.strip())


def test_guide_number_of_files_in_the_zip(nih, tmp_path, capsys):
    """Cell 9, run after the three runs of the guide: benchmark (cell 5), zones and comparison (cell 8)."""
    checks.benchmark(bench(tmp_path, runs="data/interim/t2b1_synthetic/runs", workers=[1]), films=2)
    checks.nih(nih[0])
    capsys.readouterr()
    cell = next(c for c in re.findall(r"```python\n(.*?)```", guide(), re.S) if "t2b1_kaggle.zip" in c)
    target = tmp_path / "t2b1_kaggle.zip"
    exec(cell.replace("/kaggle/working/t2b1_kaggle.zip", target.as_posix()),
         {"REPO": str(tmp_path), "Path": Path, "zipfile": zipfile})
    printed = capsys.readouterr().out.strip()
    assert zipfile.ZipFile(target).testzip() is None and printed.endswith("files in t2b1_kaggle.zip")
    assert f"`{printed}`" in guide()


def test_guide_explains_the_rca_difference_and_the_open_form_of_the_gold_ids():
    cell8 = guide().split("**Cell 8.")[1].split("**Cell 9.")[0]
    assert "`largest_rca_difference: " in cell8 and "1e-12" in cell8
    lines = [x for x in re.split(r"\n\n|\n(?=- )", guide()) if "D-T2B1-4" in x]
    assert lines and all("NOT VERIFIED" in x and "gold" in x for x in lines)


def test_guide_python_cells_have_no_syntax_error():
    cells = re.findall(r"```python\n(.*?)```", guide(), re.S)
    assert len(cells) >= 5
    for cell in cells:
        compile(cell, "cell", "exec")


def test_guide_script_options_exist():
    """Every command of the guide that starts one of our two scripts uses options that the script knows."""
    known = {"t2b1_zones.py": {"--config"}, "t2b1_open_checks.py": {"--config", "--films", "--workers"}}
    calls = re.findall(r"scripts/(t2b1_\w+\.py)([^\n`\"']*)", guide())
    assert calls
    for script, rest in calls:
        assert set(re.findall(r"--[a-z-]+", rest)) <= known[script]
