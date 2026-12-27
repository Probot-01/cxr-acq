"""src/cxr/shared/chexmask.py: from a CheXmask file to the rows of one shard (T2.B1). Invented masks only."""

from __future__ import annotations

import os
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import cxr.shared.chexmask as cm
from cxr.shared.io import read_metadata, read_table
from tests.synthetic_zones import (
    BAD_RCA,
    COLUMNS,
    FORMS,
    MALFORMED,
    NINE_ROWS,
    PLAN,
    build_world,
    cells,
    csv_text,
    expected_rows,
    make_masks,
    nearest,
    rect,
    rle,
)

EXTRA = [int(s) for s in os.environ.get("ZONE_TEST_SEEDS", "").replace(",", " ").split()]
NAMES = cm.Columns(id="dicom_id", right_lung="Right Lung", left_lung="Left Lung", heart="Heart", height="Height",
                   width="Width", rca="Dice RCA (Mean)")
SETTINGS = cm.ZoneSettings(rca_min=0.7, cp_fraction=0.15, shape_tolerance=0.01, max_misfit=0.05, coverage_bar=0.95)


# --- the invented data itself (step 1.1) -------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6109, *EXTRA])
def test_invented_tables_pass_their_contracts(tmp_path, seed):
    world = build_world(tmp_path, seed)
    images, split = read_table("images", world.images), read_table("split", world.split)
    assert images["dicom_id"].str.startswith("syn:").all() and split["subject_id"].str.startswith("syn:").all()
    assert set(split["split"]) == {"fit", "val", "cal_p1", "cal_p2", "test"}
    table = pd.read_csv(world.chexmask, dtype=str)
    assert list(table.columns) == list(COLUMNS) and len(table) == world.counts["n_rows_in_file"]


@pytest.mark.parametrize("seed", [6109, *EXTRA])
def test_invented_films_hold_every_reason_the_stated_number_of_times(tmp_path, seed):
    world = build_world(tmp_path, seed)
    found = Counter(f.reason or "usable" for f in world.films if f.frontal and f.split != "test")
    assert found == PLAN and len(set(PLAN.values())) == len(PLAN)        # different numbers, so none can be mixed up
    assert sum(PLAN.values()) == world.counts["n_frontal"]
    assert sum(f.two_problems for f in world.films) >= 6


@pytest.mark.parametrize("seed", [6109, *EXTRA])
def test_invented_masks_take_all_special_forms(seed):
    rng = np.random.default_rng(seed)
    films = {form: make_masks(rng, (72, 60), form) for form in FORMS}
    widths = films["uneven"]["right"].sum(axis=1)
    assert len(set(widths[widths > 0].tolist())) > 1
    rows = np.flatnonzero(films["two_pieces"]["right"].any(axis=1))
    assert (np.diff(rows) > 1).any()
    assert (films["heart_over_lung"]["heart"] & films["heart_over_lung"]["right"]).any()
    assert films["edge"]["right"][0].any() and films["edge"]["right"][:, 0].any() and films["edge"]["left"][:, -1].any()


def test_invented_files_depend_on_the_seed_only(tmp_path):
    a, b, c = (build_world(tmp_path / n, s) for n, s in (("a", 6109), ("b", 6109), ("c", 6110)))
    assert a.chexmask.read_bytes() == b.chexmask.read_bytes() != c.chexmask.read_bytes()
    assert read_table("images", a.images).equals(read_table("images", b.images))


# --- row positions (step 1.4) ------------------------------------------------------------------------------------

def invented_rows(seed, several_lines, ids=("zq01", "zq02", "zq03", "zq02", "zq05")):
    rng = np.random.default_rng(seed)
    out = []
    for i, name in enumerate(ids):
        lines = i % 2 == 0 if several_lines == "mixed" else several_lines
        m = make_masks(rng, (24, 30), FORMS[i % 4])
        out.append({"dicom_id": name} | cells(rng, m, several_lines=lines))
    return out


def save(tmp_path, text):
    path = tmp_path / "masks.csv"
    path.write_bytes(text.encode())
    return path


def no_content(error, *more):
    """No id and nothing of a row in an error message."""
    text = str(error.value)
    assert "zq" not in text and not any(m in text for m in more)
    assert not any(part.isdigit() and len(part) > 2 for part in text.replace(",", " ").split())


@pytest.mark.parametrize("seed", [6123, *EXTRA])
@pytest.mark.parametrize("last_ending", [True, False])
@pytest.mark.parametrize("several_lines", [False, True, "mixed"])
@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_positions_give_the_rows_of_pandas(tmp_path, nl, several_lines, last_ending, seed):
    path = save(tmp_path, csv_text(invented_rows(seed, several_lines), nl, last_ending))
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    index = cm.index_rows(path, NAMES, {"zq01", "zq02", "zq03", "zq05"})
    assert index.n_rows == len(table) == 5
    assert {k: len(v) for k, v in index.places.items()} == Counter(table["dicom_id"])
    for name, places in index.places.items():
        want = table[table["dicom_id"] == name]
        for place, (_, row) in zip(places, want.iterrows(), strict=True):
            fields = cm.read_row(path, place.start, place.length, name, index.layout)
            assert fields == {role: row[column] for role, column in NAMES.model_dump().items()}
            assert (place.height, place.width) == (24, 30)


def test_positions_keep_only_the_ids_that_are_wanted(tmp_path):
    index = cm.index_rows(save(tmp_path, csv_text(invented_rows(6123, "mixed"))), NAMES, {"zq03", "zq99"})
    assert index.n_rows == 5 and list(index.places) == ["zq03"]


def test_positions_tell_same_and_different_duplicates_apart(tmp_path):
    a, b = invented_rows(6123, True, ("zq01", "zq02"))
    rows = [a, b, a, b | {"Landmarks": "[[1 2]]"}]
    index = cm.index_rows(save(tmp_path, csv_text(rows)), NAMES, {"zq01", "zq02"})
    assert [len({p.digest for p in index.places[k]}) for k in ("zq01", "zq02")] == [1, 2]


CUTS = {"in the array, at the end": lambda t: t[: t.rindex("] [") if "] [" in t else t.rindex("]\n [")],
        "after the array, at the end": lambda t: t[: t.rindex(",")],
        "in the array, in the middle": lambda t: _cut_second(t, 0.0),
        "after the array, in the middle": lambda t: _cut_second(t, 0.9)}


def _cut_second(text, where):
    """Cut the second of three rows: inside its number array, or near its end."""
    a, b = text.index("\nzq02"), text.index("\nzq03")
    array = text.index("\n [", a)
    return text[: array if where == 0 else a + int(where * (b - a))] + text[b:]


@pytest.mark.parametrize("kind", CUTS)
def test_positions_refuse_a_row_that_is_cut_off(tmp_path, kind):
    rows = invented_rows(6123, True, ("zq01", "zq02", "zq03"))
    path = save(tmp_path, CUTS[kind](csv_text(rows)))
    with pytest.raises(cm.ChexmaskError, match="cut off or malformed") as e:
        cm.index_rows(path, NAMES, {"zq01"})                              # also if the row itself is not wanted
    no_content(e)


@pytest.mark.parametrize("role", list(cm.Columns.model_fields))
def test_positions_need_every_column_once(tmp_path, role):
    column = getattr(NAMES, role)
    rows = invented_rows(6123, False)
    path = save(tmp_path, csv_text(rows, columns=[c for c in COLUMNS if c != column]))
    with pytest.raises(cm.ChexmaskError, match="columns") as e:
        cm.index_rows(path, NAMES, {"zq01"})
    assert column in str(e.value)
    no_content(e)
    with pytest.raises(cm.ChexmaskError, match="columns"):
        cm.index_rows(save(tmp_path, csv_text(rows, columns=[*COLUMNS, column])), NAMES, {"zq01"})


def test_positions_that_lead_to_another_row_stop(tmp_path):
    path = save(tmp_path, csv_text(invented_rows(6123, "mixed")))
    index = cm.index_rows(path, NAMES, {"zq01", "zq03"})
    one, three = index.places["zq01"][0], index.places["zq03"][0]
    for start, length in ((three.start, three.length), (one.start, one.length + three.length),
                          (one.start, one.length - 9), (one.start + 1, one.length - 1), (10**9, 50), (one.start, 0)):
        with pytest.raises(cm.ChexmaskError) as e:
            cm.read_row(path, start, length, "zq01", index.layout)
        no_content(e)


def test_positions_refuse_bytes_that_are_no_text(tmp_path):
    path = tmp_path / "masks.csv"
    path.write_bytes(csv_text(invented_rows(6123, False)).encode() + b"zq09,\xff\xfe")
    with pytest.raises(cm.ChexmaskError) as e:
        cm.index_rows(path, NAMES, {"zq01"})
    no_content(e)


# --- the RLE check and the RCA value (step 1.5) ------------------------------------------------------------------

@pytest.mark.parametrize("text", [*MALFORMED.values(), "7", "1_0 3", "+3 2", "3 2 - 4", "99999999999999999999 2",
                                  "2 99999999999999999999", "9223372036854775807 9223372036854775807", "21 1", "16 6"])
def test_rle_that_is_malformed_is_refused(text):
    with pytest.raises(cm.MaskError) as e:
        cm.check_rle(text, (4, 5))
    assert text not in str(e.value)


@pytest.mark.parametrize("text", ["1 1", "16 5", "20 1", "1 20", " 3 2  9 4 ", "3 2\n9 4"])
def test_rle_may_end_exactly_at_the_last_pixel(text):
    cm.check_rle(text, (4, 5))


@pytest.mark.parametrize("seed", [6102, 6103, *EXTRA])
def test_rle_of_random_masks_passes_and_one_error_is_found(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        shape = (int(rng.integers(5, 60)), int(rng.integers(5, 60)))
        mask = (rng.random(shape) < 0.3).astype(np.uint8)
        mask[0, 0] = 1
        good = rle(mask).split()
        cm.check_rle(" ".join(good), shape)
        i = 2 * int(rng.integers(0, len(good) // 2))
        errors = [good[:i] + good[i + 1:], good[:i] + ["0"] + good[i + 1:], good[:i + 1] + ["-4"] + good[i + 2:],
                  good[:i] + ["2.5"] + good[i + 1:], [*good, str(shape[0] * shape[1]), "2"]]
        for broken in errors:
            with pytest.raises(cm.MaskError):
                cm.check_rle(" ".join(broken), shape)


@pytest.mark.parametrize("text,value,problem", [
    ("0.7", 0.7, None), ("0.6999999", 0.6999999, None), ("0", 0.0, None), ("1", 1.0, None), ("1.0", 1.0, None),
    ("", None, "missing"), ("  ", None, "missing"), ("1.0000001", None, "invalid"), ("1_0", None, "invalid"),
    ("-inf", None, "invalid"), *((t, None, "invalid") for t in BAD_RCA)])
def test_rca_is_a_number_from_0_to_1(text, value, problem):
    assert cm.read_rca(text) == (value, problem)


# --- shapes and the size check (step 1.6) ------------------------------------------------------------------------

@pytest.mark.parametrize("a,b,same", [
    ((100, 80), (100, 80), True), ((100, 80), (50, 40), True), ((100, 80), (300, 240), True),
    ((100, 80), (80, 100), False), ((1000, 1000), (1000, 1010), True), ((1000, 1010), (1000, 1000), True),
    ((1000, 1000), (1000, 1011), False), ((1000, 1011), (1000, 1000), False), ((3000, 2500), (3000, 2524), True),
    ((3000, 2500), (3000, 2526), False)])
def test_shapes_are_the_same_up_to_the_tolerance(a, b, same):
    assert cm.same_shape(a, b, 0.01) is same


@pytest.mark.parametrize("seed", [6104, *EXTRA])
def test_shapes_are_resampled_to_the_nearest_pixel(seed):
    rng = np.random.default_rng(seed)
    for form in FORMS:
        m = make_masks(rng, (60, 48), form)["right"]
        for shape in ((60, 48), (120, 96), (30, 24), (90, 72), (75, 60), (41, 33), (200, 160)):
            got = cm.resize_mask(m, shape)
            assert got.shape == shape and set(np.unique(got)) <= {0, 1} and np.array_equal(got, nearest(m, shape))


def sizes(pairs):
    """Films and index from (image size, mask size); a mask size may be None (no row) or hold None (invalid)."""
    films = [cm.Film(f"syn:zq{i}", f"zq{i}", *image, True) for i, (image, _) in enumerate(pairs)]
    places = {f"zq{i}": [cm.Place(0, 1, *mask, b"x")] for i, (_, mask) in enumerate(pairs) if mask}
    return films, cm.Index(None, len(places), places)


def random_shape(rng):
    return int(rng.integers(2000, 3000)), int(rng.integers(1500, 1900))


@pytest.mark.parametrize("seed", [6105, *EXTRA])
@pytest.mark.parametrize("n_exchanged,result", [(0, "pass"), (5, "pass"), (6, "stop"), (100, "stop")])
def test_shapes_that_fit_only_when_exchanged_stop_above_the_limit(seed, n_exchanged, result):
    rng = np.random.default_rng(seed)
    images = [random_shape(rng) for _ in range(100)]
    pairs = [(s, s[::-1] if i < n_exchanged else s) for i, s in enumerate(images)]
    counts, got = cm.size_check(*sizes(pairs), SETTINGS)
    assert got == result
    assert counts == {"n_sizes_checked": 100, "n_fit": 100 - n_exchanged, "n_fit_exchanged": n_exchanged,
                      "n_fit_neither": 0, "n_square": 0}


@pytest.mark.parametrize("seed", [6120, *EXTRA])
def test_shapes_of_square_films_do_not_hide_an_exchange(seed):
    rng = np.random.default_rng(seed)
    square = [((n, n + int(rng.integers(0, 10))),) * 2 for n in rng.integers(1000, 3000, 90).tolist()]
    exchanged = [(s, s[::-1]) for s in (random_shape(rng) for _ in range(10))]
    counts, result = cm.size_check(*sizes(square + exchanged), SETTINGS)
    assert result == "stop" and counts["n_square"] == 90
    assert counts["n_fit_exchanged"] == counts["n_sizes_checked"] == 10
    counts, result = cm.size_check(*sizes(square), SETTINGS)
    assert result == "no information" and counts["n_square"] == 90 and counts["n_sizes_checked"] == 0


def test_shapes_are_checked_only_for_films_with_one_valid_size():
    pairs = [((200, 100), (200, 100)), ((200, 100), None), ((200, 100), (None, 100)), ((0, 0), (200, 100)),
             ((200, 100), (100, 100)), ((200, 100), (200, 100))]
    films, index = sizes(pairs)
    index.places["zq5"].append(cm.Place(9, 1, 100, 200, b"y"))            # a second, different row
    counts, _ = cm.size_check(films, index, SETTINGS)
    assert counts == {"n_sizes_checked": 2, "n_fit": 1, "n_fit_exchanged": 0, "n_fit_neither": 1, "n_square": 0}


# --- one film and one shard (step 1.7) ---------------------------------------------------------------------------

def as_films(world):
    return [cm.Film(world.prefix + f.raw, f.raw + world.suffix, *f.shape, f.split is not None)
            for f in world.films if f.frontal and f.split != "test"]


def as_fields(row):
    return {"id": "", **{role: row[column] for role, column in NAMES.model_dump().items() if role != "id"}}


@pytest.mark.parametrize("seed", [6110, *EXTRA])
def test_films_get_the_first_reason_that_applies(tmp_path, seed):
    world = build_world(tmp_path, seed)
    films = as_films(world)
    index = cm.index_rows(world.chexmask, NAMES, {f.csv_id for f in films if f.in_split})
    early = cm.table_reasons(films, index, SETTINGS)
    want = {world.prefix + f.raw: f for f in world.films}
    assert early == {k: f.reason for k, f in want.items() if f.reason in tuple(PLAN)[1:7]}
    for film in films:
        if film.dicom_id in early:
            continue
        plan = want[film.dicom_id]
        got = cm.film_rows(as_fields(plan.rows[0]), film, SETTINGS)
        assert got.reason == plan.reason
        assert (got.rows is not None) == (plan.reason is None or plan.reason in NINE_ROWS)
        if got.rows is not None:
            assert got.rows == expected_rows(film.dicom_id, plan.masks, plan.shape, plan.rca)
            assert ("n_mirrored" in got.notes, "n_resampled" in got.notes) == (plan.mirrored, plan.resampled)


@pytest.mark.parametrize("gone,reason", [
    ((), None), (("right",), "lung_empty_or_not_given"), (("left",), "lung_empty_or_not_given"),
    (("heart",), "heart_empty_or_not_given"), (("right", "left"), "lung_empty_or_not_given"),
    (("left", "heart"), "lung_empty_or_not_given"), (("right", "left", "heart"), "mask_missing")])
def test_films_with_one_two_and_three_empty_cells(gone, reason):
    rng = np.random.default_rng(6110)
    m = make_masks(rng, (60, 50))
    row = cells(rng, m, **dict.fromkeys(gone, ""))
    got = cm.film_rows(as_fields(row), cm.Film("syn:zq1", "zq1", 60, 50, True), SETTINGS)
    assert got.reason == reason
    if reason == "mask_missing":
        assert got.rows is None
    else:
        assert got.rows == expected_rows("syn:zq1", m | {k: np.zeros_like(m[k]) for k in gone}, (60, 50), 0.9)


@pytest.mark.parametrize("seed", [6121, *EXTRA])
def test_films_with_exchanged_sides_are_counted_and_not_changed(seed):
    rng = np.random.default_rng(seed)
    m = make_masks(rng, (60, 50))
    mirrored = m | {"right": m["left"], "left": m["right"]}
    film = cm.Film("syn:zq1", "zq1", 60, 50, True)
    normal, other = (cm.film_rows(as_fields(cells(rng, x)), film, SETTINGS) for x in (m, mirrored))
    assert "n_mirrored" not in normal.notes and "n_mirrored" in other.notes and other.reason is None
    assert other.rows == expected_rows("syn:zq1", mirrored, (60, 50), 0.9)


@pytest.mark.parametrize("mask_rows,image_rows,reason", [(2, 60, "lung_too_small"), (3, 60, None),
                                                        (4, 30, "lung_too_small"), (6, 30, None)])
def test_films_with_a_flat_lung_are_refused_before_and_after_resampling(mask_rows, image_rows, reason):
    """The mask has 60 rows. 2 of them are too few even if they become 4; 4 are too few if they become 2."""
    image = (image_rows, image_rows * 50 // 60) if image_rows < 60 else (120, 100)
    m = {"right": rect((60, 50), 20, 20 + mask_rows, 4, 20), "left": rect((60, 50), 10, 50, 28, 46),
         "heart": rect((60, 50), 30, 50, 20, 30)}
    got = cm.film_rows(as_fields(cells(np.random.default_rng(0), m)), cm.Film("syn:zq1", "zq1", *image, True), SETTINGS)
    assert got.reason == reason and (got.rows is None) == (reason is not None)


def test_films_whose_lung_disappears_in_a_smaller_image_are_refused():
    m = {"right": rect((60, 50), 10, 50, 4, 5), "left": rect((60, 50), 10, 50, 28, 46),
         "heart": rect((60, 50), 30, 50, 20, 30)}                          # one column wide, and column 4 is not drawn
    got = cm.film_rows(as_fields(cells(np.random.default_rng(0), m)), cm.Film("syn:zq1", "zq1", 30, 25, True), SETTINGS)
    assert got.rows is None and got.reason == "lung_too_small"


@pytest.mark.parametrize("seed", [6110, *EXTRA])
def test_films_of_one_shard_are_saved_as_c07(tmp_path, seed):
    world = build_world(tmp_path, seed)
    films = sorted(as_films(world))
    index = cm.index_rows(world.chexmask, NAMES, {f.csv_id for f in films if f.in_split})
    early = cm.table_reasons(films, index, SETTINGS)
    todo = [(f, index.places[f.csv_id][0]) for f in films if f.dicom_id not in early]
    table = tmp_path / "shard.parquet"
    info = cm.make_shard(cm.Job(todo, str(world.chexmask), index.layout, SETTINGS, str(table), "abc"))
    got = cm.read_zones(table, "abc")
    want = pd.DataFrame(world.expected).astype(got.dtypes)
    pd.testing.assert_frame_equal(got.assign(bbox=got["bbox"].map(list)), want)
    assert info["n_films"] == len(todo) and info["n_with_rows"] == len(world.with_rows)
    late = {k: v for k, v in world.plan.items() if k in tuple(PLAN)[7:]}
    assert info["reasons"] == late
    assert info["notes"] == {k: v for k, v in world.counts.items() if k in cm.NOTES}
    assert read_metadata(table)["cxr.split_hash"] == "abc" and not list(tmp_path.glob("*.tmp"))


# --- second round: new variations (step 1.14) ---------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6132, *EXTRA])
@pytest.mark.parametrize("scale", ["half", "double", "three halves"])
@pytest.mark.parametrize("wide", [False, True])
def test_round2_films_of_another_size_with_every_form(seed, scale, wide):
    rng = np.random.default_rng(seed)
    for form in FORMS:
        size = tuple(4 * int(n) for n in (rng.integers(9, 13), rng.integers(14, 19)))
        size = size if wide else size[::-1]
        image = {"half": tuple(2 * n for n in size), "double": tuple(n // 2 for n in size),
                 "three halves": tuple(3 * n // 2 for n in size)}[scale]
        m = make_masks(rng, size, form)
        got = cm.film_rows(as_fields(cells(rng, m, "0.75")), cm.Film("syn:zq1", "zq1", *image, True), SETTINGS)
        assert got.reason is None and "n_resampled" in got.notes
        assert got.rows == expected_rows("syn:zq1", m, image, 0.75)


LATE = tuple(PLAN)[7:]


def with_problems(rng, problems):
    """One row with several of the reasons 7 to 13. Every problem gets a cell of its own."""
    m = make_masks(rng, (60, 50), FORMS[int(rng.integers(0, 4))])
    free = [str(k) for k in rng.permutation(["right", "left"])]
    texts, rca = {}, "0.9"
    if "heart_empty_or_not_given" in problems:
        texts["heart"] = ""
    if "lung_empty_or_not_given" in problems:
        texts[free.pop()] = ""
    if "lung_too_small" in problems:
        k = free.pop()
        m[k] = rect((60, 50), 30, 30 + int(rng.integers(1, 3)), 5, 12)
    if "rle_malformed" in problems:
        cell = "heart" if "heart" not in texts else free.pop()
        texts[cell] = list(MALFORMED.values())[int(rng.integers(0, len(MALFORMED)))]
    if "mask_missing" in problems:
        texts = {"right": "", "left": "", "heart": ""}
    if "low_quality" in problems:
        rca = "0.3"
    if "rca_missing_or_invalid" in problems:
        rca = ["", *BAD_RCA][int(rng.integers(0, 6))]
    return cells(rng, m, rca, **texts)


@pytest.mark.parametrize("seed", [6133, *EXTRA])
def test_round2_every_pair_of_problems_gives_the_earlier_reason(seed):
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for i, a in enumerate(LATE) for b in LATE[i + 1:]
             if (a, b) != ("rca_missing_or_invalid", "low_quality")                  # one value cannot be both
             and not (a == "rle_malformed" and b == "mask_missing")                  # nor can an empty text
             and not (a == "mask_missing" and b in LATE[2:5])]                       # nor can three empty masks
    assert len(pairs) == 16
    for pair in pairs:
        got = cm.film_rows(as_fields(with_problems(rng, pair)), cm.Film("syn:zq1", "zq1", 60, 50, True), SETTINGS)
        assert got.reason == pair[0], pair


@pytest.mark.parametrize("seed", [6133, *EXTRA])
def test_round2_every_pair_of_table_problems_gives_the_earlier_reason(seed):
    rng = np.random.default_rng(seed)
    early = tuple(PLAN)[1:7]
    for i, first in enumerate(early):
        for second in early[i + 1:]:
            problems, (h, w) = {first, second}, random_shape(rng)
            mask = [w, h] if "shape_mismatch" in problems else [h, w]
            if "mask_size_invalid" in problems:
                mask[int(rng.integers(0, 2))] = None
            image = (0, 0) if "image_size_zero" in problems else (h, w)
            places = [cm.Place(0, 9, *mask, b"a")] * (1 + ("duplicates_differ" in problems))
            if "duplicates_differ" in problems:
                places[1] = places[1]._replace(digest=b"b")
            index = cm.Index(None, 1, {} if "no_chexmask_row" in problems else {"zq1": places})
            film = cm.Film("syn:zq1", "zq1", *image, "patient_not_in_split" not in problems)
            assert cm.table_reasons([film], index, SETTINGS) == {"syn:zq1": first}, (first, second)
