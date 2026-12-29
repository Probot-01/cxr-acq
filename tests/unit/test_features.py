"""T2.B2, from a film to its zone features (src/cxr/shared/features.py), on invented films and with a stand-in encoder.

Fixed seeds: 6251 to 6256, 6261, 6263, 6271 to 6274. More seeds: FEATURE_TEST_SEEDS="6291 6292". Nothing is downloaded.
"""

from __future__ import annotations

import ast
import functools
import os
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cxr.shared import features as F
from cxr.shared.zone_checks import _grey
from tests import synthetic_features as S
from tests.synthetic_zones import FORMS, box, make_masks, rle, zones_by_pixel

ROOT = Path(__file__).resolve().parents[2]
ROUND_2 = [6271, 6272, 6273, 6274]
EXTRA = ROUND_2 + [int(s) for s in os.environ.get("FEATURE_TEST_SEEDS", "").replace(",", " ").split()]


def reason_of(path: Path, rows: int, cols: int) -> str | None:
    try:
        F.read_grey(path, rows, cols)
    except F.ImageProblem as problem:
        return problem.reason
    return None


# ---------------------------------------------------------------------------------------------
# 1.3 invented films and stand-ins
# ---------------------------------------------------------------------------------------------

def test_invented_films_are_the_same_for_the_same_seed(tmp_path):
    first, again, other = (S.make_files(tmp_path / name, seed) for name, seed in (("a", 6251), ("b", 6251), ("c", 1)))
    assert [(f.dicom_id, f.path.name, f.rows, f.cols, f.reason) for f in first] == [
        (f.dicom_id, f.path.name, f.rows, f.cols, f.reason) for f in again]
    for a, b in zip(first, again, strict=True):
        assert a.path.exists() == b.path.exists() == (a.reason != "missing")
        assert not a.path.exists() or a.path.read_bytes() == b.path.read_bytes()
    assert [f.rows for f in first] != [f.rows for f in other]


@pytest.mark.parametrize("seed", [6251, *EXTRA])
def test_invented_problems_are_planted_the_stated_number_of_times(tmp_path, seed):
    films = S.make_files(tmp_path, seed)
    assert Counter(f.reason or "ok" for f in films) == S.PLAN
    assert Counter(reason_of(f.path, f.rows, f.cols) or "ok" for f in films) == S.PLAN


def test_invented_squares_are_written_down_correctly():
    for shape, square in (((50, 40), (3, 9, 5, 17)), ((50, 40), (0, 50, 0, 40)), ((50, 40), (7, 8, 39, 40)),
                          ((40, 50), (30, 40, 0, 50))):
        assert S.rect_zone("CS", shape, *square) == S.zone_mask("CS", S.rect_mask(shape, *square))


def test_stand_in_has_the_shape_of_rad_dino():
    import torch

    out = S.stand_in()(pixel_values=torch.zeros(2, 3, 518, 518)).last_hidden_state
    assert out.shape == (2, 1 + 37 * 37, 768) and out.dtype == torch.float32
    pixels = S.StandInProcessor()(images=Image.new("L", (700, 600), 90))["pixel_values"]
    assert pixels.shape == (1, 3, 518, 518) and pixels.dtype == np.float32
    grey = S.stand_in()(pixel_values=torch.from_numpy(pixels)).last_hidden_state[0, :, S.GREY]
    assert torch.allclose(grey, torch.tensor(90.0), atol=0.01)


# ---------------------------------------------------------------------------------------------
# 1.4 reader (R5)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", list(S.PNG_TYPES))
def test_reader_bit_depth_from_the_file(tmp_path, kind):
    grey = S.draw(np.random.default_rng(6252), (40, 60))
    files = {8: S.png(grey, kind, 8), 16: S.png(grey, kind, 16)}
    for bits, data in files.items():
        path = tmp_path / f"{bits}.png"
        path.write_bytes(data)
        assert F.bit_depth(path) == bits
        assert reason_of(path, 40, 60) == (None if bits == 8 else "more_than_8_bits")
    for bits, options in ((8, {}), (8, {"progressive": True}), (12, {}), (12, {"progressive": True})):
        path = tmp_path / f"{bits}.jpg"
        path.write_bytes(S.jpg(grey, bits=bits, **options))
        assert F.bit_depth(path) == bits
        assert reason_of(path, 40, 60) == (None if bits == 8 else "more_than_8_bits")


@pytest.mark.parametrize("seed", [6252, *EXTRA])
def test_reader_same_pixels_as_grey(tmp_path, seed):
    rng = np.random.default_rng(seed)
    for i, name in enumerate([*S.PNG_TYPES, "L", "RGB", "CMYK"]):
        shape = (int(rng.integers(30, 200)), int(rng.integers(30, 200)))
        grey = S.draw(rng, shape)
        path = tmp_path / f"{i}.png"                                                 # the name does not decide the type
        path.write_bytes(S.png(grey, name) if name in S.PNG_TYPES else S.jpg(grey, name))
        got = F.read_grey(path, *shape)
        assert got.dtype == np.uint8 and got.shape == shape
        assert np.array_equal(got, _grey(path, *shape, shape)), name


def test_reader_first_reason(tmp_path):
    grey = S.draw(np.random.default_rng(6252), (40, 60))
    path = tmp_path / "x.png"
    assert reason_of(path, 40, 60) == "missing"
    path.write_bytes(S.png(grey, bits=16))
    assert reason_of(path, 41, 60) == "more_than_8_bits"                             # also has the wrong size
    path.write_bytes(S.png(grey, bits=16)[:200])
    assert reason_of(path, 40, 60) == "more_than_8_bits"                             # also cut off
    path.write_bytes(S.png(grey)[:200])
    assert reason_of(path, 41, 60) == "wrong_size"                                   # also cut off
    assert reason_of(path, 40, 60) == "unreadable"
    for data in (b"", b"no image", b"\x89PNG\r\n\x1a\n", b"\xff\xd8", b"GIF89a" + bytes(50)):
        path.write_bytes(data)
        assert reason_of(path, 40, 60) == "unreadable", data
    assert reason_of(tmp_path, 40, 60) == "unreadable"                               # a folder


def test_reader_wrong_size(tmp_path):
    grey = S.draw(np.random.default_rng(6252), (40, 60))
    for path, data in ((tmp_path / "x.png", S.png(grey)), (tmp_path / "x.jpg", S.jpg(grey))):
        path.write_bytes(data)
        assert reason_of(path, 40, 60) is None
        for rows, cols in ((60, 40), (41, 60), (40, 59), (39, 60), (80, 120)):
            assert reason_of(path, rows, cols) == "wrong_size", (rows, cols)


@pytest.mark.parametrize("seed", [6252, *EXTRA])
def test_reader_cut_off_files(tmp_path, seed):
    rng = np.random.default_rng(seed)
    grey = S.draw(rng, (90, 120))
    for name, data in (("x.png", S.png(grey, "rgb")), ("x.jpg", S.jpg(grey)), ("y.jpg", S.jpg(grey, progressive=True))):
        for share in (*rng.uniform(0, 0.9, 6), 0.9):
            (tmp_path / name).write_bytes(data[: int(len(data) * share)])
            assert reason_of(tmp_path / name, 90, 120) == "unreadable", (name, share)


def test_reader_message_has_no_path(tmp_path):
    grey = S.draw(np.random.default_rng(6252), (40, 60))
    folder = tmp_path / "p10999999"
    folder.mkdir()
    path = folder / "syn-secret.png"
    seen = set()
    for data, rows in ((None, 40), (b"no image", 40), (S.png(grey, bits=16), 40), (S.png(grey), 41),
                       (S.png(grey)[:99], 40)):
        if data is not None:
            path.write_bytes(data)
        with pytest.raises(F.ImageProblem) as error:
            F.read_grey(path, rows, 60)
        text = "".join(traceback.format_exception(error.value)) + repr(error.value)
        assert "secret" not in text and "p10999999" not in text
        seen.add(error.value.reason)
    assert seen == {"missing", "unreadable", "more_than_8_bits", "wrong_size"} == set(F.IMAGE_REASONS)


# ---------------------------------------------------------------------------------------------
# 1.5 geometry (R6)
# ---------------------------------------------------------------------------------------------

def numbers(rows: int, cols: int) -> tuple[int, int, int, int]:
    g = F.geometry(rows, cols, 518, 14)
    return g.new_rows, g.new_cols, g.top, g.left


def test_geometry_by_hand():
    assert numbers(3056, 2544) == (622, 518, 52, 0)                                  # 518 x 3056 / 2544 = 622.25
    assert numbers(2544, 3056) == (518, 622, 0, 52)
    assert numbers(1024, 1024) == (518, 518, 0, 0)
    assert numbers(259, 518) == (518, 1036, 0, 259)                                  # a small film is made larger
    assert F.geometry(3056, 2544, 518, 14).grid == 37


def test_geometry_crop_is_rounded_down():
    assert numbers(518, 521) == (518, 521, 0, 1)                                     # 1.5 is rounded down to 1
    assert numbers(525, 518) == (525, 518, 3, 0)                                     # 3.5 is rounded down to 3
    assert numbers(519, 518) == (519, 518, 0, 0)
    found = [n for n in range(2544, 3400) if (518 * n // 2544 - 518) % 4 == 3]
    assert len(found) > 100
    for n in found:
        assert numbers(n, 2544)[2] == (518 * n // 2544 - 518 - 1) // 2


@pytest.mark.parametrize("seed", [6253, *EXTRA])
def test_geometry_tall_wide_square_odd(seed):
    rng = np.random.default_rng(seed)
    sizes = [(int(a), int(a * s)) for a, s in zip(rng.integers(400, 3500, 300), rng.uniform(1, 2.5, 300), strict=True)]
    sizes += [(518, 518), (519, 519), (518, 519), (517, 518), (518, 5000), (3001, 3001), (1999, 2001)]
    for rows, cols in sizes + [s[::-1] for s in sizes]:
        assert numbers(rows, cols) == S.crop_of(rows, cols), (rows, cols)


# ---------------------------------------------------------------------------------------------
# 1.6 weights (R7)
# ---------------------------------------------------------------------------------------------

def weights(mask: np.ndarray, full_box: bool = False, **changes):
    zone = {"mask_rle": rle(mask), "bbox": box(mask), "area_px": int(mask.sum()), **changes}
    if full_box:
        zone["bbox"] = [0, 0, mask.shape[1] - 1, mask.shape[0] - 1]
    return F.zone_weights(geo=F.geometry(*mask.shape, 518, 14), **zone)


@functools.cache
def zone_masks(seed: int) -> list[np.ndarray]:
    """Zones of invented films in every mask form: tall, wide, square, small, just above 518 pixels and very long."""
    rng = np.random.default_rng(seed)
    out = []
    near = tuple(int(v) for v in rng.integers(518, 545, 2))
    long = int(rng.integers(430, 700)), int(rng.integers(1800, 2600))
    free = tuple(int(v) for v in rng.integers(600, 1500, 2))
    for i, shape in enumerate([(1160, 980), (930, 1210), (777, 777), (521, 518), (430, 1300), near, long, long[::-1],
                               free]):
        m = make_masks(rng, shape, FORMS[i % len(FORMS)])
        zones = zones_by_pixel(m["right"], m["left"], m["heart"])
        out += [zones[z] for z in rng.permutation(list(zones))[:3] if zones[z].any()]
    return out


@pytest.mark.parametrize("seed", [6254, *EXTRA])
def test_weights_equal_a_second_version_in_whole_numbers(seed):
    cut = 0
    for mask in zone_masks(seed):
        want, share = S.weights_whole_numbers(mask)
        got, visible = weights(mask)
        assert got.shape == (37, 37) and got.dtype == np.float64
        assert np.abs(got - want).max() <= 1e-12 and abs(visible - share) <= 1e-12
        assert got.min() >= 0 and got.max() <= 1 and 0 <= visible <= 1
        cut += visible < 0.999
    assert cut >= 2                                                                  # some zones are cut by the crop


@pytest.mark.parametrize("seed", [6254, *EXTRA])
def test_weights_with_and_without_the_box(seed):
    edge = S.rect_mask((900, 700), 0, 300, 0, 200), S.rect_mask((900, 700), 640, 900, 555, 700)
    for mask in (*zone_masks(seed), *edge):
        (a, share_a), (b, share_b) = weights(mask), weights(mask, full_box=True)
        assert np.abs(a - b).max() <= 1e-12 and abs(share_a - share_b) <= 1e-12


@pytest.mark.parametrize("seed", [6254, *EXTRA])
def test_weights_tiny_zones(seed):
    rng = np.random.default_rng(seed)
    for shape in ((3056, 2544), (600, 900), (300, 400)):
        geo = F.geometry(*shape, 518, 14)
        patch_px = 14 * shape[0] / geo.new_rows * 14 * shape[1] / geo.new_cols       # one patch in pixels of the film
        for high, wide in ((1, 1), (1, 3), (2, 2)):
            y = int(rng.integers(shape[0] // 2 - 100, shape[0] // 2 + 100))
            x = int(rng.integers(shape[1] // 2 - 100, shape[1] // 2 + 100))
            mask = S.rect_mask(shape, y, y + high, x, x + wide)
            got, visible = weights(mask)
            assert got.sum() * patch_px == pytest.approx(high * wide, rel=1e-9) and visible == pytest.approx(1)
            assert np.abs(got - S.weights_whole_numbers(mask)[0]).max() <= 1e-12


def test_weights_cut_by_the_crop():
    got, visible = weights(S.rect_mask((1036, 518), 0, 259, 0, 518))                 # all of it lies above the crop
    assert visible == 0 and not got.any()
    got, visible = weights(S.rect_mask((1036, 518), 0, 273, 0, 14))                  # 14 rows reach into the crop
    assert got[0, 0] == pytest.approx(1) and got.sum() == pytest.approx(1)
    assert visible == pytest.approx(14 / 273)


def test_weights_visible_share_by_hand():
    assert weights(S.rect_mask((1036, 518), 0, 518, 0, 518))[1] == pytest.approx(0.5)
    assert weights(S.rect_mask((2072, 1036), 0, 1036, 0, 1036))[1] == pytest.approx(0.5)
    assert weights(S.rect_mask((1036, 518), 250, 269, 3, 5))[1] == pytest.approx(10 / 19)      # crop starts at row 259
    assert weights(S.rect_mask((518, 1036), 3, 5, 770, 784))[1] == pytest.approx(7 / 14)       # and ends at 777
    assert weights(S.rect_mask((700, 700), 10, 650, 10, 650))[1] == pytest.approx(1)


def test_weights_wrong_area_stops():
    mask = S.rect_mask((600, 700), 100, 200, 300, 400)
    for wrong in ({"area_px": 9999}, {"area_px": 10001}, {"bbox": [300, 100, 398, 199]}, {"bbox": [0, 0, 50, 50]}):
        with pytest.raises(ValueError, match="area"):
            weights(mask, **wrong)
    with pytest.raises(ValueError, match="box"):
        weights(mask, bbox=[300, 100, 700, 199])                                     # one column outside the film


# ---------------------------------------------------------------------------------------------
# 1.7 pooling, float16, masks follow the image (R8, R9)
# ---------------------------------------------------------------------------------------------

def test_pool_by_hand(tmp_path):
    import torch

    patches = torch.arange(1369.0)[:, None] * torch.tensor([1.0, -2.0])
    cls = torch.tensor([7.0, 8.0])
    masks = [S.rect_mask((518, 518), 14 * r0, 14 * r1, 14 * c0, 14 * c1)
             for r0, r1, c0, c1 in ((2, 3, 5, 6), (5, 6, 2, 3), (0, 2, 0, 3), (36, 37, 0, 1))]
    path = tmp_path / "x.png"
    path.write_bytes(S.png(np.full((518, 518), 50, np.uint8)))
    job = F.FilmJob(path, 518, 518, tuple(S.zone_mask("CS", m) for m in masks))
    got = F.zone_pool(patches, cls, F.prepare(job, S.encoder_spec(), S.StandInProcessor()).weights)
    first = [2 * 37 + 5, 5 * 37 + 2, (0 + 1 + 2 + 37 + 38 + 39) / 6, 36 * 37]        # rows first, then columns
    assert got.shape == (4, 4) and got.dtype == torch.float32
    assert torch.allclose(got, torch.tensor([[v, -2 * v, 7, 8] for v in first]), atol=1e-3)


@pytest.mark.parametrize("seed", [6256, *EXTRA])
def test_pool_equal_patches_give_their_value(seed):
    import torch

    rng = np.random.default_rng(seed)
    value = torch.from_numpy(rng.normal(0, 2, 768).astype(np.float32))
    shares = (rng.random((9, 1369)) * (rng.random((9, 1369)) < 0.1)).astype(np.float32)
    shares[0] = 0
    shares[0, 700] = 1e-6                                                            # a very small zone
    got = F.zone_pool(value.expand(1369, 768), 3 * value, shares)
    assert got.shape == (9, 1536)
    assert torch.allclose(got[:, :768], value.expand(9, 768), atol=1e-5)
    assert torch.equal(got[:, 768:], (3 * value).expand(9, 768))


def test_pool_empty_weights_stop():
    import torch

    shares = np.zeros((2, 1369), np.float32)
    shares[0, 5] = 1
    with pytest.raises(ValueError, match="weight"):
        F.zone_pool(torch.ones(1369, 4), torch.ones(4), shares)


def test_half_not_finite_before():
    good = np.random.default_rng(6256).normal(0, 3, (4, 6)).astype(np.float32)
    got = F.to_float16(good)
    assert got.dtype == np.float16 and np.array_equal(got, good.astype(np.float16))
    for bad in (np.nan, np.inf, -np.inf):
        wrong = good.copy()
        wrong[2, 3] = bad
        with pytest.raises(ValueError, match="finite"):
            F.to_float16(wrong)


def test_half_too_large_after():
    values = np.array([[1.0, 65504.0]], np.float32)                                  # the largest float16
    assert F.to_float16(values)[0, 1] == 65504
    for bad in (70000.0, -70000.0):
        values[0, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            F.to_float16(values)


@pytest.fixture(scope="module")
def followed(tmp_path_factory):
    @functools.cache
    def get(seed: int, kind: str) -> list[S.Followed]:
        return S.follow(tmp_path_factory.mktemp("follow"), seed, kind, 10, S.StandInProcessor())
    return get


@pytest.mark.parametrize("seed", [6255, *EXTRA])
def test_follow_whole_patches(followed, seed):
    same, larger = (max(f.error for f in followed(seed, kind)) for kind in ("same size", "whole patches"))
    print(f"seed {seed}: at most {same:.4f} grey levels off, {larger:.2f} on films 2 to 6 times larger")
    assert same <= 0.01 and larger <= 6                                              # R8, never widened


@pytest.mark.parametrize("seed", [6255, *EXTRA])
def test_follow_other_squares(followed, seed):
    worst = max(f.error for f in followed(seed, "other"))
    print(f"seed {seed}: at most {worst:.2f} grey levels off")
    assert worst <= 3                                                                # R8, never widened


@pytest.mark.parametrize("seed", [6255, *EXTRA])
def test_follow_shifted_mask_is_far_off(followed, seed):
    shifted = [v for kind in ("same size", "whole patches", "other") for f in followed(seed, kind) for v in f.shifted]
    print(f"seed {seed}: {len(shifted)} shifted masks, at least {min(shifted):.1f} grey levels off")
    assert len(shifted) >= 60 and min(shifted) > 10


# ---------------------------------------------------------------------------------------------
# 1.8 batches (R3, R14)
# ---------------------------------------------------------------------------------------------

def pixels(value: int) -> np.ndarray:
    return S.StandInProcessor()(images=Image.new("L", (518, 518), value))["pixel_values"][0]


BLANK = functools.cache(lambda: S.StandInProcessor()(images=Image.fromarray(F.blank_image(518)))["pixel_values"][0])


@pytest.mark.parametrize("seed", [6261, *EXTRA])
def test_batches_tokens_know_their_place(seed):
    import torch

    values = np.random.default_rng(seed).integers(30, 250, 3).tolist()
    cls, patches = F.embed_batch(S.stand_in(), [pixels(v) for v in values], BLANK(), S.encoder_spec())
    assert cls.shape == (3, 768) and patches.shape == (3, 1369, 768)
    assert cls.dtype == patches.dtype == torch.float32
    assert (cls[:, S.PLACE] == 0).all() and (cls[:, S.ROW] == -1).all()
    assert torch.equal(patches[1, :, S.PLACE], torch.arange(1.0, 1370.0))
    assert torch.equal(patches[2, :, S.ROW] * 37 + patches[2, :, S.COL], torch.arange(1369.0))
    assert torch.allclose(cls[:, S.GREY], torch.tensor(values).float(), atol=0.01)


def test_batches_have_the_same_size():
    model, spec = S.stand_in(), S.encoder_spec()
    for n in (4, 1, 3):
        F.embed_batch(model, [pixels(100)] * n, BLANK(), spec)
    F.embed_batch(model, [None, pixels(100)], BLANK(), spec)
    assert model.batches == [4, 4, 4, 4]
    with pytest.raises(ValueError, match="batch"):
        F.embed_batch(model, [pixels(100)] * 5, BLANK(), spec)


@pytest.mark.parametrize("seed", [6263, *EXTRA])
def test_batches_gap_moves_no_film(seed):
    values = np.random.default_rng(seed).integers(30, 250, 4).tolist()
    model, spec = S.stand_in(), S.encoder_spec()
    for gap in range(4):
        images = [None if i == gap else pixels(v) for i, v in enumerate(values)]
        cls, patches = F.embed_batch(model, images, BLANK(), spec)
        assert cls[:, S.SLOT].tolist() == [i for i in range(4) if i != gap]
        assert patches[:, 9, S.GREY].tolist() == pytest.approx([v for i, v in enumerate(values) if i != gap], abs=0.01)


def test_batches_blank_output_is_dropped():
    blank = F.blank_image(518)
    assert blank.shape == (518, 518) and blank.dtype == np.uint8 and not blank.any()
    for images, n in (([pixels(80)], 1), ([None, pixels(80), None], 1), ([None], 0), ([pixels(80)] * 4, 4)):
        cls, patches = F.embed_batch(S.stand_in(), images, BLANK(), S.encoder_spec())
        assert len(cls) == len(patches) == n
        assert (cls[:, S.GREY] > 79).all()


def test_batches_wrong_number_of_tokens():
    for model in (S.stand_in(extra_tokens=4), S.stand_in(dim=384), S.stand_in(patch=7)):
        with pytest.raises(ValueError, match="1370"):
            F.embed_batch(model, [pixels(80)], BLANK(), S.encoder_spec())


# ---------------------------------------------------------------------------------------------
# 1.10 one film in a worker, and the boundary (R14, R16)
# ---------------------------------------------------------------------------------------------

def job_with(path: Path, shape: tuple[int, int], seed: int) -> tuple[F.FilmJob, dict[str, np.ndarray]]:
    m = make_masks(np.random.default_rng(seed), shape, "uneven")
    zones = zones_by_pixel(m["right"], np.zeros(shape, np.uint8), m["heart"])        # no left lung: four empty zones
    return F.FilmJob(path, *shape, tuple(S.zone_mask(z, k) for z, k in zones.items())), zones


@pytest.mark.parametrize("seed", [6263, *EXTRA])
def test_prepare_gives_pixels_weights_and_shares(tmp_path, seed):
    shape = (1300, 700)
    path = tmp_path / "x.png"
    path.write_bytes(S.png(S.draw(np.random.default_rng(seed), shape)))
    job, zones = job_with(path, shape, seed)
    ready = F.prepare(job, S.encoder_spec(), S.StandInProcessor())
    assert ready.reason is None
    assert ready.pixels.shape == (3, 518, 518) and ready.pixels.dtype == np.float32
    assert np.array_equal(ready.pixels, S.StandInProcessor()(images=Image.open(path))["pixel_values"][0])
    assert ready.weights.shape == (9, 1369) and ready.weights.dtype == np.float32
    for i, (name, mask) in enumerate(zones.items()):
        if mask.any():
            want, share = S.weights_whole_numbers(mask)
            assert np.array_equal(ready.weights[i], want.reshape(-1).astype(np.float32)), name
            assert ready.visible[i] == pytest.approx(share)
        else:
            assert np.isnan(ready.visible[i]) and not ready.weights[i].any(), name
    assert np.isnan(ready.visible).sum() == 4


def test_prepare_unreadable_image_still_gives_shares(tmp_path):
    shape = (1300, 700)
    path = tmp_path / "x.png"
    job, _ = job_with(path, shape, 6263)
    path.write_bytes(S.png(S.draw(np.random.default_rng(6263), shape)))
    good = F.prepare(job, S.encoder_spec(), S.StandInProcessor())
    path.write_bytes(b"no image")
    ready = F.prepare(job, S.encoder_spec(), S.StandInProcessor())
    assert ready.pixels is None and ready.reason == "unreadable"
    assert np.array_equal(ready.visible, good.visible, equal_nan=True)
    path.unlink()
    assert F.prepare(job, S.encoder_spec(), S.StandInProcessor()).reason == "missing"


def test_boundary_features_imports_only_decode_rle():
    tree = ast.parse((ROOT / "src/cxr/shared/features.py").read_text(encoding="utf-8"))
    ours = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] in ("cxr", "tests",
                                                                                                    "scripts")):
            ours += [(node.module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            ours += [(a.name, None) for a in node.names if a.name.split(".")[0] in ("cxr", "tests", "scripts")]
        elif isinstance(node, ast.Name) and node.id in ("importlib", "__import__"):
            ours.append((node.id, None))
    assert ours == [("cxr.shared.zones", "decode_rle")]


def test_boundary_loads_torch_and_transformers_late():
    code = "import sys, cxr.shared.features; print([m for m in ('torch', 'transformers') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": "src"})
    assert out.stdout.strip() == "[]", out.stderr
