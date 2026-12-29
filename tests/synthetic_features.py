"""Invented films, masks and image files for the T2.B2 tests, and stand-ins for RAD-DINO and its processor. Nothing here
comes from a real film, and nothing is downloaded.

- The stand-in encoder puts the mean grey value of each patch into its token, so a test can say what a zone feature has
  to be. Other values of a token hold its row, its column, its place and the place of its film in the batch.
- ``weights_whole_numbers`` is a second version of the mask weights. It uses whole numbers only and shares no code with
  ``src/cxr/shared/features.py``.
- Every image problem is planted a known number of times (``PLAN``).
"""

from __future__ import annotations

import io
import json
import struct
import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from tests.synthetic_zones import box, rle

SIZE, PATCH, GRID, DIM = 518, 14, 37, 768
REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
LOW, HIGH = 20, 220                                        # grey values of the dark film and of the bright square (R8)

# preprocessor_config.json of microsoft/rad-dino as published, without the list of valid names
PUBLISHED = {
    "crop_size": {"height": 518, "width": 518}, "do_center_crop": True, "do_convert_rgb": True, "do_normalize": True,
    "do_rescale": True, "do_resize": True, "image_mean": [0.5307, 0.5307, 0.5307],
    "image_processor_type": "BitImageProcessor", "image_std": [0.2583, 0.2583, 0.2583], "resample": 3,
    "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 518}}
SETTINGS = {k: v for k, v in PUBLISHED.items() if k != "image_processor_type"}

# places in a token of the stand-in
GREY, ROW, COL, PLACE, SLOT, BATCH = range(6)

# files by their first problem. All numbers differ, so two mixed-up counters would be noticed.
PLAN = {"missing": 2, "unreadable": 3, "more_than_8_bits": 4, "wrong_size": 5, "ok": 6}
PNG_TYPES = {"grey": (0, 1), "rgb": (2, 3), "grey_alpha": (4, 2), "rgba": (6, 4)}      # colour type, channels


# ---------------------------------------------------------------------------------------------
# image files
# ---------------------------------------------------------------------------------------------

def draw(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """An invented film: two dark lungs on a brighter ground, with a little noise. uint8, shape (rows, columns)."""
    y, x = np.ogrid[-1:1:shape[0] * 1j, -1:1:shape[1] * 1j]
    grey = 150 - 90 * np.exp(-((abs(x) - 0.45) ** 2 / 0.06 + y ** 2 / 0.35)) + 20 * y + 10 * x
    return np.clip(grey + rng.normal(0, 2, shape), 0, 255).astype(np.uint8)


def png(values: np.ndarray, kind: str = "grey", bits: int = 8) -> bytes:
    """A PNG file, written by hand, because Pillow cannot write 16 bits with more than one channel.

    Input: values (rows, columns), 0 to 255. With 16 bits every value is multiplied by 257. Alpha is always full.
    """
    colour, channels = PNG_TYPES[kind]
    full = np.repeat(values[:, :, None].astype(np.uint16), channels, axis=2)
    if channels in (2, 4):
        full[:, :, -1] = 255
    if channels >= 3:
        full[:, :, 1] = full[:, :, 1] // 2                 # colours differ, so the way to grey matters
    raw = (full * 257).astype(">u2") if bits == 16 else full.astype(np.uint8)
    lines = b"".join(b"\0" + line.tobytes() for line in raw)

    def part(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    head = struct.pack(">IIBBBBB", values.shape[1], values.shape[0], bits, colour, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", zlib.compress(lines, 1)) + part(b"IEND", b"")


def jpg(values: np.ndarray, mode: str = "L", bits: int = 8, **options) -> bytes:
    """A JPG file. ``bits`` only changes the number in the header, as in a film with 12 bits."""
    out = io.BytesIO()
    Image.fromarray(values).convert(mode).save(out, "JPEG", quality=95, **options)
    data = bytearray(out.getvalue())
    if bits != 8:
        at = next(i for i in range(len(data) - 1) if data[i] == 0xFF and data[i + 1] in (0xC0, 0xC1, 0xC2))
        assert data[at + 4] == 8
        data[at + 4] = bits
    return bytes(data)


@dataclass(frozen=True)
class FilmFile:
    dicom_id: str
    path: Path
    rows: int                                              # size as C01 says it
    cols: int
    reason: str | None                                     # the planted problem


def make_files(folder: Path, seed: int) -> list[FilmFile]:
    """Image files with the problems of PLAN, in a random order. Ids and file names are invented."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    kinds = [k for k, n in PLAN.items() for _ in range(n)]
    films = []
    for i, k in enumerate(rng.permutation(len(kinds))):
        reason = kinds[k]
        rows, cols = int(rng.integers(40, 90)), int(rng.integers(100, 160))
        grey, path = draw(rng, (rows, cols)), folder / f"film_{i:03d}.{'png' if rng.random() < 0.5 else 'jpg'}"
        is_png = path.suffix == ".png"
        data = png(grey, list(PNG_TYPES)[int(rng.integers(4))]) if is_png else jpg(grey, "L" if i % 2 else "RGB")
        if reason == "unreadable":
            data = data[: int(len(data) * rng.uniform(0.0, 0.8))]
        elif reason == "more_than_8_bits":
            data = png(grey, list(PNG_TYPES)[int(rng.integers(4))], 16) if is_png else jpg(grey, bits=12)
        elif reason == "wrong_size":
            rows, cols = (cols, rows) if rng.random() < 0.5 else (rows, cols + 1)
        if reason != "missing":
            path.write_bytes(data)
        films.append(FilmFile(f"syn:{seed}-{i:03d}", path, rows, cols, None if reason == "ok" else reason))
    return films


# ---------------------------------------------------------------------------------------------
# sizes and mask weights, second version
# ---------------------------------------------------------------------------------------------

def crop_of(rows: int, cols: int, size: int = SIZE) -> tuple[int, int, int, int]:
    """New rows, new columns, first row and first column of the crop, in whole numbers."""
    short = min(rows, cols)
    new = (size * rows // short, size * cols // short)
    return *new, (new[0] - size) // 2, (new[1] - size) // 2


def _overlap(old: int, new: int, start: int, size: int, patch: int) -> np.ndarray:
    """For each patch (row) and each old pixel (column) the common length, in units of 1/new of an old pixel."""
    pixel = np.arange(old, dtype=np.int64) * new
    first = (start + patch * np.arange(size // patch, dtype=np.int64)) * old
    common = np.minimum(first[:, None] + patch * old, pixel + new) - np.maximum(first[:, None], pixel)
    return np.maximum(common, 0)


def weights_whole_numbers(mask: np.ndarray, size: int = SIZE, patch: int = PATCH) -> tuple[np.ndarray, float]:
    """Share of each patch that the mask covers, shape (grid, grid), and the visible share of the mask."""
    rows, cols = mask.shape
    new_rows, new_cols, top, left = crop_of(rows, cols, size)
    down, right = _overlap(rows, new_rows, top, size, patch), _overlap(cols, new_cols, left, size, patch)
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    area = down[:, ys] @ mask[np.ix_(ys, xs)].astype(np.int64) @ right[:, xs].T
    return area / (patch * rows * patch * cols), float(Fraction(int(area.sum()), new_rows * new_cols * int(mask.sum())))


def zone_mask(zone: str, mask: np.ndarray):
    """One zone of a film as features.py takes it."""
    from cxr.shared.features import ZoneMask

    return ZoneMask(zone=zone, area_px=int(mask.sum()), bbox=tuple(box(mask)), mask_rle=rle(mask))


def rect_mask(shape: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Rows y0 to y1 - 1 and columns x0 to x1 - 1 are inside."""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def rect_zone(zone: str, shape: tuple[int, int], y0: int, y1: int, x0: int, x1: int):
    """The same zone as ``zone_mask(zone, rect_mask(...))``, without making the mask."""
    from cxr.shared.features import ZoneMask

    if x1 - x0 == shape[1]:                                # full rows are one run
        text = f"{y0 * shape[1] + 1} {(y1 - y0) * shape[1]}"
    else:
        text = " ".join(f"{y * shape[1] + x0 + 1} {x1 - x0}" for y in range(y0, y1))
    return ZoneMask(zone=zone, area_px=(y1 - y0) * (x1 - x0), bbox=(x0, y0, x1 - 1, y1 - 1), mask_rle=text)


# ---------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------

def encoder_spec(folder: Path | str = "none", **changes):
    """The settings of RAD-DINO for the CPU, with batches of 4."""
    from cxr.shared.features import EncoderSpec

    values = {"id": "microsoft/rad-dino", "revision": REVISION, "folder": str(folder),
              "sha256": dict.fromkeys(("config.json", "preprocessor_config.json", "model.safetensors"), "0" * 64),
              "processor": SETTINGS, "backend": "pil", "input_size": SIZE, "patch_size": PATCH, "dim": DIM,
              "attention": "sdpa", "dtype": "float32", "device": "cpu", "batch_size": 4}
    return EncoderSpec.model_validate({**values, **changes})


class StandInProcessor:
    """Does what the published settings say, with Pillow and numpy only: resize, crop, scale, normalise."""

    backend = "pil"

    def __call__(self, images: Image.Image, return_tensors: str = "np") -> dict[str, np.ndarray]:
        assert return_tensors == "np"
        new_rows, new_cols, top, left = crop_of(images.height, images.width)
        small = images.convert("RGB").resize((new_cols, new_rows), Image.Resampling.BICUBIC)
        part = np.asarray(small)[top:top + SIZE, left:left + SIZE].astype(np.float32).transpose(2, 0, 1)
        mean, std = SETTINGS["image_mean"][0], SETTINGS["image_std"][0]
        return {"pixel_values": ((part / 255 - mean) / std).astype(np.float32)[None]}


def stand_in(extra_tokens: int = 0, batch_effect: bool = False, dim: int = DIM, patch: int = PATCH):
    """A small model with the inputs and outputs of RAD-DINO and no weights.

    ``extra_tokens`` are put between CLS and the patches, as models with registers do. With ``batch_effect`` every
    token also depends on all films of the batch. ``model.batches`` lists the size of every batch it was given.
    """
    from types import SimpleNamespace

    import torch

    class StandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches: list[int] = []
            numbers = np.random.default_rng(1).uniform(-1, 1, dim).astype(np.float32)
            self.register_buffer("direction", torch.from_numpy(numbers))

        def forward(self, pixel_values):
            n, _, high, wide = pixel_values.shape
            self.batches.append(n)
            rows, cols = high // patch, wide // patch
            grey = (pixel_values[:, 0] * SETTINGS["image_std"][0] + SETTINGS["image_mean"][0]) * 255
            grey = grey.reshape(n, rows, patch, cols, patch).mean(dim=(2, 4)).reshape(n, rows * cols)
            out = torch.zeros(n, 1 + extra_tokens + rows * cols, dim)
            first = 1 + extra_tokens
            out[:, first:] = grey[:, :, None] / 255 * self.direction
            out[:, 0] = grey.mean(dim=1, keepdim=True) / 255 * self.direction
            out[:, first:, GREY], out[:, 0, GREY] = grey, grey.mean(dim=1)
            out[:, :, ROW] = out[:, :, COL] = -1
            out[:, first:, ROW] = torch.arange(rows).repeat_interleave(cols).float()
            out[:, first:, COL] = torch.arange(cols).repeat(rows).float()
            out[:, :, PLACE] = torch.arange(out.shape[1]).float()
            out[:, :, SLOT] = torch.arange(n).float()[:, None]
            out[:, :, BATCH] = grey.mean() if batch_effect else 0
            return SimpleNamespace(last_hidden_state=out)

    return StandIn().eval()


# ---------------------------------------------------------------------------------------------
# R8: do the masks follow the image?
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Followed:
    kind: str                                              # "same size", "whole patches" or "other"
    error: float                                           # grey levels between the feature and the expected value
    shifted: tuple[float, ...]                             # the same for the mask one patch too far, inside the crop


def _cover(old: int, new: int, start: int, a: int, b: int) -> np.ndarray:
    """Share of each patch, in one direction, covered by the old pixels a to b - 1."""
    first = (start + PATCH * np.arange(GRID)) * old / new
    return np.clip(np.minimum(first + PATCH * old / new, b) - np.maximum(first, a), 0, None) / (PATCH * old / new)


def follow(folder: Path, seed: int, kind: str, n: int, processor) -> list[Followed]:
    """Bright squares on dark films, sent through the whole way from the file to the zone feature.

    "same size" and "whole patches": the square fills whole patches, on a film of 1 or of 2 to 6 times the size of the
    model's image. "other": any place and size. Sides of 1 to 6 patches, some at the edge of the crop.
    """
    from cxr.shared.features import FilmJob, blank_image, embed_batch, prepare, zone_pool

    rng = np.random.default_rng([seed, ("same size", "whole patches", "other").index(kind)])
    spec, model, found = encoder_spec(batch_size=2), stand_in(), []
    blank = processor(images=Image.fromarray(blank_image(SIZE)), return_tensors="np")["pixel_values"][0]
    for i in range(n):
        if kind == "other":
            near = i % 4 == 3                              # every fourth film: just above 518 pixels, often very long
            short = int(rng.integers(519, 560)) if near else int(rng.integers(560, 3000))
            shape = (short, int(short * rng.uniform(1, 4 if near else 1.4)))
        else:
            times = 1 if kind == "same size" else int(rng.integers(2, 7))
            shape = (SIZE * times, int(rng.choice([518, 521, 565, 622, 690])) * times)
        shape = shape if rng.random() < 0.5 else shape[::-1]
        new_rows, new_cols, top, left = crop_of(*shape)
        side, square, room = int(rng.integers(1, 7)), [], []
        for old, new, start in ((shape[0], new_rows, top), (shape[1], new_cols, left)):
            at = int(rng.integers(0, GRID - side + 1)) if rng.random() < 0.8 else int(rng.choice([0, GRID - side]))
            part = rng.uniform(-0.5, 0.5) if kind == "other" else 0
            a, b = (round((start + PATCH * (at + part + d)) * old / new) for d in (0, side))
            square.append((max(a, 0), min(b, old)))
            room.append((start * old / new, (start + SIZE) * old / new, round(PATCH * old / new)))
        (y0, y1), (x0, x1) = square
        moves = [(sy, sx) for sy, sx in ((room[0][2], 0), (-room[0][2], 0), (0, room[1][2]), (0, -room[1][2]))
                 if y0 + sy >= room[0][0] and y1 + sy <= room[0][1] and x0 + sx >= room[1][0] and x1 + sx <= room[1][1]]
        zones = tuple(rect_zone("CS", shape, y0 + sy, y1 + sy, x0 + sx, x1 + sx) for sy, sx in [(0, 0), *moves])
        film = np.full(shape, LOW, dtype=np.uint8)
        film[y0:y1, x0:x1] = HIGH
        path = folder / f"follow_{seed}_{i}.png"
        Image.fromarray(film).save(path, compress_level=1)
        ready = prepare(FilmJob(path, *shape, zones), spec, processor)
        cls, patches = embed_batch(model, [ready.pixels], blank, spec)
        got = zone_pool(patches[0], cls[0], ready.weights)[:, GREY].tolist()
        share = np.outer(_cover(shape[0], new_rows, top, y0, y1), _cover(shape[1], new_cols, left, x0, x1))
        want = float(((LOW + (HIGH - LOW) * share) * share).sum() / share.sum())
        if kind != "other":
            assert abs(want - HIGH) < 1e-9
        found.append(Followed(kind, abs(got[0] - want), tuple(abs(g - want) for g in got[1:])))
        path.unlink()
    return found


def write_processor_files(folder: Path, **changes) -> None:
    """The two small JSON files of the encoder, for the real processor. ``changes`` replace published settings."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preprocessor_config.json").write_text(json.dumps({**PUBLISHED, **changes}))
    (folder / "config.json").write_text(json.dumps({"architectures": ["Dinov2Model"], "model_type": "dinov2"}))
