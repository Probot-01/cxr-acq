"""Invented films, masks and image files for the T2.B2 tests, and stand-ins for RAD-DINO and its processor. Nothing here
comes from a real film, and nothing is downloaded.

- The stand-in encoder puts the mean grey value of each patch into its token, so a test can say what a zone feature has
  to be. Other values of a token hold its row, its column, its place and the place of its film in the batch.
- ``weights_whole_numbers`` is a second version of the mask weights. It uses whole numbers only and shares no code with
  ``src/cxr/shared/features.py``.
- Every image problem is planted a known number of times (``PLAN``).
- ``build_world`` writes a whole invented dataset (C01, C05, C07 and image files) with planted problems (``WORLD``,
  ``ZONE_PLAN``), and says which visible share or reason every zone has to get.

Inputs of the synthetic run:  python -m tests.synthetic_features data/interim/t2b2_synthetic
With --run, also the run itself, the small run with cut films and the figure, all with the stand-in. The planted numbers
are then printed beside those of the run.
"""

from __future__ import annotations

import io
import json
import os
import socket
import struct
import sys
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from cxr.shared.io import split_hash, write_table
from tests.synthetic_zones import ZONES, box, make_masks, rle, zones_by_pixel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/shared/features_synthetic.yaml"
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

# a whole dataset: non-test films with rows in C07 by their image reason, and single zones without a feature. The
# numbers of zones (9 for each film with an image reason) differ too.
WORLD = {"missing": 2, "unreadable": 3, "more_than_8_bits": 4, "wrong_size": 5, "ok": 26}
ZONE_PLAN = {"empty": 11, "outside_crop": 7}
N_LOW, N_TEST, N_WITHOUT_ROWS, N_LATERAL = 9, 6, 10, 8     # low mask quality; test films; frontal without rows; lateral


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


def film_data(rng: np.random.Generator, grey: np.ndarray, reason: str | None, is_png: bool, mode: str = "L") -> bytes:
    """The bytes of an image file with one of the problems "unreadable" and "more_than_8_bits", or without a problem."""
    data = png(grey, list(PNG_TYPES)[int(rng.integers(4))]) if is_png else jpg(grey, mode)
    if reason == "unreadable":
        return data[: int(len(data) * rng.uniform(0.0, 0.8))]
    if reason == "more_than_8_bits":
        return png(grey, list(PNG_TYPES)[int(rng.integers(4))], 16) if is_png else jpg(grey, bits=12)
    return data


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
        data = film_data(rng, grey, reason, path.suffix == ".png", "L" if i % 2 else "RGB")
        if reason == "wrong_size":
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


def stand_in_processor(spec) -> StandInProcessor:
    """In place of ``features.load_processor``. Worker processes import it by name."""
    return StandInProcessor()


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
# tasks for worker processes (R14). They are here, because a new process has to import them by name.
# ---------------------------------------------------------------------------------------------

def slow_task(number: int, seconds: float) -> tuple[int, int]:
    """Waits, then returns the number and the id of the process."""
    time.sleep(seconds)
    return number, os.getpid()


def bad_task(number: int, bad: int, die: bool = False) -> int:
    """Raises an error at one number, or ends the whole process there."""
    if number == bad:
        if die:
            os._exit(3)
        raise ValueError(f"planted error at {number}")
    return number


CONNECTIONS = []                                           # of this process; they stay open until it ends


def connect(port: int) -> socket.socket:
    """Connects this process to a test and sends its process id. When the process ends, however it ends, the system
    closes the connection. So the test sees the end on Windows and on Linux."""
    CONNECTIONS.append(socket.create_connection(("127.0.0.1", port)))
    CONNECTIONS[-1].sendall(str(os.getpid()).encode())
    return CONNECTIONS[-1]


def connect_and_wait(port: int) -> None:
    """A task that is done when the test sends a byte."""
    connect(port).recv(1)


def main_with_two_workers(port: int) -> None:
    """A main process for a test that kills it. When one of its two tasks is done, one worker waits for the next task,
    and the other one is busy. Then the main process connects too, and waits."""
    from cxr.shared.feature_files import worker_pool

    with worker_pool(2) as pool:
        tasks = [pool.submit(connect_and_wait, port) for _ in range(2)]
        wait(tasks, return_when=FIRST_COMPLETED)
        connect(port)
        wait(tasks)


def count_threads() -> dict[str, int]:
    """Calculation threads of numpy and torch in this process."""
    import torch
    from threadpoolctl import threadpool_info

    assert (np.ones((400, 400)) @ np.ones((400, 400))).max() == 400
    assert float((torch.ones(400, 400) @ torch.ones(400, 400)).max()) == 400
    libraries = {f"{x['internal_api']} {Path(x['filepath']).name}": x["num_threads"] for x in threadpool_info()}
    return {"torch": torch.get_num_threads(), **libraries}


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


# ---------------------------------------------------------------------------------------------
# a whole invented dataset: C01, C05, C07 and image files
# ---------------------------------------------------------------------------------------------

@dataclass
class WorldFilm:
    dicom_id: str
    subject: str
    split: str
    rows: int                                              # size as C01 says it
    cols: int
    path: str                                              # column path of C01
    reason: str | None = None                              # the planted problem of the image file
    frontal: bool = True
    rca: float | None = None                               # mask quality
    masks: dict[str, np.ndarray] | None = None             # the nine zones; None: C07 holds no rows

    @property
    def in_c07(self) -> bool:
        return self.masks is not None


@dataclass
class World:
    folder: Path
    prefix: str
    per_group: int                                         # films in one row group of C07
    films: list[WorldFilm] = field(default_factory=list)

    xrays = property(lambda self: self.folder / "xrays")
    images = property(lambda self: self.folder / "images.parquet")
    split = property(lambda self: self.folder / "split.parquet")
    zones = property(lambda self: self.folder / "zones.parquet")
    encoder = property(lambda self: self.folder / "encoder")

    def used(self, with_test: bool = False) -> list[WorldFilm]:
        """The films with rows in C07, in the order of their ids."""
        some = [f for f in self.films if f.in_c07 and (with_test or f.split != "test")]
        return sorted(some, key=lambda f: f.dicom_id)

    def zone_rows(self, with_test: bool = False) -> pd.DataFrame:
        """The rows of C07."""
        return pd.DataFrame([
            {"dicom_id": f.dicom_id, "zone": z, "area_px": int(f.masks[z].sum()), "bbox": box(f.masks[z]),
             "rca_dice": f.rca, "quality_ok": f.rca is not None and f.rca >= 0.7, "mask_rle": rle(f.masks[z])}
            for f in self.used(with_test) for z in ZONES])

    def write_zones(self, rows: pd.DataFrame | None = None, with_test: bool = False, path: Path | None = None,
                    split: str | None = None, groups: list[int] | None = None) -> Path:
        """Write C07 in parts, as scripts/t2b1_zones.py does. ``rows``, ``split`` (the hash) and ``groups`` (rows in
        each part) can hold planted errors: nothing is checked here."""
        rows = self.zone_rows(with_test) if rows is None else rows
        path, size = path or self.zones, 9 * self.per_group
        table = pa.Table.from_pandas(rows, preserve_index=False)
        meta = {"cxr.contract": "C07", "cxr.version": "1.0", "cxr.split_hash": split or self.split_hash()}
        groups = groups or [min(size, len(rows) - a) for a in range(0, len(rows), size)]
        assert sum(groups) == len(rows)
        with pq.ParquetWriter(path, table.schema.with_metadata(meta)) as writer:
            for i, n in enumerate(groups):
                part = table.slice(sum(groups[:i]), n)
                writer.write_table(part.replace_schema_metadata(meta), row_group_size=max(n, 1))
        return path

    def split_hash(self) -> str:
        return split_hash(pd.read_parquet(self.split))

    def expected(self, with_test: bool = False) -> list[tuple[str, str, float | None, str | None]]:
        """(id, zone, visible share, reason) of every zone, worked out with whole numbers. No reason: a feature."""
        out = []
        for f in self.used(with_test):
            for z in ZONES:
                visible = weights_whole_numbers(f.masks[z])[1] if f.masks[z].any() else None
                own = "empty" if visible is None else "outside_crop" if visible == 0 else None
                out.append((f.dicom_id, z, visible, f.reason or own))
        return out

    def repair(self, film: WorldFilm, seed: int) -> None:
        """Write an image that can be used, with the size of C01."""
        path = self.xrays / film.path
        rng = np.random.default_rng(seed)
        path.write_bytes(film_data(rng, draw(rng, (film.rows, film.cols)), None, path.suffix == ".png"))
        film.reason = None

    def vectors(self, film: WorldFilm, slot: int = 0) -> dict[str, np.ndarray]:
        """The features that the zones of a film have to get from the stand-in, with the weights in whole numbers and
        float64. ``slot`` is the place of the film in its batch. Zone -> (2 x DIM,), without zones that are not seen."""
        import torch

        with Image.open(self.xrays / film.path) as image:
            pixels = StandInProcessor()(images=image.convert("L"))["pixel_values"]
        tokens = stand_in()(pixel_values=torch.from_numpy(pixels)).last_hidden_state[0].double().numpy()
        tokens[:, SLOT] = slot
        shares = {z: weights_whole_numbers(m)[0].reshape(-1) for z, m in film.masks.items() if m.any()}
        return {z: np.concatenate([w @ tokens[1:] / w.sum(), tokens[0]]) for z, w in shares.items() if w.any()}

    def counts(self, with_test: bool = False) -> dict:
        """The planted numbers, under the names that the script prints."""
        rows, films = self.expected(with_test), self.used(with_test)
        reasons = [r for *_, r in rows]
        image = [f.reason for f in films]
        return {"n_films": len(films), "n_films_with_feature": len({name for name, _, _, r in rows if r is None}),
                "n_zones_with_feature": reasons.count(None),
                "n_frontal_without_rows": sum(f.frontal and not f.in_c07 and f.split != "test" for f in self.films),
                "films_by_reason": {k: image.count(k) for k in WORLD if k != "ok"},
                "zones_by_reason": {k: reasons.count(k) for k in [*WORLD, *ZONE_PLAN] if k != "ok"}}

    def config(self, path: Path, target: Path, **changes) -> str:
        """Write a run config: the synthetic one with this dataset, outputs in ``target``, and ``changes``. Changes of
        the part encoder are merged into it."""
        cfg = yaml.safe_load(CONFIG.read_text(encoding="ascii"))
        cfg |= {"images": str(self.images), "split": str(self.split), "zones": str(self.zones),
                "images_root": str(self.xrays), "id_prefix": self.prefix, "runs_dir": str(target / "runs"),
                "index": str(target / "features/features_index.parquet"),
                "shard_dir": str(target / "features/shards"), "side": str(target / "features/zone_visibility.parquet")}
        cfg["encoder"] |= {"folder": str(self.encoder)} | changes.pop("encoder", {})
        path.write_text(yaml.safe_dump(cfg | changes))
        return str(path)


def _shape(rng: np.random.Generator, i: int) -> tuple[int, int]:
    """Tall, wide, square, or tall with odd sizes. At most 1.3 to 1, so the crop leaves a part of every lung zone."""
    short = int(rng.integers(44, 62))
    long = int(rng.integers(short + 9, int(1.3 * short) + 1))
    return [(long, short), (short, long), (short, short), (long | 1, short | 1)][i % 4]


def _outside(rows: int, cols: int, first: bool) -> np.ndarray:
    """A zone of a tall or wide film that the crop cuts away: two rows or columns at one end of the longer side."""
    new_rows, new_cols, top, left = crop_of(rows, cols)
    assert max(top * rows / new_rows, left * cols / new_cols) > 2
    a, b = (0, 2) if first else (max(rows, cols) - 2, max(rows, cols))
    return rect_mask((rows, cols), a, b, 3, cols - 3) if rows > cols else rect_mask((rows, cols), 3, rows - 3, a, b)


def build_world(folder: Path, seed: int, prefix: str = "syn:", per_group: int = 7, plan: dict[str, int] = WORLD,
                n_test: int = N_TEST) -> World:
    """Write images.parquet (C01), split.parquet (C05), zones.parquet (C07 without test films), xrays/ and encoder/
    (three small files for the stand-in) into ``folder``.

    Test films have masks too, for the time after G-P4; one of their images is missing. Lateral films and some frontal
    films have no rows in C07.
    """
    rng = np.random.default_rng(seed)
    world = World(folder, prefix, per_group)
    world.xrays.mkdir(parents=True, exist_ok=True)
    numbers = iter(rng.permutation(10**6)[:500].tolist())

    def add(i: int, split: str, reason: str | None = None, zones: bool = True, frontal: bool = True) -> WorldFilm:
        n, (rows, cols) = next(numbers), _shape(rng, i)
        grey = np.clip(draw(rng, (rows, cols)).astype(int) + rng.integers(-50, 60), 0, 255).astype(np.uint8)
        name = f"invented/zq{n:06d}.{'png' if i % 3 else 'jpg'}"
        if reason != "missing":
            path = world.xrays / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(film_data(rng, grey, reason, i % 3 > 0, "L" if i % 2 else "RGB"))
        if reason == "wrong_size":
            rows, cols = (cols, rows) if rows != cols else (rows, cols + 1)
        film = WorldFilm(f"{prefix}zq{n:06d}", f"{prefix}zp{n:06d}", split, rows, cols, name, reason, frontal)
        if zones:
            film.rca = float(rng.uniform(0.7, 1))
            masks = make_masks(rng, (rows, cols), ("uneven", "two_pieces", "heart_over_lung")[i % 3])
            film.masks = zones_by_pixel(*(masks[k] for k in ("right", "left", "heart")))
        world.films.append(film)
        return film

    names = ("fit", "val", "cal_p1", "cal_p2")
    kinds = [k for k, n in plan.items() for _ in range(n)]
    films = [add(i, names[i % 4], None if k == "ok" else k) for i, k in enumerate(kinds)]
    for i in range(N_WITHOUT_ROWS):
        add(i, names[i % 4], zones=False)
    for i in range(N_LATERAL):
        add(i, ("test", *names)[i % 5], zones=False, frontal=False)
    for i in range(n_test):
        add(i, "test", "missing" if i == 1 else None)
    if len(films) > 1:
        films[1].subject, films[1].split = films[0].subject, films[0].split          # one patient with two films

    good, bad = [f for f in films if f.reason is None], [f for f in films if f.reason]
    if plan == WORLD:
        for i in rng.permutation(len(films))[:N_LOW]:
            films[i].rca = None if i % 3 == 0 else float(rng.uniform(0, 0.69))
        long = [f for f in good if f.rows != f.cols]
        for n, i in enumerate(rng.permutation(9 * len(long))[: ZONE_PLAN["outside_crop"]]):
            film = long[i // 9]
            film.masks[ZONES[i % 9]] = _outside(film.rows, film.cols, n % 2 == 0)
        free = [(f, z) for f in good for z in ZONES if weights_whole_numbers(f.masks[z])[1] > 0]
        for i in rng.permutation(len(free))[: ZONE_PLAN["empty"]]:
            film, zone = free[i]
            film.masks[zone] = np.zeros_like(film.masks[zone])
        film = next(f for f in bad if f.rows != f.cols)                 # here the reason of the image comes first
        film.masks["CS"], film.masks["RUZ"] = np.zeros_like(film.masks["CS"]), _outside(film.rows, film.cols, True)
    world.films = [world.films[i] for i in rng.permutation(len(world.films))]

    write_table("images", pd.DataFrame([
        {"dicom_id": f.dicom_id, "subject_id": f.subject, "study_id": f.dicom_id.replace("zq", "zs"),
         "source": prefix[:-1], "view": "PA" if f.frontal else "LATERAL", "posture": "erect", "study_date": None,
         "study_time": None, "rows": f.rows, "cols": f.cols, "path": f.path, "is_frontal": f.frontal}
        for f in world.films]), world.images)
    write_table("split", pd.DataFrame([{"subject_id": f.subject, "split": f.split, "held_out_benchmark": False}
                                       for f in world.films]).drop_duplicates("subject_id", ignore_index=True),
                world.split)
    world.write_zones()
    write_processor_files(world.encoder)
    (world.encoder / "model.safetensors").write_bytes(b"invented: the stand-in has no weights")
    return world


def synthetic_run(world: World) -> None:
    """The run of configs/shared/features_synthetic.yaml. Stops if one number is not the planted one."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import t2b2_checks as checks
    import t2b2_features as job

    from tests import synthetic_features as same  # not __main__: the workers look the function up here

    tools = {"load": lambda spec: same.stand_in(), "processor": same.stand_in_processor}
    found, planted = job.main(str(CONFIG), **tools), world.counts()
    checks.cut(str(CONFIG), **tools)
    checks.figure(str(CONFIG), processor=tools["processor"])
    print("\nplanted | reported by the run")
    for name, want in planted.items():
        print(f"{name}: {want} | {found[name]} | {'equal' if found[name] == want else 'DIFFERENT'}")
    if any(found[name] != want for name, want in planted.items()):
        raise RuntimeError("the run did not find the planted numbers")


if __name__ == "__main__":
    made = build_world(Path(sys.argv[1]), seed=6257)
    (made.folder / "planted.json").write_text(json.dumps(made.counts(), indent=1))
    print(f"invented inputs with {len(made.films)} films written to {made.folder}")
    if "--run" in sys.argv[2:]:
        synthetic_run(made)
