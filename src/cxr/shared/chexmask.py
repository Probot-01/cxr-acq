"""From a CheXmask file to C07 rows: reading by row position, checks, and one shard of films (T2.B1).

The file is read in one pass (``index_rows``), which keeps the position of every row that is wanted. Single rows are
then read by position, so a shard never holds more than one film's masks, and a run can continue anywhere.

A film gets its nine C07 rows, a reason, or both (``REASONS``, the first one that applies). An empty lung or heart
keeps its rows with ``area_px`` 0 and a reason, so it never looks like a normal zone. No message holds an id or a
value of a row.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from collections import Counter
from collections.abc import Collection, Iterator
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, NamedTuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.shared.io import read_metadata, read_table, write_table
from cxr.shared.zones import LungTooSmallError, check_lung_height, decode_rle, make_zones

REASONS = (
    # known from the tables: no rows
    "patient_not_in_split", "no_chexmask_row", "duplicates_differ", "image_size_zero", "mask_size_invalid",
    "shape_mismatch",
    # found while reading the film: no rows
    "rle_malformed", "mask_missing", "lung_too_small",
    # nine rows, but not usable
    "lung_empty_or_not_given", "heart_empty_or_not_given", "rca_missing_or_invalid", "low_quality")
NINE_ROWS = REASONS[9:]
NOTES = ("n_resampled", "n_mirrored", "n_rca_missing", "n_rca_invalid", "n_films_with_empty_zone")
_RLE_CHARACTERS = frozenset("0123456789- \t\r\n")


class ChexmaskError(ValueError):
    """The CheXmask file cannot be used as it is. The message holds no id and no row content."""


class OtherSplitError(ValueError):
    """A C07 file was made with another split, or does not say with which one."""


class MaskError(ValueError):
    """A run-length text that is malformed. The message names the kind of problem only."""


class Columns(BaseModel):
    """Column names in the CheXmask file."""

    model_config = ConfigDict(extra="forbid")
    id: str
    right_lung: str                                # the patient's right lung
    left_lung: str
    heart: str
    height: str
    width: str
    rca: str


class ZoneSettings(BaseModel):
    """Thresholds (config, ``settings``). There are no defaults: every value is in the config."""

    model_config = ConfigDict(extra="forbid")
    rca_min: float = Field(ge=0, le=1)             # quality_ok from this value on
    cp_fraction: float = Field(gt=0, lt=1 / 3)     # height of the CP zone, share of the lung height
    shape_tolerance: float = Field(ge=0, lt=1)     # largest difference between two width/height ratios
    max_misfit: float = Field(ge=0, le=1)          # the size check stops above this share
    coverage_bar: float = Field(ge=0, le=1)        # share of frontal films with usable zones


class Film(NamedTuple):
    dicom_id: str                                  # with prefix, as in C01
    csv_id: str                                    # as in the CheXmask file
    rows: int                                      # image size in C01, pixels
    cols: int
    in_split: bool                                 # False: the patient is not in C05


class Place(NamedTuple):
    """Where one row of the file is, and what the checks before the decoding need."""

    start: int                                     # bytes
    length: int
    height: int | None                             # mask size in pixels; None: not a whole number above 0
    width: int | None
    digest: bytes                                  # of all fields of the row


class Layout(NamedTuple):
    n_columns: int
    at: dict[str, int]                             # field of Columns -> position in the row


class Index(NamedTuple):
    layout: Layout
    n_rows: int                                    # all rows of the file
    places: dict[str, list[Place]]                 # CheXmask id -> its rows, wanted ids only


class FilmResult(NamedTuple):
    rows: list[dict] | None
    reason: str | None                             # None: usable
    notes: list[str]                               # names from NOTES


class Job(NamedTuple):
    """One shard: the films with their rows in the file, and where the table goes."""

    films: list[tuple[Film, Place]]
    path: str
    layout: Layout
    settings: ZoneSettings
    table: str
    split_hash: str


# ---------------------------------------------------------------------------------------------
# reading by row position
# ---------------------------------------------------------------------------------------------

class _Lines:
    """The lines of a binary file as text, and the byte position after the last one."""

    def __init__(self, f: BinaryIO) -> None:
        self.f, self.pos = f, 0

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        line = self.f.readline()
        if not line:
            raise StopIteration
        self.pos += len(line)
        return line.decode("utf-8")


def _reader(lines):
    csv.field_size_limit(2**31 - 1)                # one mask is far longer than the default limit of 131,072
    return csv.reader(lines, strict=True)


def _layout(header: list[str], columns: Columns) -> Layout:
    names = columns.model_dump()
    bad = [c for c in names.values() if header.count(c) != 1]
    if bad:
        raise ChexmaskError(f"the CheXmask file must have each of these columns once: {bad}")
    return Layout(len(header), {role: header.index(c) for role, c in names.items()})


def read_size(text: str) -> int | None:
    """Height or width in pixels, or None if the text is not a whole number above 0."""
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() and value > 0 else None


def index_rows(path: str | Path, columns: Columns, wanted: Collection[str]) -> Index:
    """Go through the CheXmask file once and note where the rows of the ``wanted`` ids are.

    A row may span several lines. Rows of other ids are counted, and nothing of them is kept. Raises ChexmaskError
    for a missing column and for any row that is cut off or malformed, wanted or not.
    """
    places: dict[str, list[Place]] = {}
    n_rows = 0
    with Path(path).open("rb") as f:
        lines = _Lines(f)
        rows = _reader(lines)
        try:
            layout = _layout(next(rows, []), columns)
            start = lines.pos
            for row in rows:
                if row:
                    if len(row) != layout.n_columns:
                        raise ChexmaskError("a row of the CheXmask file is cut off or malformed: it has "
                                            f"{len(row)} of {layout.n_columns} columns")
                    n_rows += 1
                    name = row[layout.at["id"]]
                    if name in wanted:
                        digest = hashlib.blake2b("\x1f".join(row).encode(), digest_size=16).digest()
                        size = (read_size(row[layout.at[k]]) for k in ("height", "width"))
                        places.setdefault(name, []).append(Place(start, lines.pos - start, *size, digest))
                start = lines.pos
        except (csv.Error, UnicodeDecodeError) as e:
            raise ChexmaskError("a row of the CheXmask file is cut off or malformed "
                                f"({type(e).__name__})") from None
    return Index(layout, n_rows, places)


def read_row(path: str | Path, start: int, length: int, expected_id: str, layout: Layout) -> dict[str, str]:
    """The texts of one row, by field of Columns. Raises ChexmaskError unless the ``length`` bytes from ``start``
    are exactly one whole row with the expected id."""
    with Path(path).open("rb") as f:
        f.seek(start)
        raw = f.read(length)
    try:
        rows = [r for r in _reader(io.StringIO(raw.decode("utf-8"), newline="")) if r]
    except (csv.Error, UnicodeDecodeError):
        rows = []
    if len(raw) != length or len(rows) != 1 or len(rows[0]) != layout.n_columns:
        raise ChexmaskError("a position in the CheXmask file does not lead to one whole row")
    fields = {role: rows[0][i] for role, i in layout.at.items()}
    if fields["id"] != expected_id:
        raise ChexmaskError("a position in the CheXmask file leads to the row of another film")
    return fields


# ---------------------------------------------------------------------------------------------
# checks of single values
# ---------------------------------------------------------------------------------------------

def check_rle(text: str, shape: tuple[int, int]) -> None:
    """Raise MaskError unless ``text`` is "start length start length ..." with whole numbers from 1 on and every run
    inside ``shape`` (rows, columns). decode_rle does not notice most of these problems."""
    if not _RLE_CHARACTERS.issuperset(text):
        raise MaskError("values that are not whole numbers")
    try:
        values = np.array([int(x) for x in text.split()], dtype=np.int64)
    except ValueError:
        raise MaskError("values that are not whole numbers") from None
    except OverflowError:
        raise MaskError("a run outside the image") from None
    if len(values) % 2:
        raise MaskError("an odd number of values")
    starts, lengths = values[0::2], values[1::2]
    if (values < 1).any():
        raise MaskError("a start or length below 1")
    n = shape[0] * shape[1]
    if (starts > n).any() or (lengths > n - starts + 1).any():
        raise MaskError("a run outside the image")


def read_rca(text: str) -> tuple[float | None, str | None]:
    """RCA text -> (value from 0 to 1, None), or (None, "missing" or "invalid")."""
    if not text.strip():
        return None, "missing"
    try:
        value = float(text.replace("_", "x"))      # Python would read 1_0 as 10
    except ValueError:
        return None, "invalid"
    return (value, None) if 0 <= value <= 1 else (None, "invalid")


def same_shape(a: tuple[int, int], b: tuple[int, int], tolerance: float) -> bool:
    """True if the width/height ratios of two sizes (rows, columns) differ by at most ``tolerance``: the larger ratio
    divided by the smaller one, minus 1. Worked out with whole numbers, so the limit itself is allowed."""
    small, large = sorted((a[1] * b[0], b[1] * a[0]))
    return Fraction(large, small) - 1 <= Fraction(str(tolerance))


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest neighbour to ``shape`` (rows, columns): each new pixel takes the old pixel that holds its centre."""
    if mask.shape == tuple(shape):
        return mask
    y, x = ((2 * np.arange(new) + 1) * old // (2 * new) for new, old in zip(shape, mask.shape, strict=True))
    return mask[y][:, x]


# ---------------------------------------------------------------------------------------------
# checks before any mask is decoded
# ---------------------------------------------------------------------------------------------

def _mask_size(film: Film, index: Index) -> tuple[int, int] | None:
    """(rows, columns) of the film's mask, or None if there is not exactly one valid size."""
    places = index.places.get(film.csv_id, [])
    if len({p.digest for p in places}) != 1 or places[0].height is None or places[0].width is None:
        return None
    return places[0].height, places[0].width


def size_check(films: list[Film], index: Index, settings: ZoneSettings) -> tuple[dict[str, int], str]:
    """Do the mask sizes fit the image sizes of C01, or only with height and width exchanged?

    Output: counts, and "pass", "stop" (more than ``max_misfit`` do not fit) or "no information". Images that are
    square within the tolerance fit either way, so they are counted and left out of the share.
    """
    n = dict.fromkeys(("n_sizes_checked", "n_fit", "n_fit_exchanged", "n_fit_neither", "n_square"), 0)
    tol = settings.shape_tolerance
    for film in films:
        mask, image = _mask_size(film, index), (film.rows, film.cols)
        if mask is None or min(image) < 1 or not film.in_split:
            continue
        if same_shape(image, (1, 1), tol):
            n["n_square"] += 1
            continue
        n["n_sizes_checked"] += 1
        fits = same_shape(mask, image, tol)
        n["n_fit" if fits else "n_fit_exchanged" if same_shape(mask[::-1], image, tol) else "n_fit_neither"] += 1
    if not n["n_sizes_checked"]:
        return n, "no information"
    misfit = Fraction(n["n_sizes_checked"] - n["n_fit"], n["n_sizes_checked"])
    return n, "stop" if misfit > Fraction(str(settings.max_misfit)) else "pass"


def table_reasons(films: list[Film], index: Index, settings: ZoneSettings) -> dict[str, str]:
    """{dicom_id: reason} for the films that get no rows because of their tables alone (reasons 1 to 6)."""
    out = {}
    for film in films:
        places = index.places.get(film.csv_id, [])
        if not film.in_split:
            reason = "patient_not_in_split"
        elif not places:
            reason = "no_chexmask_row"
        elif len({p.digest for p in places}) > 1:
            reason = "duplicates_differ"
        elif min(film.rows, film.cols) < 1:
            reason = "image_size_zero"
        elif (size := _mask_size(film, index)) is None:
            reason = "mask_size_invalid"
        elif not same_shape(size, (film.rows, film.cols), settings.shape_tolerance):
            reason = "shape_mismatch"
        else:
            continue
        out[film.dicom_id] = reason
    return out


# ---------------------------------------------------------------------------------------------
# one film, one shard
# ---------------------------------------------------------------------------------------------

def _lung_at_image_size(lung: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resample a lung. Raises LungTooSmallError if it is too flat before, or has no pixel left afterwards."""
    check_lung_height(lung)
    out = resize_mask(lung, shape)
    if lung.any() and not out.any():
        raise LungTooSmallError("a lung mask has no pixel left at image size")
    return out


def _mean_column(mask: np.ndarray) -> float:
    per_column = np.count_nonzero(mask, axis=0)
    return float((per_column * np.arange(mask.shape[1])).sum() / per_column.sum())


def film_rows(fields: dict[str, str], film: Film, settings: ZoneSettings) -> FilmResult:
    """The nine C07 rows of one film, or the reason why there are none (reasons 7 to 9). A film with rows also gets
    the first of the reasons 10 to 13 that applies, and the names of what is only counted.

    Input: the texts of its CheXmask row (see read_row), whose size was checked by table_reasons.
    """
    size, image = (read_size(fields["height"]), read_size(fields["width"])), (film.rows, film.cols)
    texts = [fields[k].strip() for k in ("right_lung", "left_lung", "heart")]
    try:
        for text in texts:
            check_rle(text, size)
    except MaskError:
        return FilmResult(None, "rle_malformed", [])
    if not any(texts):
        return FilmResult(None, "mask_missing", [])
    rca, problem = read_rca(fields["rca"])
    right, left, heart = (decode_rle(text, size) for text in texts)
    try:
        right, left = _lung_at_image_size(right, image), _lung_at_image_size(left, image)
        heart = resize_mask(heart, image)
        rows = make_zones(film.dicom_id, right, left, heart, rca, settings.rca_min, settings.cp_fraction)
    except LungTooSmallError:
        return FilmResult(None, "lung_too_small", [])

    has = {"R": bool(right.any()), "L": bool(left.any())}
    notes = [] if size == image else ["n_resampled"]
    if all(has.values()) and _mean_column(right) >= _mean_column(left):
        notes.append("n_mirrored")
    if problem:
        notes.append(f"n_rca_{problem}")
    if any(r["area_px"] == 0 and has.get(r["zone"][0], False) for r in rows):
        notes.append("n_films_with_empty_zone")
    if not all(has.values()):
        reason = "lung_empty_or_not_given"
    elif not heart.any():
        reason = "heart_empty_or_not_given"
    elif problem:
        reason = "rca_missing_or_invalid"
    else:
        reason = None if rows[0]["quality_ok"] else "low_quality"
    return FilmResult(rows, reason, notes)


def make_shard(job: Job) -> dict:
    """Make one shard: read, check and split its films, and write their rows as a C07 file with the split hash.

    This is what a worker process runs. The table gets its name only when it is complete; there is no table if no
    film has rows. Output: counts (n_films, n_with_rows, n_usable, reasons, notes) and ``without``, the pairs (image
    id, reason) of the films without usable zones. The ids are for the local list only, never for a log.
    """
    rows: list[dict] = []
    without: list[tuple[str, str]] = []
    reasons: Counter = Counter()
    notes: Counter = Counter(dict.fromkeys(NOTES, 0))
    n_with_rows = n_usable = 0
    for film, place in job.films:
        got = film_rows(read_row(job.path, place.start, place.length, film.csv_id, job.layout), film, job.settings)
        if got.reason:
            reasons[got.reason] += 1
            without.append((film.dicom_id, got.reason))
        else:
            n_usable += 1
        if got.rows:
            rows += got.rows
            n_with_rows += 1
            notes.update(got.notes)
    if rows:
        df = pd.DataFrame(rows)
        df["rca_dice"] = df["rca_dice"].astype("float64")          # also if every value of the shard is empty
        tmp = Path(job.table + ".tmp")
        write_table("zones", df, tmp, split_hash=job.split_hash)
        os.replace(tmp, job.table)
    return {"n_films": len(job.films), "n_with_rows": n_with_rows, "n_usable": n_usable,
            "reasons": dict(reasons), "notes": dict(notes), "without": without}


def read_zones(path: str | Path, current_split: str) -> pd.DataFrame:
    """Read a C07 file or shard. Raises OtherSplitError if its split hash is missing or not the current one; read_table
    does not check this for C07, because the contract does not depend on the split."""
    if read_metadata(path).get("cxr.split_hash") != current_split:
        raise OtherSplitError("a C07 file was made with another split, or holds no split hash: make it again")
    return read_table("zones", path)
