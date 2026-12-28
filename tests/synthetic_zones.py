"""Invented CheXmask masks, C01, C05, X-rays and reference boxes for the T2.B1 tests. Nothing here comes from a real
film.

Every problem that the zone script has to notice is planted a known number of times (``PLAN``). The expected zones
come from ``zones_by_pixel``, a slow second version of the zone rule that uses whole numbers only and shares no code
with ``src/cxr/shared/zones.py``. The run-length writer ``rle`` is a second version too.

Inputs of the synthetic run:  python -m tests.synthetic_zones data/interim/t2b1_synthetic
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from cxr.shared.io import read_table, write_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/shared/chexmask_zones_synthetic.yaml"
COLUMNS = ("dicom_id", "Dice RCA (Mean)", "Dice RCA (Max)", "Landmarks", "Left Lung", "Right Lung", "Heart", "Height",
           "Width")
CELL = {"right": "Right Lung", "left": "Left Lung", "heart": "Heart"}
ZONES = ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP", "CS")
FORMS = ("uneven", "two_pieces", "heart_over_lung", "edge")
MALFORMED = {"odd length": "5 2 9", "nan": "nan", "decimal": "1.0 3", "start 0": "0 3", "negative start": "-3 2",
             "length 0": "5 0", "negative length": "5 -1", "past the end": "4 99999999"}
BAD_SIZES = ("0", "", "x", "-60", "12.5", "nan")
BAD_RCA = ("-0.1", "1.2", "good", "inf", "nan")

# non-test frontal films by their first reason. All numbers differ, so two mixed-up counters would be noticed.
PLAN = {"usable": 29, "patient_not_in_split": 2, "no_chexmask_row": 5, "duplicates_differ": 3, "image_size_zero": 1,
        "mask_size_invalid": 6, "shape_mismatch": 4, "rle_malformed": 9, "mask_missing": 7, "lung_too_small": 8,
        "lung_empty_or_not_given": 10, "heart_empty_or_not_given": 11, "rca_missing_or_invalid": 12, "low_quality": 13}
NO_ROWS = tuple(PLAN)[1:10]
NINE_ROWS = tuple(PLAN)[10:]
N_TEST, N_ORPHAN = 8, 3

# Chest ImaGenome regions of each zone, written here a second time (the script reads configs/shared/zones.yaml)
REGIONS = {f"{s}{z}": tuple(f"{side} {name}" for name in names) for s, side in (("R", "right"), ("L", "left"))
           for z, names in {"UZ": ("upper lung zone", "apical zone"), "MZ": ("mid lung zone",),
                            "LZ": ("lower lung zone",), "CP": ("costophrenic angle",)}.items()}
REGIONS["CS"] = ("cardiac silhouette",)
GOLD_COLUMNS = {"image_id": "image_id", "region": "bbox_name", "x0": "original_x1", "y0": "original_y1",
                "x1": "original_x2", "y1": "original_y2"}

# A film worked out by hand: rectangles as (first row, last row + 1, first column, last column + 1).
# Right lung 120 x 50, left lung 60 x 40, heart 40 x 40 pixels. The CP zone is the lowest 15% of the lung height
# (18 and 9 rows) in the outer half (25 and 20 columns): image left for the right lung, image right for the left one.
HAND_SHAPE = (150, 130)
HAND_RECTS = {"right": (10, 130, 8, 58), "left": (30, 90, 80, 120), "heart": (70, 110, 50, 90)}
HAND_ZONES = {"RUZ": (2000, [8, 10, 57, 49]), "RMZ": (2000, [8, 50, 57, 89]), "RLZ": (1550, [8, 90, 57, 129]),
              "RCP": (450, [8, 112, 32, 129]),
              "LUZ": (800, [80, 30, 119, 49]), "LMZ": (800, [80, 50, 119, 69]), "LLZ": (620, [80, 70, 119, 89]),
              "LCP": (180, [100, 81, 119, 89]),
              "CS": (1600, [50, 70, 89, 109])}


# ---------------------------------------------------------------------------------------------
# masks, and the expected zones
# ---------------------------------------------------------------------------------------------

def rle(mask: np.ndarray) -> str:
    """Row-major run-length text with 1-based starts, as CheXmask writes it. An empty mask gives an empty text."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (mask > 0).ravel().astype(np.int8), [0]])))
    return " ".join(f"{a + 1} {b - a}" for a, b in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True))


def rect(shape: tuple[int, int], r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    m[r0:r1, c0:c1] = 1
    return m


def hand_masks() -> dict[str, np.ndarray]:
    return {k: rect(HAND_SHAPE, *r) for k, r in HAND_RECTS.items()}


def _uneven(rng: np.random.Generator, shape, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """A lung or heart whose left and right edge move by up to 3 pixels from row to row."""
    m = np.zeros(shape, dtype=np.uint8)
    for r in range(r0, r1):
        m[r, c0 + rng.integers(0, 4): c1 - rng.integers(0, 4)] = 1
    return m


def make_masks(rng: np.random.Generator, shape: tuple[int, int], form: str = "uneven") -> dict[str, np.ndarray]:
    """Right lung (image left), left lung (image right) and heart of one invented film. Shape: (rows, columns)."""
    h, w = shape
    top, low = int(rng.integers(h // 10 + 1, h // 5)), int(rng.integers(3 * h // 4, 9 * h // 10))
    wide = {"right": [w // 12, 5 * w // 12], "left": [7 * w // 12, 11 * w // 12]}
    if form == "edge":
        top, wide["right"][0], wide["left"][1] = 0, 0, w
    m = {k: _uneven(rng, shape, top, low - int(rng.integers(0, 5)), *wide[k]) for k in ("right", "left")}
    if form == "edge":
        m["right"][: h // 2, 0] = m["left"][: h // 2, -1] = 1
    if form == "two_pieces":
        cut = int(rng.integers(h // 3, h // 2))
        m["right"][cut: cut + 4] = 0
    heart = (w // 3, 3 * w // 4) if form == "heart_over_lung" else (9 * w // 20, 11 * w // 20 + 4)
    m["heart"] = _uneven(rng, shape, h // 2, low, *heart)
    return m


def zones_by_pixel(right: np.ndarray, left: np.ndarray, heart: np.ndarray,
                   cp: Fraction = Fraction(3, 20)) -> dict[str, np.ndarray]:
    """The rule of the task card, pixel by pixel: thirds by lung height; the lowest ``cp`` of the height in the outer
    half is the CP zone and is taken from the lower third. For lungs of at least 3 rows."""
    out = {z: np.zeros(right.shape, dtype=np.uint8) for z in ZONES}
    out["CS"][heart > 0] = 1
    for side, lung in (("R", right), ("L", left)):
        px = np.argwhere(lung > 0).tolist()
        if not px:
            continue
        ys, xs = [p[0] for p in px], [p[1] for p in px]
        top, low, middle2, height = min(ys), max(ys), min(xs) + max(xs), max(ys) - min(ys) + 1
        cp_rows = {y for y in range(top, low + 1) if low - y < cp * height}
        for y, x in px:
            outer = 2 * x < middle2 if side == "R" else 2 * x >= middle2
            zone = "CP" if y in cp_rows and outer else ("UZ", "MZ", "LZ")[3 * (y - top) // height]
            out[side + zone][y, x] = 1
    return out


def nearest(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest neighbour, one index at a time: the pixel that holds the centre of the new pixel."""
    def pick(new: int, old: int) -> list[int]:
        return [int(Fraction(2 * i + 1, 2) * Fraction(old, new)) for i in range(new)]
    return mask[np.ix_(pick(shape[0], mask.shape[0]), pick(shape[1], mask.shape[1]))]


def box(mask: np.ndarray) -> list[int]:
    px = np.argwhere(mask > 0)
    return [int(px[:, 1].min()), int(px[:, 0].min()), int(px[:, 1].max()), int(px[:, 0].max())] if len(px) else [0] * 4


def expected_rows(dicom_id: str, masks: dict[str, np.ndarray], shape: tuple[int, int], rca: float | None) -> list[dict]:
    """The nine C07 rows of one film; ``shape`` is the image size of C01."""
    zones = zones_by_pixel(*(nearest(masks[k], shape) for k in ("right", "left", "heart")))
    return [{"dicom_id": dicom_id, "zone": z, "area_px": int(zones[z].sum()), "bbox": box(zones[z]), "rca_dice": rca,
             "quality_ok": rca is not None and rca >= 0.7, "mask_rle": rle(zones[z])} for z in ZONES]


# ---------------------------------------------------------------------------------------------
# the CheXmask file
# ---------------------------------------------------------------------------------------------

def landmarks(rng: np.random.Generator, several_lines: bool) -> str:
    pairs = [f"[{a} {b}]" for a, b in rng.integers(0, 3000, (4, 2)).tolist()]
    return "[" + ("\n " if several_lines else " ").join(pairs) + "]"


def cells(rng: np.random.Generator, masks: dict[str, np.ndarray], rca: str = "0.9", several_lines: bool | None = None,
          **changes: str) -> dict[str, str]:
    """The texts of one row, without the id. ``changes`` overwrites cells: right, left, heart, height, width."""
    h, w = masks["right"].shape
    lines = bool(rng.integers(0, 2)) if several_lines is None else several_lines
    row = {"Dice RCA (Mean)": rca, "Dice RCA (Max)": "0.99", "Landmarks": landmarks(rng, lines),
           **{CELL[k]: rle(masks[k]) for k in CELL}, "Height": str(h), "Width": str(w)}
    names = CELL | {"height": "Height", "width": "Width"}
    return row | {names[k]: v for k, v in changes.items()}


def csv_text(rows: list[dict[str, str]], nl: str = "\n", last_ending: bool = True, columns=COLUMNS) -> str:
    def cell(text: str) -> str:
        return '"' + text.replace("\n", nl) + '"' if "\n" in text or "," in text else text
    lines = [",".join(columns), *(",".join(cell(r[c]) for c in columns) for r in rows)]
    return nl.join(lines) + (nl if last_ending else "")


# ---------------------------------------------------------------------------------------------
# a whole invented dataset
# ---------------------------------------------------------------------------------------------

@dataclass
class Film:
    raw: str                                       # id without prefix and suffix
    subject: str
    split: str | None                              # None: the patient is not in C05
    shape: tuple[int, int]                         # rows, columns in C01
    frontal: bool = True
    reason: str | None = None                      # the first reason that applies; None: usable
    rows: list[dict[str, str]] = field(default_factory=list)      # its rows in the CheXmask file
    masks: dict[str, np.ndarray] | None = None     # what these rows hold; only for films that get zones
    rca: float | None = None
    size_group: str | None = None                  # fit, exchanged, neither, square; None: not in the size check
    two_problems: bool = False
    resampled: bool = False
    mirrored: bool = False
    hidden: dict[str, np.ndarray] | None = None    # masks of a test film: they may be used only after the unlock


@dataclass
class World:
    folder: Path
    films: list[Film]
    plan: dict[str, int]
    prefix: str
    suffix: str
    n_rows_in_file: int
    boxes: dict[str, dict[str, dict[str, tuple]]] = field(default_factory=dict)      # planted by add_boxes

    xrays = property(lambda self: self.folder / "xrays")
    silver = property(lambda self: self.folder / "silver")
    gold = property(lambda self: self.folder / "gold.csv")
    images = property(lambda self: self.folder / "images.parquet")
    split = property(lambda self: self.folder / "split.parquet")
    chexmask = property(lambda self: self.folder / "chexmask.csv")

    @property
    def with_rows(self) -> list[Film]:
        """Films that get nine rows, in the order of C07."""
        return sorted((f for f in self.films if f.masks is not None), key=lambda f: self.prefix + f.raw)

    @property
    def expected(self) -> list[dict]:
        return [r for f in self.with_rows for r in expected_rows(self.prefix + f.raw, f.masks, f.shape, f.rca)]

    @property
    def counts(self) -> dict[str, int]:
        """The planted numbers, under the names that the script prints."""
        real = [f for f in self.films if f.frontal and f.split != "test"]
        rows = self.expected
        lungs = {(f.raw, s): bool(f.masks[k].any()) for f in self.with_rows for s, k in (("R", "right"), ("L", "left"))}
        holes = {r["dicom_id"] for r in rows if r["zone"] != "CS" and r["area_px"] == 0
                 and lungs[r["dicom_id"].removeprefix(self.prefix), r["zone"][0]]}
        group = [f.size_group for f in real]
        rca = [f.rows[0]["Dice RCA (Mean)"] for f in self.with_rows]
        return {"n_test_left_out": sum(f.frontal and f.split == "test" for f in self.films), "n_frontal": len(real),
                "n_sizes_checked": sum(g in ("fit", "exchanged", "neither") for g in group),
                "n_fit": group.count("fit"), "n_fit_exchanged": group.count("exchanged"),
                "n_fit_neither": group.count("neither"), "n_square": group.count("square"),
                "n_rows_in_file": self.n_rows_in_file,
                "n_duplicates_same": sum(len(f.rows) > 1 and f.reason != "duplicates_differ" for f in real),
                "n_usable": self.plan["usable"],
                "n_has_zones": sum(self.plan[k] for k in ("usable", "rca_missing_or_invalid", "low_quality")),
                **{k: v for k, v in self.plan.items() if k != "usable"},
                "n_resampled": sum(f.resampled for f in self.with_rows),
                "n_mirrored": sum(f.mirrored for f in self.with_rows),
                "n_rca_missing": rca.count(""), "n_rca_invalid": sum(t in BAD_RCA for t in rca),
                "n_films_with_empty_zone": len(holes)}

    def checks(self, target: Path) -> dict[str, dict]:
        """The config parts overlay and iou with the files of add_xrays and add_boxes, and outputs in ``target``."""
        cfg = yaml.safe_load(CONFIG.read_text(encoding="ascii"))
        return {"overlay": cfg["overlay"] | {"images_root": str(self.xrays), "fig": str(target / "overlay.png"),
                                             "ids": str(target / "overlay_ids.csv")},
                "iou": cfg["iou"] | {"silver": str(self.silver), "gold": str(self.gold),
                                     "out": str(target / "zone_iou.csv"),
                                     "regions": str(ROOT / "configs/shared/zones.yaml")}}

    def config(self, path: Path, target: Path, **changes) -> str:
        """Write a run config: the synthetic one with this dataset, outputs in ``target``, and ``changes``. The parts
        overlay and iou are left out, unless ``changes`` has them (see ``checks``)."""
        cfg = yaml.safe_load(CONFIG.read_text(encoding="ascii")) | {"overlay": None, "iou": None}
        cfg |= {"images": str(self.images), "split": str(self.split), "chexmask": str(self.chexmask),
                "id_prefix": self.prefix, "id_suffix": self.suffix, "runs_dir": str(target / "runs"),
                "shard_dir": str(target / "shards"), "out": str(target / "zones.parquet"), "workers": 1}
        for part in ("settings", "columns"):
            cfg[part] |= changes.pop(part, {})
        path.write_text(yaml.safe_dump(cfg | changes))
        return str(path)


def _resized(rng: np.random.Generator, shape: tuple[int, int], double: bool, form: str) -> dict[str, np.ndarray]:
    """Masks at half or double size of an image with even height and width."""
    h, w = shape
    return make_masks(rng, (2 * h, 2 * w) if double else (h // 2, w // 2), form)


def _with_empty_zone(lung: np.ndarray, zone: str) -> np.ndarray:
    """A right lung that ends in an inner tip, so that its CP zone is empty, or a lung without its middle third."""
    x0, y0, x1, y1 = box(lung)
    out, height = lung.copy(), y1 - y0 + 1
    if zone == "CP":
        out[y0 + 3 * height // 4:, : (x0 + x1) // 2 + 1] = 0
    else:
        out[y0 + height // 3: y0 + 2 * height // 3 + 1] = 0
    return out


def _planted(rng: np.random.Generator, reason: str, i: int, shape: tuple[int, int]) -> dict:
    """Fields of the i-th film with this first reason. ``two_problems`` marks films with a second, later reason."""
    form = FORMS[i % 4]
    m = make_masks(rng, shape, form)
    good, low = f"{rng.uniform(0.7, 1):.6f}", f"{rng.uniform(0, 0.69):.6f}"
    square = (60, 60)
    bad = list(MALFORMED.values())
    if reason == "usable":
        text = ("0.7", "1.0", "1")[i] if i < 3 else good
        out = {"rca": float(text), "size_group": "fit"}
        if i in (3, 4, 5, 6, 7, 8):                         # square films; the last two almost
            shape = square if i < 7 else (120, 121)
            m, out["size_group"] = make_masks(rng, shape, form), "square"
        elif i in (9, 10, 11, 12):
            m, out["resampled"] = _resized(rng, shape, i > 10, form), True
        elif i in (13, 14, 15):
            m, out["mirrored"] = m | {"right": m["left"], "left": m["right"]}, True
        elif i >= 18 and i < 24:                            # a lung that is there, with one zone that is empty
            m = m | {("right", "left")[i % 2]: _with_empty_zone(m[("right", "left")[i % 2]], ("CP", "MZ")[i % 2])}
        row = cells(rng, m, text)
        return out | {"shape": shape, "masks": m, "rows": [row] * {16: 2, 17: 3}.get(i, 1)}
    if reason == "patient_not_in_split":
        return {"split": None, "rows": [cells(rng, m, good)] if i % 2 == 0 else [], "two_problems": i % 2 == 1}
    if reason == "no_chexmask_row":
        return {"shape": (0, 0) if i == 0 else shape, "two_problems": i == 0}
    if reason == "duplicates_differ":
        a = cells(rng, m, good, **({"left": bad[0]} if i == 0 else {}))
        b = [{"Dice RCA (Mean)": low}, {"Right Lung": rle(m["heart"])}, {"Landmarks": "[[1 2]]"}][i % 3]
        return {"rows": [a, a | b], "two_problems": i == 0}
    if reason == "image_size_zero":
        return {"shape": (0, 0), "rows": [cells(rng, m, good, right=bad[2])], "two_problems": True}
    if reason == "mask_size_invalid":
        change = {("height", "width")[i % 2]: BAD_SIZES[i % 6]} | ({"heart": bad[1]} if i == 0 else {})
        return {"rows": [cells(rng, m, good, **change)], "two_problems": i == 0}
    if reason == "shape_mismatch":
        if i % 4 == 3:                                      # the image is square, the mask is not
            return {"shape": square, "rows": [cells(rng, m, good)], "size_group": "square"}
        m = make_masks(rng, square if i % 4 == 2 else shape[::-1])
        return {"rows": [cells(rng, m, good, **({"right": bad[0]} if i == 1 else {}))], "two_problems": i == 1,
                "size_group": "neither" if i % 4 == 2 else "exchanged"}
    out = {"size_group": "fit"}
    if reason == "rle_malformed":
        cell = ("right", "left", "heart")[i % 3]
        others = {k: "" for k in CELL if k != cell} if i == 0 else {}
        return out | {"rows": [cells(rng, m, low if i == 0 else good, **others, **{cell: bad[i % len(bad)]})],
                      "two_problems": i == 0}
    if reason == "mask_missing":
        return out | {"rows": [cells(rng, m, "" if i == 0 else good, right="", left="", heart="")],
                      "two_problems": i == 0}
    if reason == "lung_too_small":                          # 1 row; 2 rows; 2 rows before, 2 rows after resampling
        kind = i % 4
        m = m if kind < 2 else _resized(rng, shape, kind == 3, "uneven")
        k, n = ("right", "left")[i % 2], (1, 2, 2, 4)[kind]
        a = 2 * (m[k].shape[0] // 4)
        keep = np.zeros_like(m[k])
        keep[a: a + n] = m[k][a: a + n]
        m = m | {k: keep}
        return out | {"rows": [cells(rng, m, low if i == 0 else good, **({"left": ""} if i == 0 else {}))],
                      "two_problems": i == 0}
    if reason == "lung_empty_or_not_given":
        gone = [("right", "left"), ("right", "heart"), ("right",), ("left",), ("left",)][i % 5]
        text = "" if i == 0 else good
        m = m | {k: np.zeros_like(m[k]) for k in gone}
        return out | {"masks": m, "rca": float(text) if text else None, "rows": [cells(rng, m, text)],
                      "two_problems": i < 2}
    if reason == "heart_empty_or_not_given":
        text = low if i == 0 else good
        m = m | {"heart": np.zeros_like(m["heart"])}
        return out | {"masks": m, "rca": float(text), "rows": [cells(rng, m, text)], "two_problems": i == 0}
    if reason == "rca_missing_or_invalid":                  # with 12 films: 7 missing, 5 invalid
        return out | {"masks": m, "rca": None, "rows": [cells(rng, m, BAD_RCA[i] if i < 5 else "")]}
    assert reason == "low_quality"
    text = ("0.699999", "0")[i] if i < 2 else low
    return out | {"masks": m, "rca": float(text), "rows": [cells(rng, m, text)]}


def build_world(folder: Path, seed: int, plan: dict[str, int] = PLAN, prefix: str = "syn:", suffix: str = "",
                landscape: bool = False, square: bool = False, nl: str = "\n", last_ending: bool = True) -> World:
    """Write images.parquet (C01), split.parquet (C05) and chexmask.csv into ``folder``.

    Half of the test films hold masks that would give zones, as real test films do; the other half hold text that is
    no mask. Rows of lateral films and of films that are not in C01 hold no mask either. So a script that reads any of
    them gets a film or a problem that was not planted.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    numbers = iter(rng.permutation(10**6)[:1000].tolist())

    def shape() -> tuple[int, int]:                         # even; unless ``square``, at least 6% from square
        if square:
            return 60, 60
        long, short = 2 * int(rng.integers(32, 43)), 2 * int(rng.integers(24, 31))
        return (short, long) if landscape else (long, short)

    films: list[Film] = []

    def add(**fields) -> None:
        n = next(numbers)
        if square and fields.get("size_group") == "fit":
            fields["size_group"] = "square"
        films.append(Film(**{"raw": f"zq{n:06d}", "subject": f"{prefix}zp{n:06d}", "shape": shape(),
                             "split": ("fit", "val", "cal_p1", "cal_p2")[len(films) % 4]} | fields))

    for reason, n in plan.items():
        for i in range(n):
            size = shape()
            add(**{"shape": size, "reason": None if reason == "usable" else reason} | _planted(rng, reason, i, size))
    closed = {c: "NOT TO BE READ" for c in COLUMNS[1:]}
    for i in range(N_TEST):                                 # half of them would give zones, the others an error
        size = shape()
        m = make_masks(rng, size, FORMS[i % 4])
        add(split="test", shape=size, rows=[cells(rng, m, **({} if i % 2 else dict.fromkeys(CELL, "NOT TO BE READ")))],
            hidden=m if i % 2 else None)
    for i in range(5):
        add(frontal=False, rows=[closed], **({"split": "test"} if i == 0 else {}))
    if plan.get("usable", 0) > 1:
        films[1].subject = films[0].subject                 # one patient with two films
    films = [films[i] for i in rng.permutation(len(films))]

    images = pd.DataFrame([{"dicom_id": prefix + f.raw, "subject_id": f.subject, "study_id": f"{prefix}zs{f.raw[2:]}",
                            "source": prefix[:-1], "view": "PA" if f.frontal else "LATERAL", "posture": "erect",
                            "study_date": None, "study_time": None, "rows": f.shape[0], "cols": f.shape[1],
                            "path": f"invented/{f.raw}.png", "is_frontal": f.frontal} for f in films])
    write_table("images", images, folder / "images.parquet")
    split = pd.DataFrame([{"subject_id": f.subject, "split": f.split, "held_out_benchmark": False}
                          for f in films if f.split]).drop_duplicates("subject_id")
    write_table("split", split.reset_index(drop=True), folder / "split.parquet")

    rows = [{"dicom_id": f.raw + suffix} | r for f in films for r in f.rows]
    rows += [{"dicom_id": f"zq{next(numbers):06d}{suffix}"} | closed for _ in range(N_ORPHAN)]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    (folder / "chexmask.csv").write_bytes(csv_text(rows, nl, last_ending).encode())
    return World(folder, films, plan, prefix, suffix, len(rows))


def hand_world(folder: Path, mask_shape: tuple[int, int] = HAND_SHAPE,
               masks: dict[str, np.ndarray] | None = None) -> tuple[World, str]:
    """One film with the two lungs and the heart worked out by hand -> (the dataset, its image id)."""
    world = build_world(folder, 6108, {"usable": 1})
    film = next(f for f in world.films if f.reason is None and f.frontal and f.split != "test")
    images = read_table("images", world.images)
    images.loc[images["dicom_id"] == "syn:" + film.raw, ["rows", "cols"]] = HAND_SHAPE
    write_table("images", images, world.images)
    row = {"dicom_id": film.raw} | cells(np.random.default_rng(0), masks or hand_masks(), "0.83")
    assert (row["Height"], row["Width"]) == tuple(map(str, mask_shape))
    world.chexmask.write_text(csv_text([row]))
    return world, "syn:" + film.raw


# ---------------------------------------------------------------------------------------------
# X-rays, reference boxes, and the IoU table that they must give (Unit 2)
# ---------------------------------------------------------------------------------------------

def add_xrays(world: World, seed: int) -> None:
    """One grey picture per film of C01, with its size: a bright body, dark lungs and a bright heart, plus noise."""
    rng = np.random.default_rng(seed)
    for f in world.films:
        h, w = max(f.shape[0], 1), max(f.shape[1], 1)                   # a size of 0 occurs in C01, not in a picture
        x = np.full((h, w), 150.0)
        masks = f.masks or f.hidden
        if masks:
            for name, grey in (("right", 60), ("left", 60), ("heart", 200)):
                x[nearest(masks[name], (h, w)) > 0] = grey
        x += rng.normal(0, 8, (h, w))
        path = world.xrays / f"invented/{f.raw}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(x.clip(0, 255).astype(np.uint8)).save(path)


def _planted_boxes(rng: np.random.Generator, masks: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, list]:
    """Region -> [x0, y0, x1, y1] with the end not included: the box of its zone, moved a little. Some are left out,
    some have no area, and some go over the image edge."""
    h, w = shape
    zones = zones_by_pixel(*(nearest(masks[k], shape) for k in ("right", "left", "heart")))
    out = {}
    for zone, regions in REGIONS.items():
        x0, y0, x1, y1 = box(zones[zone])
        if not zones[zone].any():
            x0, y0, x1, y1 = 3, 3, 12, 12                                # the reference has a box, our zone is empty
        x0, y0, x1, y1 = (v + int(d) for v, d in zip((x0, y0, x1 + 1, y1 + 1), rng.integers(-6, 7, 4), strict=True))
        middle = (y0 + y1) // 2
        parts = [[x0, middle - 2, x1, y1], [x0 + 3, y0, x1 - 3, middle]] if len(regions) == 2 else [[x0, y0, x1, y1]]
        for region, b in zip(regions, parts, strict=True):
            kind = rng.integers(0, 20)
            if kind == 0:
                continue
            out[region] = {1: [b[0], b[1], b[0], b[3]], 2: [w + 2, 1, w + 9, 8], 3: [-7, b[1], b[2], h + 5]}.get(
                int(kind), b)
    return out


def _cut(b: list, shape: tuple[int, int]) -> tuple | None:
    x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], shape[1]), min(b[3], shape[0])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def add_boxes(world: World, seed: int, end_included: bool = False) -> None:
    """Write silver/<image id>_SceneGraph.json and gold.csv, and keep in ``world.boxes`` what they hold after the cut
    at the image edge.

    Silver files of films that may not be read hold no JSON. The gold file covers only test films. The fields without
    ``original_`` hold other numbers, as in the real files, where they belong to a small copy of the image.
    """
    rng = np.random.default_rng(seed)
    world.silver.mkdir(exist_ok=True)
    world.boxes = {"silver": {}, "gold": {}}
    gold, last = [], int(end_included)
    for i, f in enumerate(sorted(world.films, key=lambda f: f.raw)):
        path = world.silver / f"{f.raw}_SceneGraph.json"
        if f.masks is None:
            if i % 3:
                path.write_text("NOT TO BE READ")
        masks, name = (f.masks, "silver") if f.masks is not None else (f.hidden, "gold")
        if masks is None:
            continue
        planted = _planted_boxes(rng, masks, f.shape)
        world.boxes[name][f.raw] = {r: c for r, b in planted.items() if (c := _cut(b, f.shape))}
        small = {"x1": 1, "y1": 2, "x2": 30, "y2": 31, "width": 29, "height": 29}
        things = [small | {"object_id": f"{f.raw}_{r}", "bbox_name": r, "original_x1": b[0], "original_y1": b[1],
                           "original_x2": b[2] - last, "original_y2": b[3] - last, "original_width": b[2] - b[0],
                           "original_height": b[3] - b[1]}
                  for r, b in (planted | {"trachea": [1, 1, 9, 9], "right lung": [0, 0, 20, 20]}).items()]
        if name == "gold":
            gold += [{"image_id": f.raw} | {k: t[k] for k in t if k != "object_id"} for t in things]
        elif rng.integers(0, 12):
            path.write_text(json.dumps({"image_id": f.raw, "objects": things, "attributes": []}))
        else:
            world.boxes[name][f.raw] = {}                                # no silver file for this film
    pd.DataFrame(gold)[["image_id", "bbox_name", *(c for c in gold[0] if c not in ("image_id", "bbox_name"))]].to_csv(
        world.gold, index=False)


def expected_iou(films: list[Film], boxes: dict, box_set: str, bar: float = 0.5) -> pd.DataFrame:
    """The 13 rows of one box set, film by film and with whole numbers. ``films`` hold masks or hidden masks."""
    ours = [zones_by_pixel(*(nearest((f.masks or f.hidden)[k], f.shape) for k in ("right", "left", "heart")))
            for f in films]
    good = [f.masks is None or (f.rca is not None and f.rca >= 0.7) for f in films]
    rows = []
    for kind, zone, regions in [("zone", z, REGIONS[z]) for z in ZONES] + [
            ("info", z, (r,)) for z in ("RUZ", "LUZ") for r in REGIONS[z]]:
        ious, empty, missing = {}, 0, 0
        for i, f in enumerate(films):
            ref = [boxes[box_set].get(f.raw, {}).get(r) for r in regions]
            mask = ours[i][zone]
            empty, missing = empty + (not mask.any()), missing + (None in ref)
            if mask.any() and None not in ref:
                a, b = box(mask), [min(r[0] for r in ref), min(r[1] for r in ref), max(r[2] for r in ref),
                                   max(r[3] for r in ref)]
                mine = {(x, y) for x in range(a[0], a[2] + 1) for y in range(a[1], a[3] + 1)}
                theirs = {(x, y) for x in range(b[0], b[2]) for y in range(b[1], b[3])}
                ious[i] = Fraction(len(mine & theirs), len(mine | theirs))
        some = [v for i, v in ious.items() if good[i]]
        median = statistics.median(some) if some else None
        assert some and ious                                             # invented data always gives a median
        rows.append({"box_set": box_set, "zone": zone, "row_type": kind, "regions": " + ".join(regions),
                     "median_iou": float(median), "n_images": len(some),
                     "median_iou_all": float(statistics.median(ious.values())), "n_images_all": len(ious),
                     "n_empty_zone": empty, "n_missing_box": missing, "iou_bar": bar,
                     "below_bar": bool(median < Fraction(bar)) if kind == "zone" else None, "reason": ""})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    made = build_world(Path(sys.argv[1]), seed=6109)
    add_xrays(made, seed=6114)
    add_boxes(made, seed=6117)
    (made.folder / "planted.json").write_text(json.dumps(made.counts, indent=1))
    print(f"invented inputs with {len(made.films)} films written to {made.folder}")
