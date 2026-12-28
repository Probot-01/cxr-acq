"""Checks of the zones in C07 (T2.B1): IoU with Chest ImaGenome boxes, overlay figure, comparison of two tables.

Boxes are [x0, y0, x1, y1] in pixels of the original image, x to the right and y down, both from 0. C07 boxes include
their last pixel. Everything here works on half-open boxes, where x1 and y1 are the first pixel outside.
Messages show counts and column names only, never an id.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import yaml
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from PIL import Image

from cxr.shared.io import guard_test
from cxr.shared.zones import ALL_ZONES, decode_rle

CORNERS = ("original_x1", "original_y1", "original_x2", "original_y2")     # ImaGenome: pixels of the original image
COMPARED = ("area_px", "bbox", "rca_dice", "quality_ok", "mask_rle")
# A rounding tolerance, not a research threshold. scripts/devrun_nih.py reads the RCA with pandas, we read it with
# float(). Before version 3.1, pandas reads many texts with 16 or more decimals up to about 2e-16 differently.
RCA_ROUNDING = 1e-12
GRID = 5                                                                   # panels per row and column of the figure
PANEL_PIXELS = 700                                                         # larger images are drawn smaller
# Neighbouring colours were checked for colour blindness (worst pair 11.1, limit 8). Left and right share a colour,
# and every zone also carries its name. The heart is a white outline, because it can touch every other zone.
COLOURS = {"UZ": "#338ced", "MZ": "#e76624", "LZ": "#00a888", "CP": "#d28e05", "CS": "#ffffff"}
MEANING = {"UZ": "upper third", "MZ": "middle third", "LZ": "lower third", "CP": "CP angle",
           "CS": "heart (white outline)"}


class BoxError(ValueError):
    """A file with reference boxes does not have the expected names or content."""


class ZoneBoxes(NamedTuple):
    """C07 without its masks, for n films. ``box`` is half-open; the box of an empty zone (area 0) has no meaning."""
    ids: list[str]
    area: np.ndarray                                   # (n, 9), pixels
    box: np.ndarray                                    # (n, 9, 4), pixels
    quality: np.ndarray                                # (n,), quality_ok


# ---------------------------------------------------------------------------------------------
# boxes and IoU
# ---------------------------------------------------------------------------------------------

def half_open(box, inclusive: bool) -> np.ndarray:
    """Boxes (..., 4) -> the same boxes with the end not included."""
    return np.asarray(box, dtype=float) + np.array([0, 0, 1, 1]) * bool(inclusive)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of half-open boxes (..., 4) -> (...), 0 to 1. NaN if one of the boxes is NaN."""
    side = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    both = side[..., 0] * side[..., 1]
    area = [(x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1]) for x in (a, b)]
    union = area[0] + area[1] - both
    return np.divide(both, union, out=np.where(np.isnan(union), np.nan, 0.0), where=union > 0)


def cut(box: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """A half-open box (4,) cut at the image edge. NaN if a value is missing or no area is left."""
    out = np.array([max(box[0], 0), max(box[1], 0), min(box[2], cols), min(box[3], rows)])
    return out if not np.isnan(box).any() and out[2] > out[0] and out[3] > out[1] else np.full(4, np.nan)


def region_names(path: str | Path) -> dict[str, str]:
    """ImaGenome region -> zone, from the part imagenome_regions of configs/shared/zones.yaml."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["imagenome_regions"]


def zone_boxes(table: pa.Table | pd.DataFrame) -> ZoneBoxes:
    """C07 rows (the masks may be left out) -> arrays. Every film needs its nine zones, in the usual order."""
    if isinstance(table, pd.DataFrame):
        table = pa.Table.from_pandas(table, preserve_index=False)
    n = len(table) // len(ALL_ZONES)
    ids, names = table["dicom_id"].to_numpy(), table["zone"].to_numpy()
    first = ids[:: len(ALL_ZONES)]
    if len(table) != n * len(ALL_ZONES) or list(names) != list(ALL_ZONES) * n or len(set(first)) != n or (
            ids != np.repeat(first, len(ALL_ZONES))).any():
        raise ValueError("the rows of C07 are not nine zones for each film, in the usual order")
    box = pc.list_flatten(table["bbox"]).to_numpy().reshape(n, len(ALL_ZONES), 4)
    return ZoneBoxes(first.tolist(), table["area_px"].to_numpy().reshape(n, -1), half_open(box, inclusive=True),
                     table["quality_ok"].to_numpy().reshape(n, -1)[:, 0])


# ---------------------------------------------------------------------------------------------
# reference boxes
# ---------------------------------------------------------------------------------------------

def silver_files(folder: str | Path, suffix: str, wanted: set[str]) -> dict[str, Path]:
    """Image id -> file, for the ids in ``wanted`` only. The ids come from the names; no file is opened."""
    names = [e.name for e in os.scandir(folder)]
    odd = sum(not n.endswith(suffix) or n == suffix for n in names)
    if odd:
        raise BoxError(f"{odd} of {len(names)} files in the silver folder are not named <image id>{suffix}")
    found = {name: Path(folder) / n for n in names if (name := n.removesuffix(suffix)) in wanted}
    if not found:
        raise BoxError(f"no file of {len(names)} in the silver folder is named after an image of this run")
    return found


def _collect(boxes: dict[str, np.ndarray], region: str, box: np.ndarray) -> None:
    """Keep one box per region. Two boxes that differ count as missing, because nothing says which one is right."""
    if region in boxes and not np.array_equal(boxes[region], box, equal_nan=True):
        box = np.full(4, np.nan)
    boxes[region] = box


def _in_order(boxes: dict[str, np.ndarray], regions: list[str], rows: int, cols: int, end_included: bool) -> np.ndarray:
    empty = np.full(4, np.nan)
    return np.array([cut(half_open(boxes.get(r, empty), end_included), rows, cols) for r in regions])


def read_silver(files: dict[str, Path], films: list[tuple[str, int, int]], regions: list[str],
                end_included: bool) -> np.ndarray:
    """Boxes of the silver files -> (films, regions, 4), half-open, cut at the image edge, NaN if missing.

    Inputs: files (from silver_files); films (image id without prefix, rows, columns); regions (ImaGenome names);
    end_included (True if x2 and y2 are the last pixel inside). A film without a file has no boxes.
    """
    out = np.full((len(films), len(regions), 4), np.nan)
    for i, (name, rows, cols) in enumerate(films):
        if name not in files:
            continue
        found: dict[str, np.ndarray] = {}
        try:
            graph = json.loads(files[name].read_text(encoding="utf-8"))
            if graph["image_id"] != name:
                raise BoxError("a silver file holds another image id than its name")
            for thing in graph["objects"]:
                if thing["bbox_name"] in regions:
                    _collect(found, thing["bbox_name"], np.array([thing[k] for k in CORNERS], dtype=float))
        except BoxError:
            raise
        except KeyError as e:
            raise BoxError(f"a silver file has no field {e}") from None
        except (TypeError, ValueError) as e:
            raise BoxError(f"a silver file does not have the expected form ({type(e).__name__})") from None
        out[i] = _in_order(found, regions, rows, cols, end_included)
    return out


def read_gold(path: str | Path, columns: dict[str, str], films: list[tuple[str, int, int]], regions: list[str],
              end_included: bool) -> np.ndarray:
    """Boxes of the gold file -> the same array as read_silver. Gold films are test patients: needs the test lock.

    ``columns``: names in the file for image_id, region, x0, y0, x1, y1. A film without a row in the file has no boxes.
    If no film has one, this is an error: the ids have another form, or the run has no gold films.
    """
    guard_test("T2.B1, gold boxes")
    header = list(pd.read_csv(path, nrows=0).columns)
    if missing := [c for c in columns.values() if c not in header]:
        raise BoxError(f"columns not found in the gold file: {', '.join(missing)}")
    table = pd.read_csv(path, usecols=list(columns.values()), dtype={columns["image_id"]: str, columns["region"]: str})
    known = set(table[columns["image_id"]].dropna())
    if known.isdisjoint(name for name, _, _ in films):
        raise BoxError(f"none of the {len(known)} image ids in the gold file belongs to one of the {len(films)} films "
                       "of this run. Check the form of the ids, and whether this run includes the gold films")
    table = table[table[columns["region"]].isin(regions)]
    values = table[[columns[k] for k in ("x0", "y0", "x1", "y1")]].to_numpy(dtype=float)
    found: dict[str, dict[str, np.ndarray]] = {}
    for name, region, box in zip(table[columns["image_id"]], table[columns["region"]], values, strict=True):
        _collect(found.setdefault(name, {}), region, box)
    return np.array([_in_order(found.get(name, {}), regions, rows, cols, end_included) for name, rows, cols in films]
                    ).reshape(len(films), len(regions), 4)


# ---------------------------------------------------------------------------------------------
# IoU table
# ---------------------------------------------------------------------------------------------

def _median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if len(values) else None


def iou_table(box_set: str, zones: ZoneBoxes | None, boxes: np.ndarray | None, regions: dict[str, str], bar: float,
              reason: str = "") -> pd.DataFrame:
    """Median IoU of each zone with its reference box: nine zone rows, and one information row for each region of a
    zone that has two regions.

    Inputs: zones and boxes in the same order of films; boxes in the order of ``regions`` (region -> zone); bar (a
    zone row gets the flag below_bar if its median over the films with quality_ok is below it). Two regions are
    compared as the smallest box around both, and both are needed. With ``reason`` the rows are empty and give it.
    """
    names = list(regions)
    specs = [("zone", z, [r for r in names if regions[r] == z]) for z in ALL_ZONES]
    specs += [("info", z, [r]) for _, z, some in specs if len(some) > 1 for r in some]
    rows = []
    for kind, zone, some in specs:
        row = {"box_set": box_set, "zone": zone, "row_type": kind, "regions": " + ".join(some), "median_iou": None,
               "n_images": None, "median_iou_all": None, "n_images_all": None, "n_empty_zone": None,
               "n_missing_box": None, "iou_bar": bar, "below_bar": None, "reason": reason}
        rows.append(row)
        if reason:
            continue
        j = ALL_ZONES.index(zone)
        part = boxes[:, [names.index(r) for r in some]]
        reference = np.concatenate([part[..., :2].min(axis=1), part[..., 2:].max(axis=1)], axis=1)     # NaN stays NaN
        there, known = zones.area[:, j] > 0, ~np.isnan(reference).any(axis=1)
        value = iou(zones.box[:, j], reference)
        use = there & known
        good = _median(value[use & zones.quality])
        row |= {"median_iou": good, "n_images": int((use & zones.quality).sum()), "median_iou_all": _median(value[use]),
                "n_images_all": int(use.sum()), "n_empty_zone": int((~there).sum()),
                "n_missing_box": int((~known).sum()),
                "below_bar": bool(good < bar) if kind == "zone" and good is not None else None}
        if good is None:
            row["reason"] = ("no image has this zone and a box" if not use.any()
                             else "no image with good mask quality has this zone and a box")
    counts = {k: "Int64" for k in ("n_images", "n_images_all", "n_empty_zone", "n_missing_box")}
    return pd.DataFrame(rows).astype(counts | {"median_iou": "float64", "median_iou_all": "float64",
                                               "below_bar": object})


# ---------------------------------------------------------------------------------------------
# overlay figure
# ---------------------------------------------------------------------------------------------

def pick_films(ids: list[str], n: int, seed: int) -> list[str]:
    """``n`` films (or all, if there are fewer) in random order. The order of ``ids`` does not matter."""
    ids = sorted(ids)
    return [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:n]]


def write_ids(order: list[str], path: str | Path) -> None:
    """The local list that links the numbers in the figure to image ids."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("number", "dicom_id"), *enumerate(order, start=1)])


def _grey(path: Path, rows: int, cols: int, shape: tuple[int, int]) -> np.ndarray:
    """An image as grey values 0 to 255, drawn at ``shape``. Another size than in C01, or more than 8 bits, is an
    error: the masks would lie at the wrong place, or most pixels would turn white."""
    with Image.open(path) as im:
        if im.size != (cols, rows) or im.mode.startswith(("I", "F")):
            raise ValueError("image size or type")
        return np.asarray(im.convert("L").resize(shape[::-1], Image.Resampling.BOX))


def _panel(ax, grey: np.ndarray, masks: dict[str, np.ndarray], fill: float = 0.3) -> None:
    """One image with the outline, a light fill and the name of each zone that is not empty."""
    picture = np.repeat(grey[:, :, None].astype(float), 3, axis=2)
    for zone, m in masks.items():
        if zone != "CS":
            picture[m > 0] = (1 - fill) * picture[m > 0] + fill * 255 * np.array(to_rgb(COLOURS[zone[1:]]))
    ax.imshow(picture.round().astype(np.uint8), interpolation="nearest")
    for zone, m in masks.items():
        if not m.any():
            continue
        colour = COLOURS[zone if zone == "CS" else zone[1:]]
        edge = np.pad(m, 1)                                                # so that a zone at the image edge is closed
        ax.contour(np.arange(-1, m.shape[1] + 1), np.arange(-1, m.shape[0] + 1), edge, levels=[0.5], colors=[colour],
                   linewidths=0.9)
        y, x = (float(v.mean()) for v in np.nonzero(m))
        ax.text(x, y, zone, color="white", fontsize=7, fontweight="bold", ha="center", va="center",
                path_effects=[withStroke(linewidth=1.8, foreground="black")])


def save_figure(fig: Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def draw_overlay(order: list[str], films: dict[str, tuple[int, int, Path]], rows: pd.DataFrame, path: str | Path,
                 title: str) -> dict[str, int]:
    """Draw the zones of up to 25 films on their images and save the figure. It shows numbers, never ids.

    Inputs: order (image ids, number 1 first); films (id -> image rows, columns, image file); rows (their C07 rows).
    A film whose image is missing, or cannot be used, keeps an empty panel; no other film takes its place.
    Output: counts of films, missing images and images that cannot be used.
    """
    fig = Figure(figsize=(17, 18.5), layout="constrained")
    axes = fig.subplots(GRID, GRID).ravel()
    n_missing = n_unusable = 0
    by_film = dict(list(rows.groupby("dicom_id")))
    for ax in axes:
        ax.axis("off")
    for number, (ax, name) in enumerate(zip(axes, order, strict=False), start=1):
        n_rows, n_cols, file = films[name]
        part = by_film[name]
        rca, ok = part["rca_dice"].iloc[0], bool(part["quality_ok"].iloc[0])
        ax.set_title(f"{number}: " + ("no valid RCA" if pd.isna(rca) else f"RCA {rca:.2f}")
                     + ("" if ok else ", low quality"), fontsize=10)
        step = math.ceil(max(n_rows, n_cols) / PANEL_PIXELS)
        masks = {z: decode_rle(text, (n_rows, n_cols))[step // 2:: step, step // 2:: step]
                 for z, text in zip(part["zone"], part["mask_rle"], strict=True)}
        try:
            grey = _grey(file, n_rows, n_cols, masks["CS"].shape)
        except FileNotFoundError:
            n_missing, problem = n_missing + 1, "image file missing"
        except (OSError, ValueError):
            n_unusable, problem = n_unusable + 1, "image cannot be used"
        else:
            _panel(ax, grey, masks)
            continue
        ax.text(0.5, 0.5, problem, transform=ax.transAxes, ha="center", va="center", fontsize=11)
    notes = [f"{n} image{word}{'s' if n > 1 else ''} {end}" for n, word, end in (
        (n_missing, " file", "missing"), (n_unusable, "", "cannot be used")) if n]
    fig.suptitle("\n".join([title, "R and L are the patient's right and left side; R lies on the left of the image",
                            *([", ".join(notes)] if notes else [])]), fontsize=13)
    fig.legend(handles=[Patch(facecolor=COLOURS[k] if k != "CS" else "#555555", edgecolor=COLOURS[k], linewidth=1.5,
                              label=v) for k, v in MEANING.items()],
               loc="outside lower center", ncols=len(MEANING), fontsize=11, frameon=False)
    save_figure(fig, path)
    return {"n_overlay_films": len(order), "n_overlay_images_missing": n_missing,
            "n_overlay_images_unusable": n_unusable}


# ---------------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------------

def compare_zones(ours: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Compare two C07 tables row by row, for the films that are in both. All values must be the same; only the RCA
    may differ by rounding (RCA_ROUNDING). An empty value and a given one are different.

    Output: counts of films in both and in one table only, rows in both, equal rows, and different values by column;
    and the largest RCA difference (Dice, 0 to 1), which is None if no row has an RCA in both tables.
    """
    a, b = set(ours["dicom_id"]), set(reference["dicom_id"])
    both = ours.merge(reference, on=["dicom_id", "zone"], suffixes=("_a", "_b"), validate="one_to_one")
    wrong = {}
    for c in COMPARED:
        x, y = both[f"{c}_a"], both[f"{c}_b"]
        if c == "bbox":
            x, y = x.map(tuple), y.map(tuple)
        wrong[c] = ~((x == y) | (x.isna() & y.isna())).to_numpy(dtype=bool)
    gap = (both["rca_dice_a"].astype(float) - both["rca_dice_b"].astype(float)).abs().to_numpy()
    wrong["rca_dice"] &= ~(gap <= RCA_ROUNDING)                            # NaN stays a difference
    return {"n_films_both": len(a & b), "n_films_only_ours": len(a - b), "n_films_only_reference": len(b - a),
            "n_rows_both": len(both), "n_rows_equal": int((~np.any(list(wrong.values()), axis=0)).sum()),
            "different": {c: int(w.sum()) for c, w in wrong.items()},
            "largest_rca_difference": None if np.isnan(gap).all() else float(np.nanmax(gap))}
