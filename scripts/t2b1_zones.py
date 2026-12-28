"""T2.B1: CheXmask lung and heart masks -> C07 (nine zones per frontal image).

Usage: python scripts/t2b1_zones.py [--config configs/shared/chexmask_zones_synthetic.yaml]

Reads C01, the C05 split and the CheXmask file. Films of test patients are found by id and counted; nothing of their
masks is kept or decoded, unless ``include_test: true`` and the test lock is open. Before any mask is decoded, the
mask sizes are compared with the image sizes of C01, and the run stops if too many do not fit.
Works in shards: a stopped run continues where it stopped, and refuses to mix shards of different inputs.
Writes C07, a local list of the films without usable zones, and a run record. If the config names images and boxes, it
also draws 25 films and compares the zones with Chest ImaGenome boxes. Prints counts and column names only, never an
id.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator
from t1b1_labels import INVENTED, PROCESSED, Dataset, _code, _file_sha, _inside, _sha, _write_json, open_shards

import cxr.shared.chexmask as cm
import cxr.shared.zone_checks as zc
import cxr.shared.zones as zones
from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.io import guard_test, read_table, split_hash
from cxr.utils import set_seed

log = logging.getLogger("t2b1")
OPEN_PREFIX = "nih:"                               # the only open dataset of this task
DEVRUN = "data/processed/devrun_nih"               # written by scripts/devrun_nih.py, only read by us
INTERIM = "data/interim"                           # git-ignored; figures of real films stay here
TRACKED_RUNS = "runs"                              # git tracks runs/registry.csv in a public repository
LIST = "without_usable_zones.csv"                  # in shard_dir; holds image ids, so it stays on this machine


class SizeCheckError(RuntimeError):
    """Too many mask sizes do not fit the image sizes of C01."""


class Overlay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images_root: str                               # an image file is images_root / the column path of C01
    fig: str
    ids: str
    n_films: int = Field(ge=1, le=zc.GRID**2)


class GoldColumns(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str
    region: str
    x0: str
    y0: str
    x1: str
    y1: str


class Iou(BaseModel):
    model_config = ConfigDict(extra="forbid")
    silver: str | None                             # folder with one file per image
    silver_suffix: str = Field(min_length=1)
    gold: str | None                               # one CSV file
    gold_columns: GoldColumns
    open_gold: bool = False
    box_end_included: bool
    regions: str
    bar: float = Field(ge=0, le=1)
    out: str

    @model_validator(mode="after")
    def _gold(self) -> Iou:
        if self.open_gold and not self.gold:
            raise ValueError("open_gold needs the gold file")
        return self


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    films: int = Field(ge=1)
    shape: tuple[int, int]                         # rows, columns of one film
    workers: list[int] = Field(min_length=1)
    target_films: int = Field(ge=1)
    limit_hours: float = Field(gt=0)
    planned_workers: int = Field(ge=1)


class ZoneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_type: Literal["real", "open", "synthetic"]
    seed: int = Field(0, ge=0)
    paper: str = Field("shared", pattern="^(p1|p2|shared)$")
    experiment: str = "T2.B1"
    dataset: Dataset
    images: str
    split: str
    chexmask: str
    chexmask_sha256: str | None = Field(pattern="^[0-9a-fA-F]{64}$")
    columns: cm.Columns
    id_prefix: str = Field(pattern="^[A-Za-z0-9_-]+:$")
    id_suffix: str = ""
    include_test: bool = False
    runs_dir: str = Field(min_length=1)
    shard_dir: str
    out: str
    shard_size: int = Field(ge=1)
    workers: int = Field(ge=1)
    settings: cm.ZoneSettings
    overlay: Overlay | None = None
    iou: Iou | None = None
    benchmark: Benchmark | None = None             # only for scripts/t2b1_open_checks.py

    @model_validator(mode="after")
    def _run_type(self) -> ZoneConfig:
        if self.run_type == "open" and self.id_prefix != OPEN_PREFIX:
            raise ValueError(f"an open run accepts only the id prefix {OPEN_PREFIX}")
        if (self.run_type == "synthetic") != (self.id_prefix in INVENTED):
            raise ValueError(f"the prefixes {', '.join(INVENTED)} belong to synthetic runs, and only to them")
        if self.run_type != "synthetic" and not self.chexmask_sha256:
            raise ValueError("a real or open run needs chexmask_sha256")
        return self


# ---------------------------------------------------------------------------------------------
# gatekeeping
# ---------------------------------------------------------------------------------------------

def check_paths(cfg: ZoneConfig) -> None:
    """Refuse outputs at forbidden places. Messages name the config key."""
    outputs = {key: getattr(cfg, key) for key in ("out", "shard_dir", "runs_dir")}
    inputs = [cfg.images, cfg.split, cfg.chexmask, *([cfg.overlay.images_root] if cfg.overlay else []),
              *([p for p in (cfg.iou.silver, cfg.iou.gold, cfg.iou.regions) if p] if cfg.iou else [])]
    figure = {f"overlay.{key}": getattr(cfg.overlay, key) for key in ("fig", "ids")} if cfg.overlay else {}
    for key, path in figure.items():
        if cfg.run_type != "synthetic" and not _inside(path, INTERIM):
            raise ValueError(f"{key}: the figure of real films and its list of ids stay in {INTERIM}")
    for key, path in (outputs | figure | ({"iou.out": cfg.iou.out} if cfg.iou else {})).items():
        if cfg.run_type == "synthetic" and _inside(path, PROCESSED):
            raise ValueError(f"{key}: a synthetic run must not write to {PROCESSED}")
        for folder in (DEVRUN, TRACKED_RUNS):
            if _inside(path, folder):
                raise ValueError(f"{key} must not be in {folder}/")
        if any(_inside(p, path) for p in inputs):
            raise ValueError(f"{key} is, or holds, an input file of this run")


def check_inputs(cfg: ZoneConfig) -> None:
    """Stop at once if a folder or file of the last steps is missing, not hours later. No path is printed."""
    needed = {"overlay.images_root": cfg.overlay.images_root} if cfg.overlay else {}
    if cfg.iou:
        needed |= {"iou.regions": cfg.iou.regions, "iou.silver": cfg.iou.silver}
        needed |= {"iou.gold": cfg.iou.gold} if cfg.iou.open_gold else {}
    for key, path in needed.items():
        if path is not None and not Path(path).exists():
            raise FileNotFoundError(f"{key}: not found. Correct the config, or set the part to null to leave it out")


def select_films(cfg: ZoneConfig, split_df) -> tuple[list[cm.Film], int]:
    """The frontal films whose masks may be read, sorted by id, and the number of frontal test films left out."""
    images = read_table("images", cfg.images, split_df=split_df, allow_test=cfg.include_test)
    n_left_out = 0
    if not cfg.include_test:
        test = set(split_df.loc[split_df["split"] == "test", "subject_id"])
        every = pq.read_table(cfg.images, columns=["subject_id", "is_frontal"]).to_pandas()
        n_left_out = int((every["is_frontal"] & every["subject_id"].isin(test)).sum())
    ours = images[["dicom_id", "subject_id", "study_id"]].apply(lambda s: s.str.startswith(cfg.id_prefix)).all(axis=1)
    if not ours.all():
        raise ValueError(f"{int((~ours).sum())} of {len(images)} films in C01 do not have the id prefix "
                         f"{cfg.id_prefix}")
    images = images[images["is_frontal"]].sort_values("dicom_id")
    known = images["subject_id"].isin(set(split_df["subject_id"]))
    return [cm.Film(name, name.removeprefix(cfg.id_prefix) + cfg.id_suffix, int(rows), int(cols), bool(k))
            for name, rows, cols, k in zip(images["dicom_id"], images["rows"], images["cols"], known, strict=True)
            ], n_left_out


def not_in_test(cfg: ZoneConfig, split_df, films: list[cm.Film]) -> list[cm.Film]:
    """The films of patients outside the test split. They are all of them, unless ``include_test`` is true."""
    if not cfg.include_test:
        return films
    keep = set(read_table("images", cfg.images, split_df=split_df)["dicom_id"])
    return [f for f in films if f.dicom_id in keep]


# ---------------------------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------------------------

def code_version() -> str:
    """The code that decides the rows. Which films are used is part of the fingerprint itself."""
    return _sha(_code(zones.__file__), _code(cm.__file__))


def fingerprint(cfg: ZoneConfig, split: str, sha: str, todo: list[tuple[cm.Film, cm.Place]]) -> dict[str, str]:
    """What must not change between two sessions of one run. Workers and places of files may change."""
    rest = cfg.model_dump(exclude={"dataset", "images", "split", "chexmask", "chexmask_sha256", "runs_dir", "shard_dir",
                                   "out", "workers", "overlay", "iou", "benchmark"})
    films = [(f.dicom_id, f.rows, f.cols, p.start, p.length) for f, p in todo]
    return {"split hash": split, "C01": _file_sha(cfg.images), "CheXmask file": sha,
            "config": _sha(json.dumps(rest, sort_keys=True).encode()),
            "dataset": f"{cfg.dataset.name} {cfg.dataset.version}", "films": _sha(json.dumps(films).encode()),
            "code version": code_version()}


@contextmanager
def shard_files(table: Path) -> Iterator[None]:
    """While the files of a shard are read: damage gives a message that says which shard it is and what to do.

    Damage can raise almost any error, so every error counts, except the two that have another cause: another split,
    and no memory left. The first message is left out, because it can quote the content of the file.
    """
    try:
        yield
    except (cm.OtherSplitError, MemoryError):
        raise
    except Exception as e:
        raise RuntimeError(f"shard {int(table.stem.split('_')[1])} cannot be read ({type(e).__name__}). In "
                           f"{table.parent}, delete {table.name} and {table.stem}.json, then start again: only "
                           "shards without files are made anew") from None


def read_shard(table: Path, split: str) -> tuple[set[str], pa.Table]:
    """(ids, rows) of one shard, checked with read_table and against the split hash."""
    with shard_files(table):
        return set(cm.read_zones(table, split)["dicom_id"]), pq.read_table(table)


def _work(jobs: dict[int, cm.Job], workers: int) -> Iterator[tuple[int, dict]]:
    """(shard number, counts) as the shards get done. With one worker no process is started."""
    if workers == 1 or len(jobs) < 2:
        for i, x in jobs.items():
            yield i, cm.make_shard(x)
        return
    # "spawn" starts workers in the same way on Windows and Linux
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(cm.make_shard, x): i for i, x in jobs.items()}
        try:
            for f in as_completed(futures):
                yield futures[f], f.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def run_shards(cfg: ZoneConfig, todo: list[tuple[cm.Film, cm.Place]], layout: cm.Layout, folder: Path,
               split: str) -> tuple[list[Path], dict]:
    """Make all shards that are not complete yet -> (their tables, counts). A shard is complete once its .json exists,
    and its table too if it has rows."""
    started = time.perf_counter()
    parts = [todo[a: a + cfg.shard_size] for a in range(0, len(todo), cfg.shard_size)]
    files = [(folder / f"shard_{i:05d}.parquet", folder / f"shard_{i:05d}.json") for i in range(len(parts))]
    done, jobs = {}, {}
    for i, (table, note) in enumerate(files):
        with shard_files(table):
            info = json.loads(note.read_text()) if note.exists() else None
        if info and (table.exists() or not info["n_with_rows"]):
            done[i] = info
        else:
            note.unlink(missing_ok=True)
            jobs[i] = cm.Job(parts[i], cfg.chexmask, layout, cfg.settings, str(table), split)
    reused = len(done)
    for i, info in _work(jobs, cfg.workers):
        _write_json(files[i][1], info)
        done[i] = info
        log.info("%d of %d shards done: %d films with rows, %d without", len(done), len(parts), info["n_with_rows"],
                 info["n_films"] - info["n_with_rows"])
    seconds = time.perf_counter() - started
    total = {"n_with_rows": 0, "n_usable": 0, "reasons": Counter(), "notes": Counter(), "without": []}
    for info in done.values():
        for k in ("n_with_rows", "n_usable", "without"):
            total[k] += info[k]
        for k in ("reasons", "notes"):
            total[k].update(info[k])
    n_new = sum(done[i]["n_films"] for i in jobs)
    return [t for i, (t, _) in enumerate(files) if done[i]["n_with_rows"]], {
        **total, "notes": dict(total["notes"]), "n_shards": len(parts), "n_shards_reused": reused,
        "seconds": round(seconds, 3), "films_per_second": round(n_new / seconds, 2) if n_new else 0.0}


# ---------------------------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------------------------

def check_sums(m: dict) -> None:
    """Every frontal film has zones that can be used, or exactly one reason."""
    nine = m["n_usable"] + sum(m["reasons"][k] for k in cm.NINE_ROWS)
    if m["n_usable"] + sum(m["reasons"].values()) != m["n_frontal"] or nine != m["n_with_rows"]:
        raise RuntimeError(f"the counts do not add up: {m['n_usable']} usable films and "
                           f"{sum(m['reasons'].values())} reasons for {m['n_frontal']} frontal films, "
                           f"{m['n_with_rows']} films with rows")


def write_list(without: list, n_reasons: int, folder: Path) -> Path:
    """Write one line "image id,reason" for each frontal film without usable zones, sorted by id, without a header.

    The number of lines must equal the sum of the reasons. The file gets its name only when it is complete.
    """
    if len({name for name, _ in without}) != n_reasons or len(without) != n_reasons:
        raise RuntimeError(f"the list of films without usable zones has {len(without)} lines for {n_reasons} reasons")
    path = folder / LIST
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(f"{name},{reason}\n" for name, reason in sorted(map(tuple, without))), encoding="utf-8",
                   newline="\n")
    os.replace(tmp, path)
    return path


def build(tables: list[Path], n_films: int, path: Path, split: str) -> pa.Table:
    """All shards -> one C07 file with one row group per shard, in the order of the ids. Each shard is checked by
    read_shard. write_table is not used here, because it needs the whole table in memory (KVS's answer to Q3). The
    file gets its name only when it is complete. Output: the same rows without the masks, for the checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    seen: set[str] = set()
    without_masks = []
    n_rows = 0
    with shard_files(tables[0]):
        schema = pq.read_schema(tables[0])
    with pq.ParquetWriter(tmp, schema) as writer:
        for t in tables:
            names, part = read_shard(t, split)
            if both := seen & names:
                raise ValueError(f"{len(both)} films are in two shards")
            seen |= names
            writer.write_table(part, row_group_size=len(part))
            n_rows += len(part)
            without_masks.append(part.drop_columns(["mask_rle"]))
    if (len(seen), n_rows) != (n_films, len(zones.ALL_ZONES) * n_films):
        raise RuntimeError(f"{n_rows} rows of {len(seen)} films: expected {len(zones.ALL_ZONES)} rows for each of "
                           f"{n_films} films")
    os.replace(tmp, path)
    return pa.concat_tables(without_masks)


# ---------------------------------------------------------------------------------------------
# figure and IoU table
# ---------------------------------------------------------------------------------------------

def draw(cfg: ZoneConfig, boxes: zc.ZoneBoxes, films: list[cm.Film]) -> dict[str, int]:
    """Draw some films, chosen with the config seed from ``films`` with both lungs and a heart, and write the local
    list that links the numbers in the figure to ids."""
    lungs = (boxes.area[:, :4].any(axis=1), boxes.area[:, 4:8].any(axis=1))
    whole = {boxes.ids[i] for i in np.flatnonzero(lungs[0] & lungs[1] & (boxes.area[:, 8] > 0))}
    size = {f.dicom_id: (f.rows, f.cols) for f in films if f.dicom_id in whole}
    order = zc.pick_films(list(size), cfg.overlay.n_films, cfg.seed)
    if not order:                                  # nothing to draw, so there is no figure and no list
        return {"n_overlay_films": 0, "n_overlay_images_missing": 0, "n_overlay_images_unusable": 0}
    only = [("dicom_id", "in", order)]
    rows = pq.read_table(cfg.out, filters=only).to_pandas()
    paths = pq.read_table(cfg.images, columns=["dicom_id", "path"], filters=only).to_pandas()
    file = {name: Path(cfg.overlay.images_root) / p for name, p in zip(paths["dicom_id"], paths["path"], strict=True)}
    zc.write_ids(order, cfg.overlay.ids)
    return zc.draw_overlay(order, {name: (*size[name], file[name]) for name in order}, rows, cfg.overlay.fig,
                           f"Zones from {cfg.dataset.name}: {len(order)} films, seed {cfg.seed}")


def compare_boxes(cfg: ZoneConfig, boxes: zc.ZoneBoxes, films: list[cm.Film], closed: set[str],
                  silver: dict[str, Path]) -> dict:
    """Write the IoU table: gold rows, then silver rows. Films in ``closed`` (test patients) are left out for silver.
    Gold boxes are read only if ``open_gold`` is true, and read_gold also needs the test lock."""
    iou, regions = cfg.iou, zc.region_names(cfg.iou.regions)
    size = {f.dicom_id: (f.dicom_id.removeprefix(cfg.id_prefix), f.rows, f.cols) for f in films}

    def part(box_set: str, use: list[int], read) -> pd.DataFrame:
        some = zc.ZoneBoxes([boxes.ids[i] for i in use], boxes.area[use], boxes.box[use], boxes.quality[use])
        return zc.iou_table(box_set, some, read([size[k] for k in some.ids]), regions, iou.bar)

    if iou.open_gold:
        gold = part("gold", list(range(len(boxes.ids))), lambda some: zc.read_gold(
            iou.gold, iou.gold_columns.model_dump(), some, list(regions), iou.box_end_included))
    else:
        gold = zc.iou_table("gold", None, None, regions, iou.bar, reason="not computed, decision pending")
    if iou.silver:
        use = [i for i, name in enumerate(boxes.ids) if name not in closed]
        auto = part("silver", use, lambda some: zc.read_silver(silver, some, list(regions), iou.box_end_included))
    else:
        auto = zc.iou_table("silver", None, None, regions, iou.bar, reason="no silver boxes in the config")
    table = pd.concat([gold.astype(object), auto.astype(object)], ignore_index=True)
    path = Path(iou.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)
    out: dict = {"n_zones_below_bar": int((table["below_bar"] == True).sum()), "iou_bar": iou.bar}  # noqa: E712
    for name, rows in (("gold", gold), ("silver", auto)):
        rows = rows[rows["row_type"] == "zone"]
        out[f"median IoU, {name}"] = {r.zone: r.reason or f"{r.median_iou:.3g} ({r.n_images} images"
                                      + (", below the bar)" if r.below_bar else ")") for r in rows.itertuples()}
    return out | {"note": "silver boxes are automatic, so their IoU compares two automatic methods"}


def show(name: str, value) -> None:
    """One line "name: value"; the entries of a dict follow, indented. Counts only."""
    if isinstance(value, dict):
        print(f"{name}:")
        for k, v in value.items():
            print(f"  {k}: {v}")
    else:
        print(f"{name}: {value}")


def report(m: dict, bar: float) -> None:
    share, has = m["share_usable"], m["share_has_zones"]
    show("n_usable", m["n_usable"])
    show("share_usable", f"{round(share, 4)} (bar {bar}: {'reached' if share >= bar else 'not reached'})")
    show("n_has_zones", m["n_has_zones"])
    show("share_has_zones", round(has, 4))
    show("reasons, no rows", {k: m["reasons"][k] for k in cm.REASONS if k not in cm.NINE_ROWS})
    show("reasons, nine rows", {k: m["reasons"][k] for k in cm.NINE_ROWS})
    show("counted only", m["notes"])
    for k in ("n_shards", "n_shards_reused", "workers", "seconds", "films_per_second"):
        show(k, m[k])
    for k in ("overlay", "iou"):
        for name, value in (m[k] if isinstance(m[k], dict) else {k: "skipped, not in the config"}).items():
            show(name, value)


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, ZoneConfig)
    check_paths(cfg)
    if cfg.include_test:
        guard_test("T2.B1, zones of test films")
    if cfg.iou and cfg.iou.open_gold:
        guard_test("T2.B1, gold boxes")
    check_inputs(cfg)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    films, n_left_out = select_films(cfg, split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h, runs_dir=cfg.runs_dir)
    m: dict = {"run_type": cfg.run_type, "dataset": cfg.dataset.model_dump(), "columns": cfg.columns.model_dump(),
               "workers": cfg.workers, "n_test_left_out": n_left_out, "n_frontal": len(films)}
    try:
        for k in ("run_type", "n_test_left_out", "n_frontal"):
            show(k, m[k])
        sha = _file_sha(cfg.chexmask)
        if cfg.chexmask_sha256 and cfg.chexmask_sha256.lower() != sha:
            raise ValueError("the CheXmask file is not the one whose SHA-256 is in the config")
        m["chexmask_sha256"] = "as expected" if cfg.chexmask_sha256 else "not checked"
        show("chexmask_sha256", m["chexmask_sha256"])
        index = cm.index_rows(cfg.chexmask, cfg.columns, {f.csv_id for f in films if f.in_split})
        m["n_rows_in_file"] = index.n_rows
        m["n_duplicates_same"] = sum(len(p) > 1 and len({x.digest for x in p}) == 1 for p in index.places.values())
        sizes, result = cm.size_check(films, index, cfg.settings)
        m["size_check"] = {"result": result, **sizes}
        for k in ("n_rows_in_file", "n_duplicates_same"):
            show(k, m[k])
        show("size_check", result)
        show("sizes", sizes)
        if result == "stop":
            n = sizes["n_sizes_checked"]
            raise SizeCheckError(f"{n - sizes['n_fit']} of {n} mask sizes do not fit C01, more than max_misfit "
                                 f"{cfg.settings.max_misfit}")
        early = cm.table_reasons(films, index, cfg.settings)
        todo = [(f, index.places[f.csv_id][0]) for f in films if f.dicom_id not in early]
        m["fingerprint"] = fingerprint(cfg, h, sha, todo)
        allowed = not_in_test(cfg, split_df, films)
        silver = zc.silver_files(cfg.iou.silver, cfg.iou.silver_suffix, {
            f.dicom_id.removeprefix(cfg.id_prefix) for f in allowed}) if cfg.iou and cfg.iou.silver else {}
        folder = Path(cfg.shard_dir)
        open_shards(folder, m["fingerprint"])
        tables, done = run_shards(cfg, todo, index.layout, folder, h)
        reasons, without = done.pop("reasons") + Counter(early.values()), [*done.pop("without"), *early.items()]
        m |= done | {"reasons": {k: reasons[k] for k in cm.REASONS}}
        check_sums(m)
        listed = write_list(without, sum(m["reasons"].values()), folder)
        m["without_usable_zones"] = f"{listed} ({len(without)} lines)"
        show("without_usable_zones", m["without_usable_zones"])
        if not tables:
            raise RuntimeError(f"no film has zones: {m['reasons']}")
        boxes = zc.zone_boxes(build(tables, m["n_with_rows"], Path(cfg.out), h))
        m["n_has_zones"] = m["n_usable"] + m["reasons"]["rca_missing_or_invalid"] + m["reasons"]["low_quality"]
        m["share_usable"], m["share_has_zones"] = (m[k] / m["n_frontal"] for k in ("n_usable", "n_has_zones"))
        m["zones"] = cfg.out
        closed = {f.dicom_id for f in films} - {f.dicom_id for f in allowed}
        m["overlay"] = draw(cfg, boxes, allowed) if cfg.overlay else "skipped"
        m["iou"] = compare_boxes(cfg, boxes, films, closed, silver) if cfg.iou else "skipped"
        end_run(run, m)
    except BaseException as e:                     # also a stop by hand; the message is not repeated in the record
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    report(m, cfg.settings.coverage_bar)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/chexmask_zones_synthetic.yaml")
    main(ap.parse_args().config)
