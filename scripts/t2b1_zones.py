"""T2.B1: CheXmask lung and heart masks -> C07 (nine zones per frontal image).

Usage: python scripts/t2b1_zones.py [--config configs/shared/chexmask_zones_synthetic.yaml]

Reads C01, the C05 split and the CheXmask file. Films of test patients are found by id and counted; nothing of their
masks is kept or decoded, unless ``include_test: true`` and the test lock is open. Before any mask is decoded, the
mask sizes are compared with the image sizes of C01, and the run stops if too many do not fit.
Works in shards: a stopped run continues where it stopped, and refuses to mix shards of different inputs.
Writes C07 and a run record. Prints counts and column names only, never an id.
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
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator
from t1b1_labels import INVENTED, PROCESSED, Dataset, _code, _file_sha, _inside, _sha, _write_json, open_shards

import cxr.shared.chexmask as cm
import cxr.shared.zones as zones
from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.io import guard_test, read_table, split_hash
from cxr.utils import set_seed

log = logging.getLogger("t2b1")
OPEN_PREFIX = "nih:"                               # the only open dataset of this task
DEVRUN = "data/processed/devrun_nih"               # written by scripts/devrun_nih.py, only read by us
TRACKED_RUNS = "runs"                              # git tracks runs/registry.csv in a public repository


class SizeCheckError(RuntimeError):
    """Too many mask sizes do not fit the image sizes of C01."""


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
    for key in ("out", "shard_dir", "runs_dir"):
        path = getattr(cfg, key)
        if cfg.run_type == "synthetic" and _inside(path, PROCESSED):
            raise ValueError(f"{key}: a synthetic run must not write to {PROCESSED}")
        for folder in (DEVRUN, TRACKED_RUNS):
            if _inside(path, folder):
                raise ValueError(f"{key} must not be in {folder}/")
        if any(_inside(p, path) for p in (cfg.images, cfg.split, cfg.chexmask)):
            raise ValueError(f"{key} is, or holds, an input file of this run")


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


# ---------------------------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------------------------

def code_version() -> str:
    """The code that decides the rows. Which films are used is part of the fingerprint itself."""
    return _sha(_code(zones.__file__), _code(cm.__file__))


def fingerprint(cfg: ZoneConfig, split: str, sha: str, todo: list[tuple[cm.Film, cm.Place]]) -> dict[str, str]:
    """What must not change between two sessions of one run. Workers and places of files may change."""
    rest = cfg.model_dump(exclude={"dataset", "images", "split", "chexmask", "chexmask_sha256", "runs_dir", "shard_dir",
                                   "out", "workers"})
    films = [(f.dicom_id, f.rows, f.cols, p.start, p.length) for f, p in todo]
    return {"split hash": split, "C01": _file_sha(cfg.images), "CheXmask file": sha,
            "config": _sha(json.dumps(rest, sort_keys=True).encode()),
            "dataset": f"{cfg.dataset.name} {cfg.dataset.version}", "films": _sha(json.dumps(films).encode()),
            "code version": code_version()}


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
    total = {"n_with_rows": 0, "n_usable": 0, "reasons": Counter(), "notes": Counter()}
    for info in done.values():
        for k in ("n_with_rows", "n_usable"):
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


def build(tables: list[Path], n_films: int, path: Path, split: str) -> None:
    """All shards -> one C07 file with one row group per shard, in the order of the ids. Each shard is checked with
    read_table and against the split hash. write_table is not used here, because it needs the whole table in memory
    (KVS's answer to Q3). The file gets its name only when it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    seen: set[str] = set()
    n_rows = 0
    with pq.ParquetWriter(tmp, pq.read_schema(tables[0])) as writer:
        for t in tables:
            names = set(cm.read_zones(t, split)["dicom_id"])
            if both := seen & names:
                raise ValueError(f"{len(both)} films are in two shards")
            seen |= names
            part = pq.read_table(t)
            writer.write_table(part, row_group_size=len(part))
            n_rows += len(part)
    if (len(seen), n_rows) != (n_films, len(zones.ALL_ZONES) * n_films):
        raise RuntimeError(f"{n_rows} rows of {len(seen)} films: expected {len(zones.ALL_ZONES)} rows for each of "
                           f"{n_films} films")
    os.replace(tmp, path)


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


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, ZoneConfig)
    check_paths(cfg)
    if cfg.include_test:
        guard_test("T2.B1, zones of test films")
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
        folder = Path(cfg.shard_dir)
        open_shards(folder, m["fingerprint"])
        tables, done = run_shards(cfg, todo, index.layout, folder, h)
        reasons = done.pop("reasons") + Counter(early.values())
        m |= done | {"reasons": {k: reasons[k] for k in cm.REASONS}}
        check_sums(m)
        if not tables:
            raise RuntimeError(f"no film has zones: {m['reasons']}")
        build(tables, m["n_with_rows"], Path(cfg.out), h)
        m["n_has_zones"] = m["n_usable"] + m["reasons"]["rca_missing_or_invalid"] + m["reasons"]["low_quality"]
        m["share_usable"], m["share_has_zones"] = (m[k] / m["n_frontal"] for k in ("n_usable", "n_has_zones"))
        m["zones"] = cfg.out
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
