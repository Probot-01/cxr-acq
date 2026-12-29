"""T2.B2: chest films and their C07 zones -> C08, one frozen RAD-DINO feature of 1536 numbers for each zone.

Usage: python scripts/t2b2_features.py --config configs/devrun/nih_features.yaml

Reads C01, the C05 split and C07. Worker processes read the images and turn the masks into weights; this process runs
the encoder and pools the zones. Works in shards, sorted by image id. The run stops if a test film is in C07, if too
many images cannot be used, or if anything differs that would change a feature.
Prints counts and column names only, never an id.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import logging
import os
import platform
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator
from t1b1_labels import INVENTED, PROCESSED, _inside
from t2b1_zones import DEVRUN, INTERIM, OPEN_PREFIX, TRACKED_RUNS, show

import cxr.shared.feature_files as ff
from cxr.config import load_config
from cxr.runs import end_run, git_commit, start_run
from cxr.shared.features import (
    IMAGE_REASONS,
    EncoderSpec,
    FilmJob,
    Ready,
    blank_image,
    check_files,
    embed_batch,
    fix_calculation,
    load_encoder,
    load_processor,
    prepare,
    to_float16,
    to_pixels,
    zone_pool,
)
from cxr.shared.io import guard_test, read_table, split_hash
from cxr.shared.zones import ALL_ZONES
from cxr.utils import set_seed

log = logging.getLogger("t2b2")
OUTPUTS = ("index", "side", "shard_dir", "runs_dir")


class ImageLimitError(RuntimeError):
    """More images cannot be used than ``max_image_problems`` allows."""


class Speed(BaseModel):
    """Only for scripts/t2b2_checks.py speed."""

    model_config = ConfigDict(extra="forbid")
    films: int = Field(ge=1)
    shape: tuple[int, int]                                 # rows, columns of one film
    file_mb: tuple[float, float]                           # planned mean size of a file, from and to
    target_films: int = Field(ge=1)
    limit_hours: float = Field(gt=0)


class Cut(BaseModel):
    """Only for scripts/t2b2_checks.py cut: a small run with films of another shape."""

    model_config = ConfigDict(extra="forbid")
    films: int = Field(ge=2)                               # half of them tall, half wide
    shape: tuple[int, int]                                 # long and short side of the shape, pixels
    folder: str                                            # its own inputs and its own C08


class Weights(BaseModel):
    """Only for scripts/t2b2_checks.py figure."""

    model_config = ConfigDict(extra="forbid")
    films: int = Field(ge=1)                               # from this run, and as many from the run with cut films
    path: str


class FeatureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_type: Literal["real", "open", "synthetic"]
    seed: int = Field(0, ge=0)
    paper: str = Field("shared", pattern="^(p1|p2|shared)$")
    experiment: str = "T2.B2"
    id_prefix: str = Field(pattern="^[A-Za-z0-9_-]+:$")
    images: str
    split: str
    zones: str
    images_root: str                                       # an image file is images_root / the column path of C01
    include_test: bool = False
    encoder: EncoderSpec
    index: str
    shard_dir: str
    side: str
    runs_dir: str = Field(min_length=1)
    shard_size: int = Field(ge=1)                          # films
    workers: int = Field(ge=1)
    batches_waiting: int = Field(ge=1)
    max_image_problems: float = Field(ge=0, le=1)
    visible_levels: list[float] = Field(min_length=1)
    repeat_max_difference: float = Field(gt=0)             # only for scripts/t2b2_checks.py
    speed: Speed | None = None
    cut: Cut | None = None
    figure: Weights | None = None

    @model_validator(mode="after")
    def _run_type(self) -> FeatureConfig:
        if self.run_type == "open" and self.id_prefix != OPEN_PREFIX:
            raise ValueError(f"an open run accepts only the id prefix {OPEN_PREFIX}")
        if (self.run_type == "synthetic") != (self.id_prefix in INVENTED):
            raise ValueError(f"the prefixes {', '.join(INVENTED)} belong to synthetic runs, and only to them")
        return self


# ---------------------------------------------------------------------------------------------
# gatekeeping
# ---------------------------------------------------------------------------------------------

def check_paths(cfg: FeatureConfig) -> None:
    """Refuse outputs at forbidden places. Messages name the config key."""
    inputs = [cfg.images, cfg.split, cfg.zones, cfg.images_root, cfg.encoder.folder]
    outputs = {key: getattr(cfg, key) for key in OUTPUTS}
    outputs |= {"cut.folder": cfg.cut.folder} if cfg.cut else {}
    outputs |= {"figure.path": cfg.figure.path} if cfg.figure else {}
    for key, path in outputs.items():
        if cfg.run_type == "synthetic" and _inside(path, PROCESSED):
            raise ValueError(f"{key}: a synthetic run must not write to {PROCESSED}")
        ignored = [INTERIM, PROCESSED] if key in OUTPUTS[:3] else [INTERIM]          # git ignores these folders
        if cfg.run_type != "synthetic" and not any(_inside(path, folder) for folder in ignored):
            raise ValueError(f"{key} must be in {' or '.join(ignored)}, because it holds data of real films")
        for folder in (DEVRUN, TRACKED_RUNS):
            if _inside(path, folder):
                raise ValueError(f"{key} must not be in {folder}/")
        if any(_inside(p, path) for p in inputs):
            raise ValueError(f"{key} is, or holds, an input file of this run")
    if Path(cfg.index).resolve() == Path(cfg.side).resolve():
        raise ValueError("index and side must be two files")


def check_start(cfg: FeatureConfig, load: Callable, processor: Callable) -> None:
    """Only a synthetic run may use the stand-in, and a real run needs a clean commit: at G-P4 the environment may have
    to be built again from the uv.lock of that commit."""
    if cfg.run_type != "synthetic" and (load is not load_encoder or processor is not load_processor):
        raise ValueError("a stand-in for the encoder or its processor is accepted only in a synthetic run")
    if cfg.run_type == "real" and ((commit := git_commit()) == "nogit" or commit.endswith("-dirty")):
        raise RuntimeError("a real run starts only from a clean git commit: git gives "
                           + ("no commit" if commit == "nogit" else "a commit with changed files"))


def check_packages(cfg: FeatureConfig) -> None:
    """A real or open run needs the extra "encoder". Called before a worker starts or fixed.json is written."""
    missing = [name for name in ff.PACKAGES if ff.package_version(name) == "not installed"]
    if cfg.run_type != "synthetic" and missing:
        raise RuntimeError(f"not installed: {', '.join(missing)}. Install the extra encoder, only from uv.lock")


def select_films(cfg: FeatureConfig, split_df: pd.DataFrame) -> tuple[dict[str, ff.Film], set[str], int]:
    """The frontal films of C01 whose patient is in the split (id -> film), the ids of all test films, and the number of
    all frontal films outside the test split.

    Without ``include_test`` the films of test patients are left out, and only their ids are read.
    """
    images = read_table("images", cfg.images, split_df=split_df, allow_test=cfg.include_test)
    ours = images[["dicom_id", "subject_id", "study_id"]].apply(lambda s: s.str.startswith(cfg.id_prefix)).all(axis=1)
    if not ours.all():
        raise ValueError(f"{int((~ours).sum())} of {len(images)} films in C01 do not have the id prefix "
                         f"{cfg.id_prefix}")
    ids = pq.read_table(cfg.images, columns=["dicom_id", "subject_id"]).to_pandas()
    test = set(ids.loc[ids["subject_id"].isin(split_df.loc[split_df["split"] == "test", "subject_id"]), "dicom_id"])
    n_frontal = int((images["is_frontal"] & ~images["dicom_id"].isin(test)).sum())
    images = images[images["is_frontal"] & images["subject_id"].isin(split_df["subject_id"])]
    root = Path(cfg.images_root)
    return {name: ff.Film(name, root / path, int(rows), int(cols)) for name, path, rows, cols in zip(
        images["dicom_id"], images["path"], images["rows"], images["cols"], strict=True)}, test, n_frontal


def check_limit(n_bad: int, n_films: int, limit: float, what: str) -> None:
    if n_bad > limit * n_films:
        raise ImageLimitError(f"{what}: {n_bad} of {n_films} films, more than max_image_problems {limit}. Is "
                              "images_root the right folder?")


def check_images(films: list[ff.Film], limit: float) -> int:
    """Look for the image file of every film, before the model is loaded -> number of missing files."""
    n = sum(not film.path.is_file() for film in films)
    check_limit(n, len(films), limit, "image files are missing")
    return n


# ---------------------------------------------------------------------------------------------
# one shard
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Shard:
    stem: str                                              # "shard_00000", or "test_00000" for test films
    group: Literal["non-test", "test"]
    films: list[ff.Film]


@dataclass
class Tools:
    """What a shard needs besides its films."""

    spec: EncoderSpec
    model: Callable
    blank: np.ndarray                                      # the blank image, prepared like a film
    submit: Callable[[FilmJob], Future]                    # hands one film to a worker, which runs read_film
    ahead: int                                             # how many films may wait
    seconds: Counter = field(default_factory=Counter)      # of this process, by what it did


@functools.cache
def _worker_tools(processor: Callable, spec: str) -> tuple[EncoderSpec, Callable]:
    """Settings and processor, loaded once in each worker process."""
    checked = EncoderSpec.model_validate_json(spec)
    return checked, processor(checked)


def read_film(job: FilmJob, spec: str, processor: Callable) -> tuple[Ready, float]:
    """One film, in a worker process, and the seconds it took. ``spec`` is the JSON text of the settings."""
    tools, start = _worker_tools(processor, spec), time.perf_counter()
    return prepare(job, *tools), time.perf_counter() - start


@dataclass
class ShardValues:
    values: np.ndarray                                     # (rows, 2 x dim)
    rows: pd.DataFrame                                     # nine for each film: see shard_values
    inputs_sha256: str
    films_by_reason: dict[str, int]


def shard_values(films: list[ff.Film], table: ff.ZoneTable, tools: Tools, half: bool = True) -> ShardValues:
    """The features of some films, in batches that begin with the first film.

    Inputs: films (in the order of their ids); table (C07); tools; half (float16 as in C08, or float32 for the repeat
    check).
    Output: ``rows`` has the columns dicom_id, zone, row (place in ``values``, or missing), visible_share (0 to 1, or
    missing for an empty zone) and reason (missing for a zone with a feature).
    """
    import torch

    spec, by_id = tools.spec, {f.dicom_id: f for f in films}
    inputs = ff.InputHash()

    def jobs() -> Iterator[FilmJob]:
        for name, zones in ff.film_zones(table, list(by_id)):
            film = by_id[name]
            inputs.add(film, zones)
            yield FilmJob(film.path, film.rows, film.cols, zones)
    values = np.empty((len(ALL_ZONES) * len(films), 2 * spec.dim), np.float16 if half else np.float32)
    lines, reasons, n = [], Counter(), 0
    ready = ff.in_order(jobs(), tools.submit, tools.ahead)
    order = list(by_id)
    for a in range(0, len(order), spec.batch_size):
        names, start = order[a:a + spec.batch_size], time.perf_counter()
        batch, seconds = zip(*itertools.islice(ready, len(names)), strict=True)
        middle = time.perf_counter()
        cls, patches = embed_batch(tools.model, [film.pixels for film in batch], tools.blank, spec)
        used = [film.weights.any(axis=1) & (film.pixels is not None) for film in batch]
        real = [i for i, film in enumerate(batch) if film.pixels is not None]
        found = [zone_pool(patches[k], cls[k], batch[i].weights[used[i]]) for k, i in enumerate(real) if used[i].any()]
        if found:
            block = torch.cat(found).cpu().numpy()
            values[n:n + len(block)] = to_float16(block) if half else block
        for name, film, has in zip(names, batch, used, strict=True):
            reasons[film.reason] += 1
            for zone, share, one in zip(ALL_ZONES, film.visible, has, strict=True):
                own = None if one else "empty" if np.isnan(share) else "outside_crop"
                lines.append((name, zone, n if one else None, None if np.isnan(share) else round(float(share), 9),
                              film.reason or own))
                n += one
        tools.seconds["waiting for films"] += middle - start
        tools.seconds["model"] += time.perf_counter() - middle
        tools.seconds["reading and masks, all workers"] += sum(seconds)
    rows = pd.DataFrame(lines, columns=["dicom_id", "zone", "row", "visible_share", "reason"]).astype(
        {"row": "Int64", "visible_share": "float64", "reason": "string"})
    return ShardValues(values[:n], rows, inputs.hexdigest(), {k: reasons[k] for k in IMAGE_REASONS})


@dataclass(frozen=True)
class Before:
    """What the folder holds of a shard when the run starts."""

    state: Literal["new", "done", "again", "late"]         # again: a file is gone or damaged; late: an image came later
    note: ff.ShardNote | None = None
    rows: pd.DataFrame | None = None                       # its table, if it is not damaged
    whole: bool = False                                    # the .npy file fits the note


def look_at(shard: Shard, folder: Path, late: bool = True) -> Before:
    """The state of one shard. A shard counts as done when its note exists and both files fit it. ``late``: look for
    images that came later."""
    note = ff.read_note(folder / f"{shard.stem}.json")
    if note is None:
        return Before("new")
    npy, side = folder / note.name, folder / f"{shard.stem}.parquet"
    whole = npy.is_file() and ff.file_sha(npy) == note.sha256
    rows = pd.read_parquet(side) if side.is_file() and ff.file_sha(side) == note.table_sha256 else None
    if late and ff.late_images(note, rows, shard.films):
        return Before("late", note, rows, whole)
    return Before("done" if whole and rows is not None else "again", note, rows, whole)


def changed_rows(old: Before, values: np.ndarray, rows: pd.DataFrame, npy: Path) -> int | None:
    """How many features of the other films in a shard changed when it was made again for a late image. A feature that
    is gone counts too. None if the old shard cannot be read."""
    if old.rows is None or not old.whole:
        return None
    key = ["dicom_id", "zone"]
    was, now = (some.loc[some["row"].notna(), [*key, "row"]].astype({"row": "int64"}) for some in (old.rows, rows))
    both = was.merge(now, on=key, suffixes=("_was", "_now"))
    before = np.load(npy)
    differ = (before[both["row_was"].to_numpy()] != values[both["row_now"].to_numpy()]).any(axis=1)
    return int(differ.sum()) + len(was) - len(both)


def make_shard(shard: Shard, table: ff.ZoneTable, zones_sha: str, tools: Tools, folder: Path,
               old: Before) -> tuple[ff.ShardNote, int | None]:
    """Make one shard and write its three files. The note comes last: a shard without a note does not count.

    A shard that was known already must come out the same, or the run stops and the files keep their names. After a late
    image it may differ. Then the second output is the number of rows of other films that changed (None: not compared).
    """
    start = time.perf_counter()
    made = shard_values(shard.films, table, tools)
    npy, side = folder / f"{shard.stem}.npy", folder / f"{shard.stem}.parquet"
    with open(folder / f"{npy.name}.tmp", "wb") as file:
        np.save(file, made.values)
    pq.write_table(pa.Table.from_pandas(made.rows, preserve_index=False), folder / f"{side.name}.tmp")
    note = ff.ShardNote(
        name=npy.name, group=shard.group, n_films=len(shard.films), n_rows=len(made.values),
        sha256=ff.file_sha(folder / f"{npy.name}.tmp"), index_sha256=ff.index_hash(made.rows),
        table_sha256=ff.file_sha(folder / f"{side.name}.tmp"), inputs_sha256=made.inputs_sha256,
        zones_sha256=zones_sha, gpu=gpu_name(tools.spec), cpu=cpu_name(), films_by_reason=made.films_by_reason,
        seconds=round(time.perf_counter() - start, 3))
    if old.state == "again" and (note.sha256, note.index_sha256) != (old.note.sha256, old.note.index_sha256):
        for path in (npy, side):
            (folder / f"{path.name}.tmp").unlink()
        raise RuntimeError(f"{npy.name} was made again, but it is not the same as before: its SHA-256 differs from the "
                           "one in its note. Something changed that the fixed fields do not show")
    n_changed = changed_rows(old, made.values, made.rows, npy) if old.state == "late" else 0
    if old.state == "late":                                # from here on the old note is wrong
        (folder / f"{shard.stem}.json").unlink()
    for path in (npy, side):
        os.replace(folder / f"{path.name}.tmp", path)
    ff.write_json(folder / f"{shard.stem}.json", asdict(note))
    return note, n_changed


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------

def gpu_name(spec: EncoderSpec) -> str:
    if spec.device == "cpu":
        return "none"
    import torch

    return torch.cuda.get_device_name(0)


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    names = [x.split(":", 1)[1].strip() for x in info.read_text().splitlines()
             if x.startswith("model name")] if info.exists() else []
    return names[0] if names else platform.processor() or platform.machine()


def plan_shards(films: list[ff.Film], size: int, stem: str, group: Literal["non-test", "test"]) -> list[Shard]:
    return [Shard(f"{stem}_{i:05d}", group, films[a:a + size]) for i, a in enumerate(range(0, len(films), size))]


def check_known_shards(shards: list[Shard], table: ff.ZoneTable, folder: Path) -> dict[str, Before]:
    """What the folder holds of every shard. Raises ValueError if a finished shard was made from other films, sizes or
    zones than C01 and C07 hold now, or does not belong to this run. It is never made again without a word.

    If test films are added, the shards of the other films must all be there, whole and with the same inputs. They are
    never made again then, and their images are not looked at."""
    more = {p.stem for p in folder.glob("*_[0-9][0-9][0-9][0-9][0-9].json")} - {s.stem for s in shards}
    closed = [s for s in shards if s.group == "non-test"] if any(s.group == "test" for s in shards) else []
    if not closed and any(stem.startswith("test_") for stem in more):
        raise ValueError("shard_dir holds test shards, so include_test must be true")
    n_other = len(more)
    for shard in shards:
        if note := ff.read_note(folder / f"{shard.stem}.json"):
            zones = ff.film_zones(table, [film.dicom_id for film in shard.films])
            n_other += note.inputs_sha256 != ff.input_hash(
                (film, some) for film, (_, some) in zip(shard.films, zones, strict=True))
    if n_other:
        raise ValueError(f"{n_other} finished shards in shard_dir do not fit the films, sizes and zones of today's C01 "
                         "and C07. Go back to the old files, or use another shard_dir")
    known = {shard.stem: look_at(shard, folder, late=shard not in closed) for shard in shards}
    if n := sum(known[shard.stem].state != "done" for shard in closed):
        raise ValueError(f"{n} shards of films outside the test split are missing or damaged. They are not made again "
                         "while test films are added")
    return known


@contextmanager
def open_tools(cfg: FeatureConfig, load: Callable, processor: Callable) -> Iterator[Tools]:
    """Start the workers and load the encoder. Everything ends with the block."""
    spec, start = cfg.encoder, time.perf_counter()
    text = spec.model_dump_json()
    with ff.worker_pool(cfg.workers) as pool:
        tools = Tools(spec, load(spec), to_pixels(blank_image(spec.input_size), spec, processor(spec)),
                      lambda job: pool.submit(read_film, job, text, processor), cfg.batches_waiting * spec.batch_size)
        tools.seconds["loading the model"] = time.perf_counter() - start
        yield tools


def make_all(cfg: FeatureConfig, shards: list[Shard], known: dict[str, Before], table: ff.ZoneTable, load: Callable,
             processor: Callable, m: dict) -> dict[str, ff.ShardNote]:
    """Make all shards that are not done -> stem and note of every shard. Before the model is loaded, and after every
    shard, the image problems so far are compared with the limit, as a share of all films of this run. When test films
    are added, these are the test films only."""
    folder = Path(cfg.shard_dir)
    todo = [s for s in shards if known[s.stem].state != "done"]
    notes = {stem: old.note for stem, old in known.items() if old.state == "done"}
    group, changed = "test" if cfg.include_test else "non-test", []
    n_films = sum(len(s.films) for s in shards if s.group == group)

    def check() -> None:
        n_bad = count_reasons(note for note in notes.values() if note.group == group).total()
        check_limit(n_bad, n_films, cfg.max_image_problems, "images cannot be used")
    check()
    if not todo:
        return notes
    zones_sha = ff.file_sha(cfg.zones)
    if any(s.group == "non-test" or known[s.stem].state != "new" for s in todo):
        (folder / "header.json").unlink(missing_ok=True)   # nobody may read C08 while its shards change
    with open_tools(cfg, load, processor) as tools:
        for shard in todo:
            old = known[shard.stem]
            notes[shard.stem], n_changed = make_shard(shard, table, zones_sha, tools, folder, old)
            if old.state == "late":
                changed.append(n_changed)
            log.info("%d of %d shards done: %d zones with a feature", len(notes), len(shards),
                     notes[shard.stem].n_rows)
            check()
        m["seconds"] |= tools.seconds
    m["n_rows_changed_in_late_shards"] = "not compared" if None in changed else sum(changed)
    return {s.stem: notes[s.stem] for s in shards}


def count_reasons(notes: Iterable[ff.ShardNote]) -> Counter:
    """Films by the reason of their image."""
    out = Counter()
    for note in notes:
        out.update(note.films_by_reason)
    return out


def count_zones(rows: pd.DataFrame, notes: Iterable[ff.ShardNote], n_films: int) -> dict:
    """The numbers of R11. Every zone of every film has a feature or exactly one reason, or the run stops."""
    notes, found = list(notes), rows["row"].notna()
    films, zones = count_reasons(notes), Counter(rows["reason"].dropna())
    reasons = {k: zones[k] for k in (*IMAGE_REASONS, "empty", "outside_crop")}
    if not (len(rows) == len(ALL_ZONES) * n_films == found.sum() + sum(reasons.values())
            and (found == rows["reason"].isna()).all() and found.sum() == sum(n.n_rows for n in notes)
            and all(reasons[k] == len(ALL_ZONES) * films[k] for k in IMAGE_REASONS)):
        raise RuntimeError(f"the counts do not add up: {n_films} films, {len(rows)} zones, {int(found.sum())} with a "
                           f"feature, reasons {reasons}")
    return {"n_films_with_feature": int(rows.loc[found, "dicom_id"].nunique()),
            "n_zones_with_feature": int(found.sum()),
            "films_by_reason": {k: films[k] for k in IMAGE_REASONS}, "zones_by_reason": reasons}


def report(m: dict) -> None:
    if m["n_shards_made_again"]:
        show("shards made again", f"{m['n_shards_made_again']}, with the same SHA-256 as before")
    if m["n_shards_late"]:
        show("n_rows_changed_in_late_shards", f"{m['n_rows_changed_in_late_shards']} (of other films, expected 0)")
    show("films with at least one feature", f"{m['n_films_with_feature']} of {m['n_films']}")
    show("zones with a feature", f"{m['n_zones_with_feature']} of {m['n_zones']}")
    for k in ("n_films_with_feature", "n_zones_with_feature", "n_frontal_without_rows", "films_by_reason",
              "zones_by_reason", "zones_below_share", "seconds", "films_per_second", "feature_cache_hash",
              "feature_cache_hash_non_test"):
        show(k, m[k])


def main(config: str, load: Callable = load_encoder, processor: Callable = load_processor) -> dict:
    """One run. ``load`` and ``processor`` are for the tests and the synthetic run: the command line never sets them."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = time.perf_counter()
    cfg = load_config(config, FeatureConfig)
    check_paths(cfg)
    check_start(cfg, load, processor)
    if cfg.include_test:
        guard_test("T2.B2, features of test films")
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    films, test, n_frontal = select_films(cfg, split_df)
    folder = Path(cfg.shard_dir)
    run = start_run(cfg.model_dump(mode="json"), cfg.paper, cfg.experiment, cfg.seed, split_hash=h,
                    runs_dir=cfg.runs_dir)
    m: dict = {"run_type": cfg.run_type, "include_test": cfg.include_test, "workers": cfg.workers, "split_hash": h,
               "seconds": {}}
    try:
        table = ff.check_zone_table(cfg.zones, h, films.keys(), () if cfg.include_test else test)
        used = [films[name] for name in table.ids]
        m |= {"n_films": len(used), "n_zones": table.n_rows,
              "n_frontal_without_rows": n_frontal - sum(name not in test for name in table.ids)}
        other, tests = ([f for f in used if (f.dicom_id in test) == x] for x in (False, True))
        if cfg.include_test and not tests:
            raise ValueError("include_test is true, but the C07 file holds no test films: make C07 again first")
        m["n_image_files_missing"] = check_images(tests if cfg.include_test else other, cfg.max_image_problems)
        for k in ("run_type", "include_test", "workers", "n_films", "n_zones", "n_image_files_missing"):
            show(k, m[k])
        check_files(cfg.encoder)                           # all three files, before any worker starts
        check_packages(cfg)
        fixed = ff.fixed_fields(cfg.encoder, fix_calculation(), h, cfg.shard_size)
        ff.check_fixed(folder, fixed)
        shards = [*plan_shards(other, cfg.shard_size, "shard", "non-test"),
                  *plan_shards(tests, cfg.shard_size, "test", "test")]
        known = check_known_shards(shards, table, folder)
        if cfg.include_test:
            ff.check_non_test(folder, fixed, [old.note for old in known.values()
                                              if old.note and old.note.group == "non-test"])
        states = Counter(old.state for old in known.values())
        m |= {"n_shards": len(shards), "n_shards_done_before": states["done"], "n_shards_made_again": states["again"],
              "n_shards_late": states["late"], "n_rows_changed_in_late_shards": 0}
        m["hash_changes"] = states["late"] > 0 and (folder / "header.json").exists()
        for k in ("n_shards", "n_shards_done_before", "n_shards_made_again", "n_shards_late"):
            show(k, m[k])
        if m["hash_changes"]:
            print("C08 was complete. Images came later, so the feature-cache hash changes")
        m["seconds"]["checks before the model"] = time.perf_counter() - started
        notes = make_all(cfg, shards, known, table, load, processor, m)
        rows = ff.join_tables(folder, notes.values())
        m |= count_zones(rows, notes.values(), len(used))
        m["zones_below_share"] = ff.visible_counts(rows, cfg.visible_levels)
        header = ff.finish(folder, Path(cfg.index), Path(cfg.side), rows, list(notes.values()), fixed, {
            "python": platform.python_version(), "torchvision": ff.package_version("torchvision"),
            "workers": cfg.workers, "git_commit": run.git})
        m |= {k: header[k] for k in ("feature_cache_hash", "feature_cache_hash_non_test")}
        m["seconds"]["total"] = time.perf_counter() - started
        m["seconds"] = {k: round(v, 3) for k, v in m["seconds"].items()}
        m["films_per_second"] = round(len(used) / m["seconds"]["total"], 3)
        run.feature_cache_hash = m["feature_cache_hash"]
        end_run(run, m)
    except BaseException as e:                             # also a stop by hand; the message is not repeated here
        run.feature_cache_hash = None
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    report(m)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
