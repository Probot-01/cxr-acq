"""The files around the zone features (T2.B2, C08): C07 in parts, the order of the films, shards with their notes, fixed
fields, hashes and the header.

Nothing here changes a number in C08; that is all in ``features.py``. Messages hold counts, never the id of a film.
"""

from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import os
import threading
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import cxr.shared.features as features
import cxr.shared.zones as zones_module
from cxr.shared.chexmask import OtherSplitError
from cxr.shared.contracts import get_contract, validate
from cxr.shared.features import IMAGE_REASONS, EncoderSpec, ImageProblem, ZoneMask, read_grey
from cxr.shared.io import read_metadata, write_table
from cxr.shared.zones import ALL_ZONES

NON_TEST = "non_test.json"                                 # the hash of the last complete run without test films
PACKAGES = ("transformers", "pillow", "numpy", "safetensors")                    # besides torch; no torchvision


def write_json(path: Path, data: dict) -> None:
    """The file gets its name only when it is complete."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def file_sha(path: str | Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _sha(data: Any) -> str:
    """SHA-256 of data in one fixed written form."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

# ---------------------------------------------------------------------------------------------
# C07 in parts (R10)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ZoneTable:
    """A checked C07 file: its films in order, and the part (row group) that holds the nine rows of each film."""

    path: Path
    ids: list[str]
    part: dict[str, int]
    n_rows: int


def check_zone_table(path: str | Path, split: str, films: Collection[str], test: Collection[str]) -> ZoneTable:
    """Check the ids and zone names of the whole C07 file, one part after the other. Masks are not read yet.

    Inputs: path; split (hash of the current split); films (ids that may occur: frontal films of C01 whose patient is
    in the split); test (ids of test films, which must not occur; empty after the test lock is open).
    Raises OtherSplitError for a file of another split, and ValueError if a test film or an unknown film occurs, if
    the films are not in the order of their ids, or if a film does not have its nine zones once, in one part.
    ``read_table`` is not used, because it needs the whole table in memory; ``film_zones`` makes its checks.
    """
    meta = read_metadata(path)
    if meta.get("cxr.split_hash") != split or meta.get("cxr.contract") != get_contract("zones").cid:
        raise OtherSplitError("the C07 file was made with another split, or holds no split hash: make it again")
    ids: list[str] = []
    part: dict[str, int] = {}
    n_rows = n_incomplete = 0
    with pq.ParquetFile(path) as file:
        for i in range(file.num_row_groups):
            rows = file.read_row_group(i, columns=["dicom_id", "zone"]).to_pandas()
            if rows.empty:
                continue
            name = rows["dicom_id"].to_numpy()
            code = pd.Categorical(rows["zone"], categories=ALL_ZONES).codes.astype(np.int64)      # -1: no zone name
            first = np.flatnonzero(np.append(True, name[1:] != name[:-1]))
            seen = np.bitwise_or.reduceat(np.where(code < 0, 0, 1 << np.maximum(code, 0)), first)
            nine = (np.diff(np.append(first, len(name))) == len(ALL_ZONES)) & (seen == (1 << len(ALL_ZONES)) - 1)
            n_incomplete += int((~nine).sum())
            ids += name[first].tolist()
            part |= dict.fromkeys(name[first].tolist(), i)
            n_rows += len(rows)
        n_file = file.metadata.num_rows
    closed, known = set(test), set(films)
    for n, what in ((len(closed & part.keys()), "test films are in the C07 file, but the test split is locked"),
                    (len(part.keys() - known - closed), "films in the C07 file are not frontal films of C01 with a "
                                                        "patient in the split"),
                    (len(ids) - len(part), "films are in two places of the C07 file"),
                    (n_incomplete, "films in the C07 file do not have exactly the nine zones")):
        if n:
            raise ValueError(f"{n} {what}")
    if ids != sorted(ids):
        raise ValueError("the films in the C07 file are not in the order of their ids")
    if not ids or n_rows != n_file:
        raise ValueError(f"{n_rows} rows were read from the C07 file, its metadata says {n_file}")
    return ZoneTable(Path(path), ids, part, n_rows)


def _read_part(file: pq.ParquetFile, i: int) -> dict[str, tuple[ZoneMask, ...]]:
    """One part of C07, checked against the contract: id -> its zones in the order of ALL_ZONES."""
    rows = file.read_row_group(i).to_pandas()
    validate(rows, get_contract("zones"))
    films: dict[str, dict[str, ZoneMask]] = {}
    for r in rows.itertuples():
        films.setdefault(r.dicom_id, {})[r.zone] = ZoneMask(r.zone, int(r.area_px), tuple(map(int, r.bbox)), r.mask_rle)
    return {name: tuple(zones[z] for z in ALL_ZONES) for name, zones in films.items()}


def film_zones(table: ZoneTable, ids: list[str]) -> Iterator[tuple[str, tuple[ZoneMask, ...]]]:
    """(id, its nine zones) for some films of the table, in the order of ``ids``. One part is in memory at a time.
    Every part that is read is checked against the contract."""
    with pq.ParquetFile(table.path) as file:
        now, films = None, {}
        for name in ids:
            if table.part[name] != now:
                films = {}                                 # drop the old part before the next one is read
                now = table.part[name]
                films = _read_part(file, now)
            if name not in films:
                raise RuntimeError("the C07 file has changed while it was read")
            yield name, films[name]


# ---------------------------------------------------------------------------------------------
# worker processes and the order of the films (R14)
# ---------------------------------------------------------------------------------------------

def _end_with_main() -> None:
    """Waits for the end of the main process, then ends this worker at once. A main process that is killed cannot stop
    its workers, and they would wait for their next task for good."""
    multiprocessing.parent_process().join()
    os._exit(1)


def _start_worker() -> None:
    """Runs first in every worker. It ends together with the main process, and has one calculation thread for numpy and
    torch, so that the workers do not compete for the cores. numpy is loaded already; torch reads the two variables when
    it is loaded later."""
    threading.Thread(target=_end_with_main, daemon=True).start()
    from threadpoolctl import threadpool_limits

    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    threadpool_limits(limits=1)


@contextmanager
def worker_pool(workers: int) -> Iterator[ProcessPoolExecutor]:
    """Worker processes for reading images. They start as new processes on Linux too ("spawn"), so they take over
    nothing from the main process. After an error, waiting tasks are dropped. If the main process is killed, the workers
    end too."""
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker)
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()


def in_order(tasks: Iterable, submit: Callable[..., Future], ahead: int) -> Iterator:
    """The results of the tasks, in the order of the tasks, whichever is done first.

    Inputs: tasks (taken one by one, only when needed); submit (task -> Future); ahead (how many tasks may be open).
    The first error of a task is raised here, and the tasks after it are dropped.
    """
    tasks, open_tasks = iter(tasks), deque()

    def fill() -> None:
        while len(open_tasks) < ahead:
            try:
                task = next(tasks)
            except StopIteration:
                return
            open_tasks.append(submit(task))
    try:
        fill()
        while open_tasks:
            result = open_tasks.popleft().result()         # always the oldest one, even if a later one is done already
            fill()
            yield result
    finally:
        for future in open_tasks:
            future.cancel()


# ---------------------------------------------------------------------------------------------
# fixed fields and hashes (R16, requirements section 3)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Film:
    """One film of the run. Size in pixels, from C01."""

    dicom_id: str
    path: Path
    rows: int
    cols: int


@dataclass(frozen=True)
class ShardNote:
    """What is known about one finished shard. It holds no id."""

    name: str                                              # file name, "shard_00000.npy" or "test_00000.npy"
    group: Literal["non-test", "test"]
    n_films: int
    n_rows: int
    sha256: str                                            # of the .npy file
    index_sha256: str                                      # of its rows in the C08 index
    table_sha256: str                                      # of the .parquet file beside it
    inputs_sha256: str                                     # see input_hash
    zones_sha256: str                                      # of the C07 file
    gpu: str
    cpu: str
    films_by_reason: dict[str, int]                        # films whose image cannot be used
    seconds: float


def read_note(path: Path) -> ShardNote | None:
    return ShardNote(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


def late_images(note: ShardNote, rows: pd.DataFrame | None, films: list[Film],
                read: Callable[[Path, int, int], Any] = read_grey) -> int:
    """How many films of a finished shard had an image that could not be used, and can be used now (R15).

    Inputs: note; rows (the table beside the shard, or None if it is damaged); films (of the shard); read (raises
    ImageProblem). All reasons in IMAGE_REASONS are looked at again: a file can also get its right size later.
    """
    n_before = sum(note.films_by_reason.values())
    if not n_before:
        return 0
    if rows is not None:
        bad = set(rows.loc[rows["reason"].isin(IMAGE_REASONS), "dicom_id"])
        films = [film for film in films if film.dicom_id in bad]
    n_now = 0
    for film in films:
        try:
            read(film.path, film.rows, film.cols)
        except ImageProblem:
            n_now += 1
    return max(n_before - n_now, 0)


def code_version(features_file: str | Path = features.__file__, zones_file: str | Path = zones_module.__file__) -> str:
    """SHA-256 of features.py and of the text of ``decode_rle`` in zones.py. Line endings do not count, so Windows and
    Linux checkouts have the same version."""
    code = Path(features_file).read_bytes().replace(b"\r\n", b"\n")
    text = Path(zones_file).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    decoder = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "decode_rle")
    return hashlib.sha256(code + b"\0" + ast.get_source_segment(text, decoder).encode()).hexdigest()


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:                  # torchvision, or any encoder package next to a stand-in
        return "not installed"


def fixed_fields(spec: EncoderSpec, deterministic: dict[str, Any], split: str, shard_size: int) -> dict[str, Any]:
    """Everything that must stay the same between two sessions, and until the test films are added.

    Inputs: spec; deterministic (the settings that ``features.fix_calculation`` returned); split (hash); shard_size
    (films).
    """
    import torch

    versions = {"torch": str(torch.__version__)} | {name: package_version(name) for name in PACKAGES}
    return {
        "encoder_id": spec.id, "revision": spec.revision, "checkpoint_hash": spec.sha256["model.safetensors"],
        "config_sha256": spec.sha256["config.json"], "preprocessor_sha256": spec.sha256["preprocessor_config.json"],
        "preprocessing_config": {
            **spec.processor.model_dump(), "backend": spec.backend, "input_size": spec.input_size,
            "patch_size": spec.patch_size,
            "geometry": "shorter side to input_size, longer side rounded down, crop from (side - input_size) // 2",
            "mask_method": "share of each patch that the mask covers, taken from the mask at full size"},
        "dim": 2 * spec.dim, "dtype": "float16", "vector_order": "[weighted mean of the patches; CLS]",
        "calculation_dtype": spec.dtype, "attention": spec.attention, "batch_size": spec.batch_size,
        "device": spec.device, "deterministic": deterministic, "versions": versions, "split_hash": split,
        "shard_size": shard_size, "code_version": code_version()}


def _leaves(data: dict[str, Any], before: str = "") -> dict[str, Any]:
    """{"versions.numpy": ...} for every value of nested dicts."""
    out = {}
    for name, value in data.items():
        out |= _leaves(value, f"{before}{name}.") if isinstance(value, dict) else {before + name: value}
    return out


def check_fixed(folder: Path, fixed: dict[str, Any]) -> None:
    """Write the fixed fields into a new shard folder, or compare them with those of the earlier sessions.

    Raises ValueError with the names of the fields that differ. Existing shards are never removed or changed here.
    """
    path = folder / "fixed.json"
    if path.exists():
        old, now = _leaves(json.loads(path.read_text(encoding="utf-8"))), _leaves(json.loads(json.dumps(fixed)))
        if names := sorted(k for k in old.keys() | now.keys() if k not in old or k not in now or old[k] != now[k]):
            raise ValueError(f"the shards in shard_dir were made with other settings: {', '.join(names)}. Go back to "
                             "the old ones, or use another shard_dir")
    elif folder.exists() and any(folder.glob("*.npy")):
        raise ValueError("shard_dir holds shards, but no fixed.json, so their settings are not known")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(path, fixed)


class InputHash:
    """SHA-256 of what the features of a shard are made from: id and size of its films, and name, area, box and mask of
    their zones, in order. RCA and quality_ok are left out, because they do not change a feature."""

    def __init__(self) -> None:
        self._digest = hashlib.sha256()

    def add(self, film: Film, zones: tuple[ZoneMask, ...]) -> None:
        row = [film.dicom_id, film.rows, film.cols, [[z.zone, z.area_px, list(z.bbox), z.mask_rle] for z in zones]]
        self._digest.update(json.dumps(row).encode() + b"\n")

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def input_hash(films: Iterable[tuple[Film, tuple[ZoneMask, ...]]]) -> str:
    """InputHash of all films of a shard."""
    digest = InputHash()
    for film, zones in films:
        digest.add(film, zones)
    return digest.hexdigest()


def index_hash(rows: pd.DataFrame) -> str:
    """SHA-256 of the index rows of a shard: id, zone and row of every zone with a feature. Input: the table beside the
    shard, with the columns dicom_id, zone and row."""
    some = rows[rows["row"].notna()]
    return _sha([[name, zone, int(row)] for name, zone, row in zip(some["dicom_id"], some["zone"], some["row"],
                                                                   strict=True)])


def feature_hash(fixed: dict[str, Any], notes: Iterable[ShardNote]) -> str:
    """The feature-cache hash: SHA-256 of the fixed fields and, for each shard in order, its name, the SHA-256 of its
    file and of its index rows. Names of GPU and CPU, dates and the C07 file do not count."""
    return _sha([fixed, [[n.name, n.sha256, n.index_sha256] for n in notes]])


def check_non_test(folder: Path, fixed: dict[str, Any], notes: Iterable[ShardNote]) -> None:
    """Before test films are added: the shards of the other films must be those of the last complete run without test
    films. Raises ValueError otherwise."""
    path = folder / NON_TEST
    if not path.exists():
        raise ValueError("the run without test films was never finished: finish it first, with include_test: false")
    if json.loads(path.read_text(encoding="utf-8"))["feature_cache_hash_non_test"] != feature_hash(fixed, notes):
        raise ValueError("feature_cache_hash_non_test differs: the shards are not those of the last complete run")


def visible_counts(side: pd.DataFrame, levels: Iterable[float]) -> dict[str, dict[str, int]]:
    """For each zone name: how many zones have a visible share below each level. Empty zones have no share and do not
    count. Input: side table with the columns zone and visible_share (0 to 1)."""
    share = {zone: side.loc[side["zone"] == zone, "visible_share"].astype(float) for zone in ALL_ZONES}
    return {zone: {str(level): int((some < level).sum()) for level in levels} for zone, some in share.items()}


# ---------------------------------------------------------------------------------------------
# C08: index, side table and header (R12, R13)
# ---------------------------------------------------------------------------------------------

def join_tables(folder: Path, notes: Iterable[ShardNote]) -> pd.DataFrame:
    """The tables beside the shards, one after the other: dicom_id, zone, shard, row, visible_share, reason. Nine rows
    for each film; ``row`` is missing for a zone without a feature."""
    parts = []
    for note in notes:
        rows = pd.read_parquet((folder / note.name).with_suffix(".parquet"))
        if index_hash(rows) != note.index_sha256:
            raise ValueError(f"the table beside {note.name} does not fit its note")
        parts.append(rows.assign(shard=note.name))
    return pd.concat(parts, ignore_index=True)


def finish(folder: Path, index: Path, side: Path, rows: pd.DataFrame, notes: list[ShardNote], fixed: dict[str, Any],
           recorded: dict[str, Any]) -> dict[str, Any]:
    """Write the C08 index, the side table and, last, header.json. Each file gets its name only when it is complete.

    Inputs: folder (of the shards); index, side (paths); rows (from join_tables); notes (in the order of the shards);
    fixed; recorded (what may differ between two sessions, for example the version of Python).
    Output: the header.
    """
    table = rows.loc[rows["row"].notna(), ["dicom_id", "zone", "shard", "row"]].astype({"row": "int64"})
    for path in (index, side):
        path.parent.mkdir(parents=True, exist_ok=True)
    new_index, new_side = (path.with_name(path.name + ".tmp") for path in (index, side))
    write_table("features_index", table.reset_index(drop=True), new_index, split_hash=fixed["split_hash"])
    rows[["dicom_id", "zone", "visible_share", "reason"]].to_parquet(new_side, index=False)
    header = {
        **fixed, "feature_cache_hash": feature_hash(fixed, notes),
        "feature_cache_hash_non_test": feature_hash(fixed, [n for n in notes if n.group == "non-test"]),
        "shards": [asdict(n) for n in notes], "zones_files": sorted({n.zones_sha256 for n in notes}),
        "n_films": sum(n.n_films for n in notes), "n_rows": len(table),
        "includes_test": any(n.group == "test" for n in notes), "index_sha256": file_sha(new_index),
        "recorded": recorded}
    (folder / "header.json").unlink(missing_ok=True)       # an old header must not stand beside a new index
    os.replace(new_index, index)
    os.replace(new_side, side)
    if not header["includes_test"]:
        write_json(folder / NON_TEST, {k: header[k] for k in ("feature_cache_hash_non_test",)})
    write_json(folder / "header.json", header)
    return header
