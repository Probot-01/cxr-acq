"""T2.B2, everything around the features (src/cxr/shared/feature_files.py): C07 in parts, the order of the films, fixed
fields and hashes. Invented films only.

Fixed seeds: 6257, 6258, 6263. More seeds: FEATURE_TEST_SEEDS="6291 6292".
"""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from cxr.shared import feature_files as FF
from cxr.shared import features as F
from cxr.shared.chexmask import OtherSplitError, read_zones
from cxr.shared.contracts import SchemaError
from cxr.shared.io import read_metadata, read_table, split_hash
from tests import synthetic_features as S
from tests.synthetic_zones import ZONES

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = ROOT / "configs/shared/features_synthetic.yaml"
ID = re.compile(r"z[qps]\d")                               # the invented ids
EXTRA = [int(s) for s in os.environ.get("FEATURE_TEST_SEEDS", "").replace(",", " ").split()]


@pytest.fixture(scope="module", params=[6257, *EXTRA])
def world(request, tmp_path_factory):
    """One invented dataset for all tests that only read it."""
    return S.build_world(tmp_path_factory.mktemp("world"), request.param)


# ---------------------------------------------------------------------------------------------
# 2.1 invented C01, C05, C07 and image files
# ---------------------------------------------------------------------------------------------

def test_world_tables_pass_their_contracts(world):
    split = read_table("split", world.split)
    images = read_table("images", world.images, split_df=split)
    zones = read_table("zones", world.zones)
    assert read_metadata(world.zones)["cxr.split_hash"] == split_hash(split)
    closed = {f.dicom_id for f in world.films if f.split == "test"}
    assert sum(f.frontal for f in world.films if f.split == "test") == S.N_TEST
    assert not closed & set(images["dicom_id"]) and not closed & set(zones["dicom_id"])
    ids = zones["dicom_id"].drop_duplicates().tolist()
    assert ids == sorted(ids) and zones["zone"].tolist() == list(ZONES) * len(ids)
    file = pq.ParquetFile(world.zones)
    sizes = [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
    assert len(sizes) > 3 and all(n % 9 == 0 for n in sizes) and sizes[-1] < sizes[0]           # the last part is short


def test_world_every_reason_is_planted(world):
    found, sides, low = Counter(), Counter(), 0
    for f in world.films:
        try:
            F.read_grey(world.xrays / f.path, f.rows, f.cols)
            reason = "ok"
        except F.ImageProblem as problem:
            reason = problem.reason
        assert reason == (f.reason or "ok")
        if f.in_c07 and f.split != "test":
            found[reason] += 1
            low += f.rca is None or f.rca < 0.7
            sides["tall" if f.rows > f.cols else "wide" if f.cols > f.rows else "square"] += 1
    assert found == S.WORLD and min(sides.values()) > 2 and low == S.N_LOW
    rows = world.expected()
    assert len(rows) == 9 * sum(S.WORLD.values())
    image_reasons = {k: 9 * n for k, n in S.WORLD.items() if k != "ok"}
    assert Counter(r for *_, r in rows if r) == image_reasons | S.ZONE_PLAN
    hidden = [(visible, r) for _, _, visible, r in rows if r in F.IMAGE_REASONS and not visible]
    assert {visible for visible, _ in hidden} == {None, 0.0}      # an image reason comes before the reason of the zone
    counts = world.counts()
    numbers = [*counts["films_by_reason"].values(), *counts["zones_by_reason"].values(),
               *(v for v in counts.values() if isinstance(v, int))]
    assert len(set(numbers)) == len(numbers)                      # so two exchanged counters would be noticed


def test_world_config_loads(world, tmp_path):
    plain = yaml.safe_load(SYNTHETIC.read_text(encoding="ascii"))
    spec = F.EncoderSpec.model_validate(plain["encoder"])
    assert spec.input_size == S.SIZE and spec.dim == S.DIM and spec.device == "cpu" and "rad-dino" not in spec.id
    F.check_files(spec.model_copy(update={"folder": world.encoder}))          # the SHA-256 of the invented files
    made = yaml.safe_load(Path(world.config(tmp_path / "x.yaml", tmp_path / "out", shard_size=7)).read_text())
    assert made.keys() == plain.keys() and made["shard_size"] == 7
    for key in ("images", "split", "zones", "images_root"):
        assert Path(made[key]).exists() and Path(made[key]).is_relative_to(world.folder), key
    for key in ("index", "shard_dir", "side", "runs_dir"):
        assert Path(made[key]).is_relative_to(tmp_path) and plain[key].startswith("data/interim/t2b2_synthetic/"), key


# ---------------------------------------------------------------------------------------------
# 2.2 C07 in parts (R10)
# ---------------------------------------------------------------------------------------------

def check(world, path=None, split=None):
    """check_zone_table with the films of this world: frontal films of patients in the split, and the test films."""
    films = {f.dicom_id for f in world.films if f.frontal}
    test = {f.dicom_id for f in world.films if f.split == "test"}
    return FF.check_zone_table(path or world.zones, split or world.split_hash(), films, test)


def refused(world, path, error=ValueError, split=None) -> str:
    """The message of the refusal. It never holds an id."""
    with pytest.raises(error) as e:
        check(world, path, split)
    assert not ID.search(str(e.value))
    return str(e.value)


def plain(zones) -> list[tuple]:
    return [(z.zone, z.area_px, list(z.bbox), z.mask_rle) for z in zones]


@pytest.mark.parametrize("groups", ["as made", "one", "uneven"])
def test_c07_same_rows_as_read_zones(world, tmp_path, monkeypatch, groups):
    n = 9 * len(world.used())
    sizes = {"as made": None, "one": [n], "uneven": [9, 90, 18, n - 117]}[groups]
    path = world.write_zones(path=tmp_path / "zones.parquet", groups=sizes)
    want = {name: [(r.zone, r.area_px, r.bbox.tolist(), r.mask_rle) for r in part.itertuples()]
            for name, part in read_zones(path, world.split_hash()).groupby("dicom_id")}
    table = check(world, path)
    assert table.ids == sorted(want) and table.n_rows == n
    read, real = [], pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, i, **k: (read.append(i), real(self, i, **k))[1])
    assert {name: plain(zones) for name, zones in FF.film_zones(table, table.ids)} == want
    assert read == list(range(pq.ParquetFile(path).num_row_groups))                  # each part once, one at a time
    some = table.ids[3:4] + table.ids[9:22:3] + table.ids[-1:]
    assert [name for name, _ in FF.film_zones(table, some)] == some
    assert {name: plain(zones) for name, zones in FF.film_zones(table, some)} == {name: want[name] for name in some}


def test_c07_zones_come_in_their_fixed_order(world, tmp_path):
    rows = world.zone_rows()
    mixed = rows.iloc[[i + j for i in range(0, len(rows), 9) for j in (8, 3, 0, 1, 7, 2, 5, 4, 6)]]
    path = world.write_zones(mixed.reset_index(drop=True), path=tmp_path / "zones.parquet")
    for name, zones in FF.film_zones(check(world, path), [f.dicom_id for f in world.used()]):
        assert [z.zone for z in zones] == list(ZONES), name


def test_c07_test_film_stops(world, tmp_path):
    path = world.write_zones(with_test=True, path=tmp_path / "zones.parquet")
    assert f"{S.N_TEST} test films" in refused(world, path)
    one = world.zone_rows(with_test=True)
    hidden = {f.dicom_id for f in world.films if f.split == "test"}
    planted = sorted(hidden & set(one["dicom_id"]))                                  # a lateral film has no rows
    assert len(planted) == S.N_TEST
    for name in planted:                                                             # each of them alone is found
        path = world.write_zones(one[~one["dicom_id"].isin(hidden - {name})], path=tmp_path / "zones.parquet")
        assert "1 test films" in refused(world, path)


def test_c07_film_in_two_parts(world, tmp_path):
    rows, size = world.zone_rows(), 9 * 7
    twice = pd.concat([rows.iloc[:size], rows.iloc[size - 9:]], ignore_index=True)             # last film, then first
    assert "1 films" in refused(world, world.write_zones(twice, path=tmp_path / "a.parquet",
                                                         groups=[size, len(twice) - size]))
    later = pd.concat([rows, rows.iloc[:9]], ignore_index=True)
    assert "1 films" in refused(world, world.write_zones(later, path=tmp_path / "b.parquet"))
    cut = world.write_zones(path=tmp_path / "c.parquet", groups=[size + 4, len(rows) - size - 4])      # 4 and 5 rows
    assert "1 films" in refused(world, cut)
    same = pd.concat([rows.iloc[:9], rows], ignore_index=True)                                 # 18 rows in one part
    assert "1 films" in refused(world, world.write_zones(same, path=tmp_path / "d.parquet"))


def test_c07_every_part_is_read(world, tmp_path):
    table = check(world)
    assert table.ids == [f.dicom_id for f in world.used()] and table.n_rows == len(world.zone_rows())
    rows = world.zone_rows()
    rows.loc[len(rows) - 1, "zone"] = "RUZ"                                          # an error in the last row only
    assert "1 films" in refused(world, world.write_zones(rows, path=tmp_path / "zones.parquet"))


def test_c07_ids_out_of_order(world, tmp_path):
    rows, size = world.zone_rows(), 9 * 7
    inside = pd.concat([rows.iloc[9:18], rows.iloc[:9], rows.iloc[18:]], ignore_index=True)
    across = pd.concat([rows.iloc[size:2 * size], rows.iloc[:size], rows.iloc[2 * size:]], ignore_index=True)
    for i, some in enumerate((inside, across)):
        assert "order" in refused(world, world.write_zones(some, path=tmp_path / f"{i}.parquet"))


def test_c07_eight_zones(world, tmp_path):
    rows = world.zone_rows()
    fewer = rows.drop(index=[40, 100]).reset_index(drop=True)
    assert "2 films" in refused(world, world.write_zones(fewer, path=tmp_path / "a.parquet", groups=[len(fewer)]))
    rows.loc[40, "zone"] = rows.loc[41, "zone"]                                      # nine rows, but one zone twice
    assert "1 films" in refused(world, world.write_zones(rows, path=tmp_path / "b.parquet"))


def test_c07_film_not_in_c01(world, tmp_path):
    rows = world.zone_rows()
    lateral = next(f.dicom_id for f in world.films if not f.frontal and f.split != "test")
    for i, name in enumerate(("syn:zq0", lateral)):
        first = rows.iloc[:9].assign(dicom_id=name)
        some = pd.concat([first, rows.iloc[9:]]).sort_values("dicom_id", kind="stable", ignore_index=True)
        assert "1 films" in refused(world, world.write_zones(some, path=tmp_path / f"{i}.parquet"))


def test_c07_other_split(world, tmp_path):
    refused(world, world.zones, OtherSplitError, split="0" * 64)
    rows = world.zone_rows()
    rows.to_parquet(tmp_path / "bare.parquet")                                       # no split hash at all
    refused(world, tmp_path / "bare.parquet", OtherSplitError)
    refused(world, world.images, ValueError)                                         # C01 in place of C07


def test_c07_bad_part_is_validated(world, tmp_path):
    rows = world.zone_rows()
    for i, (column, value) in enumerate({"area_px": None, "mask_rle": None, "quality_ok": None}.items()):
        bad = rows.astype({column: object})
        bad.loc[len(bad) - 5, column] = value                                        # in the last part
        path = world.write_zones(bad, path=tmp_path / f"{i}.parquet")
        table = check(world, path)
        with pytest.raises(SchemaError, match=column) as e:
            list(FF.film_zones(table, table.ids))
        assert not ID.search(str(e.value))
        assert len(list(FF.film_zones(table, table.ids[:7]))) == 7                   # the first part is good


# ---------------------------------------------------------------------------------------------
# 2.3 order of the films and waiting batches (R14)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2, 3])
def test_order_slow_first_film(workers):
    n, waits = 14, np.random.default_rng(6263).permutation(14) * 0.003
    waits[:3] = 0.4, 0.2, 0.1                                                        # the first films take longest
    # three workers are threads here, so that no more than two processes run on this PC
    with ThreadPoolExecutor(3) if workers == 3 else FF.worker_pool(workers) as pool:
        done = []

        def submit(task):
            future = pool.submit(S.slow_task, *task)
            future.add_done_callback(lambda f, i=task[0]: done.append(i))
            return future
        got = list(FF.in_order(((i, waits[i]) for i in range(n)), submit, ahead=6))
    assert [i for i, _ in got] == list(range(n))
    assert (done != list(range(n))) == (workers > 1)      # they were done in another order
    if workers < 3:
        assert os.getpid() not in {process for _, process in got} and len({p for _, p in got}) <= workers


def test_order_later_films_are_done_already():
    """Films 1 and 2 are done before film 0. No clock decides it: film 0 gets its result only when it is waited for."""
    class Late(Future):
        def result(self, timeout=None):
            if not self.done():
                self.set_result("film 0")
            return super().result(timeout)

    futures = [Late(), Future(), Future()]
    futures[1].set_result("film 1")
    futures[2].set_result("film 2")
    assert list(FF.in_order(futures, lambda future: future, ahead=3)) == ["film 0", "film 1", "film 2"]


def test_order_never_more_than_three_batches():
    batch, waiting, handed, most = 4, 2, [], 0
    with ThreadPoolExecutor(2) as pool:
        films = FF.in_order(iter(range(50)), lambda i: (handed.append(i), pool.submit(S.slow_task, i, 0))[1],
                            ahead=waiting * batch)
        assert not handed                                        # nothing starts before it is asked for
        for done in range(0, 48, batch):
            some = [next(films)[0] for _ in range(batch)]
            assert some == list(range(done, done + batch))
            time.sleep(0.005)
            most = max(most, len(handed) - done)                                     # this batch and all that wait
        assert [i for i, _ in films] == [48, 49]
    assert most == (waiting + 1) * batch and handed == list(range(50))


def test_order_error_in_a_worker_stops_the_run():
    def run(die: bool, error: type) -> tuple[list[int], list[int]]:
        handed, got = [], []
        with pytest.raises(error), FF.worker_pool(1) as pool:
            for i in FF.in_order(range(1000), lambda i: (handed.append(i), pool.submit(S.bad_task, i, 5, die))[1], 4):
                got.append(i)
        return handed, got
    for die, error in ((False, ValueError), (True, BrokenProcessPool)):
        handed, got = run(die, error)
        assert got == list(range(len(got))) and len(got) <= 5 and len(handed) < 12
        assert die or len(got) == 5


def ended(connection: socket.socket, seconds: float) -> bool:
    """Does the process at the other end of the connection end within this time?"""
    connection.settimeout(seconds)
    try:
        return connection.recv(1) == b""
    except ConnectionError:
        return True
    except TimeoutError:
        return False


@pytest.mark.parametrize("name", [s for s in ("SIGTERM", "SIGKILL") if hasattr(signal, s)])
def test_order_no_worker_is_left_after_a_kill(name):
    """A real main process with a waiting and a busy worker is killed. Windows has only SIGTERM, which ends a process at
    once, as SIGKILL does on Linux."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(60)
        code = f"from tests import synthetic_features as S; S.main_with_two_workers({server.getsockname()[1]})"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        started, open_ones = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env), {}

        def next_process() -> int:
            connection = server.accept()[0]
            connection.settimeout(60)
            pid = int(connection.recv(20))
            open_ones[pid] = connection
            return pid
        try:
            workers = [next_process(), next_process()]
            open_ones[workers[0]].sendall(b"x")                                      # the task of this worker is done
            main = next_process()
            assert len(open_ones) == 3 and not any(ended(c, 0.3) for c in open_ones.values())        # all are alive
            os.kill(main, getattr(signal, name))
            assert ended(open_ones.pop(main), 10)
            for pid in workers:
                if ended(open_ones[pid], 5):
                    open_ones.pop(pid).close()
            assert not open_ones, f"{len(open_ones)} of 2 workers are still there"
        finally:
            for pid, connection in open_ones.items():            # the test leaves nothing behind, also if it fails
                with suppress(OSError):
                    os.kill(pid, signal.SIGTERM)
                connection.close()
            started.kill()
            started.wait()


def test_order_one_thread_per_worker():
    before = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    with FF.worker_pool(1) as pool:
        threads = pool.submit(S.count_threads).result()
    assert "torch" in threads and any("openblas" in k for k in threads)
    assert set(threads.values()) == {1}, threads
    assert before == {k: os.environ.get(k) for k in before}                          # the main process keeps its own


# ---------------------------------------------------------------------------------------------
# 2.4 fixed fields, code version, hashes and side table (R12, R16, requirements section 3)
# ---------------------------------------------------------------------------------------------

DETERMINISTIC = {"use_deterministic_algorithms": True, "cudnn_benchmark": False, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                 "cudnn_allow_tf32": False, "matmul_allow_tf32": False}


def fixed_fields() -> dict:
    return FF.fixed_fields(S.encoder_spec(), DETERMINISTIC, split="a" * 64, shard_size=20)


def leaves(data: dict, before: str = "") -> dict[str, object]:
    """{"versions.numpy": ...} for every value of nested dicts."""
    out = {}
    for k, v in data.items():
        out |= leaves(v, f"{before}{k}.") if isinstance(v, dict) else {before + k: v}
    return out


def changed(data: dict, name: str) -> dict:
    """A copy with another value at one place."""
    out = json.loads(json.dumps(data))
    *way, last = name.split(".")
    part = out
    for k in way:
        part = part[k]
    old = part[last]
    part[last] = (not old) if isinstance(old, bool) else old + 1 if isinstance(old, (int, float)) else [
        *old, 0] if isinstance(old, list) else f"{old}x"
    return out


def test_fixed_each_field_stops(tmp_path):
    fixed = fixed_fields()
    # written down from the table in section 3 of the requirements, not taken from the code
    wanted = {"encoder_id", "revision", "checkpoint_hash", "config_sha256", "preprocessor_sha256", "dim", "dtype",
              "vector_order", "calculation_dtype", "attention", "batch_size", "device", "split_hash", "shard_size",
              "code_version", "preprocessing_config.backend", "preprocessing_config.input_size",
              "preprocessing_config.patch_size", "preprocessing_config.geometry", "preprocessing_config.mask_method",
              *(f"preprocessing_config.{k}" for k in leaves({k: v for k, v in S.SETTINGS.items()})),
              *(f"deterministic.{k}" for k in DETERMINISTIC),
              *(f"versions.{k}" for k in ("transformers", "torch", "pillow", "numpy", "safetensors"))}
    assert set(leaves(fixed)) == wanted
    assert fixed["dim"] == 1536 and fixed["dtype"] == "float16" and fixed["versions"]["numpy"] == np.__version__
    FF.check_fixed(tmp_path / "shards", fixed)
    FF.check_fixed(tmp_path / "shards", fixed)                                       # a second session, nothing changed
    before = (tmp_path / "shards/fixed.json").read_bytes()
    for name in wanted:
        with pytest.raises(ValueError, match=re.escape(name)):
            FF.check_fixed(tmp_path / "shards", changed(fixed, name))
    with pytest.raises(ValueError, match="versions.numpy"):                          # a field that is gone
        FF.check_fixed(tmp_path / "shards", fixed | {"versions": {k: v for k, v in fixed["versions"].items()
                                                                  if k != "numpy"}})
    assert (tmp_path / "shards/fixed.json").read_bytes() == before
    (tmp_path / "other").mkdir()
    (tmp_path / "other/shard_00000.npy").write_bytes(b"x")
    with pytest.raises(ValueError, match="fixed.json"):                              # shards of unknown settings
        FF.check_fixed(tmp_path / "other", fixed)


def test_fixed_recorded_fields_may_change(tmp_path):
    """The run goes on if only torchvision, Python, the GPU, the CPU, a script or the number of workers changed."""
    text = json.dumps(fixed_fields()).lower()
    for word in ("torchvision", "python", "gpu", "cpu_name", "workers", "commit", "folder", "path"):
        assert word not in text, word


def test_code_version_line_endings(tmp_path):
    text = Path(F.__file__).read_bytes().replace(b"\r\n", b"\n")
    zones = (ROOT / "src/cxr/shared/zones.py").read_bytes().replace(b"\r\n", b"\n")
    seen = set()
    for i, ending in enumerate((b"\n", b"\r\n")):
        for name, data in (("features", text), ("zones", zones)):
            (tmp_path / f"{name}{i}.py").write_bytes(data.replace(b"\n", ending))
        seen.add(FF.code_version(tmp_path / f"features{i}.py", tmp_path / f"zones{i}.py"))
    assert seen == {FF.code_version()} and re.fullmatch("[0-9a-f]{64}", FF.code_version())
    (tmp_path / "features0.py").write_bytes(text + b"\n")
    assert FF.code_version(tmp_path / "features0.py", tmp_path / "zones0.py") not in seen


def test_code_version_other_functions_of_zones(tmp_path):
    zones, path = (ROOT / "src/cxr/shared/zones.py").read_text(encoding="utf-8"), tmp_path / "zones.py"
    for text in (zones.replace("MIN_LUNG_ROWS = 3", "MIN_LUNG_ROWS = 4"), "# a new line\n" + zones,
                 zones.replace("def encode_rle(mask: np.ndarray) -> str:", "def encode_rle(mask) -> str:")):
        assert text != zones
        path.write_text(text, encoding="utf-8")
        assert FF.code_version(zones_file=path) == FF.code_version()
    assert zones.count('.reshape(shape, order="C")\n    parts') == 1
    path.write_text(zones.replace('order="C")\n    parts', 'order="F")\n    parts'), encoding="utf-8")
    assert FF.code_version(zones_file=path) != FF.code_version()                     # inside decode_rle


def note(i: int, **changes) -> FF.ShardNote:
    values = {"name": f"shard_{i:05d}.npy", "group": "non-test", "n_films": 20, "n_rows": 180, "sha256": f"{i}" * 64,
              "index_sha256": "b" * 64, "table_sha256": "c" * 64, "inputs_sha256": "d" * 64, "zones_sha256": "e" * 64,
              "gpu": "T4", "cpu": "some cpu", "films_by_reason": {"missing": 0}, "seconds": 1.5}
    return FF.ShardNote(**{**values, **changes})


def test_hash_changes():
    fixed, notes = fixed_fields(), [note(0), note(1)]
    known = {FF.feature_hash(fixed, notes)}
    for name in leaves(fixed):
        known.add(FF.feature_hash(changed(fixed, name), notes))
    others = [[note(0)], [note(1), note(0)], [note(0), note(2)], [note(0), note(1, sha256="f" * 64)],
              [note(0), note(1, index_sha256="f" * 64)],
              [note(0), note(1), note(0, name="test_00000.npy", group="test")]]
    known |= {FF.feature_hash(fixed, some) for some in others}
    assert len(known) == 1 + len(leaves(fixed)) + len(others)                        # every change gives another value


def test_hash_stays():
    fixed, notes = fixed_fields(), [note(0), note(1)]
    want = FF.feature_hash(fixed, notes)
    assert re.fullmatch("[0-9a-f]{64}", want)
    for change in ({"gpu": "A100"}, {"cpu": "other"}, {"seconds": 9.0}, {"zones_sha256": "f" * 64},
                   {"table_sha256": "f" * 64}):
        assert FF.feature_hash(fixed, [note(0, **change), note(1, **change)]) == want, change
    assert FF.feature_hash(json.loads(json.dumps(fixed)), notes) == want             # read back from the header


@pytest.mark.parametrize("seed", [6258, *EXTRA])
def test_hash_of_the_inputs_of_a_shard(seed):
    """Ids, sizes, zone names, areas and masks count. RCA, quality_ok and the place of the image do not."""
    rng = np.random.default_rng(seed)
    films = []
    for i in range(3):
        shape = (int(rng.integers(20, 40)), int(rng.integers(20, 40)))
        a = int(rng.integers(0, 10))
        films.append((FF.Film(f"syn:zq{i}", Path(f"{i}.png"), *shape), tuple(
            S.rect_zone(z, shape, a, a + 3 + j, 2, 9) for j, z in enumerate(ZONES))))
    want = FF.input_hash(iter(films))
    assert re.fullmatch("[0-9a-f]{64}", want) and FF.input_hash(films) == want
    (film, zones), rest = films[0], films[1:]
    moved = S.rect_zone("RUZ", (film.rows, film.cols), 11, 14, 3, 10)
    others = [rest, [*rest, films[0]],
              [(FF.Film("syn:zq9", film.path, film.rows, film.cols), zones), *rest],
              [(FF.Film(film.dicom_id, film.path, film.rows + 1, film.cols), zones), *rest],
              [(FF.Film(film.dicom_id, film.path, film.rows, film.cols + 1), zones), *rest],
              [(film, (moved, *zones[1:])), *rest], [(film, (zones[1], zones[0], *zones[2:])), *rest]]
    assert len({want, *(FF.input_hash(some) for some in others)}) == 1 + len(others)
    assert FF.input_hash([(FF.Film(film.dicom_id, Path("elsewhere.png"), film.rows, film.cols), zones), *rest]) == want


def test_side_counts_by_zone_name():
    side = pd.DataFrame([("a", "RUZ", 1.0, None), ("b", "RUZ", 0.5, None), ("c", "RUZ", 0.09, None),
                         ("d", "RUZ", 0.0, "outside_crop"), ("e", "RUZ", None, "empty"), ("a", "CS", 0.25, None),
                         ("b", "CS", 0.249, "missing"), ("c", "CS", 0.999999, None)],
                        columns=["dicom_id", "zone", "visible_share", "reason"])
    got = FF.visible_counts(side, [0.1, 0.25, 0.5, 1.0])
    assert list(got) == list(ZONES)                                                  # also zones without any row
    assert got["RUZ"] == {"0.1": 2, "0.25": 2, "0.5": 2, "1.0": 3}                   # "below", so 0.5 is not below 0.5
    assert got["CS"] == {"0.1": 0, "0.25": 1, "0.5": 2, "1.0": 3}
    assert got["LMZ"] == {"0.1": 0, "0.25": 0, "0.5": 0, "1.0": 0}


def test_boundary_src_imports_no_scripts_or_tests():
    scripts = {p.stem for p in (ROOT / "scripts").glob("*.py")} | {"scripts", "tests"}
    for name in ("features.py", "feature_files.py"):
        tree = ast.parse((ROOT / "src/cxr/shared" / name).read_text(encoding="utf-8"))
        found = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert len(found) > 5 and not {f.split(".")[0] for f in found} & scripts, name
