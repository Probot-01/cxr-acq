"""scripts/t2b1_zones.py from start to end on invented masks (T2.B1). Every file goes to a temporary folder."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.chexmask as cm
import cxr.shared.io as io
from cxr.shared.acquisition import descriptors_from_zones
from cxr.shared.io import TestLockError, read_metadata, read_table, split_hash, write_table
from tests.synthetic_zones import (
    HAND_ZONES,
    PLAN,
    ZONES,
    add_boxes,
    add_xrays,
    build_world,
    hand_masks,
    hand_world,
    rect,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t2b1_zones as job  # noqa: E402

REAL_CONFIG = ROOT / "configs/shared/chexmask_zones.yaml"
EXTRA = [int(s) for s in os.environ.get("ZONE_TEST_SEEDS", "").replace(",", " ").split()]
ID = re.compile(r"z[qps]\d")
LIST = "without_usable_zones.csv"                                # B2: this file and the shard notes hold ids
TINY = {"usable": 3}                                             # for runs that are refused before they read a mask
_opened: list[str] | None = None


def _hook(event, args):
    if event == "open" and _opened is not None and isinstance(args[0], (str, bytes, Path)):
        _opened.append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    """Every file that Python opens during the test."""
    global _opened
    _opened = []
    yield _opened
    _opened = None


@pytest.fixture(scope="module", params=[6109, *EXTRA])
def world(request, tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("world"), request.param)


@pytest.fixture
def go(tmp_path, monkeypatch, capsys, caplog):
    """go(world, **changes) runs the script in a temporary folder -> (metrics, printed text). With ``error`` it
    expects this error and returns its message instead of the metrics. No output, message or run record may hold an
    invented id."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO)

    def _go(world, error=None, name="run", **changes):
        cfg = world.config(tmp_path / f"{name}.yaml", tmp_path / "out", **changes)
        if error is None:
            result = job.main(cfg)
        else:
            with pytest.raises(error) as e:
                job.main(cfg)
            result = str(e.value)
        text = capsys.readouterr()
        records = [p.read_text() for p in (tmp_path / "out").rglob("*") if p.suffix in (".json", ".csv", ".yaml")
                   and p.name != LIST and not p.name.startswith("shard_")]
        for t in (text.out, text.err, caplog.text, str(result), *records):
            assert not ID.search(t)
        return result, text.out
    return _go


def printed(text: str) -> dict[str, str]:
    """The lines "name: value" of the output."""
    return dict(x.strip().split(": ", 1) for x in text.splitlines() if ": " in x)


def last_record(tmp_path, runs="out/runs"):
    row = pd.read_csv(tmp_path / runs / "registry.csv").iloc[-1]
    return row, json.loads(Path(row["metrics_path"]).read_text())


def zones_file(tmp_path):
    return tmp_path / "out/zones.parquet"


def shas(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.parquet"))}


# --- refusals, test films and the run record (step 1.8) ----------------------------------------------------------

@pytest.mark.parametrize("seed", [6101, *EXTRA])
def test_refusals_test_films_are_counted_and_their_masks_never_read(go, tmp_path, monkeypatch, seed):
    world = build_world(tmp_path / "in", seed)
    read, kept, real_row, real_index = [], [], cm.read_row, cm.index_rows
    monkeypatch.setattr(cm, "read_row", lambda path, start, n, name, layout:
                        (read.append(name), real_row(path, start, n, name, layout))[1])
    monkeypatch.setattr(cm, "index_rows", lambda *args: (kept.append(real_index(*args)), kept[-1])[1])
    m, _ = go(world)
    closed = {f.raw for f in world.films if f.split in ("test", None) or not f.frontal}
    assert len(read) > 60 and not closed & set(read)
    assert len(kept[0].places) > 60 and not closed & set(kept[0].places)              # not even their positions
    assert m["n_test_left_out"] == 8
    assert not closed & set(read_table("zones", zones_file(tmp_path))["dicom_id"].str.removeprefix("syn:"))


def test_refusals_test_films_need_the_flag_and_the_lock(go, world, opened, monkeypatch):
    go(world, error=TestLockError, include_test=True)
    assert not [p for p in opened if str(world.folder) in p] and not io.UNLOCK_LOG.exists()
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    m, _ = go(world, include_test=True)                        # 4 of these films hold masks, 4 hold other text
    assert (m["n_frontal"], m["n_test_left_out"], m["n_usable"]) == (128, 0, PLAN["usable"] + 4)
    assert m["reasons"]["rle_malformed"] == PLAN["rle_malformed"] + 4
    assert "T2.B1" in io.UNLOCK_LOG.read_text()


@pytest.mark.parametrize("seed", [6113, *EXTRA])
def test_refusals_a_real_run_leaves_the_tracked_registry_alone(tmp_path, monkeypatch, capsys, seed):
    """The real config with invented inputs. A record without runs_dir would land in runs/ of the working folder."""
    tracked = ROOT / "runs/registry.csv"
    before = tracked.read_bytes()
    monkeypatch.chdir(tmp_path)
    world = build_world(tmp_path / "in", seed, prefix="mimic:")
    cfg = yaml.safe_load(REAL_CONFIG.read_text(encoding="ascii"))
    cfg |= {"images": str(world.images), "split": str(world.split), "chexmask": str(world.chexmask), "workers": 1,
            "chexmask_sha256": hashlib.sha256(world.chexmask.read_bytes()).hexdigest()}
    add_xrays(world, seed)
    add_boxes(world, seed)
    cfg["overlay"]["images_root"], cfg["iou"]["silver"] = str(world.xrays), str(world.silver)
    cfg["iou"]["regions"] = str(ROOT / "configs/shared/zones.yaml")
    (tmp_path / "real.yaml").write_text(yaml.safe_dump(cfg))
    assert job.main(str(tmp_path / "real.yaml"))["n_usable"] == PLAN["usable"]
    assert not ID.search(capsys.readouterr().out)
    assert tracked.read_bytes() == before and not (tmp_path / "runs").exists()
    row, metrics = last_record(tmp_path, "data/interim/t2b1/runs")
    assert row["status"] == "ok" and row["experiment"] == "T2.B1" and metrics["n_usable"] == PLAN["usable"]
    assert row["split_hash"] == split_hash(read_table("split", world.split))
    assert (tmp_path / "data/processed/zones/zones.parquet").exists()
    made = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert {"data/interim/t2b1/overlay.png", "data/interim/t2b1/overlay_ids.csv", "reports/tables/zone_iou.csv"} <= made


def sha_of(world):
    return hashlib.sha256(world.chexmask.read_bytes()).hexdigest()


def test_refusals_an_open_run_takes_nih_ids(go, tmp_path):
    world = build_world(tmp_path / "in", 6113, prefix="nih:", suffix=".png")
    m, _ = go(world, run_type="open", chexmask_sha256=sha_of(world))
    assert m["n_usable"] == PLAN["usable"]


@pytest.mark.parametrize("prefix", ["mimic:", "syn:", "taix:", "NIH:", "nih", ""])
def test_refusals_an_open_run_takes_no_other_prefix(go, tmp_path, opened, prefix):
    world = build_world(tmp_path / "in", 6113, TINY, prefix if prefix.endswith(":") else "mimic:")
    opened.clear()
    message, _ = go(world, error=ValidationError, run_type="open", chexmask_sha256=sha_of(world), id_prefix=prefix)
    assert "id_prefix" in message or "id prefix nih:" in message
    assert not (tmp_path / "out").exists()


def test_refusals_an_open_run_with_a_mimic_file_or_table(go, tmp_path, monkeypatch):
    """The open config itself is right, but one of the files is not."""
    mimic, nih = (build_world(tmp_path / p, seed, TINY, f"{p}:") for p, seed in (("mimic", 6101), ("nih", 6113)))
    monkeypatch.setattr(cm, "index_rows", None)                                       # no row may be read
    message, _ = go(mimic, error=ValueError, run_type="open", chexmask_sha256=sha_of(mimic), id_prefix="nih:")
    assert "id prefix" in message and "C01" in message
    message, _ = go(nih, error=ValueError, run_type="open", chexmask_sha256=sha_of(nih), chexmask=str(mimic.chexmask))
    assert "SHA-256" in message


@pytest.mark.parametrize("run_type,prefix", [("real", "mimic:"), ("open", "nih:")])
def test_refusals_a_real_or_open_run_needs_the_sha(go, tmp_path, run_type, prefix):
    world = build_world(tmp_path / "in", 6113, TINY, prefix)
    message, _ = go(world, error=ValidationError, run_type=run_type)
    assert "chexmask_sha256" in message


def test_refusals_another_file_stops_before_a_row_is_read(go, world, tmp_path, monkeypatch):
    m, text = go(world, chexmask_sha256=sha_of(world).upper())
    assert printed(text)["chexmask_sha256"] == "as expected"
    changed = tmp_path / "changed.csv"
    data = bytearray(world.chexmask.read_bytes())
    at = re.search(rb"\d(?=\D*$)", data).start()                                      # the last digit of the file
    data[at] = ord("1") if data[at] == ord("0") else data[at] - 1
    changed.write_bytes(data)
    assert cm.index_rows(changed, cm.Columns(**m["columns"]), {"x"}).n_rows == world.n_rows_in_file      # not visible
    monkeypatch.setattr(cm, "index_rows", None)
    message, _ = go(world, error=ValueError, chexmask=str(changed), chexmask_sha256=sha_of(world))
    assert "SHA-256" in message
    row, _ = last_record(tmp_path)
    assert row["status"] == "failed"


@pytest.mark.parametrize("key", ["out", "shard_dir", "runs_dir"])
def test_refusals_nothing_is_written_next_to_devrun_nih(go, tmp_path, key):
    world = build_world(tmp_path / "in", 6113, TINY, "nih:")
    old = tmp_path / "data/processed/devrun_nih/zones.parquet"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"made by devrun_nih.py")
    path = {"out": old, "shard_dir": old.parent, "runs_dir": old.parent / "deeper/runs"}[key]
    message, _ = go(world, error=ValueError, run_type="open", chexmask_sha256=sha_of(world), **{key: str(path)})
    assert key in message and old.read_bytes() == b"made by devrun_nih.py"
    assert [p.name for p in old.parent.iterdir()] == ["zones.parquet"]


@pytest.mark.parametrize("key", ["out", "shard_dir", "runs_dir"])
@pytest.mark.parametrize("source", ["images", "split", "chexmask"])
def test_refusals_an_output_that_is_or_holds_an_input(go, tmp_path, key, source):
    world = build_world(tmp_path / "in", 6113, TINY)
    path = getattr(world, source)
    before = shas(world.folder)
    message, _ = go(world, error=ValueError, **{key: str(path if key == "out" else path.parent)})
    assert key in message and shas(world.folder) == before


@pytest.mark.parametrize("key", ["out", "shard_dir", "runs_dir"])
def test_refusals_a_synthetic_run_stays_out_of_processed(go, world, tmp_path, key):
    message, _ = go(world, error=ValueError, **{key: "data/processed/x/zones.parquet"})
    assert key in message and not (tmp_path / "data").exists()


def test_refusals_no_run_writes_its_record_to_runs(go, world, tmp_path):
    message, _ = go(world, error=ValueError, runs_dir="runs")
    assert "runs_dir" in message and not (tmp_path / "runs").exists()


def test_refusals_invented_and_other_ids(go, world, tmp_path):
    good = {"chexmask_sha256": sha_of(world)}
    go(world, error=ValidationError, run_type="real", **good)                         # prefix syn: in a real run
    message, _ = go(world, error=ValueError, run_type="real", id_prefix="mimic:", **good)
    assert "C01" in message
    go(world, error=ValidationError, id_prefix="mimic:")                              # and the other way round
    images = read_table("images", world.images)
    images.loc[3, "subject_id"] = "other:1"
    write_table("images", images, tmp_path / "images.parquet")
    message, _ = go(world, error=ValueError, images=str(tmp_path / "images.parquet"))
    assert "1 of" in message


# --- shards and workers (step 1.9) -------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small(tmp_path_factory):
    plan = {"usable": 14, "low_quality": 5, "rle_malformed": 4, "lung_empty_or_not_given": 3, "no_chexmask_row": 2}
    return build_world(tmp_path_factory.mktemp("small"), 6111, plan)


def stop_after(monkeypatch, n):
    """Let the run stop by hand after ``n`` shards."""
    real, calls = cm.make_shard, []

    def _make(x):
        calls.append(1)
        if len(calls) > n:
            raise KeyboardInterrupt
        return real(x)
    monkeypatch.setattr(cm, "make_shard", _make)
    return lambda: monkeypatch.setattr(cm, "make_shard", real)


def test_shards_a_stopped_run_continues_with_the_same_rows(go, small, tmp_path, monkeypatch):
    m, _ = go(small, shard_size=8)
    whole, parts = zones_file(tmp_path).read_bytes(), shas(tmp_path / "out/shards")
    assert m["n_shards"] == 4 and m["n_shards_reused"] == 0 and len(parts) == 4
    (tmp_path / "out").rename(tmp_path / "first")
    again = stop_after(monkeypatch, 1)
    go(small, error=KeyboardInterrupt, shard_size=8)
    assert last_record(tmp_path)[0]["status"] == "failed" and not zones_file(tmp_path).exists()
    again()
    m, _ = go(small, shard_size=8)
    assert m["n_shards_reused"] == 1 and m["n_usable"] == 14
    assert zones_file(tmp_path).read_bytes() == whole and shas(tmp_path / "out/shards") == parts


@pytest.mark.parametrize("gone", [["shard_00002.json"], ["shard_00002.parquet"],
                                  ["shard_00002.json", "shard_00002.parquet"]])
def test_shards_that_are_not_complete_are_made_again(go, small, tmp_path, gone):
    go(small, shard_size=8)
    whole = zones_file(tmp_path).read_bytes()
    for name in gone:
        (tmp_path / "out/shards" / name).unlink()
    m, _ = go(small, shard_size=8)
    assert m["n_shards_reused"] == 3 and zones_file(tmp_path).read_bytes() == whole


def test_shards_are_the_same_with_one_and_two_workers(go, small, tmp_path):
    one, _ = go(small, shard_size=8)
    whole, parts = zones_file(tmp_path).read_bytes(), shas(tmp_path / "out/shards")
    (tmp_path / "out").rename(tmp_path / "first")
    two, _ = go(small, shard_size=8, workers=2)
    assert zones_file(tmp_path).read_bytes() == whole and shas(tmp_path / "out/shards") == parts
    assert (one["workers"], two["workers"]) == (1, 2) and one["reasons"] == two["reasons"]


def test_shards_an_error_in_a_worker_stops_the_run(go, small, tmp_path, monkeypatch):
    """The file changes after its positions were noted: the worker finds another row and stops, without an id."""
    broken = tmp_path / "masks.csv"
    broken.write_bytes(small.chexmask.read_bytes())
    real = job.run_shards

    def _run(*args):
        lines = broken.read_bytes().split(b"\n")
        broken.write_bytes(b"\n".join([lines[0], *reversed(lines[1:-1]), b""]))
        return real(*args)
    monkeypatch.setattr(job, "run_shards", _run)
    message, _ = go(small, error=cm.ChexmaskError, shard_size=8, workers=2, chexmask=str(broken))
    assert "position" in message and not zones_file(tmp_path).exists()


def test_shards_of_other_inputs_are_refused(go, small, tmp_path, monkeypatch):
    go(small, shard_size=8)
    before = shas(tmp_path / "out/shards")
    split = read_table("split", small.split)
    split.loc[split["split"] == "fit", "split"] = "val"
    images = read_table("images", small.images).assign(posture="unknown")
    write_table("split", split, tmp_path / "split.parquet")
    write_table("images", images, tmp_path / "images.parquet")
    lines = small.chexmask.read_bytes()
    (tmp_path / "masks.csv").write_bytes(lines + lines.splitlines(keepends=True)[0].replace(b"dicom_id", b"zz", 1))
    for changes, part in (({"split": str(tmp_path / "split.parquet")}, "split hash"),
                          ({"images": str(tmp_path / "images.parquet")}, "C01"),
                          ({"chexmask": str(tmp_path / "masks.csv")}, "CheXmask file"),
                          ({"settings": {"cp_fraction": 0.1}}, "config"), ({"shard_size": 9}, "config"),
                          ({"dataset": {"name": "other", "version": "1"}}, "dataset")):
        message, _ = go(small, error=ValueError, **({"shard_size": 8} | changes))
        assert "cannot continue" in message and part in message
    m, _ = go(small, shard_size=8, workers=2, out=str(tmp_path / "out/other.parquet"))         # these may change
    assert m["n_shards_reused"] == 4
    monkeypatch.setattr(job, "code_version", lambda: "changed")
    message, _ = go(small, error=ValueError, shard_size=8)
    assert "code version" in message and shas(tmp_path / "out/shards") == before


def test_shards_get_their_name_only_when_they_are_complete(go, small, tmp_path, monkeypatch):
    def _half(name, df, path, split_hash=None):
        Path(path).write_bytes(b"half a table")
        raise OSError("disk full")
    with monkeypatch.context() as mp:
        mp.setattr(cm, "write_table", _half)
        go(small, error=OSError, shard_size=8)
    assert not shas(tmp_path / "out/shards") and not list((tmp_path / "out/shards").glob("shard_*.json"))
    go(small, shard_size=8)
    whole = zones_file(tmp_path).read_bytes()
    real, calls = pq.ParquetWriter.write_table, []

    def _second_fails(self, table, *args, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(self, table, *args, **kw)
    monkeypatch.setattr(pq.ParquetWriter, "write_table", _second_fails)
    go(small, error=OSError, shard_size=8, out=str(tmp_path / "out/new.parquet"))
    assert not (tmp_path / "out/new.parquet").exists()
    calls.clear()
    go(small, error=OSError, shard_size=8)                                            # the earlier file stays
    assert zones_file(tmp_path).read_bytes() == whole


# --- list of films without usable zones, and damaged shards (approved 2026-12-27) ---------------------------------

def list_file(tmp_path):
    return tmp_path / "out/shards" / LIST


def planted_list(world) -> str:
    return "".join(sorted(f"{world.prefix}{f.raw},{f.reason}\n" for f in world.films
                          if f.frontal and f.split != "test" and f.reason))


def test_list_holds_every_film_without_usable_zones_and_its_reason(go, world, tmp_path):
    m, text = go(world)
    got = list_file(tmp_path).read_bytes().decode()
    assert got == planted_list(world)
    assert {x.split(",")[1] for x in got.splitlines()} == set(cm.REASONS)                 # all 13 are planted
    assert got.count("\n") == sum(m["reasons"].values()) == 91
    assert printed(text)["without_usable_zones"] == f"{list_file(tmp_path)} (91 lines)"


@pytest.mark.parametrize("seed", [6165, *EXTRA])
def test_list_is_complete_after_a_stopped_and_continued_run(go, tmp_path, monkeypatch, seed):
    plan = {"usable": 6, "low_quality": 6, "rle_malformed": 5, "mask_missing": 3, "no_chexmask_row": 4,
            "mask_size_invalid": 2}
    world = build_world(tmp_path / "in", seed, plan)
    again = stop_after(monkeypatch, 2)
    go(world, error=KeyboardInterrupt, shard_size=5)
    assert not list_file(tmp_path).exists()                                               # never a list with a gap
    again()
    m, _ = go(world, shard_size=5, workers=2)
    assert m["n_shards_reused"] == 2 and list_file(tmp_path).read_bytes().decode() == planted_list(world)
    assert planted_list(world).count("\n") == 20


def test_list_is_written_if_no_film_has_zones(go, tmp_path):
    world = build_world(tmp_path / "in", 6166, {"rle_malformed": 3, "mask_missing": 2, "no_chexmask_row": 1})
    go(world, error=RuntimeError)
    assert list_file(tmp_path).read_bytes().decode() == planted_list(world)


def test_list_that_does_not_fit_the_reasons_stops(go, small, tmp_path, monkeypatch):
    real = cm.make_shard
    monkeypatch.setattr(cm, "make_shard", lambda x: (r := real(x)) | {"without": r["without"][1:]})
    message, _ = go(small, error=RuntimeError)
    assert "the list" in message and "14 reasons" in message
    assert not list_file(tmp_path).exists() and not zones_file(tmp_path).exists()


def damaged(good: bytes, how: str) -> bytes:
    third = len(good) // 3
    return {"empty": b"", "cut": good[:-1], "half": good[: len(good) // 2], "text": b"no table" * 50,
            "zeros": bytes(len(good)), "zeros inside": good[:third] + bytes(third) + good[2 * third:]}[how]


@pytest.mark.parametrize("number,file,how", [
    (0, "parquet", "empty"), (2, "parquet", "cut"), (0, "parquet", "half"), (3, "parquet", "text"),
    (1, "parquet", "zeros"), (2, "parquet", "zeros inside"), (1, "json", "empty"), (2, "json", "half"),
    (3, "json", "zeros"), (0, "json", "text")])
def test_damaged_shard_is_named_and_made_anew(go, small, tmp_path, number, file, how):
    go(small, shard_size=8)
    whole, folder = zones_file(tmp_path).read_bytes(), tmp_path / "out/shards"
    path = folder / f"shard_0000{number}.{file}"
    path.write_bytes(damaged(path.read_bytes(), how))
    message, _ = go(small, error=RuntimeError, shard_size=8)
    names = [f"shard_0000{number}.parquet", f"shard_0000{number}.json"]
    assert f"shard {number} cannot be read" in message and "start again" in message
    assert f"delete {names[0]} and {names[1]}" in message and str(folder) in message
    assert zones_file(tmp_path).read_bytes() == whole                                     # the earlier file stays
    for name in names:
        (folder / name).unlink()
    m, _ = go(small, shard_size=8)
    assert m["n_shards_reused"] == 3 and zones_file(tmp_path).read_bytes() == whole


@pytest.mark.parametrize("seed", [6167, *EXTRA])
def test_damaged_bytes_give_our_message_or_a_table(go, small, tmp_path, seed):
    """300 shards with one to three changed bytes. Not every change can be noticed by Parquet."""
    go(small, shard_size=8)
    h = split_hash(read_table("split", small.split))
    path, rng, n_named = tmp_path / "out/shards/shard_00001.parquet", np.random.default_rng(seed), 0
    good = path.read_bytes()
    for _ in range(300):
        bad = bytearray(good)
        for k in rng.integers(4, len(good), int(rng.integers(1, 4))):
            bad[k] ^= int(rng.integers(1, 256))
        path.write_bytes(bytes(bad))
        try:
            job.read_shard(path, h)
        except RuntimeError as e:
            assert "shard 1 cannot be read" in str(e) and not ID.search(str(e)) and e.__suppress_context__
            n_named += 1
        except cm.OtherSplitError as e:
            assert "another split" in str(e)
    assert n_named > 100


def test_damaged_is_not_said_when_memory_runs_out(small, tmp_path, monkeypatch):
    """Deleting a good shard would not help then."""
    def _full(*args):
        raise pa.ArrowMemoryError("out of memory")
    monkeypatch.setattr(cm, "read_zones", _full)
    with pytest.raises(pa.ArrowMemoryError):
        job.read_shard(tmp_path / "shard_00001.parquet", "h")


# --- zones.parquet (step 1.10) -----------------------------------------------------------------------------------

def frame(world):
    df = pd.DataFrame(world.expected)
    return df.assign(rca_dice=df["rca_dice"].astype("float64"))


@pytest.mark.parametrize("seed", [6112, *EXTRA])
def test_parquet_equals_a_file_from_write_table(go, tmp_path, seed):
    plan = {"usable": 6, "rca_missing_or_invalid": 5, "low_quality": 3, "heart_empty_or_not_given": 2}
    world = build_world(tmp_path / "in", seed, plan)
    m, _ = go(world, shard_size=1)                              # one film per shard: some hold only an empty RCA
    h = split_hash(read_table("split", world.split))
    want = write_table("zones", frame(world), tmp_path / "want.parquet", split_hash=h)
    got = zones_file(tmp_path)
    assert pq.read_schema(got).equals(pq.read_schema(want), check_metadata=True)
    assert pq.read_table(got).equals(pq.read_table(want))
    assert read_metadata(got) == read_metadata(want) == {"cxr.contract": "C07", "cxr.version": "1.0",
                                                         "cxr.split_hash": h}
    pd.testing.assert_frame_equal(read_table("zones", got), read_table("zones", want))
    assert pq.ParquetFile(got).num_row_groups == m["n_shards"] == 16
    assert {pq.ParquetFile(got).metadata.row_group(i).num_rows for i in range(16)} == {9}


def test_parquet_refuses_a_film_that_is_in_two_shards(go, small, tmp_path):
    go(small, shard_size=8)
    a, b = (tmp_path / f"out/shards/shard_0000{i}.parquet" for i in (0, 1))
    h = split_hash(read_table("split", small.split))
    two = pd.concat([cm.read_zones(b, h), cm.read_zones(a, h).iloc[:9]], ignore_index=True)
    write_table("zones", two, b, split_hash=h)
    zones_file(tmp_path).unlink()
    message, _ = go(small, error=ValueError, shard_size=8)
    assert "1 films are in two shards" in message and not zones_file(tmp_path).exists()


@pytest.mark.parametrize("other", ["another split", None])
def test_parquet_refuses_another_split_hash(go, small, tmp_path, other):
    go(small, shard_size=8)
    h = split_hash(read_table("split", small.split))
    shard = tmp_path / "out/shards/shard_00001.parquet"
    for path in (zones_file(tmp_path), shard):
        write_table("zones", cm.read_zones(path, h), path, split_hash=other)
        with pytest.raises(ValueError, match="another split"):
            cm.read_zones(path, h)
    message, _ = go(small, error=ValueError, shard_size=8)
    assert "another split" in message


# --- coverage and all counts (step 1.11) -------------------------------------------------------------------------

def test_planted_numbers_are_printed(go, world, tmp_path):
    m, text = go(world, workers=2)
    got, want = printed(text), world.counts
    assert {k: got.get(k) for k in want} == {k: str(v) for k, v in want.items()}
    assert got["size_check"] == "pass" and got["chexmask_sha256"] == "not checked"
    assert got["share_usable"] == "0.2417 (bar 0.95: not reached)" and got["share_has_zones"] == "0.45"
    assert m["n_usable"] + sum(m["reasons"].values()) == m["n_frontal"] == 120
    pd.testing.assert_frame_equal(read_table("zones", zones_file(tmp_path)).assign(bbox=lambda d: d["bbox"].map(list)),
                                  frame(world).astype({"mask_rle": "str"}), check_dtype=False)


def test_planted_coverage_above_the_bar(go, tmp_path):
    world = build_world(tmp_path / "in", 6108, {"usable": 19, "low_quality": 1})
    _, text = go(world)
    assert printed(text)["share_usable"] == "0.95 (bar 0.95: reached)"


def test_planted_sum_that_is_wrong_stops(go, small, tmp_path, monkeypatch):
    real = cm.make_shard
    monkeypatch.setattr(cm, "make_shard", lambda x: (r := real(x)) | {"reasons": r["reasons"] | {"rle_malformed": 0}})
    message, _ = go(small, error=RuntimeError)
    assert "do not add up" in message and not zones_file(tmp_path).exists()


def test_planted_sizes_that_do_not_fit_stop_before_a_mask_is_read(go, tmp_path, monkeypatch):
    world = build_world(tmp_path / "in", 6108, {"usable": 9, "shape_mismatch": 4})
    monkeypatch.setattr(cm, "make_shard", None)
    monkeypatch.setattr(cm, "read_row", None)
    message, text = go(world, error=job.SizeCheckError, settings={"max_misfit": 0.05})
    got = printed(text)
    assert got["size_check"] == "stop" and got["n_fit_exchanged"] == "2" and got["n_square"] == "7"
    assert not (tmp_path / "out/shards").exists() and "0.05" in message
    _, metrics = last_record(tmp_path)
    assert metrics["size_check"]["n_fit"] == 3 and metrics["error"] == "SizeCheckError"


def test_planted_square_films_give_no_information_and_go_on(go, tmp_path):
    world = build_world(tmp_path / "in", 6108, {"usable": 5, "low_quality": 2}, square=True)
    m, text = go(world)
    assert printed(text)["size_check"] == "no information" and m["n_usable"] == 5


def test_planted_no_film_with_zones_stops(go, tmp_path):
    world = build_world(tmp_path / "in", 6108, {"rle_malformed": 3, "mask_missing": 2})
    message, _ = go(world, error=RuntimeError)
    assert "no film has zones" in message and not zones_file(tmp_path).exists()


def halved(m):
    ys, xs = np.nonzero(m)
    return rect((75, 65), ys.min() // 2, (ys.max() + 1) // 2, xs.min() // 2, (xs.max() + 1) // 2)


@pytest.mark.parametrize("size", ["same", "half", "double"])
def test_planted_film_worked_out_by_hand(go, tmp_path, size):
    """From the CheXmask file to C07: the right lung is larger than the left one, so exchanged sides are noticed."""
    m = hand_masks()
    if size == "half":
        m = {k: halved(v) for k, v in m.items()}
    if size == "double":
        m = {k: v.repeat(2, axis=0).repeat(2, axis=1) for k, v in m.items()}
    world, name = hand_world(tmp_path / "in", m["heart"].shape, m)
    metrics, _ = go(world)
    got = read_table("zones", zones_file(tmp_path))
    assert set(got["dicom_id"]) == {name} and list(got["zone"]) == list(ZONES)
    assert {z: (a, list(b)) for z, a, b in zip(got["zone"], got["area_px"], got["bbox"], strict=True)} == HAND_ZONES
    assert got["quality_ok"].all() and metrics["notes"]["n_resampled"] == (size != "same")


def test_planted_film_gives_the_known_descriptors_of_t2a1(go, tmp_path):
    """Worked out by hand from the rectangles: lungs 120 and 60 rows high, columns 8-57 and 80-119, heart 50-89."""
    world, name = hand_world(tmp_path / "in")
    go(world)
    images = read_table("images", world.images)
    d = descriptors_from_zones(read_table("zones", zones_file(tmp_path)), images[images["dicom_id"] == name]).iloc[0]
    thorax = 120 - 8
    assert d["reason"] is None or pd.isna(d["reason"])
    assert d["g_insp"] == pytest.approx((120 + 60) / 2 / thorax)
    assert d["g_rot"] == pytest.approx((70 - (58 + 80) / 2) / thorax)
    assert d["lung_ratio"] == pytest.approx(50 / 40) and d["rca"] == pytest.approx(0.83)
    assert d["lung_area"] == pytest.approx((6000 + 2400) / (150 * 130))


# --- configs (step 1.12) -----------------------------------------------------------------------------------------

def test_configs_real_values():
    cfg = job.load_config(REAL_CONFIG, job.ZoneConfig)
    assert (cfg.run_type, cfg.id_prefix, cfg.id_suffix, cfg.include_test) == ("real", "mimic:", "", False)
    assert cfg.settings.model_dump() == {"rca_min": 0.7, "cp_fraction": 0.15, "shape_tolerance": 0.01,
                                         "max_misfit": 0.05, "coverage_bar": 0.95}
    assert cfg.columns.model_dump() == {"id": "dicom_id", "right_lung": "Right Lung", "left_lung": "Left Lung",
                                        "heart": "Heart", "height": "Height", "width": "Width",
                                        "rca": "Dice RCA (Mean)"}
    assert (cfg.shard_size, cfg.workers, cfg.seed) == (1000, 8, 0)
    assert cfg.chexmask_sha256.startswith("3700b5502e47") and len(cfg.chexmask_sha256) == 64
    assert cfg.out == yaml.safe_load((ROOT / "configs/shared/acquisition.yaml").read_text())["zones"]


@pytest.mark.parametrize("name", ["chexmask_zones", "chexmask_zones_synthetic"])
def test_configs_write_only_where_git_ignores_it(name):
    cfg = job.load_config(ROOT / f"configs/shared/{name}.yaml", job.ZoneConfig)
    for path in (cfg.out, cfg.shard_dir + "/shard_00000.parquet", cfg.shard_dir + "/shard_00000.json",
                 cfg.shard_dir + "/" + LIST, cfg.runs_dir + "/registry.csv"):
        assert not path.startswith("runs/")
        done = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
        assert done.returncode == 0 and not subprocess.run(["git", "ls-files", path], cwd=ROOT, capture_output=True,
                                                           text=True).stdout


@pytest.mark.parametrize("changes", [{"cp_fraction": 0}, {"cp_fraction": 1 / 3}, {"rca_min": 1.1}, {"unknown": 1},
                                     {"max_misfit": -0.1}])
def test_configs_refuse_values_that_make_no_sense(go, world, changes):
    go(world, error=ValidationError, settings=changes)


@pytest.mark.parametrize("name", ["rca_min", "cp_fraction", "shape_tolerance", "max_misfit", "coverage_bar"])
def test_configs_have_no_hidden_threshold(name):
    """A threshold that is missing in the config is an error, not a default."""
    cfg = yaml.safe_load(REAL_CONFIG.read_text())
    del cfg["settings"][name]
    with pytest.raises(ValidationError, match=name):
        job.ZoneConfig.model_validate(cfg)


def test_configs_a_missing_column_is_named(go, world):
    message, _ = go(world, error=cm.ChexmaskError, columns={"heart": "Herz"})
    assert "Herz" in message


# --- second round: new variations (step 1.14) ---------------------------------------------------------------------

def test_round2_wide_films_other_numbers_and_a_windows_file(go, tmp_path):
    """Films wider than tall, other planted numbers, ids with a suffix, Windows line endings, no last line ending."""
    plan = dict(zip(PLAN, [31, 4, 1, 5, 2, 8, 7, 12, 3, 9, 6, 14, 11, 10], strict=True))
    world = build_world(tmp_path / "in", 6131, plan, prefix="fx:", suffix=".png", landscape=True, nl="\r\n",
                        last_ending=False)
    m, text = go(world, shard_size=7, workers=2)
    got, want = printed(text), world.counts
    assert {k: got.get(k) for k in want} == {k: str(v) for k, v in want.items()}
    assert m["n_shards"] == 14                     # 123 films, 27 of them without a mask to read: 96 in shards of 7
    pd.testing.assert_frame_equal(read_table("zones", zones_file(tmp_path)).assign(bbox=lambda d: d["bbox"].map(list)),
                                  frame(world).astype({"mask_rle": "str"}), check_dtype=False)


def test_round2_exchanged_columns_in_the_config_are_visible_in_the_counts(go, tmp_path):
    """If a config names the left lung as the right one, nothing fails, but every film counts as mirrored."""
    world = build_world(tmp_path / "in", 6134, {"usable": 12})
    right, _ = go(world)
    wrong, _ = go(world, columns={"right_lung": "Left Lung", "left_lung": "Right Lung"},
                  shard_dir=str(tmp_path / "out/other"), out=str(tmp_path / "out/other.parquet"))
    assert (right["notes"]["n_mirrored"], wrong["notes"]["n_mirrored"]) == (0, 12)


def test_round2_a_large_film_worked_out_by_hand(go, tmp_path):
    """The film worked out by hand, 20 times as large: 3000 x 2600 pixels, every area 400 times as large."""
    world, name = hand_world(tmp_path / "in", (3000, 2600),
                             {k: v.repeat(20, axis=0).repeat(20, axis=1) for k, v in hand_masks().items()})
    images = read_table("images", world.images)
    images.loc[images["dicom_id"] == name, ["rows", "cols"]] = (3000, 2600)
    write_table("images", images, world.images)
    go(world)
    got = read_table("zones", zones_file(tmp_path))
    want = {z: (400 * a, [20 * x0, 20 * y0, 20 * x1 + 19, 20 * y1 + 19])
            for z, (a, (x0, y0, x1, y1)) in HAND_ZONES.items()}
    assert {z: (a, list(b)) for z, a, b in zip(got["zone"], got["area_px"], got["bbox"], strict=True)} == want
