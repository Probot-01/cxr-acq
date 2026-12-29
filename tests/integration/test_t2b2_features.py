"""scripts/t2b2_features.py from start to end, on invented films and with a stand-in encoder (T2.B2). Every file goes
to a temporary folder.

Fixed seeds: 6258 to 6260, 6262, 6265 to 6267, 6275 to 6278. More seeds: FEATURE_TEST_SEEDS="6291 6292". Most runs read
the films in threads instead of worker processes, to save memory and time; the tests about workers use real processes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from cxr.paper2.temporal_probe import FeatureStore
from cxr.shared import feature_files as FF
from cxr.shared import features as F
from cxr.shared.contracts import get_contract
from cxr.shared.io import TestLockError, read_metadata, read_table
from tests import synthetic_features as S
from tests.synthetic_zones import ZONES

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t2b2_features as job  # noqa: E402

ID = re.compile(r"z[qps]\d")                               # the invented ids; they may only be in Parquet files
EXTRA = [int(s) for s in os.environ.get("FEATURE_TEST_SEEDS", "").replace(",", " ").split()]
OUT = Path("data/interim/out")                             # below the temporary folder of the test
PROBLEMS = {k: n for k, n in S.WORLD.items() if k != "ok"}
N = sum(S.WORLD.values())                                  # 40 films, 14 of them with an image problem


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """For tests that change nothing in it."""
    return S.build_world(tmp_path_factory.mktemp("world"), 6265)


@pytest.fixture
def go(tmp_path, monkeypatch, capsys, caplog):
    """go(world, **changes) runs the script in a temporary folder and returns its metrics, or with ``error`` the message
    of this error. No output, log, traceback, note or run record may hold an invented id.

    ``go.pools`` lists the pools that were started, ``go.models`` the encoders that were loaded, ``go.text`` is the
    printed text of the last run.
    """
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO)
    processes, state = FF.worker_pool, SimpleNamespace(pools=[], models=[], text="", real_pool=False)

    def pool(workers):
        state.pools.append(workers)
        return processes(workers) if state.real_pool else ThreadPoolExecutor(3)
    monkeypatch.setattr(FF, "worker_pool", pool)

    def load(spec):
        state.models.append(S.stand_in(batch_effect=state.batch_effect))
        return state.models[-1]

    def run(world, error=None, real_pool=False, batch_effect=False, out=OUT, loaders=None, **changes):
        state.real_pool, state.batch_effect = real_pool, batch_effect
        cfg = world.config(tmp_path / "run.yaml", out, **changes)
        trace = ""
        if error is None:
            result = job.main(cfg, *(loaders or (load, S.stand_in_processor)))
        else:
            with pytest.raises(error) as e:
                job.main(cfg, *(loaders or (load, S.stand_in_processor)))
            result, trace = str(e.value), "".join(traceback.format_exception(e.value))
        printed = capsys.readouterr()
        state.text = printed.out
        files = [p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.suffix in (".json", ".csv", ".yaml")]
        for text in (printed.out, printed.err, caplog.text, trace, str(result), *files):
            assert not ID.search(text)
        return result
    state.run = run
    return state


def record(folder=OUT) -> tuple[dict, dict]:
    """The last run: its line in registry.csv, and its metrics.json."""
    row = pd.read_csv(folder / "runs/registry.csv", keep_default_na=False).iloc[-1].to_dict()
    return row, json.loads(Path(row["metrics_path"]).read_text())


# ---------------------------------------------------------------------------------------------
# 2.5 refusals (R1, R20, guardrails)
# ---------------------------------------------------------------------------------------------

def test_refusals_open_prefix(go, world, tmp_path):
    for run_type, prefix in (("open", "mimic:"), ("open", "syn:"), ("real", "syn:"), ("synthetic", "nih:")):
        go.run(world, ValidationError, run_type=run_type, id_prefix=prefix)
    text = go.run(world, ValueError, run_type="open", id_prefix="nih:", loaders=(job.load_encoder, job.load_processor))
    assert "id prefix" in text and "nih:" in text                                    # the ids in C01 start with syn:
    assert not go.pools and not go.models and not OUT.exists()


def test_refusals_synthetic_into_processed(go, world):
    for key, path in (("index", "data/processed/x/features_index.parquet"), ("shard_dir", "data/processed/x/shards"),
                      ("side", "data/processed/side.parquet"), ("runs_dir", "data/processed/runs")):
        assert key in go.run(world, ValueError, **{key: path})
    for key, path in (("runs_dir", "runs"), ("shard_dir", "runs/x"), ("index", "data/processed/devrun_nih/x.parquet")):
        assert key in go.run(world, ValueError, **{key: path})
    assert not Path("data").exists() and not Path("runs").exists()


def test_refusals_real_and_open_runs_write_to_ignored_folders_only(go, world):
    good = {"run_type": "open", "id_prefix": "nih:", "loaders": (job.load_encoder, job.load_processor)}
    for key, path in (("index", "reports/x.parquet"), ("shard_dir", "elsewhere/shards"), ("side", "side.parquet"),
                      ("runs_dir", "data/runs"), ("runs_dir", "data/processed/runs")):
        assert key in go.run(world, ValueError, **good, **{key: path})


def test_refusals_stand_in_in_an_open_run(go, world):
    for run_type, prefix in (("open", "nih:"), ("real", "mimic:")):
        for loaders in ((S.stand_in, job.load_processor), (job.load_encoder, S.stand_in_processor)):
            assert "stand-in" in go.run(world, ValueError, run_type=run_type, id_prefix=prefix, loaders=loaders)
    assert not OUT.exists()


@pytest.fixture(scope="module")
def mimic_like(tmp_path_factory):
    """Invented films whose ids start with mimic:, for the checks of a real run."""
    return S.build_world(tmp_path_factory.mktemp("mimic"), 6265, prefix="mimic:", plan={"ok": 2}, n_test=2)


def real_run(go, world, commit, monkeypatch) -> str:
    """A real run with an empty image folder. It gets to the image check only if the commit is accepted."""
    monkeypatch.setattr(job, "git_commit", lambda: commit)
    Path("empty").mkdir(exist_ok=True)
    return go.run(world, Exception, run_type="real", id_prefix="mimic:", images_root="empty",
                  loaders=(job.load_encoder, job.load_processor))


def test_refusals_real_run_from_a_changed_commit(go, mimic_like, monkeypatch):
    assert "commit" in real_run(go, mimic_like, "a1b2c3d-dirty", monkeypatch)
    assert not OUT.exists()
    text = real_run(go, mimic_like, "a1b2c3d", monkeypatch)
    assert "commit" not in text and "2 of 2" in text                                 # a clean commit gets further


def test_refusals_real_run_without_a_commit(go, mimic_like, monkeypatch):
    assert "commit" in real_run(go, mimic_like, "nogit", monkeypatch)
    assert not OUT.exists()


def test_refusals_output_is_an_input(go, world):
    folder = world.folder
    for key, path in (("index", world.zones), ("side", world.images), ("shard_dir", folder), ("index", folder),
                      ("shard_dir", world.xrays), ("runs_dir", folder), ("side", world.encoder)):
        assert key in go.run(world, ValueError, **{key: str(path)})
    assert "side" in go.run(world, ValueError, side=str(OUT / "features/features_index.parquet"))    # one file for two


@pytest.mark.parametrize("run_type, prefix", [("open", "nih:"), ("real", "mimic:")])
def test_refusals_open_and_real_run_without_transformers(go, tmp_path, monkeypatch, run_type, prefix):
    """The state on GitHub, where the extra "encoder" is not installed. The run stops before a worker starts, and leaves
    no fixed.json with "not installed", which would stop the next run too."""
    world = S.build_world(tmp_path / "in", 6297, prefix=prefix, plan={"ok": 3}, n_test=1)
    real, gone = FF.metadata.version, ["transformers"]

    def version(name):
        if name in gone:
            raise FF.metadata.PackageNotFoundError(name)
        return "0.8.0" if name == "safetensors" else real(name)                      # GitHub does not have it either
    monkeypatch.setattr(FF.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "transformers", None)                           # an import of it fails
    monkeypatch.setattr(job, "git_commit", lambda: "a1b2c3d")
    text = go.run(world, Exception, run_type=run_type, id_prefix=prefix, max_image_problems=1.0,
                  loaders=(job.load_encoder, job.load_processor))
    assert "not installed: transformers" in text and "extra encoder" in text
    assert not go.pools and not SHARDS.exists() and record()[0]["status"] == "failed"


def test_refusals_changed_processor_file_before_a_worker_starts(go, tmp_path):
    world = S.build_world(tmp_path / "in", 6265, plan={"ok": 2}, n_test=0)
    path = world.encoder / "preprocessor_config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"disable_grouping": None}))
    assert "preprocessor_config.json" in go.run(world, ValueError)
    assert not go.pools and not go.models


# ---------------------------------------------------------------------------------------------
# 2.5 limit for image problems (R11)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [6266, *EXTRA])
def test_limit_just_below_and_above(go, tmp_path, seed):
    world = S.build_world(tmp_path / "in", seed)
    share = PROBLEMS["missing"] / N
    text = go.run(world, job.ImageLimitError, max_image_problems=share - 1e-6)
    assert "2 of 40" in text and not go.models                                       # before the model is loaded
    assert "2 of 40" not in go.run(world, job.ImageLimitError, max_image_problems=share)       # stops later
    assert len(go.models) == 1
    share = sum(PROBLEMS.values()) / N
    assert "14 of 40" in go.run(world, job.ImageLimitError, max_image_problems=share - 1e-6, out=Path("b"))
    assert go.run(world, max_image_problems=share, out=Path("c"))["films_by_reason"] == PROBLEMS


def test_limit_during_the_run(go, world):
    """All four reasons count, as a share of all films of the run. The run stops after the shard that is too much."""
    seen, sizes = 0, []
    for i, film in enumerate(world.used()):
        seen += film.reason is not None
        if i % 10 == 9:
            sizes.append(seen)
    limit = (sizes[2] - 0.5) / N
    assert sizes[1] < sizes[2] - 0.5
    text = go.run(world, job.ImageLimitError, shard_size=10, max_image_problems=limit)
    assert f"{sizes[2]} of 40" in text
    assert len(list((OUT / "features/shards").glob("shard_*.npy"))) == 3


def test_limit_wrong_folder_before_the_model(go, world, tmp_path):
    (tmp_path / "empty").mkdir()
    text = go.run(world, job.ImageLimitError, images_root=str(tmp_path / "empty"))
    assert "40 of 40" in text and not go.models and not go.pools


# ---------------------------------------------------------------------------------------------
# 2.5 run record (R20)
# ---------------------------------------------------------------------------------------------

def test_record_registry_unchanged(go, world):
    registry = ROOT / "runs/registry.csv"
    before = hashlib.sha256(registry.read_bytes()).hexdigest() if registry.exists() else None
    go.run(world)
    assert before == (hashlib.sha256(registry.read_bytes()).hexdigest() if registry.exists() else None)
    assert not Path("runs").exists() and (OUT / "runs/registry.csv").exists()


def test_record_has_the_hash(go, world):
    m = go.run(world)
    row, metrics = record()
    assert re.fullmatch("[0-9a-f]{64}", m["feature_cache_hash"])
    assert row["feature_cache_hash"] == metrics["feature_cache_hash"] == m["feature_cache_hash"]
    assert (row["status"], row["split_hash"]) == ("ok", world.split_hash())
    assert metrics["n_films"] == N and metrics["seconds"]["total"] > 0
    assert m["feature_cache_hash"] in go.text


def test_record_of_a_failed_run(go, world):
    go.run(world, job.ImageLimitError, max_image_problems=0.0)
    row, metrics = record()
    assert (row["status"], row["feature_cache_hash"], metrics["error"]) == ("failed", "", "ImageLimitError")
    assert metrics["n_films"] == N


def test_no_id_in_output_log_or_record(go, world, tmp_path):
    """``go`` looks for ids after every run. Here are errors that arise far inside, also in a worker process."""
    go.run(world, real_pool=True)
    rows = world.zone_rows()
    at = next(i for i, area in enumerate(rows["area_px"]) if area)
    rows.loc[at, "area_px"] += 1                                                     # does not fit the mask
    bad = world.write_zones(rows, path=tmp_path / "bad.parquet")
    for real_pool in (True, False):
        assert "area_px" in go.run(world, ValueError, zones=str(bad), real_pool=real_pool, out=Path(f"b{real_pool}"))
    rows = world.zone_rows()
    rows.loc[at, "mask_rle"] = "no numbers"
    bad = world.write_zones(rows, path=tmp_path / "text.parquet")
    go.run(world, ValueError, zones=str(bad), out=Path("c"))
    with_test = world.write_zones(with_test=True, path=tmp_path / "test.parquet")
    assert "6 test films" in go.run(world, ValueError, zones=str(with_test), out=Path("d"))
    assert "2 of 40" in go.run(world, job.ImageLimitError, max_image_problems=0.01, out=Path("e"))     # files missing
    assert "14 of 40" in go.run(world, job.ImageLimitError, max_image_problems=0.34, shard_size=40, out=Path("f"))


# ---------------------------------------------------------------------------------------------
# 2.6 C08 from start to end (R11 to R14)
# ---------------------------------------------------------------------------------------------

INDEX, SHARDS = OUT / "features/features_index.parquet", OUT / "features/shards"
SIDE = OUT / "features/zone_visibility.parquet"


@pytest.fixture(params=[6258, *EXTRA])
def seeded(request, tmp_path):
    return S.build_world(tmp_path / "in", request.param)


@pytest.mark.parametrize("seed", [6262, *EXTRA])
def test_c08_feature_store_returns_every_row(go, tmp_path, seed):
    world = S.build_world(tmp_path / "in", seed)
    go.run(world, shard_size=15)
    index = read_table("features_index", INDEX)
    assert read_metadata(INDEX)["cxr.split_hash"] == world.split_hash()
    store = FeatureStore(index, SHARDS)                                              # Saad's reader, unchanged
    rows = world.expected()
    rows += [("syn:zq0", "CS", None, "no such film")]
    got, found = store.get([r[0] for r in rows], [r[1] for r in rows])
    assert found.tolist() == [reason is None for *_, reason in rows]
    assert got.shape == (len(rows), 1536) and not got[~found].any()
    made = {f.dicom_id: world.vectors(f, slot=i % 15 % 4) for i, f in enumerate(world.used()) if not f.reason}
    want = np.stack([made[name][zone] for name, zone, _, reason in rows if not reason])
    assert np.allclose(got[found], want, rtol=6e-4, atol=2e-6)                       # half a step of float16
    assert len(np.unique(got[found][:, S.GREY])) > 0.8 * found.sum()                 # so an exchange would be noticed


def test_c08_no_row_without_a_feature(go, seeded):
    m = go.run(seeded, shard_size=15)
    index = read_table("features_index", INDEX)
    want = [(name, zone) for name, zone, _, reason in seeded.expected() if reason is None]
    assert list(zip(index["dicom_id"], index["zone"], strict=True)) == want          # this order, and nothing else
    shards = {p.name: np.load(p) for p in sorted(SHARDS.glob("*.npy"))}
    assert list(shards) == [f"shard_{i:05d}.npy" for i in range(3)] == index["shard"].drop_duplicates().tolist()
    for name, values in shards.items():
        assert values.dtype == np.float16 and values.shape[1] == 1536
        assert index.loc[index["shard"] == name, "row"].tolist() == list(range(len(values)))
        assert values.any(axis=1).all() and not (values[:, :768] == values[:, 768:]).all(axis=1).any()
    assert sum(map(len, shards.values())) == len(want) == m["n_zones_with_feature"]


def test_c08_low_quality_zones_have_features(go, world):
    go.run(world)
    index = read_table("features_index", INDEX)
    low = [f for f in world.used() if f.reason is None and (f.rca is None or f.rca < 0.7)]
    assert len(low) > 2 and {f.dicom_id for f in low} <= set(index["dicom_id"])


def test_c08_planted_counts(go, seeded):
    m = go.run(seeded)
    planted = seeded.counts()
    assert {k: m[k] for k in planted} == planted
    assert m["films_by_reason"] == PROBLEMS and m["n_image_files_missing"] == PROBLEMS["missing"]
    for k in ("n_films", "n_films_with_feature", "n_zones_with_feature", "n_frontal_without_rows"):
        assert f"\n{k}: {planted[k]}\n" in go.text
    zones = go.text.split("zones_by_reason:\n")[1].splitlines()[:6]
    assert [x.strip() for x in zones] == [f"{k}: {n}" for k, n in planted["zones_by_reason"].items()]
    levels = [0.1, 0.25, 0.5, 0.75, 1.0]
    for zone in ZONES:
        share = [v for _, z, v, _ in seeded.expected() if z == zone and v is not None]
        assert m["zones_below_share"][zone] == {str(x): sum(v < x for v in share) for x in levels}
    assert sum(sum(v.values()) for v in m["zones_below_share"].values()) > 50


def test_c08_header_fields(go, world):
    m = go.run(world, shard_size=15)
    header = json.loads((SHARDS / "header.json").read_text())
    contract = json.loads((ROOT / "contracts/C08_features_index.schema.json").read_text())["header"]
    assert get_contract("features_index").header == contract
    assert (header["dim"], header["dtype"]) == (contract["dim"], contract["dtype"])
    assert all(header[k] for k in contract["required_fields"])
    fixed = json.loads((SHARDS / "fixed.json").read_text())
    assert {k: header[k] for k in fixed} == fixed and fixed["split_hash"] == world.split_hash()
    assert fixed["deterministic"] == F.fix_calculation() and fixed["shard_size"] == 15
    row, metrics = record()
    assert header["feature_cache_hash"] == row["feature_cache_hash"] == metrics["feature_cache_hash"]
    assert header["feature_cache_hash_non_test"] == header["feature_cache_hash"] == m["feature_cache_hash"]
    assert (header["n_films"], header["n_rows"], header["includes_test"]) == (N, m["n_zones_with_feature"], False)
    sha = hashlib.sha256(world.zones.read_bytes()).hexdigest()
    assert header["zones_files"] == [sha]
    assert header["index_sha256"] == hashlib.sha256(INDEX.read_bytes()).hexdigest()
    assert [s["name"] for s in header["shards"]] == [f"shard_{i:05d}.npy" for i in range(3)]
    assert [s["n_films"] for s in header["shards"]] == [15, 15, 10]
    for shard in header["shards"]:
        assert shard["sha256"] == hashlib.sha256((SHARDS / shard["name"]).read_bytes()).hexdigest()
        assert shard["group"] == "non-test" and shard["gpu"] == "none" and shard["cpu"] and shard["zones_sha256"] == sha
    assert {"python", "torchvision", "workers", "git_commit"} <= header["recorded"].keys()
    assert not {"python", "torchvision", "workers", "git_commit"} & fixed.keys()


@pytest.mark.parametrize("batch_size", [4, 7])
def test_c08_shard_alone_has_the_same_bytes(go, tmp_path, batch_size):
    """The tokens of this stand-in depend on all films of the batch, so another batch would give other numbers."""
    world = S.build_world(tmp_path / "in", 6262)
    go.run(world, shard_size=15, batch_effect=True, encoder={"batch_size": batch_size})
    n_batches = 2 * -(-15 // batch_size) + -(-10 // batch_size)
    assert go.models[0].batches == [batch_size] * n_batches
    table = FF.check_zone_table(world.zones, world.split_hash(), {f.dicom_id for f in world.used()}, ())
    spec = S.encoder_spec(batch_size=batch_size)
    films = [FF.Film(f.dicom_id, world.xrays / f.path, f.rows, f.cols) for f in world.used()]
    with ThreadPoolExecutor(2) as pool:
        for i in (2, 1, 0):
            blank = F.to_pixels(F.blank_image(518), spec, S.StandInProcessor())
            tools = job.Tools(spec, S.stand_in(batch_effect=True), blank, lambda film: pool.submit(
                job.read_film, film, spec.model_dump_json(), S.stand_in_processor), 2 * batch_size)
            made = job.shard_values(films[15 * i:15 * i + 15], table, tools)
            stored = np.load(SHARDS / f"shard_{i:05d}.npy")
            assert made.values.tobytes() == stored.tobytes(), i
            wide = job.shard_values(films[15 * i:15 * i + 15], table, tools, half=False).values
            assert wide.dtype == np.float32 and F.to_float16(wide).tobytes() == stored.tobytes()
            assert (stored[:, [S.GREY, 768 + S.GREY]] > 0.05).all()                  # the blank image has about 0


def test_c08_side_table_is_complete_and_ignored(go, seeded):
    go.run(seeded, shard_size=15)
    side, want = pd.read_parquet(SIDE), seeded.expected()
    assert side.columns.tolist() == ["dicom_id", "zone", "visible_share", "reason"] and len(side) == 9 * N
    assert list(zip(side["dicom_id"], side["zone"], strict=True)) == [r[:2] for r in want]
    assert [None if pd.isna(r) else r for r in side["reason"]] == [r[3] for r in want]
    for got, (*_, share, _) in zip(side["visible_share"], want, strict=True):
        assert pd.isna(got) if share is None else abs(got - share) < 1e-8 and (got == 1) == (share == 1)
    plain = yaml.safe_load(S.CONFIG.read_text(encoding="ascii"))
    for key in ("index", "side", "shard_dir", "runs_dir"):
        path = plain[key] + ("/x.parquet" if key.endswith("dir") else "")
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, key


# ---------------------------------------------------------------------------------------------
# 2.7 resuming (R15)
# ---------------------------------------------------------------------------------------------

def made(out=OUT) -> dict[str, str]:
    """SHA-256 of all shards, the index and the side table, and the feature-cache hash."""
    folder = out / "features"
    files = [*sorted((folder / "shards").glob("*.npy")), folder / INDEX.name, folder / SIDE.name]
    header = json.loads((folder / "shards/header.json").read_text())
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files} | {
        "hash": header["feature_cache_hash"]}


def n_batches(go) -> int:
    """Batches of the encoder that was loaded last."""
    return len(go.models[-1].batches)


def stop_at(monkeypatch, name: str, call: int, module=job):
    """The run is stopped by hand at the n-th call of a function."""
    real, calls = getattr(module, name), []

    def stopped(*args, **more):
        calls.append(1)
        if len(calls) == call:
            raise KeyboardInterrupt
        return real(*args, **more)
    monkeypatch.setattr(module, name, stopped)
    return calls


@pytest.fixture(params=[6259, *EXTRA])
def own(request, tmp_path):
    """A dataset that the test may change."""
    return S.build_world(tmp_path / "in", request.param)


def test_resume_after_one_shard(go, own, monkeypatch):
    go.run(own, shard_size=15, out=Path("whole"))
    with monkeypatch.context() as patch:
        stop_at(patch, "make_shard", 2)
        go.run(own, KeyboardInterrupt, shard_size=15)
    assert record()[0]["status"] == "failed" and [p.name for p in SHARDS.glob("*.npy")] == ["shard_00000.npy"]
    m = go.run(own, shard_size=15)
    assert (m["n_shards"], m["n_shards_done_before"], m["n_shards_made_again"]) == (3, 1, 0)
    assert n_batches(go) == 4 + 3 and made() == made(Path("whole"))
    n = len(go.models)
    assert go.run(own, shard_size=15)["n_shards_done_before"] == 3                   # nothing left to do
    assert len(go.models) == n and made() == made(Path("whole"))


def test_resume_stop_between_shard_and_note(go, tmp_path, monkeypatch):
    """A stop at every place where a file gets its name. No note may be there without its shard."""
    world = S.build_world(tmp_path / "in", 6259, plan={"ok": 3, "missing": 1}, n_test=0)
    small = {"shard_size": 2, "encoder": {"batch_size": 2}}
    go.run(world, out=Path("whole"), **small)
    for call in range(1, 12):
        out = Path(f"stop{call}")
        with monkeypatch.context() as patch:
            stop_at(patch, "replace", call, os)
            go.run(world, KeyboardInterrupt, out=out, **small)
        shards = out / "features/shards"
        for note in shards.glob("shard_*.json"):
            file = shards / json.loads(note.read_text())["name"]
            assert hashlib.sha256(file.read_bytes()).hexdigest() == json.loads(note.read_text())["sha256"]
        assert not (shards / "header.json").exists()
        assert go.run(world, out=out, **small)["n_shards_made_again"] == 0
        assert made(out) == made(Path("whole")) and not list(out.rglob("*.tmp")), call
    calls = stop_at(monkeypatch, "replace", 0, os)
    go.run(world, out=Path("last"), **small)
    assert len(calls) == 11                                                          # so every place was tried


@pytest.mark.parametrize("damage", ["deleted", "cut off", "table gone"])
def test_resume_deleted_shard(go, own, damage):
    go.run(own, shard_size=15)
    before, path = made(), SHARDS / "shard_00001.npy"
    if damage == "deleted":
        path.unlink()
    elif damage == "cut off":
        path.write_bytes(path.read_bytes()[:-100])
    else:
        path.with_suffix(".parquet").unlink()
    m = go.run(own, shard_size=15)
    assert (m["n_shards_done_before"], m["n_shards_made_again"], m["n_shards_late"]) == (2, 1, 0)
    assert n_batches(go) == 4 and made() == before
    assert "made again: 1, with the same SHA-256 as before" in go.text


def test_resume_cut_off_shard(go, own):
    go.run(own, shard_size=15)
    before = made()
    for name in ("shard_00000.npy", "shard_00002.npy"):
        (SHARDS / name).write_bytes(b"")
    assert go.run(own, shard_size=15)["n_shards_made_again"] == 2 and made() == before


def test_resume_other_bytes_stop(go, own):
    """A known shard that comes out differently stops the run, and the new file does not get the name."""
    go.run(own, shard_size=15)
    note = (SHARDS / "shard_00000.json").read_bytes()
    own.repair(next(f for f in own.used()[:15] if f.reason is None), seed=1)         # another picture of the same size
    (SHARDS / "shard_00000.npy").unlink()
    text = go.run(own, RuntimeError, shard_size=15)
    assert "shard_00000" in text and "not the same" in text
    assert not (SHARDS / "shard_00000.npy").exists() and (SHARDS / "shard_00000.json").read_bytes() == note
    assert not (SHARDS / "header.json").exists() and not list(SHARDS.glob("*.tmp"))


def test_resume_one_and_two_workers(go, own):
    for workers in (1, 2):                                                           # real worker processes
        go.run(own, shard_size=15, workers=workers, real_pool=True, out=Path(f"w{workers}"))
    go.run(own, shard_size=15, out=Path("thread"))
    assert made(Path("w1")) == made(Path("w2")) == made(Path("thread")) and go.pools == [1, 2, 2]


def test_resume_no_header_before_the_end(go, own, monkeypatch):
    seen, real = [], job.make_shard
    monkeypatch.setattr(job, "make_shard", lambda *a, **k: (seen.append(
        [p.exists() for p in (SHARDS / "header.json", INDEX, SIDE)]), real(*a, **k))[1])
    go.run(own, shard_size=15)
    assert seen == [[False] * 3] * 3


def test_resume_stops_at_the_limit_again(go, own):
    """The limit also counts finished shards, before the model is loaded."""
    go.run(own, job.ImageLimitError, shard_size=15, max_image_problems=0.34)
    n = len(go.models)
    done = {p.name for p in SHARDS.glob("*.npy")}
    assert "of 40" in go.run(own, job.ImageLimitError, shard_size=15, max_image_problems=0.34)
    assert len(go.models) == n == 1 and {p.name for p in SHARDS.glob("*.npy")} == done


def test_resume_changed_inputs_stop(go, own, tmp_path):
    """Finished shards must fit the C07 and C01 of today. Nothing is made again on its own."""
    go.run(own, shard_size=15)
    before = made()
    rows = own.zone_rows()
    at = next(i for i in range(9 * 20, len(rows)) if rows.loc[i, "area_px"])
    other = rows.copy()
    other.at[at, "mask_rle"], other.at[at, "bbox"], other.at[at, "area_px"] = "1 1", [0, 0, 0, 0], 1
    text = go.run(own, ValueError, shard_size=15, zones=str(own.write_zones(other, path=tmp_path / "a.parquet")))
    assert "1 finished shards" in text
    fewer = own.write_zones(rows.iloc[:9 * 30], path=tmp_path / "b.parquet")         # the third shard is left over
    assert "1 finished shards" in go.run(own, ValueError, shard_size=15, zones=str(fewer))
    assert made() == before
    better = own.write_zones(rows.assign(rca_dice=0.9, quality_ok=True), path=tmp_path / "c.parquet")
    assert go.run(own, shard_size=15, zones=str(better))["n_shards_done_before"] == 3        # this changes no feature
    assert made() == before


# ---------------------------------------------------------------------------------------------
# 2.7 late images (R15, P2, P3)
# ---------------------------------------------------------------------------------------------

@pytest.fixture(params=[6267, *EXTRA])
def late(request, tmp_path):
    return S.build_world(tmp_path / "in", request.param)


def problem(world, reason: str, first: int = 0, last: int = N) -> S.WorldFilm:
    return next(f for f in world.used()[first:last] if f.reason == reason)


def test_late_image_before_the_end(go, late, monkeypatch):
    with monkeypatch.context() as patch:
        stop_at(patch, "make_shard", 3)
        go.run(late, KeyboardInterrupt, shard_size=15)
    film = next(f for f in late.used()[:30] if f.reason)
    late.repair(film, seed=2)
    m = go.run(late, shard_size=15)
    assert (m["n_shards_done_before"], m["n_shards_late"], m["n_shards_made_again"]) == (1, 1, 0)
    assert m["n_rows_changed_in_late_shards"] == 0 and "hash changes" not in go.text
    assert m["films_by_reason"] == late.counts()["films_by_reason"]
    go.run(late, shard_size=15, out=Path("fresh"))
    assert made() == made(Path("fresh"))


def test_late_image_after_the_end(go, late):
    old = go.run(late, shard_size=15)["feature_cache_hash"]
    late.repair(problem(late, "missing"), seed=2)
    m = go.run(late, shard_size=15)
    assert m["n_shards_late"] == 1 and "hash changes" in go.text and m["feature_cache_hash"] != old
    assert m["feature_cache_hash"] in go.text
    go.run(late, shard_size=15, out=Path("fresh"))
    assert made() == made(Path("fresh"))
    assert go.run(late, shard_size=15)["n_shards_late"] == 0 and "hash changes" not in go.text


@pytest.mark.parametrize("reason", list(PROBLEMS))
def test_late_image_right_size(go, late, reason):
    """Every one of the four reasons is looked at again. An image that has another problem now is still a problem."""
    go.run(late)
    film = problem(late, reason)
    path = late.xrays / film.path
    path.write_bytes(b"still no image")
    assert go.run(late)["n_shards_late"] == 0
    late.repair(film, seed=3)
    m = go.run(late)
    assert m["n_shards_late"] == 1 and m["films_by_reason"] == PROBLEMS | {reason: PROBLEMS[reason] - 1}


def test_late_image_counts_changed_rows(go, late):
    go.run(late, shard_size=15)
    film = problem(late, "wrong_size")
    n = late.used().index(film) // 15
    late.repair(film, seed=3)
    others = [f for f in late.used()[15 * n:15 * n + 15] if f.reason is None and f is not film]
    late.repair(others[0], seed=4)                                                   # one other film has a new picture
    changed = sum(1 for name, _, _, reason in late.expected() if name == others[0].dicom_id and reason is None)
    m = go.run(late, shard_size=15)
    assert m["n_shards_late"] == 1 and m["n_rows_changed_in_late_shards"] == changed > 0
    assert f"n_rows_changed_in_late_shards: {changed}" in go.text


@pytest.mark.parametrize("gone", ["shard", "table"])
def test_late_image_in_a_damaged_shard(go, late, gone):
    """The shard of a late image is damaged too. It is still a late image, not a failed comparison."""
    go.run(late, shard_size=15)
    film = problem(late, "unreadable")
    path = SHARDS / f"shard_{late.used().index(film) // 15:05d}.{'npy' if gone == 'shard' else 'parquet'}"
    path.unlink()
    late.repair(film, seed=5)
    m = go.run(late, shard_size=15)
    assert (m["n_shards_late"], m["n_shards_made_again"], m["n_rows_changed_in_late_shards"]) == (1, 0, "not compared")
    go.run(late, shard_size=15, out=Path("fresh"))
    assert made() == made(Path("fresh"))


def test_late_image_stop_in_between(go, tmp_path, monkeypatch):
    """While a shard changes, nobody can read the old C08: the header goes first."""
    world = S.build_world(tmp_path / "in", 6267, plan={"ok": 3, "missing": 1}, n_test=0)
    small = {"shard_size": 2, "encoder": {"batch_size": 2}}
    first = {k: go.run(world, out=Path(f"s{k}"), **small)["feature_cache_hash"] for k in range(1, 7)}
    assert len(set(first.values())) == 1
    world.repair(problem(world, "missing"), seed=6)
    go.run(world, out=Path("fresh"), **small)
    for call in first:
        out = Path(f"s{call}")
        with monkeypatch.context() as patch:
            stop_at(patch, "replace", call, os)
            go.run(world, KeyboardInterrupt, out=out, **small)
        assert not (out / "features/shards/header.json").exists()
        m = go.run(world, out=out, **small)
        assert m["n_shards_made_again"] == 0 and made(out) == made(Path("fresh")), call


# ---------------------------------------------------------------------------------------------
# 2.8 test films at G-P4 (R17, P4)
# ---------------------------------------------------------------------------------------------

@pytest.fixture(params=[6260, *EXTRA])
def later(request, tmp_path, go, monkeypatch):
    """C08 without test films is complete, and a new C07 holds the test films too. ``later.run()`` adds them."""
    world = S.build_world(tmp_path / "in", request.param)
    first = go.run(world, shard_size=15)
    path = world.write_zones(with_test=True, path=tmp_path / "zones_gp4.parquet")
    monkeypatch.setenv("CXR_UNLOCK_TEST", "1")

    def run(error=None, **changes):
        return go.run(world, error, **({"shard_size": 15, "zones": str(path), "include_test": True} | changes))
    test_films = [f for f in world.used(with_test=True) if f.split == "test"]
    return SimpleNamespace(world=world, first=first, zones=path, run=run, films=test_films, before=made())


def header() -> dict:
    return json.loads((SHARDS / "header.json").read_text())


def other_shards(files: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in files.items() if k.startswith("shard_")}


def test_gp4_other_shards_keep_their_bytes(go, later):
    old_header, old_index = header(), read_table("features_index", INDEX)
    want = FeatureStore(old_index, SHARDS).get(old_index["dicom_id"], old_index["zone"])[0]
    times = {p.name: p.stat().st_mtime_ns for p in SHARDS.glob("shard_*")}
    m = later.run()
    assert go.pools and n_batches(go) == 2                                           # only the 6 test films
    assert {p.name: p.stat().st_mtime_ns for p in SHARDS.glob("shard_*")} == times
    assert set(made()) - set(later.before) == {"test_00000.npy"}
    index, new = read_table("features_index", INDEX), header()
    store = FeatureStore(index, SHARDS)
    got, found = store.get(old_index["dicom_id"], old_index["zone"])
    assert found.all() and np.array_equal(got, want)
    added = index[index["shard"] == "test_00000.npy"]
    test_ids = {f.dicom_id for f in later.films if f.reason is None}
    assert set(added["dicom_id"]) == test_ids and len(added) == 9 * len(test_ids)
    assert new["shards"][:3] == old_header["shards"] and new["shards"][3]["group"] == "test"
    assert new["includes_test"] and len(new["zones_files"]) == 2
    planted = later.world.counts(with_test=True)
    assert {k: m[k] for k in planted} == planted and m["n_films"] == N + S.N_TEST
    later.run()                                                                      # once more: nothing left to do
    assert header()["feature_cache_hash"] == new["feature_cache_hash"]


def test_gp4_changed_zone_stops(go, later, tmp_path):
    rows = later.world.zone_rows(with_test=True)
    ids = [f.dicom_id for f in later.world.used()]
    at = next(i for i in range(len(rows)) if rows.loc[i, "dicom_id"] == ids[20] and rows.loc[i, "area_px"])
    rows.at[at, "mask_rle"], rows.at[at, "bbox"], rows.at[at, "area_px"] = "1 1", [0, 0, 0, 0], 1
    n = len(go.models)
    text = later.run(ValueError, zones=str(later.world.write_zones(rows, path=tmp_path / "x.parquet")))
    assert "1 finished shards" in text and len(go.models) == n and made() == later.before


@pytest.mark.parametrize("damage", ["deleted", "cut off", "no note"])
def test_gp4_missing_shard_stops(go, later, damage):
    path = SHARDS / "shard_00001.npy"
    if damage == "no note":
        path.with_suffix(".json").unlink()
    elif damage == "deleted":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-1])
    n = len(go.models)
    assert "1 shards" in later.run(ValueError) and len(go.models) == n
    assert not list(SHARDS.glob("test_*"))


def test_gp4_needs_a_finished_run_without_test_films(go, later, tmp_path):
    assert "3 shards" in later.run(ValueError, out=Path("new"))                      # nothing was made before
    (SHARDS / "non_test.json").unlink()
    assert "never finished" in later.run(ValueError)


def test_gp4_new_rca_limit_passes(go, later, tmp_path):
    rows = later.world.zone_rows(with_test=True)
    path = later.world.write_zones(rows.assign(rca_dice=0.5, quality_ok=False), path=tmp_path / "x.parquet")
    later.run(zones=str(path))
    assert other_shards(made()) == other_shards(later.before)
    assert header()["feature_cache_hash_non_test"] == later.first["feature_cache_hash"]


def test_gp4_without_the_lock_stops(go, later, monkeypatch):
    monkeypatch.delenv("CXR_UNLOCK_TEST")
    n = len(list((OUT / "runs").glob("*/metrics.json")))
    later.run(TestLockError)
    assert len(list((OUT / "runs").glob("*/metrics.json"))) == n                     # it stops before a run begins
    assert "6 test films" in later.run(ValueError, include_test=False)               # the flag is needed as well
    assert made() == later.before


@pytest.mark.parametrize("seed", [6266, *EXTRA])
def test_gp4_limit_counts_test_films_only(go, tmp_path, monkeypatch, seed):
    world = S.build_world(tmp_path / "in", seed)
    go.run(world, shard_size=15)                                                     # 14 of 40 images have a problem
    monkeypatch.setenv("CXR_UNLOCK_TEST", "1")
    world.write_zones(with_test=True)
    more = {"shard_size": 15, "include_test": True}
    n = len(go.models)
    assert "1 of 6" in go.run(world, job.ImageLimitError, max_image_problems=1 / 6 - 1e-6, **more)
    assert len(go.models) == n
    film = next(f for f in world.films if f.split == "test" and f.in_c07 and f.reason is None)
    good = (world.xrays / film.path).read_bytes()
    (world.xrays / film.path).write_bytes(b"no image")
    assert "2 of 6" in go.run(world, job.ImageLimitError, max_image_problems=1 / 6 + 1e-6, **more)
    (world.xrays / film.path).write_bytes(good)
    m = go.run(world, max_image_problems=1 / 6 + 1e-6, **more)
    assert m["n_shards_late"] == 1 and m["n_image_files_missing"] == 1


def test_gp4_other_images_may_be_gone(go, later, monkeypatch):
    for film in later.world.used():
        (later.world.xrays / film.path).unlink(missing_ok=True)
    with monkeypatch.context() as patch:
        stop_at(patch, "make_shard", 1)
        later.run(KeyboardInterrupt)
    assert header()["includes_test"] is False                                        # the old C08 can still be used
    m = later.run(max_image_problems=0.2)
    assert m["n_shards_late"] == 0 and other_shards(made()) == other_shards(later.before)


def test_gp4_late_image_only_in_test_shards(go, later):
    old = later.run()["feature_cache_hash"]
    other = problem(later.world, "missing")
    later.world.repair(other, seed=7)
    assert later.run()["n_shards_late"] == 0                                         # it is not even looked at
    later.world.repair(next(f for f in later.films if f.reason), seed=8)
    m = later.run()
    assert (m["n_shards_late"], m["n_shards_done_before"]) == (1, 3) and "hash changes" in go.text
    assert m["feature_cache_hash"] != old and other_shards(made()) == other_shards(later.before)
    assert m["films_by_reason"]["missing"] == PROBLEMS["missing"]  # the non-test film keeps its reason


def test_gp4_hash_of_the_other_shards_stays(go, later):
    m = later.run()
    assert header()["feature_cache_hash_non_test"] == later.first["feature_cache_hash"] != m["feature_cache_hash"]
    assert m["feature_cache_hash_non_test"] == later.first["feature_cache_hash"]
    path = SHARDS / "non_test.json"
    path.write_text(json.dumps({"feature_cache_hash_non_test": "0" * 64}))
    assert "feature_cache_hash_non_test" in later.run(ValueError)


def test_gp4_shards_need_the_flag_later_too(go, later):
    """After G-P4, a run without the flag must not write a header that forgets the test films."""
    later.run()
    text = later.run(ValueError, include_test=False, zones=str(later.world.zones))
    assert "test shards" in text and header()["includes_test"]


# ---------------------------------------------------------------------------------------------
# 2.9 the three configs
# ---------------------------------------------------------------------------------------------

CONFIGS = {"real": "configs/shared/features.yaml", "open": "configs/devrun/nih_features.yaml",
           "synthetic": "configs/shared/features_synthetic.yaml"}


def yaml_of(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="ascii"))


@pytest.fixture
def configs(monkeypatch) -> dict:
    monkeypatch.chdir(ROOT)
    return {k: job.load_config(path, job.FeatureConfig) for k, path in CONFIGS.items()}


def test_configs_load(configs):
    for run_type, cfg in configs.items():
        assert cfg.run_type == run_type and not cfg.include_test and cfg.seed == 0
        job.check_paths(cfg)
    assert [cfg.id_prefix for cfg in configs.values()] == ["mimic:", "nih:", "syn:"]
    assert [cfg.shard_size for cfg in configs.values()] == [10_000, 400, 20]
    assert [cfg.max_image_problems for cfg in configs.values()] == [0.05, 0.05, 0.5]
    assert "TO VALIDATE" in (ROOT / CONFIGS["real"]).read_text().split("max_image_problems")[1].splitlines()[0]


def test_configs_outputs_are_ignored_by_git(configs):
    for cfg in configs.values():
        paths = [cfg.index, cfg.side, f"{cfg.shard_dir}/shard_00000.npy", f"{cfg.shard_dir}/shard_00000.json",
                 f"{cfg.shard_dir}/header.json", f"{cfg.runs_dir}/registry.csv", f"{cfg.encoder.folder}/config.json"]
        for path in paths:
            assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path
    assert len({x for cfg in configs.values() for x in (cfg.index, cfg.side, cfg.shard_dir)}) == 9    # nobody shares


def test_configs_fit_t4a3(configs):
    """Saad's script finds C08 where we write it, and we read what the earlier steps write."""
    b24, real, nih = yaml_of("configs/paper2/t4a3_b24.yaml"), configs["real"], configs["open"]
    assert (real.index, real.shard_dir) == (b24["features"]["index"], b24["features"]["shard_dir"])
    assert (real.split, real.zones) == (b24["inputs"]["split"], b24["inputs"]["zones"])
    assert b24["encoder"]["id"] == real.encoder.id
    for cfg, path in ((real, "configs/shared/chexmask_zones.yaml"), (nih, "configs/devrun/nih_zones.yaml")):
        zones = yaml_of(path)
        assert (cfg.images, cfg.split, cfg.zones, cfg.images_root, cfg.id_prefix) == (
            zones["images"], zones["split"], zones["out"], zones["overlay"]["images_root"], zones["id_prefix"])


def test_configs_same_encoder_and_settings(configs):
    """Typed in from the execution plan, section 7: KVS measured these values on Kaggle on 2026-12-29."""
    real, nih = configs["real"], configs["open"]
    assert real.encoder == nih.encoder
    spec = real.encoder
    assert (spec.id, spec.revision) == ("microsoft/rad-dino", "110cbc18d5133582e320b43d53bf5c44e410c936")
    assert spec.sha256 == {
        "config.json": "89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede",
        "preprocessor_config.json": "c537fc995c30e2353f07253899618d60e9eae3d5f82473778602c007c6523b56",
        "model.safetensors": "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae"}
    assert spec.processor.model_dump() == S.SETTINGS == configs["synthetic"].encoder.processor.model_dump()
    assert (spec.backend, spec.input_size, spec.patch_size, spec.dim) == ("pil", 518, 14, 768)
    assert (spec.attention, spec.dtype, spec.device, spec.batch_size) == ("sdpa", "float32", "cuda", 64)
    assert (real.workers, real.batches_waiting) == (nih.workers, nih.batches_waiting) == (4, 2)
    assert real.visible_levels == nih.visible_levels and real.runs_dir == nih.runs_dir == "data/interim/t2b2/runs"


# ---------------------------------------------------------------------------------------------
# 2.16 round 4: other shard and batch sizes, several problems in one batch, stops at other places
# ---------------------------------------------------------------------------------------------

def check_c08(world, m: dict, shard_size: int, batch_size: int) -> None:
    """All counts, and every vector, worked out from the planted films and masks."""
    planted, rows, films = world.counts(), world.expected(), world.used()
    assert {k: m[k] for k in planted} == planted and m["n_shards"] == -(-len(films) // shard_size)
    index = read_table("features_index", INDEX)
    got, found = FeatureStore(index, SHARDS).get([r[0] for r in rows], [r[1] for r in rows])
    assert found.tolist() == [reason is None for *_, reason in rows]
    made = {f.dicom_id: world.vectors(f, slot=i % shard_size % batch_size) for i, f in enumerate(films) if not f.reason}
    want = np.stack([made[name][zone] for name, zone, _, reason in rows if not reason])
    assert np.allclose(got[found], want, rtol=6e-4, atol=2e-6)                       # half a step of float16


@pytest.mark.parametrize("seed, shard_size, batch_size, place", [
    (6275, 7, 3, (job, "embed_batch", 8)),                 # inside the third shard
    (6276, 13, 5, (FF, "finish", 1)),                      # all shards are done, the index is not written
    (6277, 40, 16, (job, "embed_batch", 2)),               # one shard only, and it is not complete
    (6278, 11, 11, (os, "replace", 6))])                   # between the two files of the second shard
def test_round_4_other_sizes_and_stops(go, tmp_path, monkeypatch, seed, shard_size, batch_size, place):
    world = S.build_world(tmp_path / "in", seed)
    sizes = {"shard_size": shard_size, "encoder": {"batch_size": batch_size}}
    films = world.used()
    batches = [shard[b:b + batch_size] for a in range(0, len(films), shard_size)
               for shard in [films[a:a + shard_size]] for b in range(0, len(shard), batch_size)]
    assert max(sum(f.reason is not None for f in batch) for batch in batches) >= 2   # several problems in one batch
    check_c08(world, go.run(world, **sizes), shard_size, batch_size)
    assert n_batches(go) == len(batches) and set(go.models[-1].batches) == {batch_size}
    module, name, call = place
    with monkeypatch.context() as patch:
        stop_at(patch, name, call, module)
        go.run(world, KeyboardInterrupt, out=Path("stopped"), **sizes)
    assert not Path("stopped/features/shards/header.json").exists()
    m = go.run(world, out=Path("stopped"), **sizes)
    assert m["n_shards_done_before"] == {6275: 2, 6276: 4, 6277: 0, 6278: 1}[seed] and not m["n_shards_made_again"]
    assert made(Path("stopped")) == made()


@pytest.mark.parametrize("seed", [6275, 6276, 6277, 6278])
def test_round_4_shards_without_a_feature(go, tmp_path, seed):
    """Whole batches and whole shards hold no image that can be used."""
    plan = {"missing": 5, "unreadable": 4, "wrong_size": 4, "ok": 3}
    world = S.build_world(tmp_path / "in", seed, plan=plan, n_test=0)
    sizes = {"shard_size": 2, "encoder": {"batch_size": 2}, "max_image_problems": 1.0}
    check_c08(world, go.run(world, **sizes), 2, 2)
    assert sum(len(np.load(p)) == 0 for p in SHARDS.glob("*.npy")) >= 5
    assert go.run(world, **sizes)["n_shards_done_before"] == 8
