"""scripts/t2b2_checks.py and the guide docs/t2b2_runs.md (T2.B2), with invented films and a stand-in encoder. Nothing
is downloaded: a test gives ``fetch`` its own way to open an address.

Fixed seed: 6264. More seeds: FEATURE_TEST_SEEDS="6291 6292".
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cxr.paper2.temporal_probe import FeatureStore
from cxr.shared import feature_files as FF
from cxr.shared.features import ENCODER_FILES as FF_FILES
from cxr.shared.features import bit_depth, read_grey
from cxr.shared.io import read_table
from tests import synthetic_features as S
from tests.synthetic_zones import box, rle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t2b1_zones as zones_job  # noqa: E402
import t2b2_checks as checks  # noqa: E402
import t2b2_features as job  # noqa: E402

ID = re.compile(r"z[qps]\d")
EXTRA = [int(s) for s in os.environ.get("FEATURE_TEST_SEEDS", "").replace(",", " ").split()]
OUT = Path("data/interim/out")
SHARDS = OUT / "features/shards"
STAND_IN = {"load": lambda spec: S.stand_in(), "processor": S.stand_in_processor}


@pytest.fixture(scope="module", params=[6264, *EXTRA])
def world(request, tmp_path_factory):
    return S.build_world(tmp_path_factory.mktemp("world"), request.param)


@pytest.fixture
def cfg(world, tmp_path, monkeypatch) -> str:
    """The config of a synthetic run in a temporary folder. The films are read in threads instead of processes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(FF, "worker_pool", lambda workers: ThreadPoolExecutor(3))
    return world.config(tmp_path / "run.yaml", OUT, shard_size=15)


def last_record() -> tuple[dict, dict]:
    row = pd.read_csv(OUT / "runs/registry.csv", keep_default_na=False).iloc[-1].to_dict()
    text = Path(row["metrics_path"]).read_text()
    assert not ID.search(text)
    return row, json.loads(text)


# ---------------------------------------------------------------------------------------------
# 2.10 the encoder files (R1)
# ---------------------------------------------------------------------------------------------

def encoder_config(tmp_path, monkeypatch) -> tuple[str, dict[str, bytes], list[str]]:
    """A config whose encoder folder is empty, the three files as they are "on the internet", and the list of addresses
    that ``fetch`` opens."""
    monkeypatch.chdir(tmp_path)
    world = S.build_world(tmp_path / "in", 6264, plan={"ok": 1}, n_test=0)
    files = {p.name: p.read_bytes() for p in world.encoder.iterdir()}
    asked: list[str] = []
    path = world.config(tmp_path / "run.yaml", OUT, encoder={"folder": "encoder"})
    return path, files, asked


def test_fetch_asks_for_three_names(tmp_path, monkeypatch, capsys):
    path, files, asked = encoder_config(tmp_path, monkeypatch)

    def get(address: str):
        asked.append(address)
        return io.BytesIO(files[address.rsplit("/", 1)[1]])
    checks.fetch(path, get)
    spec = job.load_config(path, job.FeatureConfig).encoder
    base = f"https://huggingface.co/{spec.id}/resolve/{spec.revision}/"
    assert sorted(asked) == sorted(base + name for name in ("config.json", "preprocessor_config.json",
                                                            "model.safetensors"))
    assert {p.name: p.read_bytes() for p in Path("encoder").iterdir()} == files      # and nothing else
    printed = capsys.readouterr().out
    assert all(f"{name}: {len(data)} bytes, SHA-256 as in the config" in printed for name, data in files.items())
    checks.fetch(path, get)
    assert len(asked) == 3                                                           # they are there already
    code = (ROOT / "scripts/t2b2_checks.py").read_text(encoding="utf-8")
    assert "snapshot_download" not in code and "training_images" not in code


def test_fetch_wrong_sha_leaves_no_file(tmp_path, monkeypatch):
    path, files, asked = encoder_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="model.safetensors"):
        checks.fetch(path, lambda address: io.BytesIO(files[address.rsplit("/", 1)[1]] + (
            b"x" if address.endswith("safetensors") else b"")))
    assert {p.name for p in Path("encoder").iterdir()} == {"config.json", "preprocessor_config.json"}
    Path("encoder/config.json").write_bytes(b"{}")                                   # an old file with other content
    checks.fetch(path, lambda address: (asked.append(address), io.BytesIO(files[address.rsplit("/", 1)[1]]))[1])
    assert len(asked) == 2 and Path("encoder/config.json").read_bytes() == files["config.json"]


# ---------------------------------------------------------------------------------------------
# 2.10 order of the tokens (R3)
# ---------------------------------------------------------------------------------------------

class Changed:
    """The stand-in, with a change of its output."""

    def __init__(self, change):
        self.inner, self.change = S.stand_in(), change

    def __call__(self, pixel_values):
        return SimpleNamespace(last_hidden_state=self.change(self.inner(pixel_values=pixel_values).last_hidden_state))


def test_tokens_finds_an_exchange(cfg, capsys):
    m = checks.tokens(cfg, **STAND_IN)
    assert m["result"] == "as expected" and m["n_places"] >= 4
    assert "result: as expected" in capsys.readouterr().out and last_record()[0]["status"] == "ok"
    import torch

    def by_columns(out):                                                             # patches counted column by column
        grid = out[:, 1:].reshape(len(out), S.GRID, S.GRID, -1).transpose(1, 2).reshape(len(out), S.GRID**2, -1)
        return torch.cat([out[:, :1], grid], dim=1)
    wrong = {"by columns": by_columns, "CLS last": lambda out: out.roll(-1, dims=1),
             "upside down": lambda out: torch.cat([out[:, :1], out[:, 1:].flip(1)], dim=1)}
    for name, change in wrong.items():
        with pytest.raises(RuntimeError, match="tokens"):
            checks.tokens(cfg, load=lambda spec, change=change: Changed(change), processor=S.stand_in_processor)
        assert last_record()[0]["status"] == "failed", name


# ---------------------------------------------------------------------------------------------
# 2.10 repeat (R18)
# ---------------------------------------------------------------------------------------------

STEP = 2.0**-24                                            # the smallest step of float16


def step_later(first_steps: int, size: float):
    """A loader. Its first ``first_steps`` models are the stand-in; the later ones add ``size`` to one value of every
    token of the first film in a batch. This value is 0 before (the place of the film in its batch)."""
    loaded = []

    def change(out):
        if len(loaded) > first_steps:
            out[0, :, S.SLOT] += size
        return out
    return lambda spec: (loaded.append(1), Changed(change))[1]


def test_repeat_equal(cfg, capsys):
    m = checks.repeat(cfg, shard=1, **STAND_IN)
    assert (m["n_different_float32"], m["n_different_float16"], m["largest_difference_float16"]) == (0, 0, 0)
    assert m["result"] == "equal in every bit" and m["n_values"] == m["n_rows"] * 1536 > 50_000
    assert "result: equal in every bit" in capsys.readouterr().out and last_record()[1]["result"] == m["result"]


def test_repeat_finds_one_step(cfg, world, capsys):
    first = {f.dicom_id for f in world.used()[0:15:4]}                               # first films of the four batches
    n = 2 * sum(name in first and reason is None for name, _, _, reason in world.expected())      # patches and CLS
    for size, result in ((STEP, " below 0.001"), (0.5, "not below 0.001")):
        with pytest.raises(checks.NotRepeatableError) as e:
            checks.repeat(cfg, shard=0, load=step_later(1, size), processor=S.stand_in_processor)
        row, m = last_record()
        assert row["status"] == "failed" and m["n_different_float16"] == m["n_different_float32"] == n > 0
        assert m["largest_difference_float16"] == pytest.approx(size) and result in m["result"]
        assert f"n_different_float16: {n}\n" in capsys.readouterr().out and f"{n} of" in str(e.value)
    m = checks.repeat(cfg, shard=0, load=step_later(1, STEP / 50), processor=S.stand_in_processor)
    assert (m["n_different_float32"], m["n_different_float16"]) == (n, 0)            # float16 does not see this one
    assert "but not of float32" in m["result"]


def test_repeat_against_the_stored_shard(cfg, world):
    job.main(cfg, STAND_IN["load"], S.stand_in_processor)
    before = {p.name: p.read_bytes() for p in SHARDS.iterdir()}
    m = checks.repeat(cfg, shard=2, stored=True, **STAND_IN)
    assert m["result"] == "equal in every bit" and m["n_rows"] == len(np.load(SHARDS / "shard_00002.npy"))
    assert "n_different_float32" not in m                                            # a shard holds float16 only
    with pytest.raises(checks.NotRepeatableError):
        checks.repeat(cfg, shard=2, stored=True, load=step_later(0, STEP), processor=S.stand_in_processor)
    assert {p.name: p.read_bytes() for p in SHARDS.iterdir()} == before              # nothing in the folder changes
    fixed = json.loads((SHARDS / "fixed.json").read_text())
    (SHARDS / "fixed.json").write_text(json.dumps(fixed | {"versions": fixed["versions"] | {"numpy": "1.0"}}))
    with pytest.raises(ValueError, match="versions.numpy"):
        checks.repeat(cfg, shard=2, stored=True, **STAND_IN)
    with pytest.raises(ValueError, match="3 shards"):
        checks.repeat(cfg, shard=3, **STAND_IN)


def test_repeat_prints_the_machine(cfg, capsys):
    checks.repeat(cfg, shard=2, **STAND_IN)
    printed = capsys.readouterr().out
    for name in ("torch", "transformers", "numpy", "pillow", "safetensors", "gpu", "cpu", "attention",
                 "use_deterministic_algorithms", "cudnn_benchmark", "cudnn_allow_tf32", "matmul_allow_tf32",
                 "CUBLAS_WORKSPACE_CONFIG", "cpu_cores", "workers"):
        assert re.search(rf"^ *{name}: \S", printed, flags=re.M), name
    assert not ID.search(printed)


# ---------------------------------------------------------------------------------------------
# 2.11 speed (R19)
# ---------------------------------------------------------------------------------------------

SPEED = {"films": 6, "shape": [300, 250], "file_mb": [1.25, 1.7], "target_films": 240_000, "limit_hours": 48}


@pytest.fixture
def speed(world, tmp_path, monkeypatch):
    """speed(**changes of the config) runs the check with six small films -> its metrics. ``speed.seen`` holds the
    config and the input tables that the feature script got."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(FF, "worker_pool", lambda workers: ThreadPoolExecutor(3))
    state, real = SimpleNamespace(seen=[]), job.main

    def main(config, load, processor):
        cfg = job.load_config(config, job.FeatureConfig)
        files = sorted(Path(cfg.images_root).rglob("*.jpg"))
        state.seen.append(SimpleNamespace(
            cfg=cfg, images=read_table("images", cfg.images), zones=pd.read_parquet(cfg.zones),
            shas=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files], bits={bit_depth(p) for p in files},
            grey=[read_grey(p, 300, 250) for p in files], bytes=[p.stat().st_size for p in files]))
        return real(config, load, processor)
    monkeypatch.setattr(job, "main", main)

    def run(load=STAND_IN["load"], **changes):
        path = world.config(tmp_path / "run.yaml", OUT, **({"speed": SPEED} | changes))
        return checks.speed(path, load=load, processor=S.stand_in_processor)
    run.seen = state.seen
    return run


def test_speed_just_below_and_above_the_limit():
    seconds = 512 / (240_000 / (48 * 3600))                                          # exactly 48 hours
    for change, result in ((-0.01, "within the limit"), (0.01, "above the limit")):
        got = checks.projection(512, seconds + change, 240_000, 48)
        assert got["result"].startswith(result) and abs(got["projected_hours"] - 48) < 0.01
        assert got["films_per_second"] == pytest.approx(1.389, abs=0.001)
        assert got["needed_films_per_second"] == pytest.approx(1.389, abs=0.001)
    assert "KVS" in checks.projection(512, 1000, 240_000, 48)["result"]


def test_speed_counts_from_start_to_end(speed, capsys):
    """Loading the model and writing the files are part of the measurement."""
    def slow(spec):
        time.sleep(0.8)
        return S.stand_in()
    began = time.perf_counter()
    m = speed(load=slow)
    whole = time.perf_counter() - began
    assert 0.8 < m["seconds"] < whole and m["films"] == 6
    assert m["films_per_second"] == pytest.approx(6 / m["seconds"], rel=0.01)
    assert m["projected_hours"] == pytest.approx(240_000 / m["films_per_second"] / 3600, rel=0.01)
    sides = m["films_per_second_of_each_side"]
    assert set(sides) == {"reading and masks", "model"} and min(sides.values()) > m["films_per_second"]
    parts = m["share_of_time_in_a_worker"]
    assert set(parts) == {"reading", "processor", "masks"} and sum(parts.values()) == pytest.approx(1, abs=0.01)
    printed = capsys.readouterr().out
    for name in ("cpu_cores", "workers", "gpu", "gpu_memory_gb", "projected_disk_gb", "result"):
        assert re.search(rf"^ *{name}: \S", printed, flags=re.M), name
    assert 5 < m["projected_disk_gb"] < 12                                           # 6.6 GB are features
    assert last_record()[1]["films_per_second"] == m["films_per_second"]


def test_speed_making_films_is_not_counted(speed, monkeypatch):
    real = checks.make_film
    monkeypatch.setattr(checks, "make_film", lambda *a, **k: (time.sleep(2), real(*a, **k))[1])
    began = time.perf_counter()
    m = speed()
    assert time.perf_counter() - began > m["seconds"] + 2


def test_speed_uses_the_real_settings(speed, world, tmp_path):
    changes = {"encoder": {"batch_size": 3}, "workers": 3, "batches_waiting": 1, "shard_size": 77}
    speed(**changes)
    ours = speed.seen[0].cfg
    given = job.load_config(tmp_path / "run.yaml", job.FeatureConfig)
    assert ours.encoder == given.encoder and ours.encoder.batch_size == 3
    assert (ours.workers, ours.batches_waiting, ours.shard_size) == (3, 1, 77)
    assert ours.run_type == "synthetic" and ours.id_prefix == "syn:" and not ours.include_test
    for path in (ours.images, ours.zones, ours.index, ours.shard_dir, ours.side, ours.runs_dir, ours.images_root):
        assert not Path(path).exists()                                               # a temporary folder, now gone
    assert not (OUT / "features").exists()


def test_speed_films_are_different(speed):
    m = speed()
    seen = speed.seen[0]
    assert len(set(seen.shas)) == 6 == len(seen.images) and seen.bits == {8}
    assert set(zip(seen.images["rows"], seen.images["cols"], strict=True)) == {(300, 250)}
    assert len({g.mean() for g in seen.grey}) == 6
    assert len(seen.zones) == 54 and (seen.zones["area_px"] > 0).all()
    assert seen.zones.groupby("zone")["mask_rle"].nunique().tolist() == [6] * 9
    assert m["n_zones_with_feature"] == 54


def test_speed_prints_the_mean_file_size(speed, capsys):
    m = speed()
    assert m["mean_file_mb"] == pytest.approx(np.mean(speed.seen[0].bytes) / 1e6, abs=0.001)
    assert "mean_file_mb" in (printed := capsys.readouterr().out) and "not as planned" in printed    # small films here
    speed(speed=SPEED | {"file_mb": [0.001, 1.7]})
    assert "not as planned" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="speed"):
        speed(speed=None)


# ---------------------------------------------------------------------------------------------
# 2.12 the small run with cut films, and the figure (R21)
# ---------------------------------------------------------------------------------------------

CUT = {"films": 6, "shape": [3056, 2544], "folder": str(OUT / "cut")}
FIGURE = {"films": 4, "path": str(OUT / "weights.png")}


@pytest.fixture
def looked(world, cfg, tmp_path) -> str:
    """The config with the parts cut and figure."""
    return world.config(tmp_path / "run.yaml", OUT, shard_size=15, cut=CUT, figure=FIGURE)


def test_cut_films_and_masks_alike(world, looked, capsys):
    m = checks.cut(looked, **STAND_IN)
    images = read_table("images", OUT / "cut/images.parquet").set_index("dicom_id")
    zones = read_table("zones", OUT / "cut/zones.parquet").set_index(["dicom_id", "zone"])
    assert len(images) == 6 == m["n_films"] and len(zones) == 54
    originals, shapes, shares = {f.dicom_id: f for f in world.used()}, [], {}
    for name, row in images.iterrows():
        film = originals[name.rsplit("-", 1)[0]]
        assert film.reason is None and name.endswith("-tall" if row["rows"] > row["cols"] else "-wide")
        long, short = max(row["rows"], row["cols"]), min(row["rows"], row["cols"])
        assert abs(long / short - 3056 / 2544) < 1.5 / short
        top, left = (film.rows - row["rows"]) // 2, (film.cols - row["cols"]) // 2
        part = np.s_[top:top + row["rows"], left:left + row["cols"]]
        assert film.rows == row["rows"] or film.cols == row["cols"]                  # as large as possible
        old = read_grey(world.xrays / film.path, film.rows, film.cols)
        assert np.array_equal(read_grey(OUT / "cut/xrays" / row["path"], row["rows"], row["cols"]), old[part])
        for zone, mask in film.masks.items():
            got, want = zones.loc[(name, zone)], mask[part]
            assert (got["area_px"], got["mask_rle"]) == (want.sum(), rle(want)) and list(got["bbox"]) == box(want)
            shares[name, zone] = S.weights_whole_numbers(want)[1] if want.any() else np.nan
        shapes.append(name[-4:])
    assert sorted(shapes) == ["tall"] * 3 + ["wide"] * 3
    assert "tall" in capsys.readouterr().out
    side = pd.read_parquet(OUT / "cut/c08/zone_visibility.parquet").set_index(["dicom_id", "zone"])["visible_share"]
    want = pd.Series(shares)
    assert len(side) == 54 and np.allclose(side.loc[want.index], want, rtol=0, atol=1e-9, equal_nan=True)
    assert want.between(0, 1, inclusive="neither").any()                             # the crop really cuts a zone here


def test_cut_uses_its_own_folder(world, looked):
    job.main(looked, STAND_IN["load"], S.stand_in_processor)
    before = {p: p.read_bytes() for p in (OUT / "features").rglob("*") if p.is_file()}
    checks.cut(looked, **STAND_IN)
    assert {p: p.read_bytes() for p in (OUT / "features").rglob("*") if p.is_file()} == before
    names = {p.name for p in OUT.iterdir()}
    assert names == {"features", "runs", "cut"}
    assert last_record()[0]["experiment"].endswith("-cut")
    header = json.loads((OUT / "cut/c08/shards/header.json").read_text())
    assert header["n_films"] == 6 and header["feature_cache_hash"] != json.loads(
        (SHARDS / "header.json").read_text())["feature_cache_hash"]
    checks.cut(looked, **STAND_IN)                                                   # once more: the same films


def draw(looked: str, monkeypatch) -> tuple[dict, list[str], list[str]]:
    """The run with cut films, then the figure -> its counts, all its texts, and the ids of its films in order."""
    from matplotlib.text import Text

    checks.cut(looked, **STAND_IN)
    figures, order, save, seen = [], [], checks.save_figure, checks.seen_by_encoder
    monkeypatch.setattr(checks, "save_figure", lambda fig, path: (figures.append(fig), save(fig, path))[1])
    monkeypatch.setattr(checks, "seen_by_encoder", lambda *a: [(order.append(x[0].dicom_id), x)[1] for x in seen(*a)])
    m = checks.figure(looked, processor=S.stand_in_processor)
    return m, [t.get_text() for t in figures[0].findobj(Text)], order


def test_figure_says_how_many_zones_are_not_shown(world, looked, monkeypatch):
    weights, visible = np.ones((9, 2, 2)), np.ones(9)
    weights[[0, 4, 5]], visible[[0, 4, 5, 7]] = 0, (np.nan, 0, np.nan, 0.5)
    assert checks.panel_note(weights, visible) == (
        "1 of 9 zones are cut by the crop\nnot shown: 2 empty, 1 outside the crop")
    _, texts, order = draw(looked, monkeypatch)
    cut = pd.read_parquet(OUT / "cut/c08/zone_visibility.parquet")
    zones = [*world.expected(), *cut.astype(object).where(cut.notna(), None).itertuples(index=False, name=None)]
    for number, name in enumerate(order, start=1):
        film = [(share, reason) for i, _, share, reason in zones if i == name]
        n = [sum(reason is None and share < 1 - 1e-6 for share, reason in film),
             *(sum(reason == why for _, reason in film) for why in ("empty", "outside_crop"))]
        assert len(film) == 9 and texts.count(f"{number}: weights; {n[0]} of 9 zones are cut by the crop\n"
                                              f"not shown: {n[1]} empty, {n[2]} outside the crop") == 1
    assert len(order) == 8


def test_figure_has_no_id(looked, monkeypatch, capsys):
    m, texts, _ = draw(looked, monkeypatch)
    assert m["n_films"] == 8 and sum(bool(re.match(r"[1-8]: \d+ x \d+ pixels", t)) for t in texts) == 8
    assert sum("cut to another shape" in t for t in texts) == 4
    data = (OUT / "weights.png").read_bytes()
    with Image.open(OUT / "weights.png") as image:
        image.load()
        written = str(image.info)                                                    # all texts stored in the file
    assert "Matplotlib" in written
    for text in (*texts, written, capsys.readouterr().out):
        assert not ID.search(text) and "syn:" not in text
    # three bytes like zq4 also occur by chance in compressed pixels (seeds 6275 and 6277), a whole id does not
    assert not re.search(rb"syn:|z[qps]\d{6}", data)
    assert data.startswith(b"\x89PNG") and len(data) > 50_000


def test_figure_stays_in_interim(world, looked, tmp_path):
    good = job.load_config(looked, job.FeatureConfig)
    real = {"run_type": "open", "index": "data/interim/x/a.parquet", "side": "data/interim/x/b.parquet",
            "shard_dir": "data/interim/x/shards", "runs_dir": "data/interim/x/runs"}
    job.check_paths(good.model_copy(update=real))
    for key, part in (("figure.path", {"figure": good.figure.model_copy(update={"path": "reports/figures/x.png"})}),
                      ("figure.path", {"figure": good.figure.model_copy(update={"path": "data/processed/x.png"})}),
                      ("cut.folder", {"cut": good.cut.model_copy(update={"folder": "data/processed/cut"})})):
        with pytest.raises(ValueError, match=key):
            job.check_paths(good.model_copy(update=real | part))
    with pytest.raises(ValueError, match="cut.folder"):                              # it holds the inputs of the run
        job.check_paths(good.model_copy(update={"cut": good.cut.model_copy(update={"folder": str(world.folder)})}))
    nih = job.load_config(ROOT / "configs/devrun/nih_features.yaml", job.FeatureConfig)
    for path in (nih.figure.path, f"{nih.cut.folder}/images.parquet"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0
        assert path.startswith("data/interim/t2b2/")
    assert not list(tmp_path.rglob("*.png"))
    with pytest.raises(ValueError, match="cut"):
        checks.cut(world.config(tmp_path / "x.yaml", OUT, cut=None), **STAND_IN)


# ---------------------------------------------------------------------------------------------
# 2.13 the guide (R17, R21)
# ---------------------------------------------------------------------------------------------

GUIDE = ROOT / "docs/t2b2_runs.md"
SCRIPTS = ("scripts/t2b2_features.py", "scripts/t2b2_checks.py", "scripts/t2b1_zones.py", "scripts/devrun_nih.py")


def guide(part: int | None = None) -> str:
    text = GUIDE.read_text(encoding="utf-8")
    if part is None:
        return text
    kaggle, college = text.split("\n## Part 2")
    return (kaggle, college)[part - 1]


def cells(text: str, language: str = "python|bash|powershell") -> list[str]:
    return re.findall(rf"```(?:{language})\n(.*?)```", text, re.S)


def cell(name: str) -> str:
    """The Python cell after the heading **A1.** and so on."""
    return cells(guide().split(f"**{name}. ")[1], "python")[0]


def helpers(repo: Path) -> dict:
    """The functions of the first cell, without its commands."""
    space: dict = {}
    exec(cell("A1").split("shutil.rmtree(")[0], space)
    space["REPO"] = str(repo)                              # in the same dict, because the functions look it up there
    return space


@pytest.fixture
def nih(world, cfg, tmp_path) -> Path:
    """A finished synthetic run whose files lie at the paths of the NIH run, below repo/."""
    job.main(cfg, STAND_IN["load"], S.stand_in_processor)
    repo, there = tmp_path / "repo", job.load_config(ROOT / "configs/devrun/nih_features.yaml", job.FeatureConfig)
    here = job.load_config(cfg, job.FeatureConfig)
    for key in ("images", "split", "zones", "index", "side", "shard_dir", "runs_dir", "images_root"):
        source, target = Path(getattr(here, key)), repo / getattr(there, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copy)(source, target)
    for path, data in ((repo / there.figure.path, b"figure"), *((repo / there.encoder.folder / name, name.encode())
                                                               for name in FF_FILES)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return repo


def test_guide_files_and_config_keys_exist():
    folders = "configs|scripts|src|tests|docs|GUIDE_docs"
    names = set(re.findall(rf"(?<![\w/.-])(?:{folders})/[\w./-]+\.(?:yaml|py|md)", guide()))
    assert len(names) >= 8 and not [n for n in names if not (ROOT / n).exists()]
    real, nih = "configs/shared/features.yaml", "configs/devrun/nih_features.yaml"
    assert {real, nih} <= names
    loaded = {n: job.load_config(ROOT / n, job.FeatureConfig).model_dump() for n in (real, nih)}
    keys = set(re.findall(r"`((?:encoder|speed|cut|figure)\.\w+)`", guide()))
    for key in keys:
        part, name = key.split(".")
        assert name in (loaded[real][part] or loaded[nih][part])
    top = {"images_root", "shard_dir", "include_test", "workers", "max_image_problems"}
    assert all(k in guide(2) and k in loaded[real] for k in top)
    used = set(re.findall(r"scripts/t2b2_checks\.py (\w+)", guide()))
    choices = re.search(r"choices=\((.*?)\)", (ROOT / SCRIPTS[1]).read_text()).group(1)
    assert used == set(re.findall(r"\w+", choices))                                  # the guide uses every check
    assert set(re.findall(r"scripts/t2b2_\w+\.py [^\n]*?(--[a-z]+)", guide())) <= {"--config", "--shard", "--stored"}
    code = "".join((ROOT / s).read_text(encoding="utf-8") for s in SCRIPTS)
    for name in re.findall(r"`\"?(\w+)\"?: [^`]+`", guide()):
        assert name in code, name                                                    # a line that KVS has to look for


def test_guide_messages_are_those_of_the_code():
    texts = []
    for path in (*SCRIPTS[:2], "src/cxr/shared/feature_files.py", "src/cxr/shared/features.py"):
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
            if isinstance(node, ast.JoinedStr):
                texts.append("".join(v.value if isinstance(v, ast.Constant) else "|" for v in node.values))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                texts.append(node.value)
    table = guide(2).split("| Message | What to do |")[1].split("\n\n")[0]
    messages = re.findall(r"^\| `(.+?)` \|", table, re.M)
    assert len(messages) == 9
    for message in messages:
        for part in message.split("..."):
            assert any(part.strip(" :") in text for text in texts), message


def test_guide_never_installs_with_conda():
    text = "\n".join(cells(guide()))
    assert "conda" not in text and "conda" in guide(2)                                # forbidden, and the guide says so
    installs = [line for line in text.splitlines() if re.search(r"uv sync|uv pip|pip install|pip download", line)]
    pinned = r"--frozen|--require-hashes|pip download -r \S+requirements\.txt"
    assert len(installs) >= 6 and all(re.search(pinned, line) for line in installs)
    syncs = [line for line in text.splitlines() if "uv sync" in line]
    assert len(syncs) >= 3
    for line in syncs:
        assert "--frozen" in line and "--extra encoder" in line and "--python 3.12" in line


def test_guide_restores_the_two_files_before_the_zones():
    text = "".join(cells(guide(1), "python"))
    made = set(re.findall(r'"(reports/[^"]+)"', (ROOT / "scripts/devrun_nih.py").read_text(encoding="utf-8")))
    back = re.search(r"git checkout -- ([^\"\n]+)", text)
    assert len(made) == 2 and set(back.group(1).split()) == made
    assert text.index("scripts/devrun_nih.py") < back.start() < text.index("scripts/t2b1_zones.py")
    assert "git status --short" in text[back.end():text.index("scripts/t2b1_zones.py")]


def test_guide_has_no_mimic_and_no_training_list():
    for text in cells(guide(1)):
        assert "MIMIC" not in text.upper() and not ID.search(text) and "configs/shared/chexmask" not in text
    for text in cells(guide()):
        assert "training_images" not in text and "snapshot_download" not in text and "hf download" not in text
    assert "training_images.csv" in guide()                                           # the warning is there
    urls = set(re.findall(r"https://[^\s\"'`)]+", "".join(cells(guide()))))
    assert urls and all("rad-dino" not in u for u in urls)                           # the encoder comes only from fetch
    nih_shas = {job.load_config(ROOT / "configs/devrun/nih_zones.yaml", zones_job.ZoneConfig).chexmask_sha256}
    assert set(re.findall(r"\b[0-9a-f]{64}\b", guide(1))) == nih_shas


def test_guide_uses_the_seeds_of_the_plan():
    text = cell("A3")
    assert 'FEATURE_TEST_SEEDS="6291 6292 6293 6294"' in text and 'FEATURE_REQUIRE_PROCESSOR="1"' in text
    files = {f"tests/{p}.py" for p in ("unit/test_features", "unit/test_encoder", "unit/test_feature_files",
                                       "integration/test_t2b2_features", "integration/test_t2b2_checks")}
    assert set(re.findall(r"tests/[\w/]+\.py", text)) == files


def test_guide_opens_the_lock_only_after_the_comparison():
    """At G-P4: the stored shard is compared first, then C07 is made again, then the test films are added."""
    before, text = guide(2).split("### 2.7")
    order = [text.index(x) for x in ("repeat --stored", "CXR_UNLOCK_TEST=1 python scripts/t2b1_zones.py",
                                     "CXR_UNLOCK_TEST=1 python scripts/t2b2_features.py")]
    assert order == sorted(order)
    assert "CXR_UNLOCK_TEST=1" not in guide(1) + before
    assert 'ENV.pop("CXR_UNLOCK_TEST", None)' in cell("A1")


def test_guide_compares_the_shard_on_disk_after_the_run():
    part = guide(2).split("### 2.5")[1].split("### 2.6")[0]
    lines = [x for text in cells(part) for x in text.splitlines() if "t2b2_checks.py repeat" in x]
    assert ["--stored" in x for x in lines] == [False, True]                         # twice made anew, then the file
    assert all("--shard" in x and "--config $CONFIG" in x for x in lines)


def test_guide_says_how_to_stop_a_run():
    part = guide(2).split("### 2.4")[1].split("### 2.5")[0]
    start, stop = cells(part)
    lines = [line.split("  ")[0] for line in stop.splitlines()]
    assert [line.split()[0] for line in lines] == ["pgrep", "kill", "sleep", "pgrep", "pgrep"] and lines[0] == lines[3]
    run, workers = (re.search(r"-af '([^']+)'", lines[i]).group(1) for i in (0, 4))
    worker = 'python -c "from multiprocessing.spawn import spawn_main; spawn_main()" --multiprocessing-fork'
    assert re.search(run, start) and re.search(workers, worker) and not re.search(run, worker)
    assert not any(re.search(run, x) or re.search(workers, x) for x in lines)        # they do not find themselves
    assert "kill -9" not in part and "NOT VERIFIED" in part and "other Python programs" in part
    assert "image folder must not change" in part


@pytest.mark.parametrize("form", ["tar", "unpacked", "unpacked into a folder named like the tar"])
def test_guide_prepared_files_arrive_complete(nih, tmp_path, capsys, form):
    """Cell A9 of the first notebook, then cell B4 of the second, in another folder. Kaggle may unpack the tar."""
    tar, given, other = tmp_path / "t2b2_prepared.tar", tmp_path / "input/some/folder", tmp_path / "other"
    exec(cell("A9").replace("/kaggle/working/t2b2_prepared.tar", tar.as_posix()), helpers(nih))
    text = cell("B4").replace("/kaggle/input", (tmp_path / "input").as_posix())

    def hand_over(place: Path = given) -> None:
        shutil.rmtree(place, ignore_errors=True)
        place.mkdir(parents=True)
        if form == "tar":
            shutil.copy(tar, place)
        else:
            with tarfile.open(tar) as t:
                t.extractall(place / tar.name if "named" in form else place, filter="data")
    other.mkdir()
    hand_over()
    exec(text, helpers(other))
    assert "SHA-256 as in notebook A: True" in capsys.readouterr().out
    cfg = job.load_config(ROOT / "configs/devrun/nih_features.yaml", job.FeatureConfig)
    for path in (cfg.images, cfg.split, cfg.zones, *(cfg.encoder.folder / name for name in FF_FILES),
                 *(p.relative_to(nih) for p in (nih / cfg.images_root).rglob("*") if p.is_file())):
        assert (other / path).read_bytes() == (nih / path).read_bytes()
    assert not (other / cfg.shard_dir).exists()
    hand_over(tmp_path / "input/second")                                              # which one is right?
    with pytest.raises(RuntimeError, match="t2b2_prepared"):
        exec(text, helpers(other))
    shutil.rmtree(tmp_path / "input/second")
    if form != "tar":                                                                 # one file did not arrive
        next(given.rglob("zones.parquet")).unlink()
        with pytest.raises(FileNotFoundError):
            exec(text, helpers(other))
    with tarfile.open(tar, "a") as t:                                                 # another C07 under the same name
        t.add(nih / cfg.split, cfg.zones)
    hand_over()
    with pytest.raises(RuntimeError, match="SHA-256"):
        exec(text, helpers(other))
    shutil.rmtree(given)
    with pytest.raises(FileNotFoundError, match="t2b2_prepared"):
        exec(text, helpers(other))
    (nih / cfg.zones).unlink()
    with pytest.raises(FileNotFoundError, match="zones.parquet"):
        exec(cell("A9").replace("/kaggle/working/t2b2_prepared.tar", tar.as_posix()), helpers(nih))


def test_guide_last_cell_packs_everything(nih, tmp_path, capsys):
    target = tmp_path / "t2b2_kaggle.zip"
    exec(cell("B9").replace("/kaggle/working/t2b2_kaggle.zip", target.as_posix()), helpers(nih))
    out = capsys.readouterr().out
    assert "files in t2b2_kaggle.zip" in out and "MB" in out and not ID.search(out)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        z.extractall(tmp_path / "unpacked")
        names = set(z.namelist())
    sums = (tmp_path / "unpacked/SHA256SUMS.txt").read_text().splitlines()
    assert len(sums) == len(names) - 1
    for line in sums:
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((tmp_path / "unpacked" / name).read_bytes()).hexdigest() == sha
    cfg = job.load_config(ROOT / "configs/devrun/nih_features.yaml", job.FeatureConfig)
    assert {cfg.images, cfg.split, cfg.zones, cfg.index, cfg.side, cfg.figure.path, f"{cfg.shard_dir}/header.json",
            f"{cfg.runs_dir}/registry.csv", f"{cfg.shard_dir}/shard_00000.npy"} <= names
    everything = {p.relative_to(nih).as_posix() for part in (cfg.shard_dir, cfg.runs_dir)
                  for p in (nih / part).rglob("*") if p.is_file()}
    assert everything <= names
    assert not [n for n in names if n.startswith((cfg.images_root, str(cfg.encoder.folder)))]
    there = tmp_path / "unpacked"                                                      # T2.B3 can open it without a GPU
    index = read_table("features_index", there / cfg.index)
    values, found = FeatureStore(index, there / cfg.shard_dir).get(index["dicom_id"], index["zone"])
    assert values.shape == (len(index), 2 * S.DIM) and found.all()


def test_guide_python_cells_have_no_syntax_error():
    texts = cells(guide(), "python")
    assert len(texts) >= 16
    for text in texts:
        compile(text, "cell", "exec")
    for name in (*(f"A{i}" for i in range(1, 10)), *(f"B{i}" for i in range(1, 10))):
        assert cell(name)
