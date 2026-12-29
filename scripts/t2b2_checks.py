"""T2.B2: the encoder files, and checks of the zone features that need the real encoder or a GPU.

Usage: python scripts/t2b2_checks.py COMMAND --config configs/devrun/nih_features.yaml

fetch   downloads the three encoder files by name, and nothing else of the model repository. Needs a network.
tokens  changes one patch of an invented picture and looks which token changes most (order of the tokens).
repeat  makes one shard twice and counts the values that differ. With --stored: once, against the stored shard; do this
        on the GPU of the day before any test film is added at G-P4.
speed   makes invented films in a temporary folder, runs the whole feature script on them with the settings of the
        config, and projects the hours of the real run. Use it with configs/shared/features.yaml.
cut     cuts a few films and their masks to a tall and a wide shape, and runs the feature script on them in a folder of
        their own.
figure  draws a few films as the encoder sees them, with the weights of their zones; also films of the run with cut
        films, if it exists. The figure stays in data/interim.

Every check writes a run record. Prints counts and names of settings, never an id.
"""

from __future__ import annotations

import argparse
import functools
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import t2b2_features as job
import yaml
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from PIL import Image
from t2b1_zones import show

import cxr.shared.feature_files as ff
from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.features import (
    ENCODER_FILES,
    FilmJob,
    ImageProblem,
    ZoneMask,
    blank_image,
    check_files,
    embed_batch,
    fix_calculation,
    geometry,
    load_encoder,
    load_processor,
    prepare,
    read_grey,
    to_float16,
    to_pixels,
    zone_weights,
)
from cxr.shared.io import read_table, split_hash, write_table
from cxr.shared.zone_checks import COLOURS, MEANING, save_figure
from cxr.shared.zones import ALL_ZONES, decode_rle, encode_rle, make_zones, zone_bbox
from cxr.utils import set_seed

ROOT = Path(__file__).resolve().parents[1]


class NotRepeatableError(RuntimeError):
    """The same shard came out differently."""


@contextmanager
def recorded(cfg: job.FeatureConfig, name: str, split: str | None = None) -> Iterator[dict]:
    """A run record for one check. The dict that it gives becomes metrics.json."""
    run = start_run(cfg.model_dump(mode="json"), cfg.paper, f"{cfg.experiment}-{name}", cfg.seed, split_hash=split,
                    runs_dir=cfg.runs_dir)
    m: dict = {}
    try:
        yield m
    except BaseException as e:
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    end_run(run, m)


def settings(config: str, load: Callable = load_encoder, processor: Callable = load_processor) -> job.FeatureConfig:
    """Read and check the config as the feature script does, and set the seed."""
    cfg = load_config(config, job.FeatureConfig)
    job.check_paths(cfg)
    job.check_start(cfg, load, processor)
    set_seed(cfg.seed)
    return cfg


def open_zones(cfg: job.FeatureConfig) -> tuple[dict[str, ff.Film], ff.ZoneTable, str]:
    """The frontal films of C01, the checked C07 without test films, and the split hash."""
    if cfg.include_test:
        raise ValueError("this check is made without test films: include_test must be false")
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    films, test, _ = job.select_films(cfg, split_df)
    return films, ff.check_zone_table(cfg.zones, h, films.keys(), test), h


def machine(cfg: job.FeatureConfig, fixed: dict) -> dict[str, object]:
    """What a result depends on besides the films: versions, GPU, CPU and the settings of the calculation."""
    return {**fixed["versions"], "gpu": job.gpu_name(cfg.encoder), "cpu": job.cpu_name(), "cpu_cores": os.cpu_count(),
            "workers": cfg.workers, "attention": cfg.encoder.attention, "batch_size": cfg.encoder.batch_size,
            **fixed["deterministic"]}


# ---------------------------------------------------------------------------------------------
# fetch (R1)
# ---------------------------------------------------------------------------------------------

def fetch(config: str, get: Callable = urllib.request.urlopen) -> None:
    """Download the three encoder files into ``encoder.folder``. A file gets its name only if its SHA-256 is the one in
    the config. A file that is there already and fits is kept. ``get`` opens an address (for the tests)."""
    spec = load_config(config, job.FeatureConfig).encoder
    spec.folder.mkdir(parents=True, exist_ok=True)
    for name in ENCODER_FILES:
        path, tmp = spec.folder / name, spec.folder / f"{name}.tmp"
        if not path.exists() or ff.file_sha(path) != spec.sha256[name]:
            with get(f"https://huggingface.co/{spec.id}/resolve/{spec.revision}/{name}") as source, open(
                    tmp, "wb") as target:
                shutil.copyfileobj(source, target)
            if ff.file_sha(tmp) != spec.sha256[name]:
                tmp.unlink()
                raise ValueError(f"{name}: the downloaded file does not have the SHA-256 of the config")
            os.replace(tmp, path)
        show(name, f"{path.stat().st_size} bytes, SHA-256 as in the config")
    check_files(spec)


# ---------------------------------------------------------------------------------------------
# tokens (R3)
# ---------------------------------------------------------------------------------------------

def tokens(config: str, places: int = 6, load: Callable = load_encoder, processor: Callable = load_processor) -> dict:
    """Is token 1 + row x 37 + column the patch at (row, column)?

    One patch of an invented picture is turned into its negative, and the picture goes through the model with and
    without the change. The token of this patch has to change most. The places have a row that differs from the
    column, so an exchange of rows and columns is noticed. Raises RuntimeError if one place is wrong.
    """
    cfg = settings(config, load, processor)
    spec = cfg.encoder
    grid, patch = spec.input_size // spec.patch_size, spec.patch_size
    rng = np.random.default_rng(cfg.seed)
    grey = np.kron(rng.integers(60, 200, (grid, grid)), np.ones((patch, patch))) + rng.normal(0, 4, (grid * patch,) * 2)
    grey = grey.clip(0, 255).astype(np.uint8)
    every = [(r, c) for r in range(grid) for c in range(grid) if r != c]
    with recorded(cfg, "tokens") as m:
        check_files(spec)
        fix_calculation()
        model, tool = load(spec), processor(spec)
        blank = to_pixels(blank_image(spec.input_size), spec, tool)
        wrong, shares = 0, []
        for i in rng.permutation(len(every))[:places]:
            row, col = every[i]
            other = grey.copy()
            part = np.s_[row * patch:(row + 1) * patch, col * patch:(col + 1) * patch]
            other[part] = 255 - other[part]
            _, both = embed_batch(model, [to_pixels(x, spec, tool) for x in (grey, other)], blank, spec)
            change = (both[1] - both[0]).norm(dim=1).cpu().numpy()
            wrong += int(change.argmax()) != row * grid + col
            shares.append(float(np.sort(change)[-2] / change.max()))
        m |= {"n_places": len(shares), "n_wrong_places": wrong,
              "second_largest_change": round(max(shares), 3),                        # as a share of the largest one
              "result": "not as expected" if wrong else "as expected"}
        for k, v in m.items():
            show(k, v)
        if wrong:
            raise RuntimeError(f"the order of the tokens is not as expected at {wrong} of {len(shares)} places")
    return m


# ---------------------------------------------------------------------------------------------
# repeat (R18)
# ---------------------------------------------------------------------------------------------

def differences(a: np.ndarray, b: np.ndarray, name: str) -> dict[str, float]:
    """How many values differ, and the largest difference."""
    if a.shape != b.shape:
        raise NotRepeatableError(f"the shard has {len(b)} rows, and {len(a)} before")
    largest = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max(initial=0))
    return {f"n_different_{name}": int((a != b).sum()), f"largest_difference_{name}": largest}


def repeat(config: str, shard: int = 0, stored: bool = False, load: Callable = load_encoder,
           processor: Callable = load_processor) -> dict:
    """Make one shard twice, each time with new workers and a model loaded anew, and compare all values: in float32
    before the rounding, and in float16. With ``stored``: make it once and compare it with the shard in shard_dir, in
    float16 only. Nothing in shard_dir is changed.

    Raises NotRepeatableError if one value differs in float16. The limit ``repeat_max_difference`` is the second
    condition of the task card. It is only reported: KVS and Saad decide what happens then.
    """
    cfg = settings(config, load, processor)
    films, table, h = open_zones(cfg)
    folder = Path(cfg.shard_dir)
    with recorded(cfg, "repeat", h) as m:
        shards = job.plan_shards([films[name] for name in table.ids], cfg.shard_size, "shard", "non-test")
        if not 0 <= shard < len(shards):
            raise ValueError(f"there are {len(shards)} shards, from 0 to {len(shards) - 1}")
        check_files(cfg.encoder)
        fixed = ff.fixed_fields(cfg.encoder, fix_calculation(), h, cfg.shard_size)
        m |= machine(cfg, fixed)
        if stored:
            ff.check_fixed(folder, fixed)
            passes = [np.load(folder / f"{shards[shard].stem}.npy")]
        else:
            passes = []
        while len(passes) < 2:
            with job.open_tools(cfg, load, processor) as tools:
                passes.append(job.shard_values(shards[shard].films, table, tools, half=stored).values)
        m |= {"n_films": len(shards[shard].films), "n_rows": len(passes[0]), "n_values": passes[0].size}
        if not stored:
            m |= differences(*passes, "float32")
            passes = [to_float16(values) for values in passes]
        m |= differences(*passes, "float16")
        n, largest, limit = m["n_different_float16"], m["largest_difference_float16"], cfg.repeat_max_difference
        if n:
            m["result"] = f"different; the largest difference is {'' if largest < limit else 'not '}below {limit}"
        else:
            m["result"] = "equal in every bit" + (" of float16, but not of float32" if m.get("n_different_float32")
                                                  else "")
        for k, v in m.items():
            show(k, v)
        if n:
            raise NotRepeatableError(f"{n} of {m['n_values']} values differ in float16. Stop here: KVS and Saad decide")
    return m


# ---------------------------------------------------------------------------------------------
# speed (R19)
# ---------------------------------------------------------------------------------------------

def make_film(number: int, seed: int, shape: tuple[int, int], folder: str) -> list[dict]:
    """One invented 8-bit JPG and its nine zones -> the rows of C07. Runs in a worker process."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.synthetic_features import draw, jpg
    from tests.synthetic_zones import FORMS, make_masks

    rng = np.random.default_rng([seed, number])
    grey = (draw(rng, shape).astype(np.int16) + rng.integers(-40, 60)).clip(0, 255).astype(np.uint8)
    (Path(folder) / f"film_{number:05d}.jpg").write_bytes(jpg(grey))
    masks = make_masks(rng, shape, FORMS[number % len(FORMS)])
    return make_zones(f"syn:zq{number:06d}", masks["right"], masks["left"], masks["heart"], 0.9, 0.7, 0.15)


def make_inputs(cfg: job.FeatureConfig, folder: Path) -> tuple[Path, list[FilmJob]]:
    """Films, C01, C05, C07 and a config for the feature script in ``folder``. The config has the settings of ``cfg``;
    only the paths, the id prefix and the run type are others."""
    speed, xrays = cfg.speed, folder / "xrays"
    xrays.mkdir()
    one = functools.partial(make_film, seed=cfg.seed, shape=speed.shape, folder=str(xrays))
    with ff.worker_pool(cfg.workers) as pool:
        films = list(pool.map(one, range(speed.films)))
    rows, cols = speed.shape
    names = [film[0]["dicom_id"] for film in films]
    images = pd.DataFrame([{
        "dicom_id": name, "subject_id": name, "study_id": name, "source": "syn", "view": "PA", "posture": "erect",
        "study_date": None, "study_time": None, "rows": rows, "cols": cols, "path": f"film_{i:05d}.jpg",
        "is_frontal": True} for i, name in enumerate(names)])
    split = pd.DataFrame({"subject_id": names, "split": "fit", "held_out_benchmark": False})
    paths = {name: str(folder / f"{name}.parquet") for name in ("images", "split", "zones")}
    write_table("images", images, paths["images"])
    write_table("split", split, paths["split"])
    write_table("zones", pd.DataFrame([row for film in films for row in film]), paths["zones"], split_hash(split))
    ours = cfg.model_dump(mode="json") | paths | {
        "run_type": "synthetic", "id_prefix": "syn:", "images_root": str(xrays), "include_test": False,
        "experiment": f"{cfg.experiment}-speed", "index": str(folder / "c08/features_index.parquet"),
        "shard_dir": str(folder / "c08/shards"), "side": str(folder / "c08/zone_visibility.parquet"),
        "runs_dir": str(folder / "runs")}
    path = folder / "features.yaml"
    path.write_text(yaml.safe_dump(ours))
    jobs = [FilmJob(xrays / f"film_{i:05d}.jpg", rows, cols, tuple(
        ZoneMask(r["zone"], r["area_px"], tuple(r["bbox"]), r["mask_rle"]) for r in film)) for i, film in
        enumerate(films[:8])]
    return path, jobs


def share_of_time(jobs: list[FilmJob], spec, processor: Callable) -> dict[str, float]:
    """What a worker does with its time, measured with a few films in this process: only an explanation."""
    tool, spent = processor(spec), dict.fromkeys(("reading", "processor", "masks"), 0.0)
    for film in jobs:
        a = time.perf_counter()
        grey = read_grey(film.path, film.rows, film.cols)
        b = time.perf_counter()
        to_pixels(grey, spec, tool)
        c = time.perf_counter()
        geo = geometry(film.rows, film.cols, spec.input_size, spec.patch_size)
        for zone in film.zones:
            zone_weights(zone.mask_rle, zone.bbox, zone.area_px, geo)
        for name, seconds in (("reading", b - a), ("processor", c - b), ("masks", time.perf_counter() - c)):
            spent[name] += seconds
    return {name: round(seconds / sum(spent.values()), 3) for name, seconds in spent.items()}


def projection(films: int, seconds: float, target_films: int, limit_hours: float) -> dict[str, object]:
    """Films per second of the whole script, and the hours of the real run at this speed."""
    hours = seconds / films * target_films / 3600
    return {"films": films, "seconds": round(seconds, 2), "films_per_second": round(films / seconds, 4),
            "needed_films_per_second": round(target_films / limit_hours / 3600, 4), "target_films": target_films,
            "projected_hours": round(hours, 2), "limit_hours": limit_hours,
            "result": "within the limit" if hours <= limit_hours else
                      "above the limit: the real run waits for KVS's decision"}


def speed(config: str, load: Callable = load_encoder, processor: Callable = load_processor) -> dict:
    """Run the feature script on invented films, from start to end, and project the hours of the real run.

    The time to make the films does not count. Loading the encoder counts in full, so a short measurement looks slower
    than the real run, never faster. Only the films per second of the whole script are judged; everything else
    explains them.
    """
    cfg = settings(config, load, processor)
    if cfg.speed is None:
        raise ValueError("the config has no part speed")
    plan = cfg.speed
    with recorded(cfg, "speed") as m, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path, jobs = make_inputs(cfg, folder)
        size = sum(p.stat().st_size for p in (folder / "xrays").iterdir()) / plan.films / 1e6
        start = time.perf_counter()
        run = job.main(str(path), load, processor)
        seconds = time.perf_counter() - start
        if run["n_zones_with_feature"] != len(ALL_ZONES) * plan.films:
            raise RuntimeError("not every invented zone got a feature, so the time says nothing")
        import torch

        gpu = cfg.encoder.device == "cuda"
        disk = sum(p.stat().st_size for p in (folder / "c08").rglob("*") if p.is_file()) / plan.films
        planned, reading = plan.file_mb[0] <= size <= plan.file_mb[1], run["seconds"]["reading and masks, all workers"]
        m |= machine(cfg, ff.fixed_fields(cfg.encoder, fix_calculation(), run["split_hash"], cfg.shard_size))
        m |= projection(plan.films, seconds, plan.target_films, plan.limit_hours) | {
            "n_zones_with_feature": run["n_zones_with_feature"], "shape": list(plan.shape),
            "mean_file_mb": round(size, 4), "mean_file_size": "as planned" if planned else "not as planned",
            "films_per_second_of_each_side": {
                "reading and masks": round(plan.films * cfg.workers / reading, 3),
                "model": round(plan.films / run["seconds"]["model"], 3)},
            "share_of_time_in_a_worker": share_of_time(jobs, cfg.encoder, processor),
            "seconds_of_the_script": run["seconds"],
            "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if gpu else "no GPU",
            "projected_disk_gb": round(disk * plan.target_films / 1e9, 1)}
        for k, v in m.items():
            show(k, v)
        show("speed", f"{m['films_per_second']} films per second, {m['projected_hours']} hours, {m['result']}")
    return m


# ---------------------------------------------------------------------------------------------
# cut and figure (R21)
# ---------------------------------------------------------------------------------------------

def pick(cfg: job.FeatureConfig, films: dict[str, ff.Film], table: ff.ZoneTable, n: int) -> list[ff.Film]:
    """Some films of C07 whose image can be used, chosen with the config seed, in the order of their ids."""
    found = []
    for i in np.random.default_rng(cfg.seed).permutation(len(table.ids)):
        film = films[table.ids[i]]
        try:
            read_grey(film.path, film.rows, film.cols)
        except ImageProblem:
            continue
        found.append(film)
        if len(found) == n:
            break
    return sorted(found, key=lambda film: film.dicom_id)


def largest_part(rows: int, cols: int, high: int, wide: int) -> tuple[slice, slice]:
    """The largest part of a film with the shape high : wide, in its middle. All in pixels."""
    if rows * wide > cols * high:
        rows_new, cols_new = min(rows, round(cols * high / wide)), cols
    else:
        rows_new, cols_new = rows, min(cols, round(rows * wide / high))
    top, left = (rows - rows_new) // 2, (cols - cols_new) // 2
    return slice(top, top + rows_new), slice(left, left + cols_new)


def cut(config: str, load: Callable = load_encoder, processor: Callable = load_processor) -> dict:
    """Cut a few films and their masks in the same way to a tall or a wide shape, and run the feature script on them.

    Everything lies in ``cut.folder``: images, C01, C07, the config features.yaml and C08. The NIH films are square, so
    only this run shows the crop with the real encoder.
    """
    cfg = settings(config, load, processor)
    if cfg.cut is None:
        raise ValueError("the config has no part cut")
    folder, (long, short) = Path(cfg.cut.folder), sorted(cfg.cut.shape, reverse=True)
    films, table, h = open_zones(cfg)
    chosen = pick(cfg, films, table, cfg.cut.films)
    (folder / "xrays").mkdir(parents=True, exist_ok=True)
    c01 = read_table("images", cfg.images, split_df=read_table("split", cfg.split)).set_index("dicom_id")
    images, rows, shapes = [], [], []
    for i, (name, zones) in enumerate(ff.film_zones(table, [film.dicom_id for film in chosen])):
        film, tall = films[name], i % 2 == 0
        part = largest_part(film.rows, film.cols, *((long, short) if tall else (short, long)))
        grey = read_grey(film.path, film.rows, film.cols)[part]
        new = f"{name}-{'tall' if tall else 'wide'}"
        Image.fromarray(grey).save(folder / f"xrays/film_{i:03d}.png")
        images.append({**c01.loc[name].to_dict(), "dicom_id": new, "path": f"film_{i:03d}.png",
                       "rows": grey.shape[0], "cols": grey.shape[1]})
        shapes.append(grey.shape)
        for zone in zones:
            mask = decode_rle(zone.mask_rle, (film.rows, film.cols))[part]
            rows.append({"dicom_id": new, "zone": zone.zone, "area_px": int(mask.sum()), "bbox": zone_bbox(mask),
                         "rca_dice": float("nan"), "quality_ok": False, "mask_rle": encode_rle(mask)})
    write_table("images", pd.DataFrame(images)[c01.reset_index().columns], folder / "images.parquet")
    write_table("zones", pd.DataFrame(rows).sort_values("dicom_id", kind="stable", ignore_index=True),
                folder / "zones.parquet", split_hash=h)
    ours = cfg.model_dump(mode="json") | {
        "experiment": f"{cfg.experiment}-cut", "images": str(folder / "images.parquet"),
        "zones": str(folder / "zones.parquet"), "images_root": str(folder / "xrays"),
        "index": str(folder / "c08/features_index.parquet"), "shard_dir": str(folder / "c08/shards"),
        "side": str(folder / "c08/zone_visibility.parquet"), "speed": None, "cut": None, "figure": None}
    path = folder / "features.yaml"
    path.write_text(yaml.safe_dump(ours))
    show("cut films", f"{sum(r > c for r, c in shapes)} tall, {sum(r < c for r, c in shapes)} wide")
    show("sizes, rows x columns", ", ".join(sorted({f"{r} x {c}" for r, c in shapes})))
    return job.main(str(path), load, processor)


def seen_by_encoder(cfg: job.FeatureConfig, n: int, processor: Callable) -> list[tuple[ff.Film, np.ndarray, np.ndarray,
                                                                                         np.ndarray]]:
    """For a few films: the film, its picture after resize and crop (grey, 0 to 255), the weights of its zones (zones,
    grid, grid) and their visible shares; all from ``features.prepare``, as in the run."""
    films, table, _ = open_zones(cfg)
    spec, tool, out = cfg.encoder, processor(cfg.encoder), []
    chosen = pick(cfg, films, table, n)
    for name, zones in ff.film_zones(table, [film.dicom_id for film in chosen]):
        film = films[name]
        ready = prepare(FilmJob(film.path, film.rows, film.cols, zones), spec, tool)
        grey = (ready.pixels[0] * spec.processor.image_std[0] + spec.processor.image_mean[0]) * 255
        grid = spec.input_size // spec.patch_size
        out.append((film, grey.clip(0, 255), ready.weights.reshape(-1, grid, grid), ready.visible))
    return out


def draw_weights(ax, grey: np.ndarray, weights: np.ndarray, patch: int, fill: float = 0.55) -> None:
    """A picture with the weights of the zones: the more a zone covers a patch, the stronger its colour."""
    picture = np.repeat(grey[:, :, None].astype(float), 3, axis=2)
    for zone, share in zip(ALL_ZONES, weights, strict=True):
        alpha = fill * np.kron(share, np.ones((patch, patch)))[:, :, None]
        picture = (1 - alpha) * picture + alpha * 255 * np.array(to_rgb(COLOURS[zone if zone == "CS" else zone[1:]]))
    ax.imshow(picture.round().astype(np.uint8), interpolation="nearest")
    for zone, share in zip(ALL_ZONES, weights, strict=True):
        if share.any():
            y, x = (float((share * at).sum() / share.sum() + 0.5) * patch for at in np.indices(share.shape))
            ax.text(x, y, zone, color="white", fontsize=8, fontweight="bold", ha="center", va="center",
                    path_effects=[withStroke(linewidth=1.8, foreground="black")])


def panel_note(weights: np.ndarray, visible: np.ndarray) -> str:
    """How many zones of a film the crop cuts, and how many are not in the picture, and why.

    Inputs: weights (zones, grid, grid) and visible shares (zones; NaN for an empty zone), as from ``prepare``.
    """
    shown, empty = weights.any(axis=(1, 2)), np.isnan(visible)
    return (f"{int((shown & (visible < 1 - 1e-6)).sum())} of {len(visible)} zones are cut by the crop\n"
            f"not shown: {int(empty.sum())} empty, {int((~shown & ~empty).sum())} outside the crop")


def figure(config: str, processor: Callable = load_processor) -> dict:
    """Draw films as the encoder sees them, without and with the weights of their zones. It shows numbers, never ids."""
    cfg = settings(config, processor=processor)
    if cfg.figure is None:
        raise ValueError("the config has no part figure")
    runs = [(cfg, "")]
    if cfg.cut and (other := Path(cfg.cut.folder) / "features.yaml").exists():
        runs.append((load_config(other, job.FeatureConfig), ", cut to another shape"))
    films = [(*seen, note) for run, note in runs for seen in seen_by_encoder(run, cfg.figure.films, processor)]
    n_rows = -(-len(films) // 2)
    fig = Figure(figsize=(16, 4.5 * n_rows + 1.2), layout="constrained")
    axes = fig.subplots(n_rows, 4, squeeze=False).reshape(-1, 2)
    for ax in axes.ravel():
        ax.axis("off")
    for number, ((film, grey, weights, visible, note), (left, right)) in enumerate(
            zip(films, axes, strict=False), start=1):
        left.imshow(grey, cmap="gray", vmin=0, vmax=255)
        left.set_title(f"{number}: {film.rows} x {film.cols} pixels{note}", fontsize=10)
        draw_weights(right, grey, weights, cfg.encoder.patch_size)
        right.set_title(f"{number}: weights; {panel_note(weights, visible)}", fontsize=10)
    fig.suptitle(f"What the encoder sees: {len(films)} films after resize and crop to {cfg.encoder.input_size} x "
                 f"{cfg.encoder.input_size}, and the share of each patch that a zone covers\nR and L are the patient's "
                 "right and left side; R lies on the left of the image", fontsize=12)
    names = MEANING | {"CS": "heart (white)"}
    fig.legend(handles=[Patch(facecolor=COLOURS[k], edgecolor="#555555", label=v) for k, v in names.items()],
               loc="outside lower center", ncols=len(names), fontsize=11, frameon=False)
    save_figure(fig, cfg.figure.path)
    m = {"n_films": len(films), "n_films_cut": sum(bool(note) for *_, note in films)}
    for k, v in m.items():
        show(k, v)
    show("figure", cfg.figure.path)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("fetch", "tokens", "repeat", "speed", "cut", "figure"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0, help="repeat: number of the shard, from 0")
    ap.add_argument("--stored", action="store_true", help="repeat: compare with the stored shard")
    a = ap.parse_args()
    if a.command == "repeat":
        repeat(a.config, a.shard, a.stored)
    else:
        {"fetch": fetch, "tokens": tokens, "speed": speed, "cut": cut, "figure": figure}[a.command](a.config)
