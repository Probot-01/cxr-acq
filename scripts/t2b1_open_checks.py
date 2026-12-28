"""T2.B1: two checks that need no patient data.

Usage:
  python scripts/t2b1_open_checks.py benchmark [--films 5] [--workers 1 2]
      Time and memory of the real step (make_shard) on large invented masks, projected to all of MIMIC.
  python scripts/t2b1_open_checks.py nih
      Our zones of the open NIH films against the ones of scripts/devrun_nih.py. Run both scripts first.

Both write a run record and print counts only.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import t2b1_zones as job

import cxr.shared.chexmask as cm
import cxr.shared.zone_checks as zc
from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.contracts import get_contract, validate
from cxr.shared.io import read_table, split_hash, write_table
from cxr.shared.zones import ALL_ZONES
from cxr.utils import set_seed

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC, NIH = "configs/shared/chexmask_zones_synthetic.yaml", "configs/devrun/nih_zones.yaml"


def peak_mb() -> float:
    """The most memory this process has used so far, in MB."""
    if sys.platform != "win32":
        lines = Path("/proc/self/status").read_text().splitlines()
        return next(int(x.split()[1]) for x in lines if x.startswith("VmHWM")) / 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "pagefile", "peak_pagefile")]

    kernel, info = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi").GetProcessMemoryInfo
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters(cb=ctypes.sizeof(Counters))
    if not info(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("the memory of this process cannot be read")
    return c.peak / 2**20


def measured(x: cm.Job) -> tuple[float, float, int]:
    """Make one shard in a worker process -> (seconds, peak MB of the process, usable films)."""
    t = time.perf_counter()
    info = cm.make_shard(x)
    return time.perf_counter() - t, peak_mb(), info["n_usable"]


def _invented(folder: Path, n: int, shape: tuple[int, int],
              cfg: job.ZoneConfig) -> tuple[list[tuple[cm.Film, cm.Place]], cm.Layout]:
    """Write a CheXmask file with ``n`` invented films and find its rows."""
    sys.path.insert(0, str(ROOT))
    from tests.synthetic_zones import FORMS, cells, csv_text, make_masks

    rng = np.random.default_rng(cfg.seed)
    rows = [{"dicom_id": f"zq{i:06d}"} | cells(rng, make_masks(rng, shape, FORMS[i % len(FORMS)])) for i in range(n)]
    path = folder / "masks.csv"
    path.write_text(csv_text(rows), encoding="utf-8", newline="")
    index = cm.index_rows(str(path), cfg.columns, {r["dicom_id"] for r in rows})
    return [(cm.Film(cfg.id_prefix + r["dicom_id"], r["dicom_id"], *shape, True), index.places[r["dicom_id"]][0])
            for r in rows], index.layout


def benchmark(config: str = SYNTHETIC, films: int | None = None, workers: list[int] | None = None) -> dict:
    """Time, memory and size for each number of workers, and the projected hours of the real run.

    Hours = target films x (seconds per film with the most workers measured / planned workers + seconds per film for
    joining the shards). The start of the processes, and reading the whole CheXmask file twice (SHA-256 and row
    positions), are not included. projected_memory_gb is for a program that loads the whole C07 file at once.
    """
    cfg = load_config(config, job.ZoneConfig)
    if cfg.run_type != "synthetic" or not cfg.benchmark:
        raise ValueError("the benchmark needs a synthetic config with the part benchmark")
    b, n = cfg.benchmark, films or cfg.benchmark.films
    set_seed(cfg.seed)
    run = start_run(cfg.model_dump(), cfg.paper, f"{cfg.experiment}-benchmark", cfg.seed, runs_dir=cfg.runs_dir)
    m: dict = {"cpu_cores": os.cpu_count(), "films": n, "shape": list(b.shape), "runs": []}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            todo, layout = _invented(folder, n, b.shape, cfg)
            for k in ("cpu_cores", "films", "shape"):
                job.show(k, m[k])
            size = max(1, n // 12)                                         # up to 12 shards, so 4 workers share evenly
            parts = [todo[a: a + size] for a in range(0, n, size)]
            for w in workers or b.workers:
                tables = [folder / f"shard_{i:05d}.parquet" for i in range(len(parts))]
                jobs = [cm.Job(p, str(folder / "masks.csv"), layout, cfg.settings, str(t), "benchmark")
                        for p, t in zip(parts, tables, strict=True)]
                t0 = time.perf_counter()
                with ProcessPoolExecutor(w, mp_context=multiprocessing.get_context("spawn")) as pool:
                    done = list(pool.map(measured, jobs))
                if sum(d[2] for d in done) != n:
                    raise RuntimeError("not all invented films gave usable zones")
                m["runs"].append({"workers": w, "seconds_per_film": round(sum(d[0] for d in done) / n, 3),
                                  "peak_mb_per_worker": round(max(d[1] for d in done)),
                                  "seconds_in_all": round(time.perf_counter() - t0, 1)})
                job.show(f"{w} workers", {k: v for k, v in m["runs"][-1].items() if k != "workers"})
            # joined from one shard, because shards of a few films cost more per film than the real ones
            whole, out = folder / "whole/shard_00000.parquet", folder / "zones.parquet"
            write_table("zones", pd.concat([cm.read_zones(t, "benchmark") for t in tables]), whole,
                        split_hash="benchmark")
            t0 = time.perf_counter()
            job.build([whole], n, out, "benchmark")
            m["build_seconds_per_film"] = round((time.perf_counter() - t0) / n, 5)
            m["disk_kb_per_film"] = round(out.stat().st_size / n / 1024, 1)
            m["memory_kb_per_film"] = round(read_table("zones", out).memory_usage(deep=True).sum() / n / 1024, 1)
        last = max(m["runs"], key=lambda r: r["workers"])
        m["projected_hours"] = round(
            b.target_films * (last["seconds_per_film"] / b.planned_workers + m["build_seconds_per_film"]) / 3600, 4)
        m |= {"target_films": b.target_films, "planned_workers": b.planned_workers, "limit_hours": b.limit_hours,
              "projected_disk_gb": round(b.target_films * m["disk_kb_per_film"] / 2**20, 1),
              "projected_memory_gb": round(b.target_films * m["memory_kb_per_film"] / 2**20, 1),
              "result": f"{'within' if m['projected_hours'] <= b.limit_hours else 'above'} the limit"}
        for k in ("build_seconds_per_film", "disk_kb_per_film", "memory_kb_per_film", "target_films",
                  "projected_disk_gb", "projected_memory_gb", "planned_workers", "projected_hours", "limit_hours",
                  "result"):
            job.show(k, m[k])
        end_run(run, m)
    except BaseException as e:
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    return m


def nih(config: str = NIH) -> dict:
    """Compare our C07 with the one of scripts/devrun_nih.py, which has no split hash and also covers test films.

    "equal" means: every row of every film that is not in test is the same, where only the RCA may differ by rounding
    (zone_checks.RCA_ROUNDING), and the films that only the other file has are the test films, no more and no fewer.
    Of the test films only the ids are read, to count them.
    """
    cfg = load_config(config, job.ZoneConfig)
    if cfg.run_type != "open":
        raise ValueError("the comparison needs the config of an open run")
    split_df = read_table("split", cfg.split)
    h, reference = split_hash(split_df), Path(job.DEVRUN) / "zones.parquet"
    run = start_run(cfg.model_dump(), cfg.paper, f"{cfg.experiment}-comparison", cfg.seed, split_hash=h,
                    runs_dir=cfg.runs_dir)
    m: dict = {}
    try:
        ours = cm.read_zones(cfg.out, h)
        images = pq.read_table(cfg.images, columns=["dicom_id", "subject_id"]).to_pandas()
        closed = images["subject_id"].isin(set(split_df.loc[split_df["split"] == "test", "subject_id"]))
        test = set(images.loc[closed, "dicom_id"])
        there = set(pq.read_table(reference, columns=["dicom_id"])["dicom_id"].to_pylist())
        theirs = pq.read_table(reference, filters=[("dicom_id", "in", sorted(there - test))]).to_pandas()
        validate(theirs, get_contract("zones"))
        left_out = there - set(ours["dicom_id"])
        m = {"n_test_films": len(test), "n_left_out": len(left_out), **zc.compare_zones(ours, theirs)}
        same = (left_out == test and m["n_films_only_ours"] == 0
                and m["n_rows_equal"] == m["n_rows_both"] == len(ALL_ZONES) * m["n_films_both"] == len(theirs))
        m["result"] = "equal" if same and m["n_films_both"] else "different"
        for k, v in m.items():
            job.show(k, v)
        end_run(run, m)
    except BaseException as e:
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("benchmark", "nih"))
    ap.add_argument("--config")
    ap.add_argument("--films", type=int, help="benchmark: number of invented films")
    ap.add_argument("--workers", type=int, nargs="+", help="benchmark: numbers of processes to try")
    a = ap.parse_args()
    if a.check == "benchmark":
        benchmark(a.config or SYNTHETIC, a.films, a.workers)
    elif nih(a.config or NIH)["result"] != "equal":
        sys.exit(1)
