"""Run records (contract C14): every script that produces a result calls start_run / end_run.

A run writes ``runs/<run_id>/config.yaml``, ``metrics.json``, ``env.json`` and appends one
row to ``runs/registry.csv``. Run ids look like ``p2-E2.2-20270315-a1b2c3d-s0``.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import subprocess
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import yaml

from cxr.shared.contracts import get_contract

RUNS_DIR = Path("runs")
_PACKAGES = ["numpy", "pandas", "pyarrow", "pydantic", "torch", "transformers", "scikit-learn",
             "lightgbm", "faiss-cpu", "pydicom"]


def git_commit(short: bool = True) -> str:
    try:
        args = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
        out = subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


@dataclass
class Run:
    run_id: str
    paper: str
    experiment: str
    seed: int
    dir: Path
    started: float
    started_utc: str
    git: str
    split_hash: str | None = None
    scorer_version: str | None = None
    feature_cache_hash: str | None = None
    extra: dict = field(default_factory=dict)


def make_run_id(paper: str, experiment: str, seed: int, commit: str, date: dt.date | None = None) -> str:
    date = date or dt.datetime.now(dt.UTC).date()
    return f"{paper}-{experiment}-{date:%Y%m%d}-{commit.split('-')[0]}-s{seed}"


def start_run(cfg: dict, paper: str, experiment: str, seed: int, split_hash: str | None = None,
              scorer_version: str | None = None, feature_cache_hash: str | None = None,
              runs_dir: Path | str | None = None) -> Run:
    """Create the run folder and write the config and environment."""
    if paper not in ("p1", "p2", "shared"):
        raise ValueError("paper must be p1, p2 or shared")
    root = Path(runs_dir) if runs_dir else RUNS_DIR
    commit = git_commit()
    run_id = make_run_id(paper, experiment, seed, commit)
    d = root / run_id
    n = 1
    while d.exists():  # same day, same commit, same seed: add a counter, never overwrite
        n += 1
        d = root / f"{run_id}-r{n}"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    (d / "env.json").write_text(json.dumps(package_versions(), indent=2))
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return Run(d.name, paper, experiment, seed, d, time.time(), now, commit, split_hash, scorer_version,
               feature_cache_hash)


def end_run(run: Run, metrics: dict, status: str = "ok") -> Path:
    """Write metrics.json and append the run to registry.csv. Returns the registry path."""
    if status not in ("ok", "failed"):
        raise ValueError("status must be ok or failed")
    wall = round(time.time() - run.started, 3)
    (run.dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str))
    row = {
        "run_id": run.run_id, "paper": run.paper, "experiment": run.experiment,
        "started_utc": run.started_utc,
        "ended_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "wall_seconds": wall, "git_commit": run.git, "seed": run.seed, "split_hash": run.split_hash or "",
        "scorer_version": run.scorer_version or "", "feature_cache_hash": run.feature_cache_hash or "",
        "status": status, "config_path": str(run.dir / "config.yaml"), "metrics_path": str(run.dir / "metrics.json"),
    }
    registry = run.dir.parent / "registry.csv"
    cols = get_contract("run_registry").column_names
    new = not registry.exists()
    with registry.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)
    return registry
