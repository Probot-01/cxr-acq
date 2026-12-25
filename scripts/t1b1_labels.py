"""T1.B1: read every report with the reader N1 -> C06 (labels per study, finding and zone).

Usage: python scripts/t1b1_labels.py [--config configs/shared/n1_synthetic.yaml]

Reads C02 studies, the C05 split and the report files; an ImaGenome table is optional. Test patients are
removed before any report is opened, unless ``include_test: true`` and the test lock is open (D-T1B1-2).
Works in shards: a stopped run continues where it stopped, and refuses to mix shards of different inputs.
Shards with reports that were missing or unreadable are read again, so later files do not stay out of C06.
Writes C06, the label distribution table and a run record. With ``pilot_studies`` > 0 it reads a seeded sample
of fit studies into its own folder and never writes C06. Report text is never written, printed or logged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

import cxr.shared.reports_n1 as n1
from cxr.config import load_config
from cxr.runs import end_run, start_run
from cxr.shared.contracts import get_contract
from cxr.shared.io import read_table, split_hash, write_table
from cxr.utils import set_seed

log = logging.getLogger("t1b1")
INVENTED = ("syn:", "fx:")
PROCESSED = "data/processed"
TOTALS = ("n_read", "n_clauses", "n_unique_clauses")
TRY_AGAIN = {"missing_file", "unreadable"}               # the file may be there by now


class NothingReadError(RuntimeError):
    """No report could be read, so there is nothing to write."""


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class LabelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_type: Literal["real", "synthetic"]
    seed: int = Field(0, ge=0)
    paper: str = Field("shared", pattern="^(p1|p2|shared)$")
    experiment: str = "T1.B1"
    dataset: Dataset
    studies: str
    split: str
    report_root: str
    imagenome: str | None = None
    include_test: bool = False
    pilot_studies: int = Field(0, ge=0)
    pilot_dir: str
    shard_size: int = Field(ge=1)
    shard_dir: str
    out: str
    out_distribution: str
    settings: n1.N1Settings

    @model_validator(mode="after")
    def _real_run(self) -> LabelConfig:
        if self.run_type == "real" and self.settings.backend == "double":
            raise ValueError("a real run refuses the test double")
        return self


# ---------------------------------------------------------------------------------------------
# gatekeeping
# ---------------------------------------------------------------------------------------------

def _inside(path: str | Path, folder: str | Path) -> bool:
    return Path(path).resolve().is_relative_to(Path(folder).resolve())


def output_paths(cfg: LabelConfig) -> dict[str, Path]:
    """Where this run writes. A pilot keeps to its own folder, a synthetic run stays out of data/processed."""
    pilot = Path(cfg.pilot_dir)
    if cfg.pilot_studies:
        out = {"labels": pilot / "labels_n1_pilot.parquet", "distribution": pilot / "distribution.csv",
               "shards": pilot / "shards"}
        for final in (cfg.out, cfg.out_distribution, cfg.shard_dir):
            if _inside(final, pilot):
                raise ValueError(f"the pilot folder {pilot} holds a path of the full run: {final}")
    else:
        out = {"labels": Path(cfg.out), "distribution": Path(cfg.out_distribution), "shards": Path(cfg.shard_dir)}
    if cfg.run_type == "synthetic":
        for p in (cfg.out, cfg.out_distribution, cfg.shard_dir, cfg.pilot_dir):
            if _inside(p, PROCESSED):
                raise ValueError(f"a synthetic run must not write to {PROCESSED}: {p}")
    return out


def select_studies(cfg: LabelConfig, split_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Studies whose reports may be opened, sorted by study_id, and how many were left out."""
    studies = read_table("studies", cfg.studies, split_df=split_df, allow_test=cfg.include_test)
    left_out = {"n_test_left_out": pq.read_metadata(cfg.studies).num_rows - len(studies)}
    if cfg.run_type == "real" and any(studies[c].str.startswith(INVENTED).any() for c in ("study_id", "subject_id")):
        raise ValueError("a real run refuses invented studies (ids that start with syn: or fx:)")
    known = studies["subject_id"].isin(set(split_df["subject_id"]))
    left_out["n_subject_not_in_split"] = int((~known).sum())
    studies = studies[known].sort_values("study_id")
    if cfg.pilot_studies:
        fit = set(split_df.loc[split_df["split"] == "fit", "subject_id"])
        studies = studies[studies["subject_id"].isin(fit)]
        pick = np.random.default_rng(cfg.seed).permutation(len(studies))[: cfg.pilot_studies]
        studies = studies.iloc[np.sort(pick)]
    return studies.reset_index(drop=True), left_out


def read_imagenome(path: str | None, study_ids: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    """{study_id: [(region, finding, state)]} for the selected studies only."""
    if not path:
        return {}
    t = pd.read_csv(path, dtype=str, usecols=["study_id", "region", "finding", "state"])
    t = t[t["study_id"].isin(study_ids)]
    return {s: list(g[["region", "finding", "state"]].itertuples(index=False, name=None))
            for s, g in t.groupby("study_id")}


# ---------------------------------------------------------------------------------------------
# fingerprint: what the shards were made from
# ---------------------------------------------------------------------------------------------

def _sha(*parts: bytes) -> str:
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def _file_sha(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _code(path: str | Path) -> bytes:
    return Path(path).read_bytes().replace(b"\r\n", b"\n")         # the same for Windows and Linux checkouts


def code_version() -> str:
    return _sha(_code(n1.__file__), _code(__file__))


def fingerprint(cfg: LabelConfig, current_split: str) -> dict[str, str]:
    """The six parts that must not change between two sessions of one run (R18)."""
    rest = cfg.model_dump(exclude={"dataset": True, "studies": True, "split": True, "imagenome": True,
                                   "settings": {"backend"}})
    zones = _code(n1.resolve(cfg.settings.zones_file))
    b, weights = n1.backend(), ""
    if chexbert := cfg.settings.chexbert if b.name == "chexbert" else None:
        weights = _file_sha(n1.resolve(chexbert.checkpoint))
        given = chexbert.sha256_converted or chexbert.sha256_original
        if given and given.lower() != weights:
            raise ValueError("the checkpoint is not the file whose SHA-256 is in the config")
    return {"split hash": current_split,
            "input tables": _sha(*(_file_sha(p).encode() for p in (cfg.studies, cfg.imagenome) if p)),
            "config": _sha(json.dumps(rest, sort_keys=True).encode(), zones),
            "dataset": f"{cfg.dataset.name} {cfg.dataset.version}",
            "backend": f"{b.name} {b.version} {b.status} {weights}".strip(),
            "code version": code_version()}


def open_shards(folder: Path, now: dict[str, str]) -> None:
    """Create the shard folder, or check that its shards were made from the same inputs."""
    note = folder / "fingerprint.json"
    if note.exists():
        old = json.loads(note.read_text())
        changed = [k for k in now if old.get(k) != now[k]]
        if changed:
            raise ValueError(f"cannot continue the shards in {folder}, different {', '.join(changed)}: "
                             "use another shard_dir, or remove the folder to start again")
    elif folder.exists() and any(folder.glob("shard_*")):
        raise ValueError(f"{folder} holds shards without a fingerprint")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        _write_json(note, now)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# one shard
# ---------------------------------------------------------------------------------------------

def read_one(root: Path, report_path: str | None) -> tuple[str | None, str | None]:
    """(raw text, None) or (None, reason)."""
    if report_path is None or pd.isna(report_path):
        return None, "no_path"
    path = root / report_path
    if not path.exists():
        return None, "missing_file"
    try:
        raw = n1.read_report(path)
    except OSError:
        return None, "unreadable"
    return (raw, None) if raw.strip() else (None, "empty_file")


def label_shard(studies: pd.DataFrame, root: Path, regions: dict[str, list]) -> tuple[list[dict], dict]:
    """C06 rows and totals of some studies. Reports are read one at a time; only their clauses stay in memory, and
    every different clause is labelled once."""
    texts: dict[str, n1.StudyText] = {}
    no_rows: dict[str, str] = {}
    counts: Counter = Counter()
    kinds: Counter = Counter()
    for study, path in zip(studies["study_id"], studies["report_path"], strict=True):
        raw, reason = read_one(root, path)
        if raw is not None:
            text = n1.study_clauses(raw)
            reason = text.reason and text.reason.replace(" ", "_")
            if reason is None:
                texts[study] = text
                kinds[text.section_type] += 1
        if reason is not None:
            no_rows[study] = reason
    every = [c for t in texts.values() for _, _, c in t.clauses]
    unique = list(dict.fromkeys(every))
    labels = dict(zip(unique, n1.label_clauses(unique), strict=True))
    rows: list[dict] = []
    for study, text in texts.items():
        res = n1.label_study(study, text, [labels[c] for _, _, c in text.clauses], regions.get(study, ()))
        rows += res.rows
        counts.update(res.counts)
    return rows, {"no_rows": no_rows, "counts": dict(counts), "section_types": dict(kinds), "n_read": len(texts),
                  "n_clauses": len(every), "n_unique_clauses": len(unique)}


def run_shards(cfg: LabelConfig, studies: pd.DataFrame, folder: Path, split: str) -> tuple[list[Path], dict]:
    """Label all shards that are not complete yet, and again those with reports that could not be opened. A shard is
    complete once its .json exists."""
    regions = read_imagenome(cfg.imagenome, set(studies["study_id"]))
    tables: list[Path] = []
    total: dict = {k: 0 for k in TOTALS}
    sums = {k: Counter() for k in ("no_rows", "counts", "section_types")}
    reused = redone = read_now = 0
    started = time.perf_counter()
    starts = range(0, len(studies), cfg.shard_size)
    for i, a in enumerate(starts):
        note, table = folder / f"shard_{i:05d}.json", folder / f"shard_{i:05d}.parquet"
        info = json.loads(note.read_text()) if note.exists() else None
        if info and TRY_AGAIN & set(info["no_rows"].values()):
            note.unlink()                              # from here on the old table no longer counts
            redone, info = redone + 1, None
        if info:
            reused += 1
        else:
            rows, info = label_shard(studies.iloc[a: a + cfg.shard_size], Path(cfg.report_root), regions)
            if rows:
                tmp = table.with_name(table.name + ".tmp")
                write_table("labels_n1", pd.DataFrame(rows), tmp, split_hash=split)
                os.replace(tmp, table)
            _write_json(note, info)
            read_now += info["n_read"]
        if info["n_read"]:
            tables.append(table)
        for k in TOTALS:
            total[k] += info[k]
        sums["no_rows"].update(info["no_rows"].values())
        for k in ("counts", "section_types"):
            sums[k].update(info[k])
        log.info("shard %d of %d: %d reports read, %d without rows", i + 1, len(starts), info["n_read"],
                 len(info["no_rows"]))
    if redone:
        log.info("%d shards were redone because they had missing or unreadable reports", redone)
    seconds = time.perf_counter() - started
    return tables, {**total, **{k: dict(v) for k, v in sums.items()}, "n_shards": len(starts),
                    "n_shards_reused": reused, "n_shards_redone": redone, "seconds": round(seconds, 3),
                    "reports_per_second": round(read_now / seconds, 2) if read_now else 0.0}


# ---------------------------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------------------------

def merge(tables: list[Path], n_read: int, path: Path, split: str) -> pd.DataFrame:
    """All shards -> one C06 file. The file gets its name only when it is complete."""
    df = pd.concat([read_table("labels_n1", t, current_split_hash=split) for t in tables], ignore_index=True)
    pairs = sum(len(z) for z in n1.valid_pairs().values())
    if len(df) != n_read * pairs:
        raise ValueError(f"{len(df)} rows for {n_read} studies: expected {pairs} per study")
    tmp = path.with_name(path.name + ".tmp")
    write_table("labels_n1", df, tmp, split_hash=split)
    os.replace(tmp, path)
    return df


def distribution(df: pd.DataFrame) -> pd.DataFrame:
    """finding, state, n_rows, n_studies, n_zone_inferred: always 8 x 4 rows, zeros included."""
    cols = {c.name: c for c in get_contract("labels_n1").columns}
    every = pd.MultiIndex.from_product([n1.findings(), cols["state"].allowed], names=["finding", "state"])
    t = df.groupby(["finding", "state"]).agg(n_rows=("zone", "size"), n_studies=("study_id", "nunique"),
                                             n_zone_inferred=("zone_inferred", "sum"))
    return t.reindex(every, fill_value=0).astype(int).reset_index()


def report(m: dict) -> None:
    """Counts only: no text and no ids."""
    keys = ("run_type", "n_studies", "n_test_left_out", "n_read", "no_rows", "section_types", "states", "counts",
            "n_clauses", "n_unique_clauses", "n_shards", "n_shards_reused", "n_shards_redone", "device", "seconds",
            "reports_per_second")
    for k in keys:
        v = m[k]
        if isinstance(v, dict):
            print(f"{k}:")
            for name in v if k == "states" else sorted(v):
                print(f"  {name}: {v[name]}")
        else:
            print(f"{k}: {v}")


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, LabelConfig)
    paths = output_paths(cfg)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    studies, left_out = select_studies(cfg, split_df)
    n1.configure(Path(config).resolve())
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h)
    m: dict = {"run_type": cfg.run_type, "pilot": bool(cfg.pilot_studies), "dataset": cfg.dataset.model_dump(),
               "n_studies": len(studies), "n_test_left_out": left_out["n_test_left_out"]}
    try:
        b = n1.backend()
        m["backend"] = {"name": b.name, "version": b.version, "status": b.status}
        m["device"] = getattr(b, "device", "cpu")
        m["fingerprint"] = fingerprint(cfg, h)
        open_shards(paths["shards"], m["fingerprint"])
        if cfg.pilot_studies:
            (Path(cfg.pilot_dir) / "study_ids.txt").write_text("\n".join(studies["study_id"]) + "\n")
        tables, done = run_shards(cfg, studies, paths["shards"], h)
        m |= done
        if left_out["n_subject_not_in_split"]:
            m["no_rows"]["subject_not_in_split"] = left_out["n_subject_not_in_split"]
        if not tables:
            raise NothingReadError(f"none of {len(studies)} reports could be read: {m['no_rows']}")
        for p in (paths["labels"], paths["distribution"]):
            p.parent.mkdir(parents=True, exist_ok=True)
        table = distribution(merge(tables, m["n_read"], paths["labels"], h))
        table.to_csv(paths["distribution"], index=False, lineterminator="\n")
        m["states"] = {f: dict(zip(g["state"], g["n_rows"].tolist(), strict=True))
                       for f, g in table.groupby("finding", sort=False)}
        m["labels"], m["distribution"] = str(paths["labels"]), str(paths["distribution"])
        end_run(run, m)
    except BaseException as e:                       # also a stop by hand; the message may not be repeated here
        end_run(run, {**m, "error": type(e).__name__}, status="failed")
        raise
    report(m)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/n1_synthetic.yaml")
    main(ap.parse_args().config)
