"""Master split (task T1.A2): one split for both papers, assigned per patient.

bucket = int(sha256(salt + subject_id)) mod 100; buckets map to fit / val / cal_p1 / cal_p2 / test
(config ``configs/shared/split.yaml``). Then every patient of a benchmark (MS-CXR, MS-CXR-T,
Chest ImaGenome gold, Lunguage) is moved to ``test`` with ``held_out_benchmark=True``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

import pandas as pd

SPLITS = ("fit", "val", "cal_p1", "cal_p2", "test")


def bucket(subject_id: str, salt: str) -> int:
    return int(hashlib.sha256((salt + subject_id).encode()).hexdigest(), 16) % 100


def check_buckets(buckets: Mapping[str, tuple[int, int]]) -> None:
    """Buckets must cover 0..99 exactly once and name only known splits."""
    seen: list[int] = []
    for name, (lo, hi) in buckets.items():
        if name not in SPLITS:
            raise ValueError(f"unknown split {name!r}")
        seen.extend(range(lo, hi + 1))
    if sorted(seen) != list(range(100)):
        raise ValueError("split buckets must cover 0..99 exactly once")


def assign_split(subject_ids: Iterable[str], salt: str, buckets: Mapping[str, tuple[int, int]]) -> pd.DataFrame:
    """Contract C05 before benchmark moves (held_out_benchmark all False)."""
    check_buckets(buckets)
    lookup = {b: name for name, (lo, hi) in buckets.items() for b in range(lo, hi + 1)}
    ids = sorted(set(subject_ids))
    return pd.DataFrame({"subject_id": ids, "split": [lookup[bucket(s, salt)] for s in ids],
                         "held_out_benchmark": False})


def move_benchmarks(split: pd.DataFrame, benchmark_subjects: Iterable[str]) -> pd.DataFrame:
    """Force benchmark patients into test. Benchmark patients missing from the table are added to test."""
    bench = set(benchmark_subjects)
    out = split.copy()
    hit = out["subject_id"].isin(bench)
    out.loc[hit, "split"] = "test"
    out.loc[hit, "held_out_benchmark"] = True
    extra = sorted(bench - set(out["subject_id"]))
    if extra:
        out = pd.concat([out, pd.DataFrame({"subject_id": extra, "split": "test", "held_out_benchmark": True})],
                        ignore_index=True)
    return out.sort_values("subject_id").reset_index(drop=True)


def split_report(split: pd.DataFrame, studies: pd.DataFrame | None = None,
                 pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Patients, studies, pairs and benchmark patients per split, with patient proportions."""
    rep = split.groupby("split").agg(patients=("subject_id", "size"),
                                     benchmark_patients=("held_out_benchmark", "sum")).reindex(SPLITS, fill_value=0)
    rep["patient_share"] = rep["patients"] / max(int(rep["patients"].sum()), 1)
    m = split.set_index("subject_id")["split"]
    if studies is not None:
        rep["studies"] = studies["subject_id"].map(m).value_counts().reindex(SPLITS, fill_value=0)
    if pairs is not None:
        rep["pairs"] = pairs["subject_id"].map(m).value_counts().reindex(SPLITS, fill_value=0)
    return rep.reset_index().rename(columns={"index": "split"})
