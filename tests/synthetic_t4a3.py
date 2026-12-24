"""Invented feature shards and ImaGenome-style relations for the T4.A3 (B2.4) tests (no real records).

Builds on ``tests.synthetic_t4.write_contract_tables``. Each (film, zone) gets a small feature vector
whose first dimensions carry the film's region scores, so the current-minus-prior part of the pair
feature carries the score change: a linear head can learn worsened / improved / no change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FINDING_DIM = {"pleural_effusion": 0, "consolidation": 1}


def write_features(root: Path, paths: dict, dim: int = 12, seed: int = 0, encoder_id: str = "fx/encoder",
                   image_level: bool = False, drop: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "shards").mkdir(parents=True, exist_ok=True)
    scores = pd.read_parquet(paths["scores"])
    keys = scores[["dicom_id", "zone"]].drop_duplicates().reset_index(drop=True)
    if image_level:
        keys = keys[["dicom_id"]].drop_duplicates().reset_index(drop=True)
    X = rng.normal(0, 0.05, (len(keys), dim)).astype(np.float16)
    if not image_level:
        sc = scores.set_index(["dicom_id", "zone", "finding"])["prob"]
        for i, (d, z) in enumerate(zip(keys["dicom_id"], keys["zone"], strict=True)):
            for f, j in FINDING_DIM.items():
                X[i, j] = np.float16(5 * sc.get((d, z, f), 0.0))
    np.save(root / "shards/shard_000.npy", X)
    idx = keys.assign(shard="shard_000.npy", row=np.arange(len(keys)))
    if drop:
        idx = idx.iloc[drop:]
    idx.to_parquet(root / "index.parquet", index=False)
    (root / "shards/header.json").write_text(json.dumps({"encoder_id": encoder_id, "checkpoint_hash": "fx123",
                                                         "preprocessing_config": {"size": 518}, "dim": dim}))
    return {"index": str(root / "index.parquet"), "shard_dir": str(root / "shards")}


def write_relations(root: Path, paths: dict, thr: float = 0.2) -> str:
    """Relations for every (pair, finding, zone) from the score change (worsened / improved / no change)."""
    pairs = pd.read_parquet(paths["pairs"])
    sc = pd.read_parquet(paths["scores"]).set_index(["dicom_id", "finding", "zone"])["prob"]
    rows = []
    for p in pairs.itertuples():
        for f in FINDING_DIM:
            for z in ("RLZ", "RCP", "LLZ"):
                ds = sc[(p.current_dicom, f, z)] - sc[(p.prior_dicom, f, z)]
                rel = "worsened" if ds > thr else "improved" if ds < -thr else "no change"
                rows.append({"prior_study": p.prior_study, "current_study": p.current_study, "finding": f,
                             "zone": z, "relation": rel})
    out = Path(root) / "relations.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return str(out)
