"""Open-data first run of E2.0b on a TAIX-Ray subset (dev kit, CPU).

Stages (each resumable, outputs outside git):
  1. select: 2,000 train-shard images and 1,000 test-shard images, whole patients, seed 0.
  2. embed:  frozen RAD-DINO (microsoft/rad-dino) CLS features, cached in data/interim/taix/.
  3. probe:  per finding, ridge probe on train features -> probe_score on test images;
             logistic probe (grade >= 2) -> logit, used as a STAND-IN for the frozen scorer s4,
             which does not exist yet (it needs MIMIC-CXR).
  4. check:  cxr.paper2.measure.taix_check (rho(probe, grade), rho(delta logit, delta grade) on
             consecutive studies, exclusion at rho <= taix_rho_min) plus a patient-cluster bootstrap
             CI for rho(probe, grade).

This is a subset run (2 of 59 shards of the 512 px config), not the full E2.0b.

Usage: py -3.13 scripts/devrun_taix_e20b.py [--stage all|select|embed|probe]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

RAW = Path("data/raw/taix")
OUT = Path("data/interim/taix")
SHARDS = {"train": RAW / "train-00000-of-00037.parquet", "test": RAW / "test-00000-of-00012.parquet"}
N_SELECT = {"train": 2000, "test": 1000}
GRADES = ["HeartSize", "PulmonaryCongestion", "PleuralEffusion_Right", "PleuralEffusion_Left",
          "PulmonaryOpacities_Right", "PulmonaryOpacities_Left", "Atelectasis_Right", "Atelectasis_Left"]
SEED = 0
ENCODER = "microsoft/rad-dino"
N_BOOT = 1000

log = logging.getLogger("devrun_taix_e20b")


def finding_name(col: str) -> str:
    out = "".join("_" + c.lower() if c.isupper() else c for c in col).lstrip("_")
    return out.replace("__", "_")


def select(split: str) -> pd.DataFrame:
    """Whole patients, shuffled with SEED, until N_SELECT images; test keeps patients with >= 2 studies."""
    cols = [c for c in pq.read_schema(SHARDS[split]).names if c != "Image"]
    meta = pq.read_table(SHARDS[split], columns=cols).to_pandas()
    sizes = meta.groupby("PatientID").size()
    pats = sizes.index.to_numpy() if split == "train" else sizes[sizes >= 2].index.to_numpy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(pats)
    keep, n = [], 0
    for p in pats:
        if n + sizes[p] > N_SELECT[split]:
            continue
        keep.append(p)
        n += sizes[p]
        if n == N_SELECT[split]:
            break
    sel = meta[meta["PatientID"].isin(keep)].copy()
    sel = sel.sort_values(["PatientID", "StudyDate", "Age", "UID"])
    sel["study_order"] = sel.groupby("PatientID").cumcount()
    return sel


def to_rgb8(im):
    """TAIX-Ray PNGs are 16-bit (12-bit range); PIL's convert("RGB") would clip them to white.

    Min-max scale each image to 8 bits first.
    """
    from PIL import Image

    a = np.asarray(im, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
    return Image.fromarray(a.astype(np.uint8)).convert("RGB")


def embed(split: str, sel: pd.DataFrame) -> None:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    path = OUT / f"feats_v2_{split}.npz"
    done: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        done = dict(zip(z["uid"].tolist(), z["x"], strict=True))
    todo = set(sel["UID"]) - set(done)
    log.info("%s: %d cached, %d to embed", split, len(done), len(todo))
    if not todo:
        return
    torch.set_num_threads(os.cpu_count() or 4)
    proc = AutoImageProcessor.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    pf = pq.ParquetFile(SHARDS[split])
    t0, k = time.time(), 0

    def save() -> None:
        uids = np.array(list(done), dtype=str)
        np.savez(path, uid=uids, x=np.stack([done[u] for u in uids]))

    for batch in pf.iter_batches(batch_size=16, columns=["UID", "Image"]):
        b = batch.to_pandas()
        b = b[b["UID"].isin(todo)]
        if b.empty:
            continue
        imgs = [to_rgb8(Image.open(io.BytesIO(r["bytes"]))) for r in b["Image"]]
        with torch.inference_mode():
            x = model(**proc(images=imgs, return_tensors="pt")).pooler_output.numpy()
        for u, v in zip(b["UID"], x, strict=True):
            done[u] = v.astype(np.float32)
        k += len(b)
        if k % 160 < len(b):
            save()
            log.info("%s: %d/%d embedded, %.2f s/img", split, k, len(todo), (time.time() - t0) / k)
    save()


def load_feats(split: str, uids: pd.Series) -> np.ndarray:
    z = np.load(OUT / f"feats_v2_{split}.npz", allow_pickle=False)
    idx = {u: i for i, u in enumerate(z["uid"].tolist())}
    return z["x"][[idx[u] for u in uids]]


def cluster_boot_rho(df: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    from cxr.paper2.measure import spearman

    groups = [g for _, g in df.groupby("subject_id")]
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        s = pd.concat([groups[i] for i in pick])
        vals.append(spearman(s["probe_score"].to_numpy(), s["grade"].to_numpy()))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def probe_and_check(sel: dict[str, pd.DataFrame]) -> None:
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from cxr.paper2.measure import MeasureSettings, taix_check

    xtr, xte = load_feats("train", sel["train"]["UID"]), load_feats("test", sel["test"]["UID"])
    rows = []
    for col in GRADES:
        ytr, yte = sel["train"][col].to_numpy(), sel["test"][col].to_numpy()
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13))).fit(xtr, ytr)
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(xtr, ytr >= 2)
        rows.append(pd.DataFrame({
            "subject_id": "taix:" + sel["test"]["PatientID"].to_numpy(),
            "study_order": sel["test"]["study_order"].to_numpy(),
            "finding": finding_name(col),
            "probe_score": ridge.predict(xte),
            "scorer_logit": logit.decision_function(xte),
            "grade": yte,
        }))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(OUT / "taix_probe_grades.csv", index=False)

    cfg = yaml.safe_load(Path("configs/paper2/measure.yaml").read_text())
    st = MeasureSettings(**cfg["settings"])
    res = taix_check(table, st)
    rng = np.random.default_rng(SEED)
    ci = [cluster_boot_rho(table[table["finding"] == f], rng) for f in res["finding"]]
    res.insert(3, "rho_ci_low", [c[0] for c in ci])
    res.insert(4, "rho_ci_high", [c[1] for c in ci])
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    res.to_csv("reports/tables/e2_0b_taix_subset.csv", index=False)
    meta = {"encoder": ENCODER, "seed": SEED, "n_train_images": len(sel["train"]),
            "n_train_patients": int(sel["train"]["PatientID"].nunique()),
            "n_test_images": len(sel["test"]), "n_test_patients": int(sel["test"]["PatientID"].nunique()),
            "shards": {k: v.name for k, v in SHARDS.items()}, "n_boot": N_BOOT,
            "scorer_logit": "logistic probe (grade>=2) stand-in; frozen scorer s4 not yet trained"}
    Path("reports/tables/e2_0b_taix_subset.json").write_text(json.dumps(meta, indent=2))
    print(res.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "select", "embed", "probe"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    sel = {}
    for split in SHARDS:
        p = OUT / f"subset_{split}.csv"
        if not p.exists():
            select(split).to_csv(p, index=False)
        sel[split] = pd.read_csv(p, dtype={"PatientID": str, "UID": str})
        log.info("%s subset: %d images, %d patients", split, len(sel[split]), sel[split]["PatientID"].nunique())
    if a.stage in ("all", "embed"):
        for split in SHARDS:
            embed(split, sel[split])
    if a.stage in ("all", "probe"):
        probe_and_check(sel)


if __name__ == "__main__":
    main()
