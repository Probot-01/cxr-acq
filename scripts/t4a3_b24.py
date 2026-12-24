"""T4.A3: B2.4 temporal-encoder baseline: linear three-class head on pair features, thresholds on val.

Usage: python scripts/t4a3_b24.py [--config configs/paper2/t4a3_b24.yaml]
       CXR_UNLOCK_TEST=1 python scripts/t4a3_b24.py --config ...   (with test in predict_splits, after G-P4)

Inputs: the Paper 2 input table (same contracts as T4.A1), ImaGenome relations (T3.A3 CSV format) for
fit and val pairs, and pair features from a feature store (C08 RAD-DINO fallback or BioViL-T image
features; see ``cxr.paper2.temporal_probe``). The encoder's licence must be recorded in the config.
Outputs: C13 per predicted split (``decisions_out`` with {split}), the fitted head and thresholds
(``model_out``), reports/tables/t4a3_thresholds.csv, t4a3_val_metrics.csv, t4a3_encoder.json, run record.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.config import load_config
from cxr.paper2.decide import false_change_rate
from cxr.paper2.graph_eval import three_class
from cxr.paper2.settings import Inputs, ensure_dir, load_inputs
from cxr.paper2.temporal_probe import (
    FeatureStore,
    ProbeHead,
    choose_thresholds,
    decisions,
    pair_features,
    relation_targets,
)
from cxr.runs import end_run, start_run
from cxr.shared.io import write_table
from cxr.utils import set_seed

log = logging.getLogger("t4a3")


class Encoder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    role: str = Field(pattern="^(biovil_t|rad_dino_fallback)$")
    licence: str | None = None
    weights_source: str | None = None
    biovil_t_status: str | None = None


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: str
    shard_dir: str


class Head(BaseModel):
    model_config = ConfigDict(extra="forbid")
    C: float = Field(1.0, gt=0)
    zone_onehot: bool = True
    max_iter: int = Field(2000, ge=100)


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule: str = Field("macro_f1", pattern="^(macro_f1|stable_fcr)$")
    alpha: float = Field(0.1, gt=0, lt=1)
    grid: list[float] = Field(min_length=1)


class B24Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "T4.A3"
    inputs: Inputs
    relations: str
    features: Features
    encoder: Encoder
    head: Head = Head()
    thresholds: Thresholds
    decision_config: str | None = None
    predict_splits: list[str] = Field(default_factory=lambda: ["val"])
    model_out: str
    decisions_out: str
    reports_dir: str = "reports/tables"


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, B24Config)
    set_seed(cfg.seed)
    if not cfg.encoder.licence:
        raise ValueError("encoder.licence is not recorded: check the weights' licence before running (T4.A3)")
    bad = set(cfg.predict_splits) - {"fit", "val", "test"}
    if bad:
        raise ValueError(f"predict_splits: unknown {sorted(bad)}")
    include_test = "test" in cfg.predict_splits
    table, _, h = load_inputs(cfg.inputs, include_test=include_test)
    store = FeatureStore(pd.read_parquet(cfg.features.index), cfg.features.shard_dir)
    if store.header["encoder_id"] != cfg.encoder.id:
        raise ValueError(f"feature header encoder {store.header['encoder_id']!r} != config {cfg.encoder.id!r}")
    absent = (yaml.safe_load(Path(cfg.decision_config).read_text()) or {}).get("absent_threshold") or {} \
        if cfg.decision_config else {}
    run = start_run({**cfg.model_dump(), "feature_header": store.header}, "p2", cfg.experiment, cfg.seed,
                    split_hash=h, feature_cache_hash=store.header.get("checkpoint_hash"))
    try:
        rel = pd.read_csv(cfg.relations)
        fit = table[table["split"] == "fit"].reset_index(drop=True)
        val = table[table["split"] == "val"].reset_index(drop=True)
        Xf, okf = pair_features(store, fit)
        yf = relation_targets(fit, rel).where(okf)
        head = ProbeHead(cfg.head.C, cfg.head.max_iter, cfg.head.zone_onehot, cfg.seed).fit(Xf, fit, yf)
        Xv, okv = pair_features(store, val)
        Pv = head.predict_proba(Xv, val)
        yv = relation_targets(val, rel).where(okv)
        th = choose_thresholds(Pv, val["finding"], yv, val["stable"].to_numpy(bool) & okv, cfg.thresholds.grid,
                               cfg.thresholds.rule, cfg.thresholds.alpha)
        rep = ensure_dir(cfg.reports_dir)
        th.to_csv(rep / "t4a3_thresholds.csv", index=False)
        Path(cfg.model_out).parent.mkdir(parents=True, exist_ok=True)
        with open(cfg.model_out, "wb") as f:
            pickle.dump({"head": head, "thresholds": th, "encoder": cfg.encoder.model_dump(),
                         "feature_header": store.header, "split_hash": h, "run_id": run.run_id}, f)
        metrics = {"encoder_id": cfg.encoder.id, "encoder_role": cfg.encoder.role, "licence": cfg.encoder.licence,
                   "n_fit_labelled": int(yf.notna().sum()), "n_val_labelled": int(yv.notna().sum()),
                   "fit_missing_features": int((~okf).sum())}
        for sp in cfg.predict_splits:
            rows = table[table["split"] == sp].reset_index(drop=True)
            X, ok = pair_features(store, rows)
            c13 = decisions(rows, head.predict_proba(X, rows), ok, th, absent, run.run_id)
            write_table("p2_decisions", c13, cfg.decisions_out.format(split=sp), split_hash=h)
            if sp == "val":
                lab = yv.notna().to_numpy()
                three = c13["decision"].map({"new": "worse", "resolved": "improved"}).fillna(c13["decision"])
                m = three_class(yv[lab].to_numpy(), three[lab].to_numpy())
                fcr = false_change_rate(c13, val["stable"], cfg.thresholds.alpha, n_min=1)
                pd.DataFrame([{**m, "stable_fcr_all": float(fcr.loc[fcr["stratum"] == "ALL", "rate"].iloc[0])}]) \
                    .to_csv(rep / "t4a3_val_metrics.csv", index=False)
                fcr.to_csv(rep / "t4a3_val_false_change_rate.csv", index=False)
                metrics.update({f"val_{k}": v for k, v in m.items() if k in ("macro_f1", "balanced_accuracy",
                                                                             "recall_worse", "recall_improved")})
            metrics[f"n_{sp}_rows"] = len(c13)
            metrics[f"{sp}_indeterminate"] = int((c13["decision"] == "indeterminate").sum())
        (rep / "t4a3_encoder.json").write_text(json.dumps({**cfg.encoder.model_dump(), "feature_header": store.header,
                                                           "run_id": run.run_id}, indent=2, default=str))
        end_run(run, metrics)
        print(th.to_string(index=False))
        return metrics
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t4a3_b24.yaml")
    main(ap.parse_args().config)
