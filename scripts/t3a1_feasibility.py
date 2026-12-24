"""T3.A1 / E2.0: feasibility counts and the GO / NARROW / STOP-reframe decision.

Usage: python scripts/t3a1_feasibility.py [--config configs/paper2/feasibility.yaml] [--record]

Reads C01, C03, C04, C05, C11 (and C07 and the benchmark-pairs CSV when present); writes
reports/tables/e2_0_counts.csv, e2_0_quality.csv and the decision text e2_0_decision.md.
With --record the decision entry is appended to DECISIONS.md (do this once, on real data).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.feasibility import (
    FeasibilityConfig,
    check_benchmark,
    counts_table,
    decide,
    decision_markdown,
    quality_table,
)
from cxr.paper2.pairs import c1_frame, c2_frame
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, split_hash
from cxr.utils import set_seed

log = logging.getLogger("t3a1")


def _optional(path: str | None, what: str) -> Path | None:
    if path and Path(path).exists():
        return Path(path)
    log.warning("%s not found (%s): its counts are reported as NA", what, path)
    return None


def main(config: str, record: bool = False, decisions_md: str = "DECISIONS.md") -> str:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, FeasibilityConfig)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h)
    try:
        images = read_table("images", cfg.images, split_df=split_df)
        pairs = read_table("pairs", cfg.pairs, split_df=split_df)
        retakes = read_table("retakes", cfg.retakes)
        stable = read_table("stable_pairs", cfg.stable_pairs, current_split_hash=h)
        zp = _optional(cfg.zones, "C07 zones")
        zones = read_table("zones", zp) if zp else None
        bp = _optional(cfg.benchmark_pairs, "benchmark pairs")
        bench = check_benchmark(pd.read_csv(bp)) if bp else None

        retakes = retakes[retakes["dicom_a"].isin(images["dicom_id"])]  # drops test patients' retakes
        c1 = c1_frame(retakes, images, split_df, cfg.splits)
        c2 = c2_frame(stable, pairs, split_df, cfg.splits)
        counts = counts_table(c1, c2, bench)
        quality = quality_table(c1, c2, zones, cfg.c1_zones)
        decision = decide(counts, cfg.thresholds, cfg.n2_precision)

        for p, df in ((cfg.out_counts, counts), (cfg.out_quality, quality)):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(p, index=False)
        text = decision_markdown(decision, counts, cfg.thresholds, run.run_id, cfg.n2_precision,
                                 dt.date.today().isoformat())
        Path(cfg.out_decision).write_text(text)
        if record:
            with open(decisions_md, "a") as f:
                f.write("\n" + text)
        allrow = counts[(counts["transition"] == "ALL") & (counts["posture"] == "all")].set_index("source")
        metrics = {"decision": decision.outcome, "provisional": decision.provisional, "reasons": decision.reasons,
                   **{f"n_pairs_{s}": (None if pd.isna(v) else int(v)) for s, v in allrow["n_pairs"].items()}}
        end_run(run, metrics)
        print(counts[counts["posture"] == "all"].to_string(index=False))
        print(f"E2.0 decision: {decision.outcome}{' (provisional)' if decision.provisional else ''}")
        for r in decision.reasons:
            print(" -", r)
        return decision.outcome
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/feasibility.yaml")
    ap.add_argument("--record", action="store_true", help="append the decision entry to DECISIONS.md")
    a = ap.parse_args()
    main(a.config, a.record)
