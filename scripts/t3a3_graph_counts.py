"""T3.A3: change-graph feasibility counts and graph gate G0.

Usage: python scripts/t3a3_graph_counts.py [--config configs/paper2/graph_counts.yaml]

Writes reports/tables/graph_counts.csv and graph_g0.md (the paragraph for P3.md). Reuses the
T3.A1 pair tables (cxr.paper2.pairs) and, when present, the E2.0 counts table.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.graph_counts import GraphCountsConfig, g0_decision, graph_counts, paragraph, relation_frame
from cxr.paper2.pairs import c2_frame
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, split_hash
from cxr.utils import set_seed

log = logging.getLogger("t3a3")


def _e2_0_c2_pairs(path: str | None) -> int | None:
    if not path or not Path(path).exists():
        return None
    t = pd.read_csv(path)
    r = t[(t["source"] == "C2") & (t["transition"] == "ALL") & (t["posture"] == "all")]
    return int(r["n_pairs"].iloc[0]) if len(r) else None


def main(config: str) -> str:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, GraphCountsConfig)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h)
    try:
        pairs = read_table("pairs", cfg.pairs, split_df=split_df)
        stable = read_table("stable_pairs", cfg.stable_pairs, current_split_hash=h)
        zones = read_table("zones", cfg.zones) if cfg.zones and Path(cfg.zones).exists() else None
        if zones is None:
            log.warning("C07 zones not found (%s): mask validity reported as NA", cfg.zones)
        rel, dropped = relation_frame(pd.read_csv(cfg.relations), pairs, split_df, cfg.splits)
        c2 = c2_frame(stable, pairs, split_df, cfg.splits)
        counts = graph_counts(rel, c2, zones)
        outcome, n = g0_decision(counts, cfg.g0)
        Path(cfg.out_counts).parent.mkdir(parents=True, exist_ok=True)
        counts.to_csv(cfg.out_counts, index=False)
        text = paragraph(outcome, n, cfg.g0, counts, dropped, run.run_id, _e2_0_c2_pairs(cfg.e2_0_counts))
        Path(cfg.out_paragraph).write_text(text)
        end_run(run, {"g0": outcome, **{f"{cfg.g0.split}_{k}": v for k, v in n.items()}, **dropped})
        print(text)
        return outcome
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/graph_counts.yaml")
    main(ap.parse_args().config)
