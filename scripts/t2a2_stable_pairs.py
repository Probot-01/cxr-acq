"""T2.A2: mine explicit-stable pairs (N2) and accepted retakes into C11, and draw the audit sample.

Usage: python scripts/t2a2_stable_pairs.py [--config configs/paper2/n2.yaml]

Run on the approved machine: it reads report text from ``report_root``. No text is written out:
C11 and the tables carry only identifiers (``<study_id>#<sentence index>``). Writes C11, a
candidates table (every (pair, finding) with no-change evidence, kept or excluded, and why),
counts per population and view transition, and the audit sheet ``reports/tables/n2_audit.csv``
(200 C2 units, seed 0) for both developers to mark. An existing audit sheet is never overwritten.
Test patients are never read (C03 rows of the test split are dropped on read).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.stable_n2 import (
    N2Config,
    audit_sheet,
    c1_rows,
    counts_by_transition,
    mine_c2,
    read_report_from,
)
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, split_hash, write_table
from cxr.utils import set_seed

log = logging.getLogger("t2a2")


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, N2Config)
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h)
    try:
        pairs = read_table("pairs", cfg.pairs, split_df=split_df)          # test patients dropped
        studies = read_table("studies", cfg.studies, split_df=split_df)
        labels = read_table("labels_n1", cfg.labels, current_split_hash=h)
        retakes = read_table("retakes", cfg.retakes)
        images = read_table("images", cfg.images, split_df=split_df) if cfg.images else None
        if images is not None:  # retakes of test patients are dropped with their images
            retakes = retakes[retakes["dicom_a"].isin(set(images["dicom_id"]))]
        else:
            retakes = retakes[retakes["study_id"].isin(set(studies["study_id"]))]
        rel = None
        if cfg.imagenome_relations and Path(cfg.imagenome_relations).exists():
            rel = pd.read_csv(cfg.imagenome_relations)
        else:
            log.warning("ImaGenome relations not found (%s): the ImaGenome filter is not applied",
                        cfg.imagenome_relations)
        c2, cand = mine_c2(pairs, studies, labels, read_report_from(cfg.report_root), cfg.settings, rel)
        c1 = c1_rows(retakes, cfg.settings.c1_valid_zones)
        c11 = pd.concat([c1, c2], ignore_index=True)
        write_table("stable_pairs", c11, cfg.out, split_hash=h)
        for p in (cfg.out_candidates, cfg.out_counts, cfg.out_audit_sheet):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        cand.to_csv(cfg.out_candidates, index=False)
        counts = counts_by_transition(c11, pairs, retakes, images)
        counts.to_csv(cfg.out_counts, index=False)
        sheet_path = Path(cfg.out_audit_sheet)
        if sheet_path.exists():
            log.warning("%s exists: audit sheet NOT redrawn (delete it on purpose to redraw)", sheet_path)
            n_sheet = None
        else:
            sheet = audit_sheet(cand, c11, cfg.audit.n, cfg.audit.seed, cfg.audit.readers)
            sheet.to_csv(sheet_path, index=False)
            n_sheet = len(sheet)
        reasons = cand["reason"].fillna("kept").value_counts().to_dict()
        metrics = {"n_pairs_read": len(pairs), "n_c2_pairs": int(c2["pair_id"].nunique()),
                   "n_c2_pair_findings": len(c2[["pair_id", "finding"]].drop_duplicates()),
                   "n_c2_rows": len(c2), "n_c1_retakes": int(c1["pair_id"].nunique()), "n_c1_rows": len(c1),
                   "candidate_reasons": reasons, "audit_sheet_rows": n_sheet,
                   "imagenome_filter": rel is not None, "reader": cfg.settings.reader}
        end_run(run, metrics)
        print(counts.to_string(index=False))
        return metrics
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/n2.yaml")
    main(ap.parse_args().config)
