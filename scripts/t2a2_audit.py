"""T2.A2: N2 precision audit from the marked sheet.

Usage: python scripts/t2a2_audit.py [--config configs/paper2/n2.yaml]

Both developers mark ``reports/tables/n2_audit.csv`` independently (columns ``mark_<reader>``:
correct / incorrect, "stable claim correct" judged against the reports on the approved machine),
then fill ``adjudicated`` where they disagree. Writes the precision with a Wilson CI (per reader
and final), Cohen's kappa, and precision per view transition; prints whether the STOP rule
(precision below ``audit.precision_min``) applies. The sheet holds identifiers and marks only.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.stable_n2 import N2Config, audit_metrics
from cxr.runs import end_run, start_run

log = logging.getLogger("t2a2_audit")


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, N2Config)
    run = start_run(cfg.model_dump(), cfg.paper, "T2.A2-audit", cfg.seed)
    try:
        sheet = pd.read_csv(cfg.out_audit_sheet, dtype=str, keep_default_na=False)
        summary, per = audit_metrics(sheet, cfg.audit.readers, cfg.audit.confidence, cfg.audit.precision_min)
        for p in (cfg.out_audit_metrics, cfg.out_audit_by_transition):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(cfg.out_audit_metrics, index=False)
        per.to_csv(cfg.out_audit_by_transition, index=False)
        if not summary["complete"]:
            log.warning("audit incomplete: %d unmarked, %d disagreements without adjudication",
                        summary["n_unmarked"], summary["n_unresolved"])
        elif summary["stop_rule"]:
            log.warning("N2 precision %.3f < %.2f: STOP rule applies (T2.A2 repeats before P3)",
                        summary["precision"], cfg.audit.precision_min)
        end_run(run, summary)
        print(pd.Series(summary).to_string())
        return summary
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/n2.yaml")
    main(ap.parse_args().config)
