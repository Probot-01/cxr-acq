"""T4.A1: Paper 2 quantile reference (LightGBM primary, linear secondary) and baselines B2.0-B2.3.

Usage: python scripts/t4a1_reference.py [--config configs/paper2/t4a1_reference.yaml]

Steps: build the Paper 2 input table from the contracts; tune LightGBM on val pinball loss;
fit the reference and the baselines on fit stable pairs (B2.0 on val stable pairs, as the plan
says its threshold is chosen on val); evaluate every method with the same function on val
stable pairs (pinball loss and coverage per view transition). Writes the fitted models (one
pickle), the input table, reports/tables/t4a1_*.csv and a run record.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.baselines import GaussianZ, GlobalThreshold, Unconditional, ViewOnly, view_transition
from cxr.paper2.reference import QuantileReference, evaluate, tune_lgbm
from cxr.paper2.settings import ReferenceConfig, ensure_dir, load_inputs
from cxr.runs import end_run, start_run
from cxr.utils import set_seed

log = logging.getLogger("t4a1")


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, ReferenceConfig)
    set_seed(cfg.seed)
    table, _, h = load_inputs(cfg.inputs)
    run = start_run(cfg.model_dump(), "p2", cfg.experiment, cfg.seed, split_hash=h)
    try:
        st = table[table["stable"]]
        fit, val = st[st["split"] == "fit"], st[st["split"] == "val"]
        if fit.empty or val.empty:
            raise ValueError(f"need fit and val stable rows (fit={len(fit)}, val={len(val)})")
        desc = tuple(cfg.inputs.descriptors)
        best, tuning = tune_lgbm(fit, val, cfg.lgbm_grid, cfg.alpha, cfg.lgbm_fixed, desc, cfg.seed)
        log.info("best LightGBM params on val pinball: %s", best)
        models = {
            "reference_lgbm": QuantileReference(cfg.alpha, "lgbm", best, desc, cfg.seed, "reference_lgbm").fit(fit),
            "reference_linear": QuantileReference(cfg.alpha, "linear", {}, desc, cfg.seed,
                                                  "reference_linear").fit(fit),
            "B2.0": GlobalThreshold(cfg.alpha).fit(val),
            "B2.1": Unconditional(cfg.alpha).fit(fit),
            "B2.2": ViewOnly(cfg.alpha).fit(fit),
            "B2.3": GaussianZ(cfg.alpha, best, desc, cfg.seed).fit(fit),
        }
        strata = view_transition(val)
        ev = pd.concat([evaluate(name, val["delta_s"], *m.interval(val).T.to_numpy(), strata, cfg.alpha)
                        for name, m in models.items()], ignore_index=True)
        rep = ensure_dir(cfg.reports_dir)
        ev.to_csv(rep / "t4a1_val_eval.csv", index=False)
        tuning.to_csv(rep / "t4a1_lgbm_tuning.csv", index=False)
        ensure_dir(Path(cfg.model_out).parent)
        with open(cfg.model_out, "wb") as f:
            pickle.dump({"run_id": run.run_id, "split_hash": h, "alpha": cfg.alpha, "lgbm_params": best,
                         "models": models}, f)
        ensure_dir(Path(cfg.table_out).parent)
        table.to_parquet(cfg.table_out, index=False)
        allrow = ev[ev["stratum"] == "ALL"].set_index("method")
        metrics = {"n_fit_stable": len(fit), "n_val_stable": len(val), "lgbm_params": best,
                   **{f"val_coverage_{m}": float(r.coverage) for m, r in allrow.iterrows()},
                   **{f"val_pinball_{m}": float(r.pinball) for m, r in allrow.iterrows()}}
        end_run(run, metrics)
        print(ev.to_string(index=False))
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t4a1_reference.yaml")
    main(ap.parse_args().config)
