"""T4.A2: Mondrian CQR on cal_p2, directional conformal p-values, BH and the six-way decision on val.

Usage: python scripts/t4a2_decision.py [--config configs/paper2/t4a2_decision.yaml]

Needs the model pickle written by T4.A1 (``reference_model``). Calibrates the LightGBM reference
(and, for comparison, B2.1 with one stratum and B2.2 per view transition) on cal_p2 stable pairs,
decides every val row, and writes: C13 for val (``decisions_out``), the decision distribution,
the false-change rate on val stable pairs per stratum, calibrated coverage on val stable pairs,
interval widths per finding, the w_max values in use (and suggested values if val change labels
are given), and a run record.
"""

from __future__ import annotations

import argparse
import logging
import pickle

import pandas as pd

from cxr.config import load_config
from cxr.paper2.conformal import MondrianConformal
from cxr.paper2.decide import (
    decide,
    decision_distribution,
    descriptor_bounds,
    false_change_rate,
    suggest_w_max,
    to_c13,
    width_summary,
)
from cxr.paper2.inputs import descriptor_columns
from cxr.paper2.reference import evaluate
from cxr.paper2.settings import DecisionConfig, ensure_dir, load_inputs
from cxr.runs import end_run, start_run
from cxr.shared.io import write_table
from cxr.utils import set_seed

log = logging.getLogger("t4a2")


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, DecisionConfig)
    set_seed(cfg.seed)
    with open(cfg.reference_model, "rb") as f:
        bundle = pickle.load(f)
    table, _, h = load_inputs(cfg.inputs)
    if bundle["split_hash"] != h:
        raise ValueError("reference model was fitted on a different split; rerun T4.A1")
    if abs(bundle["alpha"] - cfg.alpha) > 1e-12:
        raise ValueError(f"alpha {cfg.alpha} differs from the reference's {bundle['alpha']}")
    run = start_run({**cfg.model_dump(), "reference_run": bundle["run_id"]}, "p2", cfg.experiment, cfg.seed,
                    split_hash=h)
    try:
        cal = table[(table["split"] == "cal_p2") & table["stable"]]
        val = table[table["split"] == "val"]
        if cal.empty or val.empty:
            raise ValueError(f"need cal_p2 stable rows and val rows (cal={len(cal)}, val={len(val)})")
        if not cfg.w_max or all(v is None for v in cfg.w_max.values()):
            log.warning("w_max is not set for any finding: no width check (set it on val, TO VALIDATE)")
        ref = bundle["models"]["reference_lgbm"]
        mc = MondrianConformal(cfg.alpha, cfg.n_min, cfg.strata_mode, cfg.strata_by_finding, cfg.seed)
        mc.calibrate(cal, ref.interval(cal))
        iv = ref.interval(val)
        # OOD check on the acquisition descriptors only (prior value and change), not on s0 or dt
        bounds = descriptor_bounds(cal, descriptor_columns(cfg.inputs.descriptors), *cfg.ood_percentiles)
        dec = decide(val, iv, mc.apply(val, iv), bounds, cfg.w_max, cfg.absent_threshold, cfg.q_bh)
        c13 = to_c13(val, iv, dec, run.run_id)
        write_table("p2_decisions", c13, cfg.decisions_out, split_hash=h)
        for sp, path in cfg.also_decide.items():  # e.g. fit, for the change graph (T4.A4)
            if sp in ("test", "val"):
                raise ValueError(f"also_decide: {sp!r} not allowed (val is decided above; test is locked)")
            rows = table[table["split"] == sp]
            if rows.empty:
                raise ValueError(f"also_decide: no rows in split {sp!r}")
            ivs = ref.interval(rows)
            ds = decide(rows, ivs, mc.apply(rows, ivs), bounds, cfg.w_max, cfg.absent_threshold, cfg.q_bh)
            write_table("p2_decisions", to_c13(rows, ivs, ds, run.run_id), path, split_hash=h)

        rep = ensure_dir(cfg.reports_dir)
        dist = decision_distribution(dec)
        dist.to_csv(rep / "t4a2_decision_distribution.csv", index=False)
        fcr = false_change_rate(dec, val["stable"], cfg.alpha, cfg.n_min)
        fcr.to_csv(rep / "t4a2_false_change_rate.csv", index=False)
        mc.counts().to_csv(rep / "t4a2_calibration_strata.csv", index=False)
        widths = width_summary(val, dec)
        widths["w_max_in_use"] = widths["finding"].map(cfg.w_max)
        if cfg.val_change_labels:
            lab = pd.read_csv(cfg.val_change_labels)
            ch = val.merge(lab[lab["label"].isin(["worsened", "improved"])], on=["pair_id", "finding", "zone"])
            widths["w_max_suggested"] = widths["finding"].map(suggest_w_max(ch, cfg.w_max_factor))
        widths.to_csv(rep / "t4a2_w_max.csv", index=False)

        # calibrated coverage on val stable pairs: reference, and B2.1 / B2.2 conformalised as specified
        vs = val[val["stable"]]
        cov = [evaluate("reference_lgbm+mondrian", vs["delta_s"], dec.loc[vs.index, "lo"], dec.loc[vs.index, "hi"],
                        dec.loc[vs.index, "stratum"], cfg.alpha)]
        for name in ("B2.1", "B2.2"):
            m = bundle["models"][name]
            bc = MondrianConformal(cfg.alpha, cfg.n_min, m.conformal_strata, False, cfg.seed)
            bc.calibrate(cal, m.interval(cal))
            o = bc.apply(vs, m.interval(vs))
            cov.append(evaluate(f"{name}+conformal", vs["delta_s"], o["lo"], o["hi"], o["stratum"], cfg.alpha))
        cov = pd.concat(cov, ignore_index=True)
        cov.to_csv(rep / "t4a2_val_calibrated_coverage.csv", index=False)

        checked = fcr[fcr["checked"] & (fcr["stratum"] != "ALL")]
        allrow = dist[dist["stratum"] == "ALL"].iloc[0]
        metrics = {"n_cal_stable": len(cal), "n_val_rows": len(val),
                   "strata_kept_fine": sorted(mc.kept_fine_),
                   **{f"decisions_{d}": int(allrow[d]) for d in
                      ("stable", "worse", "new", "improved", "resolved", "indeterminate")},
                   "false_change_strata_checked": len(checked),
                   "false_change_ok_all_checked": bool(checked["ok"].all()) if len(checked) else None,
                   "w_max_set": any(v is not None for v in cfg.w_max.values())}
        end_run(run, metrics)
        print(dist.to_string(index=False))
        print(fcr.to_string(index=False))
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t4a2_decision.yaml")
    main(ap.parse_args().config)
