"""C13 decisions for ours and B2.0-B2.3 at every pre-registered alpha on the test split.

Inputs of the confirmatory runs T5.A1 (E2.2), T5.A2 (E2.3) and T6.A1 (E2.5). Uses the frozen T4.A2
settings and T4.A1 bundle (see src/cxr/paper2/split_decisions.py for each method's rule).

Usage: CXR_UNLOCK_TEST=1 python scripts/t4_decide_test.py --config configs/paper2/t4_decide_test.yaml
       python scripts/t4_decide_test.py --config ... --split val      # rehearsal: outputs get _rehearsal_val
A test run is confirmatory: pre-registered commit and split hash, once only (``--rerun-reason`` to
repeat, logged as a deviation). Outputs: one C13 file per (method, alpha), a decision summary CSV and
a run record. Writes no evaluation numbers.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.config import load_config
from cxr.paper2.prereg import load_prereg
from cxr.paper2.settings import DecisionConfig, load_inputs
from cxr.paper2.split_decisions import METHODS, RuleSettings, decide_method, models_at, slug
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory
from cxr.runs import end_run, start_run
from cxr.shared.io import write_table
from cxr.utils import set_seed

EXPERIMENT = "C13.test"
log = logging.getLogger("t4_decide_test")


class TestDecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prereg: str
    decision_config: str
    methods: list[str] = Field(default=list(METHODS), min_length=1)
    uncalibrated_abstain: list[str] = ["mask_failure"]
    out_pattern: str = "data/processed/paper2/decisions/{method}_a{alpha}.parquet"
    summary: str = "reports/tables/t4_test_decisions.csv"
    runs_dir: str = "runs"


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = TestDecisionConfig.model_validate(yaml.safe_load(Path(config).read_text()))
    bad = set(cfg.methods) - set(METHODS)
    if bad:
        raise ValueError(f"unknown methods {sorted(bad)}; B2.4 decisions come from scripts/t4a3_b24.py")
    if set(cfg.uncalibrated_abstain) - {"mask_failure", "ood_descriptor"}:
        raise ValueError("uncalibrated_abstain allows mask_failure and ood_descriptor")
    dcfg = load_config(cfg.decision_config, DecisionConfig)
    if eval_split == "test":
        # the test split is used once: refuse to spend it with the val-set thresholds still unset
        unset = [k for k, v in (("w_max", dcfg.w_max), ("absent_threshold", dcfg.absent_threshold))
                 if not v or all(x is None for x in v.values())]
        if unset:
            raise ValueError(f"{', '.join(unset)} not set in {cfg.decision_config}; set on val first (T4.A2)")
    pre, pre_sha = load_prereg(cfg.prereg)
    ids = {m.id for m in pre.paper2.methods}
    missing = set(cfg.methods) - ids
    if missing:
        raise ValueError(f"methods {sorted(missing)} are not in prereg paper2.methods")
    seed = pre.paper2.seed
    set_seed(seed)
    with open(dcfg.reference_model, "rb") as f:
        bundle = pickle.load(f)
    table, _, h = load_inputs(dcfg.inputs, include_test=eval_split == "test")   # test: the lock applies
    if bundle["split_hash"] != h:
        raise ValueError("reference model was fitted on a different split; rerun T4.A1")
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha,
                     "reference_run": bundle["run_id"]}, "p2", EXPERIMENT, seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        cal = table[(table["split"] == "cal_p2") & table["stable"]].reset_index(drop=True)
        rows = table[table["split"] == eval_split].reset_index(drop=True)
        if cal.empty or rows.empty:
            raise ValueError(f"need cal_p2 stable rows and {eval_split} rows (cal={len(cal)}, rows={len(rows)})")
        rs = RuleSettings(dcfg.n_min, dcfg.strata_mode, dcfg.strata_by_finding, dcfg.q_bh,
                          tuple(dcfg.ood_percentiles), dcfg.w_max, dcfg.absent_threshold,
                          list(dcfg.inputs.descriptors), seed, tuple(cfg.uncalibrated_abstain))
        summary, outputs = [], {}
        for alpha in pre.paper2.alphas:
            models, refit = models_at(bundle, alpha, table, rs.descriptors, seed)
            if refit:
                log.info("alpha %s: models refitted with the frozen T4.A1 parameters", alpha)
            for m in cfg.methods:
                c13 = decide_method(m, models[m], alpha, cal, rows, rs, run.run_id)
                path = output_path(cfg.out_pattern.format(method=slug(m), alpha=alpha), mode, eval_split)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_table("p2_decisions", c13, path, split_hash=h)
                outputs[f"{m}@{alpha}"] = str(path)
                dist = c13["decision"].value_counts()
                summary.append({"method": m, "alpha": alpha, "refitted": refit, "n_rows": len(c13),
                                "n_pairs": c13["pair_id"].nunique(), "path": str(path),
                                **{d: int(dist.get(d, 0)) for d in
                                   ("stable", "worse", "new", "improved", "resolved", "indeterminate")}})
        s = pd.DataFrame(summary)
        sp = output_path(cfg.summary, mode, eval_split)
        sp.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(sp, index=False)
        if mode == "confirmatory":
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        end_run(run, {"mode": mode, "eval_split": eval_split, "n_cal_stable": len(cal), "n_rows": len(rows),
                      "outputs": outputs})
        print(s.drop(columns=["path"]).to_string(index=False))
        return {"mode": mode, "run_id": run.run_id, "summary": s}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t4_decide_test.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.split, a.rerun_reason)
