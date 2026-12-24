"""T5.A2 / E2.4 (H2.4): transfer of the decision rule to external cohorts.

Per cohort (PadChest; CheXpert Plus as the order-only check, no time gap): false-change rate on
the cohort's stable pairs per projection stratum, worst stratum and one-sided Clopper-Pearson
bound, without recalibration and (where given) with label-free recalibration on the cohort's
report-stable pairs. H2.4: without recalibration the worst stratum stays within alpha +
tolerance; with recalibration within alpha (criterion "point" or "upper_bound", from prereg.yaml).

Cohort pairs table (from scripts/t5a2_prepare_padchest.py or an equivalent): pair_id, subject_id,
stratum, unchanged (bool), role in {eval, recal}. Only role == eval and unchanged pairs are
evaluated; every (finding, zone) row of such a pair counts as stable. Recalibration pairs and
patients must not overlap the evaluation ones (checked).

External cohorts are held out by design (no MIMIC split applies), so this script does not touch
the MIMIC test lock; the confirmatory guard still applies.

Usage: python scripts/t5a2_e24.py --config configs/paper2/t5a2_e24.yaml [--rehearsal]
Outputs: reports/tables/e2_4.tex (+ .csv), NUMBERS.md block "E2.4", run record.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from cxr.paper2.evaluation import KEY, OTHER, EvaluationInputError, false_change_by_stratum, select_run, worst_stratum
from cxr.paper2.prereg import load_prereg
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table
from cxr.utils import set_seed

EXPERIMENT = "E2.4"
PAIR_COLS = {"pair_id", "subject_id", "stratum", "unchanged", "role"}


class DecFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    run_id: str | None = None


class Cohort(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    pairs: str
    without_recal: DecFile
    with_recal: DecFile | None = None


class E24Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prereg: str
    split_hash: str  # C13 files carry the master split hash
    cohorts: list[Cohort]
    out_table: str = "reports/tables/e2_4.tex"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def load_cohort_pairs(path: str, strata: list[str]) -> pd.DataFrame:
    p = pd.read_parquet(path)
    miss = PAIR_COLS - set(p.columns)
    if miss:
        raise EvaluationInputError(f"{path}: missing columns {sorted(miss)}")
    if p["pair_id"].duplicated().any():
        raise EvaluationInputError(f"{path}: duplicate pair_id")
    if set(p["role"]) - {"eval", "recal"}:
        raise EvaluationInputError(f"{path}: role must be eval or recal")
    overlap = set(p.loc[p["role"] == "eval", "subject_id"]) & set(p.loc[p["role"] == "recal", "subject_id"])
    if overlap:
        raise EvaluationInputError(
            f"{path}: {len(overlap)} patients are in both the recalibration and evaluation parts")
    p = p.copy()
    p["eval_stratum"] = p["stratum"].where(p["stratum"].isin(strata), OTHER)
    return p


def stable_rows(dec: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Decisions on evaluation-part unchanged pairs; every pair must have at least one decision."""
    ev = pairs[(pairs["role"] == "eval") & pairs["unchanged"].astype(bool)]
    d = dec[dec["pair_id"].isin(set(ev["pair_id"]))].copy()
    missing = set(ev["pair_id"]) - set(d["pair_id"])
    if missing:
        raise EvaluationInputError(f"{len(missing)} stable evaluation pairs have no decision")
    d["stratum"] = d["pair_id"].map(ev.set_index("pair_id")["eval_stratum"])
    d["population"] = "external"
    return d[KEY + ["population", "stratum", "decision"]]


def evaluate(cfg: E24Config, pre, split_hash: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    p2, e = pre.paper2, pre.paper2.e2_4
    a = p2.primary_alpha
    per_all, worst_all = [], []
    for c in cfg.cohorts:
        pairs = load_cohort_pairs(c.pairs, e.strata)
        conds = [("without_recal", c.without_recal, a + e.tolerance_without_recal)]
        if c.with_recal is not None:
            conds.append(("with_recal", c.with_recal, a))
        for cond, f, limit in conds:
            dec = select_run(read_table("p2_decisions", f.path, current_split_hash=split_hash), f.run_id)
            st = stable_rows(dec, pairs)
            per = false_change_by_stratum(st.assign(population="external"), ["external"], e.strata,
                                          p2.fcr_denominator, e.cp_confidence)
            worst = worst_stratum(per, a, limit)
            col = "worst_fcr" if e.criterion == "point" else "worst_cp_upper"
            ok = worst[col] <= limit if e.criterion == "point" else worst["max_cp_upper"] <= limit
            worst = worst.assign(limit=limit, criterion=e.criterion, h2_4_met=ok.astype(bool))
            for t in (per, worst):
                t.insert(0, "condition", cond)
                t.insert(0, "cohort", c.name)
            per_all.append(per)
            worst_all.append(worst)
    return pd.concat(per_all, ignore_index=True), pd.concat(worst_all, ignore_index=True)


def main(config: str, rehearsal: bool = False, rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = E24Config.model_validate(yaml.safe_load(Path(config).read_text()))
    pre, pre_sha = load_prereg(cfg.prereg)
    set_seed(pre.paper2.seed)
    h = Path(cfg.split_hash).read_text().strip()
    tag = "val" if rehearsal else "test"
    mode = confirmatory_mode(EXPERIMENT, tag, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "mode": mode, "prereg_sha256": pre_sha}, "p2", EXPERIMENT,
                    pre.paper2.seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        per, worst = evaluate(cfg, pre, h)
        tex = output_path(cfg.out_table, mode, "external")
        tex.parent.mkdir(parents=True, exist_ok=True)
        per.to_csv(tex.with_suffix(".csv"), index=False)
        show = worst[["cohort", "condition", "worst_stratum", "worst_n", "worst_fcr", "worst_cp_upper", "limit",
                      "h2_4_met"]].rename(columns={"worst_stratum": "worst stratum", "worst_n": "n",
                                                    "worst_fcr": "FCR", "worst_cp_upper": "upper bound",
                                                    "h2_4_met": "H2.4 met"})
        write_latex_table(show, tex, f"E2.4: worst-stratum false-change rate on external stable pairs at alpha = "
                          f"{pre.paper2.primary_alpha}, without and with label-free recalibration ({mode}).",
                          "tab:e2_4")
        nums = {}
        for r in worst.itertuples(index=False):
            k = f"e2_4.{r.cohort}.{r.condition}"
            nums |= {f"{k}.worst_stratum": r.worst_stratum, f"{k}.worst_fcr": r.worst_fcr,
                     f"{k}.worst_cp_upper": r.worst_cp_upper, f"{k}.h2_4_met": r.h2_4_met}
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t5a2_e24.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        end_run(run, {"mode": mode, "prereg_sha256": pre_sha, "table": str(tex), **nums})
        print(show.to_string(index=False))
        return {"mode": mode, "per": per, "worst": worst, "table": tex, "run_id": run.run_id}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t5a2_e24.yaml")
    ap.add_argument("--rehearsal", action="store_true", help="development run: no NUMBERS.md, suffixed outputs")
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.rehearsal, a.rerun_reason)
