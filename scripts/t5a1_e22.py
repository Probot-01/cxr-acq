"""T5.A1 / E2.2 (H2.2): false-change rate on stable pairs, per view-transition stratum.

For every method (B2.0-B2.4 and ours) and level alpha in prereg.yaml: per population (C1, C2,
C1+C2) and stratum, the false-change rate with one-sided Clopper-Pearson bounds, the worst
stratum, and whether every stratum's upper bound stays within the pre-registered limit.

Usage:
  CXR_UNLOCK_TEST=1 python scripts/t5a1_e22.py --config configs/paper2/t5a1_e22.yaml
  python scripts/t5a1_e22.py --config ... --split val      # rehearsal, no test access

Outputs: reports/tables/e2_2.tex (+ .csv per stratum, _worst.csv), reports/figures/e2_2.pdf,
NUMBERS.md block "E2.2" (confirmatory runs only), run record in runs/.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from cxr.paper2 import eval_plots
from cxr.paper2.eval_io import DecisionInput, eval_pairs, load_decisions, load_split, load_stable
from cxr.paper2.evaluation import EvaluationInputError, false_change_by_stratum, join_stable, pair_strata, worst_stratum
from cxr.paper2.prereg import load_prereg
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.utils import set_seed

EXPERIMENT = "E2.2"


class E22Config(BaseModel):
    """Paths only. Thresholds live in prereg.yaml (unknown keys, such as an alpha, are rejected)."""

    model_config = ConfigDict(extra="forbid")
    prereg: str
    split: str
    split_hash: str
    pairs: str
    stable_pairs: str
    decisions: list[DecisionInput]
    out_table: str = "reports/tables/e2_2.tex"
    out_figure: str = "reports/figures/e2_2.pdf"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def evaluate(cfg: E22Config, pre, split_hash: str, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-stratum table, worst-stratum table), both with method and alpha_block columns."""
    p2 = pre.paper2
    ids = {m.id for m in p2.methods}
    given = {d.method for d in cfg.decisions}
    if given - ids:
        raise EvaluationInputError(f"decision files for methods not in prereg: {sorted(given - ids)}")
    if ids - given:
        raise EvaluationInputError(f"no decision file for pre-registered methods {sorted(ids - given)}")
    strata = pair_strata(pairs, p2.strata, p2.cross_posture)
    pids = set(pairs["pair_id"])
    stable = load_stable(cfg.stable_pairs, split_hash, pids)
    per_all, worst_all = [], []
    for alpha in p2.alphas:
        for m in p2.methods:
            files = [d for d in cfg.decisions if d.method == m.id and d.alpha in (alpha, None)]
            if len(files) != 1:
                raise EvaluationInputError(
                    f"need exactly one decision file for {m.id} at alpha {alpha}, got {len(files)}")
            dec = load_decisions(files[0], split_hash, pids)
            joined = join_stable(stable, dec, strata)
            per = false_change_by_stratum(joined, p2.e2_2.populations, p2.strata, p2.fcr_denominator,
                                          p2.e2_2.cp_confidence)
            worst = worst_stratum(per, alpha, pre.paper2.bound_for(alpha))
            for t in (per, worst):
                t.insert(0, "alpha_block", alpha)
                t.insert(0, "method", m.id)
                t.insert(2, "method_alpha", files[0].alpha)
            per_all.append(per)
            worst_all.append(worst)
    return pd.concat(per_all, ignore_index=True), pd.concat(worst_all, ignore_index=True)


def numbers_from(worst: pd.DataFrame) -> dict[str, object]:
    out = {}
    for r in worst.itertuples(index=False):
        k = f"e2_2.{r.method}.a{r.alpha_block}.{r.population}"
        out[f"{k}.worst_stratum"] = r.worst_stratum
        out[f"{k}.worst_fcr"] = r.worst_fcr
        out[f"{k}.worst_cp_upper"] = r.worst_cp_upper
        out[f"{k}.all_strata_within_bound"] = r.all_strata_within_bound
    return out


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    import yaml

    cfg = E22Config.model_validate(yaml.safe_load(Path(config).read_text()))
    pre, pre_sha = load_prereg(cfg.prereg)
    set_seed(pre.paper2.seed)
    split, h = load_split(cfg.split, cfg.split_hash)
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha},
                    "p2", EXPERIMENT, pre.paper2.seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        pairs = eval_pairs(cfg.pairs, split, eval_split)
        per, worst = evaluate(cfg, pre, h, pairs)
        tex = output_path(cfg.out_table, mode, eval_split)
        tex.parent.mkdir(parents=True, exist_ok=True)
        per.to_csv(tex.with_suffix(".csv"), index=False)
        worst.to_csv(tex.with_name(tex.stem + "_worst.csv"), index=False)
        show = worst[["method", "alpha_block", "population", "worst_stratum", "worst_n", "worst_fcr",
                      "worst_cp_upper", "max_cp_upper", "all_strata_within_bound", "exceeds_alpha"]].rename(
            columns={"alpha_block": "alpha", "worst_stratum": "worst stratum", "worst_n": "n",
                     "worst_fcr": "FCR", "worst_cp_upper": "upper bound", "max_cp_upper": "max bound",
                     "all_strata_within_bound": "H2.2 bound met", "exceeds_alpha": "FCR > alpha"})
        conf = pre.paper2.e2_2.cp_confidence
        write_latex_table(show, tex, f"E2.2: worst-stratum false-change rate on {eval_split} stable pairs, "
                          f"one-sided {conf:.0%} Clopper-Pearson upper bound ({mode}).", "tab:e2_2")
        fig = eval_plots.fcr_by_stratum(per, pre.paper2.alphas, "C1+C2" if "C1+C2" in pre.paper2.e2_2.populations
                                        else pre.paper2.e2_2.populations[0],
                                        output_path(cfg.out_figure, mode, eval_split))
        nums = numbers_from(worst)
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t5a1_e22.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        end_run(run, {"mode": mode, "eval_split": eval_split, "prereg_sha256": pre_sha, "table": str(tex),
                      "figure": str(fig) if fig else None, **nums})
        print(show.to_string(index=False))
        return {"mode": mode, "table": tex, "per": per, "worst": worst, "run_id": run.run_id}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t5a1_e22.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"], help="val = rehearsal without test access")
    ap.add_argument("--rerun-reason", default=None, 
                    help="required for a second confirmatory run; logged as a deviation")
    a = ap.parse_args()
    main(a.config, a.split, a.rerun_reason)
