"""T5.A2 / E2.3 (H2.3): detection of real change on expert-labelled pairs.

For each benchmark (MS-CXR-T, ImaGenome gold) and method, at the primary alpha: per-class recall,
macro-F1, balanced accuracy, indeterminate rate and the risk-coverage curve. Then the H2.3 test:
sensitivity for worse and for improved of the reference method against each comparator at a
matched false-change rate on stable pairs (patient-cluster paired bootstrap; non-inferiority
margin and Holm over the two directions, all from prereg.yaml).

Expert labels file (Parquet, not a contract): benchmark, pair_id, finding, label in
{improved, stable, worse}, zone (null: finding-level label). Pairs must be in C03.

Usage: CXR_UNLOCK_TEST=1 python scripts/t5a2_e23.py --config configs/paper2/t5a2_e23.yaml
       python scripts/t5a2_e23.py --config ... --split val     # rehearsal
Outputs: reports/tables/e2_3.tex (metrics), e2_3_matched.tex (H2.3), CSVs beside them,
reports/figures/e2_3_risk_coverage.pdf, NUMBERS.md block "E2.3" (confirmatory only), run record.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from cxr.paper2 import eval_plots
from cxr.paper2.eval_io import DecisionInput, eval_pairs, load_decisions, load_split, load_stable
from cxr.paper2.evaluation import (
    EvaluationInputError,
    detection_metrics,
    directional_scores,
    finding_level,
    join_stable,
    match_labels,
    matched_comparison,
    pair_strata,
    risk_coverage,
    stable_change_scores,
)
from cxr.paper2.prereg import load_prereg
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.utils import set_seed

EXPERIMENT = "E2.3"


class E23Config(BaseModel):
    """Paths only; thresholds, margins, seeds and bootstrap size come from prereg.yaml."""

    model_config = ConfigDict(extra="forbid")
    prereg: str
    split: str
    split_hash: str
    pairs: str
    stable_pairs: str
    labels: str
    decisions: list[DecisionInput]
    out_table: str = "reports/tables/e2_3.tex"
    out_matched: str = "reports/tables/e2_3_matched.tex"
    out_figure: str = "reports/figures/e2_3_risk_coverage.pdf"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def _pick(cfg: E23Config, method: str, alpha: float) -> DecisionInput:
    f = [d for d in cfg.decisions if d.method == method and d.alpha in (alpha, None)]
    if len(f) != 1:
        raise EvaluationInputError(f"need exactly one decision file for {method} at alpha {alpha}, got {len(f)}")
    return f[0]


def evaluate(cfg: E23Config, pre, split_hash: str, pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    p2, e = pre.paper2, pre.paper2.e2_3
    pids = set(pairs["pair_id"])
    labels = pd.read_parquet(cfg.labels)
    labels = labels[labels["pair_id"].isin(pids)].reset_index(drop=True)
    unknown = set(labels["benchmark"]) - set(e.benchmarks)
    if unknown:
        raise EvaluationInputError(f"labels for benchmarks not in prereg: {sorted(unknown)}")
    stable = load_stable(cfg.stable_pairs, split_hash, pids)
    strata = pair_strata(pairs, p2.strata, p2.cross_posture)
    subj = pairs.set_index("pair_id")["subject_id"]
    metrics, curves, lab_by, stab_by = [], [], {}, {}
    for m in p2.methods:
        dec = load_decisions(_pick(cfg, m.id, p2.primary_alpha), split_hash, pids)
        if m.score == "none":
            fl = finding_level(dec)
        else:
            sp, sm = directional_scores(dec, m.score)
            fl = finding_level(dec, sp, sm)
        lab = match_labels(labels, fl, pairs)
        lab_by[m.id] = lab
        stab_by[m.id] = join_stable(stable, dec, strata)
        for bench in e.benchmarks:
            g = lab[lab["benchmark"] == bench]
            row = {"benchmark": bench, "method": m.id, **detection_metrics(g["label"].to_numpy(), g["call"].to_numpy())}
            if m.score != "none" and len(g):
                curve, aurc = risk_coverage(g["label"].to_numpy(), g["call"].to_numpy(), g["conf"].to_numpy(),
                                            e.risk_coverage_points)
                row["aurc"] = aurc
                curves.append(curve.assign(benchmark=bench, method=m.id))
            metrics.append(row)
    ref = e.reference_method  # keeps its own decisions, so it needs no continuous score
    matched = []
    for c in e.comparators:
        spec = p2.method(c)
        if spec.score == "none":
            raise EvaluationInputError(f"comparator {c} has no continuous score; it cannot be matched")
        score, ind = stable_change_scores(stab_by[c], spec.score)
        stable_subjects = stab_by[c]["pair_id"].map(subj).to_numpy()
        for bench in e.benchmarks:
            rl = lab_by[ref][lab_by[ref]["benchmark"] == bench].reset_index(drop=True)
            cl = lab_by[c][lab_by[c]["benchmark"] == bench].reset_index(drop=True)
            if rl.empty:
                continue
            res = matched_comparison(stab_by[ref]["decision"], rl, score, ind, cl, stable_subjects,
                                     p2.fcr_denominator, e.ni_margin, e.bootstrap_n, p2.seed, e.ci_level)
            res.insert(0, "comparator", c)
            res.insert(0, "benchmark", bench)
            res["noninferior"] = res["p_holm"] < e.familywise_alpha
            matched.append(res)
    return {"metrics": pd.DataFrame(metrics),
            "curves": pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
            "matched": pd.concat(matched, ignore_index=True) if matched else pd.DataFrame()}


def numbers_from(res: dict[str, pd.DataFrame], ref: str) -> dict[str, object]:
    out = {}
    for r in res["metrics"].itertuples(index=False):
        k = f"e2_3.{r.benchmark}.{r.method}"
        for f in ("macro_f1", "balanced_accuracy", "recall_worse", "recall_improved", "recall_stable",
                  "indeterminate_rate"):
            out[f"{k}.{f}"] = getattr(r, f)
    for r in res["matched"].itertuples(index=False):
        k = f"e2_3.{r.benchmark}.{ref}_vs_{r.comparator}.{r.direction}"
        for f in ("target_fcr", "sens_reference", "sens_comparator", "diff", "ci_low", "ci_high", "p_holm",
                  "noninferior"):
            out[f"{k}.{f}"] = getattr(r, f)
    return out


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = E23Config.model_validate(yaml.safe_load(Path(config).read_text()))
    pre, pre_sha = load_prereg(cfg.prereg)
    set_seed(pre.paper2.seed)
    split, h = load_split(cfg.split, cfg.split_hash)
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha},
                    "p2", EXPERIMENT, pre.paper2.seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        pairs = eval_pairs(cfg.pairs, split, eval_split)
        res = evaluate(cfg, pre, h, pairs)
        tex = output_path(cfg.out_table, mode, eval_split)
        tex_m = output_path(cfg.out_matched, mode, eval_split)
        tex.parent.mkdir(parents=True, exist_ok=True)
        res["metrics"].to_csv(tex.with_suffix(".csv"), index=False)
        res["matched"].to_csv(tex_m.with_suffix(".csv"), index=False)
        res["curves"].to_csv(tex.with_name(tex.stem + "_risk_coverage.csv"), index=False)
        cols = ["benchmark", "method", "n", "recall_worse", "recall_stable", "recall_improved", "macro_f1",
                "balanced_accuracy", "indeterminate_rate"] + (["aurc"] if "aurc" in res["metrics"] else [])
        a = pre.paper2.primary_alpha
        write_latex_table(res["metrics"][cols], tex, f"E2.3: change detection on expert-labelled {eval_split} pairs "
                          f"at alpha = {a}; abstentions count as misses ({mode}).", "tab:e2_3")
        if not res["matched"].empty:
            mcols = ["benchmark", "comparator", "direction", "target_fcr", "comparator_fcr", "sens_reference",
                     "sens_comparator", "diff", "ci_low", "ci_high", "p_holm", "noninferior"]
            e = pre.paper2.e2_3
            write_latex_table(res["matched"][mcols], tex_m,
                              f"E2.3 (H2.3): sensitivity of {e.reference_method} minus comparator at a matched "
                              f"false-change rate; margin {e.ni_margin}, Holm over two directions ({mode}).",
                              "tab:e2_3_matched")
        fig = eval_plots.risk_coverage_plot(res["curves"], output_path(cfg.out_figure, mode, eval_split)) \
            if not res["curves"].empty else None
        nums = numbers_from(res, pre.paper2.e2_3.reference_method)
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t5a2_e23.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        end_run(run, {"mode": mode, "eval_split": eval_split, "prereg_sha256": pre_sha, "table": str(tex),
                      "figure": str(fig) if fig else None, **nums})
        print(res["metrics"][cols].to_string(index=False))
        print(res["matched"].to_string(index=False))
        return {"mode": mode, "run_id": run.run_id, **res}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t5a2_e23.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.split, a.rerun_reason)
