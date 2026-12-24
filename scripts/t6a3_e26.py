"""T6.A3 / E2.6 robustness (and E2.7 if listed): rerun the frozen decision path under each perturbation.

Every perturbation config (configs/paper2/e2_6/*.yaml) is run at each level and repeat; results are
the E2.2 worst-stratum false-change rate (first prereg population) and the E2.3 detection metrics per
benchmark, each with its change from the unperturbed baseline computed in the same run. Every
perturbation is reported, including those that break the guarantee (``bound_met_all`` = False).

Usage: CXR_UNLOCK_TEST=1 python scripts/t6a3_e26.py --config configs/paper2/t6a3_e26.yaml
       python scripts/t6a3_e26.py --config ... --split val      # rehearsal
Outputs: reports/tables/e2_6.tex and CSVs (all runs, relative summary), reports/figures/e2_6.pdf,
NUMBERS.md block "E2.6" (confirmatory only), run record.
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
from cxr.paper2.eval_io import eval_pairs
from cxr.paper2.evaluation import EvaluationInputError
from cxr.paper2.prereg import load_prereg
from cxr.paper2.robustness import KEY, EvalTargets, Frozen, Perturbation, relative, run_perturbation
from cxr.paper2.settings import DecisionConfig, load_inputs
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.utils import set_seed

EXPERIMENT = "E2.6"
log = logging.getLogger("t6a3")


class E26Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prereg: str
    decision_config: str
    labels: str
    perturbations: list[str] = Field(min_length=1)
    out_table: str = "reports/tables/e2_6.tex"
    out_figure: str = "reports/figures/e2_6.pdf"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def load_perturbations(paths: list[str]) -> list[Perturbation]:
    ps = [Perturbation.model_validate(yaml.safe_load(Path(p).read_text())) for p in paths]
    names = [p.name for p in ps]
    if len(set(names)) != len(names) or "baseline" in names:
        raise ValueError("perturbation names must be unique and not 'baseline'")
    return ps


def plot(rel: pd.DataFrame, metrics: list[str], path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leveled = rel[rel["kind"].isin(["descriptor_noise", "changed_injection", "cal_subsample", "mask_prior_mentions"])]
    if leveled.empty:
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.2), squeeze=False)
    for ax, m in zip(axes[0], metrics, strict=True):
        for name, d in leveled.groupby("perturbation", sort=False):
            if m in d:
                ax.errorbar(d["level"], d[m], yerr=[d[m] - d[f"{m}_min"], d[f"{m}_max"] - d[m]], marker="o",
                            capsize=2, label=name)
        base = rel.loc[rel["perturbation"] == "baseline", m]
        if len(base):
            ax.axhline(float(base.iloc[0]), color="grey", ls="--", lw=1)
        ax.set_xlabel("level")
        ax.set_title(m, fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = E26Config.model_validate(yaml.safe_load(Path(config).read_text()))
    perts = load_perturbations(cfg.perturbations)
    dcfg = load_config(cfg.decision_config, DecisionConfig)
    pre, pre_sha = load_prereg(cfg.prereg)
    p2 = pre.paper2
    if dcfg.alpha not in p2.alphas:
        raise EvaluationInputError(f"decision alpha {dcfg.alpha} is not a prereg alpha")
    seed = p2.seed
    set_seed(seed)
    with open(dcfg.reference_model, "rb") as f:
        bundle = pickle.load(f)
    table, split, h = load_inputs(dcfg.inputs, include_test=eval_split == "test")   # test: lock applies
    if bundle["split_hash"] != h:
        raise ValueError("reference model was fitted on a different split")
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha,
                     "perturbation_configs": [p.model_dump() for p in perts]}, "p2", EXPERIMENT, seed,
                    split_hash=h, runs_dir=cfg.runs_dir)
    try:
        pairs = eval_pairs(dcfg.inputs.pairs, split, eval_split)
        pids = set(pairs["pair_id"])
        ev = table[(table["split"] == eval_split) & table["pair_id"].isin(pids)]
        labels = pd.read_parquet(cfg.labels)
        labels = labels[labels["pair_id"].isin(pids) & labels["benchmark"].isin(p2.e2_3.benchmarks)]
        tg = EvalTargets(pairs, ev.loc[ev["stable"], KEY + ["population"]].reset_index(drop=True), labels,
                         p2.strata, p2.cross_posture, p2.e2_2.populations, p2.fcr_denominator,
                         p2.e2_2.cp_confidence, p2.bound_for(dcfg.alpha), p2.e2_3.benchmarks)
        fz = Frozen(dcfg.alpha, dcfg.n_min, dcfg.strata_mode, dcfg.strata_by_finding, dcfg.q_bh,
                    tuple(dcfg.ood_percentiles), dcfg.w_max, dcfg.absent_threshold, list(dcfg.inputs.descriptors),
                    bundle["models"]["reference_lgbm"], dict(bundle.get("lgbm_params", {})), seed)
        base_table = table[table["split"].isin(["fit", "cal_p2"]) | table["pair_id"].isin(pids)]

        def load_table(scores: str, score_col: str) -> pd.DataFrame:
            inp = dcfg.inputs.model_copy(update={"scores": scores, "score_col": score_col})
            t, _, h2 = load_inputs(inp, include_test=eval_split == "test")
            if h2 != h:
                raise ValueError("scorer swap inputs use a different split")
            return t

        results = run_perturbation(Perturbation(name="baseline", kind="none"), fz, base_table, eval_split, tg)
        for p in perts:
            log.info("perturbation %s (%s), levels %s x %d", p.name, p.kind, p.levels, p.repeats)
            changed = pd.read_parquet(p.changed_rows) if p.changed_rows else None
            results += run_perturbation(p, fz, base_table, eval_split, tg, load_table, changed)
        res = pd.DataFrame(results)
        metrics = ["worst_fcr", "worst_cp_upper"] + [f"{b}.{m}" for b in p2.e2_3.benchmarks
                                                       for m in ("recall_worse", "recall_improved", "macro_f1")]
        rel = relative(res, res.iloc[0], metrics)
        tex = output_path(cfg.out_table, mode, eval_split)
        tex.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(tex.with_name(tex.stem + "_runs.csv"), index=False)
        rel.to_csv(tex.with_suffix(".csv"), index=False)
        pb = p2.e2_3.primary_benchmark
        show_cols = ["perturbation", "level", "repeats", "worst_fcr", "d_worst_fcr", "bound_met_all",
                     f"{pb}.recall_worse", f"d_{pb}.recall_worse", f"{pb}.recall_improved",
                     f"d_{pb}.recall_improved", f"{pb}.macro_f1", f"d_{pb}.macro_f1"]
        write_latex_table(rel[[c for c in show_cols if c in rel]], tex,
                          f"E2.6: robustness of the decision rule at alpha = {dcfg.alpha} on {eval_split} pairs; "
                          f"d_ = change from the unperturbed baseline; bound = H2.2 upper bound in every stratum "
                          f"for all repeats ({mode}).", "tab:e2_6")
        fig = plot(rel, ["worst_fcr", f"{pb}.recall_worse", f"{pb}.recall_improved"],
                   output_path(cfg.out_figure, mode, eval_split))
        nums = {}
        for r in rel.to_dict("records"):
            k = f"{r['experiment'].lower().replace('.', '_')}.{r['perturbation']}.l{r['level']:g}"
            for m in ("worst_fcr", "d_worst_fcr", "bound_met_all", f"{pb}.recall_worse", f"d_{pb}.recall_worse",
                      f"{pb}.recall_improved", f"d_{pb}.recall_improved"):
                if m in r:
                    nums[f"{k}.{m}"] = r[m]
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t6a3_e26.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        end_run(run, {"mode": mode, "eval_split": eval_split, "prereg_sha256": pre_sha, "table": str(tex),
                      "figure": str(fig) if fig else None, "n_runs": len(res)})
        print(rel[[c for c in show_cols if c in rel]].to_string(index=False))
        return {"mode": mode, "run_id": run.run_id, "runs": res, "relative": rel}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t6a3_e26.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.split, a.rerun_reason)
