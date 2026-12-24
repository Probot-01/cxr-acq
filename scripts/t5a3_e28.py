"""T5.A3 / E2.8 (H2.6): the frozen change-graph models on test, and the pre-registered keep rule (gate G5).

Models A-D and the no-edge control are the T4.A4 checkpoints named in prereg.yaml (``paper2.e2_8``);
nothing is trained here. On the evaluation split: graph decisions per model (C13 format), false
progression on stable pairs per view-transition stratum, macro-F1, balanced accuracy, per-class recall
and worse<->improved confusions on the expert labels (MS-CXR-T, ImaGenome gold; finding level, as in
E2.3), patient-bootstrap paired comparisons C/D vs A, B and the control, and the keep rule applied
mechanically.

Usage: CXR_UNLOCK_TEST=1 python scripts/t5a3_e28.py --config configs/paper2/t5a3_e28.yaml
       python scripts/t5a3_e28.py --config ... --split val      # rehearsal (zone-level ImaGenome labels)
Outputs: reports/tables/e2_8.tex (+ .csv), e2_8_comparisons.tex (+ .csv), e2_8_keep.csv, e2_8_keep.json
(read by T6.A4), graph decisions per model, NUMBERS.md block "E2.8" and the keep/drop line in
reports/phase_reviews/P5.md (confirmatory only), run record.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from cxr.paper2.eval_io import eval_pairs, load_decisions, load_split, load_stable
from cxr.paper2.evaluation import EvaluationInputError, pair_strata
from cxr.paper2.graph_apply import E28Config, apply_frozen, model_inputs
from cxr.paper2.graph_build import EdgeSpec
from cxr.paper2.graph_eval import keep_rule, model_table, paired_bootstrap, zone_labels
from cxr.paper2.graph_io import GraphInputs, absent_thresholds, build_split, checkpoints, sha256_file
from cxr.paper2.prereg import load_prereg
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.shared.io import write_table
from cxr.utils import set_seed

EXPERIMENT = "E2.8"
log = logging.getLogger("t5a3")


def comparisons(e) -> list[tuple[str, str]]:
    return [(c, b) for c in e.candidates for b in (e.base, e.rule_model, e.control)]


def evaluate(cfg: E28Config, pre, h: str, pairs: pd.DataFrame, eval_split: str, run_id: str,
             model_decisions: dict[str, pd.DataFrame] | None = None) -> dict:
    """Graph decisions for every pre-registered model and the E2.8 tables.

    ``model_decisions``: precomputed decisions (T6.A4 passes ablated models); else the frozen
    checkpoints of prereg ``e2_8.models`` are applied.
    """
    p2, e = pre.paper2, pre.paper2.e2_8
    pids = set(pairs["pair_id"])
    c13 = load_decisions(cfg.decisions, h, pids)
    strata = pair_strata(pairs, p2.strata, p2.cross_posture)
    stable = load_stable(cfg.stable_pairs, h, pids)
    decs = {"rule": c13}
    nodes = None
    if model_decisions is None or cfg.relations:
        inp = GraphInputs(split=cfg.split, pairs=cfg.pairs, scores=cfg.scores, score_col=cfg.score_col,
                          labels=cfg.labels_n1, zones=cfg.zones, stable_pairs=None,
                          relations=cfg.relations if eval_split != "test" else None,
                          decisions={eval_split: cfg.decisions.path})
        nodes, edges, _, _ = build_split(inp, eval_split, pairs, h, EdgeSpec.from_yaml(cfg.graph), e.edge_types,
                                         c13=c13)
    if model_decisions is None:
        abs_thr = absent_thresholds(cfg.decision_config)
        for m in e.models:
            decs[m] = apply_frozen(checkpoints(e.checkpoints_dir, m, e.seeds), nodes, edges, c13, abs_thr,
                                   e.seed_aggregation, f"{run_id}:{m}", e.graph_config_sha256)
            write_table("p2_decisions", decs[m], Path(cfg.decisions_out) / f"{eval_split}_{m}.parquet", split_hash=h)
    else:
        decs.update(model_decisions)
    labels = pd.read_parquet(cfg.expert_labels)
    labels = labels[labels["pair_id"].isin(pids) & labels["benchmark"].isin(e.benchmarks)].reset_index(drop=True)
    if len(labels):
        level, lab = "finding", labels
    elif eval_split != "test" and nodes is not None and cfg.relations:
        level, lab = "zone", zone_labels(nodes, ["imagenome"])
        log.warning("no expert labels in %s: rehearsal uses zone-level ImaGenome labels", eval_split)
    else:
        raise EvaluationInputError(f"no expert labels for the {eval_split} pairs")
    benches = sorted(set(lab["benchmark"])) if "benchmark" in lab else ["imagenome_zone"]
    tables = []
    for b in [*benches, "pooled"]:
        sub = None if b == "pooled" else [b]
        mods, _ = model_inputs(decs, stable, strata, lab, pairs, level, sub)
        tables.append(model_table(mods, p2.strata, p2.fcr_denominator, 0.95).assign(labels=b))
    table = pd.concat(tables, ignore_index=True)
    keep_on = None if (e.keep_rule_labels == "pooled" or level == "zone") else [p2.e2_3.primary_benchmark]
    mods, ref = model_inputs({k: v for k, v in decs.items() if k != "rule"}, stable, strata, lab, pairs, level, keep_on)
    subj = pairs.set_index("pair_id")["subject_id"]
    st_subj = mods[e.base]["stable"]["pair_id"].map(subj).to_numpy()
    comp = paired_bootstrap(mods, comparisons(e), st_subj, ref["subject_id"].to_numpy(), ref["label"].to_numpy(),
                            p2.fcr_denominator, e.bootstrap_n, p2.seed, e.ci_level)
    keep, kept, kt = keep_rule(comp, e.candidates, e.base, e.rule_model, e.control, e.recall_tolerance, e.beat_b,
                               tuple(e.gain_metrics))
    return {"table": table, "comparisons": comp, "keep_table": kt, "keep": keep, "kept": kept,
            "decisions": decs, "label_level": level}


def keep_line(keep: bool, kept: str | None, run_id: str, mode: str) -> str:
    when = dt.datetime.now(dt.UTC).date().isoformat()
    verdict = f"KEEP (model {kept})" if keep else \
        "DROP (reported as a negative secondary result; T6.A4 limited to the error review)"
    return f"- {when} E2.8 change-graph keep rule ({mode}, run `{run_id}`): {verdict}. See reports/tables/e2_8*.\n"


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = E28Config.model_validate(yaml.safe_load(Path(config).read_text()))
    pre, pre_sha = load_prereg(cfg.prereg)
    if pre.paper2.e2_8 is None:
        raise ValueError("prereg.yaml has no paper2.e2_8 block: the graph was dropped at G0, nothing to run")
    if sha256_file(cfg.graph) != pre.paper2.e2_8.graph_config_sha256:
        raise ValueError(f"{cfg.graph} differs from the pre-registered graph config (sha256)")
    set_seed(pre.paper2.seed)
    split, h = load_split(cfg.split, cfg.split_hash)
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha},
                    "p2", EXPERIMENT, pre.paper2.seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        pairs = eval_pairs(cfg.pairs, split, eval_split)
        res = evaluate(cfg, pre, h, pairs, eval_split, run.run_id)
        tex = output_path(cfg.out_table, mode, eval_split)
        tex_c = output_path(cfg.out_comparisons, mode, eval_split)
        tex.parent.mkdir(parents=True, exist_ok=True)
        res["table"].to_csv(tex.with_suffix(".csv"), index=False)
        res["comparisons"].to_csv(tex_c.with_suffix(".csv"), index=False)
        res["keep_table"].to_csv(tex.with_name(tex.stem + "_keep.csv"), index=False)
        rec = {"experiment": EXPERIMENT, "mode": mode, "eval_split": eval_split, "run_id": run.run_id,
               "keep": res["keep"], "kept_model": res["kept"], "label_level": res["label_level"],
               "prereg_sha256": pre_sha}
        tex.with_name(tex.stem + "_keep.json").write_text(json.dumps(rec, indent=2))
        cols = ["labels", "model", "fpr", "fpr_cp_upper", "macro_f1", "balanced_accuracy", "recall_worse",
                "recall_stable", "recall_improved", "worse_as_improved", "improved_as_worse", "n"]
        write_latex_table(res["table"][cols], tex,
                          f"E2.8: change graph on {eval_split} ({mode}); false progression on stable pairs, "
                          "three-class metrics on expert labels; rule = calibrated decision.", "tab:e2_8")
        ccols = ["a", "b", "metric", "a_value", "b_value", "diff", "ci_low", "ci_high", "a_better_ci"]
        outcome = "keep " + res["kept"] if res["keep"] else "drop"
        write_latex_table(res["comparisons"][ccols], tex_c,
                          f"E2.8: paired patient-bootstrap differences ({mode}); keep rule outcome: {outcome}.",
                          "tab:e2_8_comparisons")
        nums = {"e2_8.keep": res["keep"], "e2_8.kept_model": res["kept"] or "none"}
        pooled = res["table"][res["table"]["labels"] == "pooled"]
        for r in pooled.itertuples(index=False):
            for f in ("fpr", "macro_f1", "recall_worse", "recall_improved"):
                nums[f"e2_8.{r.model}.{f}"] = getattr(r, f)
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t5a3_e28.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
            p5 = Path(cfg.p5_md)
            p5.parent.mkdir(parents=True, exist_ok=True)
            with p5.open("a") as f:
                f.write(keep_line(res["keep"], res["kept"], run.run_id, mode))
        end_run(run, {**rec, **nums})
        print(res["table"][cols].to_string(index=False))
        print(res["keep_table"].to_string(index=False))
        return {"mode": mode, "run_id": run.run_id, **res}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t5a3_e28.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.split, a.rerun_reason)
