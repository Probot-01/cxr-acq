"""T6.A4 / E2.8 ablation (H2.7, graph gate G6): edge-type ablation of the kept change-graph model,
subgroups, the disagreement list for review, and the keep-or-drop record.

* Ablation: the kept model (T5.A3) is retrained on fit/val with one relation removed at a time
  (bilateral, neighbour, finding; "temporal" zeroes the prior inputs), with its frozen settings
  (hidden size, optimiser, seeds), then applied to the evaluation split. Each ablation is a config in
  configs/paper2/e2_8_ablation/. Results are differences from the kept model (paired patient bootstrap).
* Subgroups: per view transition, and posture / rotation / inspiration mismatch groups (C03, C10);
  a group with fewer than ``mismatch.min_rows`` stable or labelled rows is marked exploratory.
* Review: the ``n_review`` largest disagreements between model A and the graph (identifiers and
  probabilities only, no report text), to be read on the approved machine.
* If T5.A3's keep rule dropped the graph, only the review is produced (plan, gate G-P5).

Usage: CXR_UNLOCK_TEST=1 python scripts/t6a4_graph_ablation.py [--config ...] [--record]
       python scripts/t6a4_graph_ablation.py --split val           # rehearsal
--record appends the final keep-or-drop entry to DECISIONS.md (once, after the confirmatory run).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.eval_io import eval_pairs, load_decisions, load_split, load_stable
from cxr.paper2.evaluation import EvaluationInputError, finding_level, pair_strata
from cxr.paper2.graph_apply import E28Config, apply_frozen, model_inputs
from cxr.paper2.graph_build import EdgeSpec
from cxr.paper2.graph_eval import model_table, paired_bootstrap, zone_labels
from cxr.paper2.graph_io import (
    GraphInputs,
    absent_thresholds,
    build_split,
    checkpoints,
    load_checkpoint,
    node_order,
    save_checkpoint,
    sha256_file,
)
from cxr.paper2.graph_models import Standardiser, to_graph_data
from cxr.paper2.graph_train import train
from cxr.paper2.prereg import load_prereg
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table
from cxr.utils import set_seed

EXPERIMENT = "E2.8-ablation"
log = logging.getLogger("t6a4")


class Ablation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    drop: str = Field(pattern="^(bilateral|neighbour|finding|temporal)$")


class Mismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rotation_quantile: float = Field(0.75, gt=0, lt=1)
    inspiration_quantile: float = Field(0.75, gt=0, lt=1)
    min_rows: int = Field(200, ge=1)


class AblationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prereg: str
    e28_config: str
    keep_record: str
    train_inputs: GraphInputs
    train_label_sources: list[str] = Field(default_factory=lambda: ["imagenome", "c2_stable"])
    acq: str | None = None
    ablations: list[str]
    mismatch: Mismatch = Mismatch()
    n_review: int = Field(50, ge=1)
    models_out: str
    out_table: str = "reports/tables/e2_8_ablation.tex"
    out_subgroups: str = "reports/tables/e2_8_subgroups.tex"
    out_review: str = "reports/tables/e2_8_review_disagreements.csv"
    decisions_md: str = "DECISIONS.md"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def subgroups(pairs: pd.DataFrame, strata: pd.Series, acq: pd.DataFrame | None, mm: Mismatch) -> dict[str, set]:
    """Pair ids per subgroup: each view transition, posture mismatch, rotation and inspiration mismatch."""
    groups = {f"transition {s}": set(strata.index[strata == s]) for s in sorted(set(strata)) if s != "other"}
    groups["posture mismatch"] = set(pairs.loc[pairs["o0"] != pairs["o1"], "pair_id"])
    if acq is not None:
        a = acq.set_index("dicom_id")
        for name, col, q in (("rotation mismatch", "g_rot", mm.rotation_quantile),
                             ("inspiration mismatch", "g_insp", mm.inspiration_quantile)):
            d = (pairs["current_dicom"].map(a[col]) - pairs["prior_dicom"].map(a[col])).abs()
            thr = d.quantile(q)
            groups[name] = set(pairs.loc[d > thr, "pair_id"])
    return groups


def subgroup_table(models: dict, groups: dict[str, set], ref: pd.DataFrame, names: list[str], strata_list: list[str],
                   denominator: str, min_rows: int) -> pd.DataFrame:
    rows = []
    for g, pids in groups.items():
        lab_mask = ref["pair_id"].isin(pids).to_numpy()
        sub = {}
        for n in names:
            m = models[n]
            st = m["stable"][m["stable"]["pair_id"].isin(pids)]
            sub[n] = {"stable": st, "label": m["label"][lab_mask], "call": m["call"][lab_mask]}
        t = model_table(sub, strata_list, denominator, 0.95)
        n_st, n_lab = len(sub[names[0]]["stable"]), int(lab_mask.sum())
        for r in t.to_dict("records"):
            rows.append({"subgroup": g, "model": r["model"], "n_stable": n_st, "n_labelled": n_lab,
                         "exploratory": bool(n_st < min_rows or n_lab < min_rows), "fpr": r["fpr"],
                         "macro_f1": r["macro_f1"], "recall_worse": r["recall_worse"],
                         "recall_improved": r["recall_improved"]})
    return pd.DataFrame(rows)


def review_list(pa: pd.DataFrame, pg: pd.DataFrame, dec_a: pd.DataFrame, dec_g: pd.DataFrame, n: int) -> pd.DataFrame:
    """Largest disagreements between A and the graph: rows whose decisions differ, ranked by the largest
    absolute difference in class probability. Identifiers and numbers only."""
    k = ["pair_id", "finding", "zone"]
    m = pa.merge(pg, on=k, suffixes=("_A", "_graph"))
    m["prob_diff"] = np.max(np.abs(m[[c for c in m if c.endswith("_A")]].to_numpy()
                                   - m[[c for c in m if c.endswith("_graph")]].to_numpy()), axis=1)
    m = m.merge(dec_a[k + ["decision"]].rename(columns={"decision": "decision_A"}), on=k)
    m = m.merge(dec_g[k + ["decision"]].rename(columns={"decision": "decision_graph"}), on=k)
    m = m[m["decision_A"] != m["decision_graph"]]
    return m.sort_values("prob_diff", ascending=False).head(n).reset_index(drop=True)


def decision_entry(keep: bool, kept: str | None, e28_run: str, run_id: str, table: pd.DataFrame | None) -> str:
    when = dt.datetime.now(dt.UTC).date().isoformat()
    lines = [f"## D-P6-G6 ({when}) Change graph: {'KEEP model ' + kept if keep else 'DROP'}",
             f"Keep rule of E2.8 (run `{e28_run}`, reports/tables/e2_8*.csv): {'passed' if keep else 'failed'}."]
    if table is not None and len(table):
        lost = table[table["metric"].isin(["fpr", "macro_f1"]) & table["kept_better_ci"]]
        carried = sorted(set(lost["ablation"]))
        lines.append(f"Edge ablation (run `{run_id}`, reports/tables/e2_8_ablation.csv): relations whose removal "
                     f"loses a gain with the CI excluding zero: {', '.join(carried) if carried else 'none'}.")
    lines += ["Sign-off: Saad, KVS (pending).", ""]
    return "\n".join(lines) + "\n"


def main(config: str, eval_split: str = "test", record: bool = False, rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = AblationConfig.model_validate(yaml.safe_load(Path(config).read_text()))
    ecfg = E28Config.model_validate(yaml.safe_load(Path(cfg.e28_config).read_text()))
    pre, pre_sha = load_prereg(cfg.prereg)
    e, p2 = pre.paper2.e2_8, pre.paper2
    if e is None:
        raise ValueError("prereg.yaml has no paper2.e2_8 block")
    if sha256_file(ecfg.graph) != e.graph_config_sha256:
        raise ValueError(f"{ecfg.graph} differs from the pre-registered graph config (sha256)")
    keep_rec = json.loads(Path(cfg.keep_record).read_text())
    if eval_split == "test" and keep_rec.get("mode") != "confirmatory":
        raise ValueError("the keep record is not from the confirmatory E2.8 run; run T5.A3 on test first")
    keep, kept = bool(keep_rec["keep"]), keep_rec.get("kept_model")
    graph_model = kept if keep else e.candidates[0]
    set_seed(p2.seed)
    split, h = load_split(ecfg.split, ecfg.split_hash)
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha,
                     "keep_record": keep_rec}, "p2", EXPERIMENT, p2.seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        spec_edges = EdgeSpec.from_yaml(ecfg.graph)
        abs_thr = absent_thresholds(ecfg.decision_config)
        pairs = eval_pairs(ecfg.pairs, split, eval_split)
        pids = set(pairs["pair_id"])
        c13 = load_decisions(ecfg.decisions, h, pids)
        inp = GraphInputs(split=ecfg.split, pairs=ecfg.pairs, scores=ecfg.scores, score_col=ecfg.score_col,
                          labels=ecfg.labels_n1, zones=ecfg.zones, relations=ecfg.relations if eval_split != "test"
                          else None, decisions={eval_split: ecfg.decisions.path})
        nodes, edges, _, _ = build_split(inp, eval_split, pairs, h, spec_edges, e.edge_types, c13=c13)
        nodes = node_order(nodes)
        dec_a, pa = apply_frozen(checkpoints(e.checkpoints_dir, e.base, e.seeds), nodes, edges, c13, abs_thr,
                                 e.seed_aggregation, f"{run.run_id}:{e.base}", e.graph_config_sha256, True)
        dec_g, pg = apply_frozen(checkpoints(e.checkpoints_dir, graph_model, e.seeds), nodes, edges, c13, abs_thr,
                                 e.seed_aggregation, f"{run.run_id}:{graph_model}", e.graph_config_sha256, True)
        decs = {e.base: dec_a, graph_model: dec_g}
        abl_names = []
        if keep:
            _, ck = load_checkpoint(checkpoints(e.checkpoints_dir, graph_model, e.seeds)[0])
            spec, hidden = ck["spec"], ck["hidden"]
            tsplit = read_table("split", cfg.train_inputs.split)
            tpairs = read_table("pairs", cfg.train_inputs.pairs, split_df=tsplit)
            tpairs["split"] = tpairs["subject_id"].map(tsplit.set_index("subject_id")["split"])
            built = {sp: build_split(cfg.train_inputs, sp, tpairs[tpairs["split"] == sp], h, spec_edges,
                                     e.edge_types)[:2] for sp in ("fit", "val")}
            for path in cfg.ablations:
                ab = Ablation.model_validate(yaml.safe_load(Path(path).read_text()))
                etypes = [t for t in e.edge_types if t != ab.drop]
                temporal = e.temporal and ab.drop != "temporal"
                fn, fe = node_order(built["fit"][0]), built["fit"][1]
                vn, ve = node_order(built["val"][0]), built["val"][1]
                std = Standardiser.fit(fn)
                fit_g = to_graph_data(fn, fe[fe["edge_type"].isin(etypes)], std, temporal, cfg.train_label_sources)
                val_g = to_graph_data(vn, ve[ve["edge_type"].isin(etypes)], std, temporal, cfg.train_label_sources)
                paths = []
                for s in e.seeds:
                    res = train(spec, hidden, fit_g, val_g, s)
                    paths.append(save_checkpoint(Path(cfg.models_out) / ab.name / f"s{s}.pt", res.model, spec, hidden,
                                                 s, std, fit_g.n_features, etypes, temporal,
                                                 {"split_hash": h, "graph_config_sha256": e.graph_config_sha256,
                                                  "run_id": run.run_id, "ablation_of": graph_model}))
                decs[ab.name] = apply_frozen(paths, nodes, edges, c13, abs_thr, e.seed_aggregation,
                                             f"{run.run_id}:{ab.name}", e.graph_config_sha256)
                abl_names.append(ab.name)
        stable = load_stable(ecfg.stable_pairs, h, pids)
        strata = pair_strata(pairs, p2.strata, p2.cross_posture)
        labels = pd.read_parquet(ecfg.expert_labels)
        labels = labels[labels["pair_id"].isin(pids) & labels["benchmark"].isin(e.benchmarks)].reset_index(drop=True)
        if len(labels):
            level, lab = "finding", labels
        elif eval_split != "test" and ecfg.relations:
            level, lab = "zone", zone_labels(nodes, ["imagenome"])
        else:
            raise EvaluationInputError(f"no expert labels for the {eval_split} pairs")
        models, ref = model_inputs(decs, stable, strata, lab, pairs, level)
        rep_t = output_path(cfg.out_table, mode, eval_split)
        rep_t.parent.mkdir(parents=True, exist_ok=True)
        abl_table = None
        nums = {"e2_8_ablation.keep": keep, "e2_8_ablation.graph_model": graph_model}
        if abl_names:
            subj = pairs.set_index("pair_id")["subject_id"]
            comp = paired_bootstrap(models, [(graph_model, a) for a in abl_names],
                                    models[graph_model]["stable"]["pair_id"].map(subj).to_numpy(),
                                    ref["subject_id"].to_numpy(), ref["label"].to_numpy(), p2.fcr_denominator,
                                    e.bootstrap_n, p2.seed, e.ci_level)
            abl_table = comp.rename(columns={"b": "ablation", "a_better_ci": "kept_better_ci"}).drop(columns="a")
            abl_table.to_csv(rep_t.with_suffix(".csv"), index=False)
            write_latex_table(abl_table[["ablation", "metric", "a_value", "b_value", "diff", "ci_low", "ci_high",
                                         "kept_better_ci"]], rep_t,
                              f"E2.8 edge ablation ({mode}): kept model {graph_model} minus the model retrained "
                              "without one relation; positive macro-F1 / negative FPR differences mean the relation "
                              "carries gain.", "tab:e2_8_ablation")
            for r in abl_table[abl_table["metric"].isin(["fpr", "macro_f1"])].itertuples(index=False):
                nums[f"e2_8_ablation.{r.ablation}.{r.metric}.diff"] = r.diff
        acq = read_table("acq", cfg.acq) if cfg.acq else None
        groups = subgroups(pairs, strata, acq, cfg.mismatch)
        sg = subgroup_table(models, groups, ref, [e.base, graph_model], p2.strata, p2.fcr_denominator,
                            cfg.mismatch.min_rows)
        rep_s = output_path(cfg.out_subgroups, mode, eval_split)
        sg.to_csv(rep_s.with_suffix(".csv"), index=False)
        write_latex_table(sg, rep_s, f"E2.8 subgroups ({mode}): model {e.base} and {graph_model}; groups with fewer "
                          f"than {cfg.mismatch.min_rows} rows are exploratory.", "tab:e2_8_subgroups")
        rv = review_list(pa, pg, dec_a, dec_g, cfg.n_review)
        if level == "finding":
            fl = labels.drop_duplicates(["pair_id", "finding"]).set_index(["pair_id", "finding"])["label"]
            rv["expert_label_finding"] = [fl.get((p, f)) for p, f in zip(rv["pair_id"], rv["finding"], strict=True)]
            rv["graph_call_finding"] = rv.merge(finding_level(dec_g)[["pair_id", "finding", "call"]],
                                                on=["pair_id", "finding"], how="left")["call"].to_numpy()
        rv.to_csv(output_path(cfg.out_review, mode, eval_split), index=False)
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t6a4_graph_ablation.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
            if record:
                with Path(cfg.decisions_md).open("a") as f:
                    f.write("\n" + decision_entry(keep, kept, keep_rec.get("run_id", "?"), run.run_id, abl_table))
        elif record:
            log.warning("--record ignored: only the confirmatory run writes DECISIONS.md")
        end_run(run, {"mode": mode, **nums, "n_review": len(rv)})
        return {"mode": mode, "ablation": abl_table, "subgroups": sg, "review": rv, "run_id": run.run_id}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t6a4_graph_ablation.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--record", action="store_true", help="append the keep-or-drop entry to DECISIONS.md")
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    main(a.config, a.split, a.record, a.rerun_reason)
