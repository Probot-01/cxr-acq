"""T4.A4: change graph on fit/val. Builds C16, trains models A-D and the no-edge control (three seeds,
hidden size and early stopping on val), and reports the E2.8 metrics on val.

Usage: python scripts/t4a4_graph.py [--config configs/paper2/t4a4_graph.yaml]

Inputs: C13 of the calibrated rule on fit and val (T4.A2 with ``also_decide: {fit: ...}``), C03, C05,
C06, C07, C09, C11 and the ImaGenome relations CSV (T3.A3 format). No test row is read.
Outputs:
* C16 per split: ``<graph_out>/<split>/{nodes,edges}.parquet``;
* checkpoints ``<models_out>/<model>/s<seed>.pt``;
* graph decisions in C13 format on val, per model and seed (``<decisions_out>/<model>_s<seed>.parquet``);
* reports/tables: t4a4_graph_val.csv/.tex (seed-averaged models and the calibrated rule),
  t4a4_graph_val_seeds.csv (mean and range over seeds), t4a4_graph_val_comparisons.csv (paired
  patient bootstrap), t4a4_graph_val_keep.csv (keep rule on val, descriptive only),
  t4a4_graph_counts.csv (builder counts), t4a4_prereg_graph.yaml (settings for prereg.yaml, T4.J1);
* run record.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.config import load_config
from cxr.paper2.evaluation import pair_strata
from cxr.paper2.graph_build import EdgeSpec, write_c16
from cxr.paper2.graph_eval import (
    calls_for,
    keep_rule,
    model_table,
    paired_bootstrap,
    stable_decisions,
    three_class,
    zone_labels,
)
from cxr.paper2.graph_io import (
    GraphInputs,
    absent_thresholds,
    build_split,
    load_model_specs,
    mean_range,
    node_order,
    save_checkpoint,
    sha256_file,
)
from cxr.paper2.graph_models import Standardiser, n_parameters, to_graph_data
from cxr.paper2.graph_train import (
    apply_constraints,
    check_constraints,
    graph_decisions,
    predict_proba,
    seed_average,
    select_and_train,
)
from cxr.reporting import write_latex_table
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, split_hash, write_table
from cxr.utils import set_seed

log = logging.getLogger("t4a4")


class GraphConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "T4.A4"
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], min_length=1)
    inputs: GraphInputs
    decision_config: str | None = None
    graph: str
    edge_types: list[str] = Field(default_factory=lambda: ["bilateral", "neighbour", "finding"])
    temporal: bool = True
    train_label_sources: list[str] = Field(default_factory=lambda: ["imagenome", "c2_stable"])
    eval_label_sources: list[str] = Field(default_factory=lambda: ["imagenome"])
    models: list[str] = Field(min_length=1)
    strata: list[str]
    fcr_denominator: str = Field("all", pattern="^(all|decided)$")
    cp_confidence: float = Field(0.95, gt=0, lt=1)
    bootstrap_n: int = Field(500, ge=50)
    ci_level: float = Field(0.95, gt=0, lt=1)
    graph_out: str
    models_out: str
    decisions_out: str
    reports_dir: str = "reports/tables"


COMPARISONS = [("C", "A"), ("D", "A"), ("C", "B"), ("D", "B"), ("C", "control"), ("D", "control")]


def main(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, GraphConfig)
    set_seed(cfg.seed)
    inp = cfg.inputs
    if "test" in inp.decisions:
        raise ValueError("T4.A4 works on fit and val only; remove the test decisions")
    split = read_table("split", inp.split)
    h = split_hash(split)
    pairs = read_table("pairs", inp.pairs, split_df=split)  # test patients dropped
    pairs["split"] = pairs["subject_id"].map(split.set_index("subject_id")["split"])
    spec = EdgeSpec.from_yaml(cfg.graph)
    graph_sha = sha256_file(cfg.graph)
    specs = load_model_specs(cfg.models)
    abs_thr = absent_thresholds(cfg.decision_config)
    run = start_run({**cfg.model_dump(), "graph_config_sha256": graph_sha}, "p2", cfg.experiment, cfg.seed,
                    split_hash=h)
    try:
        built, counts = {}, []
        for sp in ("fit", "val"):
            nodes, edges, cnt, c13 = build_split(inp, sp, pairs[pairs["split"] == sp], h, spec, cfg.edge_types)
            if nodes.empty:
                raise ValueError(f"no graph nodes in {sp}")
            write_c16(nodes, edges, Path(cfg.graph_out) / sp, h)
            built[sp] = (node_order(nodes), edges, c13)
            counts.append({"split": sp, **cnt, "edges": len(edges),
                           **{f"edges_{t}": int((edges["edge_type"] == t).sum()) for t in cfg.edge_types},
                           "labelled_imagenome": int((nodes["label_source"] == "imagenome").sum()),
                           "labelled_c2_stable": int((nodes["label_source"] == "c2_stable").sum())})
        fit_nodes, fit_edges, _ = built["fit"]
        val_nodes, val_edges, val_c13 = built["val"]
        std = Standardiser.fit(fit_nodes)
        fit_g = to_graph_data(fit_nodes, fit_edges, std, cfg.temporal, cfg.train_label_sources)
        val_g = to_graph_data(val_nodes, val_edges, std, cfg.temporal, cfg.train_label_sources)

        val_pairs = pairs[pairs["split"] == "val"]
        strata = pair_strata(val_pairs, cfg.strata, False)
        subj = val_pairs.set_index("pair_id")["subject_id"]
        stable = read_table("stable_pairs", inp.stable_pairs, current_split_hash=h) if inp.stable_pairs else None
        stable = stable[stable["pair_id"].isin(set(val_pairs["pair_id"]))] if stable is not None else \
            pd.DataFrame(columns=["pair_id", "finding", "zone", "population"])
        labelled = zone_labels(val_nodes, cfg.eval_label_sources)
        label = labelled["label"].to_numpy()
        rule_stable = stable_decisions(stable, val_c13, strata, strict=False)
        if rule_stable.attrs["n_missing"]:
            log.warning("%d val stable rows have no C13 decision; left out", rule_stable.attrs["n_missing"])
        stable = rule_stable[["pair_id", "finding", "zone", "population"]]
        models = {"rule": {"stable": rule_stable, "label": label,
                           "call": calls_for(labelled, val_c13)}}
        seed_rows, prereg_models = [], {}
        out_dec = Path(cfg.decisions_out)
        for ms in specs:
            hidden, results = select_and_train(ms, fit_g, val_g, cfg.seeds)
            probs = []
            for res in results:
                save_checkpoint(Path(cfg.models_out) / ms.name / f"s{res.seed}.pt", res.model, ms, hidden, res.seed,
                                std, fit_g.n_features, cfg.edge_types, cfg.temporal,
                                {"split_hash": h, "graph_config_sha256": graph_sha, "run_id": run.run_id,
                                 "best_epoch": res.best_epoch, "best_val_loss": res.best_val_loss})
                p = predict_proba(res.model, val_g, ms.no_edges)
                probs.append(p)
                dec = apply_constraints(val_nodes, p.argmax(1), abs_thr)
                check_constraints(val_nodes, dec, abs_thr)
                gd = graph_decisions(val_c13, val_nodes, dec, f"{run.run_id}:{ms.name}:s{res.seed}")
                write_table("p2_decisions", gd, out_dec / f"{ms.name}_s{res.seed}.parquet", split_hash=h)
                st = stable_decisions(stable, gd, strata)
                m3 = three_class(label, calls_for(labelled, gd))
                seed_rows.append({"model": ms.name, "seed": res.seed, "hidden": hidden, "best_epoch": res.best_epoch,
                                  "val_loss": res.best_val_loss, "n_params": n_parameters(res.model),
                                  "fpr": float(np.isin(st["decision"], ["worse", "new"]).mean()) if len(st) else np.nan,
                                  **{k: m3[k] for k in ("macro_f1", "balanced_accuracy", "recall_worse",
                                                        "recall_improved", "recall_stable")}})
            dec = apply_constraints(val_nodes, seed_average(probs).argmax(1), abs_thr)
            check_constraints(val_nodes, dec, abs_thr)
            gd = graph_decisions(val_c13, val_nodes, dec, f"{run.run_id}:{ms.name}:mean")
            write_table("p2_decisions", gd, out_dec / f"{ms.name}_mean.parquet", split_hash=h)
            models[ms.name] = {"stable": stable_decisions(stable, gd, strata), "label": label,
                               "call": calls_for(labelled, gd)}
            prereg_models[ms.name] = {"config": ms.model_dump(), "hidden": hidden,
                                      "n_params": n_parameters(results[0].model)}

        rep = Path(cfg.reports_dir)
        rep.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(counts).to_csv(rep / "t4a4_graph_counts.csv", index=False)
        table = model_table(models, cfg.strata, cfg.fcr_denominator, cfg.cp_confidence)
        table.to_csv(rep / "t4a4_graph_val.csv", index=False)
        cols = ["model", "fpr", "fpr_cp_upper", "macro_f1", "balanced_accuracy", "recall_worse", "recall_stable",
                "recall_improved", "worse_as_improved", "improved_as_worse", "n"]
        write_latex_table(table[cols], rep / "t4a4_graph_val.tex",
                          "E2.8 on val: change-graph models (seed-averaged) and the calibrated rule; "
                          "false progression on stable rows, three-class metrics on ImaGenome zone labels.",
                          "tab:t4a4_graph_val")
        sr = pd.DataFrame(seed_rows)
        sr.to_csv(rep / "t4a4_graph_val_seeds_raw.csv", index=False)
        agg = []
        for name, g in sr.groupby("model", sort=False):
            r = {"model": name, "hidden": int(g["hidden"].iloc[0]), "n_params": int(g["n_params"].iloc[0])}
            for k in ("fpr", "macro_f1", "balanced_accuracy", "recall_worse", "recall_improved"):
                r[f"{k}_mean"], r[f"{k}_min"], r[f"{k}_max"] = mean_range(list(g[k]))
            agg.append(r)
        pd.DataFrame(agg).to_csv(rep / "t4a4_graph_val_seeds.csv", index=False)
        names = set(models)
        comps = [c for c in COMPARISONS if set(c) <= names]
        keep = kept = None
        if comps and len(label):
            st_subj = models["rule"]["stable"]["pair_id"].map(subj).to_numpy()
            comp = paired_bootstrap({k: v for k, v in models.items() if k != "rule"}, comps, st_subj,
                                    labelled["subject_id"].to_numpy(), label, cfg.fcr_denominator,
                                    cfg.bootstrap_n, cfg.seed, cfg.ci_level)
            comp.to_csv(rep / "t4a4_graph_val_comparisons.csv", index=False)
            cands = [c for c in ("C", "D") if c in names]
            if {"A", "B", "control"} <= names and cands:
                keep, kept, kt = keep_rule(comp, cands)
                kt.to_csv(rep / "t4a4_graph_val_keep.csv", index=False)
        snippet = {"paper2": {"e2_8": {
            "models": [s.name for s in specs], "candidates": [c for c in ("C", "D") if c in names],
            "base": "A", "rule_model": "B", "control": "control", "seeds": cfg.seeds,
            "seed_aggregation": "mean_prob", "edge_types": cfg.edge_types, "temporal": cfg.temporal,
            "graph_config_sha256": graph_sha, "checkpoints_dir": cfg.models_out,
            "settings": prereg_models, "recall_tolerance": 0.03, "beat_b": "ci",
            "gain_metrics": ["fpr", "macro_f1"]}}}
        (rep / "t4a4_prereg_graph.yaml").write_text(
            "# Proposed E2.8 block for prereg.yaml (T4.J1). Values come from this T4.A4 run; review before freezing.\n"
            + yaml.safe_dump(snippet, sort_keys=False))
        metrics = {"graph_config_sha256": graph_sha, "val_keep_rule_descriptive": keep, "val_kept_model": kept,
                   **{f"{r['model']}.{k}": r[k] for r in table.to_dict("records") for k in ("fpr", "macro_f1")}}
        end_run(run, metrics)
        print(table[cols].to_string(index=False))
        return {"table": table, "keep": keep, "kept": kept, "run_id": run.run_id}
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t4a4_graph.yaml")
    main(ap.parse_args().config)
