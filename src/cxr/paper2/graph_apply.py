"""Applying frozen change-graph checkpoints to a split, and scoring their decisions (T5.A3, T6.A4).

``apply_frozen`` loads the seeds of one model, averages their probabilities (or takes seed 0, as
pre-registered), applies the decision constraints and returns C13-format decisions.
``labelled_calls`` turns a C13-format table into three-class calls for expert labels: finding-level
labels (MS-CXR-T, ImaGenome gold in E2.3 format) go through ``evaluation.finding_level`` exactly as
in E2.3; zone-level labels (ImaGenome relations, val rehearsal) are matched row by row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from cxr.paper2.eval_io import DecisionInput
from cxr.paper2.evaluation import finding_level, match_labels
from cxr.paper2.graph_eval import calls_for, stable_decisions
from cxr.paper2.graph_io import graph_data_for, load_checkpoint, node_order
from cxr.paper2.graph_models import CLASSES
from cxr.paper2.graph_train import apply_constraints, check_constraints, graph_decisions, predict_proba


def apply_frozen(paths: list, nodes: pd.DataFrame, edges: pd.DataFrame, c13: pd.DataFrame, absent_threshold: dict,
                 aggregation: str, run_id: str, expect_graph_sha: str | None = None,
                 return_proba: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """C13-format decisions of one frozen model (one checkpoint per seed in ``paths``).

    With ``return_proba`` also returns the nodes (GraphData order) with columns p_improved, p_stable, p_worse.
    """
    nodes = node_order(nodes)
    probs = []
    use = paths[:1] if aggregation == "seed0" else paths
    for p in use:
        model, ck = load_checkpoint(p)
        if expect_graph_sha and ck.get("graph_config_sha256") != expect_graph_sha:
            raise ValueError(f"{p}: graph config hash differs from the pre-registered one")
        g = graph_data_for(nodes, edges, ck)
        probs.append(predict_proba(model, g, ck["spec"].no_edges))
    pr = np.mean(np.stack(probs), 0)
    dec = apply_constraints(nodes, pr.argmax(1), absent_threshold)
    check_constraints(nodes, dec, absent_threshold)
    out = graph_decisions(c13, nodes, dec, run_id)
    if not return_proba:
        return out
    pn = nodes[["pair_id", "finding", "zone"]].copy()
    for i, c in enumerate(CLASSES):
        pn[f"p_{c}"] = pr[:, i]
    return out, pn


def labelled_calls(decisions: pd.DataFrame, labels: pd.DataFrame, pairs: pd.DataFrame, level: str) -> pd.DataFrame:
    """Rows: benchmark, pair_id, finding, (zone), label, call, subject_id."""
    if level == "finding":
        m = match_labels(labels, finding_level(decisions), pairs)
        return m[["benchmark", "pair_id", "finding", "label", "call", "subject_id"]]
    if level == "zone":
        out = labels.copy()
        out["call"] = calls_for(labels, decisions)
        if "benchmark" not in out:
            out["benchmark"] = "imagenome_zone"
        return out
    raise ValueError(f"unknown label level {level!r}")


def model_inputs(decisions: dict[str, pd.DataFrame], stable: pd.DataFrame, strata: pd.Series, labels: pd.DataFrame,
                 pairs: pd.DataFrame, level: str, benchmarks: list[str] | None = None) -> tuple[dict, pd.DataFrame]:
    """Inputs for ``graph_eval.model_table`` / ``paired_bootstrap``: per model its stable decisions and its
    calls on the labelled rows (restricted to ``benchmarks``), with rows aligned across models.
    Returns (models dict, labelled rows of the first model: benchmark, pair_id, finding, label, subject_id)."""
    out, ref = {}, None
    for name, dec in decisions.items():
        lc = labelled_calls(dec, labels, pairs, level)
        if benchmarks is not None:
            lc = lc[lc["benchmark"].isin(benchmarks)]
        lc = lc.sort_values([c for c in ("benchmark", "pair_id", "finding", "zone") if c in lc]).reset_index(drop=True)
        if ref is None:
            ref = lc
        elif not (lc[["pair_id", "finding"]].to_numpy() == ref[["pair_id", "finding"]].to_numpy()).all():
            raise ValueError(f"labelled rows of {name} are not aligned with the other models")
        out[name] = {"stable": stable_decisions(stable, dec, strata), "label": lc["label"].to_numpy(),
                     "call": lc["call"].to_numpy()}
    return out, ref


class E28Config(BaseModel):
    """Paths only; models, seeds, keep-rule parameters and bootstrap size come from prereg.yaml."""

    model_config = ConfigDict(extra="forbid")
    prereg: str
    split: str
    split_hash: str
    pairs: str
    scores: str
    score_col: str = "prob"
    labels_n1: str | None = None
    zones: str | None = None
    stable_pairs: str
    expert_labels: str                 # E2.3 format: benchmark, pair_id, finding, label, zone (null)
    relations: str | None = None       # val rehearsal only: zone-level ImaGenome relations (T3 format)
    decisions: DecisionInput           # C13 of the calibrated rule ("ours") at the primary alpha
    graph: str = "configs/paper2/graph.yaml"
    decision_config: str | None = "configs/paper2/t4a2_decision.yaml"
    decisions_out: str = "data/processed/paper2/graph_decisions_eval"
    out_table: str = "reports/tables/e2_8.tex"
    out_comparisons: str = "reports/tables/e2_8_comparisons.tex"
    p5_md: str = "reports/phase_reviews/P5.md"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"
