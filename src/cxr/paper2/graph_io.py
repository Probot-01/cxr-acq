"""Inputs, checkpoints and the shared run steps of the change-graph scripts (T4.A4, T5.A3, T6.A4).

Checkpoints: ``<models_out>/<model>/s<seed>.pt`` holds the state dict and everything needed to
rebuild the same model on new graphs (kind, hidden size, number of input features, standardiser,
edge types, temporal flag, split hash, graph-config SHA-256, run id).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.graph_build import EdgeSpec, build_edges, build_nodes
from cxr.paper2.graph_models import ChangeGraphModel, Standardiser, to_graph_data
from cxr.paper2.graph_train import ModelSpec
from cxr.shared.io import read_table


class GraphInputs(BaseModel):
    """Contract tables the graph is built from; ``decisions`` maps split -> C13 path."""

    model_config = ConfigDict(extra="forbid")
    split: str
    pairs: str
    scores: str
    score_col: str = Field("prob", pattern="^(prob|logit)$")
    labels: str | None = None
    zones: str | None = None
    stable_pairs: str | None = None
    relations: str | None = None
    decisions: dict[str, str]
    decisions_run_id: str | None = None


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model_specs(paths: list[str]) -> list[ModelSpec]:
    specs = [ModelSpec.model_validate(yaml.safe_load(Path(p).read_text())) for p in paths]
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"model names must be unique: {names}")
    return specs


def absent_thresholds(decision_config: str | None) -> dict:
    """S4 absent thresholds from the T4.A2 config (one source for the rule and the graph)."""
    if not decision_config:
        return {}
    d = yaml.safe_load(Path(decision_config).read_text()) or {}
    return dict(d.get("absent_threshold") or {})


def build_split(inp: GraphInputs, split_name: str, pairs: pd.DataFrame, h: str, spec: EdgeSpec,
                edge_types: list[str], c13: pd.DataFrame | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """Nodes, edges, builder counts and the C13 rows of one split.

    ``pairs`` must already be restricted to the split (callers go through the test lock for test).
    ``c13``: given directly (e.g. already loaded), else read from ``inp.decisions[split_name]``.
    """
    if c13 is None:
        c13 = read_table("p2_decisions", inp.decisions[split_name], current_split_hash=h)
    if inp.decisions_run_id:
        c13 = c13[c13["run_id"] == inp.decisions_run_id]
    elif c13["run_id"].nunique() > 1:
        raise ValueError(f"{split_name}: C13 holds several runs; set inputs.decisions_run_id")
    c13 = c13[c13["pair_id"].isin(set(pairs["pair_id"]))].reset_index(drop=True)
    scores = read_table("scores", inp.scores, current_split_hash=h)
    labels = read_table("labels_n1", inp.labels, current_split_hash=h) if inp.labels else None
    zones = read_table("zones", inp.zones) if inp.zones else None
    stable = read_table("stable_pairs", inp.stable_pairs, current_split_hash=h) if inp.stable_pairs else None
    rel = pd.read_csv(inp.relations) if inp.relations and Path(inp.relations).exists() else None
    nodes, counts = build_nodes(c13, pairs, scores, score_col=inp.score_col, labels_n1=labels, zones=zones,
                                relations=rel, stable=stable)
    return nodes, build_edges(nodes, spec, edge_types), counts, c13


def save_checkpoint(path: str | Path, model: ChangeGraphModel, spec: ModelSpec, hidden: int, seed: int,
                    std: Standardiser, n_features: int, edge_types: list[str], temporal: bool, meta: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "spec": spec.model_dump(), "hidden": hidden, "seed": seed,
                "standardiser": {"mean": std.mean, "std": std.std}, "n_features": n_features,
                "edge_types": list(edge_types), "temporal": temporal, **meta}, p)
    return p


def load_checkpoint(path: str | Path) -> tuple[ChangeGraphModel, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    spec = ModelSpec.model_validate(ck["spec"])
    model = ChangeGraphModel(spec.kind, ck["n_features"], ck["hidden"], dropout=spec.dropout)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ck["spec"] = spec
    ck["std"] = Standardiser(ck["standardiser"]["mean"], ck["standardiser"]["std"])
    return model, ck


def graph_data_for(nodes: pd.DataFrame, edges: pd.DataFrame, ck: dict, label_sources=None):
    """GraphData built with a checkpoint's standardiser, temporal flag and edge types."""
    e = edges[edges["edge_type"].isin(ck["edge_types"])]
    return to_graph_data(nodes, e, ck["std"], ck["temporal"], label_sources)


def node_order(nodes: pd.DataFrame) -> pd.DataFrame:
    """Nodes in GraphData order (sorted by pair_id, node_id), index reset."""
    return nodes.sort_values(["pair_id", "node_id"]).reset_index(drop=True)


def checkpoints(models_out: str | Path, model: str, seeds: list[int]) -> list[Path]:
    ps = [Path(models_out) / model / f"s{s}.pt" for s in seeds]
    missing = [str(p) for p in ps if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen checkpoints for {model}: {missing}")
    return ps


def mean_range(values: list[float]) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    return float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v))
