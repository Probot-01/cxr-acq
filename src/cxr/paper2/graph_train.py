"""Training, prediction and decision constraints for the change-graph models (T4.A4).

* ``train`` fits one model on fit graphs: Adam, class-weighted cross-entropy on labelled nodes,
  mini-batches of study pairs, early stopping on the val loss (val only, never test).
* ``select_and_train`` picks the hidden size on val (seed of the config), then trains every seed.
* ``predict_proba`` returns class probabilities for every node; ``seed_average`` averages seeds.
* ``apply_constraints`` turns three-class graph output into the six-way decision with the rule's
  constraints applied after the model (methodology 6.5): an indeterminate C13 row stays
  indeterminate; "new" only if the prior is known absent, "resolved" only if the current state is
  known absent. ``check_constraints`` asserts both (T4.A4 step 4).
* ``graph_decisions`` writes the graph's decisions in C13 format (evidence columns unchanged), so
  the P5 evaluation code reads graph output exactly like the calibrated rule's.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.decide import known_absent
from cxr.paper2.graph_models import CLASSES, ChangeGraphModel, GraphData, drop_edges, n_parameters

MAX_PARAMS = 50_000  # methodology 6.5: small by design


class ModelSpec(BaseModel):
    """One model config (configs/paper2/graph_models/<name>.yaml)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: str = Field(pattern="^(independent|neighbour_mean|gnn|gat)$")
    no_edges: bool = False  # true for the parameter-matched no-edge control
    hidden_grid: list[int] = Field(default_factory=lambda: [32, 64])
    dropout: float = Field(0.1, ge=0, lt=1)
    lr: float = Field(3e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    batch_pairs: int = Field(256, ge=1)
    max_epochs: int = Field(60, ge=1)
    patience: int = Field(8, ge=1)
    class_weights: bool = True


@dataclass
class TrainResult:
    model: ChangeGraphModel
    hidden: int
    seed: int
    best_epoch: int
    best_val_loss: float
    history: list[dict] = field(default_factory=list)


def _class_weights(y: np.ndarray) -> torch.Tensor:
    lab = y[y >= 0]
    cnt = np.bincount(lab, minlength=len(CLASSES)).astype(float)
    w = np.where(cnt > 0, cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), 0.0)
    return torch.as_tensor(w, dtype=torch.float32)


def _loss(model: ChangeGraphModel, g: GraphData, weights: torch.Tensor | None) -> float:
    model.eval()
    with torch.no_grad():
        b = g.batch()
        m = b["y"] >= 0
        if not m.any():
            return float("nan")
        return float(torch.nn.functional.cross_entropy(model(b)[m], b["y"][m], weight=weights))


def train(spec: ModelSpec, hidden: int, fit: GraphData, val: GraphData, seed: int) -> TrainResult:
    """Train one model with early stopping on val loss. Graphs for the control are stripped of edges."""
    if spec.no_edges:
        fit, val = drop_edges(fit), drop_edges(val)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 31])
    model = ChangeGraphModel(spec.kind, fit.n_features, hidden, dropout=spec.dropout)
    if n_parameters(model) > MAX_PARAMS:
        raise ValueError(f"{spec.name} hidden={hidden}: {n_parameters(model)} parameters > {MAX_PARAMS}")
    w = _class_weights(fit.y) if spec.class_weights else None
    opt = torch.optim.Adam(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    best, best_state, best_epoch, bad, hist = np.inf, copy.deepcopy(model.state_dict()), 0, 0, []
    labelled_pairs = np.unique(np.searchsorted(fit.node_ptr, np.nonzero(fit.y >= 0)[0], side="right") - 1)
    if len(labelled_pairs) == 0:
        raise ValueError("no labelled nodes in the fit graphs")
    for epoch in range(spec.max_epochs):
        model.train()
        order = rng.permutation(labelled_pairs)
        tot = 0.0
        for i in range(0, len(order), spec.batch_pairs):
            b = fit.batch(order[i:i + spec.batch_pairs])
            m = b["y"] >= 0
            loss = torch.nn.functional.cross_entropy(model(b)[m], b["y"][m], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * int(m.sum())
        vl = _loss(model, val, w)
        hist.append({"epoch": epoch, "train_loss": tot / max(1, int((fit.y >= 0).sum())), "val_loss": vl})
        if vl < best - 1e-6:
            best, best_state, best_epoch, bad = vl, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= spec.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, hidden, seed, best_epoch, float(best), hist)


def select_and_train(spec: ModelSpec, fit: GraphData, val: GraphData,
                     seeds: list[int]) -> tuple[int, list[TrainResult]]:
    """Choose the hidden size on val loss with the first seed, then train all seeds at that size."""
    first = {h: train(spec, h, fit, val, seeds[0]) for h in spec.hidden_grid}
    hidden = min(first, key=lambda h: first[h].best_val_loss)
    results = [first[hidden]] + [train(spec, hidden, fit, val, s) for s in seeds[1:]]
    return hidden, results


def predict_proba(model: ChangeGraphModel, g: GraphData, no_edges: bool = False) -> np.ndarray:
    """Class probabilities [n_nodes, 3] in CLASSES order (nodes in GraphData order)."""
    if no_edges:
        g = drop_edges(g)
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(g.batch()), 1).numpy()


def seed_average(probs: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(probs), axis=0)


def apply_constraints(nodes: pd.DataFrame, pred: np.ndarray, absent_threshold: dict) -> np.ndarray:
    """Six-way decisions from three-class predictions (index into CLASSES), node rows in ``nodes`` order.

    Indeterminate C13 rows stay indeterminate; worse -> new only if the prior is known absent;
    improved -> resolved only if the current state is known absent (``decide.known_absent``).
    """
    three = np.asarray(CLASSES, dtype=object)[pred]
    prior_abs = known_absent(nodes["prior_state"], nodes["s0"], nodes["finding"], absent_threshold).to_numpy()
    cur_abs = known_absent(nodes["current_state"], nodes["s1"], nodes["finding"], absent_threshold).to_numpy()
    dec = three.copy()
    dec[(three == "worse") & prior_abs] = "new"
    dec[(three == "improved") & cur_abs] = "resolved"
    dec[(nodes["decision"] == "indeterminate").to_numpy()] = "indeterminate"
    return dec


def check_constraints(nodes: pd.DataFrame, dec: np.ndarray, absent_threshold: dict) -> None:
    """Raise AssertionError if the graph changed an indeterminate row or made an unsupported new/resolved."""
    ind = (nodes["decision"] == "indeterminate").to_numpy()
    if not (dec[ind] == "indeterminate").all():
        raise AssertionError("graph changed an indeterminate decision")
    if (dec[~ind] == "indeterminate").any():
        raise AssertionError("graph produced indeterminate where the calibrated rule decided")
    prior_abs = known_absent(nodes["prior_state"], nodes["s0"], nodes["finding"], absent_threshold).to_numpy()
    cur_abs = known_absent(nodes["current_state"], nodes["s1"], nodes["finding"], absent_threshold).to_numpy()
    if ((dec == "new") & ~prior_abs).any():
        raise AssertionError("graph produced 'new' where the prior is not known absent")
    if ((dec == "resolved") & ~cur_abs).any():
        raise AssertionError("graph produced 'resolved' where the current state is not known absent")


def graph_decisions(c13: pd.DataFrame, nodes: pd.DataFrame, dec: np.ndarray, run_id: str) -> pd.DataFrame:
    """C13-format table: the calibrated rule's rows with ``decision`` replaced by the graph's on graph
    nodes. Rows that are not graph nodes (dropped: failed mask, no score) keep their C13 decision."""
    out = c13.copy()
    m = nodes[["pair_id", "finding", "zone"]].assign(_g=dec)
    out = out.merge(m, on=["pair_id", "finding", "zone"], how="left")
    has = out["_g"].notna()
    out.loc[has, "decision"] = out.loc[has, "_g"]
    out["run_id"] = run_id
    return out.drop(columns="_g")
