"""Change-graph models A-D and the no-edge control (T4.A4; methodology Section 6.5), plain PyTorch.

Decision for DECISIONS.md (T4.A4 asks to choose): plain PyTorch, no PyTorch Geometric. The graphs
are tiny (at most 72 nodes per study pair), message passing is two ``index_add_`` calls, and one
dependency fewer keeps the approved machine's environment simple.

All models read the same node inputs (``NodeFeatures``) and end in the same output layer, which
also receives the calibrated evidence through a skip connection, so the graph cannot hide it:

* A ``independent``: per-node MLP (no graph).
* B ``neighbour_mean``: fixed rule-based aggregation; the mean of the neighbours' raw inputs is
  appended to each node's input, then the same MLP as A.
* C ``gnn``: two message-passing layers with mean aggregation, h' = ReLU(W_s h + W_n mean_j h_j).
* D ``gat``: two graph-attention layers (single head, self included in the attention set).
* control: model C trained and applied with every edge removed (same parameters, no edges).

Output: logits over ``CLASSES = (improved, stable, worse)``. The decision rule's "new"/"resolved"
and indeterminate constraints are applied after the model (``graph_train.apply_constraints``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from cxr.paper2.graph_build import STATES

CLASSES = ("improved", "stable", "worse")
LABEL_TO_CLASS = {"improved": 0, "no_change": 1, "stable": 1, "worsened": 2}
FINDINGS = ("pleural_effusion", "consolidation", "atelectasis", "lung_opacity", "pulmonary_oedema",
            "pneumothorax", "nodule_mass", "enlarged_cardiac_silhouette")
ZONES = ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP", "CS")
NUMERIC = ("s0", "s1", "delta_s", "q_lo", "q_hi", "Q_k", "E", "p_plus", "p_minus")
TEMPORAL = ("s0",)  # plus the prior-state one-hot
MODEL_KINDS = ("independent", "neighbour_mean", "gnn", "gat")
EDGE_CODES = {"bilateral": 0, "neighbour": 1, "finding": 2}


@dataclass
class Standardiser:
    """Mean and standard deviation of the numeric node inputs, fitted on fit nodes only."""

    mean: dict
    std: dict

    @classmethod
    def fit(cls, nodes: pd.DataFrame) -> Standardiser:
        m = {c: float(np.nan_to_num(nodes[c].astype(float).mean())) for c in NUMERIC}
        s = {c: float(nodes[c].astype(float).std()) for c in NUMERIC}
        s = {c: (v if np.isfinite(v) and v > 1e-8 else 1.0) for c, v in s.items()}
        return cls(m, s)


@dataclass
class GraphData:
    """Many study-pair graphs as one disjoint graph (numpy arrays; ``batch`` makes torch tensors).

    x: [N, F] node inputs; ev: [N, 4] calibrated evidence (margins outside the calibrated interval,
    p_plus, p_minus); f_idx, z_idx: finding and zone indices; y: class index or -1 (unlabelled);
    node_ptr: CSR offsets of each pair's nodes (nodes sorted by pair); src, dst, etype: edges with
    global node indices; edge_ptr: CSR offsets of each pair's edges.
    """

    pair_ids: np.ndarray
    x: np.ndarray
    ev: np.ndarray
    f_idx: np.ndarray
    z_idx: np.ndarray
    y: np.ndarray
    node_ptr: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    etype: np.ndarray
    edge_ptr: np.ndarray

    @property
    def n_pairs(self) -> int:
        return len(self.pair_ids)

    @property
    def n_features(self) -> int:
        return self.x.shape[1]

    def batch(self, pair_index: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        """Torch tensors for a subset of pairs (all pairs if None); edges are re-indexed."""
        if pair_index is None:
            sel_nodes = np.arange(len(self.x))
            src, dst, et = self.src, self.dst, self.etype
        else:
            pair_index = np.asarray(pair_index)
            ns, ne = self.node_ptr[pair_index], self.node_ptr[pair_index + 1]
            sel_nodes = np.concatenate([np.arange(a, b) for a, b in zip(ns, ne, strict=True)]) if len(ns) else \
                np.array([], int)
            new_start = np.concatenate([[0], np.cumsum(ne - ns)[:-1]]) if len(ns) else np.array([], int)
            es, ee = self.edge_ptr[pair_index], self.edge_ptr[pair_index + 1]
            eidx = np.concatenate([np.arange(a, b) for a, b in zip(es, ee, strict=True)]) if len(es) else \
                np.array([], int)
            shift = np.repeat(new_start - ns, ee - es)
            src, dst, et = self.src[eidx] + shift, self.dst[eidx] + shift, self.etype[eidx]
        return {"x": torch.as_tensor(self.x[sel_nodes], dtype=torch.float32),
                "ev": torch.as_tensor(self.ev[sel_nodes], dtype=torch.float32),
                "f": torch.as_tensor(self.f_idx[sel_nodes], dtype=torch.long),
                "z": torch.as_tensor(self.z_idx[sel_nodes], dtype=torch.long),
                "y": torch.as_tensor(self.y[sel_nodes], dtype=torch.long),
                "src": torch.as_tensor(src, dtype=torch.long), "dst": torch.as_tensor(dst, dtype=torch.long),
                "etype": torch.as_tensor(et, dtype=torch.long), "node_index": torch.as_tensor(sel_nodes)}


def node_features(nodes: pd.DataFrame, std: Standardiser, temporal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Node input matrix and evidence matrix.

    x columns: standardised NUMERIC (NaN -> 0 after standardising), has_interval, ood, prior-state
    one-hot (POS, NEG, UNC, UNM). With ``temporal=False`` (edge-type ablation), s0 and the prior
    state are zeroed. ev columns: margin_plus = delta_s - (q_hi + Q_k), margin_minus =
    (q_lo - Q_k) - delta_s (0 when no interval), p_plus, p_minus (1 when missing).
    """
    cols = []
    for c in NUMERIC:
        v = (nodes[c].astype(float).to_numpy() - std.mean[c]) / std.std[c]
        v = np.nan_to_num(v, nan=0.0)
        if not temporal and c in TEMPORAL:
            v = np.zeros_like(v)
        cols.append(v)
    has_iv = nodes[["q_lo", "q_hi"]].notna().all(axis=1).to_numpy(float)
    ood = nodes["ood"].astype(float).to_numpy() if "ood" in nodes else np.zeros(len(nodes))
    prior = np.stack([(nodes["prior_state"] == s).to_numpy(float) for s in STATES], axis=1)
    if not temporal:
        prior = np.zeros_like(prior)
    x = np.column_stack([*cols, has_iv, ood, prior]).astype(np.float32)
    qk = nodes["Q_k"].astype(float).fillna(0.0).to_numpy()
    ds = nodes["delta_s"].astype(float).to_numpy()
    mp = np.nan_to_num(ds - (nodes["q_hi"].astype(float).to_numpy() + qk), nan=0.0)
    mm = np.nan_to_num((nodes["q_lo"].astype(float).to_numpy() - qk) - ds, nan=0.0)
    pp = nodes["p_plus"].astype(float).fillna(1.0).to_numpy()
    pm = nodes["p_minus"].astype(float).fillna(1.0).to_numpy()
    ev = np.column_stack([mp, mm, pp, pm]).astype(np.float32)
    return x, ev


def to_graph_data(nodes: pd.DataFrame, edges: pd.DataFrame, std: Standardiser, temporal: bool = True,
                  label_sources: tuple[str, ...] | list[str] | None = None) -> GraphData:
    """Pack C16 nodes and edges (one split) into ``GraphData``.

    ``label_sources``: which label sources count as training/eval targets (None = all labelled nodes).
    Nodes must be sorted by (pair_id, node_id); edges refer to node_id within their pair.
    """
    n = nodes.sort_values(["pair_id", "node_id"]).reset_index(drop=True)
    pair_codes, pair_ids = pd.factorize(n["pair_id"], sort=False)
    counts = np.bincount(pair_codes, minlength=len(pair_ids))
    node_ptr = np.concatenate([[0], np.cumsum(counts)])
    x, ev = node_features(n, std, temporal)
    f_idx = n["finding"].map({f: i for i, f in enumerate(FINDINGS)}).to_numpy(int)
    z_idx = n["zone"].map({z: i for i, z in enumerate(ZONES)}).to_numpy(int)
    y = n["label"].map(LABEL_TO_CLASS)
    if label_sources is not None:
        y = y.where(n["label_source"].isin(list(label_sources)))
    y = y.fillna(-1).to_numpy(int)
    gidx = {(p, int(k)): i for i, (p, k) in enumerate(zip(n["pair_id"], n["node_id"], strict=True))}
    e = edges[edges["edge_type"].isin(list(EDGE_CODES))]
    if len(e):
        src = np.array([gidx[(p, int(s))] for p, s in zip(e["pair_id"], e["src"], strict=True)], int)
        dst = np.array([gidx[(p, int(d))] for p, d in zip(e["pair_id"], e["dst"], strict=True)], int)
        et = e["edge_type"].map(EDGE_CODES).to_numpy(int)
        order = np.argsort(src, kind="stable")  # edges of one pair are contiguous because nodes are
        src, dst, et = src[order], dst[order], et[order]
        epair = pair_codes[src]
    else:
        src = dst = et = epair = np.array([], int)
    edge_ptr = np.concatenate([[0], np.cumsum(np.bincount(epair, minlength=len(pair_ids)))])
    return GraphData(np.asarray(pair_ids), x, ev, f_idx, z_idx, y, node_ptr, src, dst, et, edge_ptr)


def drop_edges(g: GraphData) -> GraphData:
    """The same graphs with every edge removed (no-edge control)."""
    e = np.array([], int)
    return GraphData(g.pair_ids, g.x, g.ev, g.f_idx, g.z_idx, g.y, g.node_ptr, e, e, e,
                     np.zeros(g.n_pairs + 1, int))


# ---------------------------------------------------------------- layers

def mean_neighbours(h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Mean of h over each node's incoming neighbours (0 for a node without neighbours)."""
    agg = torch.zeros_like(h).index_add_(0, dst, h[src])
    deg = torch.zeros(h.shape[0], device=h.device).index_add_(0, dst, torch.ones(len(dst), device=h.device))
    return agg / deg.clamp(min=1).unsqueeze(1)


class GATLayer(nn.Module):
    """Single-head graph attention (Velickovic et al. 2018) with the node itself in its attention set."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.empty(d_out))
        self.a_dst = nn.Parameter(torch.empty(d_out))
        self.bias = nn.Parameter(torch.zeros(d_out))
        nn.init.normal_(self.a_src, std=0.1)
        nn.init.normal_(self.a_dst, std=0.1)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        loop = torch.arange(n, device=h.device)
        s, d = torch.cat([src, loop]), torch.cat([dst, loop])
        wh = self.lin(h)
        e = nn.functional.leaky_relu((wh[s] * self.a_src).sum(1) + (wh[d] * self.a_dst).sum(1), 0.2)
        emax = torch.full((n,), -torch.inf, device=h.device).scatter_reduce(0, d, e, reduce="amax")
        w = torch.exp(e - emax[d])
        den = torch.zeros(n, device=h.device).index_add_(0, d, w)
        alpha = w / den[d]
        out = torch.zeros_like(wh).index_add_(0, d, wh[s] * alpha.unsqueeze(1))
        return out + self.bias


# ---------------------------------------------------------------- models

class ChangeGraphModel(nn.Module):
    """One of the four model kinds; see module docstring. ``n_features``: width of GraphData.x."""

    def __init__(self, kind: str, n_features: int, hidden: int = 32, emb_finding: int = 4, emb_zone: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind {kind!r}; one of {MODEL_KINDS}")
        self.kind, self.hidden = kind, hidden
        self.emb_f = nn.Embedding(len(FINDINGS), emb_finding)
        self.emb_z = nn.Embedding(len(ZONES), emb_zone)
        d_in = n_features + emb_finding + emb_zone + 4  # + evidence also as input
        if kind == "neighbour_mean":
            d_in += n_features + 4
        self.inp = nn.Linear(d_in, hidden)
        if kind in ("independent", "neighbour_mean"):
            self.l1, self.l2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        elif kind == "gnn":
            self.s1, self.n1 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden, bias=False)
            self.s2, self.n2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden, bias=False)
        else:
            self.g1, self.g2 = GATLayer(hidden, hidden), GATLayer(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, len(CLASSES))
        self.skip = nn.Linear(4, len(CLASSES))  # calibrated evidence straight to the output layer

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x, ev, src, dst = b["x"], b["ev"], b["src"], b["dst"]
        parts = [x, ev, self.emb_f(b["f"]), self.emb_z(b["z"])]
        if self.kind == "neighbour_mean":
            parts.append(mean_neighbours(torch.cat([x, ev], 1), src, dst))
        h = torch.relu(self.inp(torch.cat(parts, 1)))
        if self.kind in ("independent", "neighbour_mean"):
            h = torch.relu(self.l1(self.drop(h)))
            h = torch.relu(self.l2(self.drop(h)))
        elif self.kind == "gnn":
            h = torch.relu(self.s1(h) + self.n1(mean_neighbours(h, src, dst)))
            h = torch.relu(self.s2(self.drop(h)) + self.n2(mean_neighbours(self.drop(h), src, dst)))
        else:
            h = nn.functional.elu(self.g1(h, src, dst))
            h = nn.functional.elu(self.g2(self.drop(h), src, dst))
        return self.out(self.drop(h)) + self.skip(ev)


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
