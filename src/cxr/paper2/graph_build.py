"""Change-graph builder (T4.A4; methodology Section 6.5): contract C16 nodes and edges.

One graph per study pair. A node is one valid (finding, zone) row of the calibrated decision table
C13, with the inputs the graph models read:

* evidence from C13: ``delta_s, q_lo, q_hi, Q_k, p_plus, p_minus`` and the conformity score
  ``E = max(q_lo - delta_s, delta_s - q_hi)`` (score units);
* ``s0, s1``: region scores of the prior and current film (C09, column ``score_col``);
* ``prior_state`` / ``current_state``: report states from C06 (a missing row is UNM, never NEG);
* ``quality_ok``: both films' zone masks passed quality (C07); nodes that fail are dropped with
  their edges ("missing nodes are dropped", methodology 6.5);
* ``ood``: the C13 row was indeterminate because of an out-of-range acquisition descriptor;
* ``label`` / ``label_source``: ImaGenome comparison relations mapped to zones
  (worsened / improved / no_change; source ``imagenome``) and C2 stable pairs from C11 (``stable``;
  source ``c2_stable``). C1 retakes are never change labels. Conflicting labels are dropped and counted.

Edges come from ``configs/paper2/graph.yaml``: bilateral (same finding, mirror zone), neighbour
(same finding, adjacent zone on one side), finding relation (listed finding pairs, same zone or any
zone). Both directions are written; self-loops never. "Temporal" is encoded in the node input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.shared.io import write_table

EDGE_TYPES = ("bilateral", "neighbour", "finding", "temporal")
STATES = ("POS", "NEG", "UNC", "UNM")
RELATION_TO_LABEL = {"worsened": "worsened", "improved": "improved", "no change": "no_change",
                     "no_change": "no_change"}
KEY = ["pair_id", "finding", "zone"]


@dataclass
class EdgeSpec:
    """Edge lists from graph.yaml (undirected pairs)."""

    bilateral: list[tuple[str, str]] = field(default_factory=list)
    neighbour: list[tuple[str, str]] = field(default_factory=list)
    finding_same_zone: list[tuple[str, str]] = field(default_factory=list)
    finding_any_zone: list[tuple[str, str]] = field(default_factory=list)
    temporal_in_node_input: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> EdgeSpec:
        d = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(d) - {"bilateral", "neighbour", "finding_same_zone", "finding_any_zone", "temporal_in_node_input"}
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        pairs = {k: [tuple(x) for x in d.get(k, [])] for k in
                 ("bilateral", "neighbour", "finding_same_zone", "finding_any_zone")}
        for k, v in pairs.items():
            for p in v:
                if len(p) != 2 or p[0] == p[1]:
                    raise ValueError(f"{k}: bad pair {p} (need two different names)")
        return cls(**pairs, temporal_in_node_input=bool(d.get("temporal_in_node_input", True)))


def _lookup(df: pd.DataFrame, keys: list[pd.Series], index_cols: list[str], value: str) -> np.ndarray:
    s = df.drop_duplicates(index_cols).set_index(index_cols)[value]
    return pd.Series(list(zip(*keys, strict=True))).map(s).to_numpy()


def relation_labels(relations: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """ImaGenome comparison relations (T3 CSV: prior_study, current_study, finding, zone, relation) to
    zone-level labels keyed by pair_id. Rows without a zone or without a C03 pair are dropped."""
    r = relations.copy()
    bad = set(r["relation"]) - set(RELATION_TO_LABEL)
    if bad:
        raise ValueError(f"unknown relation values {sorted(bad)}")
    r = r[r["zone"].notna() & r["zone"].astype(str).str.strip().ne("")]
    r = r.merge(pairs[["pair_id", "prior_study", "current_study"]], on=["prior_study", "current_study"])
    r["label"] = r["relation"].map(RELATION_TO_LABEL)
    # several relations for one node: keep the node only if they agree
    g = r.groupby(KEY)["label"].agg(lambda x: x.iloc[0] if x.nunique() == 1 else None).reset_index()
    return g


def build_nodes(c13: pd.DataFrame, pairs: pd.DataFrame, scores: pd.DataFrame, *, score_col: str = "prob",
                labels_n1: pd.DataFrame | None = None, zones: pd.DataFrame | None = None,
                relations: pd.DataFrame | None = None, stable: pd.DataFrame | None = None
                ) -> tuple[pd.DataFrame, dict[str, int]]:
    """C16 node table for the pairs in ``c13`` (one C13 run).

    Returns (nodes, counts) where counts has rows_in, dropped_no_pair, dropped_no_score,
    dropped_mask, label_conflicts, nodes. Extra columns beyond C16: subject_id, stratum, Q_k,
    decision, reason, current_state, ood.
    """
    counts = {"rows_in": len(c13)}
    d = c13.merge(pairs[["pair_id", "subject_id", "prior_study", "current_study", "prior_dicom", "current_dicom"]],
                  on="pair_id", how="inner")
    counts["dropped_no_pair"] = len(c13) - len(d)
    sc = scores[["dicom_id", "finding", "zone", score_col]]
    d["s0"] = _lookup(sc, [d["prior_dicom"], d["finding"], d["zone"]], ["dicom_id", "finding", "zone"], score_col)
    d["s1"] = _lookup(sc, [d["current_dicom"], d["finding"], d["zone"]], ["dicom_id", "finding", "zone"], score_col)
    has = d["s0"].notna() & d["s1"].notna()
    counts["dropped_no_score"] = int((~has).sum())
    d = d[has].copy()
    if zones is not None:
        q0 = _lookup(zones, [d["prior_dicom"], d["zone"]], ["dicom_id", "zone"], "quality_ok")
        q1 = _lookup(zones, [d["current_dicom"], d["zone"]], ["dicom_id", "zone"], "quality_ok")
        d["quality_ok"] = pd.Series(q0).fillna(False).astype(bool).to_numpy() & \
            pd.Series(q1).fillna(False).astype(bool).to_numpy()
    else:
        d["quality_ok"] = True
    mask_fail = d["reason"].fillna("").str.contains("mask_failure")
    d["quality_ok"] = d["quality_ok"] & ~mask_fail
    counts["dropped_mask"] = int((~d["quality_ok"]).sum())
    d = d[d["quality_ok"]].copy()
    if labels_n1 is not None:
        st = labels_n1[["study_id", "finding", "zone", "state"]]
        d["prior_state"] = _lookup(st, [d["prior_study"], d["finding"], d["zone"]],
                                   ["study_id", "finding", "zone"], "state")
        d["current_state"] = _lookup(st, [d["current_study"], d["finding"], d["zone"]],
                                     ["study_id", "finding", "zone"], "state")
    else:
        d["prior_state"] = None
        d["current_state"] = None
    d["prior_state"] = d["prior_state"].fillna("UNM")  # missing label = not mentioned, never NEG
    d["current_state"] = d["current_state"].fillna("UNM")
    d["E"] = np.maximum(d["q_lo"] - d["delta_s"], d["delta_s"] - d["q_hi"])
    d["ood"] = d["reason"].fillna("").str.contains("ood_descriptor")
    # labels
    lab = pd.Series([None] * len(d), index=d.index, dtype=object)
    src = pd.Series([None] * len(d), index=d.index, dtype=object)
    conflicts = 0
    if stable is not None and len(stable):
        c2 = stable[stable["population"] == "C2"]
        is_c2 = pd.Series(list(zip(d["pair_id"], d["finding"], d["zone"], strict=True)), index=d.index).isin(
            set(zip(c2["pair_id"], c2["finding"], c2["zone"], strict=True)))
        lab[is_c2], src[is_c2] = "stable", "c2_stable"
    if relations is not None and len(relations):
        rl = relation_labels(relations, pairs)
        conflicts += int(rl["label"].isna().sum())
        rl = rl[rl["label"].notna()]
        r = pd.Series(_lookup(rl, [d["pair_id"], d["finding"], d["zone"]], KEY, "label"), index=d.index)
        has_r = r.notna()
        clash = has_r & lab.notna() & r.isin(["worsened", "improved"])  # C2 says stable, ImaGenome says change
        conflicts += int(clash.sum())
        lab[clash], src[clash] = None, None
        ok = has_r & ~clash
        lab[ok], src[ok] = r[ok], "imagenome"
    d["label"], d["label_source"] = lab, src
    counts["label_conflicts"] = conflicts
    d = d.sort_values(KEY).reset_index(drop=True)
    d["node_id"] = d.groupby("pair_id").cumcount().astype(int)
    counts["nodes"] = len(d)
    cols = ["pair_id", "node_id", "finding", "zone", "s0", "s1", "delta_s", "q_lo", "q_hi", "E", "p_plus", "p_minus",
            "prior_state", "quality_ok", "label", "label_source", "subject_id", "stratum", "Q_k", "decision", "reason",
            "current_state", "ood"]
    return d[cols], counts


def build_edges(nodes: pd.DataFrame, spec: EdgeSpec,
                edge_types: tuple[str, ...] | list[str] = ("bilateral", "neighbour", "finding")) -> pd.DataFrame:
    """C16 edges between the nodes of each pair (both directions, no self-loops, no duplicates).

    A pair of nodes linked by two rules (e.g. a finding relation that is also a neighbour) keeps one
    row per edge type. Nodes not in ``nodes`` (dropped) have no edges.
    """
    unknown = set(edge_types) - set(EDGE_TYPES)
    if unknown:
        raise ValueError(f"unknown edge types {sorted(unknown)}")
    n = nodes[["pair_id", "node_id", "finding", "zone"]]
    out = []

    def link(a: pd.DataFrame, b: pd.DataFrame, on: list[str], etype: str) -> None:
        m = a.merge(b, on=on, suffixes=("_a", "_b"))
        m = m[m["node_id_a"] != m["node_id_b"]]
        if len(m):
            out.append(pd.DataFrame({"pair_id": m["pair_id"], "src": m["node_id_a"], "dst": m["node_id_b"],
                                     "edge_type": etype}))
            out.append(pd.DataFrame({"pair_id": m["pair_id"], "src": m["node_id_b"], "dst": m["node_id_a"],
                                     "edge_type": etype}))

    for etype, rules in (("bilateral", spec.bilateral), ("neighbour", spec.neighbour)):
        if etype not in edge_types:
            continue
        for za, zb in rules:
            link(n[n["zone"] == za], n[n["zone"] == zb], ["pair_id", "finding"], etype)
    if "finding" in edge_types:
        for fa, fb in spec.finding_same_zone:
            link(n[n["finding"] == fa], n[n["finding"] == fb], ["pair_id", "zone"], "finding")
        for fa, fb in spec.finding_any_zone:
            link(n[n["finding"] == fa], n[n["finding"] == fb], ["pair_id"], "finding")
    if not out:
        return pd.DataFrame({"pair_id": pd.Series(dtype=str), "src": pd.Series(dtype=int),
                             "dst": pd.Series(dtype=int), "edge_type": pd.Series(dtype=str)})
    e = pd.concat(out, ignore_index=True).drop_duplicates(["pair_id", "src", "dst", "edge_type"])
    e["src"], e["dst"] = e["src"].astype(int), e["dst"].astype(int)
    return e.sort_values(["pair_id", "src", "dst", "edge_type"]).reset_index(drop=True)


def write_c16(nodes: pd.DataFrame, edges: pd.DataFrame, out_dir: str | Path, split_hash: str) -> tuple[Path, Path]:
    """Write C16 (nodes.parquet, edges.parquet) into ``out_dir`` with the split hash."""
    out = Path(out_dir)
    return (write_table("change_graph_nodes", nodes, out / "nodes.parquet", split_hash=split_hash),
            write_table("change_graph_edges", edges, out / "edges.parquet", split_hash=split_hash))
