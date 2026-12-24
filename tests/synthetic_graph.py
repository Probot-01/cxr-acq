"""Invented change-graph inputs for the T4.A4 / T5.A3 / T6.A4 tests (no real records).

``graph_task`` makes C16-shaped nodes (with the extra columns the builder adds) for study pairs of
two findings x four zones (RLZ, RCP, LLZ, LCP), and edges from a small edge spec:

* ``signal="neighbour"``: a node's label is set by its bilateral mirror node's score change
  (worse if the mirror's delta_s > 1, improved if < -1, else stable); its own delta_s is unrelated.
  Models that pass messages along bilateral edges can learn it, an independent model cannot.
* ``signal="own"``: a node's label is set by its own delta_s; neighbours carry nothing extra.

``pipeline_inputs`` makes C03 pairs, C05 split, C09 scores, C06 labels, C07 zones, C11 stable rows,
ImaGenome-style relations and C13 decisions for ``graph_build.build_nodes`` and the scripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr.paper2.graph_build import EdgeSpec, build_edges
from cxr.shared.io import split_hash, write_table

FINDINGS = ["pleural_effusion", "lung_opacity"]
ZONES = ["RLZ", "RCP", "LLZ", "LCP"]
MIRROR = {"RLZ": "LLZ", "LLZ": "RLZ", "RCP": "LCP", "LCP": "RCP"}
SPEC = EdgeSpec(bilateral=[("RLZ", "LLZ"), ("RCP", "LCP")], neighbour=[("RLZ", "RCP"), ("LLZ", "LCP")],
                finding_same_zone=[("lung_opacity", "pleural_effusion")])
TRANS = ["PA>PA", "AP>AP", "PA>AP", "AP>PA"]


def _cls(ds: np.ndarray) -> np.ndarray:
    return np.where(ds > 1.0, "worsened", np.where(ds < -1.0, "improved", "no_change"))


def graph_task(n_pairs: int, seed: int, signal: str = "neighbour",
               prefix: str = "g") -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pairs):
        pid = f"fx:{prefix}{p:04d}"
        ds = {(f, z): float(rng.normal(0, 1.4)) for f in FINDINGS for z in ZONES}
        for f in FINDINGS:
            for z in ZONES:
                d = ds[(f, z)]
                src = ds[(f, MIRROR[z])] if signal == "neighbour" else d
                rows.append({"pair_id": pid, "finding": f, "zone": z, "s0": 0.3, "s1": 0.3 + d, "delta_s": d,
                             "q_lo": -1.0, "q_hi": 1.0, "Q_k": 0.0, "E": max(-1.0 - d, d - 1.0),
                             "p_plus": float(np.clip(0.5 - d / 4, 0.001, 1)),
                             "p_minus": float(np.clip(0.5 + d / 4, 0.001, 1)),
                             "prior_state": "UNM", "current_state": "UNM", "quality_ok": True,
                             "label": str(_cls(np.array([src]))[0]), "label_source": "imagenome",
                             "subject_id": f"fx:s{p:04d}", "stratum": TRANS[p % 4],
                             "decision": "stable", "reason": None, "ood": False})
    nodes = pd.DataFrame(rows).sort_values(["pair_id", "finding", "zone"]).reset_index(drop=True)
    nodes["node_id"] = nodes.groupby("pair_id").cumcount()
    return nodes, build_edges(nodes, SPEC)


def pipeline_inputs(root: Path, n_subjects: int = 120, seed: int = 0) -> dict:
    """Contract tables for the T4.A4 script: fit / val / cal_p2 / test subjects, two pairs each."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    subjects = [f"fx:u{i:03d}" for i in range(n_subjects)]
    splits = ["fit"] * (n_subjects // 2) + ["val"] * (n_subjects // 4) + ["test"] * (n_subjects - 3 * n_subjects // 4)
    split = pd.DataFrame({"subject_id": subjects, "split": splits, "held_out_benchmark": False})
    h = split_hash(split)
    prows, srows, rrows, drows, lrows, zrows, crows = [], [], [], [], [], [], []
    for si, s in enumerate(subjects):
        for k in range(2):
            v0, v1 = TRANS[(si + k) % 4].split(">")
            a, b = f"fx:st{si:03d}{k}", f"fx:st{si:03d}{k + 1}"
            pid = f"{a}>{b}"
            da, db = f"fx:im{si:03d}{k}", f"fx:im{si:03d}{k + 1}"
            prows.append({"pair_id": pid, "subject_id": s, "prior_study": a, "current_study": b, "prior_dicom": da,
                          "current_dicom": db, "dt_days": 5.0, "v0": v0, "v1": v1, "o0": "erect", "o1": "erect"})
            ds = {(f, z): float(rng.normal(0, 0.15)) for f in FINDINGS for z in ZONES}
            for f in FINDINGS:
                for z in ZONES:
                    d = ds[(f, z)]
                    mirror = ds[(f, MIRROR[z])]
                    rel = str(_cls(np.array([mirror * 10]))[0]).replace("no_change", "no change")
                    stable_row = (k == 0) and rel == "no change"
                    if stable_row:
                        srows.append({"pair_id": pid, "finding": f, "zone": z, "population": "C2",
                                      "evidence_text_ids": ["fx:e"]})
                    else:
                        rrows.append({"prior_study": a, "current_study": b, "finding": f, "zone": z, "relation": rel})
                    s0 = float(rng.uniform(0.1, 0.4))
                    crows += [{"dicom_id": da, "finding": f, "zone": z, "logit": 0.0, "prob": s0,
                               "scorer_version": "fx"},
                              {"dicom_id": db, "finding": f, "zone": z, "logit": 0.0, "prob": s0 + d,
                               "scorer_version": "fx"}]
                    ind = (si % 17 == 0) and z == "RLZ"
                    drows.append({"pair_id": pid, "finding": f, "zone": z, "delta_s": d, "q_lo": -0.1, "q_hi": 0.1,
                                  "Q_k": 0.02, "p_plus": float(np.clip(0.5 - d * 3, 0.001, 1)),
                                  "p_minus": float(np.clip(0.5 + d * 3, 0.001, 1)),
                                  "decision": "indeterminate" if ind else
                                  ("worse" if d > 0.12 else "improved" if d < -0.12 else "stable"),
                                  "reason": "ood_descriptor" if ind else None, "stratum": f"{v0}>{v1}",
                                  "run_id": "fx-c13"})
            for st in (a, b):
                for f in FINDINGS:
                    lrows.append({"study_id": st, "finding": f, "zone": "RLZ", "state": "NEG" if si % 3 == 0 else "POS",
                                  "zone_inferred": False, "source": "text", "sentence_ids": [1]})
            for dd in (da, db):
                for z in ZONES:
                    zrows.append({"dicom_id": dd, "zone": z, "area_px": 100, "bbox": [0, 0, 1, 1], "rca_dice": 0.9,
                                  "quality_ok": not (si == 5 and z == "LCP"), "mask_rle": "1 1"})
    pairs = pd.DataFrame(prows)
    paths = {k: str(root / f"{k}.parquet") for k in ("split", "pairs", "scores", "labels", "zones", "stable", "c13")}
    write_table("split", split, paths["split"])
    (root / "split.sha256").write_text(h + "\n")
    write_table("pairs", pairs, paths["pairs"])
    write_table("scores", pd.DataFrame(crows).drop_duplicates(["dicom_id", "finding", "zone"]), paths["scores"],
                split_hash=h)
    write_table("labels_n1", pd.DataFrame(lrows).drop_duplicates(["study_id", "finding", "zone"]), paths["labels"],
                split_hash=h)
    write_table("zones", pd.DataFrame(zrows).drop_duplicates(["dicom_id", "zone"]), paths["zones"])
    write_table("stable_pairs", pd.DataFrame(srows), paths["stable"], split_hash=h)
    write_table("p2_decisions", pd.DataFrame(drows), paths["c13"], split_hash=h)
    pd.DataFrame(rrows).to_csv(root / "relations.csv", index=False)
    paths.update(relations=str(root / "relations.csv"), split_hash_file=str(root / "split.sha256"), hash=h)
    return paths
