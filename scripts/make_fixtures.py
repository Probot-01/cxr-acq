"""Write one synthetic fixture per contract (C01-C13, C16) to tests/fixtures/.

All identifiers and values are invented (prefix ``fx:``); no real record is used.
Re-running gives identical files (fixed seed). Usage: python scripts/make_fixtures.py
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cxr.shared.contracts import all_contracts  # noqa: E402
from cxr.shared.io import split_hash, write_table  # noqa: E402

OUT = ROOT / "tests" / "fixtures"
FINDINGS = ["pleural_effusion", "consolidation", "atelectasis", "lung_opacity"]
ZONES = ["RLZ", "RCP", "LLZ", "LCP", "CS"]


def build(seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    subjects = [f"fx:p{i:02d}" for i in range(10)]
    split = pd.DataFrame({
        "subject_id": subjects,
        "split": ["fit"] * 5 + ["val", "cal_p1", "cal_p2", "test", "test"],
        "held_out_benchmark": [False] * 9 + [True],
    })
    img_rows, study_rows = [], []
    for si, s in enumerate(subjects):
        for k in range(3):  # three studies per patient, one frontal image each
            study = f"fx:s{si:02d}{k}"
            date = dt.date(2020, 1, 1) + dt.timedelta(days=int(30 * k + si))
            view = "AP" if (si + k) % 2 else "PA"
            img_rows.append({
                "dicom_id": f"fx:d{si:02d}{k}a", "subject_id": s, "study_id": study, "source": "fx",
                "view": view, "posture": "erect" if view == "PA" else "recumbent",
                "study_date": date, "study_time": f"{8 + k:02d}:00:00", "rows": 2048, "cols": 2048,
                "path": f"fx/{s}/{study}/a.jpg", "is_frontal": True,
            })
            study_rows.append({
                "study_id": study, "subject_id": s, "study_datetime": pd.Timestamp(date) + pd.Timedelta(hours=8 + k),
                "order_in_patient": k + 1, "n_frontal": 1, "report_path": f"fx/{s}/{study}.txt",
            })
    # one retake in the first study of patient 0
    img_rows.append({**img_rows[0], "dicom_id": "fx:d000b", "study_time": "08:20:00"})
    study_rows[0]["n_frontal"] = 2
    images, studies = pd.DataFrame(img_rows), pd.DataFrame(study_rows)
    images["study_date"] = pd.to_datetime(images["study_date"])
    first = images.drop_duplicates("study_id").set_index("study_id")
    pair_rows = []
    for s, g in studies.sort_values("order_in_patient").groupby("subject_id"):
        ids = list(g["study_id"])
        for a, b in zip(ids[:-1], ids[1:], strict=True):
            pa, pb = first.loc[a], first.loc[b]
            pair_rows.append({
                "pair_id": f"{a}>{b}", "subject_id": s, "prior_study": a, "current_study": b,
                "prior_dicom": pa["dicom_id"], "current_dicom": pb["dicom_id"],
                "dt_days": float((pb["study_date"] - pa["study_date"]).days),
                "v0": pa["view"], "v1": pb["view"], "o0": pa["posture"], "o1": pb["posture"],
            })
    pairs = pd.DataFrame(pair_rows)
    retakes = pd.DataFrame([{"retake_id": "fx:r0", "study_id": "fx:s000", "dicom_a": "fx:d000a",
                             "dicom_b": "fx:d000b", "dt_minutes": 20.0, "accepted_c1": True}])
    states = ["POS", "NEG", "UNC", "UNM"]
    lab = []
    for st in studies["study_id"][:10]:
        for f in FINDINGS[:2]:
            for z in ZONES[:2]:
                state = states[int(rng.integers(4))]
                lab.append({"study_id": st, "finding": f, "zone": z, "state": state,
                            "zone_inferred": bool(rng.integers(2)), "source": "text",
                            "sentence_ids": [] if state == "UNM" else [int(rng.integers(5))]})
    labels = pd.DataFrame(lab)
    dicoms = list(images["dicom_id"][:8])
    zones = pd.DataFrame([{"dicom_id": d, "zone": z, "area_px": int(rng.integers(5000, 40000)),
                           "bbox": [10, 20, 300, 400], "rca_dice": float(rng.uniform(0.7, 0.95)),
                           "quality_ok": True, "mask_rle": "100 50 300 40"} for d in dicoms for z in ZONES])
    feats = pd.DataFrame([{"dicom_id": d, "zone": z, "shard": "shard_000.npy", "row": i}
                          for i, (d, z) in enumerate((d, z) for d in dicoms for z in ZONES)])
    scores = pd.DataFrame([{"dicom_id": d, "finding": f, "zone": z, "logit": float(lg),
                            "prob": float(1 / (1 + np.exp(-lg))), "scorer_version": "s4-fixture"}
                           for d in dicoms[:4] for f in FINDINGS[:2] for z in ZONES[:3]
                           for lg in [rng.normal()]])
    acq = pd.DataFrame([{"dicom_id": d, "view": v, "posture": o, "g_insp": float(rng.normal()),
                         "g_rot": float(rng.normal()), "lung_ratio": float(rng.uniform(0.3, 0.5)),
                         "lung_area": float(rng.uniform(0.2, 0.4)), "rca": float(rng.uniform(0.4, 0.6)),
                         "ood_flag": False} for d, v, o in images[["dicom_id", "view", "posture"]].values[:20]])
    stable = pd.DataFrame([{"pair_id": p, "finding": "pleural_effusion", "zone": "RCP", "population": "C2",
                            "evidence_text_ids": ["fx:sent1"]} for p in pairs["pair_id"][:6]])
    p1 = pd.DataFrame([{"dicom_id": d, "finding": "pleural_effusion", "zone": "RCP", "p0": 0.4, "p_nn": 0.6,
                        "gamma": 0.5, "p_star": 0.5, "state": "uncertain", "n_eff": 12.0, "coverage": 0.8,
                        "top5_neighbours": ["fx:n1", "fx:n2", "fx:n3", "fx:n4", "fx:n5"], "run_id": "fx-run"}
                       for d in dicoms[:6]])
    decisions = ["stable", "worse", "new", "improved", "resolved", "indeterminate"]
    p2 = pd.DataFrame([{"pair_id": p, "finding": "pleural_effusion", "zone": "RCP", "delta_s": float(rng.normal()),
                        "q_lo": -1.0, "q_hi": 1.0, "Q_k": 0.9, "p_plus": 0.5, "p_minus": 0.5, "decision": dcs,
                        "reason": "stratum below n_min" if dcs == "indeterminate" else None,
                        "stratum": "AP>AP", "run_id": "fx-run"}
                       for p, dcs in zip(pairs["pair_id"][:6], decisions, strict=True)])
    # C16 change graph: one graph for the first pair, nodes from C13-like evidence (no RNG use, so the
    # fixtures above stay identical when this block changes)
    gz = ["RLZ", "RCP", "LLZ", "LCP"]
    nodes = pd.DataFrame([{"pair_id": pairs["pair_id"][0], "node_id": i, "finding": "pleural_effusion", "zone": z,
                           "s0": 0.2, "s1": 0.2 + 0.1 * i, "delta_s": 0.1 * i, "q_lo": -0.3, "q_hi": 0.3,
                           "E": max(-0.3 - 0.1 * i, 0.1 * i - 0.3), "p_plus": 0.5, "p_minus": 0.5,
                           "prior_state": "UNM", "quality_ok": True,
                           "label": "stable" if i < 2 else None, "label_source": "c2_stable" if i < 2 else None}
                          for i, z in enumerate(gz)])
    e = [(0, 1, "neighbour"), (2, 3, "neighbour"), (0, 2, "bilateral"), (1, 3, "bilateral")]
    edges = pd.DataFrame([{"pair_id": pairs["pair_id"][0], "src": a, "dst": b, "edge_type": t}
                          for x, y, t in e for a, b in ((x, y), (y, x))])
    return {"split": split, "images": images, "studies": studies, "pairs": pairs, "retakes": retakes,
            "labels_n1": labels, "zones": zones, "features_index": feats, "scores": scores, "acq": acq,
            "stable_pairs": stable, "p1_predictions": p1, "p2_decisions": p2,
            "change_graph_nodes": nodes, "change_graph_edges": edges}


def main() -> None:
    tables = build()
    h = split_hash(tables["split"])
    contracts = all_contracts()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        c = contracts[name]
        write_table(name, df, OUT / f"{c.cid}_{name}.parquet", split_hash=h if c.split_dependent else None)
        print(f"{c.cid} {name}: {len(df)} rows")
    (OUT / "split.sha256").write_text(h + "\n")
    print("split hash", h)


if __name__ == "__main__":
    main()
