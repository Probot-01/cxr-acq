"""Invented Paper 2 tables (no real records) large enough for T3 statistics tests.

``build(...)`` returns contract-valid C01, C03, C04, C05, C07, C09, C11 frames plus the
contract-free benchmark-pairs and ImaGenome-relations frames. Each patient has a fixed
view sequence; ``shift`` is added to the current-film logit of mismatched transitions, so a
known acquisition effect is planted: every AP film gets ``shift`` plus a per-patient offset
with standard deviation ``widen`` added to its logits. Matched pairs cancel both, so mismatched
transitions are shifted (PA>AP by +shift, AP>PA by -shift) and widened. ``shift=widen=0`` is no effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FINDINGS = ["pleural_effusion", "consolidation"]
ZONES = ["RCP", "LCP"]
VIEW_SEQS = [("PA", "PA", "AP", "AP"), ("AP", "AP", "PA", "PA"), ("PA", "PA", "PA", "PA"), ("AP", "AP", "AP", "AP")]


def build(n_patients: int = 80, shift: float = 0.0, widen: float = 0.0, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    subj = [f"fx:q{i:03d}" for i in range(n_patients)]
    splits = np.array(["fit", "fit", "fit", "val", "cal_p1", "cal_p2", "test", "fit"])
    split = pd.DataFrame({"subject_id": subj, "split": [splits[i % len(splits)] for i in range(n_patients)],
                          "held_out_benchmark": False})
    imgs, pairs, stable, scores, zones, rel = [], [], [], [], [], []
    for i, s in enumerate(subj):
        seq = VIEW_SEQS[i % len(VIEW_SEQS)]
        base = {(f, z): rng.normal() for f in FINDINGS for z in ZONES}
        ap_offset = shift + (rng.normal(scale=widen) if widen > 0 else 0.0)
        for k, v in enumerate(seq):
            d = f"fx:q{i:03d}_{k}"
            imgs.append({"dicom_id": d, "subject_id": s, "study_id": f"fx:q{i:03d}s{k}", "source": "fx",
                         "view": v, "posture": "erect" if v == "PA" else "recumbent",
                         "study_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=30 * k),
                         "study_time": "08:00:00", "rows": 2048, "cols": 2048, "path": f"fx/{d}.jpg",
                         "is_frontal": True})
            for z in ZONES:
                zones.append({"dicom_id": d, "zone": z, "area_px": 10000, "bbox": [0, 0, 10, 10], "rca_dice": 0.9,
                              "quality_ok": not (i % 10 == 9 and z == "LCP"), "mask_rle": "1 1"})
            if k:
                pv = seq[k - 1]
                pid = f"fx:q{i:03d}s{k - 1}>fx:q{i:03d}s{k}"
                pairs.append({"pair_id": pid, "subject_id": s, "prior_study": f"fx:q{i:03d}s{k - 1}",
                              "current_study": f"fx:q{i:03d}s{k}", "prior_dicom": f"fx:q{i:03d}_{k - 1}",
                              "current_dicom": d, "dt_days": 30.0, "v0": pv, "v1": v,
                              "o0": "erect" if pv == "PA" else "recumbent",
                              "o1": "erect" if v == "PA" else "recumbent"})
                for f in FINDINGS:
                    for z in ZONES:
                        stable.append({"pair_id": pid, "finding": f, "zone": z, "population": "C2",
                                       "evidence_text_ids": ["fx:sent"]})
                    rel.append({"prior_study": f"fx:q{i:03d}s{k - 1}", "current_study": f"fx:q{i:03d}s{k}",
                                "finding": f, "zone": ZONES[i % 2] if i % 7 else None,
                                "relation": ["worsened", "improved", "no change"][(i + k) % 3]})
            for f in FINDINGS:
                for z in ZONES:
                    lg = base[(f, z)] + rng.normal(scale=0.3) + (ap_offset if v == "AP" else 0.0)
                    scores.append({"dicom_id": d, "finding": f, "zone": z, "logit": float(lg),
                                   "prob": float(1 / (1 + np.exp(-lg))), "scorer_version": "s4-fixture"})
        # every second patient has an accepted retake of the first film (AP or PA, same view)
        if i % 2 == 0:
            d0, d1 = f"fx:q{i:03d}_0", f"fx:q{i:03d}_0r"
            imgs.append({**imgs[-len(seq)], "dicom_id": d1, "study_time": "08:20:00"})
            for z in ZONES:
                zones.append({"dicom_id": d1, "zone": z, "area_px": 10000, "bbox": [0, 0, 10, 10],
                              "rca_dice": 0.9, "quality_ok": True, "mask_rle": "1 1"})
            for sc in [r for r in scores if r["dicom_id"] == d0]:
                lg = sc["logit"] + rng.normal(scale=0.2)
                scores.append({**sc, "dicom_id": d1, "logit": float(lg), "prob": float(1 / (1 + np.exp(-lg)))})
    images = pd.DataFrame(imgs)
    retakes = pd.DataFrame([{"retake_id": f"fx:r{i:03d}", "study_id": f"fx:q{i:03d}s0", "dicom_a": f"fx:q{i:03d}_0",
                             "dicom_b": f"fx:q{i:03d}_0r", "dt_minutes": 20.0, "accepted_c1": True}
                            for i in range(0, n_patients, 2)])
    pairs_df = pd.DataFrame(pairs)
    bench = pd.DataFrame([{"source": "MS-CXR-T", "pair_key": f"bm:{j}", "v0": v0, "v1": v1, "finding": "consolidation"}
                          for j, (v0, v1) in enumerate([("PA", "AP"), ("AP", "PA"), ("AP", "AP")] * 5)])
    return {"split": split, "images": images, "pairs": pairs_df, "retakes": retakes,
            "stable_pairs": pd.DataFrame(stable), "scores": pd.DataFrame(scores), "zones": pd.DataFrame(zones),
            "benchmark_pairs": bench, "relations": pd.DataFrame(rel)}
