"""Invented Paper 2 data with known no-change quantiles (no real records).

* ``pair_rows(n, rng)``: rows shaped like the Paper 2 input table, delta_s drawn from a Gaussian
  whose mean and spread depend on view transition, geometry and prior score; the true
  alpha/2 and 1 - alpha/2 quantiles are returned in ``true_lo`` / ``true_hi``.
* ``write_contract_tables(root, ...)``: the same model written as contract tables (C03, C05, C06,
  C07, C09, C10, C11) so the T4 scripts can run end to end.
"""

from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from cxr.paper2.inputs import DEFAULT_DESCRIPTORS
from cxr.shared.io import split_hash, write_table

FINDINGS = ["pleural_effusion", "consolidation"]
ZONES = ["RLZ", "RCP", "LLZ"]
POSTURE = {"PA": "erect", "AP": "recumbent"}


def mean_sd(v0, v1, dg_insp, dg_rot, s0):
    """True no-change mean and sd of delta_s (score units)."""
    mism = (np.asarray(v0) != np.asarray(v1)).astype(float)
    sign = np.where(np.asarray(v1) == "AP", 1.0, -1.0)
    mu = 0.06 * mism * sign + 0.03 * dg_insp - 0.08 * (s0 - 0.5)
    sd = 0.02 + 0.015 * np.abs(dg_rot) + 0.02 * mism
    return mu, sd


def pair_rows(n: int, rng: np.random.Generator, alpha: float = 0.1, n_subjects: int | None = None) -> pd.DataFrame:
    """n rows of the Paper 2 input table with true quantiles (one row per pair unless n_subjects given)."""
    v0 = rng.choice(["PA", "AP"], n)
    v1 = rng.choice(["PA", "AP"], n)
    t = pd.DataFrame({
        "pair_id": [f"syn:pr{i}" for i in range(n)],
        "subject_id": [f"syn:p{i}" for i in (rng.integers(0, n_subjects, n) if n_subjects else range(n))],
        "finding": rng.choice(FINDINGS, n), "zone": rng.choice(ZONES, n),
        "v0": v0, "v1": v1, "o0": [POSTURE[v] for v in v0], "o1": [POSTURE[v] for v in v1],
        "s0": rng.uniform(0.2, 0.8, n), "log_dt": np.log1p(rng.uniform(1, 400, n)),
    })
    for d in DEFAULT_DESCRIPTORS:
        t[f"g0_{d}"] = rng.normal(0, 1, n)
        t[f"dg_{d}"] = rng.normal(0, 1, n)
    mu, sd = mean_sd(t["v0"], t["v1"], t["dg_g_insp"], t["dg_g_rot"], t["s0"])
    t["delta_s"] = mu + sd * rng.normal(size=n)
    t["s1"] = t["s0"] + t["delta_s"]
    z = NormalDist().inv_cdf(1 - alpha / 2)
    t["true_lo"], t["true_hi"] = mu - z * sd, mu + z * sd
    t["mask_ok"], t["ood"] = True, False
    t["prior_state"], t["current_state"] = "UNM", "UNM"
    t["stable"], t["population"] = True, "C2"
    return t


def write_contract_tables(root: Path, n_per_split: dict[str, int], seed: int = 0, change_share: float = 0.1,
                          shift: float = 0.35) -> dict[str, Path]:
    """Write contract tables for invented patients (one study pair each, |FINDINGS| x |ZONES| rows).

    A share ``change_share`` of (pair, finding, zone) rows gets a real change of +-``shift`` and
    is left out of C11; the rest are stable (C2). Returns {table name: path}.
    """
    rng = np.random.default_rng(seed)
    subj, splits = [], []
    for sp, n in n_per_split.items():
        subj += [f"syn:p{sp}{i:05d}" for i in range(n)]
        splits += [sp] * n
    split = pd.DataFrame({"subject_id": subj, "split": splits, "held_out_benchmark": False})
    h = split_hash(split)
    pairs, acq, scores, zones, labels, stable = [], [], [], [], [], []
    for s in subj:
        v = rng.choice(["PA", "AP"], 2)
        st = [f"{s}:st0", f"{s}:st1"]
        dc = [f"{s}:d0", f"{s}:d1"]
        pid = f"{st[0]}>{st[1]}"
        pairs.append({"pair_id": pid, "subject_id": s, "prior_study": st[0], "current_study": st[1],
                      "prior_dicom": dc[0], "current_dicom": dc[1], "dt_days": float(rng.uniform(1, 400)),
                      "v0": v[0], "v1": v[1], "o0": POSTURE[v[0]], "o1": POSTURE[v[1]]})
        g = {d: rng.normal(0, 1, 2) for d in DEFAULT_DESCRIPTORS}
        for i in (0, 1):
            acq.append({"dicom_id": dc[i], "view": v[i], "posture": POSTURE[v[i]],
                        **{d: float(g[d][i]) for d in DEFAULT_DESCRIPTORS}, "ood_flag": False})
            for z in ZONES:
                zones.append({"dicom_id": dc[i], "zone": z, "area_px": 10000, "bbox": [0, 0, 10, 10],
                              "rca_dice": 0.9, "quality_ok": True, "mask_rle": "1 1"})
        for f in FINDINGS:
            for z in ZONES:
                s0 = rng.uniform(0.2, 0.8)
                mu, sd = mean_sd([v[0]], [v[1]], g["g_insp"][1] - g["g_insp"][0], g["g_rot"][1] - g["g_rot"][0], s0)
                ds = float(mu[0] + sd[0] * rng.normal())
                changed = rng.random() < change_share
                if changed:
                    ds += shift * rng.choice([-1, 1])
                for i, sc in ((0, s0), (1, s0 + ds)):
                    p = float(np.clip(sc, 1e-4, 1 - 1e-4))
                    scores.append({"dicom_id": dc[i], "finding": f, "zone": z, "logit": float(np.log(p / (1 - p))),
                                   "prob": float(sc), "scorer_version": "s4-synthetic"})
                for i in (0, 1):
                    labels.append({"study_id": st[i], "finding": f, "zone": z, "state": "UNM",
                                   "zone_inferred": False, "source": "text", "sentence_ids": []})
                if not changed:
                    stable.append({"pair_id": pid, "finding": f, "zone": z, "population": "C2",
                                   "evidence_text_ids": ["syn:sent"]})
    out = {}
    for name, df, dep in (("split", split, False), ("pairs", pd.DataFrame(pairs), False),
                          ("acq", pd.DataFrame(acq), False), ("scores", pd.DataFrame(scores), True),
                          ("zones", pd.DataFrame(zones), False), ("labels_n1", pd.DataFrame(labels), True),
                          ("stable_pairs", pd.DataFrame(stable), True)):
        out[name] = write_table(name, df, root / f"{name}.parquet", split_hash=h if dep else None)
    return out
